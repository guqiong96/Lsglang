# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMoEScheme,
)
from sglang.srt.layers.utils.common import set_weight_attrs

logger = logging.getLogger(__name__)

__all__ = ["CompressedTensorsW4A16Nvfp4MoE"]

NVFP4_GROUP_SIZE = 16

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )


class CompressedTensorsW4A16Nvfp4MoE(CompressedTensorsMoEScheme):
    """Weight-only NVFP4 MoE via the FP4 Marlin runner: fp4 experts, bf16/fp16
    activations.

    Serves nvfp4a16 (no ``input_activations``) and, on a pre-Blackwell GPU, an
    nvfp4 w4a4 checkpoint whose activation quantization is dropped. The Marlin
    MoE kernel is weight-only, so the input global scales are dropped after
    loading -- but a w4a4 checkpoint still ships them, and the expert loader
    raises KeyError on a tensor with no registered destination, so they must be
    registered first.

    ``group_size`` is the checkpoint's scale group; the kernel's is
    ``NVFP4_GROUP_SIZE``. A checkpoint whose scale covers a whole multiple of the
    kernel's group (MoESQ's paired-4:8 experts use 32, because the Blackwell sparse
    MMA wants one scale per 32 dense K elements = 16 survivors) is served by naming
    each scale once per kernel group: adjacent kernel groups then share a scale,
    which is the same product, not an approximation. A group that is not a multiple
    of 16 would need a kernel that reads the wider group, so it is refused.

    w13 stays in the checkpoint's native [w1; w3] order, which is what
    silu_and_mul in fused_marlin_moe.py expects. _load_w13 reads
    load_up_proj_weight_first off layer.quant_method rather than off the scheme,
    so that order comes from the flag's default and must not be overridden here.
    """

    def __init__(
        self,
        has_input_global_scale: bool = False,
        group_size: int = NVFP4_GROUP_SIZE,
    ):
        # True for a w4a4 checkpoint being served weight-only.
        self.has_input_global_scale = has_input_global_scale
        if group_size % NVFP4_GROUP_SIZE:
            raise ValueError(
                f"NVFP4 weight-only MoE needs a scale group that is a multiple of "
                f"the kernel's {NVFP4_GROUP_SIZE}, got {group_size}: between two "
                "named scales there would be a partial group no scale covers."
            )
        self.group_size = group_size

    @classmethod
    def get_min_capability(cls) -> int:
        # FP4 Marlin is weight-only and needs no FP4 tensor cores.
        return 80

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        # The experts live where the GEMMs that read them run. With the hybrid feature
        # on and no explicit resident list, a layer is not GPU-resident and is answered
        # by the host-side engine, which reads these tensors where they are -- so they
        # are built on the CPU (same rule as the sibling schemes: wNa16MoE,
        # W4A4Nvfp4MoE, UnquantizedFusedMoEMethod). Anything that is not a FusedMoE
        # layer keeps torch's default, because this scheme is also constructed by unit
        # tests, and moving them to a device would make the check depend on which
        # machine the test happens to run on.
        device = (
            torch.cuda.current_device()
            if isinstance(layer, FusedMoE) and layer.is_gpu_resident_layer
            else "cpu"
        )

        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        layer.params_dtype = params_dtype
        layer.intermediate_size_per_partition = intermediate_size_per_partition
        layer.hidden_size = hidden_size

        # Gated experts fuse gate and up into w13; non-gated experts have only up.
        # prepare_moe_nvfp4_layer_for_marlin repacks the same number of shards.
        w13_num_shards = 2 if layer.moe_runner_config.is_gated else 1

        # Two fp4 items are packed per byte along the input dimension.
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size // 2,
                dtype=torch.uint8,
                device=device,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_packed", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // 2,
                dtype=torch.uint8,
                device=device,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_packed", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        group_attrs = dict(extra_weight_attrs)
        group_attrs["quant_method"] = FusedMoeWeightScaleSupported.GROUP.value

        w13_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size // self.group_size,
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, group_attrs)

        w2_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.group_size,
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, group_attrs)

        tensor_attrs = dict(extra_weight_attrs)
        tensor_attrs["quant_method"] = FusedMoeWeightScaleSupported.TENSOR.value

        # w13 carries one global scale per shard (gate, up); w2 one per expert.
        w13_weight_global_scale = torch.nn.Parameter(
            torch.empty(
                num_experts, w13_num_shards, dtype=torch.float32, device=device
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_global_scale", w13_weight_global_scale)
        set_weight_attrs(w13_weight_global_scale, tensor_attrs)

        w2_weight_global_scale = torch.nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_global_scale", w2_weight_global_scale)
        set_weight_attrs(w2_weight_global_scale, tensor_attrs)

        if self.has_input_global_scale:
            w13_input_global_scale = torch.nn.Parameter(
                torch.empty(
                    num_experts, w13_num_shards, dtype=torch.float32, device=device
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_input_global_scale", w13_input_global_scale)
            set_weight_attrs(w13_input_global_scale, tensor_attrs)

            w2_input_global_scale = torch.nn.Parameter(
                torch.empty(num_experts, dtype=torch.float32), requires_grad=False
            )
            layer.register_parameter("w2_input_global_scale", w2_input_global_scale)
            set_weight_attrs(w2_input_global_scale, tensor_attrs)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.MARLIN, moe_runner_config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        # The activation scales are meaningless for a weight-only kernel.
        if self.has_input_global_scale:
            delattr(layer, "w13_input_global_scale")
            delattr(layer, "w2_input_global_scale")

        # A scale covering several kernel groups is named once per kernel group. Both
        # halves need it, so it happens before either of them is chosen: the repack
        # below stays on NVFP4_GROUP_SIZE, and so does the host engine, whose nvfp4
        # layout fixes one scale per 16 K elements (NVFP4WeightTraits::BLK,
        # lk_moe/csrc/lk_moe/moe_v2_traits_nvfp4.h) regardless of the group it was
        # told about.
        per_kernel_group = self.group_size // NVFP4_GROUP_SIZE
        if per_kernel_group > 1:
            _name_scales_per_kernel_group(
                layer.w13_weight_scale, per_kernel_group, layer.hidden_size, "w13")
            _name_scales_per_kernel_group(
                layer.w2_weight_scale,
                per_kernel_group,
                layer.intermediate_size_per_partition,
                "w2",
            )

        # The host half takes the tensors as they were loaded. _process_nvfp4 reads the
        # packed fp4 and the group scales by pointer, inverts the global scales itself
        # (compressed-tensors stores a divisor), and indexes gate and up SEPARATELY --
        # its w13_global_scale_ is [E * 2]. So the fold below, which exists only
        # because Marlin applies one scale to both halves of w13, is not needed here,
        # and neither is the repack: the kernel the host path would have prepared is a
        # kernel the host half never calls.
        if isinstance(layer, FusedMoE) and not layer.is_gpu_resident_layer:
            return None

        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            prepare_moe_nvfp4_layer_for_marlin,
        )

        # prepare_moe_nvfp4_layer_for_marlin reads `w13/w2_weight` and
        # `w13/w2_weight_scale_2`; compressed-tensors uses the `_packed` and
        # `_global_scale` names.
        layer.w13_weight = torch.nn.Parameter(
            layer.w13_weight_packed.data, requires_grad=False
        )
        delattr(layer, "w13_weight_packed")
        layer.w2_weight = torch.nn.Parameter(
            layer.w2_weight_packed.data, requires_grad=False
        )
        delattr(layer, "w2_weight_packed")

        w13_scale, w2_scale = _marlin_global_scales(layer)
        layer.w13_weight_scale_2 = torch.nn.Parameter(w13_scale, requires_grad=False)
        delattr(layer, "w13_weight_global_scale")
        layer.w2_weight_scale_2 = torch.nn.Parameter(w2_scale, requires_grad=False)
        delattr(layer, "w2_weight_global_scale")

        # check_moe_marlin_supports_layer is deliberately not called: its
        # `group_size in [-1, 32, 64, 128]` test rejects NVFP4's group_size=16
        # outright, so it would disable this path on every layer. The helper
        # below asserts the group size itself; validate shapes explicitly.
        if layer.hidden_size % 128 != 0:
            raise ValueError(
                f"NVFP4 Marlin MoE requires hidden_size % 128 == 0, got "
                f"{layer.hidden_size}."
            )
        if layer.intermediate_size_per_partition % 64 != 0:
            raise ValueError(
                "NVFP4 Marlin MoE requires intermediate_size_per_partition % 64 "
                f"== 0, got {layer.intermediate_size_per_partition}."
            )

        # A scale covering several kernel groups was already named once per kernel
        # group, above the point where the two halves split.
        prepare_moe_nvfp4_layer_for_marlin(layer, group_size=NVFP4_GROUP_SIZE)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo

        expert_map = layer.dispatcher.local_expert_mapping
        global_num_experts = (
            layer.dispatcher.num_experts if expert_map is not None else -1
        )
        quant_info = MarlinMoeQuantInfo(
            w13_qweight=layer.w13_weight,
            w2_qweight=layer.w2_weight,
            w13_scales=layer.w13_weight_scale,
            w2_scales=layer.w2_weight_scale,
            w13_g_idx_sort_indices=None,
            w2_g_idx_sort_indices=None,
            weight_bits=4,
            w13_global_scale=layer.w13_weight_scale_2,
            w2_global_scale=layer.w2_weight_scale_2,
            expert_map=expert_map,
            global_num_experts=global_num_experts,
        )
        return self.runner.run(dispatch_output, quant_info)


def _marlin_global_scales(layer):
    """(w13, w2) global scales in the domain Marlin reads, one fp32 row per expert.

    compressed-tensors stores a global scale as a DIVISOR (1/scale) while Marlin's
    weight_scale_2 is the scale itself; the inversion happens here so everything below
    it is in one domain. Skipping the inversion overflows the bf16 bias multiply to inf,
    zeroing all logits.

    A checkpoint that quantized gate_proj and up_proj separately stores TWO w13 scales
    per expert, and Marlin applies one. Using the gate scale for both halves leaves the
    intermediate silu(gate) * up short by the per-expert constant s_up / s_gate, and the
    next thing that touches it is the linear w2 GEMM, which commutes with a scalar -- so
    the ratio rides on w2's scale and nothing is approximated. This is the rule
    _sm12x_global_scales (modelopt_quant.py) already ships for the SM12x kernel. What
    cannot be folded is a fused projection whose halves feed something NONLINEAR
    afterwards (a linear layer's q/k/v), so that case still refuses.
    """
    w13 = 1 / layer.w13_weight_global_scale.data.to(torch.float32)
    w2 = 1 / layer.w2_weight_global_scale.data.to(torch.float32)
    # A stored divisor of zero inverts to an infinite scale and a stored infinity to a
    # zero scale, and either would leave the fold without a ratio to carry; refuse
    # rather than let it become a silent zero in the output.
    if not (torch.isfinite(w13).all() and torch.isfinite(w2).all()):
        raise ValueError(
            "NVFP4 weight-only MoE: a weight_global_scale is not finite once the "
            "checkpoint's divisor is inverted, so no scale can be derived from it.")
    if w13.dim() > 1:
        if w13.shape[-1] == 1:
            # A non-gated expert set has one shard, so there is no ratio to carry.
            w13 = w13[:, 0]
        elif w13.shape[-1] != 2:
            raise ValueError(
                "NVFP4 weight-only MoE can only fold a gate/up pair onto the second "
                f"GEMM's scale, got {w13.shape[-1]} scales per expert.")
        else:
            gate, up = w13[:, 0], w13[:, 1]
            ratio = up / gate
            if not torch.isfinite(ratio).all():
                raise ValueError(
                    "NVFP4 weight-only MoE cannot fold the gate/up global scales: the "
                    "ratio is not finite, so no second-GEMM scale carries it.")
            if not torch.equal(ratio, torch.ones_like(ratio)):
                logger.info_once(
                    "NVFP4 weight-only MoE: this checkpoint stores separate gate and up "
                    "global scales, so their ratio (max deviation %.3g) rides on the w2 "
                    "global scale. Exact, not an approximation: the up half is off by a "
                    "per-expert constant and w2 is linear.",
                    float((ratio - 1).abs().max()),
                )
            w13, w2 = gate, w2 * ratio
    return w13.contiguous(), w2.contiguous()


def _name_scales_per_kernel_group(
    param: torch.nn.Parameter, times: int, size_k: int, which: str
) -> None:
    """Replace each block scale by ``times`` copies of itself along K, in place.

    repeat_interleave, not repeat: the copies have to be adjacent, so the group the
    kernel reads at K offset ``i * 16`` is the scale of the 32-element block that
    contains it. Tiling the row instead would put a different expert row's scale on
    the second half of every block, which decodes as noise rather than as an error.

    The copy is done through a uint8 view because float8 has no repeat kernel.
    """
    expanded = param.data.view(torch.uint8).repeat_interleave(times, dim=-1)
    expanded = expanded.view(param.dtype)
    if expanded.shape[-1] * NVFP4_GROUP_SIZE != size_k:
        raise ValueError(
            f"{which}: {param.shape[-1]} scales per group of {times * NVFP4_GROUP_SIZE}"
            f" over K={size_k} do not become {size_k // NVFP4_GROUP_SIZE} scales per "
            f"group of {NVFP4_GROUP_SIZE} (got {expanded.shape[-1]}). K is not a whole "
            "number of scale groups, so the last group has no scale."
        )
    param.data = expanded

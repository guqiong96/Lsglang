# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/a6221a144af772fd1a68fe7e627935dc53e81738/vllm/model_executor/layers/fused_moe/layer.py

import logging
import os
from enum import Enum
from functools import cached_property
from typing import Dict, List, Optional, Tuple

import torch
from torch.nn.parameter import UninitializedParameter

from sglang.srt.batch_overlap.single_batch_overlap import DownGemmOverlapArgs
from sglang.srt.batch_overlap.two_batch_overlap import MaybeTboDeepEPDispatcher
from sglang.srt.configs.moe_model_registry import model_requires_fp32_silu_mul
from sglang.srt.distributed import (
    tensor_model_parallel_all_reduce,
)
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.layers.moe import (
    MoeRunnerConfig,
    get_deepep_mode,
    get_moe_a2a_backend,
    get_moe_ascend_ops_config,
    get_moe_runner_backend,
)
from sglang.srt.layers.moe.kt_ep_wrapper import (
    KTEPWrapperMethod,
    create_kt_config_from_server_args,
)
from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher
from sglang.srt.layers.moe.token_dispatcher.base import BaseDispatcher
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2Dispatcher
from sglang.srt.layers.moe.token_dispatcher.flashinfer import FlashinferDispatcher
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardDispatcher,
)
from sglang.srt.layers.moe.topk import (
    BypassedTopKOutput,
    StandardTopKOutput,
    TopKConfig,
    TopKOutput,
    TopKOutputChecker,
)
from sglang.srt.layers.moe.utils import (
    DispatcherOutputDtype,
    RoutingMethodType,
    get_deepep_v2_dispatcher_output_dtype,
    has_per_rank_fused_shared_slots,
    uses_per_rank_fused_shared_slots,
)
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    QuantizationConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsFusedMoEMethod,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMxInt4MoE,
)
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8_moe import CompressedTensorsW8A8Fp8MoE
from sglang.srt.layers.quantization.fp8_utils import quantize_block_fp8_weight_to_mxfp4
from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4MoE
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.layers.quantization.awq import AWQMoEMethod
from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Method
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4_moe import CompressedTensorsW4A4Nvfp4MoE
from sglang.srt.layers.quantization.mxfp4_marlin_moe import Mxfp4MarlinMoEMethod 
from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import Mxfp4FlashinferTrtllmMoEMethod
from sglang.srt.layers.quantization.compressed_tensors.schemes import CompressedTensorsWNA16MoE
from sglang.srt.layers.quantization.mxfp4_flashinfer_cutlass_moe import Mxfp4FlashinferCutlassMoEMethod
 

from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_loader.weight_utils import narrow_padded_param_and_loaded_weight
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_global_dwdp_manager,
    get_parallel,
    get_server_args,
    process_model_config,
)
from sglang.srt.utils import (
    cpu_has_amx_support,
    get_bool_env_var,
    is_cpu,
    is_hip,
    is_npu,
    round_up,
)
from sglang.srt.utils.custom_op import register_custom_op

_is_hip = is_hip()
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_is_npu = is_npu()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip

logger = logging.getLogger(__name__)

from sglang.srt.utils.common import is_lk_moe_feature_enabled, is_lk_pool_enabled, get_pool_log, get_verify_pump, get_verify_resident, get_hf_mbox, get_pool_inflight, is_lk_prefill_debug, is_lk_moe_gpu_resident_layer, get_gpu_prefill_min_tokens, get_gpu_prefill_engine, get_pool_window, get_forward_token_width, get_bool_env_var, is_lk_gpu_prefill_enabled, get_model_type_from_layer_name, is_lk_pool_layer, get_pool_slots, is_lk_pool_decode_layer, lk_route_probe_enabled, is_pool_mbox_split, get_prefill_wave_experts, get_prefill_d_slots, is_prefill_w4a4, get_pool_member_layers, regist_lk_pool_member, lk_pool_id, is_draft_layer, get_draft_pool_slots, get_pp_debug_every, is_lk_pool_det_split, is_lk_pool_split_probe, is_lk_pool_publish_age
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsFusedMoEMethod
from sglang.srt.model_executor.runner import get_is_capture_mode
if is_lk_moe_feature_enabled():
    import lk_moe
    import triton
    from lk_moe._hybrid_gemv_kernel import (
        gather_rows, slot_table_fill, moe_gateup, reduce_gate, moe_down, reduce_down)
    # Older wheels have no 16-bit pool GEMV; the pool decode declines, not boots.
    try:
        from lk_moe._hybrid_gemv_16b import moe_gateup_16, moe_down_16
    except ImportError:          # old wheel: no 16-bit pool GEMV at all
        moe_gateup_16 = moe_down_16 = None
else:
    logger.debug(
        "lk_moe hybrid MoE path disabled (LK_MOE_HYBRID_ENABLED not set); "
        "using the regular fused MoE implementation"
    )

_LK_POOL_PROBE_N = 0
if is_lk_moe_feature_enabled():
    if is_lk_pool_det_split():
        # A build that cannot publish the flag would leave python waiting on
        # fences C++ never claims; raise instead of half-enabling the knob.
        lk_moe.pool_set_det_split(True)
    else:
        try:
            lk_moe.pool_set_det_split(False)
        except Exception:
            pass  # nothing to publish while the knob is off
    
# Log the deferred-finalize config at most once per process (rank). Different MoE
# layers can resolve to different quant methods, so print_info_once (keyed on the
# full message) would otherwise fire once per distinct quant method.
_deferred_finalize_info_logged = False# floor when max_running_requests unknown


def _fuses_routed_scaling_factor_in_topk(quant_method, runner_backend) -> bool:
    return (
        getattr(quant_method, "fuse_routed_scaling_factor_in_topk", False)
        or (
            isinstance(quant_method, ModelOptNvFp4FusedMoEMethod)
            # Marlin, or the LoRA MoE runner on its Marlin NVFP4 vendor.
            and (
                runner_backend is None
                or not (runner_backend.is_marlin() or runner_backend.is_lora_marlin())
            )
        )
        or (
            runner_backend is not None
            and (
                # Materialized TRT-LLM routes carry the final weights, including
                # when a quantization wrapper delegates to a layer-owned scheme.
                runner_backend.is_flashinfer_trtllm()
                or runner_backend.is_flashinfer_trtllm_routed()
                or isinstance(quant_method, Fp8MoEMethod)
                and runner_backend.is_cutlass()
            )
        )
    )


def _validate_gluon_quant_method(layer, quant_method) -> None:
    if not get_moe_runner_backend().is_gluon():
        return

    from sglang.srt.layers.moe.glm_mxfp4_gluon import (
        validate_gluon_quant_method,
    )

    validate_gluon_quant_method(layer, quant_method)


def _copy_weight_view_before_h2d(loaded_weight: torch.Tensor) -> torch.Tensor:
    """Copy a CPU tensor view into independent contiguous storage."""
    if loaded_weight.device.type != "cpu":
        return loaded_weight
    tensor_bytes = loaded_weight.numel() * loaded_weight.element_size()
    needs_copy = not (
        loaded_weight.is_contiguous()
        and loaded_weight.storage_offset() == 0
        and loaded_weight.untyped_storage().nbytes() == tensor_bytes
    )
    if not needs_copy:
        return loaded_weight
    return loaded_weight.clone(memory_format=torch.contiguous_format)


def _maybe_copy_weight_view_before_h2d(
    loaded_weight: torch.Tensor,
) -> torch.Tensor:
    if not envs.SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D.get():
        return loaded_weight
    return _copy_weight_view_before_h2d(loaded_weight)


def _weight_layout_method(layer):
    """The method whose weight layout the loaders follow: the method a wrapper loads for
    (``weight_load_method``, set by paged experts) or the layer's own quant method."""
    return getattr(layer, "weight_load_method", None) or layer.quant_method


def _get_deepep_comm_group(a2a_backend):
    group = get_parallel().tp_group.device_group

    if a2a_backend.is_mori():
        group = get_parallel().tp_group

    elif _is_npu:
        group = get_parallel().moe_ep_group.device_group

    return group


def _validate_ascend_no_a2a_layout(moe_runner_config: MoeRunnerConfig) -> None:
    """Reject the one layout the Ascend no-A2A routing cannot express.

    The routing op indexes the checkpoint's full expert space, and the grouped
    matmuls consume that same range, so every rank must hold all experts.
    With ``ep_size > 1`` the community dispatcher rewrites the top-k ids to
    rank-local ones while the Ascend kernels would still index the global
    range; route that configuration to a backend that implements EP instead of
    silently mismatching experts.
    """
    if get_parallel().dwdp_size > 1:
        # DWDP collapses the EP view onto full weights after construction.
        return
    if moe_runner_config.num_local_experts == moe_runner_config.num_experts:
        return
    raise ValueError(
        "Expert parallelism (ep_size > 1) is not supported on Ascend NPU with "
        "--moe-a2a-backend none: that path runs the Ascend routing over the "
        "full expert range on every rank, but this layer holds "
        f"{moe_runner_config.num_local_experts} of "
        f"{moe_runner_config.num_experts} experts. Use "
        "--moe-a2a-backend deepep (or ascend_fuseep) for EP on NPU, or keep "
        "ep_size=1."
    )


def create_moe_dispatcher(
    moe_runner_config: MoeRunnerConfig,
    quant_method: FusedMoEMethodBase,
) -> BaseDispatcher:
    a2a_backend = get_moe_a2a_backend()
    if (
        a2a_backend.is_none()
        or a2a_backend.is_megamoe()
        or a2a_backend.is_flashinfer_megamoe()
        or a2a_backend.is_ascend_fuseep()
    ):
        # ascend_fuseep bypasses the dispatcher abstraction (see
        # forward_fuseep in hardware_backend/npu/moe/fuseep.py); a
        # StandardDispatcher is created but never invoked.
        # flashinfer_megamoe does its EP all-to-all inside the kernel, so the
        # dispatcher stays a pure noop passthrough.
        # On NPU the no-A2A path is this same dispatcher: the Ascend routing
        # (expert permutation with fused activation quantization, and the
        # weighted unpermute) runs in the MoE runner's permute hooks, see
        # moe_runner/ascend.py.
        if _is_npu and a2a_backend.is_none():
            _validate_ascend_no_a2a_layout(moe_runner_config)
        return StandardDispatcher(moe_runner_config)
    elif (
        a2a_backend.is_deepep()
        or a2a_backend.is_mooncake()
        or a2a_backend.is_mori()
        or a2a_backend.is_nixl()
        or a2a_backend.is_pplx()
    ):
        return MaybeTboDeepEPDispatcher(
            runner_backend=moe_runner_config.runner_backend,
            group=_get_deepep_comm_group(a2a_backend),
            router_topk=moe_runner_config.top_k,
            permute_fusion=True,
            num_experts=moe_runner_config.num_experts,
            num_local_experts=moe_runner_config.num_local_experts,
            hidden_size=moe_runner_config.hidden_size,
            params_dtype=moe_runner_config.params_dtype,
            deepep_mode=get_deepep_mode(),
            async_finish=True,
            return_recv_hook=True,
        )
    elif a2a_backend.is_deepep_v2():
        output_dtype = get_deepep_v2_dispatcher_output_dtype(
            _deepep_v2_experts_are_fp8(quant_method)
        )
        return DeepEPv2Dispatcher(
            group=get_parallel().tp_group.device_group,
            router_topk=moe_runner_config.top_k,
            num_experts=moe_runner_config.num_experts,
            num_local_experts=moe_runner_config.num_local_experts,
            hidden_size=moe_runner_config.hidden_size,
            params_dtype=moe_runner_config.params_dtype,
            use_fp8_dispatch=output_dtype is DispatcherOutputDtype.FP8,
            activation_scale_block_size=(
                32
                if isinstance(quant_method, Fp8MoEMethod) and quant_method.use_mxfp8
                else 128
            ),
        )
    elif a2a_backend.is_ascend_ops():
        return AscendOpsDispatcher(moe_runner_config, get_moe_ascend_ops_config())
    elif a2a_backend.is_flashinfer():
        return FlashinferDispatcher(
            group=get_parallel().tp_group.device_group,
            router_topk=moe_runner_config.top_k,
            num_experts=moe_runner_config.num_experts,
            num_local_experts=moe_runner_config.num_local_experts,
            hidden_size=moe_runner_config.hidden_size,
            moe_runner_config=moe_runner_config,
        )
    else:
        raise NotImplementedError(f"Unsupported a2a backend: {a2a_backend}")


class FusedMoeWeightScaleSupported(Enum):
    TENSOR = "tensor"
    CHANNEL = "channel"
    GROUP = "group"
    BLOCK = "block"


def _validate_hpc_ops_quant_method(quant_method) -> None:
    """--moe-runner-backend hpc_ops makes the standard dispatcher keep global
    expert ids for every MoE layer, so the resolved quant method must be the
    FP8 one the hpc_ops runner supports. Quant methods that never construct a
    MoeRunner (e.g. W4AFp8 calls its kernel directly from apply()) bypass the
    MoeRunner-level guard, so validate here at layer init.
    """
    if get_moe_runner_backend().is_hpc_ops() and not isinstance(
        quant_method, Fp8MoEMethod
    ):
        raise ValueError(
            "--moe-runner-backend hpc_ops only supports Fp8MoEMethod "
            "(FP8 blockwise or per-tensor MoE), but this layer selected "
            f"{type(quant_method).__name__}. Remove --moe-runner-backend "
            "hpc_ops for this model."
        )


def _deepep_v2_experts_are_fp8(quant_method) -> bool:
    # All other supported quantization methods are blockwise FP8.
    return not isinstance(quant_method, UnquantizedFusedMoEMethod)


def _validate_deepep_v2_quant_method(quant_method) -> None:
    """Validate the expert formats the DeepEP v2 adapter can feed."""
    if not get_moe_a2a_backend().is_deepep_v2():
        return

    if isinstance(quant_method, UnquantizedFusedMoEMethod):
        return

    config = (
        quant_method.quant_config if isinstance(quant_method, Fp8MoEMethod) else None
    )
    reason = None
    if not isinstance(quant_method, Fp8MoEMethod):
        reason = f"selected {type(quant_method).__name__}"
    elif quant_method.is_fp4_expert:
        reason = "selected FP4 experts"
    elif list(quant_method.weight_block_size or []) != (
        [1, 32] if quant_method.use_mxfp8 else [128, 128]
    ):
        quant_format = "MXFP8 " if quant_method.use_mxfp8 else ""
        reason = f"has {quant_format}weight_block_size={quant_method.weight_block_size}"
    elif config.activation_scheme != "dynamic":
        reason = f"has activation_scheme={config.activation_scheme!r}"

    if reason is not None:
        raise ValueError(
            "--moe-a2a-backend deepep_v2 requires 128x128 blockwise FP8 or 1x32 MXFP8 "
            "experts with dynamic activation scaling or unquantized BF16 "
            f"experts, but this layer {reason}. Use a compatible checkpoint or "
            "--moe-a2a-backend deepep."
        )


# The two NVFP4 loaders name the same facts differently and disagree on
# orientation, so name lookup lives here instead of at each site.
def _nvfp4_gate_up_global_scale(layer):
    # compressed-tensors stores the reciprocal of the modelopt weight scale.
    if hasattr(layer, "w13_weight_global_scale"):
        return 1.0 / layer.w13_weight_global_scale
    return layer.w13_weight_scale_2


def _nvfp4_activation_mults(layer):
    cfg = getattr(getattr(layer, "quant_method", None), "quant_config", None)
    if getattr(cfg, "use_per_token_activation", False):
        # Dynamic per-token scales: no static multiplier to read.
        return (torch.ones_like(layer.w13_input_scale, dtype=torch.float32),
                torch.ones_like(layer.w2_input_scale, dtype=torch.float32))
    if hasattr(layer, "w13_input_global_scale"):
        # compressed-tensors stores the multiplier where modelopt stores its
        # reciprocal.
        return layer.w13_input_global_scale, layer.w2_input_global_scale
    return 1.0 / layer.w13_input_scale, 1.0 / layer.w2_input_scale


def _pool_kernel_geometry(H, I, k, caps):
    SB = caps["stride_n"]
    PK = caps["packed_k_per_iter"]
    ITERS = 16
    NB_GATEUP, NB_DOWN = I // SB, H // SB
    total_iters = (H // PK) // ITERS
    NGK = next(cand for cand in (16, 8, 4, 2, 1)
               if total_iters % cand == 0
               and k * NB_GATEUP * cand <= 2048)
    return {"NB_GATEUP": NB_GATEUP, "NB_DOWN": NB_DOWN,
            "NGK": NGK, "KS": total_iters // NGK, "ITERS": ITERS}


def _pool_decode_rows(max_real_tokens, k, rows_per_token):
    # sizing vs coverage: a verify batch really carries max_real_tokens*
    # rows_per_token expert rows whether or not the draft rows are covered
    # (LK_VERIFY_RESIDENT only decides that); conflating them made the buffer
    # size decide coverage, and a DSPARK block overshot max_real_tokens -> pool
    # refused the batch, every expert ran on CPU.
    # The 8-draft floor exists because DSPARK width may still read 1 at init
    # while graph capture (no allocations allowed) needs the final size.
    max_rows_per_token = max(rows_per_token if rows_per_token > 1 else 1, 8)
    return max_real_tokens * k * max_rows_per_token, max_real_tokens * max_rows_per_token


def _pool_shared_grow(name, shape, dev, fill=0.0, dtype=torch.float32):
    """Grow (never shrink) one shared decode buffer.

    Every pooled layer shares these buffers and reads them back with ITS OWN
    geometry, so the only sound rule is: a later layer may raise any dimension,
    nobody may lower one, and every dimension must be checked. Comparing `rows`
    alone (what this did) let a layer with a wider `I`, a bigger `NGK` or a
    taller `H` write past the end of a buffer sized by the first layer; the
    shared shapes are per (H, I, k), and a draft is free to differ from the
    target (see DRAFT_I in lk_moe/tests/test_two_weight_types.py).
    """
    cur = getattr(FusedMoE, name, None)
    if cur is not None and all(c >= n for c, n in zip(cur.shape, shape)):
        return
    new = torch.zeros(shape, dtype=dtype, device=dev)
    if fill:
        new.fill_(fill)
    setattr(FusedMoE, name, new)


def _pool_alloc_shared(max_real_tokens, rows, gout_rows, H, I, NGK):
    # Sized from the concurrency limit: every decode batch is covered by
    # construction, no runtime growth path. A later layer may raise a dimension
    # (growth), never shrink one under an earlier layer; see _pool_shared_grow.
    dev = torch.cuda.current_device()
    if not hasattr(FusedMoE, "pool_hbuf"):
        FusedMoE._max_real_tokens = max_real_tokens
        FusedMoE.pool_stream = torch.cuda.Stream()
        try:
            from lk_moe.prefill_triton import TritonPrefill
            if TritonPrefill._pool_stream is None:
                TritonPrefill._pool_stream = FusedMoE.pool_stream
        except ImportError:
            # pre-2.9 wheel: the staging module is still prefill_staging and has
            # no pool-stream hook. Such a wheel has no pool GEMV either, so this
            # path is only reachable from a unit test -- it must not turn that
            # into an ImportError.
            pass
    _pool_shared_grow("pool_hbuf", (rows, 2 * I), dev)
    _pool_shared_grow("pool_gout", (gout_rows, H), dev)
    _pool_shared_grow("pool_hpart", (NGK, rows, 2 * I), dev)
    _pool_shared_grow("pool_gout_part", (rows, H), dev)
    _pool_shared_grow("pool_slot_tab", (rows,), dev,
                      fill=-1, dtype=torch.int32)
    _pool_shared_grow("pool_gathered_ids", (rows,), dev, dtype=torch.int32)
    _pool_shared_grow("pool_gathered_weights", (rows,), dev)


def _pool_rowmajor_swizzled_addrs(info):
    # fix-4a: row-major+swizzled pools merge gate+up into ONE w13 region, so
    # weight rows shift by row_base*kp while scale rows are placed by ABSOLUTE
    # row -- the up half swizzles row_base+row, carried as rb_up. Native pools
    # bake nothing.
    if bool(int(info.get("rowmajor_swizzled") or 0)):
        rb = [int(v) for v in info["rowmajor_swizzled_row_base"]]
        ckp = [int(v) for v in info["rowmajor_swizzled_kp"]]
        return ([int(info["weight_addr"][i]) + rb[i] * ckp[i] for i in range(3)],
                [int(v) for v in info["scale_addr"]], rb[1], "rowmajor_swizzled")
    return ([int(v) for v in info["weight_addr"]],
            [int(v) for v in info["scale_addr"]], 0, "native")


class FusedMoE(torch.nn.Module):
    """FusedMoE layer for MoE models.

    This layer contains both MergedColumnParallel weights (gate_up_proj /
    w13) and RowParallelLinear weights (down_proj/ w2).

    Note: Mixtral uses w1, w2, and w3 for gate, up, and down_proj. We
    copy that naming convention here and handle any remapping in the
    load_weights function in each model implementation.

    Args:
        num_experts: Number of experts in the model
        top_k: Number of experts selected for each token
        hidden_size: Input hidden state size of the transformer
        intermediate_size: Intermediate size of the experts
        params_dtype: Data type for the parameters.
        reduce_results: Whether to apply all_reduce on the output of the layer
        quant_config: Quantization configuration.
        quant_method: Explicit quant method, overriding selection from quant_config.
        inplace: suggestion to compute inplace (modify input activation).
        enable_qwen35_fp8_deferred_finalize: Whether this concrete Qwen3.5
            layer may expose FlashInfer's block-FP8 deferred MoE output.
    """

    # True on shared-expert FusedMoE subclasses (e.g. Inkling's sink); lets
    # backend resolution distinguish them from routed experts.
    is_shared_fused_moe = False

    # Attached by quant methods for a quantized MoE layer; see LinearBase.scheme.
    scheme = None

    _skip_aiter_moe_shuffle: bool = False

    # Defaults for the lk_moe block that __init__ installs. Instances built without
    lk_moe = None
    lk_moe_config = None
    lk_weight_format = ""
    model_type = "main"
    is_gpu_resident_layer = True
    is_gpu_prefill_layer = False
    is_pool_layer = False
    route_probe = False
    pool_det_split = False
    pool_publish_age = False
    pool_split_probe = False
    mbox_split = False
    _pool_verify_all_rows = False

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        layer_id: int,
        top_k: Optional[int] = None,
        num_fused_shared_experts: int = 0,
        params_dtype: Optional[torch.dtype] = None,
        reduce_results: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        serves_fused_mxfp4: bool = True,
        prefix: str = "",
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        use_presharded_weights: bool = False,
        inplace: bool = True,
        no_combine: bool = False,
        routed_scaling_factor: Optional[float] = None,
        gemm1_alpha: Optional[float] = None,
        gemm1_beta: Optional[float] = None,
        gemm1_clamp_limit: Optional[float] = None,
        swiglu_limit: Optional[float] = None,
        use_weight_loader_fused: bool = False,
        with_bias=False,
        routing_method_type: Optional[RoutingMethodType] = None,
        is_gated: bool = True,
        gate_up_interleaved: bool = True,
        enable_qwen35_fp8_deferred_finalize: bool = False,
        quant_method: Optional[FusedMoEMethodBase] = None,
        uses_expert_location: bool = True,
        allow_fp8_blockwise_tail: bool = False,
    ):
        super().__init__()
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()

        self.params_dtype = params_dtype
        # False for a model whose loader keeps compressed-tensors' `weight_packed`
        # expert names; Mxfp4MoEMethod's fused `w13_weight`/`w2_weight` cannot
        # serve those, so such a model routes to a compressed-tensors MoE scheme.
        self.serves_fused_mxfp4 = serves_fused_mxfp4
        self.layer_name = prefix
        self.layer_id = layer_id
        self.is_draft = get_flags().moe.in_speculative_scope
        self.uses_expert_location = uses_expert_location and not self.is_draft
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.with_bias = with_bias
        self.num_fused_shared_experts = num_fused_shared_experts
        self.allow_fp8_blockwise_tail = allow_fp8_blockwise_tail

        self.enable_flashinfer_cutlass_moe = (
            get_moe_runner_backend().is_flashinfer_cutlass()
        )
        self.moe_ep_size = get_parallel().moe_ep_size
        self.moe_ep_rank = get_parallel().moe_ep_rank
        self.moe_tp_size = get_parallel().moe_tp_size
        self.moe_tp_rank = get_parallel().moe_tp_rank

        # For fused shared experts, DeepEP-class and MegaMOE backends use
        # per-rank physical shared slots, while other backends keep fused
        # shared experts as global shared slots. When fusion is disabled,
        # num_fused_shared_experts is 0 and no shared slots are added here.
        if has_per_rank_fused_shared_slots(num_fused_shared_experts):
            num_shared_slots = num_fused_shared_experts * self.moe_ep_size
        else:
            num_shared_slots = num_fused_shared_experts

        self._num_global_routed = num_experts - num_shared_slots
        if get_exec().moe.ep_join_mode == "scale":
            storage_ep_size = get_parallel().elastic_ep_initial_size
            assert storage_ep_size is not None
            self._expert_storage_rank = (
                get_parallel().ep_join_rank_offset + self.moe_ep_rank
            )
        else:
            storage_ep_size = self.moe_ep_size
            self._expert_storage_rank = self.moe_ep_rank
        assert self._num_global_routed % storage_ep_size == 0
        self._num_local_routed = self._num_global_routed // storage_ep_size
        self.num_local_experts = self._num_local_routed + num_fused_shared_experts
        self._has_fused_shared = num_fused_shared_experts > 0
        # Set by the quant method when it repacks experts for MegaMoE.
        self._mega_moe_weights_built = False
        self._mega_moe_nvfp4 = False
        self._mega_moe_trtllm_layout = False
        # Read at construction: draft_model_build_scope applies the draft's own value.
        self._mega_moe_w4a4 = get_exec().moe.enable_w4a4_mxfp4_megamoe
        self._pending_fp8_shared_weights: dict[tuple[int, str], torch.Tensor] = {}
        self._pending_fp8_shared_scales: dict[tuple[int, str], torch.Tensor] = {}

        assert intermediate_size % self.moe_tp_size == 0
        self.intermediate_size_per_partition = intermediate_size // self.moe_tp_size
        self.reduce_results = reduce_results
        self.use_presharded_weights = use_presharded_weights

        self.use_flashinfer_trtllm_moe = (
            get_moe_runner_backend().is_flashinfer_trtllm()
            or get_moe_runner_backend().is_flashinfer_trtllm_routed()
        )
        # Unquantized BF16 LoRA uses DeepGEMM's resident weight layout.
        self.use_deep_gemm = (
            get_moe_runner_backend().is_deep_gemm()
            or get_moe_runner_backend().is_lora()
        )

        self.quant_config = quant_config
        self.use_flashinfer_mxfp4_moe = get_moe_runner_backend().is_flashinfer_mxfp4()
        # TODO maybe we should remove this `if`, since `Mxfp4MoEMethod` does another round-up logic
        # Keep the pre-round value: the mxfp4 SM90 CUTLASS post-load processor
        # needs to know which trailing K columns are padding, because the
        # loader never writes them and their scale entries keep the buffer's
        # _UE8M0_ONE fill.
        self.hidden_size_unpadded = hidden_size
        if (
            self.quant_config is not None
            and self.quant_config.get_name() == "mxfp4"
            and self.use_flashinfer_mxfp4_moe
        ):
            hidden_size = round_up(hidden_size, 256)
        self.hidden_size = hidden_size

        self.moe_runner_config = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=self.num_local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=self.intermediate_size_per_partition,
            layer_id=layer_id,
            top_k=top_k,
            num_fused_shared_experts=num_fused_shared_experts,
            params_dtype=params_dtype,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            inplace=inplace,
            no_combine=no_combine,
            routed_scaling_factor=routed_scaling_factor,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=gemm1_clamp_limit,
            swiglu_limit=swiglu_limit,
            is_gated=is_gated,
            routing_method_type=routing_method_type,
            gate_up_interleaved=gate_up_interleaved,
            layer=self,
        )

        self.quant_method = quant_method
        # The method whose weight layout the loader follows when quant_method wraps another
        # one (None: quant_method itself).
        self.weight_load_method = None
        server_args = get_server_args()
        kt_config = create_kt_config_from_server_args(server_args, layer_id)
        if kt_config is not None:
            if self.quant_method is not None:
                gpu_method = self.quant_method
            elif quant_config is not None:
                gpu_method = quant_config.get_quant_method(self, prefix)
            else:
                gpu_method = UnquantizedFusedMoEMethod()
            self.quant_method = KTEPWrapperMethod(gpu_method, kt_config)
        else:
            if self.quant_method is None and quant_config is not None:
                self.quant_method = quant_config.get_quant_method(self, prefix)
            if self.quant_method is None:
                self.quant_method = UnquantizedFusedMoEMethod(
                    self.use_flashinfer_trtllm_moe,
                    self.use_deep_gemm,
                )
            if get_exec().moe.enable_paged_experts:
                from sglang.srt.layers.moe.paged_experts import make_for_layer

                self.quant_method = make_for_layer(
                    layer=self, base_method=self.quant_method
                )
        # flashinfer_trtllm pads intermediate_size to a multiple of 128 here, except
        # NVFP4 which aligns it in create_weights
        if (
            self.use_flashinfer_trtllm_moe
            and not isinstance(self.quant_method, ModelOptNvFp4FusedMoEMethod)
            and self.intermediate_size_per_partition % 128 != 0
        ):
            self.intermediate_size_per_partition = round_up(
                self.intermediate_size_per_partition, 128
            )
        self.moe_runner_config.intermediate_size_per_partition = (
            self.intermediate_size_per_partition
        )

        _validate_hpc_ops_quant_method(self.quant_method)
        _validate_deepep_v2_quant_method(self.quant_method)
        if (
            get_moe_a2a_backend().is_deepep_v2()
            and isinstance(self.quant_method, Fp8MoEMethod)
            and self.quant_method.use_mxfp8
        ):
            self.moe_runner_config.silu_mul_keep_fp32 = model_requires_fp32_silu_mul(
                process_model_config().hf_config
            )
        nvfp4_deferred = envs.SGLANG_ENABLE_MOE_DEFERRED_FINALIZE.get() and isinstance(
            self.quant_method, ModelOptNvFp4FusedMoEMethod
        )
        qwen35_fp8_deferred = (
            enable_qwen35_fp8_deferred_finalize
            and isinstance(self.quant_method, Fp8MoEMethod)
            and self.quant_method.block_quant
        )
        # Packed NVFP4 experts on the routed TRT-LLM runner also return the
        # do_finalize=False triple; their compressed-tensors method holds the scheme.
        packed_nvfp4_routed_deferred = (
            isinstance(self.quant_method, CompressedTensorsFusedMoEMethod)
            and isinstance(self.scheme, MiniMaxM3Nvfp4MoE)
            and self.scheme.use_flashinfer_trtllm
        )
        qwen4_bf16_deferred = (
            isinstance(self.quant_method, UnquantizedFusedMoEMethod)
            and params_dtype == torch.bfloat16
            and hidden_size == 2560
            and num_experts == 512
            and top_k == 10
        )
        self.supports_deferred_finalize = False

        self.max_running_requests = server_args.max_running_requests
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens

        # The ONE forward width (super-mix prefill): both the MoE and dense take this
        self.max_num_batched_tokens = get_forward_token_width(
            server_args.chunked_prefill_size)
        self.speculative_dspark_block_size = server_args.speculative_dspark_block_size
        self.max_num_seqs = self._get_max_num_seqs() 
        self.gpu_prefill_min_tokens = get_gpu_prefill_min_tokens()
     
        
        self.prefill_wave_experts = get_prefill_wave_experts()
        self.prefill_d_slots = get_prefill_d_slots()
        self.lk_moe = None
        self.lk_weight_format = ""
        self.lk_moe_config = None 
        self.model_type = get_model_type_from_layer_name(self.layer_name)


        self.is_gpu_resident_layer = is_lk_moe_gpu_resident_layer(self.layer_id, self.model_type)
        self.is_gpu_prefill_layer = is_lk_gpu_prefill_enabled()
        
 
        if is_lk_pool_enabled() and not self.is_gpu_resident_layer:
            regist_lk_pool_member(self.layer_name, self.model_type)
        self.is_pool_layer = is_lk_pool_layer(self.layer_name)
        self.route_probe = lk_route_probe_enabled()
        self.pool_det_split = is_lk_pool_det_split()
        self.pool_split_probe = is_lk_pool_split_probe()
        self.mbox_split = is_pool_mbox_split()
        self._pool_verify_all_rows = get_verify_resident()
        # Per-layer stream-order event for the mailbox doorbell/join split;
        # lazily created on the first eager step. A layer first seen inside
        # capture keeps None and stays unsplit.
        self._pool_join_ev = None

        self._gpu_prefill_driver = None
        self._pool_layer_info = None
   
        self.cpu_prefill_group_max_len = self.get_cpu_prefill_group_max_len()
        # The architecture is on ServerArgs only once the model config is resolved, so a
        # layer built without a server falls back to upstream's behaviour for both knobs.
        model_config = getattr(server_args, "_model_config", None)
        hf_config = getattr(model_config, "hf_config", None)
        model_arch = (getattr(hf_config, "architectures", None) or [None])[0]
        self.check_nan_in_output = (model_arch in ["MiniMaxM2ForCausalLM", "Step3p5ForCausalLM", "KimiK25ForConditionalGeneration"])
        self.has_gate_proj  = not (model_arch == "NemotronHForCausalLM")
        
        
         
        self.activation_type = 0  # silu
        if activation == "swigluoai":
            self.activation_type = 1  # swigluoai
        elif not self.has_gate_proj:
            self.activation_type = 2  # relu2
            
        self.swiglu_limit = swiglu_limit

        self.quant_method.create_weights(
            layer=self,
            num_experts=self.num_local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=self.intermediate_size_per_partition,
            params_dtype=params_dtype,
            weight_loader=(
                self.weight_loader
                if not use_weight_loader_fused
                else self.weight_loader_fused
            ),
            with_bias=with_bias,
            moe_intermediate_size=intermediate_size,
        )

        _validate_gluon_quant_method(self, self.quant_method)
        self.quant_method.create_moe_runner(self, self.moe_runner_config)
        self.runner_backend = self.quant_method.get_moe_runner_backend(self)
        self.moe_runner_config.runner_backend = self.runner_backend
        self._set_runner_flags()
        self.supports_deferred_finalize = (
            self.runner_backend is not None
            and self.runner_backend.is_flashinfer_trtllm()
            and (nvfp4_deferred or qwen35_fp8_deferred or qwen4_bf16_deferred)
        ) or packed_nvfp4_routed_deferred
        # The routed kernel defers the same way; the standard dispatcher passes
        # the deferred triple through, an A2A combine cannot.
        self.supports_routed_deferred_finalize = (
            self.runner_backend is not None
            and self.runner_backend.is_flashinfer_trtllm_routed()
            and nvfp4_deferred
            and get_moe_a2a_backend().is_none()
            # No deferred consumer rescales, so the top-k weights must carry it.
            and _fuses_routed_scaling_factor_in_topk(
                self.quant_method, self.runner_backend
            )
        )
        global _deferred_finalize_info_logged
        if not _deferred_finalize_info_logged:
            _deferred_finalize_info_logged = True
            deferred_finalize_supported = (
                self.supports_deferred_finalize
                or self.supports_routed_deferred_finalize
            )
            logging.getLogger(__name__).debug(
                "FlashInfer TRTLLM MoE deferred finalize is "
                f"{'enabled' if deferred_finalize_supported else 'disabled'} "
                f"(moe_runner_backend={self.runner_backend}, "
                f"quant_method={type(self.quant_method).__name__})."
            )

        self.dispatcher = create_moe_dispatcher(
            self.moe_runner_config, quant_method=self.quant_method
        )
        # Dispatchers are not nn.Modules, so they cannot register their own
        # buffers; the AITER expert mask would not survive a memory-saver resume.
        expert_mask = getattr(self.dispatcher, "expert_mask_gpu", None)
        if expert_mask is not None:
            self.register_buffer("expert_mask_gpu", expert_mask, persistent=False)
        self._use_ascend_fuseep = get_moe_a2a_backend().is_ascend_fuseep()
        # Expose swigluoai alpha/clamp on the layer so deepep's W8A8 apply
        # (apply_without_routing_weights) picks swiglu_oai_quant instead of plain
        # npu_swiglu. fuseep injects these via fuseep_activation (aclnnFusedDeepMoe
        # internal); deepep reads them here via getattr(layer, "swiglu_alpha").
        # Default None (no-op for non-swigluoai models).
        self.swiglu_alpha = gemm1_alpha
        self.swiglu_clamp_limit = gemm1_clamp_limit

        if self.use_flashinfer_trtllm_moe:
            self.moe_runner_config.inplace = False

        self.should_fuse_routed_scaling_factor_in_topk = (
            _fuses_routed_scaling_factor_in_topk(self.quant_method, self.runner_backend)
        )

        self.routing_method_type = self.quant_method.get_moe_routing_method_type(
            self, routing_method_type
        )
        self.moe_runner_config.routing_method_type = self.routing_method_type

        # overlap args
        self.down_gemm_overlap_args: Optional[DownGemmOverlapArgs] = None
        self.meta_overlap_args: Optional[dict] = None

        self._dwdp_bound = False

        self.runner = self.quant_method.runner

    def _set_runner_flags(self) -> None:
        backend = self.runner_backend
        self.enable_flashinfer_cutlass_moe = (
            backend is not None and backend.is_flashinfer_cutlass()
        )
        self.use_flashinfer_mxfp4_moe = (
            backend is not None and backend.is_flashinfer_mxfp4()
        )
        self.use_deep_gemm = backend is not None and backend.is_deep_gemm()
        self.use_flashinfer_trtllm_moe = backend is not None and (
            backend.is_flashinfer_trtllm() or backend.is_flashinfer_trtllm_routed()
        )

    @property
    def num_global_routed_experts(self) -> int:
        return self._num_global_routed

    def bind_full_expert_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        """Rebind this layer's expert weight tensors to externally provided
        full [num_experts, ...] tensors and collapse its EP view to a single
        rank that owns every routed expert (ep_size=1, no expert remapping).

        Callers are weight-replication schemes that materialize all expert
        weights locally after load time (e.g. DWDP's composite-VA prefetch).
        """
        self.moe_ep_size = 1
        self.moe_ep_rank = 0
        self._num_local_routed = self._num_global_routed
        self.num_local_experts = self.num_experts
        self.moe_runner_config.num_local_experts = self.num_local_experts

        self.dispatcher.moe_ep_size = 1
        self.dispatcher.moe_ep_rank = 0
        self.dispatcher.num_local_experts = self.num_local_experts
        self.dispatcher.num_local_routed_experts = self._num_local_routed
        self.dispatcher.local_expert_mapping = None
        self.dispatcher.expert_mask_gpu = None

        for name, tensor in weights.items():
            self.replace_expert_tensor(name, tensor)

        self._dwdp_bound = True

    def named_per_expert_tensors(
        self, num_local_experts: int
    ) -> List[Tuple[str, torch.Tensor]]:
        """Expert-sharded side tensors (dim0 == num_local_experts): quant
        scales, alphas, biases. Excludes the main w13/w2 expert weights."""
        found: Dict[str, torch.Tensor] = {}
        for name, param in self._parameters.items():
            if param is not None:
                found[name] = param.data
        for name, buf in self._buffers.items():
            if buf is not None and name not in found:
                found[name] = buf
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor) and name not in found:
                found[name] = value
        return [
            (name, tensor)
            for name, tensor in sorted(found.items())
            if name not in ("w13_weight", "w2_weight")
            and tensor.ndim > 0
            and tensor.shape[0] == num_local_experts
        ]

    def replace_expert_tensor(self, name: str, tensor: torch.Tensor) -> None:
        param = self._parameters.get(name)
        if param is not None:
            param.data = tensor
        else:
            setattr(self, name, tensor)

    @cached_property
    def use_padded_loading(self) -> bool:
        # This handles the case where the loaded weights are smaller than the padded expert_data
        # Use narrow_padded_param_and_loaded_weight for:
        # 1. CPU (always)
        # 2. GPU with flashinfer_trtllm padding (intermediate_size padded to 128, or 64 for gated NVFP4)
        # 3. GPU with Aiter padding
        aiter_padded = (
            _use_aiter
            and hasattr(self, "w2_weight")
            and getattr(self.w2_weight, "weight_padded", False)
        )

        return _is_cpu or self.use_flashinfer_trtllm_moe or aiter_padded or is_lk_moe_feature_enabled()

    def _load_per_tensor_weight_scale(
        self,
        shard_id: str,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        expert_id: int,
    ):
        param_data = param.data
        # for per tensor weight quantization
        if shard_id in ("w1", "w3"):
            # We have to keep the weight scales of w1 and w3 because
            # we need to re-quantize w1/w3 weights after weight loading.
            idx = 0 if shard_id == "w1" else 1
            if self.moe_runner_config.is_gated:
                param_data[expert_id][idx] = loaded_weight
            else:
                param_data[expert_id] = loaded_weight
        # If we are in the row parallel case (down_proj)
        elif shard_id == "w2":
            param_data[expert_id] = loaded_weight

    def _load_model_weight_or_group_weight_scale(
        self,
        shard_dim: int,
        expert_data: torch.Tensor,
        shard_id: str,
        loaded_weight: torch.Tensor,
        is_bias: bool = False,
        load_full_w2: bool = False,
    ):
        # Load grouped weight scales for group quantization
        # or model weights
        if shard_id == "w2":
            self._load_w2(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                is_bias=is_bias,
                load_full=load_full_w2,
            )
        elif shard_id in ("w1", "w3", "w13"):
            self._load_w13(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                is_bias=is_bias,
            )

    def _load_per_channel_weight_scale(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
    ):
        # for per channel weight quantization
        if shard_id == "w2":
            loaded_weight = _maybe_copy_weight_view_before_h2d(loaded_weight)
            expert_data.copy_(loaded_weight)
        elif shard_id in ("w1", "w3"):
            self._load_w13(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
            )

    def _load_w13(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        is_bias: bool = False,
    ):
        # Index the loaded weight for tp sharding.
        # gate_up_proj: "MergedColumnParallel", so tp sharding on output_dim
        assert shard_id in {"w1", "w3", "w13"}

        if is_bias:
            # if this weight is a bias, the last dimension must be the sharded dimension
            shard_dim = -1

        if shard_id in {"w1", "w3"} and self.moe_runner_config.is_gated:
            # non-fused version
            shard_size = expert_data.shape[shard_dim] // 2
        elif shard_id in {"w13"} or (
            shard_id in {"w1", "w3"} and not self.moe_runner_config.is_gated
        ):
            # fused version
            shard_size = expert_data.shape[shard_dim]
        else:
            raise NotImplementedError

        # Narrow parameter and load.
        # w1, gate_proj: Load into first logical weight of w13.
        # w3, up_proj: Load into second logical weight of w13.
        # trtllm cutlass kernel assumes differently
        switch_w13 = getattr(
            _weight_layout_method(self),
            "load_up_proj_weight_first",
            False,
        )
        # A pool-staged expert is filled in the pool's own layout, so the w1/w3 swap the
        # device kernels want does not apply - and no pool at all means the swap does.
        if is_lk_pool_layer(getattr(self, "layer_name", "")):
            switch_w13 = False
        if (
            (switch_w13 and shard_id == "w1") or (not switch_w13 and shard_id == "w3")
        ) and self.moe_runner_config.is_gated:
            start = shard_size
        else:
            start = 0

        if self.use_padded_loading:
            if _is_cpu and is_bias:
                shard_dim = 1
            weight_start = shard_size * self.moe_tp_rank
            # Pre-sharded CPU weights are rank-local; do not apply the TP offset again.
            if _is_cpu and self.use_presharded_weights:
                weight_start = 0
            expert_data, loaded_weight = narrow_padded_param_and_loaded_weight(
                expert_data,
                loaded_weight,
                start,
                weight_start,
                shard_dim,
                shard_size,
                not self.use_presharded_weights,
            )
        else:
            if not self.use_presharded_weights:
                # When the buffer is padded (e.g., MXFP4 SM100 rounds
                # intermediate up to 256), shard_size from the buffer may
                # exceed the checkpoint's per-TP slice.  Derive the actual
                # shard size from the loaded weight so we index correctly.
                loaded_shard_size = loaded_weight.shape[shard_dim] // self.moe_tp_size
                loaded_weight = loaded_weight.narrow(
                    shard_dim, loaded_shard_size * self.moe_tp_rank, loaded_shard_size
                )

            expert_data = expert_data.narrow(shard_dim, start, shard_size)

        loaded_weight = _maybe_copy_weight_view_before_h2d(loaded_weight)
        # loaded_weight may be smaller than expert_data along shard_dim when
        # the buffer is padded. Initialize padding even if a runner fallback
        # disabled use_padded_loading. Rank-mismatched tensors (bias / scalar
        # scales) don't carry shard_dim; they keep the plain broadcast copy.
        if (
            loaded_weight.dim() == expert_data.dim()
            and shard_dim < expert_data.dim()
            and loaded_weight.shape[shard_dim] < expert_data.shape[shard_dim]
        ):
            loaded_size = loaded_weight.shape[shard_dim]
            expert_data.narrow(
                shard_dim, loaded_size, expert_data.shape[shard_dim] - loaded_size
            ).zero_()
            expert_data.narrow(shard_dim, 0, loaded_size).copy_(loaded_weight)
        else:
            expert_data.copy_(loaded_weight)

    def _load_w2(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        is_bias: bool = False,
        load_full: bool = False,
    ):
        """Load w2 weights for down projection.

        Args:
            expert_data: The expert data tensor to load into
            shard_dim: The dimension to shard along
            shard_id: The shard ID (must be "w2")
            loaded_weight: The weight tensor to load from
            load_full: Whether to load the complete w2 tensor without TP sharding.
        """
        if not isinstance(expert_data, torch.Tensor) or not isinstance(
            loaded_weight, torch.Tensor
        ):
            raise ValueError("expert_data and loaded_weight must be torch.Tensor")

        if (
            self.quant_config is not None
            and "modelopt" in self.quant_config.get_name()
            and (expert_data.dim() != 2 or loaded_weight.dim() != 2)
        ):
            raise ValueError(
                f"Expected 2D tensors, got expert_data shape {expert_data.shape} and loaded_weight shape {loaded_weight.shape}"
            )

        if shard_id != "w2":
            raise ValueError(f"shard_id must be 'w2', got {shard_id}")

        # Index the loaded weight for tp sharding.
        # down_proj: "RowParallel" so tp sharding on input_dim
        # Narrow parameter and load.
        if is_bias:
            # this expert_data is a bias, not weight,
            # for w2_weight_bias in TP, it does not need to be sharded
            shard_size = expert_data.shape[-1]
        else:
            # this parameter is a weight matrix
            # for w2 in TP, it shards the input_features, i.e., shard_dim=2
            shard_size = expert_data.shape[shard_dim]

        if not load_full:
            if self.use_padded_loading:
                if _is_cpu and is_bias:
                    shard_dim = 1
                weight_start = shard_size * self.moe_tp_rank
                # Pre-sharded CPU weights are rank-local; do not apply the TP offset again.
                if _is_cpu and self.use_presharded_weights:
                    weight_start = 0
                expert_data, loaded_weight = narrow_padded_param_and_loaded_weight(
                    expert_data,
                    loaded_weight,
                    0,  # param_data_start
                    weight_start,
                    shard_dim,
                    shard_size,
                    not self.use_presharded_weights,
                )
            elif not is_bias and not self.use_presharded_weights:
                # Derive shard size from the loaded weight so padded buffers
                # do not cause out-of-bounds indexing into the checkpoint.
                loaded_shard_size = loaded_weight.shape[shard_dim] // self.moe_tp_size
                loaded_weight = loaded_weight.narrow(
                    shard_dim, loaded_shard_size * self.moe_tp_rank, loaded_shard_size
                )

        # w2, down_proj: Load into only logical weight of w2.
        loaded_weight = _maybe_copy_weight_view_before_h2d(loaded_weight)
        # loaded_weight may be smaller than expert_data along shard_dim when
        # the buffer is padded. Zero the untouched tail before copying the
        # leading slice. See the rank-mismatch note in _load_w13.
        if (
            loaded_weight.dim() == expert_data.dim()
            and shard_dim < expert_data.dim()
            and loaded_weight.shape[shard_dim] < expert_data.shape[shard_dim]
        ):
            loaded_size = loaded_weight.shape[shard_dim]
            expert_data.narrow(
                shard_dim, loaded_size, expert_data.shape[shard_dim] - loaded_size
            ).zero_()
            expert_data.narrow(shard_dim, 0, loaded_size).copy_(loaded_weight)
        else:
            expert_data.copy_(loaded_weight)

    def _maybe_load_bf16_shared_expert_as_fp4(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        shard_id: str,
        expert_id: int,
        shard_dim: int,
    ) -> bool:
        """Quantize an unquantized fused shared expert into its FP4 slot.

        Some FP4 checkpoints exclude the shared expert body from quantization,
        so it arrives in the model dtype while the routed experts it is fused
        with are already packed FP4.  It is quantized here, after the expert id
        has been mapped to a local slot, so that the TP sharding and padding
        below stay shared with the routed experts.

        A rank only sees its own shard, but it still reproduces what an
        offline-quantized checkpoint would carry: the tensor is quantized whole
        and sharded afterwards, and MX blocks run along K, which TP either
        leaves intact (gate/up) or splits at a multiple of the block size
        (down).
        """
        scheme = getattr(self, "scheme", None)
        if (
            not self._has_fused_shared
            or expert_id < self._num_local_routed
            or not getattr(scheme, "quantize_shared_expert_online", False)
            or loaded_weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return False

        weight_param = self.w2_weight if shard_id == "w2" else self.w13_weight
        if param is not weight_param:
            return False

        if shard_id not in ("w1", "w2", "w3"):
            # make_expert_params_mapping_fused emits "w13" for a checkpoint that
            # ships gate and up already concatenated, which this cannot convert:
            # the helpers below place one half of w13 at a time.  Returning False
            # would hand the unquantized tensor to the normal loader, which
            # copies it into the packed FP4 buffer and serves garbage with
            # nothing raised, so refuse loudly instead.  Unreachable from the
            # Qwen3.5/Qwen3.8 checkpoints the gate admits today, which use the
            # unfused mapping; it is here for the next model that does not.
            raise ValueError(
                f"Quantizing the shared expert at load time supports the w1, w2 "
                f"and w3 shards, not the pre-fused {shard_id!r}. Drop "
                f"--enforce-shared-experts-fusion to serve this checkpoint with "
                f"a standalone shared expert."
            )

        scale_param = (
            self.w2_weight_scale if shard_id == "w2" else self.w13_weight_scale
        )

        fp4_weight, fp4_scale = scheme.quantize_shared_expert(
            loaded_weight, self._load_device
        )
        self._load_model_weight_or_group_weight_scale(
            shard_dim=shard_dim,
            expert_data=weight_param.data[expert_id],
            shard_id=shard_id,
            loaded_weight=fp4_weight,
        )
        self._load_model_weight_or_group_weight_scale(
            shard_dim=shard_dim,
            expert_data=scale_param.data[expert_id],
            shard_id=shard_id,
            loaded_weight=fp4_scale,
        )
        return True

    def _maybe_load_fp8_shared_expert_as_fp4(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        shard_dim: int,
    ) -> bool:
        if (
            not self._has_fused_shared
            or expert_id < self._num_local_routed
            or self.quant_config is None
            or not getattr(self.quant_config, "is_fp4_experts", False)
            or shard_id not in ("w1", "w2", "w3")
        ):
            return False

        is_weight = (
            "weight" in weight_name
            and "scale" not in weight_name
            and loaded_weight.dtype == torch.float8_e4m3fn
        )
        is_scale = "weight_scale_inv" in weight_name and loaded_weight.dtype in (
            torch.float8_e8m0fnu,
            torch.float32,
        )
        if not is_weight and not is_scale:
            return False

        weight_param = self.w2_weight if shard_id == "w2" else self.w13_weight
        scale_param = (
            self.w2_weight_scale_inv if shard_id == "w2" else self.w13_weight_scale_inv
        )
        if param is not weight_param and param is not scale_param:
            return False

        key = (expert_id, shard_id)
        if is_weight:
            fp8_weight = loaded_weight
            fp8_scale = self._pending_fp8_shared_scales.pop(key, None)
            if fp8_scale is None:
                self._pending_fp8_shared_weights[key] = loaded_weight
                return True
        else:
            fp8_weight = self._pending_fp8_shared_weights.pop(key, None)
            fp8_scale = loaded_weight
            if fp8_weight is None:
                self._pending_fp8_shared_scales[key] = loaded_weight
                return True

        logging.getLogger(__name__).warning_once(
            "Loading FP8 shared expert weights into FP4 fused MoE weights. "
            "The shared expert is quantized at load time and may differ "
            "slightly from a checkpoint that stores shared experts directly "
            "in FP4."
        )

        weight_block_size = getattr(self.quant_config, "weight_block_size", None)
        if weight_block_size is None:
            raise ValueError(
                "Loading FP8 shared expert weights into FP4 fused MoE weights "
                "requires block-FP8 weight_block_size."
            )
        fp4_weight, fp4_scale = quantize_block_fp8_weight_to_mxfp4(
            fp8_weight, fp8_scale, weight_block_size
        )

        weight_data = weight_param.data[expert_id]
        scale_data = scale_param.data[expert_id]
        self._load_model_weight_or_group_weight_scale(
            shard_dim=shard_dim,
            expert_data=weight_data,
            shard_id=shard_id,
            loaded_weight=fp4_weight,
        )
        self._load_model_weight_or_group_weight_scale(
            shard_dim=shard_dim,
            expert_data=scale_data,
            shard_id=shard_id,
            loaded_weight=fp4_scale,
        )
        return True

    def _load_single_value(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, expert_id: int
    ):
        param_data = param.data

        # Input scales can be loaded directly and should be equal.
        param_data[expert_id] = loaded_weight

    def _load_g_idx(
        self,
        shard_id: str,
        expert_data: torch.Tensor,
        shard_dim: int,
        loaded_weight: torch.Tensor,
    ):
        if shard_id == "w2":
            self._load_w2(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
            )
        else:
            assert shard_id in ("w1", "w3")
            expert_data.copy_(loaded_weight)

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        start_idx = self._expert_storage_rank * self._num_local_routed
        end_idx = start_idx + self._num_local_routed
        if start_idx <= expert_id < end_idx:
            return expert_id - start_idx
        elif self._has_fused_shared and expert_id >= self._num_global_routed:
            return expert_id - self._num_global_routed + self._num_local_routed
        else:
            return -1

    def _local_routed_expert_ids(self, physical_expert_ids: List[int]) -> List[int]:
        start_idx = self._expert_storage_rank * self._num_local_routed
        end_idx = start_idx + self._num_local_routed
        return [i for i in physical_expert_ids if start_idx <= i < end_idx]

    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: Optional[int],
    ) -> None:
        # if expert_id is None, then
        # all the experts are loaded at the same time
        if (
            expert_id is None
            and self.quant_config is not None
            and self.quant_config.get_name() == "mxfp4"
            and self.quant_config.is_static_cfg()
        ):
            if "bias" in weight_name:
                dim1 = loaded_weight.shape[1]
                param.data[:, :dim1].copy_(loaded_weight)
            else:
                dim1 = loaded_weight.shape[1]
                dim2 = loaded_weight.shape[2]
                param.data[:, :dim1, :dim2].copy_(loaded_weight)
            return

        for local_expert_id in self._weight_loader_expert_ids(param, expert_id):
            self._weight_loader_impl(
                param=param,
                loaded_weight=loaded_weight,
                weight_name=weight_name,
                shard_id=shard_id,
                expert_id=local_expert_id,
            )

    def _weight_loader_expert_ids(self, param: torch.nn.Parameter, expert_id: int):
        """Resolve destinations before online loaders allocate a source tensor."""
        global_expert_location_metadata = (
            get_global_expert_location_metadata() if self.uses_expert_location else None
        )
        if global_expert_location_metadata is None:
            if not getattr(param, "_sglang_require_global_experts", False):
                expert_id = self._map_global_expert_id_to_local_expert_id(expert_id)
                if expert_id == -1:
                    return
            yield expert_id
            return

        require_global_experts = getattr(param, "_sglang_require_global_experts", False)
        shared_expert_id = (
            expert_id - global_expert_location_metadata.num_logical_experts
            if self._has_fused_shared and expert_id is not None
            else -1
        )
        if 0 <= shared_expert_id < self.num_fused_shared_experts:
            # Checkpoint shared experts start after logical routed experts, while
            # local fused MoE weights store them after physical routed experts.
            if require_global_experts and uses_per_rank_fused_shared_slots():
                physical_expert_ids = [
                    rank * self.num_local_experts
                    + self._num_local_routed
                    + shared_expert_id
                    for rank in range(self.moe_ep_size)
                ]
            else:
                physical_expert_ids = [self._num_global_routed + shared_expert_id]
        else:
            physical_expert_ids = (
                global_expert_location_metadata.logical_to_all_physical(
                    self.layer_id, expert_id, require_global_experts
                )
            )
            if not require_global_experts:
                # Before the local mapping: after an elastic EP scale-up, another rank's
                # routed slot can lie past _num_global_routed and map to the shared slot.
                physical_expert_ids = self._local_routed_expert_ids(physical_expert_ids)

        for expert_id in physical_expert_ids:
            # Expert IDs are local unless this parameter explicitly requires
            # global expert storage. Preserve EPLB replicas and shared slots.
            if not getattr(param, "_sglang_require_global_experts", False):
                expert_id = self._map_global_expert_id_to_local_expert_id(expert_id)
                if expert_id < 0 or expert_id >= self.num_local_experts:
                    continue
            if isinstance(self.quant_method, KTEPWrapperMethod):
                if self.quant_method.num_gpu_experts != -1:
                    if expert_id >= self.quant_method.num_gpu_experts:
                        continue
            yield expert_id

    def _load_gguf_weight(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        shard_id: str,
        expert_id: int,
    ) -> bool:
        """Handle GGUF weight loading.

        Args:
            param: The parameter to load the weight into.
            loaded_weight: The weight tensor to load.
            shard_id: The shard ID (w1, w2, or w3).
            expert_id: The expert ID.

        Returns:
            True if the weight was handled as a GGUF weight, False otherwise.
        """
        is_gguf_weight = getattr(param, "is_gguf_weight", False)
        is_gguf_weight_type = getattr(param, "is_gguf_weight_type", False)

        if is_gguf_weight_type:
            # Store weight type for this expert
            param.weight_type = loaded_weight.item()
            return True

        if is_gguf_weight:
            output_dim = getattr(param, "output_dim", None)
            if self.moe_tp_size > 1:
                if shard_id in ["w1", "w3", "w2"] and output_dim == 0:
                    shard_size = loaded_weight.size(0) // self.moe_tp_size
                    start_idx = self.moe_tp_rank * shard_size
                    loaded_weight = loaded_weight.narrow(
                        0, start_idx, shard_size
                    ).clone()

            # Store in data_container with expert/shard info
            if not hasattr(param, "expert_data_map"):
                param.expert_data_map = {}

            key = (expert_id, shard_id)
            param.expert_data_map[key] = loaded_weight
            param.data_container.append(loaded_weight)
            return True

        return False

    def _weight_loader_impl(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
    ) -> None:
        # Special case for GGUF weights
        if self._load_gguf_weight(param, loaded_weight, shard_id, expert_id):
            return

        # compressed-tensors checkpoints with packed weights are stored flipped
        # TODO (mgoin): check self.quant_method.quant_config.quant_format
        # against known CompressionFormat enum values that have this quality
        method = _weight_layout_method(self)
        if self.scheme is not None:
            method = self.scheme
        if method.__class__.__name__ == "KTEPWrapperMethod":
            method = method.gpu_method

        # For flashinfer TRT-LLM BF16 path, process_weights_after_loading reshapes
        # expert weights into block layout. During weight update, we must restore
        # canonical load-time shapes before copying checkpoint tensors.
        if isinstance(method, UnquantizedFusedMoEMethod):
            method.maybe_restore_flashinfer_trtllm_bf16_weight_shape_for_load(
                layer=self,
                param=param,
                weight_name=weight_name,
            )
        elif isinstance(method, Fp8MoEMethod) and (self.use_flashinfer_trtllm_moe):
            # Drop the GPU mxfp8 shuffle-index cache on every reload for mxfp8 trtllm, trtllm_routed
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                clear_mxfp8_shuffle_index_cache,
            )

            clear_mxfp8_shuffle_index_cache()

        loaded_weight = (
            loaded_weight.t().contiguous()
            if (
                method.__class__.__name__
                in [
                    "CompressedTensorsWNA16MarlinMoE",
                    "CompressedTensorsWNA16MoE",
                    "CompressedTensorsWNA16TritonMoE",
                ]
            )
            and "zero" not in weight_name
            else loaded_weight
        )

        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"shard_id must be ['w1','w2','w3'] but got {shard_id}.")

        # ModelOpt NVFP4 reorders weights and block scales in _load_w13;
        # its per-tensor global scales retain the logical [gate, up] order.
        # These other methods also reorder their per-tensor scales.
        if self.use_flashinfer_trtllm_moe and (
            isinstance(method, Fp8MoEMethod)
            or isinstance(method, UnquantizedFusedMoEMethod)
            or isinstance(method, CompressedTensorsMxInt4MoE)
        ):
            shard_id = {"w1": "w3", "w3": "w1", "w2": "w2"}[shard_id]

        WEIGHT_SCALE_SUPPORTED = [e.value for e in FusedMoeWeightScaleSupported]
        # Fetch the dim to shard the parameter/loaded weight
        # based on the shard id. This will be whatever
        # dimension intermediate_size is used.
        SHARD_ID_TO_SHARDED_DIM = {"w1": 0, "w2": 1, "w3": 0}

        expert_data = param.data[expert_id]

        # is_transposed: if the dim to shard the weight
        # should be flipped. Required by GPTQ, compressed-tensors
        # should be whatever dimension intermediate_size is
        is_transposed = getattr(param, "is_transposed", False)
        shard_dim = SHARD_ID_TO_SHARDED_DIM[shard_id]
        if is_transposed:
            shard_dim = int(not shard_dim)

        if self._maybe_load_bf16_shared_expert_as_fp4(
            param=param,
            loaded_weight=loaded_weight,
            shard_id=shard_id,
            expert_id=expert_id,
            shard_dim=shard_dim,
        ):
            return

        if self._maybe_load_fp8_shared_expert_as_fp4(
            param=param,
            loaded_weight=loaded_weight,
            weight_name=weight_name,
            shard_id=shard_id,
            expert_id=expert_id,
            shard_dim=shard_dim,
        ):
            return

        # Case input scale: input_scale loading is only supported for fp8
        if "input_scale" in weight_name:
            # INT4-FP8 (INT4 MoE Weight, FP8 Compute): Adjust input_scale for e4m3fnuz (AMD)
            if _is_hip and get_bool_env_var("SGLANG_INT4_WEIGHT"):
                loaded_weight = loaded_weight * 2.0

            # this is needed for compressed-tensors only
            loaded_weight = loaded_weight.to(param.data.device)

            if (
                (
                    "compressed" in method.__class__.__name__.lower()
                    or "w4afp8" in self.quant_config.get_name()
                )
                and (param.data[expert_id] != 1).any()
                and ((param.data[expert_id] - loaded_weight).abs() > 1e-5).any()
            ):
                raise ValueError(
                    "input_scales of w1 and w3 of a layer "
                    f"must be equal. But got {param.data[expert_id]} "
                    f"vs. {loaded_weight}"
                )

            self._load_single_value(
                param=param, loaded_weight=loaded_weight, expert_id=expert_id
            )
            return

        # Case g_idx
        if "g_idx" in weight_name:
            self._load_g_idx(
                shard_dim=0,
                shard_id=shard_id,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
            )
            return

        if "ModelOpt" in method.__class__.__name__:
            # Determine per-tensor weight scale patterns based on variant
            is_fp4_variant = isinstance(method, ModelOptNvFp4FusedMoEMethod)

            # FP4 uses "weight_scale_2" for per-tensor, FP8 uses "weight_scale" for per-tensor
            per_tensor_conditions = (
                "weight_scale_2" in weight_name
                if is_fp4_variant
                else "weight_scale" in weight_name
            ) or "input_scale" in weight_name

            if per_tensor_conditions:
                self._load_per_tensor_weight_scale(
                    shard_id=shard_id,
                    param=param,
                    loaded_weight=loaded_weight,
                    expert_id=expert_id,
                )
            elif "weight" in weight_name:
                self._load_model_weight_or_group_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    load_full_w2=getattr(param, "load_full_w2", False),
                )
            return

        # Case weight scales and zero_points
        if "scale" in weight_name or "zero" in weight_name or "offset" in weight_name:
            # load the weight scales and zp based on the quantization scheme
            # supported weight scales/zp can be found in
            # FusedMoeWeightScaleSupported
            # TODO @dsikka: once hardened, refactor to use vLLM Parameters
            # specific to each case
            quant_method = getattr(param, "quant_method", None)
            if quant_method == FusedMoeWeightScaleSupported.CHANNEL.value:
                # INT4-FP8 (INT4 MoE Weight, FP8 Compute): Adjust INT4 column-wise scaling number to e4m3fnuz (AMD)
                if _is_hip and get_bool_env_var("SGLANG_INT4_WEIGHT"):
                    loaded_weight = loaded_weight * 0.5

                self._load_per_channel_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                )
            elif quant_method in [
                FusedMoeWeightScaleSupported.GROUP.value,
                FusedMoeWeightScaleSupported.BLOCK.value,
            ]:
                self._load_model_weight_or_group_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    load_full_w2=getattr(param, "load_full_w2", False),
                )
            elif quant_method == FusedMoeWeightScaleSupported.TENSOR.value:
                # INT4-FP8 (INT4 MoE Weight, FP8 Compute): Adjust FP8 per-tensor scaling number for e4m3fnuz (AMD)
                if _is_hip and get_bool_env_var("SGLANG_INT4_WEIGHT"):
                    loaded_weight = loaded_weight * 2.0

                self._load_per_tensor_weight_scale(
                    shard_id=shard_id,
                    param=param,
                    loaded_weight=loaded_weight,
                    expert_id=expert_id,
                )
            else:
                raise ValueError(
                    f"quant method must be one of {WEIGHT_SCALE_SUPPORTED}"
                )
            return

        # Case weight_shape
        if "weight_shape" in weight_name:
            # only required by compressed-tensors
            self._load_single_value(
                param=param, loaded_weight=loaded_weight, expert_id=expert_id
            )
            return

        # Case model weights
        if "weight" in weight_name:
            self._load_model_weight_or_group_weight_scale(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                load_full_w2=getattr(param, "load_full_w2", False),
            )
            return

        if (
            "bias" in weight_name
            and self.quant_config.quant_description["quant_method"] == "modelslim"
        ):
            self._load_per_channel_weight_scale(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
            )

    def weight_loader_fused(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
    ) -> None:
        # Mirror _weight_loader_impl: the trtllm bf16 prep reshapes expert weights
        # into block layout; hot weight updates must restore canonical shapes first.
        method = _weight_layout_method(self)
        if isinstance(method, KTEPWrapperMethod):
            method = method.gpu_method
        if isinstance(method, UnquantizedFusedMoEMethod):
            method.maybe_restore_flashinfer_trtllm_bf16_weight_shape_for_load(
                layer=self,
                param=param,
                weight_name=weight_name,
            )

        if (
            self.quant_config is not None
            and self.quant_config.get_name() == "mxfp4"
            and self.quant_config.is_static_cfg()
        ):
            if "bias" in weight_name:
                dim1 = loaded_weight.shape[1]
                param.data[:, :dim1].copy_(loaded_weight)
            elif "scale" in weight_name:
                param.data.copy_(loaded_weight)
            else:
                dim1 = loaded_weight.shape[1]
                dim2 = loaded_weight.shape[2]
                param.data[:, :dim1, :dim2].copy_(loaded_weight)
            return

        # compressed-tensors checkpoints with packed weights are stored flipped
        # TODO: check self.quant_method.quant_config.quant_format
        # against known CompressionFormat enum values that have this quality
        method = _weight_layout_method(self)
        if self.scheme is not None:
            method = self.scheme
        if isinstance(method, Fp8MoEMethod) and (self.use_flashinfer_trtllm_moe):
            # Drop the GPU mxfp8 shuffle-index cache on every reload for mxfp8 trtllm, trtllm_routed
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                clear_mxfp8_shuffle_index_cache,
            )

            clear_mxfp8_shuffle_index_cache()
        loaded_weight = (
            loaded_weight.t().contiguous()
            if (
                method.__class__.__name__
                in [
                    "CompressedTensorsWNA16MoE",
                    "CompressedTensorsWNA16TritonMoE",
                ]
            )
            and "zero" not in weight_name
            else loaded_weight
        )

        if shard_id not in ("w13", "w2"):
            raise ValueError(f"shard_id must be ['w13','w2'] but got {shard_id}.")

        # Fetch the dim to shard the parameter/loaded weight
        # based on the shard id. This will be whatever
        # dimension intermediate_size is used.
        SHARD_ID_TO_SHARDED_DIM = {"w13": 1, "w2": 2}
        SHARD_ID_TO_SHARDED_DIM_TRANSPOSE = {"w13": 2, "w2": 1}

        expert_data = param.data
        is_bias = expert_data.dim() == 2

        # is_transposed: if the dim to shard the weight
        # should be flipped. Required by GPTQ, compressed-tensors
        # should be whatever dimension intermediate_size is
        is_transposed = getattr(param, "is_transposed", False)
        shard_dim = (
            SHARD_ID_TO_SHARDED_DIM[shard_id]
            if not is_transposed
            else SHARD_ID_TO_SHARDED_DIM_TRANSPOSE[shard_id]
        )

        # Case model weights
        if "weight" in weight_name:
            self._load_model_weight_or_group_weight_scale(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                is_bias=is_bias,
            )
            return
        else:
            logging.warning(
                f"Unsupported weight_name {weight_name} for FusedMoE weight_loader_fused. Nothing is loaded."
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple] = None,
    ):
        if self._use_ascend_fuseep:
            from sglang.srt.hardware_backend.npu.moe.fuseep import forward_fuseep

            return forward_fuseep(self, hidden_states, topk_output)
        if is_in_tc_piecewise_cuda_graph():
            if TopKOutputChecker.format_is_bypassed(topk_output) and (
                topk_output.expert_location_dispatch_info is not None
                or topk_output.num_token_non_padded is not None
            ):
                # The opaque logits-only op cannot carry padding or placement metadata.
                return self.forward_impl(
                    hidden_states, topk_output, pre_quant_input=pre_quant_input
                )
            if TopKOutputChecker.format_is_standard(topk_output):
                return moe_forward_piecewise_cuda_graph_impl(
                    hidden_states,
                    topk_output.topk_weights,
                    topk_output.topk_ids,
                    topk_output.router_logits,
                    self.layer_id,
                )
            elif TopKOutputChecker.format_is_bypassed(topk_output):
                return fused_moe_bypassed_piecewise_cuda_graph_impl(
                    hidden_states,
                    topk_output.router_logits,
                    topk_output.topk_config.top_k,
                    topk_output.topk_config.topk_group,
                    topk_output.topk_config.num_expert_group,
                    topk_output.topk_config.correction_bias,
                    topk_output.topk_config.renormalize,
                    self.layer_id,
                    topk_output.topk_config.allow_routed_experts_capture,
                )
            else:
                # Make sure there is torch lib op registration for the whole moe layer
                return self.forward_impl(
                    hidden_states, topk_output, pre_quant_input=pre_quant_input
                )
        else:
            return self.forward_impl(
                hidden_states, topk_output, pre_quant_input=pre_quant_input
            )

    def forward_impl(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple] = None,
    ):
        origin_hidden_states_dim = hidden_states.shape[-1]
        assert self.quant_method is not None

        if self._dwdp_bound:
            dwdp_mgr = get_global_dwdp_manager()
            dwdp_mgr.wait_prefetch(self.layer_id)

        dispatch_output = self._dispatch_with_pre_quant(
            hidden_states, topk_output, pre_quant_input
        )

        combine_input = self.run_moe_core(
            dispatch_output=dispatch_output,
        )

        if self._dwdp_bound:
            dwdp_mgr.record_compute_and_prefetch_next(self.layer_id)

        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            final_hidden_states = self.dispatcher.combine(combine_input=combine_input)

            # TODO: should we add some conditions here?
            final_hidden_states = final_hidden_states[
                ..., :origin_hidden_states_dim
            ].contiguous()

        if self.reduce_results and (self.moe_tp_size > 1 or self.moe_ep_size > 1):
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)

        return final_hidden_states

    def _dispatch_with_pre_quant(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple],
    ) -> DispatchOutput:
        dispatch_output = self.dispatcher.dispatch(
            hidden_states=hidden_states, topk_output=topk_output
        )
        if (
            pre_quant_input is not None
            and dispatch_output.format.is_standard()
            and dispatch_output.hidden_states_scale is None
        ):
            # Dropping an Mxfp8RoutedInputPreQuant here would leave its side
            # stream unjoined under CUDA-graph capture.
            dispatch_output = dispatch_output._replace(
                hidden_states_pre_quant=pre_quant_input
            )
        return dispatch_output

    def forward_deferred_finalize(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple] = None,
    ):
        assert self.quant_method is not None
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            flashinfer_trtllm_deferred_finalize_context,
        )

        dispatch_output = self._dispatch_with_pre_quant(
            hidden_states, topk_output, pre_quant_input
        )

        with flashinfer_trtllm_deferred_finalize_context():
            combine_input = self.run_moe_core(dispatch_output=dispatch_output)

        return self.dispatcher.combine(combine_input=combine_input)

    def run_moe_core(self, dispatch_output: DispatchOutput) -> CombineInput: 
         
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
        
        # 1. GPU resident layer: original path unchanged
        if self.is_gpu_resident_layer:
            return self.quant_method.apply(
                layer=self,
                dispatch_output=dispatch_output,
            )
        
        # 2. CPU resident layer: mixed path or capture mode
        # Decode: CUDA capturing or capture mode
        if torch.cuda.is_current_stream_capturing() or get_is_capture_mode():
            lk_result = self._cpu_decode(
                dispatch_output.hidden_states,
                dispatch_output.topk_output.topk_weights,
                dispatch_output.topk_output.topk_ids,
            )
        # Prefill large input: GPU computation
        elif self.should_prefill_gpu(dispatch_output.hidden_states):
            lk_result = self._gpu_prefill(
                dispatch_output.hidden_states,
                dispatch_output.topk_output.topk_weights,
                dispatch_output.topk_output.topk_ids,
            )
        # Prefill short input: plain CPU path (below the GPU prefill tier).
        else:
            lk_result = self._cpu_prefill(
                dispatch_output.hidden_states,
                dispatch_output.topk_output.topk_weights,
                dispatch_output.topk_output.topk_ids,
            )
            
        fused = isinstance(
                self.quant_method,
                (
                    Mxfp4FlashinferTrtllmMoEMethod,
                    Mxfp4FlashinferCutlassMoEMethod,
                    Mxfp4MarlinMoEMethod,
                ),
            )

        if (
            not self.should_fuse_routed_scaling_factor_in_topk
            and self.moe_runner_config.routed_scaling_factor is not None
            and self.moe_runner_config.routed_scaling_factor != 1.0
            and not fused
        ):
            lk_result.mul_(self.moe_runner_config.routed_scaling_factor)

        return StandardCombineInput(hidden_states=lk_result)

    @classmethod
    def make_expert_params_mapping(
        cls,
        ckpt_gate_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_up_proj_name: str,
        num_experts: int,
    ) -> List[Tuple[str, str, int, str]]:
        return [
            # (param_name, weight_name, expert_id, shard_id)
            (
                (
                    "experts.w13_"
                    if weight_name in [ckpt_gate_proj_name, ckpt_up_proj_name]
                    else "experts.w2_"
                ),
                f"experts.{expert_id}.{weight_name}.",
                expert_id,
                shard_id,
            )
            for expert_id in range(num_experts)
            for shard_id, weight_name in [
                ("w1", ckpt_gate_proj_name),
                ("w2", ckpt_down_proj_name),
                ("w3", ckpt_up_proj_name),
            ]
        ]

    @classmethod
    def make_expert_params_mapping_fused(
        cls,
        ckpt_gate_up_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_gate_up_proj_bias_name: str,
        ckpt_down_proj_bias_name: str,
    ):
        return [
            ("experts.w13_weight", f"experts.{ckpt_gate_up_proj_name}", "w13"),
            (
                "experts.w13_weight_bias",
                f"experts.{ckpt_gate_up_proj_bias_name}",
                "w13",
            ),
            ("experts.w2_weight", f"experts.{ckpt_down_proj_name}", "w2"),
            ("experts.w2_weight_bias", f"experts.{ckpt_down_proj_bias_name}", "w2"),
        ]

    @classmethod
    def make_expert_params_mapping_fused_mxfp4(
        cls,
        ckpt_gate_up_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_gate_up_proj_bias_name: str,
        ckpt_down_proj_bias_name: str,
        ckpt_gate_up_proj_scale_name: str,
        ckpt_down_proj_scale_name: str,
    ):
        return [
            ("experts.w13_weight", f"experts.{ckpt_gate_up_proj_name}", "w13"),
            (
                "experts.w13_weight_bias",
                f"experts.{ckpt_gate_up_proj_bias_name}",
                "w13",
            ),
            ("experts.w2_weight", f"experts.{ckpt_down_proj_name}", "w2"),
            ("experts.w2_weight_bias", f"experts.{ckpt_down_proj_bias_name}", "w2"),
            (
                "experts.w13_weight_scale",
                f"experts.{ckpt_gate_up_proj_scale_name}",
                "w13",
            ),
            ("experts.w2_weight_scale", f"experts.{ckpt_down_proj_scale_name}", "w2"),
        ]

    @classmethod
    def make_expert_input_scale_params_mapping(
        cls,
        num_experts: int,
    ) -> List[Tuple[str, str, int, str]]:
        # (param_name, weight_name, expert_id, shard_id)
        return [
            (
                "experts.w13_" if shard_id in ["w1", "w3"] else "experts.w2_",
                f"experts.{expert_id}.{shard_id}.",
                expert_id,
                shard_id,
            )
            for expert_id in range(num_experts)
            for shard_id in ["w1", "w2", "w3"]
        ]

    def set_overlap_args(
        self, down_gemm_overlap_args: DownGemmOverlapArgs, meta_overlap_args: dict
    ):
        if self.runner is not None:
            self.runner.set_overlap_args(down_gemm_overlap_args, meta_overlap_args)
        else:
            # TODO: remove this branch after MoE refactor
            self.down_gemm_overlap_args = down_gemm_overlap_args
            self.meta_overlap_args = meta_overlap_args

    def clear_overlap_args(self) -> None:
        if self.runner is not None:
            self.runner.clear_overlap_args()
        else:
            # TODO: remove this branch after MoE refactor
            self.down_gemm_overlap_args = None
            self.meta_overlap_args = None

    def materialize_gguf_weights(self) -> None:
        """Process weights after loading, especially for GGUF quantization.

        This materializes GGUF UninitializedParameters from their data_containers.
        """

        for name, param in list(self.named_parameters()):
            is_gguf_weight = getattr(param, "is_gguf_weight", False)

            if is_gguf_weight and isinstance(param, UninitializedParameter):
                data_container = getattr(param, "data_container", [])
                expert_data_map = getattr(param, "expert_data_map", {})
                tensor_shape = getattr(param, "tensor_shape", None)

                if data_container and tensor_shape:
                    # Determine the structure from expert_data_map
                    num_experts = tensor_shape[0]

                    # Collect weights by expert
                    expert_weights = {}
                    for (expert_id, shard_id), weight in expert_data_map.items():
                        if expert_id not in expert_weights:
                            expert_weights[expert_id] = {}
                        expert_weights[expert_id][shard_id] = weight

                    # Build the full tensor
                    if "w13" in name:
                        # w13 is gate+up fused
                        weight_list = []
                        for e in range(num_experts):
                            if e in expert_weights:
                                w1 = expert_weights[e].get("w1")
                                w3 = expert_weights[e].get("w3")

                                if w1 is not None and w3 is not None:
                                    fused = torch.cat([w1, w3], dim=0)
                                    weight_list.append(fused)

                        if weight_list:
                            stacked = torch.stack(weight_list, dim=0)
                            param.materialize(stacked.shape, dtype=stacked.dtype)
                            param.data.copy_(stacked)
                    elif "w2" in name:
                        # w2 is down projection
                        weight_list = []
                        for e in range(num_experts):
                            if e in expert_weights and "w2" in expert_weights[e]:
                                w2_weight = expert_weights[e]["w2"]
                                weight_list.append(w2_weight)

                        if weight_list:
                            stacked = torch.stack(weight_list, dim=0)
                            param.materialize(stacked.shape, dtype=stacked.dtype)
                            param.data.copy_(stacked)

    def get_cpu_prefill_group_max_len(self) -> int:
        # Buffer ceiling for the CPU prefill group path (feeds
        # cfg.group_max_len): super-chunk sized, never GPU staging. Reads the ONE
        return min(4096, self.max_num_batched_tokens)
    
    def global_to_local_expert_ids(self, topk_ids): 
        expert_map = self._expert_map.to(topk_ids.device)
        max_idx = len(self._expert_map) - 1
         
        clamped = torch.clamp(topk_ids, 0, max_idx)
        result = expert_map[clamped]
         
        mask = topk_ids < 0
        result[mask] = -1
        
        return result
    
    def should_prefill_gpu(self, hidden_states: torch.Tensor) -> bool:
        if get_is_capture_mode():
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        # The driver (or its absence) was decided once at init by probe() --
        # a draft whose format lacks staging GEMMs keeps the CPU baseline.
        return (self.is_gpu_prefill_layer
                and self._gpu_prefill_driver is not None
                and hidden_states.size(0) >= self.gpu_prefill_min_tokens)
             
    def _draft_tokens_per_req(self) -> int:
        """Verify rows one request carries (1 = no spec).

        ``server_args.speculative_num_draft_tokens`` is read into the attribute
        at __init__, but the DSPARK block size is only resolved later: every
        layer built before that caches None, which made a verify batch look like
        bs real tokens, overshoot max_real_tokens, and drop the pool for good.
        The runtime spec object is the live value -- the attention backends
        already read it that way.
        """
        n = self.speculative_num_draft_tokens
        if not n:
            try:
                from sglang.srt.runtime_context import get_spec

                n = get_spec().speculative_num_draft_tokens
            except Exception:
                n = None
        return n or 1

    def _do_process_weights_after_loading(self) -> bool:
        if (isinstance(self.quant_method, CompressedTensorsFusedMoEMethod) and hasattr(self, "scheme") and isinstance(self.scheme, CompressedTensorsW4A4Nvfp4MoE)) \
          or isinstance(self.quant_method, ModelOptNvFp4FusedMoEMethod) :
            self.lk_weight_format = "nvfp4"
            need_reciprocal_global_scale = isinstance(self.quant_method, CompressedTensorsFusedMoEMethod)
            self._process_nvfp4(need_reciprocal_global_scale)
            return True
        if isinstance(self.quant_method, Mxfp4MarlinMoEMethod) or isinstance(self.quant_method, Mxfp4FlashinferTrtllmMoEMethod) or isinstance(self.quant_method, Mxfp4FlashinferCutlassMoEMethod):
            self.lk_weight_format = "mxfp4"
            self._process_mxfp4()
            return True
            
        if isinstance(self.quant_method, CompressedTensorsFusedMoEMethod) and hasattr(self, "scheme") and isinstance(self.scheme, CompressedTensorsWNA16MoE):
            self.lk_weight_format = "wna16"
            self._process_wna16()
            return True

        if isinstance(self.quant_method, MoeWNA16Method):
            self.lk_weight_format = "wna16"
            self._process_wna16()
            return True
        
        if isinstance(self.quant_method, AWQMoEMethod):
            self.lk_weight_format = "awq"
            self._process_awq()
            return True
            
        if isinstance(self.quant_method, Fp8MoEMethod):
            self.lk_weight_format = "fp8"
            self._process_fp8(self.quant_method.block_quant)
            return True
            
        if hasattr(self, "scheme") and isinstance(self.scheme, CompressedTensorsW8A8Fp8MoE):
            self.lk_weight_format = "fp8"
            self._process_fp8(False)
            return True
            
        if isinstance(self.quant_method, UnquantizedFusedMoEMethod): 
            self.lk_weight_format = "bf16"
            self._process_bf6_fp16()
            return True 
        return False
        
    def process_weights_after_loading(self):
        if self.is_gpu_resident_layer:
            logger.info(f"Initialized lk_moe with {self.moe_runner_config.num_local_experts} experts for layer {self.layer_id} [" + 
            ("CPU" if not self.is_gpu_resident_layer else "GPU") + "]")
            return
        torch.cuda.synchronize()
        try:
            with torch.no_grad(): 
                if not self._do_process_weights_after_loading():
                    logger.error("weight not found in layer, quant_method: %s", self.quant_method) 
                    return
                
                self._initialize_gpu_resource()
                logger.info(f"Initialized lk_moe with {self.moe_runner_config.num_local_experts} experts for layer {self.layer_id} [" + 
                ("CPU" if not self.is_gpu_resident_layer else "GPU") + "]")
        except Exception:
            logger.exception("lk_moe init failed for layer %s",
                             self.layer_id)
            raise
    def clean_weights_after_loading(self): 
        if self.is_gpu_resident_layer:
            return
        weights = ["w13_weight", "w2_weight", 
                "w13_weight_packed", "w2_weight_packed", 
                "w13_weight_scale", "w2_weight_scale", 
                "w13_weight_scale_inv", "w2_weight_scale_inv",
                "w13_weight_global_scale", "w2_weight_global_scale",
                "w13_weight_scale_2", "w2_weight_scale_2"]
        for weight in weights:
            if hasattr(self, weight):
                delattr(self, weight)
                
    def _get_processes_info(self) -> tuple[int, int, int]: 
        if self.moe_ep_size > 1:
            return self.moe_ep_size, self.moe_ep_rank, torch.cuda.current_device()
        return self.moe_tp_size, self.moe_tp_rank, torch.cuda.current_device()

    def _fill_lk_cfg(self, cfg):
        cfg.layer_id = self.layer_id
        cfg.route_probe = self.route_probe
        cfg.pool_cache = self.is_pool_layer
        cfg.pool_member_layers = get_pool_member_layers()
        cfg.gpu_prefill_engine = get_gpu_prefill_engine()
        # 16-bit experts have no whole-window prefill kernel: ride cutlass.
        if (cfg.gpu_prefill_engine not in ("", "cutlass")
                and getattr(self, "w13_weight", None) is not None
                and self.w13_weight.dtype in (torch.bfloat16, torch.float16)):
            logger.info(
                "layer %s: 16-bit experts, GPU prefill rides cutlass "
                "(the recipe asked for %s, which has no kernel for this format)",
                self.layer_name, cfg.gpu_prefill_engine)
            cfg.gpu_prefill_engine = "cutlass"
        cfg.is_draft = is_draft_layer(self.model_type)
        cfg.verify_pump = get_verify_pump()
        cfg.pool_decode = is_lk_pool_decode_layer(self.layer_name)
        cfg.pool_slots = get_pool_slots()
        cfg.pool_log = get_pool_log()
        cfg.verify_resident = get_verify_resident()
        cfg.hf_mbox = get_hf_mbox()
        num_processes, process_id, gpu_id = self._get_processes_info()
        cfg.num_processes = num_processes
        cfg.process_id = process_id
        cfg.gpu_id = gpu_id
        cfg.has_gate_proj = self.has_gate_proj
        cfg.expert_num = self.moe_runner_config.num_local_experts
        cfg.top_k = self.top_k
        cfg.hidden_size = self.hidden_size
        cfg.intermediate_size = self.intermediate_size_per_partition
        cfg.max_batch_size = self.max_num_batched_tokens
        cfg.max_num_seqs = self.max_num_seqs
        cfg.stride = 32
        cfg.group_min_len = 10
        cfg.group_max_len = self.cpu_prefill_group_max_len
        cfg.activation_type = self.activation_type
        if self.swiglu_limit is not None:
            cfg.swiglu_limit = self.swiglu_limit
        cfg.prefill_min_tokens = self.gpu_prefill_min_tokens
        cfg.prefill_wave_experts = self.prefill_wave_experts
        cfg.prefill_d_slots = self.prefill_d_slots
        cfg.prefill_w4a4 = is_prefill_w4a4(self._prefill_weight_format())
        # Pool-registry key: one counter for main and draft layers.
        cfg.pool_layer_id = lk_pool_id(self.layer_name)
        if cfg.pool_layer_id < 0 and is_lk_pool_enabled() \
                and not self.is_gpu_resident_layer:
            # Not a member is a wiring bug: say it once, with both sides.
            if not getattr(FusedMoE, "_lk_pool_registry_warned", False):
                FusedMoE._lk_pool_registry_warned = True
                logger.warning(
                    "lk_moe pool: registry has NO entry for layer_name=%r "
                    "(layer_id=%s); this layer runs pool-OFF",
                    self.layer_name, self.layer_id)
        if cfg.is_draft:
            cfg.pool_slot_cap = get_draft_pool_slots()
        # flashinfer's static demand (expert mirror + max-bucket workspace)
        # must be on cfg BEFORE the first ctor books the global region. A
        # draft never books it: a same-type draft shares the main layer's
        # tier (already booked), and a different-type draft falls to the
        # cutlass engine, which has no mirror or flashinfer workspace at all.
        if (cfg.gpu_prefill_engine == "flashinfer" and self.is_gpu_prefill_layer
                and not cfg.is_draft):
            from lk_moe.prefill_flashinfer import fi_reserve_bytes
            cfg.fi_mirror_bytes, cfg.fi_ws_bytes = fi_reserve_bytes(
                cfg.hidden_size, cfg.intermediate_size, cfg.expert_num,
                cfg.top_k, cfg.max_batch_size, bool(cfg.prefill_w4a4))
        cfg.pool_window = get_pool_window()
        cfg.pool_inflight = get_pool_inflight()
        cfg.pool_log = get_pool_log()
        cfg.prefill_dbg = is_lk_prefill_debug()
                
    def _get_quant_params(self, w13_weight, w13_weight_scale, w2_weight, w2_weight_scale, pack_ratio):
        unpack_factor = 1 if pack_ratio == 1 else 2  # FP8=1, 4bit=2
        
        groupN_w13 = w13_weight.shape[1] // w13_weight_scale.shape[1]
        groupK_w13 = (w13_weight.shape[2] * unpack_factor) // w13_weight_scale.shape[2]
        
        groupN_w2 = w2_weight.shape[1] // w2_weight_scale.shape[1]
        groupK_w2 = (w2_weight.shape[2] * unpack_factor) // w2_weight_scale.shape[2]
        
         
        groupN = max(groupN_w13, groupN_w2)
        groupK = max(groupK_w13, groupK_w2)
        
        return groupN, groupK
                  
    def _process_wna16(self): 
        
        is_transposed = hasattr(self, "scheme") and isinstance(self.scheme, CompressedTensorsWNA16MoE)
         
        if is_transposed:
            w13_weight = self.w13_weight_packed.cpu().transpose(1, 2).contiguous().view(torch.uint8) 
            w2_weight = self.w2_weight_packed.cpu().transpose(1, 2).contiguous().view(torch.uint8) 
            w13_scale = self.w13_weight_scale.cpu().transpose(1, 2).contiguous()
            w2_scale = self.w2_weight_scale.cpu().transpose(1, 2).contiguous() 
        else:
            w13_weight = self.w13_qweight.cpu().contiguous().view(torch.uint8) 
            w2_weight = self.w2_qweight.cpu().contiguous().view(torch.uint8) 
            w13_scale = self.w13_scales.cpu().contiguous()
            w2_scale = self.w2_scales.cpu().contiguous() 
    
         
        
        groupN, groupK = self._get_quant_params(w13_weight, w13_scale, w2_weight, w2_scale, 2)
        
        w13_weight_ptr = w13_weight.data_ptr()
        w2_weight_ptr = w2_weight.data_ptr()
       
        w13_weight_scale_ptr = w13_scale.data_ptr()
        w2_weight_scale_ptr = w2_scale.data_ptr()
        
        self.lk_moe_config = lk_moe.MOEConfigV2()
        self._fill_lk_cfg(self.lk_moe_config)
        self.lk_moe_config.groupN = groupN
        self.lk_moe_config.groupK = groupK

        # no global scale
        if self.params_dtype == torch.bfloat16:
            self.lk_moe = lk_moe.MOE_WNA16(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
        else:
            self.lk_moe = lk_moe.MOE_WNA16_FP16(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
         
            
    
    
    def _process_awq(self): 
        
        w13_qweight = self.w13_qweight
        w2_qweight = self.w2_qweight
        w13_scales = self.w13_scales
        w2_scales = self.w2_scales
        w13_qzeros = self.w13_qzeros
        w2_qzeros = self.w2_qzeros
        raise ValueError("AWQ Weights are not supported for lk moe ...") 
         
 
    def _process_fp8(self, block_quant: bool):
        w13_weight = self.w13_weight
        w2_weight = self.w2_weight

       
        if block_quant:
            w13_weight_scale = self.w13_weight_scale_inv
            w2_weight_scale = self.w2_weight_scale_inv
        else: 
            w13_weight_scale = self.w13_weight_scale
            w2_weight_scale = self.w2_weight_scale
        
        
        groupN, groupK = self._get_quant_params(w13_weight, w13_weight_scale, w2_weight, w2_weight_scale, 1)

        w13_weight_ptr = w13_weight.contiguous().data_ptr()
        w2_weight_ptr = w2_weight.contiguous().data_ptr()
        w13_weight_scale_ptr = w13_weight_scale.contiguous().data_ptr()
        w2_weight_scale_ptr = w2_weight_scale.contiguous().data_ptr()

        self.lk_moe_config = lk_moe.MOEConfigV2()
        self._fill_lk_cfg(self.lk_moe_config)
        self.lk_moe_config.groupN = groupN
        self.lk_moe_config.groupK = groupK

        # no global scale
        if self.params_dtype == torch.bfloat16:
            self.lk_moe = lk_moe.MOE_FP8(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
        else:
             self.lk_moe = lk_moe.MOE_FP8_FP16(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
            
            
    def _process_bf6_fp16(self):
        w13_weight = self.w13_weight
        w2_weight = self.w2_weight

        w13_ptr = w13_weight.contiguous().data_ptr()
        w2_ptr = w2_weight.contiguous().data_ptr()
        
        self.lk_moe_config = lk_moe.MOEConfigV2()
        self._fill_lk_cfg(self.lk_moe_config)
        
        # no scale
        if self.params_dtype == torch.bfloat16:
            self.lk_moe = lk_moe.MOE_BF16(
                self.lk_moe_config,
                w13_ptr,
                w2_ptr,
                0,
                0,
                0,
                0,
            )
        else:
             self.lk_moe = lk_moe.MOE_FP16(
                self.lk_moe_config,
                w13_ptr,
                w2_ptr,
                0,
                0,
                0,
                0,
            )
        
        
        
    
    def _process_nvfp4(self, need_reciprocal_global_scale=False):  
        
        w13_weight = self.w13_weight_packed if hasattr(self, "w13_weight_packed") else self.w13_weight
        w2_weight = self.w2_weight_packed if hasattr(self, "w2_weight_packed") else self.w2_weight
         
        w13_weight_scale = self.w13_weight_scale
        w2_weight_scale = self.w2_weight_scale
        w13_weight_global_scale = self.w13_weight_global_scale if hasattr(self, "w13_weight_global_scale") else self.w13_weight_scale_2
        w2_weight_global_scale = self.w2_weight_global_scale if hasattr(self, "w2_weight_global_scale") else self.w2_weight_scale_2
         
         
        groupN, groupK = self._get_quant_params(w13_weight, w13_weight_scale, w2_weight, w2_weight_scale, 2)
        
        if need_reciprocal_global_scale:
            w13_weight_global_scale = 1.0 / w13_weight_global_scale
            w2_weight_global_scale = 1.0 / w2_weight_global_scale
         
        w13_weight_ptr = w13_weight.contiguous().data_ptr()
        w2_weight_ptr = w2_weight.contiguous().data_ptr()
        w13_weight_scale_ptr = w13_weight_scale.contiguous().data_ptr()
        w2_weight_scale_ptr = w2_weight_scale.contiguous().data_ptr()
        w13_weight_global_scale_ptr = w13_weight_global_scale.contiguous().data_ptr()
        w2_weight_global_scale_ptr = w2_weight_global_scale.contiguous().data_ptr()
        
        self.lk_moe_config = lk_moe.MOEConfigV2()
        self._fill_lk_cfg(self.lk_moe_config)
        self.lk_moe_config.groupN = groupN
        self.lk_moe_config.groupK = groupK
         
        if self.params_dtype == torch.bfloat16:
            self.lk_moe = lk_moe.MOE_NVFP4(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                w13_weight_global_scale_ptr,
                w2_weight_global_scale_ptr,
            )
        else:
            self.lk_moe = lk_moe.MOE_NVFP4_FP16(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                w13_weight_global_scale_ptr,
                w2_weight_global_scale_ptr,
            )
            
 
    
    def _process_mxfp4(self):
        w13_weight = self.w13_weight
        w2_weight = self.w2_weight 
        w13_weight_scale = self.w13_weight_scale_inv
        w2_weight_scale = self.w2_weight_scale_inv 
         
        groupN, groupK = self._get_quant_params(w13_weight, w13_weight_scale, w2_weight, w2_weight_scale, 2)

        w13_weight_ptr = w13_weight.contiguous().data_ptr()
        w2_weight_ptr = w2_weight.contiguous().data_ptr()
        w13_weight_scale_ptr = w13_weight_scale.contiguous().data_ptr()
        w2_weight_scale_ptr = w2_weight_scale.contiguous().data_ptr()

        self.lk_moe_config = lk_moe.MOEConfigV2()
        self._fill_lk_cfg(self.lk_moe_config)
        self.lk_moe_config.groupN = groupN
        self.lk_moe_config.groupK = groupK

        # no global scale
        if self.params_dtype == torch.bfloat16:
            self.lk_moe = lk_moe.MOE_MXFP4(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
        else:
            self.lk_moe = lk_moe.MOE_MXFP4_FP16(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
             
     
          
    def _get_max_num_seqs(self) -> int:
        if self.speculative_num_draft_tokens is not None and self.speculative_num_draft_tokens > 0:
            batch_size = self.max_running_requests * (
                1 + self.speculative_num_draft_tokens
            )
        elif self.speculative_dspark_block_size is not None and self.speculative_dspark_block_size > 0:
            batch_size = self.max_running_requests * (
                1 + self.speculative_dspark_block_size
            )
        else:
            batch_size = self.max_running_requests
        
        return batch_size
  
    def _initialize_gpu_resource(self): 
        if not hasattr(FusedMoE, 'cuda_graphs'):
            decode_batch_size = self.max_num_seqs
            current_device = torch.cuda.current_device()
             
            FusedMoE.output_gpu = torch.zeros(
                (decode_batch_size, self.hidden_size),
                device=current_device,
                dtype=torch.float32,
                requires_grad=False
            ).contiguous()

        self.lk_moe.set_gpu_decode_live(False)
        if self.is_pool_layer or self.is_gpu_prefill_layer:
            self._init_gpu_prefill_driver()
        if is_lk_pool_decode_layer(self.layer_name):
            self._init_pool_decode()
        
    def _init_gpu_prefill_driver(self):
        self._gpu_prefill_driver = None
        if not self.is_gpu_prefill_layer:
            return
        engine = self.lk_moe.cfg.gpu_prefill_engine
        if engine == "cutlass":
            from lk_moe.prefill_cutlass import CutlassPrefill
            drv = CutlassPrefill.probe(self.lk_moe)
            if drv is None:
                raise RuntimeError(
                    f"GPU-prefill layer {self.layer_name}: cutlass engine "
                    f"probe failed (build lacks gpu_prefill or the global "
                    f"region is not "
                    f"initialised -- check cfg.gpu_prefill_engine)")
        elif engine == "flashinfer":
            from lk_moe.prefill_flashinfer import FlashinferPrefill
            drv = FlashinferPrefill.probe(self.lk_moe)
            if drv is None:
                if not is_draft_layer(self.model_type):
                    raise RuntimeError(
                        f"GPU-prefill layer {self.layer_name}: flashinfer "
                        f"engine probe failed (SM120 NVFP4 only; see the "
                        f"warning above for the reason)")
                from lk_moe.prefill_cutlass import CutlassPrefill
                drv = CutlassPrefill.probe(self.lk_moe)
                if drv is None:
                    logger.warning(
                        "GPU-prefill draft layer %s: neither flashinfer "
                        "nor cutlass serves this format -> prefill stays "
                        "CPU", self.layer_name)
        else:
            from lk_moe.prefill_triton import TritonPrefill
            drv = TritonPrefill.probe(self.lk_moe)
        self._gpu_prefill_driver = drv
        # The legality table lives in lk_moe_env.is_prefill_w4a4.
        self._configure_prefill_quant()

    def _init_pool_decode(self):
        info = self.lk_moe.pool_layer_info()
        gds = self.lk_moe.pool_gds()
        if not gds.get("pool_decode_on", 0):
            logger.warning(
                "pool_decode on but lk_moe declined for layer %s "
                "(master/membership/format/view)", self.layer_id)
            return
        caps = (info or {}).get("kernel_caps")
        if not caps:
            logger.warning(
                "pool_decode on but no kernel_caps for layer %s format",
                self.layer_id)
            return
        cfg = self.lk_moe.cfg
        H, I, k = cfg.hidden_size, cfg.intermediate_size, cfg.top_k
        max_real_tokens = max(1, self.max_running_requests)
        rows, gout_rows = _pool_decode_rows(max_real_tokens, k, self._draft_tokens_per_req())
        geo = _pool_kernel_geometry(H, I, k, caps)
        _pool_alloc_shared(max_real_tokens, rows, gout_rows, H, I, geo["NGK"])
        wa, sa, rb_up, layout = _pool_rowmajor_swizzled_addrs(info)
        self._pool_layer_info = dict(
            layer=info["layer"],
            snapshot_addr=info["snapshot_addr"],
            weight_addr=wa, scale_addr=sa,
            layout=layout, rb_up=rb_up,
            slot_bytes=info["slot_weight_bytes"],
            slot_scale_bytes=info["slot_scale_bytes"],
            gateup_gds=gds["gateup_global_scale_addr"],
            down_gds=gds["down_global_scale_addr"],
            H=H, I=I, k=k, **geo, **caps,
        )
        # The resident half is the GEMV trio (the SM12x alternative measured no
        # better than it and cost a fill-time CPU repack, so it is gone).
        self.lk_moe.set_gpu_decode_live(True)

    def _pool_decode_launch(self, hidden_states, topk_ids, topk_weights,
                         real_tokens=None, rows_per_token=1, mbox_split=False):
        global _LK_POOL_PROBE_N
        geo = self._pool_layer_info
        if (self.pool_split_probe and not get_is_capture_mode()
                and topk_ids.numel() <= 32):
            try:
                ids = topk_ids.flatten().tolist()
                layer = geo["layer"]
                claim = [lk_moe.pool_slot(layer, e) for e in ids]
                ready = [lk_moe.pool_ready_slot(layer, e) for e in ids]
                snap = [lk_moe.pool_snapshot_slot(layer, e) for e in ids]
                _LK_POOL_PROBE_N += 1
                logger.warning(
                    "[splitprobe] seq=%d L=%d n=%d claim=%d ready=%d snap=%d "
                    "ids=%s snapslots=%s",
                    _LK_POOL_PROBE_N, layer, len(ids),
                    sum(s >= 0 for s in claim), sum(s >= 0 for s in ready),
                    sum(s >= 0 for s in snap), ids, snap,
                )
            except Exception as e:
                logger.warning("[splitprobe] error %r", e)
        H, I, k = geo["H"], geo["I"], geo["k"]
        SG, PK = geo["scale_group"], geo["packed_k_per_iter"]
        SSZ = int(geo.get("scale_size", 1))
        real_tokens = hidden_states.size(0) if real_tokens is None else real_tokens
        n_slots = real_tokens * k
        hpart, hbuf, gout = FusedMoE.pool_hpart, FusedMoE.pool_hbuf, FusedMoE.pool_gout
        gout_part = FusedMoE.pool_gout_part
        slot_tab = FusedMoE.pool_slot_tab
        # Ride-share safety: the draft rows read slots the ledger does not track
        # (only the real rows' ids were pumped), so an eviction must never race
        # them. The worker serialises a landing copy against wait_main(stream_),
        # which only covers the MAIN stream -- queue the resident half there when
        # draft rows participate instead of on the pool's side stream.
        all_rows = (rows_per_token > 1
                    and self._pool_verify_all_rows)
        # The resident half stays on the pool's side stream even when draft rows
        # ride the residency: the CPU half must run beside it, not behind it.
        # Safety comes from ordering, not from serialising the streams -- the
        # step ends with main.wait_stream(pool_stream), and the pump gates any
        # landing copy on wait_main(main); together that means a slot read by
        # this step's resident half has retired before a victim can be reused.
        side_stream = FusedMoE.pool_stream
        if rows_per_token > 1 and not all_rows:
            gathered_ids = FusedMoE.pool_gathered_ids[:n_slots]
            gathered_weights = FusedMoE.pool_gathered_weights[:n_slots]
        elif all_rows:
            # row-major slot space: every batch row (real AND draft) gets its
            # own k slots; kernels see rows_per_token == 1 addressing.
            n_slots = real_tokens * rows_per_token * k
            gathered_ids, gathered_weights = topk_ids, topk_weights
            real_tokens = real_tokens * rows_per_token   # reduce works per row
            rows_per_token = 1
        else:
            gathered_ids, gathered_weights = topk_ids, topk_weights
        if side_stream is not torch.cuda.current_stream():
            side_stream.wait_stream(torch.cuda.current_stream())
        if self.pool_det_split:
            # No guard: a fence we fail to wait on silently voids the very
            # determinism this knob exists for, so a missing geo["layer"] or a
            # failing wait must kill the step, not slip past an `except: pass`.
            lk_moe.pool_wait_fence(geo["layer"], side_stream.cuda_stream)
        with torch.cuda.stream(side_stream):
            if mbox_split:
                # Start the CPU half HERE, ahead of every kernel the resident half
                # launches, and on THIS stream. Two reasons it belongs here: the
                # doorbell must be ordered after the router (which ran on the main
                # stream, and this stream already waited on it above), and every
                # us the worker starts earlier is a us the main stream does not
                # spend spinning in the join's host node -- hf_wait p50 was 14us,
                # hf_dec p50 12us, i.e. the CPU half was entirely exposed. The
                # routing cannot be known before the router, so this is all the
                # head start that exists.
                self.lk_moe.cpu_decode(
                    side_stream.cuda_stream, hidden_states.size(0), self.top_k,
                    hidden_states.data_ptr(), topk_ids.data_ptr(),
                    topk_weights.data_ptr(), 0,
                    real_tokens=-1 if real_tokens is None else real_tokens,
                    rows_per_token=rows_per_token, mode=1)
            if rows_per_token > 1:
                gather_rows[(triton.cdiv(n_slots, 128),)](
                    topk_ids, topk_weights, gathered_ids, gathered_weights,
                    k, rows_per_token, n_slots,
                    BLOCK=triton.next_power_of_2(n_slots))
            # ONE volatile gather of the mapped snapshot into a device table:
            # per-program host reads (k*NB_GATEUP*NGK PCIe round-trips/layer, queued
            # behind the pump's H2D) were the whole speed regression.
            slot_table_fill[(1,)](
                gathered_ids, geo["snapshot_addr"], slot_tab, n_slots,
                BLOCK=triton.next_power_of_2(n_slots))
            gout_part.zero_()
            if geo["format"] in ("bf16", "fp16"):
                # 16-bit experts: plain dot products over pool rows, NO scales.
                # hpart holds geo["NGK"] planes; this kernel writes plane 0 only,
                # and the reduce is launched with NGK=1 so the unused planes are
                # never summed (they hold whatever the allocator left behind).
                BN16, BK16 = 32, 128
                moe_gateup_16[(n_slots, triton.cdiv(I, BN16))](
                    gathered_ids, slot_tab,
                    geo["weight_addr"][0], geo["weight_addr"][1],
                    hpart, hidden_states, n_slots, k, rows_per_token,
                    N=I, HIDDEN=H, SLOT_BYTES=geo["slot_bytes"][0],
                    STRIDE=geo["stride_n"],
                    BLOCK_N=BN16, BLOCK_K=BK16, HAS_GATE=geo["has_gate"])
                reduce_gate[(triton.cdiv(n_slots * 2 * I, 1024),)](
                    hpart, hbuf, n_slots * 2 * I, NGK=1, BLOCK=1024)
                moe_down_16[(n_slots, triton.cdiv(H, BN16))](
                    gathered_ids, slot_tab, gathered_weights,
                    geo["weight_addr"][2],
                    hbuf, gout_part, n_slots,
                    HIDDEN=H, NPARTIAL=I, SLOT_BYTES=geo["slot_bytes"][2],
                    STRIDE=geo["stride_n"],
                    BLOCK_N=BN16, BLOCK_K=BK16,
                    ACTIVATION=geo["activation"],
                    ALPHA=geo["swiglu_alpha"], LIMIT=geo["swiglu_limit"],
                    HAS_GATE=geo["has_gate"])
            else:
                    moe_gateup[(n_slots, geo["NB_GATEUP"], geo["NGK"])](
                    gathered_ids, slot_tab,
                    geo["weight_addr"][0], geo["scale_addr"][0],
                    geo["weight_addr"][1], geo["scale_addr"][1], geo["gateup_gds"],
                    hpart, hidden_states, n_slots, k, rows_per_token,
                    GDS_COLS=2 if geo["has_gate"] else 1,
                    NCOL=I, K_PER_BLOCK=H // PK, SCALE_GROUPS_BLK=H // SG,
                    SLOT_BYTES=geo["slot_bytes"][0],
                    SLOT_SCALE_BYTES=geo["slot_scale_bytes"][0],
                    HIDDEN=H, ITERS=geo["ITERS"], SCALE_GROUP=SG,
                    FORMAT=geo["format"], FORMAT_PACKED_K=PK, SCALE_SIZE=SSZ,
                    HAS_GATE=geo["has_gate"], ACTIVATION=geo["activation"],
                    ALPHA=geo["swiglu_alpha"], LIMIT=geo["swiglu_limit"],
                    KS=geo["KS"], NGK=geo["NGK"], LAYOUT=geo["layout"],
                    RB_UP=geo["rb_up"])
                    reduce_gate[(triton.cdiv(n_slots * 2 * I, 1024),)](
                    hpart, hbuf, n_slots * 2 * I, NGK=geo["NGK"], BLOCK=1024)
                    moe_down[(n_slots, geo["NB_DOWN"])](
                    gathered_ids, slot_tab, gathered_weights,
                    geo["weight_addr"][2], geo["scale_addr"][2], geo["down_gds"],
                    hbuf, gout_part, n_slots,
                    NCOL=H, N_PARTIAL=I, K_PER_BLOCK=I // PK,
                    SCALE_GROUPS_BLK=I // SG,
                    SLOT_BYTES=geo["slot_bytes"][2],
                    SLOT_SCALE_BYTES=geo["slot_scale_bytes"][2],
                    ITERS=geo["ITERS"], SCALE_GROUP=SG,
                    FORMAT=geo["format"], FORMAT_PACKED_K=PK, SCALE_SIZE=SSZ,
                    HAS_GATE=geo["has_gate"], ACTIVATION=geo["activation"],
                    ALPHA=geo["swiglu_alpha"], LIMIT=geo["swiglu_limit"],
                    LAYOUT=geo["layout"])
            reduce_down[(triton.cdiv(H, 1024),)](
                gout_part, gout[:real_tokens], slot_tab, HIDDEN=H,
                SLOTS_PER_TOKEN=k, BATCH=real_tokens, BLOCK=1024,
                RESIDENT_ONLY=1)
        # fence for worker copies: record the pool stream's progress so no
        # inbound H2D lands before these gemvs finish reading their slots.
        self.lk_moe.pool_record_aux(FusedMoE.pool_stream.cuda_stream)

    def _cpu_decode(self, hidden_states, topk_weights, topk_ids):
        bs = hidden_states.size(0)

        draft_tokens = self._draft_tokens_per_req()
        rows_per_token = draft_tokens if (draft_tokens > 1 and bs % draft_tokens == 0) else 1
        real_tokens = bs // rows_per_token

        covered = (self._pool_layer_info is not None
                 and real_tokens <= FusedMoE._max_real_tokens)

        # The doorbell half of the mailbox path can go on the pool stream only if
        # the join below will be moved to after the GPU half; the two halves of the
        # split are one decision, made here and passed down. An event object is not
        # something to allocate mid-capture, so a layer that is captured before it
        # ever ran eagerly simply stays on the unsplit path.
        split = self.mbox_split and covered
        if split and self._pool_join_ev is None and not get_is_capture_mode():
            self._pool_join_ev = torch.cuda.Event()
        split = split and self._pool_join_ev is not None

        if covered:
            self.lk_moe.set_gpu_decode_live(True)
            self._pool_decode_launch(hidden_states, topk_ids, topk_weights,
                                  real_tokens=real_tokens,
                                  rows_per_token=rows_per_token,
                                  mbox_split=split)
        else:
            # Sticky flag: an uncovered batch must clear it or the C++ side keeps
            # skipping the resident experts it believes the GPU half covered,
            # while this batch's GPU half never ran -> silently dropped experts.
            self.lk_moe.set_gpu_decode_live(False)
        stream_ptr = torch.cuda.current_stream().cuda_stream
        if split:
            # The resident half is queued on the pool stream behind the doorbell;
            # joining after it is the whole point of the split -- the CPU half's
            # compute overlaps the GPU half's kernels instead of the main stream
            # standing in front of a host node while both run.
            self._pool_join_ev.record(FusedMoE.pool_stream)
            torch.cuda.current_stream().wait_event(self._pool_join_ev)
        self.lk_moe.cpu_decode(
            stream_ptr,
            bs,
            self.top_k,
            hidden_states.data_ptr(),
            topk_ids.data_ptr(),
            topk_weights.data_ptr(),
            FusedMoE.output_gpu.data_ptr(),
            real_tokens=real_tokens,
            rows_per_token=rows_per_token,
            mode=2 if split else 0,
        )

        if covered:
            # The resident half lives on the pool's side stream only when the
            # draft rows stay CPU (all_rows False). Ride-share queues it on the
            # current stream, and during capture waiting on a stream with no
            # captured work is illegal (cudaErrorStreamCaptureIsolation).
            torch.cuda.current_stream().wait_stream(FusedMoE.pool_stream)
            # `t[:n]` with n past the end truncates silently, so an undersized
            # buffer would drop expert rows without one error. Sizing is by
            # construction (max_real_tokens * k * rows_per_token); a violation
            # of that contract must be loud.
            needed = (real_tokens * rows_per_token
                      if (rows_per_token > 1 and self._pool_verify_all_rows)
                      else real_tokens)
            if needed > FusedMoE.pool_gout.shape[0]:
                raise RuntimeError(
                    f"pool decode produced {needed} rows but the shared gout "
                    f"buffer holds {FusedMoE.pool_gout.shape[0]} "
                    f"(real_tokens={real_tokens}, "
                    f"rows_per_token={rows_per_token}): sizing and launch "
                    f"disagree")
            if rows_per_token == 1:
                FusedMoE.output_gpu[:real_tokens].add_(
                    FusedMoE.pool_gout[:real_tokens])
            elif self._pool_verify_all_rows:
                # Only the all-rows (LK_VERIFY_RESIDENT) mode writes gout for
                # every row; sizing always used max_rows_per_token, so testing
                # here would add rows the GPU half never computed.
                n_rows = real_tokens * rows_per_token
                FusedMoE.output_gpu[:n_rows].add_(FusedMoE.pool_gout[:n_rows])
            else:
                for tok in range(real_tokens):
                    real_row = tok * rows_per_token
                    FusedMoE.output_gpu[real_row:real_row + 1].add_(
                        FusedMoE.pool_gout[tok:tok + 1])

        output = FusedMoE.output_gpu[:hidden_states.size(0)]
        if self.check_nan_in_output:
            torch.nan_to_num(output, nan=0.0, out=output)
        return output.to(hidden_states.dtype)
 

    def _cpu_prefill(self, hidden_states, topk_weights, topk_ids): 
        expert_ids_cpu = topk_ids.to(dtype=torch.int32, device='cpu', non_blocking=True)
        weights_cpu = topk_weights.to(dtype=torch.float32, device='cpu', non_blocking=True)
        hidden_states_cpu = hidden_states.to(device='cpu', non_blocking=True)
        output_cpu = torch.empty_like(hidden_states, dtype=torch.float32, device='cpu') 
        
        current_stream = torch.cuda.current_stream()
        current_stream.synchronize()
         
        self.lk_moe.cpu_prefill(
            hidden_states.size(0),
            expert_ids_cpu.size(1),
            expert_ids_cpu.data_ptr(),
            weights_cpu.data_ptr(),
            hidden_states_cpu.data_ptr(),
            output_cpu.data_ptr(),
            False,
        )

        output_gpu = output_cpu.to(torch.cuda.current_device(), dtype=hidden_states.dtype, non_blocking=True) 
        
        if self.check_nan_in_output:
            torch.nan_to_num(output_gpu, nan=0.0, out=output_gpu)
        
        return output_gpu
 
    # One log line per (requested, weights, resolved) combination, not per layer.
    _PREFILL_QUANT_LOGGED = set()

    def _prefill_weight_format(self) -> str:
        return self.lk_weight_format

    def _configure_prefill_quant(self) -> None:
        fmt = self._prefill_weight_format()
        w4a4 = is_prefill_w4a4(fmt)
        if w4a4:
            self.lk_moe_enable_w4a4()
        key = (fmt, w4a4)
        if key not in FusedMoE._PREFILL_QUANT_LOGGED:
            FusedMoE._PREFILL_QUANT_LOGGED.add(key)
            logger.info("[prefill] w4a4=%s (weights %s)", w4a4, fmt)

    def lk_moe_enable_w4a4(self):
        """Hand this checkpoint's calibrated FP4 activation multipliers
        (1 / input_scale) to the engine driver, which answers for itself.
        """
        drv = self._gpu_prefill_driver
        if drv is None or not drv.w4a4_support():
            return
        # mxfp4 has no global activation multiplier (per-block e8m0 scales).
        if self.lk_weight_format != "nvfp4":
            return
        gate_up = _nvfp4_gate_up_global_scale(self)
        ratio = 1.0
        if gate_up.dim() > 1 and gate_up.shape[-1] >= 2:
            gate, up = gate_up[..., 0], gate_up[..., 1]
            ratio = torch.where(gate > 0, up / gate, torch.ones_like(up)).amax()
        a13, a2 = _nvfp4_activation_mults(self)
        drv.enable_w4a4(a13.amax(), a2.amax() / ratio)

    def _gpu_prefill(self, hidden_states, topk_weights, topk_ids):
        ev, gout = self._gpu_prefill_driver.prefill_gpu(
            hidden_states, topk_ids, topk_weights)
        torch.cuda.current_stream().wait_event(ev)
        out = gout.to(hidden_states.dtype)
        if self.check_nan_in_output:
            torch.nan_to_num(out, nan=0.0, out=out)
        if is_lk_prefill_debug():
            # Diagnostic only (LK_PP_DEBUG=1): compare the GPU-tier result to
            # the CPU tier. Keyed by (layer, M) and not just layer: the tier's
            # cost path depends on M (M > 8192/topk walks the chunk loop), so
            # logging only the first call -- always a warmup shape -- leaves the
            # shape the workload actually uses unchecked. `ratio` and `cos`
            # separate a uniform scale/rounding difference (ratio ~ 1, cos ~ 1
            # with relmax a few e-3) from a structural one.
            seen = getattr(self, "_ppdbg_seen", None)
            if seen is None:
                seen = self._ppdbg_seen = set()
            M_ = hidden_states.size(0)
            # EVERY>0: compare every Nth call per layer instead of only the
            # first per shape. Warmup burns every (layer, M) key while the
            # machine is still idle, so the first-per-key policy is blind to
            # anything that only bites under live traffic (staging churn,
            # concurrent copies). A prime N avoids aliasing with the layer or
            # chunk period.
            n_ = getattr(self, "_ppdbg_calls", 0) + 1
            self._ppdbg_calls = n_
            every = get_pp_debug_every()
            if every:
                fire = n_ % every == 0
            else:
                fire = (self.layer_id, M_) not in seen
            if fire:
                seen.add((self.layer_id, M_))
                try:
                    with torch.inference_mode():
                        ref = self._cpu_prefill(hidden_states, topk_weights, topk_ids)
                    g_, r_ = out.float(), ref.float()
                    d = (g_ - r_).abs()
                    peak = r_.abs().amax().clamp_min(1e-9)
                    logger.warning(
                        "[ppdbg] layer=%s M=%d n=%d relmax=%.3e absmax=%.3e "
                        "gpu_peak=%.3e cpu_peak=%.3e ratio=%.6f cos=%.8f",
                        self.layer_id, M_, n_,
                        (d.amax() / peak).item(), d.amax().item(),
                        g_.abs().amax().item(), peak.item(),
                        ((g_ * r_).sum() / (r_ * r_).sum().clamp_min(1e-30)).item(),
                        ((g_ * r_).sum()
                         / (g_.norm() * r_.norm()).clamp_min(1e-30)).item())
                except Exception:
                    logger.exception("[ppdbg] cpu-vs-gpu compare failed layer=%s",
                                     self.layer_id)
        return out
            
    
    

@register_custom_op(out_shape="hidden_states")
def moe_forward_piecewise_cuda_graph_impl(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    router_logits: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    # only standard topk output is supported for piecewise cuda graph
    topk_output = StandardTopKOutput(
        topk_weights=topk_weights, topk_ids=topk_ids, router_logits=router_logits
    )
    forward_context = get_tc_piecewise_forward_context()
    moe_layer = forward_context.moe_layers[layer_id]
    return moe_layer.forward_impl(hidden_states, topk_output)


@register_custom_op(out_shape="hidden_states")
def fused_moe_bypassed_piecewise_cuda_graph_impl(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    top_k: int,
    topk_group: Optional[int],
    num_expert_group: Optional[int],
    correction_bias: Optional[torch.Tensor],
    renormalize: bool,
    layer_id: int,
    allow_routed_experts_capture: bool,
) -> torch.Tensor:
    topk_output = BypassedTopKOutput(
        hidden_states=hidden_states,
        raw_router_logits=router_logits,
        topk_config=TopKConfig(
            top_k=top_k,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            correction_bias=correction_bias,
            renormalize=renormalize,
            allow_routed_experts_capture=allow_routed_experts_capture,
            layer_id=layer_id,
        ),
    )
    forward_context = get_tc_piecewise_forward_context()
    moe_layer = forward_context.moe_layers[layer_id]
    return moe_layer.forward_impl(hidden_states, topk_output)

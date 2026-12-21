"""CPU tests for the FP4 compressed-tensors schemes.

Scheme selection and weight creation are pure config parsing and parameter
registration, so they run on CPU with the device capability mocked.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.quantization import auto_round
from sglang.srt.layers.quantization.auto_round import AutoRoundConfig
from sglang.srt.layers.quantization.compressed_tensors import compressed_tensors
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW4A4Fp4,
    CompressedTensorsW4A16Fp4,
    CompressedTensorsW4A16Mxfp4,
    CompressedTensorsW4A16Mxfp4MoE,
    CompressedTensorsW4A16Nvfp4MoE,
    XPUCompressedTensorsW4A4Mxfp4,
    XPUCompressedTensorsW4A4Mxfp4MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w4a16_mxfp4_moe as mxfp4_moe,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_nvfp4_moe import (
    _marlin_global_scales,
    _name_scales_per_kernel_group,
)
from sglang.srt.layers.quantization.fp4_utils import Fp4GemmRunnerBackend
from sglang.srt.runtime_context import override_platform
from sglang.test.test_utils import CustomTestCase

LINEAR_LAYER = "model.layers.0.self_attn.q_proj"
MOE_LAYER = "model.layers.0.block_sparse_moe.experts"
SM90, SM100 = (9, 0), (10, 0)

NVFP4_WEIGHTS = {
    "num_bits": 4,
    "type": "float",
    "symmetric": True,
    "strategy": "tensor_group",
    "group_size": 16,
    "dynamic": False,
}
MXFP4_WEIGHTS = dict(NVFP4_WEIGHTS, strategy="group", group_size=32)

# variant -> (format, weights, input_activations). The w4a4 variants quantize
# activations dynamically with the weights' own layout.
VARIANTS = {
    "nvfp4a16": ("nvfp4-pack-quantized", NVFP4_WEIGHTS, None),
    "nvfp4": ("nvfp4-pack-quantized", NVFP4_WEIGHTS, dict(NVFP4_WEIGHTS, dynamic=True)),
    "mxfp4a16": ("mxfp4-pack-quantized", MXFP4_WEIGHTS, None),
    "mxfp4": ("mxfp4-pack-quantized", MXFP4_WEIGHTS, dict(MXFP4_WEIGHTS, dynamic=True)),
}

# One FP8-E4M3 block scale per 32 dense K elements: MoESQ's paired-4:8 experts, where
# the Blackwell sparse MMA reads one scale per 32 elements (16 survivors of the prune).
NVFP4_G32_WEIGHTS = dict(NVFP4_WEIGHTS, group_size=32)
VARIANTS["nvfp4g32"] = ("nvfp4-pack-quantized", NVFP4_G32_WEIGHTS, None)
VARIANTS["nvfp4g32_w4a4"] = (
    "nvfp4-pack-quantized",
    NVFP4_G32_WEIGHTS,
    dict(NVFP4_G32_WEIGHTS, dynamic="local"),
)


def _make_config(variant, input_activations=...):
    quant_format, weights, default_act = VARIANTS[variant]
    return {
        "quant_method": "compressed-tensors",
        "format": quant_format,
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                # A copy: several tests edit one weight block, and the VARIANTS
                # entries above are module state they would otherwise corrupt.
                "weights": dict(weights),
                "input_activations": (
                    default_act if input_activations is ... else input_activations
                ),
            }
        },
        "ignore": ["lm_head", "re:.*block_sparse_moe.router"],
    }


class FusedMoE(torch.nn.Module):
    """find_matched_target matches on the class name, and a bare `Linear` target
    is aliased onto `FusedMoE`; the name is what makes the MoE lookup resolve."""


def _get_scheme(kind, config_dict, capability, runner_config=None):
    """`capability` drives _check_scheme_supported; the native w4a4 schemes read
    get_platform().is_blackwell instead, so both are set."""
    quant_config = (
        AutoRoundConfig.from_config(config_dict).mx_delegate
        if config_dict["quant_method"] == "auto-round"
        else CompressedTensorsConfig.from_config(config_dict)
    )
    with (
        override_platform(is_blackwell=capability >= SM100),
        mock.patch("torch.cuda.get_device_capability", return_value=capability),
    ):
        if kind == "linear":
            return quant_config.get_linear_scheme(
                torch.nn.Linear(16, 16), layer_name=LINEAR_LAYER
            )
        layer = FusedMoE()
        layer.moe_runner_config = runner_config
        return quant_config.get_moe_scheme(layer, layer_name=MOE_LAYER)


class TestFp4SchemeSelection(CustomTestCase):
    def test_xpu_mxfp4_clamped_experts_keep_w4a16(self):
        kernel = SimpleNamespace(is_xe3_arch=lambda: True)
        with (
            mock.patch.object(compressed_tensors, "_is_xpu", True),
            mock.patch.dict(sys.modules, {"sgl_kernel": kernel}),
        ):
            for limit, expected in (
                (None, XPUCompressedTensorsW4A4Mxfp4MoE),
                (10.0, CompressedTensorsW4A16Mxfp4MoE),
            ):
                with self.subTest(swiglu_limit=limit):
                    scheme = _get_scheme(
                        "moe",
                        _make_config("mxfp4"),
                        (3, 5),
                        MoeRunnerConfig(swiglu_limit=limit),
                    )
                    self.assertIs(type(scheme), expected)

    def test_xpu_mxfp4_dispatch_preserves_activation_metadata(self):
        kernel = SimpleNamespace(is_xe3_arch=lambda: True)
        with (
            mock.patch.object(compressed_tensors, "_is_xpu", True),
            mock.patch.object(compressed_tensors, "_is_cpu", False),
            mock.patch.object(CompressedTensorsConfig, "_check_scheme_supported"),
            mock.patch.dict(sys.modules, {"sgl_kernel": kernel}),
        ):
            native = {
                "quant_method": "auto-round",
                "data_type": "mx_fp",
                "bits": 4,
                "group_size": 32,
                "act_bits": 4,
            }
            for config in (native, _make_config("mxfp4")):
                with self.subTest(quant_method=config["quant_method"]):
                    self.assertIsInstance(
                        _get_scheme("linear", config, (3, 5)),
                        XPUCompressedTensorsW4A4Mxfp4,
                    )
                    self.assertIsInstance(
                        _get_scheme("moe", config, (3, 5)),
                        XPUCompressedTensorsW4A4Mxfp4MoE,
                    )
            self.assertIs(
                type(_get_scheme("moe", dict(native, act_bits=16), (3, 5))),
                CompressedTensorsW4A16Mxfp4MoE,
            )
            with self.assertRaisesRegex(NotImplementedError, "dynamic group-32"):
                _get_scheme("linear", dict(native, act_bits=16), (3, 5))
            kernel.is_xe3_arch = lambda: False
            self.assertIs(
                type(_get_scheme("moe", native, (2, 0))), CompressedTensorsW4A16Mxfp4MoE
            )
            with self.assertRaisesRegex(NotImplementedError, "requires Xe3P"):
                _get_scheme("linear", native, (2, 0))

    def test_xpu_mxfp4_reports_incompatible_kernel_build(self):
        kernel = SimpleNamespace(
            is_xe3_arch=mock.Mock(
                side_effect=RuntimeError("Unsupported XPU architecture")
            )
        )
        with (
            mock.patch.object(compressed_tensors, "_is_xpu", True),
            mock.patch.dict(sys.modules, {"sgl_kernel": kernel}),
            self.assertRaisesRegex(RuntimeError, "CRI-enabled build"),
        ):
            _get_scheme("moe", _make_config("mxfp4"), (3, 5))

    def test_auto_round_mx_inference_requires_xpu(self):
        config = AutoRoundConfig.from_config(_make_config("mxfp4a16"))
        with mock.patch.object(auto_round, "_is_xpu", False):
            with self.assertRaisesRegex(NotImplementedError, "only on Intel XPU"):
                config.get_quant_method(FusedMoE(), MOE_LAYER)

    def test_auto_round_mx_preserves_shared_expert_fusion_guard(self):
        metadata = _make_config("mxfp4a16")
        metadata["ignore"] = ["model.layers.0.mlp.shared_experts.gate_proj"]
        config = AutoRoundConfig.from_config(metadata)

        self.assertFalse(config.mx_delegate.can_fuse_shared_expert())
        self.assertFalse(config.can_fuse_shared_expert())

    def test_auto_round_mx_forwards_updated_packed_modules(self):
        metadata = _make_config("mxfp4a16")
        metadata["ignore"] = [
            f"model.layers.0.self_attn.{shard}_proj" for shard in ("q", "k", "v")
        ]
        config = AutoRoundConfig.from_config(metadata)
        layer = torch.nn.Linear(32, 32)
        layer_name = "model.layers.0.self_attn.packed_qkv"
        self.assertIsNotNone(config.mx_delegate.get_scheme_dict(layer, layer_name))

        config.update_packed_modules_mapping(
            {"packed_qkv": ["q_proj", "k_proj", "v_proj"]}
        )
        self.assertIsNone(config.mx_delegate.get_scheme_dict(layer, layer_name))

    def test_fp4_weights_with_non_nvfp4_activations_raise(self):
        """Mismatched activation quantization must not be served weight-only."""
        config = _make_config(
            "nvfp4", input_activations=dict(NVFP4_WEIGHTS, group_size=32, dynamic=True)
        )
        with self.assertRaisesRegex(NotImplementedError, "NVFP4"):
            _get_scheme("linear", config, SM90)

    def test_split_metadata_and_cli_preserve_fused_mxfp4_dispatch(self):
        """Selecting AutoRound must not change the checkpoint's expert layout."""
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE as _FusedMoE

        class RealFusedMoE(_FusedMoE):
            # get_quant_method checks isinstance(layer, FusedMoE); skip the
            # distributed __init__ and set only the field the gate reads.
            def __init__(self, serves_fused_mxfp4):
                torch.nn.Module.__init__(self)
                self.serves_fused_mxfp4 = serves_fused_mxfp4
                self.moe_runner_config = MoeRunnerConfig()

        cases = (
            (True, None, None, True),
            (False, None, None, False),
            (True, "split", None, False),
            (True, None, "auto-round", False),
            (True, "fused", "auto-round", True),
        )
        for config_class in (CompressedTensorsConfig, AutoRoundConfig):
            for serves_fused, layout, provider, expect_fused in cases:
                with self.subTest(
                    config_class=config_class,
                    serves_fused=serves_fused,
                    layout=layout,
                    provider=provider,
                ):
                    layer = RealFusedMoE(serves_fused)
                    config = _make_config("mxfp4a16")
                    if layout is not None:
                        config["expert_layout"] = layout
                    if provider is not None:
                        config["provider"] = provider
                    quant_config = config_class.from_config(config)
                    with (
                        mock.patch.object(compressed_tensors, "_is_xpu", True),
                        mock.patch.object(auto_round, "_is_xpu", True),
                        mock.patch(
                            "sglang.srt.layers.quantization.mxfp4.Mxfp4MoEMethod"
                        ) as fused_method,
                    ):
                        fused_method.return_value = "fused"
                        method = quant_config.get_quant_method(layer, prefix=MOE_LAYER)
                    if expect_fused:
                        self.assertEqual(method, "fused")
                    else:
                        self.assertIsInstance(
                            layer.scheme, CompressedTensorsW4A16Mxfp4MoE
                        )


def _noop_loader(*args, **kwargs):
    pass


def _linear_layer(scheme, output_partition_sizes=(512,)):
    layer = torch.nn.Module()
    scheme.create_weights(
        layer=layer,
        output_partition_sizes=list(output_partition_sizes),
        input_size_per_partition=2048,
        params_dtype=torch.bfloat16,
        weight_loader=_noop_loader,
    )
    return layer


def _moe_layer(scheme, is_gated=True):
    layer = torch.nn.Module()
    # FusedMoE sets moe_runner_config before create_weights; w13's shard count
    # comes from it.
    layer.moe_runner_config = MoeRunnerConfig(is_gated=is_gated)
    scheme.create_weights(
        layer=layer,
        num_experts=8,
        hidden_size=2048,
        intermediate_size_per_partition=1536,
        params_dtype=torch.bfloat16,
        weight_loader=_noop_loader,
    )
    # create_weights registers torch.empty, so until a test fills them the global
    # scales are allocator history -- and a finite-value check would then depend on
    # whatever the previous test left in the page.
    for name in ("w13_weight_global_scale", "w2_weight_global_scale"):
        if hasattr(layer, name):
            getattr(layer, name).data.fill_(2.0)
    return layer


# (name, scheme class, group size, scale dtype, has a weight global scale)
MOE_FORMATS = [
    ("nvfp4", CompressedTensorsW4A16Nvfp4MoE, 16, torch.float8_e4m3fn, True),
    ("mxfp4", CompressedTensorsW4A16Mxfp4MoE, 32, torch.uint8, False),
]


class TestWeightOnlyFp4WeightCreation(CustomTestCase):
    """Registered parameters are a contract with the checkpoint's tensor names,
    shapes and dtypes; a mismatch surfaces only as a load-time failure."""

    def test_xpu_mxfp4_dense_keeps_packed_checkpoint_layout(self):
        scheme = XPUCompressedTensorsW4A4Mxfp4()
        layer = _linear_layer(scheme)
        self.assertEqual(layer.weight_packed.shape, (512, 1024))
        self.assertEqual(layer.weight_packed.dtype, torch.uint8)
        self.assertEqual(layer.weight_scale.shape, (512, 64))
        self.assertEqual(layer.weight_scale.dtype, torch.uint8)
        self.assertFalse(hasattr(layer, "quant_config"))
        self.assertFalse(hasattr(layer, "input_global_scale"))

    def test_mxfp4_dense_requires_whole_groups_per_partition(self):
        for scheme in (CompressedTensorsW4A16Mxfp4(), XPUCompressedTensorsW4A4Mxfp4()):
            with (
                self.subTest(scheme=type(scheme).__name__),
                self.assertRaisesRegex(ValueError, "divisible by 32"),
            ):
                scheme.create_weights(
                    layer=torch.nn.Module(),
                    output_partition_sizes=[64],
                    input_size_per_partition=48,
                    params_dtype=torch.bfloat16,
                    weight_loader=_noop_loader,
                )

    def test_mismatched_fused_global_scales_are_rejected(self):
        """Both kernels take one global scale per layer, so fused projections
        (q/k/v) whose scales differ cannot be served without changing weights."""
        scheme = CompressedTensorsW4A16Fp4()
        layer = _linear_layer(scheme, output_partition_sizes=(256, 128, 128))
        layer.weight_global_scale.data.copy_(torch.tensor([2.0, 2.0, 4.0]))
        with self.assertRaisesRegex(ValueError, "share one weight_global_scale"):
            scheme.process_weights_after_loading(layer)

    def test_xpu_mxfp4_moe_keeps_packed_checkpoint_layout(self):
        layer = _moe_layer(XPUCompressedTensorsW4A4Mxfp4MoE())
        for projection, shape in (("w13", (8, 3072, 2048)), ("w2", (8, 2048, 1536))):
            with self.subTest(projection=projection):
                packed = getattr(layer, f"{projection}_weight_packed")
                scale = getattr(layer, f"{projection}_weight_scale")
                self.assertEqual(packed.shape, (*shape[:-1], shape[-1] // 2))
                self.assertEqual(scale.shape, (*shape[:-1], shape[-1] // 32))
                self.assertEqual(packed.dtype, torch.uint8)
                self.assertEqual(scale.dtype, torch.uint8)
                self.assertFalse(hasattr(layer, f"{projection}_weight_global_scale"))

    def test_mxfp4_moe_requires_whole_groups_per_partition(self):
        for hidden_size, intermediate_size in ((48, 64), (64, 48)):
            with (
                self.subTest(
                    hidden_size=hidden_size, intermediate_size=intermediate_size
                ),
                self.assertRaisesRegex(ValueError, "divisible by 32"),
            ):
                XPUCompressedTensorsW4A4Mxfp4MoE().create_weights(
                    layer=torch.nn.Module(),
                    num_experts=1,
                    hidden_size=hidden_size,
                    intermediate_size_per_partition=intermediate_size,
                    params_dtype=torch.bfloat16,
                    weight_loader=_noop_loader,
                )

    def test_moe_input_scale_registered_only_for_w4a4(self):
        """The Marlin kernel never reads it, but the split-expert loader raises
        KeyError on a checkpoint tensor with no registered destination."""
        for name, cls, *_ in MOE_FORMATS:
            with self.subTest(fmt=name):
                layer = _moe_layer(cls())
                self.assertFalse(hasattr(layer, "w13_input_global_scale"))
                self.assertFalse(hasattr(layer, "w2_input_global_scale"))
                layer = _moe_layer(cls(has_input_global_scale=True))
                self.assertEqual(layer.w13_input_global_scale.shape, (8, 2))
                self.assertEqual(layer.w2_input_global_scale.shape, (8,))

    def test_non_gated_experts_register_one_w13_shard(self):
        """Non-gated experts have only an up projection; the Marlin repack sizes
        w13 from the same is_gated flag."""
        for name, cls, group_size, _, has_global in MOE_FORMATS:
            with self.subTest(fmt=name):
                layer = _moe_layer(cls(has_input_global_scale=True), is_gated=False)
                self.assertEqual(layer.w13_weight_packed.shape, (8, 1536, 1024))
                self.assertEqual(
                    layer.w13_weight_scale.shape, (8, 1536, 2048 // group_size)
                )
                self.assertEqual(layer.w13_input_global_scale.shape, (8, 1))
                if has_global:
                    self.assertEqual(layer.w13_weight_global_scale.shape, (8, 1))

    def test_gate_up_global_scales_fold_onto_the_second_gemm(self):
        """Marlin applies one w13 global scale per expert; a checkpoint that quantized
        gate_proj and up_proj separately has two. The ratio has to end up on w2's
        scale, in the scale domain (the checkpoint's is a divisor)."""
        layer = _moe_layer(CompressedTensorsW4A16Nvfp4MoE())
        layer.w13_weight_global_scale.data.fill_(2.0)
        layer.w13_weight_global_scale.data[3, 1] = 4.0   # expert 3: up is half as wide
        layer.w2_weight_global_scale.data.fill_(2.0)
        w13, w2 = _marlin_global_scales(layer)
        self.assertTrue(torch.equal(w13, torch.full((8,), 0.5, dtype=torch.float32)))
        self.assertAlmostEqual(float(w2[3]), 0.25, places=6,
                               msg="the ratio did not ride on w2")
        self.assertAlmostEqual(float(w2[0]), 0.5, places=6,
                               msg="an expert whose halves agree was changed")


class TestGateUpFoldIsExact(CustomTestCase):
    """The claim behind the fold, on arithmetic rather than on a kernel.

    Scaling the up half by the GATE scale leaves silu(gate) * up short by the per-expert
    constant s_up / s_gate; the next thing that touches it is a linear map, so the
    constant can be paid at the output instead. The control pays it before the silu
    instead, where it is no longer a scalar multiple of anything -- same numbers, wrong.
    """

    T, K, I, H = 6, 32, 8, 16

    def _parts(self):
        g = torch.Generator().manual_seed(5)
        return (torch.randn(self.T, self.K, generator=g),
                torch.randn(self.I, self.K, generator=g),
                torch.randn(self.I, self.K, generator=g),
                torch.randn(self.H, self.I, generator=g))

    @staticmethod
    def _math(x, w_gate, w_up, w2, gs_gate, gs_up, gs2):
        """One expert's forward, with the global scales applied as the arguments say."""
        y_gate = (x @ w_gate.T) * gs_gate
        y_up = (x @ w_up.T) * gs_up
        return (torch.nn.functional.silu(y_gate) * y_up) @ w2.T * gs2

    def test_paying_the_ratio_after_the_multiplication_is_the_truth(self):
        x, w_gate, w_up, w2 = self._parts()
        s_gate, s_up, s2 = 0.7, 1.9, 0.31
        truth = self._math(x, w_gate, w_up, w2, s_gate, s_up, s2)
        folded = self._math(x, w_gate, w_up, w2, s_gate, s_gate, s2 * s_up / s_gate)
        rel = float(((truth - folded).abs() / truth.abs().clamp_min(1e-9)).max())
        self.assertLess(rel, 1e-5,
                        f"the fold drifts by {rel:g}, so it is an approximation and the "
                        "scheme must refuse instead")

    def test_paying_it_before_the_silu_is_not_the_same_thing(self):
        x, w_gate, w_up, w2 = self._parts()
        s_gate, s_up, s2 = 0.7, 1.9, 0.31
        truth = self._math(x, w_gate, w_up, w2, s_gate, s_up, s2)
        wrong = self._math(x, w_gate, w_up, w2, s_up, s_up, s2 * s_gate / s_up)
        rel = float(((truth - wrong).abs() / truth.abs().clamp_min(1e-9)).max())
        self.assertGreater(rel, 1e-2,
                           f"the control drifts by {rel:g}, no more than the fold does, "
                           "so the test above proves nothing about where the ratio "
                           "belongs")

    def test_a_three_way_fusion_still_refuses(self):
        """gate/up is two halves and one ratio; a third has nowhere to be paid."""
        scheme = CompressedTensorsW4A16Nvfp4MoE()
        layer = _moe_layer(scheme)
        layer.w13_weight_global_scale.data = torch.tensor(
            [[2.0, 2.0, 4.0]]).expand(8, 3).contiguous()
        with self.assertRaisesRegex(ValueError, "gate/up pair"):
            _marlin_global_scales(layer)

    def test_a_global_scale_that_inverts_to_nothing_refuses(self):
        """The checkpoint stores 1/scale, so a zero there means an infinite scale --
        and a scale of zero on the other side. Either leaves no ratio to carry."""
        layer = _moe_layer(CompressedTensorsW4A16Nvfp4MoE())
        layer.w13_weight_global_scale.data.fill_(2.0)
        layer.w13_weight_global_scale.data[1] = torch.tensor([0.0, 3.0])
        with self.assertRaisesRegex(ValueError, "not finite"):
            _marlin_global_scales(layer)


class TestNvfp4WideGroupSelection(CustomTestCase):
    """One scale per 32 K elements: which scheme takes it, and what it promises.

    MoESQ's paired-4:8 experts store a scale per 32 dense K elements because that is
    what the Blackwell sparse MMA reads. Nothing in this build has a kernel for a
    group wider than 16, so the choice is between the weight-only scheme at the
    checkpoint's own width and refusing. What must not happen is the native
    CompressedTensorsW4A4Nvfp4MoE taking it at group_size 16: every scale would be
    read as covering half its real extent, the weights would decode, and nothing would
    complain. Hence the SM100 rows -- on the machine the format was made for, the
    answer is still weight-only.
    """

    def test_wide_group_is_weight_only_at_the_checkpoints_width(self):
        for name, variant, capability, has_input in (
            ("weight-only SM90", "nvfp4g32", SM90, False),
            ("weight-only SM100", "nvfp4g32", SM100, False),
            ("w4a4 SM90", "nvfp4g32_w4a4", SM90, True),
            ("w4a4 SM100", "nvfp4g32_w4a4", SM100, True),
        ):
            with self.subTest(case=name):
                scheme = _get_scheme("moe", _make_config(variant), capability)
                self.assertIsInstance(scheme, CompressedTensorsW4A16Nvfp4MoE)
                self.assertEqual(scheme.group_size, 32)
                self.assertEqual(scheme.has_input_global_scale, has_input)

    def test_a_group_that_is_not_a_multiple_of_16_is_refused(self):
        """24 would leave 8 elements of every block inside a scale the kernel cannot
        read for them, so refusing is the only honest answer."""
        config = _make_config("nvfp4g32")
        config["config_groups"]["group_0"]["weights"]["group_size"] = 24
        with self.assertRaisesRegex(RuntimeError, "Unsupported FusedMoe scheme"):
            _get_scheme("moe", config, SM90)

    def test_the_scheme_refuses_a_group_it_cannot_expand(self):
        with self.assertRaisesRegex(ValueError, "multiple of"):
            CompressedTensorsW4A16Nvfp4MoE(group_size=24)

    def test_wide_group_registers_scales_at_the_checkpoint_width(self):
        scheme = CompressedTensorsW4A16Nvfp4MoE(has_input_global_scale=True,
                                                group_size=32)
        layer = _moe_layer(scheme)
        self.assertEqual(layer.w13_weight_packed.shape, (8, 2 * 1536, 2048 // 2))
        self.assertEqual(layer.w13_weight_scale.shape, (8, 2 * 1536, 2048 // 32))
        self.assertEqual(layer.w2_weight_scale.shape, (8, 2048, 1536 // 32))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.float8_e4m3fn)


class TestWideGroupScaleExpansion(CustomTestCase):
    """Duplicating each scale to the kernel's width is the same dequantization.

    The claim is about the axis the kernel reads: at K position i the value applied has
    to be the scale of the block containing i, before and after. The control is the
    plausible one-line mistake -- tiling the row instead of interleaving it, which
    keeps the shape and the multiset of values and changes only which element gets
    which scale. If that control ever agrees with the expansion, the test above is
    decoration.
    """

    ROWS, K, GROUP = 4, 256, 32

    def _scales(self):
        # Excluded patterns are the two NaN encodings; a NaN would make the
        # comparison below about NaN handling rather than about scale placement.
        raw = torch.randint(1, 96, (self.ROWS, self.K // self.GROUP),
                            dtype=torch.uint8)
        return raw.view(torch.float8_e4m3fn)

    def _expand(self, scales):
        param = torch.nn.Parameter(scales, requires_grad=False)
        _name_scales_per_kernel_group(param, self.GROUP // 16, self.K, "w13")
        return param.data

    @staticmethod
    def _applied(scales, group):
        """The scale every one of the K elements sees, in fp32."""
        return scales.to(torch.float32).repeat_interleave(group, dim=-1)

    def test_every_element_still_sees_its_own_blocks_scale(self):
        scales = self._scales()
        self.assertTrue(torch.equal(self._applied(self._expand(scales), 16),
                                    self._applied(scales, self.GROUP)))

    def test_tiling_the_row_is_not_the_same_thing(self):
        scales = self._scales()
        tiled = scales.repeat(1, self.GROUP // 16)
        self.assertEqual(tuple(tiled.shape), tuple(self._expand(scales).shape))
        self.assertFalse(
            torch.equal(self._applied(tiled, 16), self._applied(scales, self.GROUP)),
            "the control and the expansion agree, so the test above proves nothing")

    def test_a_row_that_does_not_cover_K_is_refused(self):
        param = torch.nn.Parameter(self._scales(), requires_grad=False)
        with self.assertRaisesRegex(ValueError, "no scale"):
            _name_scales_per_kernel_group(param, 2, self.K - 16, "w13")


class TestXpuMxfp4WeightOnlyMoe(CustomTestCase):
    def test_packed_weights_match_xpu_kernel_dtype(self):
        scheme = CompressedTensorsW4A16Mxfp4MoE()
        scheme.moe_runner_config = MoeRunnerConfig(swiglu_limit=10.0)
        layer = SimpleNamespace(
            w13_weight_packed=torch.tensor([[[0x81, 0xFE]]], dtype=torch.uint8),
            w2_weight_packed=torch.tensor([[[0x90, 0xFF]]], dtype=torch.uint8),
            w13_weight_scale=torch.tensor([[[127]]], dtype=torch.uint8),
            w2_weight_scale=torch.tensor([[[128]]], dtype=torch.uint8),
        )
        states = torch.ones(1, 4, dtype=torch.bfloat16)
        dispatch = StandardDispatchOutput(
            states, None, (torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int32), None)
        )
        for is_xe3, packed_dtype in ((False, torch.uint8), (True, torch.int8)):
            kernel = SimpleNamespace(
                is_xe3_arch=lambda: is_xe3,
                fused_experts=mock.Mock(return_value=states),
            )
            with (
                self.subTest(is_xe3=is_xe3),
                mock.patch.object(mxfp4_moe, "_is_xpu", True),
                mock.patch.dict(sys.modules, {"sgl_kernel": kernel}),
            ):
                scheme.apply_weights(layer, dispatch)
                args, kwargs = kernel.fused_experts.call_args
                for actual, expected in zip(
                    args[1:3], (layer.w13_weight_packed, layer.w2_weight_packed)
                ):
                    self.assertEqual(actual.dtype, packed_dtype)
                    self.assertEqual(actual.data_ptr(), expected.data_ptr())
                    self.assertEqual(expected.dtype, torch.uint8)
                self.assertIs(kwargs["w1_scale"], layer.w13_weight_scale)
                self.assertIs(kwargs["w2_scale"], layer.w2_weight_scale)
                self.assertEqual(kwargs["swiglu_limit"], 10.0)


class TestWeightOnlyFp4BackendSelection(CustomTestCase):
    """Test weight-only FP4 backend selection and MoE routed scaling."""

    def test_mxfp4_routed_scale_is_applied_in_topk(self):
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            _fuses_routed_scaling_factor_in_topk,
        )
        from sglang.srt.layers.moe.topk import TopK
        from sglang.srt.layers.moe.utils import MoeRunnerBackend
        from sglang.srt.layers.quantization import mxfp4
        from sglang.srt.runtime_context import get_context

        hidden = torch.zeros(2, 4)
        logits = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 1.0, 0.0]])
        method = compressed_tensors.CompressedTensorsFusedMoEMethod(None)
        # MXFP4 Marlin's combine does not apply an output scale. NVFP4
        # retains output scaling and must not also fold it into TopK.
        for scheme, backend, expected_sum in (
            (CompressedTensorsW4A16Mxfp4MoE(), MoeRunnerBackend.MARLIN, 2.5),
            (CompressedTensorsW4A16Nvfp4MoE(), MoeRunnerBackend.MARLIN, 1.0),
            (None, MoeRunnerBackend.MARLIN, 2.5),
            (None, MoeRunnerBackend.TRITON, 1.0),
        ):
            module = type(scheme).__module__ if scheme is not None else mxfp4.__name__
            with (
                self.subTest(scheme=type(scheme).__name__, backend=backend),
                mock.patch(f"{module}.MoeRunner"),
                mock.patch.object(
                    mxfp4, "get_moe_runner_backend", return_value=backend
                ),
                get_context().override_server_args(),
            ):
                if scheme is None:
                    quant_method = mxfp4.Mxfp4MoEMethod(prefix=MOE_LAYER)
                else:
                    method.create_moe_runner(
                        SimpleNamespace(scheme=scheme), MoeRunnerConfig()
                    )
                    quant_method = method
                fold_scale = _fuses_routed_scaling_factor_in_topk(quant_method, backend)
                router = TopK(
                    top_k=2,
                    layer_id=0,
                    routed_scaling_factor=2.5,
                    apply_routed_scaling_factor_on_output=fold_scale,
                )
                output = router.forward_native(hidden, logits)
                torch.testing.assert_close(
                    output.topk_weights.sum(dim=-1),
                    torch.full((2,), expected_sum),
                )

    def _use_flashinfer(
        self, backend, is_blackwell=True, dtype=torch.bfloat16, cudnn_version=92301
    ):
        """cudnn_version=None simulates cuDNN not being installed."""
        from sglang.srt.layers.quantization import fp4_utils
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            compressed_tensors_w4a16_nvfp4 as scheme_module,
        )

        cudnn = (
            None
            if cudnn_version is None
            else SimpleNamespace(backend_version=lambda: cudnn_version)
        )
        with (
            mock.patch.object(fp4_utils, "FP4_GEMM_RUNNER_BACKEND", backend),
            override_platform(is_blackwell=is_blackwell),
            mock.patch.dict(sys.modules, {"cudnn": cudnn}),
        ):
            return scheme_module._use_flashinfer_bf16_fp4(dtype)

    def test_fp16_activations_fall_back_to_marlin(self):
        """mm_bf16_fp4 supports only bf16 activations."""
        self.assertFalse(
            self._use_flashinfer(
                Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL, dtype=torch.float16
            )
        )

    def test_old_or_missing_cudnn_is_rejected_at_load(self):
        """FlashInfer checks the cuDNN version only on the first GEMM, and torch
        may pin a cuDNN older than the 9.23.1 it needs."""
        for version, found in ((92000, "found 92000"), (None, "not installed")):
            with self.subTest(cudnn_version=version):
                with self.assertRaisesRegex(ValueError, found):
                    self._use_flashinfer(
                        Fp4GemmRunnerBackend.FLASHINFER_CUDNN, cudnn_version=version
                    )
        # CuTe-DSL does not use cuDNN.
        self.assertTrue(
            self._use_flashinfer(
                Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL, cudnn_version=None
            )
        )

    def test_flashinfer_backend_before_blackwell_raises(self):
        with self.assertRaisesRegex(ValueError, "requires SM100"):
            self._use_flashinfer(
                Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL, is_blackwell=False
            )


class TestW4A4Fp4ApplyWeights(CustomTestCase):
    """CompressedTensorsW4A4Fp4.apply_weights with the FP4 quant and GEMM faked
    by shape: the activation it quantizes, the pre-quantized input it takes
    from the fused SiLU-and-mul + NVFP4 quant, and the output shape."""

    W_N, K = 24, 64

    def _layer(self, accepts_prequantized=False):
        return SimpleNamespace(
            weight_packed=torch.zeros(self.W_N, self.K // 2, dtype=torch.uint8),
            weight_scale=torch.zeros(self.W_N, self.K // 16, dtype=torch.float8_e4m3fn),
            alpha=torch.ones(1, dtype=torch.float32),
            input_global_scale=torch.ones(1),
            params_dtype=torch.bfloat16,
            _accepts_prequantized_fp4=accepts_prequantized,
        )

    def _apply(self, layer, x):
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            compressed_tensors_w4a4_nvfp4 as scheme_module,
        )

        self.quantized, self.gemm_inputs = [], []

        def fp4_quantize(x, global_scale):
            self.quantized.append(tuple(x.shape))
            return (
                torch.zeros(x.shape[0], x.shape[1] // 2, dtype=torch.uint8),
                torch.zeros(x.shape[0], x.shape[1] // 16, dtype=torch.uint8),
            )

        def fp4_gemm(x_fp4, w, x_sf, w_sf, alpha, out_dtype, n):
            self.gemm_inputs.append(x_fp4)
            return torch.zeros(x_fp4.shape[0], n, dtype=out_dtype)

        with (
            mock.patch.object(scheme_module, "fp4_quantize", fp4_quantize),
            mock.patch.object(scheme_module, "fp4_gemm", fp4_gemm),
            mock.patch.object(scheme_module, "enable_flashinfer_fp4_gemm", False),
        ):
            return CompressedTensorsW4A4Fp4().apply_weights(layer, x)

    def test_leading_dims_are_flattened_then_restored(self):
        out = self._apply(
            self._layer(), torch.zeros(2, 3, self.K, dtype=torch.bfloat16)
        )
        self.assertEqual(self.quantized, [(6, self.K)])
        self.assertEqual(out.shape, (2, 3, self.W_N))


if __name__ == "__main__":
    unittest.main()

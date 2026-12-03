"""The weight-only NVFP4 MoE has to answer for the host half too.

With the hybrid feature on and no explicit resident list, every MoE layer is a HOST
layer (lk_moe_env.is_lk_moe_gpu_resident_layer). Two things follow for a scheme, and the
weight-only NVFP4 one had neither:

  1. its expert tensors are built on the CPU, because the host engine reads them where
     they are instead of through a kernel;
  2. process_weights_after_loading must not prepare a GPU kernel the host half never
     calls -- and must still prepare one for a resident layer.

The host path then goes through FusedMoE._do_process_weights_after_loading, which picks
the host format from the quant method / scheme class. The weight-only scheme was not in
that table, so it got no engine: the launch died later, inside decode graph capture, as
    AttributeError: 'NoneType' object has no attribute 'set_gpu_decode_live'
(layer.py, on self.lk_moe being None).

Every test here has a control on the OTHER side of the same branch, because an early
return that returns for everybody would pass a one-sided version of this file.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.fused_moe_triton import layer as layer_mod
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsFusedMoEMethod,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_nvfp4_moe import (  # noqa: E501
    CompressedTensorsW4A16Nvfp4MoE,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

NUM_EXPERTS = 2
HIDDEN = 128  # Marlin wants hidden % 128 and intermediate % 64 to be whole
INTERMEDIATE = 64
GROUP = 32  # the MoESQ checkpoint's scale group


class _Layer(layer_mod.FusedMoE):
    """A FusedMoE that skips the real constructor: these tests judge which code a
    scheme runs, not the layer's plumbing. isinstance(layer, FusedMoE) -- the test the
    schemes make -- still holds, which is the whole point of subclassing."""

    def __init__(self, resident: bool):
        torch.nn.Module.__init__(self)
        self.is_gpu_resident_layer = resident
        self.moe_runner_config = SimpleNamespace(is_gated=True)

    def _register(self, device):
        e, two_i, h, i, g = NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN, INTERMEDIATE, GROUP

        def filled(shape, dtype, value):
            return torch.nn.Parameter(
                torch.zeros(shape, dtype=dtype, device=device) + value,
                requires_grad=False,
            )

        self.register_parameter(
            "w13_weight_packed",
            torch.nn.Parameter(
                torch.arange(e * two_i * (h // 2), dtype=torch.uint8, device=device)
                .reshape(e, two_i, h // 2)
                .clamp(max=120),
                requires_grad=False,
            ),
        )
        self.register_parameter(
            "w2_weight_packed",
            torch.nn.Parameter(
                torch.arange(e * h * (i // 2), dtype=torch.uint8, device=device)
                .reshape(e, h, i // 2)
                .clamp(max=120),
                requires_grad=False,
            ),
        )
        # Distinct scale bytes per position, so a wrong stride shows up as a wrong
        # value rather than as an unchanged tensor.
        for name, shape in (
            ("w13_weight_scale", (e, two_i, h // g)),
            ("w2_weight_scale", (e, h, i // g)),
        ):
            n = 1
            for s in shape:
                n *= s
            self.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.linspace(0.25, 1.0, n, dtype=torch.float32)
                    .to(torch.float8_e4m3fn)
                    .reshape(shape)
                    .to(device),
                    requires_grad=False,
                ),
            )
        self.register_parameter(
            "w13_weight_global_scale",
            filled((e, 2), torch.float32, 2.0),  # stored as a divisor
        )
        self.register_parameter(
            "w2_weight_global_scale", filled((e,), torch.float32, 4.0)
        )
        self.params_dtype = torch.bfloat16
        self.hidden_size = h
        self.intermediate_size_per_partition = i


class TestHostHalfBuildsOnCpu(CustomTestCase):
    def _create(self, resident):
        scheme = CompressedTensorsW4A16Nvfp4MoE(group_size=GROUP)
        layer = _Layer(resident)
        scheme.create_weights(
            layer,
            num_experts=NUM_EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            params_dtype=torch.bfloat16,
        )
        return layer

    def test_a_host_layer_is_built_on_the_cpu(self):
        layer = self._create(resident=False)
        for name in (
            "w13_weight_packed",
            "w2_weight_packed",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_global_scale",
            "w2_weight_global_scale",
        ):
            self.assertEqual(
                getattr(layer, name).device.type,
                "cpu",
                f"{name} was built on {getattr(layer, name).device}: the host engine "
                "reads the expert tensors where they are, so a GPU copy is memory "
                "this layer pays for and never touches",
            )

    def test_a_holder_that_is_not_a_fusedmoe_keeps_torches_default(self):
        """The device choice is about the layer's role, not about this scheme always
        wanting a device. It used to be `torch.cuda.current_device()` for everything
        that was not a resident FusedMoE, which put a unit test's weights on whatever
        GPU the runner happened to see."""
        scheme = CompressedTensorsW4A16Nvfp4MoE(group_size=GROUP)
        layer = torch.nn.Module()  # registers parameters, is not a FusedMoE
        layer.moe_runner_config = SimpleNamespace(is_gated=True)
        scheme.create_weights(
            layer,
            num_experts=NUM_EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            params_dtype=torch.bfloat16,
        )
        self.assertEqual(layer.w13_weight_packed.device.type, "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "needs a device to check")
    def test_a_resident_layer_is_still_built_on_the_gpu(self):
        """The control. Without it, 'device = cpu' unconditionally passes the test
        above and quietly moves every resident model's experts to the host."""
        try:  # the context this call creates is the only thing between this check and
            device = torch.cuda.current_device()  # a machine where somebody else has
        except Exception as exc:  # the memory filled up -- report that, do not fail
            self.skipTest(f"no usable cuda device: {exc}")
        layer = self._create(resident=True)
        self.assertEqual(
            layer.w13_weight_packed.device,
            torch.device("cuda", device),
            "a resident layer's experts left the device it runs its GEMM on",
        )


class TestHostHalfSkipsTheKernelPrep(CustomTestCase):
    def _run(self, resident, group_size=GROUP):
        scheme = CompressedTensorsW4A16Nvfp4MoE(group_size=group_size)
        layer = _Layer(resident)
        layer._register(device="cpu")
        scales = {
            n: getattr(layer, n).data.view(torch.uint8).clone()
            for n in ("w13_weight_scale", "w2_weight_scale")
        }
        global_scales = {
            n: getattr(layer, n).data.clone()
            for n in ("w13_weight_global_scale", "w2_weight_global_scale")
        }
        with mock.patch(
            "sglang.srt.layers.quantization.marlin_utils_fp4."
            "prepare_moe_nvfp4_layer_for_marlin"
        ) as repack:
            scheme.process_weights_after_loading(layer)
        return layer, repack, scales, global_scales

    def test_a_host_layer_keeps_what_the_engine_reads(self):
        layer, repack, scales, global_scales = self._run(resident=False)
        repack.assert_not_called()
        for name in ("w13_weight_packed", "w2_weight_packed"):
            self.assertTrue(
                hasattr(layer, name),
                f"{name} was renamed away: _process_nvfp4 takes its pointer from the "
                "_packed attribute and falls back to 1.0-gold weights when it is gone",
            )
        for name, before in global_scales.items():
            self.assertTrue(
                hasattr(layer, name),
                f"{name} is gone, so the engine would default every expert's global "
                "scale to 1.0",
            )
            self.assertTrue(
                torch.equal(getattr(layer, name).data, before),
                f"{name} was rewritten: _process_nvfp4 inverts the checkpoint's "
                "divisor itself, so inverting it here squares the scale",
            )
        self.assertFalse(hasattr(layer, "w13_weight_scale_2"))
        for name, before in scales.items():
            after = getattr(layer, name).data.view(torch.uint8)
            self.assertEqual(
                after.shape, before.shape,
                f"{name} was relaid out for a GPU kernel this layer never calls: the "
                "host engine reads the group the checkpoint declared",
            )
            self.assertTrue(
                torch.equal(after, before),
                f"{name} changed value on the way to the host engine, which reads "
                "these bytes as they are",
            )

    def test_a_resident_layer_still_gets_its_kernel(self):
        """The control for the split: a resident layer must still be repacked, renamed,
        folded and laid out for its own kernel -- the widening the host layer no longer
        sees is exactly what that kernel needs."""
        layer, repack, scales, _ = self._run(resident=True)
        repack.assert_called_once()
        self.assertEqual(repack.call_args.kwargs["group_size"], 16)
        self.assertFalse(hasattr(layer, "w13_weight_packed"))
        self.assertTrue(hasattr(layer, "w13_weight_scale_2"))
        self.assertFalse(hasattr(layer, "w13_weight_global_scale"))
        for name, before in scales.items():
            after = getattr(layer, name).data.view(torch.uint8)
            self.assertEqual(after.shape[-1], before.shape[-1] * GROUP // 16)
            self.assertTrue(
                torch.equal(after[..., :: GROUP // 16], before),
                f"{name}: the widened scales are not the originals at their old "
                "positions, so a group would be named by another group's scale",
            )
        # 2.0 stored as a divisor is a scale of 0.5, and gate != up here (both 2.0) so
        # no fold moves anything onto w2.
        self.assertTrue(
            torch.allclose(layer.w13_weight_scale_2.data, torch.full((2, 2), 0.5)),
            layer.w13_weight_scale_2.data,
        )

    def test_a_group_16_checkpoint_is_left_alone(self):
        """Nothing about the host half is group-32 specific except the widening, so a
        native-group layer must reach the engine with its scales untouched."""
        layer, repack, scales, _ = self._run(resident=False, group_size=16)
        repack.assert_not_called()
        for name, before in scales.items():
            self.assertTrue(
                torch.equal(getattr(layer, name).data.view(torch.uint8), before),
                f"{name} changed shape or value for a checkpoint that needed neither",
            )


class TestHostFormatTable(CustomTestCase):
    """_do_process_weights_after_loading is the one place the host format is decided.
    A scheme absent from it gets no engine at all."""

    def _run(self, scheme):
        layer = SimpleNamespace(
            quant_method=object.__new__(CompressedTensorsFusedMoEMethod),
            scheme=scheme,
            lk_weight_format=None,
            _process_nvfp4=mock.Mock(),
            _process_wna16=mock.Mock(),
        )
        handled = layer_mod.FusedMoE._do_process_weights_after_loading(layer)
        return handled, layer

    def test_the_weight_only_scheme_selects_the_nvfp4_host_format(self):
        handled, layer = self._run(CompressedTensorsW4A16Nvfp4MoE(group_size=GROUP))
        self.assertTrue(handled, "no host format was selected, so no engine follows")
        self.assertEqual(layer.lk_weight_format, "nvfp4")
        layer._process_nvfp4.assert_called_once_with(
            True
        )  # compressed-tensors stores a divisor

    def test_a_scheme_not_in_the_table_is_still_refused(self):
        """The control: the entry above must be what makes it work, not a fallthrough."""

        class _Unrelated:
            pass

        handled, layer = self._run(_Unrelated())
        self.assertFalse(handled)
        self.assertIsNone(layer.lk_weight_format)
        layer._process_nvfp4.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=3)

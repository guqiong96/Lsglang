"""The gate and the activation a model declares are the ones lk_moe is given (no CUDA).

Two facts about every MoE layer travel to lk_moe: whether the experts have a gate
projection, and which of its activation ids to compute (the list in moe_v2_base.h).
Both used to come out of a list of architecture names, so the first gate-less model
that named itself with is_gated=False rather than appearing in that list was told it
had a gate -- and since relu2 was only reachable through that answer, it also got id
0 = silu. lk_moe then reads the one matrix such an expert has as the gate half of a
two-matrix layout and the neighbouring expert's bytes as the up half: the experts
compute silu of another expert's weights, silently.

An activation id this side cannot name is not an error inside lk_moe -- a gated
layer with an unmapped name computes silu, the number every layer used before the
type existed -- so most rows below are number checks. The gate-less layout is the
exception: it has two shapes and nothing else, and a layer that names another
function has to stop here rather than get relu(x)^2.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


def _build(**kw):
    """One layer as a model file builds its experts, on CPU, at the widths of the
    gate-less latent MoE (H=768, I=4096, 512 routed experts, top-10)."""
    with get_context().override_server_args(model_path="dummy"), get_parallel().override(
        moe_ep_size=1, moe_ep_rank=0, moe_tp_size=1, moe_tp_rank=0, tp_size=1, tp_rank=0
    ):
        return FusedMoE(
            num_experts=2,
            top_k=kw.pop("top_k", 10),
            hidden_size=768,
            intermediate_size=4096,
            layer_id=0,
            reduce_results=False,
            prefix="experts",
            params_dtype=torch.float32,
            **kw,
        )


class TestLkMoeGateAndActivation(CustomTestCase):
    # (activation as the model names it, is_gated as the model passes it,
    #  the clamp scale it names, lk_moe's id)
    CASES = [
        ("silu", True, None, 0),
        ("gelu_new", True, None, 0),  # an unnamed name answers silu, and no more
        ("swigluoai", True, None, 1),
        ("situ", True, None, 3),
        ("gelu", True, None, 4),  # GeGLU
        ("gelu_pytorch_tanh", True, None, 4),
        ("relu2", False, None, 2),  # NemotronH: names relu2, no clamp
        ("relu2", False, 16.0, 5),  # Nemotron Shortcut / Mistral 5: tanh soft clamp
        # Step3.5 / Step5 / Bailing-MoE-V3: plain silu with the clamp on silu(gate).
        ("silu", True, 7.0, 6),
    ]

    def test_activation_named_by_the_model_is_the_type_lk_moe_gets(self):
        for activation, gated, clamp, expected in self.CASES:
            with self.subTest(activation=activation, gated=gated, clamp=clamp):
                kw = {"gemm1_alpha": 4.0} if activation == "situ" else {}
                if clamp is not None:
                    kw["gemm1_clamp_limit"] = clamp
                layer = _build(activation=activation, is_gated=gated, **kw)
                self.assertEqual(layer.activation_type, expected)
                self.assertEqual(layer.has_gate_proj, gated)

    def test_the_clamp_scale_travels_to_lk_moe_as_the_limit(self):
        # The id names a function of one scale; a type 5 whose scale never arrived
        # would compute tanh(x/0).
        layer = _build(activation="relu2", is_gated=False, gemm1_clamp_limit=16.0)
        self.assertEqual(layer.activation_type, 5)
        self.assertEqual(layer.swiglu_clamp_limit, 16.0)

    # (activation as the model names it, the alpha it names, the clamp it names,
    #  lk_moe's id)
    ALPHA_CASES = [
        ("silu", None, None, 0),
        # GPT-OSS (models/gpt_oss.py:207-239) and MiniMax M3 (:457-462) name plain
        # silu and put the shape in the scalars: gate*sigmoid(alpha*gate)*(up+1).
        ("silu", 1.702, 7.0, 1),
        ("sigmoid", 1.702, 7.0, 1),
        ("swigluoai", 1.702, 7.0, 1),
        ("situ", 4.0, 7.0, 3),
    ]

    def test_a_named_alpha_selects_the_type_that_reads_it(self):
        # Only ids 1 and 3 read gemm1_alpha. At alpha 1.702 and a limit of 7, id 0
        # dropped the alpha and the (up+1) and measured 30-70% off the trained one.
        for activation, alpha, limit, expected in self.ALPHA_CASES:
            with self.subTest(activation=activation, alpha=alpha):
                kw = {}
                if alpha is not None:
                    kw["gemm1_alpha"] = alpha
                if limit is not None:
                    kw["gemm1_clamp_limit"] = limit
                layer = _build(activation=activation, is_gated=True, **kw)
                self.assertEqual(layer.activation_type, expected)

    def test_the_two_clamp_scales_stay_two_functions(self):
        # DeepSeek's swiglu_limit clamps the gate before the sigmoid (type 0),
        # gemm1_clamp_limit clamps silu(gate) after it (id 6): the kwarg decides.
        layer = _build(activation="silu", is_gated=True, swiglu_limit=10.0)
        self.assertEqual(layer.activation_type, 0)
        self.assertEqual(layer.swiglu_limit, 10.0)
        with self.assertRaises(ValueError):
            _build(activation="silu", is_gated=True, swiglu_limit=10.0,
                   gemm1_clamp_limit=7.0)

    def test_a_scale_no_type_reads_stops(self):
        # GeGLU ignores gemm1_alpha; upstream states the same with an assert of its
        # own (moe_runner/triton_utils/fused_moe.py:953).
        with self.assertRaises(ValueError):
            _build(activation="gelu", is_gated=True, gemm1_alpha=1.702)

    def test_gate_less_layer_naming_another_function_stops(self):
        # lk_moe's gate-less arm is relu(x)^2 (id 2) and its tanh variant (id 5);
        # handing it silu or gelu would silently square a ReLU instead.
        for activation in ("silu", "gelu", "gelu_pytorch_tanh", "swigluoai", "situ"):
            with self.subTest(activation=activation), self.assertRaises(ValueError):
                _build(activation=activation, is_gated=False, gemm1_alpha=4.0)

    def test_squared_relu_with_a_gate_projection_stops(self):
        with self.assertRaises(ValueError):
            _build(activation="relu2", is_gated=True)

    def test_situ_stops_when_the_checkpoint_names_no_softcap(self):
        with self.assertRaises(ValueError):
            _build(activation="situ", is_gated=True)

    def test_is_gated_decides_the_gate_projection_not_the_architecture_name(self):
        # The name the old rule knew must not change either answer: is_gated says
        # what the experts have, whatever the architecture is called.
        for name in ("NemotronHForCausalLM", "MistralLarge5ForConditionalGeneration"):
            for gated, activation, expected in ((True, "silu", 0), (False, "relu2", 2)):
                with self.subTest(arch=name, gated=gated), patch(
                    "sglang.srt.arg_groups.model_override_base.memoized_model_config_of",
                    return_value=type("C", (), {"hf_config": type(
                        "H", (), {"architectures": [name]})()}),
                ):
                    layer = _build(activation=activation, is_gated=gated)
                    self.assertEqual(layer.has_gate_proj, gated)
                    self.assertEqual(layer.activation_type, expected)


if __name__ == "__main__":
    unittest.main()

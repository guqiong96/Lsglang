"""Kimi-K3's SiTU activation reaches lk_moe as a TYPE, not as a guess (GitHub #39).

K3's MoE declares ``activation="situ"`` together with the checkpoint's
(``activation_situ_beta``, ``activation_situ_linear_beta``) pair, which FusedMoE
sees as ``gemm1_alpha`` / ``gemm1_clamp_limit``. lk_moe computes the activation
from one integer, ``MOEConfigV2.activation_type`` -- so a layer whose string is
"situ" but whose type is still 0 (silu) runs the wrong maths and says nothing.
Kimi K2/K2.5's KDA model passes the same pair, so the mapping serves both.

Three links, one test each: the string -> type table, the loud refusal when the
checkpoint's softcap is missing (a missing beta is a wiring bug, not a default --
silu's ``beta`` is infinite, SiTU's absent would divide by zero), and the pair
inside the cfg handed to lk_moe. The controls are what make the PASS mean
something: a plain silu layer must keep the cfg's defaults, and a checkpoint that
declares only a hard clamp must still arrive as a hard clamp.

    python3 -m pytest test/registered/unit/lk_moe/test_lk_situ_wiring.py -v
"""

import unittest

import lk_moe
import torch

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

BETA, LINEAR_BETA = 4.0, 25.0     # K3's activation_situ_beta / _linear_beta
E, H, I = 2, 64, 64


def build(activation, **activation_scalars):
    return FusedMoE(num_experts=E, hidden_size=H, intermediate_size=I, layer_id=0,
                    top_k=1, params_dtype=torch.bfloat16, quant_config=None,
                    activation=activation, **activation_scalars)


class TestLkSituWiring(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29651)

    def cfg_of(self, layer):
        # The sizing bits come from a booted server, which this file does not
        # start; the activation links are what is under test here.
        layer.max_num_seqs, layer.max_num_batched_tokens = 8, 256
        cfg = lk_moe.MOEConfigV2()
        layer._fill_lk_cfg(cfg)
        return cfg

    def test_activation_string_names_the_lk_activation_type(self):
        self.assertEqual(build("silu").activation_type, 0)
        self.assertEqual(build("swigluoai", gemm1_alpha=1.702).activation_type, 1)
        self.assertEqual(build("situ", gemm1_alpha=BETA).activation_type, 3)

    def test_situ_without_the_softcap_is_refused(self):
        # beta is the one scalar SiTU cannot do without: it divides by it.
        with self.assertRaises(ValueError):
            build("situ", gemm1_clamp_limit=LINEAR_BETA)

    def test_the_situ_pair_reaches_the_lk_cfg(self):
        cfg = self.cfg_of(build("situ", gemm1_alpha=BETA,
                                gemm1_clamp_limit=LINEAR_BETA))
        self.assertEqual(cfg.activation_type, 3)
        self.assertEqual(cfg.swiglu_alpha, BETA)
        self.assertEqual(cfg.swiglu_limit, LINEAR_BETA)

    def test_a_plain_silu_layer_leaves_the_activation_scalars_alone(self):
        # Control for the two lines above: nothing declared them, so the cfg keeps
        # the library's own defaults rather than some other model's numbers.
        cfg = self.cfg_of(build("silu"))
        self.assertEqual(cfg.activation_type, 0)
        self.assertEqual(cfg.swiglu_limit, 0.0)

    def test_a_declared_hard_clamp_arrives_as_a_hard_clamp(self):
        cfg = self.cfg_of(build("silu", swiglu_limit=7.0))
        self.assertEqual(cfg.swiglu_limit, 7.0)


if __name__ == "__main__":
    unittest.main()

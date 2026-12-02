"""Prefill's tie-broken top-k is opt-in; decode's is the default.

Same knob, two prices: prefill sorts a full-width score matrix per layer, which
is the whole long-prefill gap, while decode sorts a few hundred blocks per row
and measured free. The control checks an explicit override is honoured, so a
drifted default cannot pass by accident.
"""

import unittest

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestQsaTopkDefaults(CustomTestCase):
    def test_prefill_defaults_to_the_fused_kernel(self):
        if envs.SGLANG_QSA_DETERMINISTIC_TOPK.is_set():
            self.skipTest("SGLANG_QSA_DETERMINISTIC_TOPK is set in this environment")
        self.assertFalse(envs.SGLANG_QSA_DETERMINISTIC_TOPK.get())

    def test_decode_defaults_to_tie_broken(self):
        var = envs.SGLANG_QSA_DETERMINISTIC_DECODE_TOPK
        if var.is_set():
            self.skipTest("SGLANG_QSA_DETERMINISTIC_DECODE_TOPK is set in this environment")
        self.assertTrue(var.get())

    def test_an_explicit_choice_still_wins(self):
        for var in (envs.SGLANG_QSA_DETERMINISTIC_TOPK,
                    envs.SGLANG_QSA_DETERMINISTIC_DECODE_TOPK):
            for value in (True, False):
                with var.override(value):
                    self.assertEqual(var.get(), value)


if __name__ == "__main__":
    unittest.main()

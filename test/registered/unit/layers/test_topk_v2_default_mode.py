"""The V4 top-k defaults to upstream's mode: exact values, set not fixed.

Mode 1 is upstream sglang's default, and it is this line's default again: the
declared values are exactly torch.topk's. Mode 2 additionally makes the selected
SET a function of the input, which costs a tie-break pass -- it stays reachable
for the runs that need it, and the DSA decode context-parallel merge asks for it
per call whatever the process-wide default is. The control checks that an
explicit override is honoured; without it this test would only prove that a
constant is a constant.
"""

import unittest

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTopkV2DefaultMatchesUpstream(CustomTestCase):
    def test_unset_means_mode_one(self):
        if envs.SGLANG_TOPK_V2_MODE.is_set():
            self.skipTest("SGLANG_TOPK_V2_MODE is set in this environment")
        self.assertEqual(envs.SGLANG_TOPK_V2_MODE.get(), 1)

    def test_an_explicit_choice_still_wins(self):
        # Control: the reader follows the environment, so a mode chosen on purpose
        # (fast for a benchmark, deterministic for a reproducibility run) is honoured.
        for mode in (0, 1, 2):
            with envs.SGLANG_TOPK_V2_MODE.override(mode):
                self.assertEqual(envs.SGLANG_TOPK_V2_MODE.get(), mode)

    def test_the_control_would_see_a_different_default(self):
        # If the default drifted away from upstream's 1, the first check above would
        # fail; this pins the two apart so the control cannot go vacuous.
        with envs.SGLANG_TOPK_V2_MODE.override(2):
            self.assertNotEqual(envs.SGLANG_TOPK_V2_MODE.get(), 1)


if __name__ == "__main__":
    unittest.main()

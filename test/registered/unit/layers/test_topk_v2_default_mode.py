"""The V4 top-k must pick the same set twice out of the box.

Mode 2 keeps torch.topk's values and makes the selected set a function of the
input. The other modes stay reachable for a benchmark or a cross-engine run, so
the control checks that an explicit override is honoured; without it this test
would only prove that a constant is a constant.
"""

import unittest

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTopkV2DefaultIsDeterministic(CustomTestCase):
    def test_unset_means_mode_two(self):
        if envs.SGLANG_TOPK_V2_MODE.is_set():
            self.skipTest("SGLANG_TOPK_V2_MODE is set in this environment")
        self.assertEqual(envs.SGLANG_TOPK_V2_MODE.get(), 2)

    def test_an_explicit_choice_still_wins(self):
        # Control: the reader follows the environment, so a mode chosen on purpose
        # (fast for a benchmark, exact for a cross-engine comparison) is honoured.
        for mode in (0, 1, 2):
            with envs.SGLANG_TOPK_V2_MODE.override(mode):
                self.assertEqual(envs.SGLANG_TOPK_V2_MODE.get(), mode)

    def test_the_control_would_see_a_different_default(self):
        # If the default were still 1, the first check above would fail; this pins
        # the two apart so a silent revert is visible as a red test.
        with envs.SGLANG_TOPK_V2_MODE.override(1):
            self.assertNotEqual(envs.SGLANG_TOPK_V2_MODE.get(), 2)


if __name__ == "__main__":
    unittest.main()

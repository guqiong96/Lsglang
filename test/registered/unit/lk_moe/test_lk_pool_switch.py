"""The pool switch doctrine (GitHub #41): MACHINERY is not SIZE.

``is_lk_pool_enabled()`` answers "does the pool world exist" (registry, pump,
fences, global region). The C++ side opens that world when EITHER half is on
(moe_v2_gpu_prefill.cu):

    pool_member = (pool_slots > 0 && pool_cache) || engine != ""

so ``LK_POOL_SLOTS=0`` with the GPU-prefill tier on opens the pump while the
old python switch (``slots > 0``) said "pool off": layers went unregistered,
the capture park and the replay fence wait were skipped, and decode read rows
nothing had published -- the issue-#41 gibberish.

The expectations below are computed from the C++ formula above, NOT from the
python predicates, so this file pins the two sides together rather than
re-stating the implementation. The contrast cases are the proof the file is
not tautological: the old ``slots > 0`` switch FAILS the (slots=0, tier-on)
row, and any future move of the ``LK_POOL_DECODE`` default back onto the
machinery switch fails the row that pins it to the cache size.

    python3 -m pytest test/registered/unit/lk_moe/test_lk_pool_switch.py -v
"""

import os
import unittest

from sglang.srt.utils import lk_moe_env
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_ENV_KEYS = (
    "LK_MOE_HYBRID_ENABLED",
    "LK_POOL_SLOTS",
    "LK_POOL_DECODE",
    "LK_GPU_PREFILL_MIN_TOKENS",
    "LK_GPU_PREFILL_ENGINE",
)


class TestPoolSwitchDoctrine(CustomTestCase):
    def setUp(self):
        self._env_backup = {k: os.environ.pop(k, None) for k in _ENV_KEYS}

    def tearDown(self):
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _set(self, master, slots, prefill_min):
        os.environ["LK_MOE_HYBRID_ENABLED"] = "1" if master else "0"
        os.environ["LK_POOL_SLOTS"] = str(slots)
        os.environ["LK_GPU_PREFILL_MIN_TOKENS"] = str(prefill_min)

    def _cpp_mirror(self, master, slots, prefill_min):
        """The C++ membership formula for a non-resident main layer
        (pool_cache true there), spelled the way moe_v2_gpu_prefill.cu does."""
        if not master:
            return False
        engine_on = prefill_min > 0  # get_gpu_prefill_engine() != ""
        return (slots > 0) or engine_on

    def test_machinery_matches_the_cpp_membership_formula(self):
        for master in (False, True):
            for slots in (0, 12):
                for prefill_min in (0, 1024):
                    self._set(master, slots, prefill_min)
                    self.assertEqual(
                        lk_moe_env.is_lk_pool_enabled(),
                        self._cpp_mirror(master, slots, prefill_min),
                        f"pool machinery must mirror the C++ pool_member rule "
                        f"at master={master} slots={slots} "
                        f"prefill_min={prefill_min}",
                    )

    def test_issue_41_cell_cache_off_tier_on(self):
        # The reproduction: cache rows 0, GPU prefill on. The cache half is
        # closed; the MACHINERY is open. The old `slots > 0` switch returned
        # False here while the C++ pump was on -- that row is the bug.
        self._set(master=True, slots=0, prefill_min=1024)
        self.assertTrue(lk_moe_env.is_lk_pool_enabled(),
                        "LK_POOL_SLOTS=0 is CACHE off, never pool off: with "
                        "the GPU-prefill tier on the pump and fences exist and "
                        "layers must register (issue #41)")
        self.assertFalse(lk_moe_env.get_pool_slots() > 0,
                         "contrast: the cache half must still read OFF in "
                         "this cell, or this test would prove nothing")

    def test_both_halves_off_is_pool_off(self):
        self._set(master=True, slots=0, prefill_min=0)
        self.assertFalse(lk_moe_env.is_lk_pool_enabled())
        self.assertFalse(lk_moe_env.is_lk_gpu_prefill_enabled())

    def test_master_gate_wins_over_everything(self):
        self._set(master=False, slots=64, prefill_min=1024)
        self.assertFalse(lk_moe_env.is_lk_pool_enabled())
        self.assertFalse(lk_moe_env.is_lk_gpu_prefill_enabled())

    def test_pool_decode_default_follows_cache_size_not_machinery(self):
        # The decode GPU half reads CACHED rows: its default asks the SIZE.
        # Pinning both cells -- flip the default onto the machinery switch and
        # the first assert goes red.
        self._set(master=True, slots=0, prefill_min=1024)
        self.assertTrue(lk_moe_env.is_lk_pool_enabled())
        self.assertFalse(lk_moe_env.is_lk_pool_decode_enabled(),
                         "LK_POOL_DECODE must default off when the cache "
                         "holds nothing, even with the machinery on")
        self._set(master=True, slots=12, prefill_min=1024)
        self.assertTrue(lk_moe_env.is_lk_pool_decode_enabled())
        # An explicit setting narrows INSIDE the cache half and cannot reach
        # past it: with 0 cached rows even an explicit on stays inert.
        os.environ["LK_POOL_DECODE"] = "0"
        self.assertFalse(lk_moe_env.is_lk_pool_decode_enabled())
        self._set(master=True, slots=0, prefill_min=0)
        os.environ["LK_POOL_DECODE"] = "1"
        self.assertFalse(lk_moe_env.is_lk_pool_decode_enabled(),
                         "a switch below a closed tier is inert, not half-on")

    def test_draft_slots_is_a_quantity_not_a_switch(self):
        # Whatever the draft cap says, the machinery answer may not move.
        self._set(master=True, slots=0, prefill_min=1024)
        before = lk_moe_env.is_lk_pool_enabled()
        for cap in (0, 4, 64):
            os.environ["LK_POOL_DRAFT_SLOTS"] = str(cap)
            self.assertEqual(lk_moe_env.get_draft_pool_slots(), cap)
            self.assertEqual(lk_moe_env.is_lk_pool_enabled(), before)


if __name__ == "__main__":
    unittest.main()

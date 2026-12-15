"""What one rank's card holds is split by holder, and the split is exact.

A rank that uses more memory than its peers is attributed to live tensors, allocator
cache, or memory outside torch rather than guessed at, so the sums have to close and a
disagreement between the card and torch has to survive being reported."""

import unittest

from sglang.srt.managers.scheduler_components.memory_usage import (
    GIB,
    allocator_readings,
    build_memory_usage,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_HOLDERS = ("torch_allocated_gb", "allocator_cached_gb", "outside_torch_gb")


def _readings(
    *,
    allocated_gib: float,
    reserved_gib: float,
    free_gib: float,
    total_gib: float = 16.0,
    retries: int = 0,
    ooms: int = 0,
) -> dict:
    return allocator_readings(
        stats={
            "allocated_bytes.all.current": int(allocated_gib * GIB),
            "reserved_bytes.all.current": int(reserved_gib * GIB),
            "num_alloc_retries": retries,
            "num_ooms": ooms,
        },
        free_bytes=int(free_gib * GIB),
        total_bytes=int(total_gib * GIB),
    )


class TestAllocatorReadings(CustomTestCase):
    def test_the_holders_add_to_what_the_card_lost(self):
        readings = _readings(allocated_gib=7.0, reserved_gib=8.0, free_gib=2.0)
        self.assertAlmostEqual(
            sum(readings[name] for name in _HOLDERS) + readings["device_free_gb"],
            16.0,
            places=9,
            msg="the card's whole memory must be named by a holder",
        )

    def test_a_smaller_tensor_and_a_bigger_cache_move_only_their_own_term(self):
        wide = _readings(allocated_gib=7.0, reserved_gib=8.0, free_gib=2.0)
        narrow = _readings(allocated_gib=3.0, reserved_gib=8.0, free_gib=2.0)
        self.assertAlmostEqual(
            wide["outside_torch_gb"], narrow["outside_torch_gb"], places=9
        )
        self.assertGreater(narrow["allocator_cached_gb"], wide["allocator_cached_gb"])

    def test_torch_reserving_more_than_the_card_lost_stays_negative(self):
        # Another process holds memory torch cannot see; hiding that behind a clamp would
        # read as a card that spends nothing outside torch.
        readings = _readings(allocated_gib=7.0, reserved_gib=15.0, free_gib=8.0)
        self.assertLess(readings["outside_torch_gb"], 0.0)

    def test_a_retried_allocation_shows_in_the_report(self):
        readings = _readings(
            allocated_gib=7.0, reserved_gib=8.0, free_gib=2.0, retries=3, ooms=1
        )
        self.assertEqual(readings["alloc_retries"], 3.0)
        self.assertEqual(readings["ooms"], 1.0)

    def test_the_report_carries_the_holders_under_their_own_name(self):
        readings = _readings(allocated_gib=7.0, reserved_gib=8.0, free_gib=2.0)
        memory_usage = build_memory_usage(
            weight_gb=5.0,
            kv_cache_gb=3.0,
            startup_available_gb=15.0,
            token_capacity=1000,
            token_capacity_swa=None,
            token_capacity_window={},
            target_graph_memory_usage=None,
            draft_graph_memory_usage=None,
            allocator=readings,
        )
        self.assertEqual(memory_usage["allocator"], readings)


if __name__ == "__main__":
    unittest.main()

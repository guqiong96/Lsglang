# The two hard arms of the serve-time long-prefix gate (gates.md 1.1) at tree
# level: round-extension hit growth over a tombstone, and the A-B-A eviction.
import contextlib
from types import SimpleNamespace
from unittest import mock

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.core import (
    UnifiedRadixCacheCoreFixtures,
    UnifiedRadixCacheDecoderSwaBoundedReplayHoldBackFixtures,
)
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import window_evictable

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=12, suite="base-b-test-1-gpu-small-amd")

PAGE = 128
WINDOW = 128

CFG = CacheConfig(
    page_size=PAGE,
    components=(ComponentType.FULL, ComponentType.SWA),
    sliding_window_size=WINDOW,
    decoder_swa_bounded_replay=True,
    kv_size=2048,
    max_context_len=2048,
)


@contextlib.contextmanager
def _bounded_replay_exec():
    # A server publishes the flag through the exec bag; a unit-test tree core
    # has none, and the tombstone exposure is gated on it.
    bag = SimpleNamespace(features=SimpleNamespace(enable_decoder_swa_bounded_replay=True))
    with mock.patch(
        "sglang.srt.mem_cache.unified_cache.unified_tree_core.get_exec",
        return_value=bag,
    ):
        yield


def _evict_all_windows(cache, *, times=1):
    return cache.evict(
        EvictParams(
            window_num_tokens={
                cache.window_sub_pool_of_slot(ComponentType.SWA): window_evictable(cache)
                * times
            }
        )
    )


class TestPrefixCacheSequenceGates(
    UnifiedRadixCacheCoreFixtures,
    UnifiedRadixCacheDecoderSwaBoundedReplayHoldBackFixtures,
    CustomTestCase,
):
    cfg = CFG

    def test_round_extension_grows_the_matched_prefix_and_survives_eviction(self):
        """The serve probe's only hard arm: extend the same conversation each
        round; from the second round the match must be positive and grow, and
        a full SWA eviction must not make it permanently zero."""
        cache, allocator, pool = build_fixture(self.cfg)
        chain = self._make_seq(1, 2)
        self._insert(cache, allocator, pool, chain)
        prev = 0
        for turn in range(2, 6):
            matched = self._matched_len(cache, chain)
            self.assertGreater(matched, 0, f"round {turn} must hit")
            self.assertGreater(matched, prev, f"round {turn} must beat {prev}")
            self.assertEqual(
                matched, PAGE * (turn - 1), "hit must track the committed page"
            )
            prev = matched
            chain = chain + self._make_seq(1000 + turn * 100, 1)
            self._insert(cache, allocator, pool, chain)

        _evict_all_windows(cache, times=2)
        with _bounded_replay_exec():
            matched = self._matched_len(cache, chain)
        # Must-fail control: without the bounded-replay flag the evicted
        # window masks the whole match, so a bare tree core hits nothing.
        control = self._matched_len(cache, chain)
        # The tombstone exposes the full prefix minus the reprefill tail and
        # one rebuild window, never less than that and never into the tail.
        self.assertGreaterEqual(matched, len(chain) - 2 * WINDOW)
        self.assertLessEqual(matched, len(chain) - WINDOW)
        self.assertEqual(control, 0, "the positive hit must come from the exposure path")
        cache.sanity_check()

    def test_abba_second_round_matches_past_the_window_eviction(self):
        """The serve probe's A-B-A arm: prompt A caches, B takes its place
        under eviction pressure, and re-asking A must still report a positive
        first-chunk hit (tombstone floor), while B's own hit is untouched."""
        cache, allocator, pool = build_fixture(self.cfg)
        first = self._make_seq(1, 2)
        a = first + self._make_seq(3000, 2)
        b = self._make_seq(7000, 2)
        # Chunked prefill leaves A as a chain, not one node.
        self._insert(cache, allocator, pool, first)
        self._insert(cache, allocator, pool, a)
        matched_a = self._matched_len(cache, a)
        a_window_rows = window_evictable(cache)
        self._insert(cache, allocator, pool, b)
        matched_b = self._matched_len(cache, b)
        self.assertEqual(matched_a, len(a) - WINDOW)
        self.assertEqual(matched_b, len(b) - WINDOW)

        with _bounded_replay_exec():
            cache.evict(
                EvictParams(
                    window_num_tokens={
                        cache.window_sub_pool_of_slot(ComponentType.SWA): a_window_rows
                    }
                )
            )
            re_matched_a = self._matched_len(cache, a)
            matched_b_after = self._matched_len(cache, b)
        self.assertGreater(
            re_matched_a, 0, "one eviction must not make A permanently missed"
        )
        self.assertLessEqual(re_matched_a, matched_a)
        self.assertEqual(
            matched_b_after, matched_b, "LRU must retire A's window, not B's"
        )
        self.assertEqual(
            self._matched_len(cache, self._make_seq(9000, 2)),
            0,
            "the comparison must not pass vacuously",
        )
        cache.sanity_check()


if __name__ == "__main__":
    import unittest

    unittest.main()

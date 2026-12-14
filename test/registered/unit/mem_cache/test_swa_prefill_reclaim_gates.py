# Offline gates for SWA reclaim during (chunked) prefill: the overlap-aware
# frontier and its two callers, previously verified only on a running server.
import tempfile
import unittest
from types import SimpleNamespace

from transformers import LlamaConfig

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    SpawnRanks,
    create_context,
    get_context,
    use_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

CHUNK = 2048


def _req(extend_batch_idx, prefix_len=8192):
    return SimpleNamespace(
        extend_batch_idx=extend_batch_idx,
        prefix_len=prefix_len,
        decode_batch_idx=0,
        kv=SimpleNamespace(holds_kv=True, get_evicted_seqlen=lambda sub_pool: 0),
        session=None,
    )


class _ContextCase(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        LlamaConfig(
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            intermediate_size=16,
            vocab_size=32,
            architectures=["LlamaForCausalLM"],
        ).save_pretrained(directory.name)
        cls.context = create_context(
            ServerArgs(
                model_path=directory.name,
                device="cpu",
                dtype="float32",
                skip_tokenizer_init=True,
                disable_cuda_graph=True,
                chunked_prefill_size=CHUNK,
            ),
            role="test",
            ranks=SpawnRanks(world_rank=0, gpu_id=None),
        )

    def setUp(self):
        scope = use_context(self.context)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)

    def _use_overlap(self, overlap: bool) -> None:
        self.enterContext(
            get_context().override_server_args(
                disable_overlap_schedule=not overlap, chunked_prefill_size=CHUNK
            )
        )


class TestSwaChunkReclaimFrontier(_ContextCase):
    def test_without_overlap_the_committed_prefix_is_the_frontier(self):
        for idx in (0, 1, 2, 7):
            self.assertEqual(
                ScheduleBatch.swa_chunk_reclaim_frontier(_req(idx), 6000, False),
                6000,
            )

    def test_overlap_holds_the_first_two_chunks(self):
        # The previous extend batch may still be writing its rows.
        for idx in (0, 1):
            self.assertIsNone(
                ScheduleBatch.swa_chunk_reclaim_frontier(_req(idx), 6000, True)
            )

    def test_overlap_from_the_third_chunk_discounts_one_chunk(self):
        for idx in (2, 3, 9):
            self.assertEqual(
                ScheduleBatch.swa_chunk_reclaim_frontier(_req(idx), 6000, True),
                6000 - CHUNK,
            )

    def test_the_overlap_frontier_is_strictly_behind_the_prefix(self):
        # A frontier equal to pre_len here would free rows a still-running
        # extend batch is writing.
        frontier = ScheduleBatch.swa_chunk_reclaim_frontier(_req(2), 6000, True)
        self.assertLess(frontier, 6000)


class TestChunkedReqPreBudgetReclaim(_ContextCase):
    def _scheduler(self, *, supports_swa, overlap):
        calls = []
        scheduler = object.__new__(Scheduler)
        scheduler.tree_cache = SimpleNamespace(
            supports_swa=lambda: supports_swa,
            evict_sliding_windows=lambda req, pre_len, eviction_interval=1: calls.append(
                (pre_len, eviction_interval)
            ),
        )
        groups = []
        scheduler.token_to_kv_pool_allocator = SimpleNamespace(
            free_group_begin=lambda: groups.append("begin"),
            free_group_end=lambda: groups.append("end"),
        )
        self._use_overlap(overlap)
        return scheduler, calls, groups

    def test_a_continuing_chunk_reclaims_to_the_frontier(self):
        scheduler, calls, groups = self._scheduler(supports_swa=True, overlap=False)
        scheduler.reclaim_swa_for_chunked_req(_req(3, prefix_len=10_000))
        self.assertEqual(calls, [(10_000, 1)])
        self.assertEqual(groups, ["begin", "end"])

    def test_a_swa_unsupporting_cache_reclaims_nothing(self):
        scheduler, calls, groups = self._scheduler(supports_swa=False, overlap=False)
        scheduler.reclaim_swa_for_chunked_req(_req(3))
        self.assertEqual((calls, groups), ([], []))

    def test_a_held_chunk_does_not_even_open_a_free_group(self):
        # The frontier says "not now"; touching the pool here would race the
        # extend still running.
        scheduler, calls, groups = self._scheduler(supports_swa=True, overlap=True)
        scheduler.reclaim_swa_for_chunked_req(_req(1))
        self.assertEqual((calls, groups), ([], []))

        scheduler, calls, groups = self._scheduler(supports_swa=True, overlap=True)
        scheduler.reclaim_swa_for_chunked_req(_req(2, prefix_len=10_000))
        self.assertEqual(calls, [(10_000 - CHUNK, 1)])


class TestExtendReclaimNeedsNoFlag(_ContextCase):
    # A flag-gated variant of this branch pinned one SWA slot per prompt token
    # whenever the flag was unset, capping the longest servable prompt.

    def _batch(self, *, overlap, extend_batch_idx, prefix_len=6000):
        batch = object.__new__(ScheduleBatch)
        batch.forward_mode = ForwardMode.EXTEND
        batch.tree_cache = SimpleNamespace(
            supports_swa=lambda: True,
            supports_prefix_sharing=lambda: True,
            window_sub_pools=lambda: ["w"],
            window_lengths=lambda: [("w", None)],
            swa_retain_window=None,
        )
        batch.token_to_kv_pool_allocator = SimpleNamespace(
            free_group_begin=lambda: None, free_group_end=lambda: None
        )
        req = _req(extend_batch_idx, prefix_len=prefix_len)
        batch.reqs = [req]
        batch.prefix_lens = [prefix_len]
        self._use_overlap(overlap)
        batch.forward_iter = 0
        calls = []
        batch._evict_swa = lambda req, pre_len, *, eviction_interval=1: calls.append(
            pre_len
        )
        return batch, calls

    def test_extend_on_a_prefix_sharing_tree_reclaims_through_the_frontier(self):
        batch, calls = self._batch(overlap=False, extend_batch_idx=2)
        batch.maybe_evict_swa()
        self.assertEqual(calls, [6000])

    def test_extend_reclaim_keeps_the_overlap_hold(self):
        batch, calls = self._batch(overlap=True, extend_batch_idx=1)
        batch.maybe_evict_swa()
        self.assertEqual(calls, [])

        batch, calls = self._batch(overlap=True, extend_batch_idx=2)
        batch.maybe_evict_swa()
        self.assertEqual(calls, [6000 - CHUNK])


if __name__ == "__main__":
    unittest.main()

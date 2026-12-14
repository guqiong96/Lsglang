"""HiCache load-back: the coverage the admission prices vs the rows the transfer takes.

GitHub issue 40. On the DeepSeek-V4.1 recipe a request whose FULL prefix had been
written to host and then partially evicted killed the scheduler with

    HiCache load-back must commit all promised FULL tokens or none:
    promised=105216 loaded=101632

The three numbers are walks over ONE node path, and they answer different questions:

* the COVERAGE, ``req.host_hit_length``, sums every node with a FULL ``host_value``
  between ``best_match_node`` and ``last_device_node``. The admission prices it,
  because those tokens need no new device rows;
* the TRANSFER, ``UnifiedRadixCache.full_load_back_tokens``, is the rows the FULL
  LOAD_BACK spec copies to the device;
* the DELIVERY, ``req.host_loaded_length``, is what ``init_load_back`` reports: the
  FULL device rows covering the matched span once the load ran, so the rows it copied
  PLUS the ones that never left the device. Delivery >= transfer always.

A node that is host-backed AND still device-resident -- a write-through copy whose
device value was never reclaimed -- is in the coverage without ever being part of the
H2D. That is the whole of the report: a request whose load had moved every row it was
to move was aborted because it was measured against the coverage (the 3,584-token
delta was 14 pages of 256 of exactly such a prefix). Measuring the all-or-none check by
the transfer instead keeps the rule that a load reporting FEWER rows than its own spec
copies is fatal -- those rows would be left unowned -- and drops the case where nothing
at all was wrong. Shrinking the coverage to the transfer, which an earlier revision of
this file pinned, is what turned three of the hicache lifecycle cases into NO_TOKEN:
FULL that is still resident needs no new device rows, and charging rows for it asked
the shared pool for room the request already held.

The fixture builds the state directly: a chain whose front half is FULL-evicted and
whose back half is still device-resident, both halves host-backed, with the SWA window
host-only throughout.
"""

import sys
import unittest

import torch
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

test_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(test_dir))

from sglang.srt.managers.req import Req, ReqKvInfo  # noqa: E402
from sglang.srt.managers.scheduler_components.prefill_admission import (  # noqa: E402
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.mem_cache.base_prefix_cache import (  # noqa: E402
    CacheRequestHandle,
    EvictParams,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_unified_hicache_transfer_lifecycle import (  # noqa: E402
    PAGE,
    _UnifiedHiCacheCase,
    only_window,
)

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

CHAIN = 16  # tokens in the cached prefix; HALF of it is FULL-evicted
TAIL = [1000, 1001, 1002, 1003]  # the new tokens the request brings


class TestHiCacheLoadBackPromise(_UnifiedHiCacheCase):
    """The coverage / transfer split, over the real cache and the real loader."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if torch.cuda.is_available():
            # CPU-only: the fixture patches out _cuda_host_register, so the first host region
            # here would be unpinned for a later module, and Event.record rejects its stream.
            raise unittest.SkipTest(
                "the hicache fixtures are CPU-only: unregistered host region and an "
                "un-typeable stream stand-in when CUDA is visible"
            )

    # -- fixture -------------------------------------------------------------

    def _mixed_residency_state(self):
        """One cached chain whose window rows went to host and whose FULL rows stayed.

        Write-through has backed up both components, so the coverage the admission
        prices is the whole chain, the FULL transfer spec copies only part of it, and
        the load reports the whole span. That gap is the issue-40 state.
        """
        cache = self._cache(write_policy="write_through", tokens=80)
        self._insert(list(range(1, CHAIN + 1)), 100)
        cache.flush_pending_backups()
        cache.writing_check()
        cache.evict(EvictParams(window_num_tokens={only_window(cache): CHAIN}))
        return cache

    def _probe_request(self, tokens):
        """A request shaped the way the scheduler shapes one after this match."""
        match = self._match(tokens)
        req = mock.MagicMock(spec=Req)
        req.rid = "promise-probe"
        req.session = None  # an instance attribute, so invisible to spec=Req
        req.extra_key = None
        req.cache_request_handle = CacheRequestHandle(req.rid, 0)
        req.priority = 0
        req.prefix_len = match.device_prefix_len
        req.last_node = match.last_device_node
        req.best_match_node = match.best_match_node
        req.full_untruncated_fill_ids = list(tokens)
        req.output_ids = []
        req.sampling_params = SimpleNamespace(max_new_tokens=PAGE, ignore_eos=False)
        req.host_hit_length = match.host_hit_length
        req.matched_window_host_hit_lengths = dict(match.window_host_hit_lengths)
        req.mamba_host_hit_length = 0
        req.storage_hit_length = 0
        req.storage_hit_start = None
        req.host_hit_is_storage = False
        req.host_loaded_length = 0
        req.window_host_hit_lengths = dict(match.window_host_hit_lengths)
        req.retracted_stain = False
        req.beam_group = None
        req.needs_host_load_back.return_value = True
        req.finished.return_value = False
        req.materialized_host_hit_len.return_value = match.host_hit_length
        req.fulfilled_storage_hit_len.return_value = 0
        req.kv = ReqKvInfo(
            cache_protected_len=match.device_prefix_len, mamba_pool_idx=None
        )
        type(req).extend_len = mock.PropertyMock(
            side_effect=lambda: req.extend_end - req.prefix_len
        )
        req.extend_end = len(tokens)
        return req, match

    def _adder(self):
        running = mock.MagicMock()
        running.reqs = []
        return PrefillAdder(
            page_size=PAGE,
            tree_cache=self.cache,
            token_to_kv_pool_allocator=self.allocator,
            running_batch=running,
            new_token_ratio=1.0,
            rem_input_tokens=10_000,
            rem_chunk_tokens=None,
            num_mixed_decode_tokens=0,
            priority_scheduling_preemption_threshold=0,
        )

    # -- the state itself ----------------------------------------------------

    def test_the_two_walks_diverge_on_a_resident_mix(self):
        """The fixture's state: coverage counts rows the transfer never touches."""
        self._mixed_residency_state()
        _, match = self._probe_request(list(range(1, CHAIN + 1)))
        transfer = self.cache.full_load_back_tokens(match.best_match_node)
        self.assertGreater(
            transfer, 0, "the fixture must leave real H2D work for the loader"
        )
        self.assertLess(
            transfer,
            match.full_kv_hit_length,
            "part of the chain has to stay device-resident, or the two walks cannot "
            "diverge",
        )
        self.assertEqual(
            match.host_hit_length,
            match.full_kv_hit_length,
            "the coverage the admission prices is the whole host-backed span, "
            "resident rows included -- charging rows for those is what made the "
            "hicache lifecycle cases unschedulable",
        )
        self.assertGreater(
            match.host_hit_length,
            transfer,
            "the two numbers must differ here, which is what the report tripped on",
        )

    # -- the real loader -----------------------------------------------------

    def test_real_load_back_delivers_its_transfer_and_is_admitted(self):
        """No stubs: the loader transfers the evicted run, the request gets in.

        This is the issue-40 regression -- the same request used to abort with
        ``promised=... loaded=...`` because it was measured against the coverage.
        """
        self._mixed_residency_state()
        _, match = self._probe_request(list(range(1, CHAIN + 1)))
        transfer = self.cache.full_load_back_tokens(match.best_match_node)
        req, _ = self._probe_request(list(range(1, CHAIN + 1)) + TAIL)
        verdict = self._adder().add_one_req(
            req, has_chunked_req=False, truncation_align_size=None
        )
        self.assertIsNot(
            verdict,
            AddReqResult.NO_TOKEN,
            "the request has to be schedulable, not pushed to a later pass",
        )
        self.assertEqual(
            req.host_loaded_length,
            match.full_kv_hit_length,
            "the load reports the FULL span the request now holds on the device, "
            "which covers the rows it copied plus the ones that never left",
        )
        self.assertGreaterEqual(
            req.host_loaded_length,
            transfer,
            "a load can only ever deliver at least what its own spec copies",
        )
        self.assertGreaterEqual(
            req.prefix_len,
            match.device_prefix_len + transfer,
            "and those rows are in the prefix",
        )

    # -- every delivery a loader can hand back -------------------------------

    def test_delivery_contract_for_every_loader_result(self):
        """Whatever the loader hands back is priced; only a short transfer is fatal.

        The cache-side loader reports what its H2D committed, so each case feeds one of
        the values it can produce through the one place the scheduler reads it. Each
        case gets its own adder: one carries the offsets of everything it has already
        admitted, so sharing it would make the verdicts depend on the case order.
        """
        self._mixed_residency_state()
        _, match = self._probe_request(list(range(1, CHAIN + 1)))
        transfer = self.cache.full_load_back_tokens(match.best_match_node)
        coverage = match.host_hit_length
        self.assertGreater(
            transfer, PAGE, "the fixture's transfer needs to span over one page"
        )
        for loaded, fatal, label in (
            (transfer, False, "only the rows its spec copies"),
            (coverage, False, "the whole span, as the real loader reports"),
            (transfer - PAGE, True, "fewer rows than its own spec copies"),
            (0, False, "nothing loaded"),
        ):
            with self.subTest(load=label):
                req, _ = self._probe_request(list(range(1, CHAIN + 1)) + TAIL)
                with mock.patch.object(
                    self.cache,
                    "init_load_back",
                    return_value=(loaded, match.last_device_node),
                ):
                    if fatal:
                        # Rows would be left unowned, and that stays fatal.
                        with self.assertRaisesRegex(RuntimeError, "promised"):
                            self._adder().add_one_req(
                                req,
                                has_chunked_req=False,
                                truncation_align_size=None,
                            )
                        continue
                    verdict = self._adder().add_one_req(
                        req, has_chunked_req=False, truncation_align_size=None
                    )
                self.assertIsNot(
                    verdict,
                    AddReqResult.NO_TOKEN,
                    f"a {loaded}-token load must not make the request unschedulable",
                )
                self.assertGreaterEqual(
                    req.prefix_len,
                    match.device_prefix_len + loaded,
                    "what the load delivered has to be in the prefix",
                )

    # -- teeth ---------------------------------------------------------------

    def test_control_a_chain_without_resident_rows_does_not_diverge(self):
        """Same fixture, nothing device-resident: the two numbers must agree.

        Without this the assertions above could pass on a state that simply always
        diverges, which would pin nothing at all.
        """
        self._cache(write_policy="write_through", tokens=80)
        tokens = list(range(1, CHAIN + 1))
        self._insert(tokens, 100)
        self.cache.flush_pending_backups()
        self.cache.writing_check()
        self.cache.evict(EvictParams(num_tokens=CHAIN))
        _, match = self._probe_request(tokens)
        self.assertEqual(
            self.cache.full_load_back_tokens(match.best_match_node),
            match.host_hit_length,
            "nothing resident means nothing to be in one walk and not the other",
        )


if __name__ == "__main__":
    unittest.main(verbosity=3)

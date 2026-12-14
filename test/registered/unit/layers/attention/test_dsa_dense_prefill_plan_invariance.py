"""Dense-vs-sparse prefill is a whole-forward decision, not a sub-chunk one.

Upstream's DSA dense prefill (MHA_ONE_SHOT, SM90/SM100/SM120) is chosen per
forward from the batch's KV length. The model reads that choice ONCE PER LAYER
from the primary backend, while a super-chunk prefill runs every sub-chunk on
its own child backend built from a child ForwardBatch whose seq_lens stop at its
own window (prefix so far + its rows). Sized on the child view, the answers
split inside one forward: for a 3072-row forward cut at 1024 the primary says
sparse (3072 > the 2048-token gate) and the first child says dense (1024 <= it).
The model then builds MLA tensors - q split into q_nope and q_rope - and hands
them to the dense kernel, which asserts (dsa_backend: "MHA_ONE_SHOT path should
not pass q_rope"; GLM-5.3 TP4 on SM120, 2026-12-03).

So the child must be asked about the parent's batch. These tests pin that:
  * a child view resolves to its whole-forward batch;
  * the decision through that resolution equals the parent's, for every child;
  * the decision on the child view alone does NOT (the control: without the
    resolution the test above would pass vacuously).

Pure-python: CPU tensors only, no GPU, no server.
"""

import types
import unittest
from contextlib import ExitStack
from unittest import mock

import torch

from sglang.srt.layers.attention import dsa_backend
from sglang.srt.layers.attention.dsa_backend import _dsa_mha_one_shot_eligible
from sglang.srt.layers.attention.super_chunk_backend import (
    SuperChunkAttnBackend,
    build_super_chunk_children,
    compute_super_chunk_token_bounds,
    super_chunk_parent_batch,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

INNER = 1024
KV_GATE = 2048


class _FakeBatch:
    """The parts of ForwardBatch the child builder and the eligibility test read.

    get_max_chunk_capacity() is a process-wide buffer size
    (SGLANG_MAX_KV_CHUNK_CAPACITY), so it cannot separate a forward from one of
    its sub-chunks; the seq_lens is the only input that does, and this fake
    keeps it exactly as the real batch views it (per-request prefix + rows).
    """

    CHUNK_CAPACITY = 128 * 1024

    def __init__(self, extend_seq_lens, extend_prefix_lens):
        total = int(sum(extend_seq_lens))
        self.forward_mode = types.SimpleNamespace(
            is_extend_without_speculative=lambda: True,
            is_extend=lambda: True,
            is_mixed=lambda: False,
        )
        self.spec_info = None
        self.global_num_tokens_cpu = None
        self.tbo_children = None
        self.tbo_parent_token_range = None
        self.tbo_padded_len = None
        self.forward_metadata_ready = True
        self.extend_seq_lens_cpu = [int(x) for x in extend_seq_lens]
        self.extend_prefix_lens_cpu = [int(x) for x in extend_prefix_lens]
        self.extend_num_tokens = total
        self.input_ids = torch.arange(total, dtype=torch.int64)
        self.positions = torch.arange(total, dtype=torch.int64)
        self.out_cache_loc = torch.arange(total, dtype=torch.int64)
        self.out_cache_loc_virtual = None
        self.out_cache_loc_dsv4 = None
        self.iteration_ids = None
        self.iteration_cols = None
        self.mrope_positions = None
        self.req_pool_indices = torch.arange(len(self.extend_seq_lens_cpu)) + 100
        self.req_pool_indices_cpu = None
        self.extend_seq_lens = torch.tensor(
            self.extend_seq_lens_cpu, dtype=torch.int32
        )
        self.extend_prefix_lens = torch.tensor(
            self.extend_prefix_lens_cpu, dtype=torch.int32
        )
        self.seq_lens = self.extend_prefix_lens + self.extend_seq_lens
        self.seq_lens_cpu = self.seq_lens.to("cpu")
        self.seq_lens_sum = int(self.seq_lens_cpu.sum())
        self.batch_size = len(self.extend_seq_lens_cpu)

    def get_max_chunk_capacity(self):
        return self.CHUNK_CAPACITY


def _children(parent):
    return build_super_chunk_children(
        parent, compute_super_chunk_token_bounds(parent, INNER)
    )


def _decide(batch):
    """The eligibility test the way dsa_backend.set_dsa_prefill_impl runs it."""
    return _dsa_mha_one_shot_eligible(
        batch=super_chunk_parent_batch(batch) or batch,
        device_sm=120,
        supports_mha_one_shot=True,
        kv_dtype=torch.bfloat16,
        has_hisparse_coordinator=False,
    )


def _decide_own_view(batch):
    """The same test sized on the view it was handed (what used to happen)."""
    return _dsa_mha_one_shot_eligible(
        batch=batch,
        device_sm=120,
        supports_mha_one_shot=True,
        kv_dtype=torch.bfloat16,
        has_hisparse_coordinator=False,
    )


class _FakePrimary:
    """What SuperChunkAttnBackend reads off its primary at init and in the plan
    gate: the KV pool (for the cut alignment) and the dense-route answer."""

    def __init__(self, dense: bool):
        self.token_to_kv_pool = types.SimpleNamespace()
        self.req_to_token_pool = types.SimpleNamespace()
        self.init_calls = []
        self._dense = dense

    def dense_prefill_planned(self, forward_batch):
        return self._dense

    def init_forward_metadata(self, forward_batch):
        self.init_calls.append(forward_batch)


class TestDsaDensePrefillPlanInvariance(CustomTestCase):
    def _patches(self):
        # SM120 CUDA rank, no return-indexer-topk, no prefill CP, gate = the
        # index_topk model_hook sets for DSA models.
        exec_bag = types.SimpleNamespace(
            features=types.SimpleNamespace(enable_return_indexer_topk=False)
        )
        return (
            mock.patch.object(dsa_backend, "_is_cuda", True),
            mock.patch.object(dsa_backend, "_IS_GFX95", False),
            mock.patch.object(dsa_backend, "get_exec", return_value=exec_bag),
            mock.patch.object(
                dsa_backend, "is_dsa_enable_prefill_cp", return_value=False
            ),
            mock.patch.object(
                dsa_backend.envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD,
                "get",
                return_value=KV_GATE,
            ),
            mock.patch.object(
                dsa_backend.envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR,
                "get",
                return_value=None,
            ),
        )

    def test_child_view_resolves_to_whole_forward(self):
        parent = _FakeBatch([3072], [0])
        children = _children(parent)
        self.assertEqual(len(children), 3)
        for child in children:
            self.assertIsNotNone(getattr(child, "super_chunk_child_index", None))
            self.assertIs(super_chunk_parent_batch(child), parent)

    def test_plain_batch_has_no_parent(self):
        self.assertIsNone(super_chunk_parent_batch(None))
        self.assertIsNone(super_chunk_parent_batch(_FakeBatch([1024], [0])))

    def test_cut_of_a_cut_resolves_to_the_root(self):
        parent = _FakeBatch([4096], [0])
        child = _children(parent)[0]
        grandchild = _children(child)[0]
        self.assertIs(super_chunk_parent_batch(grandchild), parent)

    def test_decision_matches_parent_for_every_child(self):
        stack = ExitStack()
        for patcher in self._patches():
            stack.enter_context(patcher)
        with stack:
            # 3072 rows: above the gate for the forward, below it for the first
            # 1024-row child.
            parent = _FakeBatch([3072], [0])
            children = _children(parent)
            self.assertFalse(_decide(parent))
            for index, child in enumerate(children):
                with self.subTest(child=index):
                    self.assertFalse(_decide(child))
            # Control: sized on the view alone, at least one child disagrees
            # with the forward. Without this the assertion above could be
            # satisfied by a test that never separates the two.
            self.assertTrue(
                any(_decide_own_view(child) for child in children),
                "the child views no longer differ from the parent: this test "
                "has stopped pinning the bug it was written for",
            )

    def test_short_forward_is_dense_everywhere(self):
        stack = ExitStack()
        for patcher in self._patches():
            stack.enter_context(patcher)
        with stack:
            parent = _FakeBatch([2048], [0])
            children = _children(parent)
            self.assertEqual(len(children), 2)
            self.assertTrue(_decide(parent))
            for index, child in enumerate(children):
                with self.subTest(child=index):
                    self.assertTrue(_decide(child))

    def test_prefixed_forward_is_dense_everywhere(self):
        stack = ExitStack()
        for patcher in self._patches():
            stack.enter_context(patcher)
        with stack:
            # prefix 512 + 1536 rows = 2048: eligible as a whole, and every
            # child's own kv length is inside the gate too.
            parent = _FakeBatch([1536], [512])
            children = _children(parent)
            self.assertTrue(_decide(parent))
            for index, child in enumerate(children):
                with self.subTest(child=index):
                    self.assertTrue(_decide(child))

    def test_set_dsa_prefill_impl_uses_the_whole_forward(self):
        """The call site, not just the helper: a child backend must answer what
        the primary backend answered for the same forward."""
        stack = ExitStack()
        for patcher in self._patches():
            stack.enter_context(patcher)
        with stack:
            backend = dsa_backend.DeepseekSparseAttnBackend.__new__(
                dsa_backend.DeepseekSparseAttnBackend
            )
            backend._is_in_breakable_cuda_graph = lambda: False
            backend._is_in_tc_piecewise_cuda_graph = lambda: False
            backend._get_device_sm = lambda: 120
            backend._is_blackwell = lambda: False
            backend.supports_mha_one_shot = True
            backend.token_to_kv_pool = types.SimpleNamespace(dtype=torch.bfloat16)
            backend.hisparse_coordinator = None
            backend.enable_auto_select_prefill_impl = False
            backend.dsa_kv_cache_store_fp8 = False
            backend.dsa_prefill_impl = "flashmla_sparse"
            backend.use_mha = True
            decide = backend.set_dsa_prefill_impl

            parent = _FakeBatch([3072], [0])
            decide(parent)
            primary = backend.use_mha
            self.assertFalse(primary)
            for index, child in enumerate(_children(parent)):
                backend.use_mha = True  # prove the call writes the flag
                with self.subTest(child=index):
                    decide(child)
                    self.assertEqual(backend.use_mha, primary)

            # Control: on a forward inside the gate the same backend does pick
            # dense, so the assertions above are not just "always sparse".
            decide(_FakeBatch([1024], [0]))
            self.assertTrue(backend.use_mha)


    def test_wrapper_declines_a_dense_forward(self):
        """The dense route and the sub-chunk loop are mutually exclusive.

        The route hands the kernel k/v laid out per KV token (every token of
        each sequence, cached prefix included); the wrapper cuts the EXTEND-row
        axis and slices k/v on it, which for that layout is not the same axis.
        A forward that takes the route must therefore run as one dense kernel.
        """
        fb = _FakeBatch([3072], [0])

        dense = SuperChunkAttnBackend.init_new(
            creator=lambda: _FakePrimary(True), inner_size=INNER
        )
        dense.init_forward_metadata(fb)
        self.assertFalse(dense._active)
        self.assertIsNone(dense._child_batches)
        self.assertEqual(dense.primary.init_calls, [fb])

        # Control: with the route off the same wrapper does build the plan, so
        # the assertions above are not just "the wrapper never activates".
        sparse = SuperChunkAttnBackend.init_new(
            creator=lambda: _FakePrimary(False), inner_size=INNER
        )
        sparse.init_forward_metadata(fb)
        self.assertTrue(sparse._active)
        self.assertEqual(len(sparse._child_batches), 3)


if __name__ == "__main__":
    unittest.main()

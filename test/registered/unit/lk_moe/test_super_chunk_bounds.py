"""Super-chunk token cuts must never straddle two requests.

The scheduler sizes prefill batches to CAP=LK_GPU_PREFILL_SUB_M, so one EXTEND
forward can pack several requests. Cutting the token axis purely at
multiples of inner_size puts a cut inside request A's rows while the child
also covers request B's head; that child view misdescribes its rows and the
attention kernels trap (Xid 43 on SM120, scheduler SIGABRT; repro: 2x ~33K
concurrent /generate with SUB_M >= 8192). The bounds builder therefore cuts
at {k*inner_size} UNION {sequence cum-boundaries}: every child lies inside
exactly one sequence (short remainder children are fine).

Pure-python: no GPU, CPU tensors only.
"""

import dataclasses
import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.attention.super_chunk_backend import (
    _slice_token_axis,
    _super_chunk_unsupported_reason,
    build_super_chunk_children,
    compute_super_chunk_token_bounds,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fake_fb(seq_lens, prefix_lens=None, with_seq_lens=True, total=None):
    """Minimal ForwardBatch stand-in for the bounds/child builders."""
    if total is None:
        total = int(sum(seq_lens))
    if prefix_lens is None:
        prefix_lens = [0] * len(seq_lens)

    class _Mode:
        def is_extend(self):
            return True

        def is_mixed(self):
            return False

    fb = types.SimpleNamespace()
    # Every field at its real default first: a batch that omits fields hides the reads a
    # child view makes, and the gate stays green on a field the served forward does carry.
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    for _field in dataclasses.fields(ForwardBatch):
        if _field.default is not dataclasses.MISSING:
            setattr(fb, _field.name, _field.default)
    fb.forward_mode = _Mode()
    fb.spec_info = None
    fb.out_cache_loc_dsv4 = None
    fb.global_num_tokens_cpu = None
    fb.extend_num_tokens = total
    fb.extend_seq_lens_cpu = list(seq_lens) if with_seq_lens else None
    fb.extend_prefix_lens_cpu = list(prefix_lens)
    fb.input_ids = torch.arange(total, dtype=torch.int64)
    fb.positions = torch.arange(total, dtype=torch.int64)
    fb.out_cache_loc = torch.arange(total, dtype=torch.int64)
    fb.out_cache_loc_virtual = None
    fb.out_cache_loc_dsv4 = None
    fb.req_pool_indices = torch.arange(len(seq_lens), dtype=torch.int64) + 100
    fb.seq_lens = torch.tensor(
        [p + s for p, s in zip(prefix_lens, seq_lens)], dtype=torch.int64
    )
    return fb


def _old_grid_bounds(total, inner_size):
    """The pre-fix algorithm: cuts only at multiples of inner_size."""
    bounds = []
    lo = 0
    while lo < total:
        hi = min(lo + inner_size, total)
        bounds.append((lo, hi))
        lo = hi
    return bounds


def _straddles(bounds, seq_lens):
    """First child that spans a sequence boundary, or None."""
    cum = [0]
    for s in seq_lens:
        cum.append(cum[-1] + s)
    for lo, hi in bounds:
        for b in cum[1:-1]:
            if lo < b < hi:
                return (lo, hi, b)
    return None


class TestSuperChunkBounds(CustomTestCase):
    def _assert_cover(self, bounds, total):
        self.assertTrue(bounds)
        self.assertEqual(bounds[0][0], 0)
        self.assertEqual(bounds[-1][1], total)
        for (lo0, hi0), (lo1, hi1) in zip(bounds, bounds[1:]):
            self.assertEqual(hi0, lo1)  # contiguous, ordered
            self.assertLess(lo0, hi0)  # never empty

    def test_two_seq_children_never_straddle(self):
        # The crash shape: 2-seq batch [33010, 5000], inner 1024. The old
        # grid-only cut has a 1024-multiple seam inside seq B's rows
        # (33010 is not a multiple of 1024 -> straddling child). New cuts
        # must add the boundary and keep every child in one sequence.
        seq_lens = [33010, 5000]
        total = sum(seq_lens)
        old = _old_grid_bounds(total, 1024)
        self.assertIsNotNone(
            _straddles(old, seq_lens)
        )  # regression anchor: old code was broken
        bounds = compute_super_chunk_token_bounds(_fake_fb(seq_lens), 1024)
        self._assert_cover(bounds, total)
        self.assertIsNone(_straddles(bounds, seq_lens))
        self.assertIn(33010, [lo for lo, _ in bounds])
        # seq A's own grid reaches 32768, leaving a 242-row tail child.
        self.assertIn(32768, [lo for lo, _ in bounds])
        self.assertIn((32768, 33010), bounds)
        # seq B is cut by ITS grid, so the seam the packed axis leaves at 33792 must not return.
        self.assertIn((33010, 34034), bounds)
        self.assertIn((37106, 38010), bounds)
        self.assertNotIn(
            33792, [lo for lo, _ in bounds], "a seam from seq A's token count, not from seq B"
        )

    def test_small_multi_seq_exact_cut(self):
        # 900+130 with inner 1024: the boundary at 900 splits the window, and seq B's own
        # first seam (900+1024) is past its end, so its 130 rows stay one child.
        bounds = compute_super_chunk_token_bounds(_fake_fb([900, 130]), 1024)
        self.assertEqual(bounds, [(0, 900), (900, 1030)])

    def test_single_seq_grid_cut_unchanged(self):
        # Single sequence: no interior boundaries, so the plain grid cut (the
        # empirically clean 32x1024 + 242 path) is preserved bit-for-bit.
        bounds = compute_super_chunk_token_bounds(_fake_fb([33010]), 1024)
        self.assertEqual(bounds, _old_grid_bounds(33010, 1024))
        self.assertEqual([hi - lo for lo, hi in bounds[:32]], [1024] * 32)
        self.assertEqual(bounds[32], (32768, 33010))

    def test_missing_seq_lens_falls_back_to_grid(self):
        # No extend_seq_lens_cpu: do not allocate/crash, keep old grid cuts
        # (the runtime gate is what disables the wrapper for such batches).
        fb = _fake_fb([33010, 5000], with_seq_lens=False)
        self.assertEqual(
            compute_super_chunk_token_bounds(fb, 1024),
            _old_grid_bounds(fb.extend_num_tokens, 1024),
        )

    def test_boundary_on_grid_multiple_has_no_empty_child(self):
        # 2048+5000: boundary 2048 coincides with a grid cut; the union must
        # deduplicate (no zero-length child).
        bounds = compute_super_chunk_token_bounds(_fake_fb([2048, 5000]), 1024)
        self._assert_cover(bounds, 7048)
        self.assertIsNone(_straddles(bounds, [2048, 5000]))
        self.assertEqual(bounds.count((2048, 3072)), 1)

    def test_children_views_lie_in_one_sequence(self):
        # Child views of these bounds: batch_size==1 everywhere, and the per-sequence
        # (prefix, prefix+extend) windows tile the parent window exactly once.
        seq_lens, prefix_lens = [900, 130], [64, 0]
        fb = _fake_fb(seq_lens, prefix_lens)
        bounds = compute_super_chunk_token_bounds(fb, 1024)
        children = build_super_chunk_children(fb, bounds)
        self.assertEqual(len(children), 2)
        expected = [
            (1, [900], [64], [100]),  # seq A whole
            (1, [130], [0], [101]),  # seq B whole
        ]
        for child, (bs, ext, pref, pool) in zip(children, expected):
            self.assertEqual(child.batch_size, bs)
            self.assertEqual(child.extend_seq_lens_cpu, ext)
            self.assertEqual(child.extend_prefix_lens_cpu, pref)
            self.assertEqual(child.req_pool_indices.tolist(), pool)

    def test_children_views_two_long_seqs_chain_prefixes(self):
        seq_lens, prefix_lens = [33010, 5000], [10, 20]
        fb = _fake_fb(seq_lens, prefix_lens)
        bounds = compute_super_chunk_token_bounds(fb, 1024)
        children = build_super_chunk_children(fb, bounds)
        covered = {0: [], 1: []}
        for (lo, _), child in zip(bounds, children):
            self.assertEqual(child.batch_size, 1)
            self.assertEqual(child.extend_num_tokens, sum(child.extend_seq_lens_cpu))
            seq = child.req_pool_indices.tolist()[0] - 100
            p0 = child.extend_prefix_lens_cpu[0]
            covered[seq].append((p0, p0 + child.extend_seq_lens_cpu[0]))
        # each sequence's rows are tiled exactly once, in order, from its
        # parent prefix to parent prefix + len
        for seq, (plen, slen) in enumerate(zip(prefix_lens, seq_lens)):
            wins = sorted(covered[seq])
            self.assertEqual(wins[0][0], plen)
            self.assertEqual(wins[-1][1], plen + slen)
            for (_, e0), (s1, _) in zip(wins, wins[1:]):
                self.assertEqual(e0, s1)


    def test_gate_disables_straddling_batches(self):
        # Defense-in-depth gate: a multi-seq batch whose token axis does not
        # agree with extend_seq_lens_cpu (so the builder cannot place the
        # cuts) must disable the wrapper instead of running a straddling
        # child. A coherent multi-seq batch must stay enabled.
        #
        # The gate opens with cuda-graph probes. is_in_breakable_cuda_graph()
        # is a plain flag and answers False here, but
        # torch.cuda.is_current_stream_capturing() RAISES ("no CUDA-capable
        # device is detected") instead of returning False on a CUDA-less
        # runner -- the normal state of the CPU suite this file is registered
        # to. Stub that probe to the answer it gives on a GPU runner outside a
        # capture, so the straddle assertion below still decides the test.
        with mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ):
            broken = _fake_fb([33010, 5000], total=37000)
            self.assertEqual(
                _super_chunk_unsupported_reason(broken, 1024),
                "child would straddle a sequence boundary",
            )
            good = _fake_fb([33010, 5000])
            self.assertIsNone(_super_chunk_unsupported_reason(good, 1024))


    def _own_seams(self, bounds, seq_lens, index, inner):
        """A sequence's cut points, measured from its own start rather than the batch layout."""
        start = sum(seq_lens[:index])
        end = start + seq_lens[index]
        self.assertTrue(
            all(hi - lo <= inner for lo, hi in bounds),
            f"{seq_lens} gave a child more than inner_size rows, so the CAP bound is gone",
        )
        return sorted(lo - start for lo, _ in bounds if start <= lo < end)

    def test_a_sequence_keeps_its_own_grid_beside_any_neighbour(self):
        # A request's grid belongs to the request, not to the batch it happened to share:
        # scheduler chunking already cuts it from its own prefix, so a neighbour answers that too.
        inner, seq = 1024, 33010
        reference = None
        for seqs in ([seq], [5000, seq], [1, seq], [seq, 5000], [4096, 7, seq], [1024, seq]):
            bounds = compute_super_chunk_token_bounds(_fake_fb(seqs), inner)
            self.assertIsNone(
                _straddles(bounds, seqs), f"{seqs} packed a boundary inside a child"
            )
            seams = self._own_seams(bounds, seqs, seqs.index(seq), inner)
            if reference is None:
                reference = seams
            self.assertEqual(seams, reference, f"{seqs} moved the sequence's own seams")
        self.assertEqual(reference, [0] + [k * inner for k in range(1, 33)])
        # Not vacuous: the packed grid this replaces really did move these seams.
        anchor = [
            lo for lo, _ in _old_grid_bounds(5000 + seq, inner)
            if 33010 < lo < 5000 + seq and (lo - 33010) % inner
        ]
        self.assertTrue(
            anchor, "no packed-grid seam ever fell inside that sequence, so nothing was shown"
        )


class TestSuperChunkTokenAxisSlicing(CustomTestCase):
    """Every child's linear-attention inputs must cover exactly hi - lo tokens.

    Callers disagree about the layout: GDN (models/qwen3_5.py) hands mixed_qkv/a/b
    token-major, KDA (models/kimi_k3.py) pre-packs its gate with unsqueeze(0), so
    the gate is [1, tokens, heads, dim]. Slicing either of them on a hard-coded
    axis 0 hands the first child the whole gate and a later child an EMPTY one,
    which surfaces as "assert g.shape[0] == 1" inside chunk_kda (repro: one
    prompt longer than --chunked-prefill-size with SUB_M > that).
    """

    TOTAL, CHUNK, HEADS, GATE = 1800, 1024, 4, 64

    def _bounds(self):
        return [(0, self.CHUNK), (self.CHUNK, self.TOTAL)]

    def test_prepacked_gate_covers_hi_minus_lo_per_child(self):
        gate = torch.zeros(1, self.TOTAL, self.HEADS, self.GATE)
        for lo, hi in self._bounds():
            chunk = _slice_token_axis(gate, self.TOTAL, lo, hi)
            self.assertEqual(chunk.shape[1], hi - lo)
            self.assertEqual(chunk.shape[0], 1)  # still batch-major

    def test_token_major_inputs_covers_hi_minus_lo_on_axis_zero(self):
        for tensor in (
            torch.zeros(self.TOTAL, self.HEADS * self.GATE),  # mixed_qkv
            torch.zeros(self.TOTAL, self.HEADS),  # a / b
        ):
            for lo, hi in self._bounds():
                chunk = _slice_token_axis(tensor, self.TOTAL, lo, hi)
                self.assertEqual(chunk.shape[0], hi - lo)

    def test_gate_of_another_length_raises_instead_of_empties(self):
        # A gate that does not carry this forward's tokens is a broken
        # assumption, not a child to run.
        for bad in (
            torch.zeros(1, self.TOTAL + 1, self.HEADS, self.GATE),
            torch.zeros(1, self.TOTAL - self.CHUNK, self.HEADS, self.GATE),
            torch.zeros(0, self.TOTAL, self.HEADS, self.GATE),
            torch.zeros(self.TOTAL + 1, self.HEADS),
        ):
            with self.assertRaises(AssertionError):
                _slice_token_axis(bad, self.TOTAL, self.CHUNK, self.TOTAL)

    def test_child_bounds_cover_the_forward_exactly_once(self):
        # The length assert only means something if the last child ends on
        # extend_num_tokens, which is where total comes from.
        fb = _fake_fb([self.TOTAL])
        bounds = compute_super_chunk_token_bounds(fb, self.CHUNK)
        self.assertEqual(bounds[-1][1], fb.extend_num_tokens)
        self.assertEqual(bounds, self._bounds())


if __name__ == "__main__":
    unittest.main()

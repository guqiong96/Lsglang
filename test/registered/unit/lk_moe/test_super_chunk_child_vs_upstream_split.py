"""Our band view and upstream's split view of the same rows have to agree field by field.

Two builders cut one packed EXTEND forward into a smaller batch. Ours is
``build_super_chunk_children``, for a super-chunk band; upstream's is
``TboForwardBatchPreparer.filter_batch``, for a two-batch-overlap half. Each holds the list of
fields that carry rows, and a field either of them forgets leaves child indexes reading parent
rows: silent, and wrong. So the list is compared here instead of copied -- whichever side drifts,
this names the field.

The comparison is honest about the one thing upstream's splitter cannot express. It slices whole
sequences, so a band inside a request -- what an inner-size grid yields -- comes back from it as
that request's full new-token count. That gap is asserted rather than worked around, because it
is the reason the two builders are not merged.

Pure-python: CPU tensors only.
"""

import dataclasses
import unittest

import torch

from sglang.srt.layers.attention.super_chunk_backend import build_super_chunk_children
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

NEW_SEQ_LENS = [128, 64, 192]
NEW_PREFIX_LENS = [300, 0, 1000]
TOTAL = sum(NEW_SEQ_LENS)
# Fields the two builders are known to answer differently, each with the reason it is allowed. A
# field that starts or stops disagreeing fails the cell below, which is the point of the list.
KNOWN_DIFFERENCES = {
    "num_token_non_padded": "a count of padded data-parallel rows; a band is not a DP half",
    "tbo_padded_len": "the attention-TP padded length of a TBO half, nothing of ours",
    "tbo_parent_token_range": (
        "gdn_backend and deepseek_v4_backend change path when it is set, so a band answers"
        " through its own fields, not a TBO child's"
    ),
    "extend_start_loc": (
        "ours counts from the child's own first row; upstream inherits the parent's and"
        " recomputes it later, only for its prefill half"
    ),
    # A type difference, not a difference of answer; the sum cell below compares the number.
    "seq_lens_sum": "ours is a python int, upstream's a 0-d tensor of the same rows",
}
# Fields upstream's splitter refuses outright: it raises rather than inherit them whole. Each is
# ours to slice, so the refusal is a list of what delegating would have to teach it first.
UPSTREAM_REFUSES = ("mamba_track_seqlens_cpu", "mamba_track_mask")


def _parent():
    """A three-request packed EXTEND, every field at its real default first."""
    fb = ForwardBatch.__new__(ForwardBatch)
    for field in dataclasses.fields(ForwardBatch):
        if field.default is not dataclasses.MISSING:
            object.__setattr__(fb, field.name, field.default)
        elif field.default_factory is not dataclasses.MISSING:
            object.__setattr__(fb, field.name, field.default_factory())
    rows = torch.arange(TOTAL)
    fb.forward_mode = ForwardMode.EXTEND
    fb.input_ids, fb.positions, fb.out_cache_loc = rows, rows, rows
    fb.req_pool_indices = torch.arange(len(NEW_SEQ_LENS))
    fb.seq_lens = torch.tensor([p + s for p, s in zip(NEW_PREFIX_LENS, NEW_SEQ_LENS)])
    fb.seq_lens_cpu = fb.seq_lens.clone()
    fb.seq_lens_sum = int(fb.seq_lens_cpu.sum())
    fb.extend_seq_lens = torch.tensor(NEW_SEQ_LENS)
    fb.extend_seq_lens_cpu = list(NEW_SEQ_LENS)
    fb.extend_prefix_lens = torch.tensor(NEW_PREFIX_LENS)
    fb.extend_prefix_lens_cpu = list(NEW_PREFIX_LENS)
    fb.extend_start_loc = torch.tensor([0, 128, 192])
    fb.extend_num_tokens = TOTAL
    fb.batch_size = len(NEW_SEQ_LENS)
    return fb


def _upstream_view(parent, lo, hi):
    """The same rows by upstream's splitter, which also wants the request run they cover."""
    from sglang.srt.batch_overlap.two_batch_overlap import TboForwardBatchPreparer

    cum = [0]
    for length in parent.extend_seq_lens_cpu:
        cum.append(cum[-1] + length)
    first = min(r for r in range(parent.batch_size) if cum[r + 1] > lo)
    last = max(r for r in range(parent.batch_size) if cum[r] < hi) + 1
    return TboForwardBatchPreparer.filter_batch(
        parent,
        start_token_index=lo,
        end_token_index=hi,
        start_seq_index=first,
        end_seq_index=last,
        out_num_token_non_padded=torch.tensor(hi - lo),
    )


def _our_view(parent, lo, hi):
    return build_super_chunk_children(parent, [(lo, hi)])[0]


def _same(a, b):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return False
    return bool(a == b)


def _disagreements(left, right):
    """Fields answered differently, and how many valued fields matched: the latter says whether
    the former measured anything."""
    differs, matched = [], 0
    for field in dataclasses.fields(ForwardBatch):
        a, b = getattr(left, field.name, None), getattr(right, field.name, None)
        if a is None and b is None:
            continue  # neither side was given the field, so there is no list to compare
        if _same(a, b):
            matched += 1
        else:
            differs.append(field.name)
    return differs, matched


class TestSuperChunkChildVsUpstreamSplit(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        # A splitter asks the runtime context for the topology it splits over.
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_a_child_of_a_whole_request_matches_the_upstream_splitter_field_by_field(self):
        """A cut both builders can express: only a named field may disagree, for a stated reason."""
        for lo, hi in [(0, 128), (192, 384), (0, 192)]:
            with self.subTest(cut=(lo, hi)):
                parent = _parent()
                differs, matched = _disagreements(
                    _our_view(parent, lo, hi), _upstream_view(parent, lo, hi)
                )
                self.assertGreater(
                    matched,
                    20,
                    f"only {matched} valued fields matched, so this comparison measures nothing",
                )
                unexplained = sorted(set(differs) - set(KNOWN_DIFFERENCES))
                self.assertEqual(
                    unexplained,
                    [],
                    "a field the row-field lists disagree about with no reason on record: "
                    f"{differs}; every known one is in KNOWN_DIFFERENCES",
                )

    def test_a_row_field_we_stop_slicing_shows_up_by_name(self):
        """Must-fail control: a row field handed back to a child whole is reported, not matched.

        Without this, an empty disagreement could mean the builders agree or that the comparison
        cannot see the field at all, and those readings say opposite things about this gate.
        """
        parent = _parent()
        child = _our_view(parent, 192, 384)
        object.__setattr__(child, "out_cache_loc", parent.out_cache_loc)
        differs, _ = _disagreements(child, _upstream_view(parent, 192, 384))
        self.assertIn("out_cache_loc", differs)

    def test_seq_lens_sum_we_answer_with_an_int_where_upstream_answers_with_a_tensor(self):
        """Same number, different type: the field is annotated int, and ours keeps that promise."""
        parent = _parent()
        ours = _our_view(parent, 0, 192)
        theirs = _upstream_view(parent, 0, 192)
        self.assertIsInstance(ours.seq_lens_sum, int)
        self.assertEqual(int(theirs.seq_lens_sum), ours.seq_lens_sum)

    def test_a_mid_request_band_is_beyond_the_upstream_splitter(self):
        """Why the builders stay separate: upstream slices whole sequences, we do not."""
        parent = _parent()
        lo, hi = 192 + 64, 192 + 128  # inside the third request, whose new tokens are 192
        ours = _our_view(parent, lo, hi)
        theirs = _upstream_view(parent, lo, hi)
        self.assertEqual(ours.extend_seq_lens_cpu, [64])
        self.assertEqual(ours.extend_prefix_lens_cpu, [NEW_PREFIX_LENS[2] + 64])
        self.assertEqual(
            theirs.extend_seq_lens_cpu,
            [192],
            "upstream learned to cut inside a request, so delegating to it is back on the table"
            " and this cell, and the builder next to it, have to be revisited",
        )
        self.assertNotEqual(ours.seq_lens_cpu[0], theirs.seq_lens_cpu[0])

    def test_the_upstream_splitter_refuses_rows_we_carry(self):
        """What delegating would cost first: upstream raises on these instead of slicing them."""
        for name in UPSTREAM_REFUSES:
            with self.subTest(field=name):
                parent = _parent()
                object.__setattr__(parent, name, torch.tensor([1, 2, 3]))
                with self.assertRaises(Exception) as caught:
                    _upstream_view(parent, 0, 128)
                self.assertIn(name, str(caught.exception))


if __name__ == "__main__":
    unittest.main()

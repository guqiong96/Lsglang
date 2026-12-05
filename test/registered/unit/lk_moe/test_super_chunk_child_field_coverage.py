"""A super-chunk child may inherit a field only if nothing it runs reads that field as rows.

The child views are written by hand: a few fields are sliced or recomputed and every other one
stays the parent's. That is safe while an inherited field is a scalar or is consumed above the
token loop; it is silent and wrong for a field whose values are token rows or request rows,
because the child then reads parent rows with child indices.

So what a child may read is declared in three lists: sliced by ``build_super_chunk_children``,
recomputed by it, or listed in ``_CHILD_BATCH_OWNED_FIELDS`` (with a reason) / ``_CHILD_REFUSALS``
(the forward runs monolithic instead). The scan that decides what a child may read is the code
rather than the dataclass, because a child is visible only inside the attention path: every
``forward_batch.<field>`` read under ``srt/layers/attention`` must be covered by one of the three.
A new read with nothing covering it fails here, not on a machine.

Pure-python: no GPU, CPU tensors only.
"""

import dataclasses
import pathlib
import re
import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.attention.super_chunk_backend import (
    _CHILD_BATCH_OWNED_FIELDS,
    _CHILD_REFUSALS,
    _super_chunk_unsupported_reason,
    build_super_chunk_children,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

ATTENTION_PACKAGE = (
    pathlib.Path(__file__).resolve().parents[4]
    / "python" / "sglang" / "srt" / "layers" / "attention"
)
READ = re.compile(r"\b(?:forward_batch|fb)\.([a-z_][a-z0-9_]*)")

TOTAL = 24
SEQ_LENS = [8, 12, 4]
PREFIX = [100, 0, 50]
CUTS = [(0, 8), (8, 20), (20, 24)]


def _tokens():
    return torch.arange(TOTAL, dtype=torch.int64)


def _packed_locs():
    """The real dataclass: the child view rebuilds it with dataclasses.replace."""
    from sglang.srt.model_executor.forward_batch_info import DSV4OutCacheLoc

    return DSV4OutCacheLoc(
        out_full_loc=_tokens(), out_swa_loc=_tokens(), out_c4_loc=_tokens(),
        out_c128_loc=_tokens(),
    )


# What each probed field has to look like for the builder to run over it. Fields missing here
# get a plain per-token column, which is what the builder treats as the token axis.
PROBES = {
    # [axes, tokens]: the axis the child must slice is not the leading one
    "mrope_positions": lambda: torch.arange(TOTAL, dtype=torch.int64).repeat(3, 1),
    "out_cache_loc_dsv4": _packed_locs,
    "mamba_track_mask": lambda: torch.zeros(TOTAL, dtype=torch.bool),
    "mamba_prefill_track_mask_cpu": lambda: [False] * len(SEQ_LENS),
    "mamba_track_seqlens_cpu": lambda: [0] * len(SEQ_LENS),
    # an int the builder compares and copies, not a column it slices
    "extend_num_tokens": lambda: TOTAL,
}

# Not probed: the builder reads these as something a tensor is not. They still have to be
# covered by a declaration, which the coverage cell checks like any other field.
PROBE_SKIPPED = {
    "extend_seq_lens_cpu": "a list of lengths the child re-derives",
    "extend_prefix_lens_cpu": "a list of lengths the child re-derives",
    "forward_mode": "an enum the gate asks questions of",
}


class _Mode:
    def is_extend(self):
        return True

    def is_mixed(self):
        return False

    def is_target_verify(self):
        return False

    def is_draft_extend_v2(self):
        return False


def _parent(**extra):
    """A three-request EXTEND batch: every field at its real default, then what is needed."""
    fb = types.SimpleNamespace()
    # Start from the dataclass defaults, so a field whose default is False or an empty list is
    # present here exactly as it is in a forward: a fixture that omits fields hides refusals.
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    for field in dataclasses.fields(ForwardBatch):
        if field.default is not dataclasses.MISSING:
            setattr(fb, field.name, field.default)
    fb.forward_mode = _Mode()
    fb.spec_info = None
    fb.tbo_children = None
    fb.tbo_parent_token_range = None
    fb.tbo_padded_len = None
    fb.out_cache_loc_dsv4 = None
    fb.global_num_tokens_cpu = None
    fb.return_logprob = False
    fb.batch_size = len(SEQ_LENS)
    fb.extend_num_tokens = TOTAL
    fb.extend_seq_lens_cpu = list(SEQ_LENS)
    fb.extend_prefix_lens_cpu = list(PREFIX)
    fb.input_ids = _tokens()
    fb.positions = _tokens()
    fb.out_cache_loc = _tokens()
    fb.out_cache_loc_virtual = None
    fb.req_pool_indices = torch.arange(len(SEQ_LENS), dtype=torch.int64) + 100
    fb.seq_lens = torch.tensor([p + s for p, s in zip(PREFIX, SEQ_LENS)], dtype=torch.int64)
    fb.seq_lens_cpu = fb.seq_lens.to("cpu")
    fb.seq_lens_sum = int(sum(PREFIX) + sum(SEQ_LENS))
    fb.forward_metadata_ready = True
    for name, value in extra.items():
        setattr(fb, name, value)
    return fb


def _forward_batch_class():
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    return ForwardBatch


def _attention_reads():
    """Field names the attention path reads off a forward batch, each a field of ForwardBatch."""
    reads = {}
    for path in sorted(ATTENTION_PACKAGE.rglob("*.py")):
        for name in READ.findall(path.read_text(errors="replace")):
            reads.setdefault(name, path.name)
    fields = {f.name for f in dataclasses.fields(_forward_batch_class())}
    return {name: where for name, where in reads.items() if name in fields}


def _not_the_parents(names):
    """Which of these does the child not hold as the very object the parent held?

    Every one of them carries a value while this is asked, because the builder only rewrites a
    conditional field when the parent set it: an unprobed field would look untouched and the
    coverage cell would blame a field the builder does slice.
    """
    parent = _parent(**{
        name: PROBES.get(name, _tokens)()
        for name in names
        if name not in PROBE_SKIPPED
    })
    before = {name: getattr(parent, name, "<unset>") for name in names}
    child = build_super_chunk_children(parent, CUTS)[0]
    return {
        name
        for name in names
        if name != "super_chunk_parent_fb"
        and getattr(child, name, "<unset>") is not before[name]
    }


def _declared():
    return set(_CHILD_BATCH_OWNED_FIELDS) | {name for name, _, _ in _CHILD_REFUSALS}


def _uncovered(reads, covered):
    """The reads nothing covers: empty is the verdict this file is about."""
    return sorted(name for name in reads if name not in covered)


class TestSuperChunkChildFieldCoverage(CustomTestCase):
    def test_every_field_the_attention_path_reads_is_covered(self):
        """Sliced, recomputed, declared batch-owned, or refused: a read has to pick one."""
        reads = _attention_reads()
        self.assertTrue(reads, "the scan found no forward_batch reads under the attention path")
        covered = _not_the_parents(set(reads)) | _declared()
        uncovered = _uncovered(reads, covered)
        self.assertFalse(
            uncovered,
            "read by the attention path but covered by nothing, so a sub-chunk reads parent rows "
            "with child indices: slice it in build_super_chunk_children, or say why a child may "
            f"inherit it in _CHILD_BATCH_OWNED_FIELDS, or refuse it in _CHILD_REFUSALS: "
            f"{uncovered} (first seen in {', '.join(sorted({reads[n] for n in uncovered}))})",
        )

    def test_the_coverage_cell_is_not_vacuous(self):
        """The check must pass a covered read and fail an uncovered one, or it proves nothing."""
        covered = _not_the_parents(set(_attention_reads())) | _declared()
        self.assertGreater(len(covered), 10, f"only {len(covered)} fields are covered")
        self.assertEqual(_uncovered({"positions": "aiter_backend.py"}, covered), [],
                         "a field the builder slices is reported uncovered, so the verdict "
                         "below would pass on any list")
        stray = "field_no_super_chunk_view_knows_about"
        self.assertEqual(_uncovered({stray: "a_backend.py"}, covered), [stray],
                         "an uncovered read is reported as covered")

    def test_no_declaration_names_a_field_that_does_not_exist(self):
        """A stale name in a declaration would keep the coverage verdict green for nothing."""
        fields = {f.name for f in dataclasses.fields(_forward_batch_class())}
        declared = set(_CHILD_BATCH_OWNED_FIELDS) | {name for name, _, _ in _CHILD_REFUSALS}
        self.assertFalse(
            sorted(declared - fields),
            "declared but not a ForwardBatch field, so the entry protects nothing: "
            f"{sorted(declared - fields)}",
        )

    def test_a_child_holds_the_parent_rows_it_covers(self):
        """Values, not just shapes: a slice off by one row is a wrong rope, not a crash."""
        parent = _parent(
            mrope_positions=torch.stack([
                _tokens(), _tokens() + 1000, _tokens() + 2000,
            ]),
            out_cache_loc_virtual=_tokens() + 10000,
        )
        for child, (lo, hi) in zip(build_super_chunk_children(parent, CUTS), CUTS):
            for name in ("input_ids", "positions", "out_cache_loc", "out_cache_loc_virtual"):
                self.assertTrue(
                    torch.equal(getattr(child, name), getattr(parent, name)[lo:hi]),
                    f"{name} of the child over [{lo}, {hi}) is not the parent's own rows",
                )
            self.assertEqual(child.mrope_positions.shape, (3, hi - lo))
            self.assertTrue(
                torch.equal(child.mrope_positions, parent.mrope_positions[:, lo:hi]),
                f"mrope_positions of the child over [{lo}, {hi}) is not its own columns",
            )
        first, second = build_super_chunk_children(parent, CUTS)[:2]
        self.assertFalse(
            torch.isin(first.mrope_positions[0], second.mrope_positions[0]).any(),
            "two children share mrope columns, so one of them ropes the other's tokens",
        )

    def test_a_mid_request_child_ropes_only_its_own_tokens(self):
        """The shape this file exists for: an [axes, tokens] field sliced on the wrong axis."""
        child = build_super_chunk_children(
            _parent(mrope_positions=torch.arange(TOTAL, dtype=torch.int64).repeat(3, 1)),
            [(8, 20)],
        )[0]
        self.assertEqual(child.mrope_positions.shape[1], 12)
        self.assertEqual(child.mrope_positions[0, 0].item(), 8)
        self.assertEqual(child.mrope_positions[0, -1].item(), 19)

    def test_a_wrong_axis_is_refused_not_silently_shared(self):
        """Declaring axis 1 has to mean the assert fires, or a layout change hides again."""
        with self.assertRaises(AssertionError):
            build_super_chunk_children(
                _parent(mrope_positions=torch.arange(8, dtype=torch.int64).unsqueeze(0)),
                [(0, 8)],
            )

    def test_a_batch_at_its_real_defaults_is_not_refused(self):
        """Every field defaults to off, so a default-shaped forward must still be cut."""
        with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
            reason = _super_chunk_unsupported_reason(_parent(), 8)
            self.assertIsNone(reason, f"a forward where every feature is off was refused: {reason}")

    def test_a_refusal_field_refuses_only_while_it_holds_rows(self):
        """Off must not refuse, rows must: the two directions of the same declaration."""
        with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
            for field, reason, predicate in _CHILD_REFUSALS:
                if predicate is not None or field in PROBE_SKIPPED:
                    continue
                for off in (False, torch.zeros(0, dtype=torch.int64), [], ()):
                    self.assertIsNone(
                        _super_chunk_unsupported_reason(_parent(**{field: off}), 8),
                        f"{field}={off!r} holds no rows, so refusing it disables every forward",
                    )
                self.assertEqual(
                    _super_chunk_unsupported_reason(
                        _parent(**{field: PROBES.get(field, _tokens)()}), 8
                    ),
                    reason,
                    f"{field} holding rows did not refuse, so a child reads it as the parent's",
                )

    def test_each_refusal_refuses_for_its_feature(self):
        """A declared refusal has to refuse, or the declaration is a comment."""
        with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
            self.assertIsNone(
                _super_chunk_unsupported_reason(_parent(), 8),
                "a plain EXTEND forward is refused",
            )
            for field, reason, predicate in _CHILD_REFUSALS:
                if predicate is not None:
                    continue
                self.assertEqual(
                    _super_chunk_unsupported_reason(
                        _parent(**{field: PROBES.get(field, _tokens)()}), 8
                    ),
                    reason,
                    f"{field} is declared to refuse with {reason!r}",
                )

    def test_prefill_logprobs_refuse_a_mid_request_child(self):
        """The conditional refusal: the list is per request and counts its own extend tokens."""
        with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
            fb = _parent(return_logprob=True,
                         extend_logprob_start_lens_cpu=[0, 4, 0])
            self.assertEqual(
                _super_chunk_unsupported_reason(fb, 8),
                "prefill logprobs with a mid-request sub-chunk",
            )
            fb.return_logprob = False
            self.assertIsNone(_super_chunk_unsupported_reason(fb, 8))


if __name__ == "__main__":
    unittest.main()

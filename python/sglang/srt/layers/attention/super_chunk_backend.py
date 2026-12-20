"""Serial N-way token-chunk iterator for EXTEND forwards (super-chunk prefill).

Part of the MoE-staging-once-per-layer work (opencode/special/moe-once-per-layer):
one prefill forward carries a whole super-chunk (the scheduler was allowed to
raise its per-forward token cap to CAP), while the attention component keeps
its old 8192-token footprint by looping sub-chunks internally. MoE is
token-order independent, so it sees the full super-chunk in a single
gpu_prefill call (H2D staging once, its internal sub-M loop covers the rest).

Design = TboAttnBackend generalized from 2 overlapped children to N serial
sub-chunks:
  - one child backend per sub-chunk (same class as primary) so plan-based
    backends (flashinfer) hold a private plan per sub-chunk;
  - child ForwardBatch views are built once per forward from token-axis cut
    points (filter_batch-style), requests cut mid-sequence get
    prefix_lens += consumed_so_far;
  - forward() slices q/k/v on the token axis, runs each child's kernel on its
    sub-chunk, concatenates. Same stream everywhere: sub-chunk c+1 attends to
    KV written by sub-chunk c's kv-cache stores, ordered by stream.

Capability gate: any condition outside the supported envelope (spec decode,
TBO, DP-attention padding, cuda-graph capture, single sub-chunk) falls back to
plain primary-forward, i.e. today's behaviour (safe side).
"""

from __future__ import annotations

import copy
import weakref
from typing import TYPE_CHECKING, Callable, List, NamedTuple, Optional, Tuple

import torch

from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
)
from sglang.srt.model_executor.step_streams import (
    census_arm,
    census_full_width_step,
    published_step_rows,
    token_axis,
)
from sglang.srt.utils import logger
from sglang.srt.utils.common import (
    is_super_chunk_debug,
    super_chunk_loop_disabled,
)

# One line per process, not per wrapper instance: the wrapper is built per layer.
# Declining a WIDE forward is not behind the switch: that step needs the room covered.
_SC_DEBUG = is_super_chunk_debug()
_SC_WARNED_REASONS = set()
_SC_WIDE_REFUSALS = set()

# Values that address a space a child view cannot express, each one a feature whose layout is
# not the wrapper's sequential [lo, hi) one; one counts only while it holds rows.
_CHILD_REFUSALS = (
    ("attn_cp_metadata", "context parallel", None),
    ("attn_dcp_metadata", "decode context parallel", None),
    ("cp_positions", "context parallel", None),
    ("cp_input_ids", "context parallel", None),
    ("dcp_kv_mask", "decode context parallel", None),
    ("encoder_lens", "encoder-decoder cross attention", None),
    ("encoder_lens_cpu", "encoder-decoder cross attention", None),
    ("encoder_out_cache_loc", "encoder-decoder cross attention", None),
    ("encoder_swa_replay", "encoder-decoder cross attention", None),
    ("encoder_swa_row_floor", "encoder-decoder cross attention", None),
    ("encoder_swa_compress_rows", "encoder-decoder cross attention", None),
    ("dllm_prompt_mask", "diffusion-LM extend", None),
    ("llada_image_conditioning_text_lens_cpu", "llada image conditioning", None),
    ("multi_item_delimiter_indices", "multi-item delimiter rows", None),
    ("ragged_verify_layout", "ragged verify layout", None),
    # A row window can only clamp these per-request ranges by intersecting them;
    # neither the mm embed map nor the bidir block map is wired for that.
    ("bidir_blocks", "bidirectional-prompt extend", None),
    ("mm_inputs", "multimodal extend",
     lambda fb: any(m is not None for m in (getattr(fb, "mm_inputs", None) or ()))),
    # A child zips this per-request list against its own lens, which only a
    # mid-request window can disagree about; a first-row window may not refuse.
    ("extend_logprob_start_lens_cpu", "prefill logprobs with a mid-request sub-chunk",
     lambda fb: bool(getattr(fb, "return_logprob", False))
     and any(int(s) for s in (getattr(fb, "extend_logprob_start_lens_cpu", None) or ()))),
)


def _holds_rows(value) -> bool:
    """Whether a field value carries rows: False, None and an empty container are all off --
    a bool field defaults to False, so ``is not None`` alone would refuse every forward."""
    if value is None or value is False:
        return False
    if torch.is_tensor(value):
        return value.numel() > 0
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) > 0
    return True


def _child_refused_reason(fb):
    """Why a child view cannot describe this forward, or None if it can."""
    for field, reason, predicate in _CHILD_REFUSALS:
        value = getattr(fb, field, None)
        if predicate(fb) if predicate is not None else _holds_rows(value):
            return reason
    return None

# What a child may inherit because nothing it runs reads it as rows: a scalar, a forward-level
# decision, or a feature the gate refuses. See the coverage cell in the test named below.
_CHILD_BATCH_OWNED_FIELDS = {
    "forward_mode": "an enum, identical for every child",
    "global_forward_mode": "an enum, identical for every child",
    "spec_algorithm": "an enum; a child drops spec_info instead",
    "capture_hidden_mode": "a forward-level capture decision, one answer per forward",
    "return_logprob": "a bool; the logprob rows are gathered above the token loop",
    "is_extend_in_batch": "a bool about the batch, taken above the token loop",
    "is_prefill_only": "a bool about the batch, taken above the token loop",
    "dp_padding_mode": "an enum; dp-attention forwards are refused",
    "num_token_non_padded": "a scalar padding count, not a per-token row",
    "global_num_token_non_padded": "a scalar padding count, not a per-token row",
    "global_num_token_non_padded_cpu": "a scalar padding count, not a per-token row",
    "global_num_tokens_cpu": "a dp-attention list; such forwards are refused",
    "max_seq_len_override": "a debug scalar, identical for every child",
    "max_seq_len_host": "a debug scalar, identical for every child",
    "reuse_dsa_topk_indices": "a bool set once per forward by index_topk_share",
    "minimax_m3_precached_sparse_layers": "a list of layer numbers, not rows",
    "iteration_ids": "an object of per-forward ids; spec forwards are refused",
    "out_cache_loc_is_physical": "a bool saying whether out_cache_loc is physical",
    "_attn_output": "a graph-replay buffer; capture is refused",
    "_original_batch_size": "two-batch-overlap bookkeeping; TBO is refused",
    "_original_forward_mode": "two-batch-overlap bookkeeping; TBO is refused",
    "_original_num_tokens": "two-batch-overlap bookkeeping; TBO is refused",
    "tbo_parent_dp_offset": "two-batch-overlap bookkeeping; TBO is refused",
    "cross_attention_custom_mask": "encoder-decoder only; refused above",
    "attn_tp_sequence_sharded": "a bool about the TP layout, one answer per forward",
    "draft_step_fold": "a speculative-decoding flag; spec forwards are refused",
}

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class SuperChunkBand(NamedTuple):
    """One band of the active plan: its half-open token range and the view to run it with.

    The range travels with the band so the collector can check the bands tile the forward;
    a bare width would leave every reader to decide whether it means hi-lo or hi.
    """

    lo: int
    hi: int
    child_fb: ForwardBatch

    @property
    def rows(self) -> int:
        return self.hi - self.lo

    def as_slice(self) -> slice:
        """The band's rows as a token-axis slice, the form every loop indexes with."""
        return slice(self.lo, self.hi)


class SuperChunkPlan(tuple):
    """The bands of one forward, in token order. Iterating yields SuperChunkBand."""

    @property
    def widest_rows(self) -> int:
        """The widest band's rows: the one number every per-band scratch is sized by."""
        return super_chunk_widest_rows(self)

    def tiles(self, rows: int) -> bool:
        """Whether the bands cover [0, rows) with no gap and no overlap.

        A loop that writes bands into a `torch.empty` buffer leaves an uncovered row
        holding whatever the allocator left there, so trusting the last bound alone
        lets a gapped plan through.
        """
        end = 0
        for band in self:
            if band.lo != end or band.hi <= band.lo:
                return False
            end = band.hi
        return end == int(rows)


def super_chunk_widest_rows(bands) -> int:
    """The widest band's rows, for bands laid out in token order.

    A loop's per-band scratch is sized by this, never by the forward's rows.
    Bands are read as (lo, hi, ...), so a site carrying extra per-band routing
    beside the range still measures its widest band here rather than at home.
    """
    return max((band[1] - band[0] for band in bands), default=0)


def _super_chunk_unsupported_reason(
    fb: ForwardBatch,
    inner_size: int,
    allow_spec_info_extend: bool = False,
    cut_align: int = 1,
) -> Optional[str]:
    if inner_size <= 0:
        return "disabled (super_chunk_inner_size=0)"
    if not fb.forward_mode.is_extend():
        return "not an EXTEND forward"
    if fb.forward_mode.is_mixed():
        # MIXED carries decode rows alongside the extend rows, but the child
        # views only slice the extend axis (extend_num_tokens); the decode
        # tail would fall through every child. Not seen in our configs
        # (is_mixed_chunk off), kept as a hard gate like the others.
        return "mixed extend+decode batch"
    if torch.cuda.is_current_stream_capturing():
        return "cuda-graph capture"
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )

    if is_in_breakable_cuda_graph():
        # Same exclusion the model-side loops apply (deepseek_v4 hc/attn
        # plans): a graph piece replaying wrapper.forward must not depend on
        # live-iterator state.
        return "breakable cuda-graph piece"
    if getattr(fb, "tbo_children", None) is not None:
        return "two-batch overlap"
    if fb.spec_info is not None:
        # Draft-extend forwards carry an EagleDraftInput on an EXTEND batch;
        # the model reads it once per forward (dsa seed capture), never per
        # token, so the token loop is still exact there.
        if not allow_spec_info_extend:
            return "speculative decoding"
    if getattr(fb, "global_num_tokens_cpu", None) is not None:
        return "dp-attention mlp sync"
    dsv4_loc = fb.out_cache_loc_dsv4
    if dsv4_loc is not None:
        # Every packed pool loc is a per-extend-token row; the child builder
        # slices all four on the token axis. Anything else-shaped (e.g. an
        # allocator variant that packs per-page) stays monolithic.
        num_tok = fb.extend_num_tokens
        if num_tok is None or any(
            not torch.is_tensor(getattr(dsv4_loc, f))
            or getattr(dsv4_loc, f).shape[0] != num_tok
            for f in ("out_full_loc", "out_swa_loc", "out_c4_loc", "out_c128_loc")
        ):
            return "dsv4 packed out_cache_loc (unshapable)"
    num = fb.extend_num_tokens
    if num is None or num <= inner_size:
        return "single sub-chunk"
    # Defense-in-depth: no child may straddle a sequence boundary (that is the
    # Xid-43 crash shape). compute_super_chunk_token_bounds cuts at the
    # sequence boundaries, so this only fires when it cannot know them
    # (extend_seq_lens_cpu missing, or its sum disagreeing with the token
    # axis while the batch packs several requests).
    ext_lens = getattr(fb, "extend_seq_lens_cpu", None)
    if ext_lens is not None and len(ext_lens) > 1:
        boundaries = []
        cum = 0
        for el in ext_lens[:-1]:
            cum += int(el)
            boundaries.append(cum)
        if any(
            lo < b < hi
            for b in boundaries
            for lo, hi in compute_super_chunk_token_bounds(
                fb, inner_size, cut_align=cut_align
            )
        ):
            return "child would straddle a sequence boundary"
    # Worth the attribute reads only now that the forward is known to be cut: reading a value
    # that addresses a space a child cannot express would be silent, so it runs monolithic.
    return _child_refused_reason(fb)


def _child_cut_align(primary: AttentionBackend) -> int:
    """Token alignment a child's cut must keep, measured from its own sequence.

    A backend that compresses ``ratio`` tokens into one index entry can only
    start a sub-chunk where its own block grid can land, and it reads that
    starting point straight out of the cut (build_super_chunk_children sets
    ``prefix = pref + (cut - seq_start)``), so an offset that is not a multiple
    of the ratio means "a group is half written". QSA is the only one with such
    a grid; backends without it impose nothing (align 1).
    """
    pool = getattr(primary, "token_to_kv_pool", None)
    ratio = getattr(pool, "qsa_compress_ratio", 1)
    try:
        return max(1, int(ratio or 1))
    except (TypeError, ValueError):
        return 1


def compute_super_chunk_token_bounds(
    fb: ForwardBatch, inner_size: int, cut_align: int = 1
) -> List[Tuple[int, int]]:
    """Token-axis [lo, hi) bounds: every sequence cut at its OWN multiples of inner_size.

    The scheduler sizes EXTEND batches to CAP=LK_GPU_PREFILL_SUB_M, so one forward can pack
    several requests. Two things follow. A child may not straddle two requests: one that covers
    the tail of one request and the head of the next misdescribes its rows and the attention
    kernels trap (Xid 43, scheduler SIGABRT), so every sequence boundary is a cut. And a batch
    may not decide where a request's seams fall: cutting the packed axis slides a later
    request's seams by whatever sits in front of it, which neither the request nor any later
    run can see or undo, while scheduler chunking gives that same request seams measured from
    its own start. So the grid is sequence-local, which is the scheduler's answer. Short
    remainder children are fine (single-sequence slices are supported at any length). When
    extend_seq_lens_cpu is unavailable the grid-only cut is kept (no allocation here); the gate
    in _super_chunk_unsupported_reason is what disables the wrapper for batches whose children
    would straddle.

    ``cut_align`` (the child's compression ratio, see _child_cut_align) is the other half of the
    same mistake: a child may start only where its index grid can land, and it reads that start
    straight out of the cut (build_super_chunk_children sets ``prefix = pref + (cut - seq_start)``),
    so an offset that is not a multiple of the ratio means "a group is half written". That bit of
    it was the 02:53 crash (qsa extend assert, empty message pre-naming): a long-tail-plus-
    short-ride batch, whose packed grid had put a residue-carrying offset inside the later
    request, where months of single-sequence prefills had never put one. A sequence-local grid
    keeps every mid-sequence offset a multiple of inner_size on its own, so this loop now has
    work only when inner_size itself is not a multiple of the ratio; snapping down stays inside
    the same sequence, so a child grows by at most cut_align - 1 rows and still covers exactly
    one sequence.
    """
    total = fb.extend_num_tokens
    cuts = {0, total}
    ext_lens = getattr(fb, "extend_seq_lens_cpu", None)
    if ext_lens is not None and sum(int(el) for el in ext_lens) == total:
        cum = 0
        starts = []
        lengths = []
        for el in ext_lens:
            starts.append(cum)
            lengths.append(int(el))
            cum += lengths[-1]
            if 0 < cum < total:
                cuts.add(cum)
            seam = starts[-1] + inner_size  # the sequence's own grid, not the packed one
            while seam < cum:
                cuts.add(seam)
                seam += inner_size
        if cut_align > 1:
            import bisect

            for c in [c for c in cuts if 0 < c < total]:
                r = bisect.bisect_right(starts, c) - 1
                if starts[r] < c < starts[r] + lengths[r]:  # strictly inside seq r
                    off = c - starts[r]
                    if off % cut_align:
                        cuts.discard(c)
                        cuts.add(starts[r] + (off // cut_align) * cut_align)
    else:
        # No sequence lengths to measure from, so no local grid can be placed; the straddle gate
        # in _super_chunk_unsupported_reason is what keeps such a batch from being cut at all.
        grid = inner_size
        while grid < total:
            cuts.add(grid)
            grid += inner_size
    pts = sorted(cuts)
    return list(zip(pts, pts[1:]))




_SC_DUMPED = set()

def build_super_chunk_children(
    fb: ForwardBatch, bounds: List[Tuple[int, int]]
) -> List[ForwardBatch]:
    """Per-sub-chunk ForwardBatch views. Sequential token layout: request r
    owns [cum[r], cum[r+1]). With the sequence-aware cuts in
    compute_super_chunk_token_bounds each child lies within exactly one
    sequence (batch_size 1, possibly mid-sequence with a grown prefix); the
    run-scan below still handles multi-request children generically."""
    ext_lens = fb.extend_seq_lens_cpu
    pref_lens = fb.extend_prefix_lens_cpu
    assert ext_lens is not None and pref_lens is not None

    cum = [0]
    for el in ext_lens:
        cum.append(cum[-1] + el)

    children = []
    r0 = 0
    for child_index, (lo, hi) in enumerate(bounds):
        # requests overlapping [lo, hi): r in [r1, r_end), monotone in chunk
        # index because tokens lay out request-contiguous
        r1 = r0
        while r1 < len(ext_lens) and cum[r1 + 1] <= lo:
            r1 += 1
        r_end = r1
        while r_end < len(ext_lens) and cum[r_end] < hi:
            r_end += 1
        assert r_end > r1, "token cut produced an empty request run"

        child = copy.copy(fb)
        child.tbo_children = None
        child.tbo_parent_token_range = None
        child.tbo_padded_len = None
        child.spec_info = None
        child.forward_metadata_ready = False
        # Routes wrapper.forward back to this child's backend without
        # re-entering the token loop: model layers that project per token
        # (qkv / GDN in_proj) use super_chunk_token_plan() to move their
        # projections inside the loop and then call in with the child view.
        child.super_chunk_child_index = child_index
        # Whole-forward batch, for the decisions that have to agree with the
        # model-side dispatch (see super_chunk_parent_batch). A weakref: the
        # wrapper keeps child batches alive between forwards, and a strong ref
        # would keep the parent's token-sized tensors with them. Test doubles
        # (SimpleNamespace and friends) cannot be weakly referenced; for those
        # the reference itself is what the caller handed us, so hold it directly.
        try:
            child.super_chunk_parent_fb = weakref.ref(fb)
        except TypeError:
            child.super_chunk_parent_fb = fb

        tok = slice(lo, hi)
        child.input_ids = fb.input_ids[tok] if fb.input_ids is not None else None
        child.positions = fb.positions[tok] if fb.positions is not None else None
        child.out_cache_loc = fb.out_cache_loc[tok]
        if fb.out_cache_loc_virtual is not None:
            child.out_cache_loc_virtual = fb.out_cache_loc_virtual[tok]
        # The child inherits the parent's plan, so the fields it resolves
        # through that plan narrow with the token axis as out_cache_loc does.
        child.iteration_cols = (
            None
            if fb.iteration_ids is None
            else fb.iteration_ids.cols_slice(fb.iteration_cols, tok)
        )
        # mrope keeps tokens on dim 1, so the axis is declared, as in _SLICEABLE_KWARGS: the QSA
        # backend ropes from it whenever it is set, and a child would rope the parent's rows.
        if fb.mrope_positions is not None:
            child.mrope_positions = _slice_token_axis(
                fb.mrope_positions, fb.extend_num_tokens, lo, hi, axis=1
            )
        dsv4_loc = fb.out_cache_loc_dsv4
        if dsv4_loc is not None:
            # The four packed pool locs are per-extend-token rows (the gate
            # in _super_chunk_unsupported_reason checked the shape); each
            # child writes exactly its own [lo, hi) slice of every pool.
            import dataclasses

            child.out_cache_loc_dsv4 = dataclasses.replace(
                dsv4_loc,
                out_full_loc=dsv4_loc.out_full_loc[tok],
                out_swa_loc=dsv4_loc.out_swa_loc[tok],
                out_c4_loc=dsv4_loc.out_c4_loc[tok],
                out_c128_loc=dsv4_loc.out_c128_loc[tok],
            )

        req = slice(r1, r_end)
        child.batch_size = r_end - r1
        child.req_pool_indices = fb.req_pool_indices[req]
        if fb.req_pool_indices_cpu is not None:
            # Its CPU mirror, read by the dsa kpool plan under the child's own
            # request ordinals.
            child.req_pool_indices_cpu = fb.req_pool_indices_cpu[req]

        # per-request chunk-local extend/prefix: overlap length & prefix-so-far
        child_ext = []
        child_pref = []
        for r in range(r1, r_end):
            ov_lo = max(lo, cum[r])
            ov_hi = min(hi, cum[r + 1])
            child_ext.append(ov_hi - ov_lo)
            child_pref.append(pref_lens[r] + (ov_lo - cum[r]))

        dev = fb.req_pool_indices.device
        child.extend_seq_lens_cpu = child_ext
        child.extend_prefix_lens_cpu = child_pref

        # CPU-side track lists (lk_moe CPU-prefill metadata path): the parent
        # decided "this request tracks at seqlen B in this chunk", but B lands
        # in exactly ONE sub-chunk's window. Without the range filter every
        # child would snap, and a child whose window ends before B computes an
        # h row index past its own chunk grid (device-side OOB).
        parent_cpu_mask = getattr(fb, "mamba_prefill_track_mask_cpu", None)
        parent_cpu_trk = getattr(fb, "mamba_track_seqlens_cpu", None)
        if parent_cpu_trk is not None:
            child.mamba_track_seqlens_cpu = [parent_cpu_trk[r] for r in range(r1, r_end)]
        if parent_cpu_mask is not None:
            assert parent_cpu_trk is not None, (
                "cpu-prefill track metadata requires mamba_track_seqlens_cpu"
            )
            child.mamba_prefill_track_mask_cpu = [
                bool(parent_cpu_mask[r])
                and child_pref[i] < parent_cpu_trk[r] <= child_pref[i] + child_ext[i]
                for i, r in enumerate(range(r1, r_end))
            ]
        child.extend_seq_lens = torch.tensor(child_ext, dtype=torch.int32, device=dev)
        child.extend_prefix_lens = torch.tensor(
            child_pref, dtype=torch.int32, device=dev
        )
        child.extend_start_loc = torch.cumsum(
            child.extend_seq_lens, dim=0, dtype=torch.int32
        ) - child.extend_seq_lens
        child.extend_num_tokens = hi - lo

        child_seq_lens = child.extend_prefix_lens + child.extend_seq_lens
        child.seq_lens = child_seq_lens.to(fb.seq_lens.dtype)
        child.seq_lens_cpu = child_seq_lens.to("cpu", non_blocking=True)
        child.seq_lens_sum = int(sum(child_pref) + sum(child_ext))

        # Mamba/PLE track bookkeeping: the scheduler snapshots the state at
        # the END of a request's new tokens, so only the sub-chunk containing
        # that end may fire (see schedule_batch's track_entry calculation).
        # Per-sub-chunk local offsets stay exact because child prefixes carry
        # the consumed amount; later sub-chunks must not re-snap (their local
        # aligned offset would point past the request's tokens).
        ended_in_chunk = None
        parent_mask = getattr(fb, "mamba_track_mask", None)
        if parent_mask is not None:
            ended_in_chunk = torch.tensor(
                [cum[r + 1] <= hi for r in range(r1, r_end)],
                dtype=torch.bool,
                device=parent_mask.device,
            )
        for field in ("mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens"):
            value = getattr(fb, field, None)
            if value is None:
                continue
            value = value[r1:r_end]
            if field == "mamba_track_mask" and ended_in_chunk is not None:
                value = value & ended_in_chunk
            setattr(child, field, value)

        if _SC_DEBUG:
            # Against the parent's own rows, so a served forward needs no run-to-run repeatability.
            _check_child_rope_rows(fb, child, lo, hi)

        children.append(child)
        r0 = r1

    return children


def _check_child_rope_rows(parent, child, lo: int, hi: int) -> None:
    """LK_SUPER_CHUNK_DEBUG only: a child ropes exactly the parent's rows for [lo, hi).

    The contract is the cell named
    test_the_debug_tripwire_rejects_a_child_with_parent_rows; this is the same claim checked
    where a wrong axis would otherwise show up as numbers instead of a red cell. torch.equal
    costs a device sync, so a served run pays it only under the debug variable.
    """
    for parent_rows, child_rows, axis in (
        (parent.positions, child.positions, 0),
        (parent.mrope_positions, child.mrope_positions, 1),
    ):
        if parent_rows is None:
            continue
        want = parent_rows.narrow(axis, lo, hi - lo)
        assert child_rows is not None and child_rows.shape == want.shape, (
            f"super-chunk child over [{lo}, {hi}) ropes "
            f"{'None' if child_rows is None else tuple(child_rows.shape)} rows where the "
            f"parent has {tuple(want.shape)}"
        )
        assert torch.equal(child_rows, want), (
            f"super-chunk child over [{lo}, {hi}) ropes rows the parent does not have there"
        )


def _token_axis_of(tensor: torch.Tensor) -> int:
    """The convention alone, with nothing to check it against: a leading length-1
    axis is the batch, so tokens sit on dim 1, else dim 0."""
    return 1 if (tensor.dim() > 1 and tensor.shape[0] == 1) else 0


def _token_axis(tensor: torch.Tensor, token_total: int) -> int:
    """The token axis, checked against the forward's row count."""
    axis = _token_axis_of(tensor)
    assert tensor.shape[axis] == token_total, (
        f"{tuple(tensor.shape)} puts {tensor.shape[axis]} rows on the token axis "
        f"(dim {axis}) but this forward carries {token_total} tokens"
    )
    return axis


def _slice_token_axis(tensor: torch.Tensor, token_total: int, lo: int, hi: int, axis=None):
    """The tokens of a field, by axis or by the convention in _token_axis. The axis is
    explicit wherever this file already knows it (see _SLICEABLE_KWARGS)."""
    if axis is None:
        axis = _token_axis(tensor, token_total)
    else:
        assert tensor.shape[axis] == token_total, (
            f"{tuple(tensor.shape)} puts {tensor.shape[axis]} rows on the declared token "
            f"axis {axis} but this forward carries {token_total} tokens"
        )
    chunk = tensor.narrow(axis, lo, hi - lo)
    assert chunk.shape[axis] == hi - lo, (
        f"child slice of {tuple(tensor.shape)} covers {chunk.shape[axis]} of "
        f"{hi - lo} tokens on dim {axis}"
    )
    return chunk


def _write_token_axis(dst: torch.Tensor, src: torch.Tensor, lo: int) -> None:
    """Put src's rows into dst at offset lo -- the write-side counterpart of
    _slice_token_axis, so who-lands-where has one home and not two."""
    axis = _token_axis_of(dst)
    assert lo + src.shape[axis] <= dst.shape[axis], (
        f"{tuple(src.shape)} at offset {lo} overruns {tuple(dst.shape)} on dim {axis}"
    )
    dst.narrow(axis, lo, src.shape[axis]).copy_(src)


class SuperChunkAttnBackend(AttentionBackend):
    """Wraps a full attention backend; EXTEND forwards bigger than
    inner_size run their attention as serial sub-chunk passes."""

    # kwargs whose value carries a token axis, mapped to the axis to slice:
    # topk rows are per-token ([tokens, ...]); the GDN output buffer is
    # [1, tokens, heads, dim]; q_rope/k_rope are the MLA rope split of q/k
    # (dsv2-MLA dispatch, e.g. GLM5-Next). Anything else forces the safe
    # passthrough.
    _SLICEABLE_KWARGS = {
        "topk_indices": 0,
        "linear_attn_output": 1,
        "q_rope": 0,
        "k_rope": 0,
    }
    # Per-forward scalars/whole-batch tensors: identical for every chunk,
    # forwarded verbatim (dsv4's compress_ratio selects the KV pool per layer;
    # attn_sink is a per-request MLA sink, not a per-token row; cos_sin_cache
    # is the full rope table, is_neox/llama_4_scaling/sinks are per-layer).
    _PASSTHROUGH_KWARGS = frozenset(
        {
            "compress_ratio",
            "attn_sink",
            "cos_sin_cache",
            "is_neox",
            "llama_4_scaling",
            "sinks",
        }
    )

    def __init__(
        self,
        primary: AttentionBackend,
        inner_size: int,
        creator=None,
        allow_spec_info_extend: bool = False,
    ):
        super().__init__()
        self.primary = primary
        self.inner_size = inner_size
        # What a cut inside a sequence must be a multiple of, measured from that
        # sequence's start (02:53 crash: a grid cut is aligned to the batch grid,
        # not to the sequence; see compute_super_chunk_token_bounds).
        self._cut_align = _child_cut_align(primary)
        self._creator = creator
        self._allow_spec_info_extend = allow_spec_info_extend
        self._mtp_shared_state = None
        self._child_bounds: Optional[List[Tuple[int, int]]] = None
        self.token_to_kv_pool = primary.token_to_kv_pool
        self.req_to_token_pool = primary.req_to_token_pool
        # Not in the delegation loop below: upstream d5bc823ad5 took kv_index_translator
        # off AttentionBackend, so dir() no longer reaches it; forward it if it exists.
        if hasattr(primary, "kv_index_translator"):
            self.kv_index_translator = primary.kv_index_translator
        self.extend_dummy_seqs_capped_by_req_pool = getattr(
            primary, "extend_dummy_seqs_capped_by_req_pool", False
        )
        self._child_backends: List[AttentionBackend] = []
        self._child_batches: Optional[List[ForwardBatch]] = None
        # per-forward plan: None => passthrough (primary runs the whole batch)
        self._active = False
        self._warned_kwargs = set()
        self._warned_unknown_kwargs = set()
        self._warned_reasons = set()

    @classmethod
    def init_new(
        cls,
        creator: Callable[[], AttentionBackend],
        inner_size: int,
        allow_spec_info_extend: bool = False,
    ):
        return cls(
            primary=creator(),
            inner_size=inner_size,
            creator=creator,
            allow_spec_info_extend=allow_spec_info_extend,
        )

    def _ensure_child(self, idx: int) -> AttentionBackend:
        while len(self._child_backends) <= idx:
            assert self._creator is not None, (
                "SuperChunkAttnBackend built without a creator; use init_new()"
            )
            child = self._creator()
            state = getattr(self, "_mtp_shared_state", None)
            if state is not None:
                child.set_mtp_shared_sparse_indices(state)
            self._child_backends.append(child)
        return self._child_backends[idx]

    def super_chunk_child_backend(self, index: int) -> AttentionBackend:
        """The child backend of an active plan forward (indexer-side entry:
        metadata/pool bookkeeping must resolve per sub-chunk, not through the
        wrapper, so layers running their loop call this per segment)."""
        return self._ensure_child(index)

    # QSA MTP-shared sparse indices: every backend that may serve a forward
    # needs the state (children included), else per-chunk capture silently
    # no-ops and MTP decode reuses a stale selection.
    def set_mtp_shared_sparse_indices(self, state) -> None:
        self._mtp_shared_state = state
        self.primary.set_mtp_shared_sparse_indices(state)
        for child in self._child_backends:
            child.set_mtp_shared_sparse_indices(state)

    def _primary_in_late_layer_tail(self) -> bool:
        """True while the model runs decoder SWA bounded replay late layers.

        enter_late_layer_tail swaps the primary's full-row metadata for the
        tail metadata (identity check: no extra state on the primary). In that
        window the model hands the backend tail-gathered rows, which no
        token-axis child view can reproduce; forward() delegates to primary
        and model-side plans stop (their rows no longer match the plan).
        """
        md = getattr(self.primary, "forward_metadata", None)
        tail = getattr(self.primary, "tail_forward_metadata", None)
        return md is not None and md is tail

    def super_chunk_plan(self):
        """[(lo, hi, child_forward_batch)] for the active forward, else None.

        Model layers whose projections produce token-sized intermediates
        (qkv / gate, GDN in_proj) call this, run their per-token math on the
        slice and re-enter forward with the child view (marked with
        super_chunk_child_index); that keeps every projection inside the
        inner-loop footprint. Layers that only know q/k/v tensors keep the
        wrapper-level loop below, which slices what it is handed.
        """
        if not self._active or self._child_batches is None:
            return None
        if self._primary_in_late_layer_tail():
            return None
        return SuperChunkPlan(
            SuperChunkBand(lo, hi, self._child_batches[i])
            for i, (lo, hi) in enumerate(self._child_bounds)
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        census_arm(int(forward_batch.extend_num_tokens or 0))
        reason = _super_chunk_unsupported_reason(
            forward_batch,
            self.inner_size,
            self._allow_spec_info_extend,
            cut_align=self._cut_align,
        )
        if reason is None:
            # A backend that serves this forward with one dense attention kernel
            # over every token of each sequence (DSA MHA_ONE_SHOT) has k/v on
            # the KV-token axis, not the EXTEND-row axis the cut below makes;
            # slicing those per sub-chunk would quietly attend to the wrong
            # rows. Let the primary run the whole forward.
            planned = getattr(self.primary, "dense_prefill_planned", None)
            if planned is not None and planned(forward_batch):
                reason = "dense one-shot prefill"
        if reason is not None:
            self._active = False
            self._child_batches = None
            self._child_bounds = None
            # One announcement per reason, and only for a forward wide enough that running it
            # untiled is what the step's room has to pay for.
            rows = int(forward_batch.extend_num_tokens or 0)
            width = published_step_rows()
            if (
                width is not None
                and reason not in _SC_WIDE_REFUSALS
                and 2 * rows >= width
            ):
                _SC_WIDE_REFUSALS.add(reason)
                logger.warning(
                    "[super-chunk] a forward of %d rows runs untiled: reason=%s inner=%s",
                    rows,
                    reason,
                    self.inner_size,
                )
            if _SC_DEBUG and reason not in _SC_WARNED_REASONS:
                _SC_WARNED_REASONS.add(reason)
                logger.warning(
                    "[sc-dbg] disabled reason=%s rows=%s inner=%s",
                    reason,
                    forward_batch.extend_num_tokens,
                    self.inner_size,
                )
            self.primary.init_forward_metadata(forward_batch=forward_batch)
            return

        bounds = compute_super_chunk_token_bounds(
            forward_batch, self.inner_size, cut_align=self._cut_align
        )
        self._child_bounds = bounds
        self._child_batches = build_super_chunk_children(forward_batch, bounds)
        for i, child_fb in enumerate(self._child_batches):
            self._ensure_child(i).init_forward_metadata(child_fb)
        # Primary metadata too: the per-call safe-side fallback replays the
        # whole forward on primary and must find its metadata in place.
        # Decoder SWA bounded replay builds a tail metadata on the primary as
        # well; it is NOT a reason to disable the wrapper. The projection
        # loops run over the full super-chunk for the early layers, then the
        # model swaps onto the tail at late_layer_start: super_chunk_plan()
        # goes None and forward() delegates to the primary (tail-row q cannot
        # be sliced by token-axis child views).
        self.primary.init_forward_metadata(forward_batch=forward_batch)
        self._active = True
        if _SC_DEBUG:
            # Per cut forward: log-once let warmup spend the line, leaving only the absence of a
            # refusal as evidence, and refusals are deduplicated per reason, so absence proves naught.
            logger.info(
                "[sc-dbg] wrapper active rows=%s chunks=%d inner=%s",
                forward_batch.extend_num_tokens,
                len(bounds),
                self.inner_size,
            )

    def forward(
        self,
        q: Optional[torch.Tensor] = None,
        k: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        layer=None,
        forward_batch: Optional[ForwardBatch] = None,
        save_kv_cache: bool = True,
        *,
        mixed_qkv: Optional[torch.Tensor] = None,
        a: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        census_full_width_step(
            self.inner_size,
            int(getattr(forward_batch, "extend_num_tokens", 0) or 0),
            "attn",
        )
        if self._primary_in_late_layer_tail():
            # Decoder SWA bounded replay tail: q/k/v are the tail-gathered
            # rows and the primary already holds the matching metadata.
            return self.primary.forward(
                q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache,
                **(
                    {"mixed_qkv": mixed_qkv, "a": a, "b": b}
                    if mixed_qkv is not None
                    else {}
                ),
                **kwargs,
            )
        child_index = getattr(forward_batch, "super_chunk_child_index", None)
        if child_index is not None:
            # Model-side projection loop (super_chunk_plan): the tensors are
            # already this child's slice; run its kernel directly.
            return self._ensure_child(child_index).forward(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **(
                    {"mixed_qkv": mixed_qkv, "a": a, "b": b}
                    if mixed_qkv is not None
                    else {}
                ),
                **kwargs,
            )
        # Linear (mixed_qkv) and QSA (topk_indices) entries join the token-axis
        # loop too: GDN advances its state through the mamba pool exactly like
        # today's scheduler chunks do (child == one chunk window), and QSA's
        # per-token selections slice with the tokens they were computed for.
        unknown = [
            key
            for key in kwargs
            if key not in self._SLICEABLE_KWARGS
            and key not in self._PASSTHROUGH_KWARGS
        ]
        if (
            not self._active
            or self._child_batches is None
            or (q is None and mixed_qkv is None)
            or unknown
            or (mixed_qkv is not None and not torch.is_tensor(mixed_qkv))
        ):
            if (
                self._active
                and unknown
                and self._child_batches is not None
                and (q is not None or mixed_qkv is not None)
            ):
                # The one silent no-op mode: a model-side kwarg outside the
                # whitelist disables the loop for that layer EVERY forward.
                # Loud once per key set, quiet after.
                sig = tuple(sorted(unknown))
                if sig not in self._warned_unknown_kwargs:
                    self._warned_unknown_kwargs.add(sig)
                    logger.warning(
                        "super-chunk passthrough for layer %s: kwargs %s "
                        "outside the slice/passthrough whitelist; SUB_M has "
                        "no effect on this layer.",
                        type(layer).__name__ if layer is not None else "?",
                        list(sig),
                    )
            return self.primary.forward(
                q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache,
                **(
                    {"mixed_qkv": mixed_qkv, "a": a, "b": b}
                    if mixed_qkv is not None
                    else {}
                ),
                **kwargs,
            )
        outs = []
        out = None  # stream buffer for the plain [tokens, ...] output path
        total = self._child_bounds[-1][1]
        for key, axis in self._SLICEABLE_KWARGS.items():
            value = kwargs.get(key)
            if value is not None and value.dim() > axis and value.shape[axis] < total:
                # Assumption broke (unexpected layout): run the whole forward
                # on primary instead of guessing an axis. Loud once per key.
                if key not in self._warned_kwargs:
                    self._warned_kwargs.add(key)
                    logger.warning(
                        "super-chunk: kwarg %r has shape %s, too small along "
                        "axis %d for slicing; falling back to single-pass.",
                        key,
                        tuple(value.shape),
                        axis,
                    )
                return self.primary.forward(
                    q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache,
                    **(
                        {"mixed_qkv": mixed_qkv, "a": a, "b": b}
                        if mixed_qkv is not None
                        else {}
                    ),
                    **kwargs,
                )
        for i, (lo, hi) in enumerate(self._child_bounds):
            child_fb = self._child_batches[i]
            extra = {
                key: kwargs[key].narrow(axis, lo, hi - lo)
                for key, axis in self._SLICEABLE_KWARGS.items()
                if key in kwargs
            }
            extra.update(
                {
                    key: kwargs[key]
                    for key in self._PASSTHROUGH_KWARGS
                    if key in kwargs
                }
            )
            if mixed_qkv is None:
                # dsv4 asserts ``k is v`` (shared KV tensor): keep object
                # identity by slicing once and handing the same view to both.
                if k is v:
                    k_chunk = v_chunk = None if k is None else k[lo:hi]
                else:
                    k_chunk = None if k is None else k[lo:hi]
                    v_chunk = None if v is None else v[lo:hi]
                r = self._ensure_child(i).forward(
                    None if q is None else q[lo:hi],
                    k_chunk,
                    v_chunk,
                    layer,
                    child_fb,
                    save_kv_cache=save_kv_cache,
                    **extra,
                )
            else:
                r = self._ensure_child(i).forward(
                    None,
                    None,
                    None,
                    layer,
                    child_fb,
                    save_kv_cache=save_kv_cache,
                    mixed_qkv=_slice_token_axis(mixed_qkv, total, lo, hi),
                    a=None if a is None else _slice_token_axis(a, total, lo, hi),
                    b=None if b is None else _slice_token_axis(b, total, lo, hi),
                    **extra,
                )
            if len(self._child_bounds) > 1:
                # Write-through: each band's result is placed at once and freed, where
                # collecting them and torch.cat-ing costs the whole forward width twice.
                if out is None:
                    out = super_chunk_output_like(r, total, rows=hi - lo)
                super_chunk_write_band(out, r, lo, rows=hi - lo)
            else:
                outs.append(r)
        if out is not None:
            return out
        return outs[0]

    def shared_read_ends(self, fm):
        return self.primary.shared_read_ends(fm)

    def __getattr__(self, name):
        # Fallback for names the base class does not declare (backend-specific
        # helpers). Anything the base DOES declare is handled by the delegation
        # loop below, because __getattr__ never runs when the lookup already
        # resolves — and the base's NotImplementedError stubs always resolve.
        return getattr(self.primary, name)


def _super_chunk_backend(forward_batch):
    """The backend carrying the plan: fb.attn_backend, else the ambient one.

    Draft-extend wiring keeps the wrapper on the ambient ForwardContext (what
    RadixAttention dispatches through) instead of fb.attn_backend; without this
    fallback the model loop would go None while the wrapper still loops,
    materialising CAP-sized projections outside the circle. ``forward_batch``
    may be None for callers that only know the ambient context.
    """
    backend = getattr(forward_batch, "attn_backend", None)
    if backend is not None:
        return backend
    from sglang.srt.model_executor.forward_context import (
        get_forward_context,
        has_forward_context,
    )

    return get_forward_context().attn_backend if has_forward_context() else None


def super_chunk_in_late_tail(forward_batch) -> bool:
    """True while decoder SWA bounded replay has swapped onto tail metadata.

    Model-side loops stop here: their plan was built for full extend rows, and
    the late layers receive tail-gathered rows instead (rows mismatch is the
    guard, this check keeps the expected stop out of the FALLBACK diagnostics).
    """
    backend = _super_chunk_backend(forward_batch)
    if backend is None:
        return False
    md = getattr(backend, "forward_metadata", None)
    tail = getattr(backend, "tail_forward_metadata", None)
    return md is not None and md is tail


def super_chunk_parent_batch(forward_batch) -> Optional[ForwardBatch]:
    """The whole-forward batch a sub-chunk view was cut from, or None.

    A child view reports the token range it covers, which means its `seq_lens`
    and its per-forward token budget are smaller than the forward's (prefix so
    far + its own window). Anything the model dispatches ONCE PER LAYER from
    the primary backend's state must therefore be decided on this batch and not
    on the child view, or a child can pick a different route than the tensors
    the model built. Dense-vs-sparse prefill is exactly such a decision: on
    SM120 it is gated on the KV length, so a 3072-row forward cut into 1024-row
    children has the primary answer "sparse" (3072 > threshold) while every
    early child answers "dense" (its own kv len is <= threshold); the MLA route
    then met the dense kernel and tripped its q_rope assert (GLM-5.3 TP4,
    2026-12-03). Returns None for a batch that is not a child view, i.e. "the
    batch you were handed is the whole forward".
    """
    if forward_batch is None:
        return None
    parent = getattr(forward_batch, "super_chunk_parent_fb", None)
    if parent is not None:
        # Chained views (a cut of a cut) resolve to the root forward.
        while True:
            value = parent() if callable(parent) else parent
            upper = getattr(value, "super_chunk_parent_fb", None)
            if upper is None:
                return value
            parent = upper
    return None


def super_chunk_token_plan(forward_batch: ForwardBatch, name: str = ""):
    """Model-layer entry point: the active sub-chunk plan or None.

    None means "run today's whole-forward path" (no wrapper, wrapper
    passthrough, decode/capture/spec...). Otherwise the caller loops the
    returned (lo, hi, child_fb) ranges with its per-token math; calls made
    with a child view route back through SuperChunkAttnBackend.forward to the
    matching child backend without any further slicing.

    A component that owns an intermediate calls super_chunk_bands() instead:
    that adds the guards a loop needs before it slices anything.
    """
    if super_chunk_loop_disabled(name):
        return None
    backend = _super_chunk_backend(forward_batch)
    plan_fn = getattr(backend, "super_chunk_plan", None)
    return plan_fn() if plan_fn is not None else None


_SC_REPORTED = set()


def _sc_report(site: str, verdict: str, plan, rows: int, why: str = "") -> None:
    """One line per (site, verdict): a component silently running at CAP rows is
    otherwise only visible as a CAP-shaped allocation."""
    if not _SC_DEBUG:
        return
    key = (site, verdict)
    if key in _SC_REPORTED:
        return
    _SC_REPORTED.add(key)
    logger.info(
        "[sc-dbg] %s %s plan=%s rows=%d widest=%s%s",
        site,
        verdict,
        None if plan is None else len(plan),
        rows,
        None if plan is None else plan.widest_rows,
        f" why={why}" if why else "",
    )


def super_chunk_bands(
    forward_batch: Optional[ForwardBatch], rows: int, name: str
) -> Optional[SuperChunkPlan]:
    """The plan one model-side loop should run, or None to run today's one pass.

    Every guard a loop needs lives here, because slicing by a plan that was not
    built for these rows is never sound: a component that misses one of them
    keeps running at CAP rows, which is the shape that OOMs a 32K prefill.
    `name` only picks the diagnostic off-switch (LK_SUPER_CHUNK_NO_<NAME>, and
    LK_SUPER_CHUNK_NO_LOOPS for all of them) and the reported line.

    `forward_batch` may be None for a component that only knows the ambient
    backend; the child-view guard then has no batch to read, and the wrapper's
    own state is what stops the loop.
    """
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.runtime_context import get_forward

    if get_is_capture_mode():
        return None
    if is_in_breakable_cuda_graph():
        # A graph piece replaying the loop must not depend on live-iterator state,
        # and a piece's fused helper re-reads the ambient batch, not the child view.
        return None
    if get_forward().sp_active:
        # Sequence parallel reduces inside the row-parallel linears, so a cut would
        # run several collectives where the layer runs one.
        return None
    if forward_batch is not None and super_chunk_child_index(forward_batch) is not None:
        # This call IS one band of a running loop: banding again would nest the plan.
        return None
    if super_chunk_loop_disabled("plan"):
        return None
    if super_chunk_in_late_tail(forward_batch):
        # Decoder SWA bounded replay hands the layer tail-gathered rows, which are
        # not the plan's full extend: an expected stop, not a fallback.
        return None
    plan = super_chunk_token_plan(forward_batch, name)
    if plan is None:
        return None
    if len(plan) < 2:
        return None
    if not plan.tiles(rows):
        _sc_report(name, "FALLBACK", plan, rows, why="rows")
        return None
    _sc_report(name, "LOOP", plan, rows)
    return plan


def _require_tiling(bands: SuperChunkPlan) -> int:
    """The row count the bands must cover, raising if they do not tile it.

    Both loop forms check here, because a band loop that skips a row writes a
    result row nobody produced.
    """
    if not bands:
        raise ValueError("BUG: an empty super-chunk plan runs no rows at all")
    total = bands[-1].hi
    if not bands.tiles(total):
        raise ValueError(
            f"BUG: super-chunk bands must tile [0, {total}) with no gap or overlap, "
            "got " + " ".join(f"[{b.lo},{b.hi})" for b in bands)
        )
    return total


def super_chunk_walk(plan: SuperChunkPlan, run: Callable) -> None:
    """Run ``run(band)`` for every band, keeping no whole-forward result.

    For the loops whose math already writes where it belongs -- an ``out=``
    argument or a view of a buffer the caller owns -- so joining results is
    not on the path. `collect` is the form that returns one buffer; a loop
    needing neither form still goes through this so the tiling check happens
    once, before any band is run.
    """
    bands = plan if isinstance(plan, SuperChunkPlan) else SuperChunkPlan(plan)
    _require_tiling(bands)
    for band in bands:
        run(band)


def super_chunk_child_index(forward_batch) -> Optional[int]:
    """Which band of the active plan this batch is a view of, or None."""
    if forward_batch is None:
        return None
    return getattr(forward_batch, "super_chunk_child_index", None)


def super_chunk_child_backend(forward_batch, backend):
    """The backend a band's own helper calls must resolve through, or `backend`.

    The wrapper routes a band's .forward call; the pool/indexer helpers a layer
    calls beside it do not go through .forward, so they need this to land on the
    same sub-chunk's backend.
    """
    index = super_chunk_child_index(forward_batch)
    if index is None:
        return backend
    child_fn = getattr(backend, "super_chunk_child_backend", None)
    return backend if child_fn is None else child_fn(index)


def super_chunk_band_axis(result: torch.Tensor, rows: int) -> int:
    """Which axis of this band's result the plan cut.

    The rows say it: the axis whose length is the band's row count. Where a square band
    makes several axes fit, the step's own convention decides -- a leading length-1 axis is
    the batch, so its tokens sit on dim 1.
    """
    fits = [axis for axis, size in enumerate(result.shape) if int(size) == int(rows)]
    if not fits:
        raise ValueError(
            f"BUG: a band of {rows} rows returned {tuple(result.shape)}; no axis carries "
            "the rows the plan cut."
        )
    axis = token_axis(result.shape)
    return axis if axis in fits else fits[0]


def super_chunk_output_like(
    result: torch.Tensor, total: int, *, rows: int
) -> torch.Tensor:
    """One whole-forward result the bands write into, sized from the first band's geometry."""
    sizes = list(result.shape)
    sizes[super_chunk_band_axis(result, rows)] = int(total)
    return torch.empty(sizes, dtype=result.dtype, device=result.device)


def super_chunk_write_band(
    out: torch.Tensor, result: torch.Tensor, lo: int, *, rows: int
) -> None:
    """Place one band's result in the whole-forward result. Pure copy."""
    out.narrow(super_chunk_band_axis(result, rows), int(lo), int(rows)).copy_(result)


def super_chunk_collect(plan, run: Callable):
    """Run ``run(band)`` over the plan's bands and return ONE whole-forward result.

    The bands' own ranges say where each result goes, so nothing here derives a width from a
    loop count. Collecting the bands in a list and torch.cat-ing them costs the whole forward
    width twice at once, which is the width the step exists to keep off the card.
    """
    bands = plan if isinstance(plan, SuperChunkPlan) else SuperChunkPlan(plan)
    if not bands:
        raise ValueError("BUG: an empty super-chunk plan runs no rows at all")
    total = bands[-1].hi
    if not bands.tiles(total):
        raise ValueError(
            f"BUG: super-chunk bands must tile [0, {total}) with no gap or "
            "overlap, got " + " ".join(f"[{b.lo},{b.hi})" for b in bands)
        )
    if len(bands) == 1:
        return run(bands[0])
    out = None
    axis = None
    for band in bands:
        result = run(band)
        here = super_chunk_band_axis(result, band.rows)
        if out is None:
            axis = here
            out = super_chunk_output_like(result, total, rows=band.rows)
        elif here != axis:
            raise ValueError(
                f"BUG: the band at row {band.lo} puts its rows on axis {here}, the first "
                f"band put them on axis {axis}: {tuple(result.shape)}"
            )
        out.narrow(axis, band.lo, band.rows).copy_(result)
    return out


def _delegate_to_primary(name: str):
    attr = getattr(AttentionBackend, name, None)
    if callable(attr):

        def method(self, *args, **kwargs):
            return getattr(self.primary, name)(*args, **kwargs)

        method.__name__ = name
        return method

    def getter(self):
        return getattr(self.primary, name)

    def setter(self, value):
        setattr(self.primary, name, value)

    return property(getter, setter)


# Forward every base-class member the wrapper does not deliberately override.
# __getattr__ cannot do this: a name defined on AttentionBackend (including the
# "raise NotImplementedError" stubs such as get_cuda_graph_seq_len_fill_value,
# and the None-defaulted attributes such as forward_metadata / attn_backend_list)
# is found by normal attribute lookup, so the wrapper would silently serve the
# base instead of the primary.
for _name in dir(AttentionBackend):
    if _name.startswith("_") or _name in vars(SuperChunkAttnBackend):
        continue
    setattr(SuperChunkAttnBackend, _name, _delegate_to_primary(_name))
del _name

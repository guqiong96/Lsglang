"""The streams one forward carries at its whole width, and the bytes they promise.

A super-chunk step loops a layer at the inner width, so the per-token bytes a step can need at
its full width are exactly the streams named here: the ones a component hands over and the ones
it allocates inside itself. The KV budget cannot come from the observed warmup peak, because a
warmup step carries fewer rows than the scheduler is allowed to admit; it comes from this list.

    step_stream_peak_bytes() == sum(step_stream_terms())
    step_stream_terms()      == bytes per token row x the rows one forward may have

The rows come from ``get_forward_token_width``, the same leaf the forward reads its width from,
so a step never prices itself with a width nothing runs at.
"""

from __future__ import annotations

import logging
import weakref
from typing import Optional

import torch

logger = logging.getLogger(__name__)

GIB = 1 << 30

# Streams the CURRENT step may hold at full width: weak so a census entry cannot keep a step's
# rows alive, replaced per declaration because excusing a stream that outlived its step hides a leak.
_HELD_REFS: list = []
_HELD_COSTS: list = []

# name -> bytes per token row, for a stream a component allocates inside its own call and so can
# never be named from declare_step_streams. One entry per NAME: one step runs it once per layer.
_COSTS: dict = {}

# name -> bytes, for a stream whose size a component caps by bytes; see declare_step_stream_cap.
_CAPS: dict = {}

# site -> the widest row count that site has seen the step's rows arrive at.
_SEEN_ROWS: dict = {}

# CUDA-looking heap objects the census could not get an address for, by type name.
_STAND_INS: dict = {}

# A step can only price itself from inside a forward, so the boot audit waits for a forward that
# promised something; the attempts are capped so a boot that carries nothing says so and moves on.
_MAX_ATTEMPTS = 16
_ATTEMPTS = [0]
_AUDITED = [False]

# The boot audit prices the promise at the full width but scans while warmup still runs narrow, so
# a block only a whole-width forward makes was a band when that table was printed.
_CENSUSED = [False]

# Rows of the step whose metadata was built last, when that step is a whole one: a banded step
# hands its layers child batches, so only the metadata sees the width the scan is looking for.
_ARMED = [0]

# How deep a value is opened for the tensors it carries: pool, its buffer list, the tensor.
_STREAM_DEPTH = 3

# The room one step gets, in bytes, read once by the audit that priced the promise. A component
# sizing itself against the room asks here; 0 means no step has been priced yet.
_STEP_ROOM = [0]


def step_stream_room_bytes() -> int:
    """The room one step gets, or 0 while nothing has priced a step in this process."""
    return _STEP_ROOM[0]


def room_left_after(*names) -> int:
    """What the room leaves a component once every OTHER promise is paid.

    One expression for the whole engine: a component that caps itself by bytes subtracts the
    terms it does not own from the room, so two components never divide the room by hand. 0
    before the audit means no step has been priced: a component keeps its own default rather
    than pricing rows no server has published.
    """
    if not _STEP_ROOM[0]:
        return 0
    owned = set(names)
    others = sum(
        value for name, value in step_stream_terms() if name not in owned
    )
    return max(0, _STEP_ROOM[0] - others)


def reset_step_streams() -> None:
    """Forget every declaration; the tests that need a clean engine ask for it."""
    _STEP_ROOM[0] = 0
    _HELD_REFS.clear()
    _HELD_COSTS.clear()
    _COSTS.clear()
    _CAPS.clear()
    _SEEN_ROWS.clear()
    _STAND_INS.clear()
    _ATTEMPTS[0] = 0
    _AUDITED[0] = False
    _CENSUSED[0] = False
    _ARMED[0] = 0


def step_rows() -> int:
    """The token width one forward is allowed to have: read from the forward's own leaf."""
    from sglang.srt.runtime_context import get_schedule
    from sglang.srt.utils.lk_moe_env import get_forward_token_width

    return int(get_forward_token_width(get_schedule().chunked_prefill_size))


def published_step_rows() -> Optional[int]:
    """`step_rows()`, or None where no server published a schedule and no step runs."""
    try:
        return step_rows()
    except ValueError:
        return None


def bytes_per_row(stream) -> int:
    """What one token row of this stream costs, or 0 when it has no rows of its own.

    Only a tensor that owns the storage it names has a cost per row: a view into a wider buffer
    does not grow when its rows grow, and pricing it again is a second derivation of bytes
    nothing allocates.
    """
    storage = stream.untyped_storage()
    if storage.nbytes() != stream.numel() * stream.element_size():
        return 0
    rows = int(stream.shape[token_axis(stream.shape)])
    return storage.nbytes() // rows if rows > 0 else 0


def declare_step_streams(*values) -> None:
    """Say which streams THIS step may hold at its full width: the one place that says it."""
    refs, costs = [], []
    for value in values:
        for stream in stream_tensors(value):
            if stream.device.type != "cuda" or stream.dim() < 2:
                continue
            per_row = bytes_per_row(stream)
            if per_row == 0:
                continue
            refs.append(weakref.ref(stream))
            costs.append(
                (per_row, "x".join(str(int(d)) for d in stream.shape)
                 + f" {stream.dtype}")
            )
    _HELD_REFS[:] = refs
    _HELD_COSTS[:] = costs


def declare_step_stream_bytes(name: str, per_row_bytes: int) -> None:
    """Add a whole-step stream a component allocates inside itself, priced by its geometry."""
    if int(per_row_bytes) <= 0:
        raise ValueError(
            f"BUG: step stream {name!r} declared {per_row_bytes} bytes per row; a stream "
            "that costs nothing has no business in the promise."
        )
    _COSTS[name] = int(per_row_bytes)


def declare_step_stream_cap(name: str, cap_bytes: int) -> None:
    """Add a stream a component caps BY BYTES, quoting the cap the code enforces.

    A stream whose rows and columns both move is not priced by a width times a row cost; where
    the component already folds its budget into a chunk size, the budget is the term. One entry
    per NAME, as for a per-row stream: the cap belongs to the step, not to a layer. A later,
    narrower cap cannot lower the entry -- a draft's indexer capping below the target's would
    otherwise delete the term the promise is made of.
    """
    if int(cap_bytes) <= 0:
        raise ValueError(
            f"BUG: step stream {name!r} declared a cap of {cap_bytes} bytes."
        )
    _CAPS[name] = max(_CAPS.get(name, 0), int(cap_bytes))


def token_axis(shape) -> int:
    """The convention alone: a leading length-1 axis is the batch, so the tokens sit on dim 1.

    A census that asked ``shape[0]`` instead would read a pre-packed table's batch axis as its
    rows and never see the tokens the table carries.
    """
    return 1 if len(shape) > 1 and int(shape[0]) == 1 else 0


def _may_touch(value) -> bool:
    """Whether a heap object may be asked anything at all.

    A finished request leaves a dead weakref.proxy on the heap (req.py keeps one per request) and
    a gc walk reaches it; even isinstance() reads its __class__ and that raises ReferenceError.
    """
    return not isinstance(value, weakref.ProxyTypes)


def _device_bytes(obj) -> Optional[tuple]:
    """(address, storage address, bytes) for a tensor naming real device bytes, else None.

    A tracer's stand-in answers is_cuda and a shape while its address is 0 or raises; asking is
    the only test that covers every one of them, and the census reports the ones it skipped.
    """
    try:
        storage = obj.untyped_storage()
        address = obj.data_ptr()
    except RuntimeError:
        return None
    if address == 0:
        return None
    return address, storage.data_ptr(), storage.nbytes()


def stream_tensors(value, _depth: int = 0) -> list:
    """The tensors a value carries: one, a container of them, or an object holding them as members.

    The census has to see one set of tensors either way, or a pool it cannot open is filed as a
    block no term names -- and a cover list that misses a pool accuses the step of the pool's own
    bytes.
    """
    if value is None or _depth > _STREAM_DEPTH or not _may_touch(value):
        return []
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple, dict)):
        # A module keeps its tensors inside _buffers/_parameters dicts, so a dict is a container
        # here too, not a value to open as an object.
        held = value.values() if isinstance(value, dict) else value
        return [item for nested in held for item in stream_tensors(nested, _depth + 1)]
    members = getattr(value, "__dict__", None)
    if isinstance(members, dict):
        return [
            item for held in members.values() for item in stream_tensors(held, _depth + 1)
        ]
    return []


def step_stream_tensors() -> tuple:
    """The declared streams still alive: a step that ended excuses nothing."""
    return tuple(ref() for ref in _HELD_REFS if ref() is not None)


def step_stream_terms() -> tuple[tuple[str, int], ...]:
    """The whole-step streams as named bytes -- the one list the promise is made of."""
    rows = step_rows()
    held = [(f"held:{label}", per_row * rows) for per_row, label in _HELD_COSTS]
    named = [(name, per_row * rows) for name, per_row in sorted(_COSTS.items())]
    capped = [(name, size) for name, size in sorted(_CAPS.items())]
    return tuple(held) + tuple(named) + tuple(capped)


def step_stream_peak_bytes() -> int:
    """The promise as one number: the list below summed, and nothing else adds to it."""
    return sum(value for _, value in step_stream_terms())


def report_site_width(site: str, rows: int, rounds: int = 1) -> None:
    """Say at one site whether the step's rows arrived or stopped at a slice.

    A component that walks the step in rounds is not tiled by the plan, so the verdict printed
    for the layers does not describe it; a component that is never walked has a width too. Either
    way the footprint the boot measured was not taken with rows this wide.
    """
    rows = int(rows)
    seen = _SEEN_ROWS.get(site)
    if seen is not None and rows <= seen[0]:
        return
    _SEEN_ROWS[site] = (rows, int(rounds))
    width = published_step_rows()
    verdict = "no step"
    if width is not None:
        verdict = "tiled" if rows <= width else "WIDER THAN ONE FORWARD"
    logger.info(
        "[step-streams] site=%s rows=%d forward_width=%s rounds=%d -> %s",
        site,
        rows,
        width,
        int(rounds),
        verdict,
    )


def census_over_inner(inner: int, promise_bytes: Optional[int], cover=()) -> tuple:
    """What is live that the plan did not ask for: by rows, and by bytes.

    Two verdicts, one scan, and neither borrows the other's count. ``groups`` files the blocks
    carrying more than ``inner`` rows as ``(count, footprint)`` -- the tiling question, ranked by
    what they cost. ``bigs`` files the blocks costing more than ``promise_bytes`` -- the budget
    question a row test cannot see, because a table of
    rows/64 entries is geometric in bytes and can OOM a step whose every row count is legal.
    Where no promise was recorded no byte verdict is made: an unquoted promise must not read as
    a step that fits.

    A block is filed as ``own`` or ``shared`` against the covered streams BY STORAGE, not by
    address: a band's slice of a whole-step stream starts at its own pointer while naming the
    same bytes, and reading that as a fresh wide allocation is how a correct stage gets accused
    of skipping a loop. Nothing is allocated here on purpose, and the scan itself is excluded
    from the holders, so the census never reports its own walk as a leak.
    """
    import gc

    import torch

    live = [t for item in cover for t in stream_tensors(item)]
    live += step_stream_tensors()
    cover_ptrs = {t.data_ptr() for t in live}
    cover_storages = {t.untyped_storage().data_ptr() for t in live}
    scanned = gc.get_objects()
    groups: dict = {}
    holders: dict = {}
    bigs: dict = {}
    # Naming a holder costs a referrer walk of its own, so only the blocks a report can show get
    # named; every block is still counted.
    to_label = 6
    import warnings

    # A heap walk touches deprecated module aliases, and their warning is not this report's.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for obj in scanned:
            if obj is scanned or not _may_touch(obj) or not isinstance(obj, torch.Tensor):
                continue
            if not obj.is_cuda or obj.dim() < 2 or obj.element_size() < 2:
                continue
            addressed = _device_bytes(obj)
            if addressed is None:
                name = type(obj).__name__
                _STAND_INS[name] = _STAND_INS.get(name, 0) + 1
                continue
            address, storage_ptr, block_bytes = addressed
            if address in cover_ptrs:
                continue
            shape = tuple(int(d) for d in obj.shape)
            kind = "shared" if storage_ptr in cover_storages else "own"
            key = (shape, str(obj.dtype), kind)
            if int(shape[token_axis(shape)]) > int(inner):
                # The block's own footprint: a band names fewer bytes than the stream it is cut
                # from, and the census says which of the two it filed.
                count, footprint = groups.get(key, (0, int(obj.numel()) * obj.element_size()))
                groups[key] = (count + 1, footprint)
                if kind == "own" and to_label > 0:
                    to_label -= 1
                    label = _block_holders(obj, scanned)
                    named = holders.setdefault(key, [])
                    if label not in named:
                        named.append(label)
            if kind == "own" and promise_bytes and block_bytes > int(promise_bytes):
                bigs[key] = bigs.get(key, 0) + 1
    return groups, holders, bigs


def _block_holders(obj, scanned) -> str:
    """Where this block is held from, or ``unheld``: blame a name, never a guess."""
    import gc

    names = set()
    for ref in gc.get_referrers(obj):
        if ref is scanned or ref is locals():
            continue
        members = getattr(ref, "__dict__", None)
        if type(members) is dict and any(v is obj for v in members.values()):
            names.update(
                f"{type(ref).__name__}.{k}" for k, v in members.items() if v is obj
            )
        elif type(ref) is dict:
            names.update(f"dict.{k}" for k, v in ref.items() if v is obj)
        elif isinstance(ref, list) and any(v is obj for v in ref):
            # A capture list holds its tensors by position, and the list's own type
            # is the name that says which stage accumulates them.
            names.add(f"{type(ref).__name__}[]")
        if len(names) >= 4:
            break
    ordered = sorted(names, key=lambda name: ("." not in name, name))
    return "|".join(ordered[:4]) or "unheld"


def report(inner: int, promise_bytes: Optional[int], cover=()) -> list[str]:
    """The census as log lines: what a step holds that the plan did not ask for."""
    terms = step_stream_terms()
    lines = [
        "[step-streams] inner=%d forward_width=%d declared=%.2f GiB in %d term(s): %s"
        % (
            int(inner),
            step_rows(),
            sum(v for _, v in terms) / GIB,
            len(terms),
            ", ".join(f"{name}={value / GIB:.2f}" for name, value in terms) or "none",
        )
    ]
    groups, holders, bigs = census_over_inner(inner, promise_bytes, cover)
    lines.append(
        "[step-streams] blocks with more than %d rows: %d shape(s), ranked by bytes"
        % (int(inner), len(groups))
    )
    ranked = sorted(groups.items(), key=lambda kv: -kv[1][0] * kv[1][1])
    for key, (count, footprint) in ranked[:8]:
        shape, dtype, kind = key
        lines.append(
            "[step-streams]   %s %.2f GiB %s %s x%d%s"
            % (
                kind,
                count * footprint / GIB,
                "x".join(str(d) for d in shape),
                dtype,
                count,
                f"  <- {holders[key][0]}" if holders.get(key) else "",
            )
        )
    if promise_bytes is None:
        lines.append("[step-streams] no promise recorded: no byte verdict made")
    else:
        lines.append(
            "[step-streams] own blocks larger than the %.2f GiB of room a step gets: %d "
            "shape(s), of %d pool(s) excused here"
            % (promise_bytes / GIB, len(bigs), len(cover))
        )
        for key, count in sorted(
            bigs.items(), key=lambda kv: -max(int(d) for d in kv[0][0])
        )[:8]:
            shape, dtype, kind = key
            lines.append(
                "[step-streams]   %s %s %s x%d" % (kind, "x".join(str(d) for d in shape),
                                                   dtype, count)
            )
    if _STAND_INS:
        lines.append(
            "[step-streams] objects that look like CUDA tensors but name no bytes, skipped: %s"
            % ", ".join(f"{name} x{n}" for name, n in sorted(_STAND_INS.items()))
        )
    for site, (rows, rounds) in sorted(_SEEN_ROWS.items()):
        lines.append(
            "[step-streams]   site=%s rows=%d rounds=%d" % (site, rows, rounds)
        )
    return lines


def census_arm(rows: int) -> None:
    """Record the rows of the step whose metadata was just built; the scan happens inside it.

    A banded step hands its layers child views, so a layer alone would read one band as the step's
    width. Only the wrapper's metadata sees the whole step's rows.
    """
    _ARMED[0] = int(rows)


def census_full_width_step(inner: int, rows: int, where: str) -> bool:
    """Scan the first whole-width step, once. True when this call is the one that scanned.

    The boot audit's scan runs on the FIRST forward that promised something, and warmup starts
    narrow, so this is the one scan of the widths the scheduler is actually allowed to admit. Only
    the row verdict is made: at a layer boundary the pools are not in the cover, and a pool the
    cover misses reads as a block large enough to OOM the step.
    """
    if _CENSUSED[0] or torch.cuda.is_current_stream_capturing():
        return False
    width = published_step_rows()
    if width is None or max(int(_ARMED[0]), int(rows)) < int(width):
        return False
    _CENSUSED[0] = True
    logger.info(
        "[step-streams] census at a whole-width forward: site=%s rows=%d armed=%d inner=%d",
        where,
        int(rows),
        int(_ARMED[0]),
        int(inner),
    )
    for line in report(int(inner), None):
        logger.info("%s", line)
    return True


def audit_boot(room_bytes: int, inner: int, cover=()) -> None:
    """Price what a step promises against what the boot leaves it, and say so.

    The declared peak is the only number here that can raise: it is complete by construction,
    while the census's byte verdict depends on a cover list that names every pool, and a pool it
    misses would read as a block large enough to OOM the step. So the census reports and the
    promise asserts.
    """
    peak = step_stream_peak_bytes()
    _STEP_ROOM[0] = int(room_bytes)
    if peak > int(room_bytes):
        raise ValueError(
            f"BUG: a step promises {peak / GIB:.2f} GiB of whole-width streams but the boot "
            f"leaves {room_bytes / GIB:.2f} GiB outside the pools. Terms: "
            + ", ".join(f"{name}={value / GIB:.2f}" for name, value in step_stream_terms())
        )
    if int(inner) <= 0:
        logger.info(
            "[step-streams] no super-chunk in this engine: promised %.2f GiB against %.2f GiB "
            "of room, no census",
            peak / GIB,
            room_bytes / GIB,
        )
        return
    for line in report(inner, int(room_bytes), cover):
        logger.info("%s", line)


def audit_after_forward(room_bytes: int, inner: int, cover=()) -> bool:
    """Audit at the first forward that promised something; True once the audit is made.

    A boot whose forwards carry no whole-step stream has to say so and move on, or the check
    would wait forever for a promise that never comes. Any argument may be a callable: a boot
    that never promises is never asked for the room, the chunk width or the pools it covered.
    """
    if _AUDITED[0]:
        return True
    _ATTEMPTS[0] += 1
    peak = step_stream_peak_bytes()
    # A site reporting its rows is the proof that a forward has carried streams and said so;
    # promising only what a constructor knew would leave the forward's own streams unpriced.
    if (peak == 0 or not _SEEN_ROWS) and _ATTEMPTS[0] < _MAX_ATTEMPTS:
        return False
    _AUDITED[0] = True
    if peak == 0:
        logger.info(
            "[step-streams] no forward promised a whole-width stream in %d steps: this boot's "
            "room is priced by nothing but the pools",
            _MAX_ATTEMPTS,
        )
        return True
    audit_boot(
        room_bytes() if callable(room_bytes) else room_bytes,
        inner() if callable(inner) else inner,
        cover() if callable(cover) else cover,
    )
    return True


__all__ = [
    "audit_after_forward",
    "audit_boot",
    "bytes_per_row",
    "census_arm",
    "census_full_width_step",
    "census_over_inner",
    "declare_step_stream_bytes",
    "declare_step_stream_cap",
    "declare_step_streams",
    "report",
    "report_site_width",
    "published_step_rows",
    "reset_step_streams",
    "room_left_after",
    "step_stream_room_bytes",
    "step_rows",
    "step_stream_peak_bytes",
    "step_stream_terms",
    "step_stream_tensors",
    "stream_tensors",
    "token_axis",
]

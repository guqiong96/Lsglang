"""The boot's VRAM account: one home for the static-budget expression, one line per term.

The static-budget arithmetic lives here, because the same expression written out in a second
file drifts the first time someone adds a term to the first.

Every term is MEASURED by its own family and only the residual is solved for, which is what
makes these two sums worth asserting:

    resident == weights + preloaded + lk_arena + undeclared
    budget   == spent  + unaccounted

Each side comes from a different measurement: the left ones are the card's free-memory deltas,
the right ones come from the allocator's counters and from the library that allocated it.

A term derived by subtraction hides whatever the account forgot to name; a named residual
cannot. The line also lets a boot answer sizing questions offline: ``lk_arena`` and
``kv_cell_bytes`` turn a cache-slot change into a KV-token change without booting twice.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

GIB = 1 << 30

# Bytes no term names, above which the account has to say what it is; rounding sits below.
_UNACCOUNTED_WARN_GIB = 0.5

# The card lost this much while loading and nothing in the decomposition explains it.
_UNDECLARED_WARN_GIB = 0.5


def runtime_slack_gb(pre_model_load_gb: float, mem_fraction_static: float) -> float:
    """What the runtime keeps for itself: the non-static part of the boot reading.

    The one home for this arithmetic. The fraction is an argument, not something read here,
    so each caller says which published copy it trusts (the schedule's, or the runner's)
    while nobody gets to write ``1 - frac`` a second time.
    """
    return pre_model_load_gb * (1.0 - mem_fraction_static)


def static_budget_gb(pre_model_load_gb: float, mem_fraction_static: float) -> float:
    """What ``--mem-fraction-static`` pays for: resident + reservations + the KV budget."""
    return pre_model_load_gb * mem_fraction_static


def kv_budget_gb(
    *,
    free_now_gb: float,
    slack_gb: float,
    mm_gb: float = 0.0,
    lk_reserved_gb: float = 0.0,
    dflash_ring_gb: float = 0.0,
) -> float:
    """The KV budget, in the one way this fork computes it.

    ``slack_gb`` is an argument because a caller may have had to keep more for the runtime
    than the fraction implies (``BootTerms.slack_gb`` says by how much); the arithmetic that
    derives it from a fraction stays in runtime_slack_gb.

    ``lk_arena`` is deliberately NOT a parameter: the expert region is cudaMalloc'ed in the
    layer constructors before the reading that becomes ``free_now_gb``, so it is already
    absent from it. Subtracting it again is the double charge this signature refuses to
    express -- and the reason ``undeclared`` is where the region shows up instead.
    """
    return free_now_gb - slack_gb - mm_gb - lk_reserved_gb - dflash_ring_gb


def record_lk_arena_gb() -> None:
    """Book the expert region's resident bytes in the account, and say so once.

    Normally no KV reservation comes with them: the region is allocated in the layer
    constructors, so it is already gone from the free-memory reading. A region that grew is
    still visible here, as a term of ``resident``, instead of only in the KV number it
    pushed down.
    """
    from sglang.srt.utils.common import is_lk_moe_feature_enabled

    if not is_lk_moe_feature_enabled():
        return
    reported_gb = -1.0
    try:
        import lk_moe

        report = getattr(lk_moe, "get_device_mem_usage", None)
        if report is not None:
            reported_gb = float(report()) / GIB
    except Exception:
        reported_gb = -1.0
    if reported_gb > 0.0:
        logger.info(
            "lk_moe static device arena: %.2f GB already resident (allocated in MOE "
            "ctors, excluded from free memory); no additional KV reservation.",
            reported_gb,
        )
        record(lk_arena_gb=reported_gb)


@dataclass
class BootTerms:
    """One engine start's account, each field filled by whoever measures it."""

    pre_model_load_gb: float = 0.0
    free_at_budget_gb: float = 0.0
    # Recorded with the budget it priced: the fraction this boot actually ran with.
    mem_fraction_static: Optional[float] = None
    weights_gb: Optional[float] = None
    # How many loading windows fed weights_gb. More than one means the figure is a sum, which
    # is what a spec-decode boot has: the target and the draft load in separate windows.
    weight_loads: int = 0
    # Weights a preload daemon was already holding when the baseline was sampled: the card
    # lost them, but no loading window in this process covers them.
    preloaded_gb: float = 0.0
    lk_arena_gb: float = 0.0
    mm_reserved_gb: float = 0.0
    dflash_ring_gb: float = 0.0
    budget_gb: float = 0.0
    # A reservation the region allocator asks to take off the budget ON TOP of the bytes it
    # already lost from free memory. Zero unless someone reserves before allocating.
    lk_reserved_gb: float = 0.0
    # Only when a caller had to keep MORE for the runtime than frac implies; the printed
    # line says by how much, because that is the one way the budget stops being frac's.
    slack_gb: Optional[float] = None
    free_after_pools_gb: Optional[float] = None
    pool_bytes: Optional[int] = None
    # The sizer's divisor: a KV token's marginal cost, which the average hides whenever a
    # fixed overhead came off the budget first.
    kv_cell_bytes: Optional[int] = None
    max_total_num_tokens: Optional[int] = None
    # Carved out of the KV budget for the Mamba state pool: a pool the window allocates, so
    # it is added when the spend is checked rather than compared with it.
    mamba_charge_gb: float = 0.0
    reason: Optional[str] = None

    # ---- measured, never solved for ----

    def resident_gb(self) -> float:
        """What the card lost between the baseline reading and the budget reading."""
        return self.pre_model_load_gb - self.free_at_budget_gb

    def named_resident_gb(self) -> Optional[float]:
        """What the terms that name ``resident`` add to, or None until they exist."""
        if self.weights_gb is None:
            return None
        return self.weights_gb + self.preloaded_gb + self.lk_arena_gb

    def undeclared_gb(self) -> Optional[float]:
        """``resident`` minus the terms that name it. The account's one allowed unknown."""
        named = self.named_resident_gb()
        return None if named is None else self.resident_gb() - named

    def spent_gb(self) -> Optional[float]:
        """What the card lost while the pools were allocated."""
        if self.free_after_pools_gb is None:
            return None
        return self.free_at_budget_gb - self.free_after_pools_gb

    def pool_charge_gb(self) -> float:
        """What the budget gave up to pools that are then allocated inside the pool window.

        These are added when the spend is checked, never compared with it: the mamba carve and
        the draft ring are bytes the account took out of the KV budget and the very same window
        then hands to a pool, so treating them as spent-by-someone-else reports a boot that
        over-spent when it did not.
        """
        return self.mamba_charge_gb + self.dflash_ring_gb

    def spendable_gb(self) -> float:
        """Everything the pool window is allowed to take: the KV budget plus those carve-outs."""
        return self.budget_gb + self.pool_charge_gb()

    def unaccounted_gb(self) -> Optional[float]:
        spent = self.spent_gb()
        if spent is None:
            return None
        return self.spendable_gb() - spent

    def bytes_per_token(self) -> Optional[float]:
        """The AVERAGE byte cost of a KV token: what the pool holds over what holds it. Use
        ``marginal_bytes_per_token`` to price one more token."""
        tokens = self.max_total_num_tokens
        if not tokens:
            return None
        if self.pool_bytes:
            return self.pool_bytes / tokens
        spent = self.spent_gb()
        return spent * GIB / tokens if spent is not None else None

    def marginal_bytes_per_token(self) -> Optional[float]:
        """What one more KV token costs -- the sizer's own divisor. It equals the average
        only when nothing fixed came off the budget first, so a slot-to-token exchange priced
        off the average is wrong by exactly that overhead."""
        if self.kv_cell_bytes:
            return float(self.kv_cell_bytes)
        return self.bytes_per_token()

    def static_gb(self) -> Optional[float]:
        """frac x the boot reading, or None before the budget site recorded the fraction."""
        if self.mem_fraction_static is None:
            return None
        return static_budget_gb(self.pre_model_load_gb, self.mem_fraction_static)

    def slack_implied_gb(self) -> Optional[float]:
        if self.mem_fraction_static is None:
            return None
        return runtime_slack_gb(self.pre_model_load_gb, self.mem_fraction_static)

    def slack_effective_gb(self) -> Optional[float]:
        if self.slack_gb is not None:
            return self.slack_gb
        return self.slack_implied_gb()

    def slack_floor_gb(self) -> Optional[float]:
        """How much more than ``frac`` implies the runtime is keeping for itself."""
        implied = self.slack_implied_gb()
        effective = self.slack_effective_gb()
        if implied is None or effective is None:
            return None
        return effective - implied

    def identity_gaps(self) -> dict:
        """The three sums this account claims, as GiB of disagreement.

        A test parses the printed line and re-checks these; each side of each one comes
        from a different measurement, which is the only reason they carry information.
        """
        gaps = {
            "resident_minus_terms": None,
            "spendable_minus_spent": self.unaccounted_gb(),
            "static_minus_spending": None,
        }
        undeclared = self.undeclared_gb()
        if undeclared is not None:
            # What the card lost less what the terms that name it add to: zero unless a
            # family disagrees about what was allocated while loading.
            gaps["resident_minus_terms"] = undeclared
        spent = self.spent_gb()
        static = self.static_gb()
        floor = self.slack_floor_gb()
        if spent is not None and static is not None and floor is not None:
            gaps["static_minus_spending"] = static - (
                self.resident_gb()
                + self.mm_reserved_gb
                + self.lk_reserved_gb
                + self.pool_charge_gb()
                + self.budget_gb
                + floor
            )
        return gaps

    # ---- line(s) ----

    def lines(self) -> list[str]:
        floor = self.slack_floor_gb()
        out = [
            f"[vram] boot: pre={self.pre_model_load_gb:.2f} "
            f"free_now={self.free_at_budget_gb:.2f} "
            f"static={_num(self.static_gb())} "
            f"slack={_num(self.slack_effective_gb())}"
            + (f" slack_floor=+{floor:.2f}" if floor and floor > 0.005 else "")
            + f" | resident={self.resident_gb():.2f} "
            f"weights={_num(self.weights_gb)} loads={self.weight_loads} "

            + (f"preloaded={self.preloaded_gb:.2f} " if self.preloaded_gb else "")
            + f"lk_arena={self.lk_arena_gb:.2f} "
            f"undeclared={_num(self.undeclared_gb())} "
            f"| mm={self.mm_reserved_gb:.2f} lk_reserved={self.lk_reserved_gb:.2f} "
            f"mamba={self.mamba_charge_gb:.2f} dflash={self.dflash_ring_gb:.2f} "
            f"budget={self.budget_gb:.2f} (GiB)"
        ]
        undeclared = self.undeclared_gb()
        if undeclared is not None and abs(undeclared) > _UNDECLARED_WARN_GIB:
            out.append(
                f"[vram] boot: {undeclared:+.2f} GiB went to memory no term names. "
                f"resident={self.resident_gb():.2f} but the terms that name it add to "
                f"{_num(self.named_resident_gb())}; this is held memory, not a KV budget"
            )
        spent = self.spent_gb()
        if spent is None:
            out.append("[vram] boot: pools not accounted yet (no post-pool reading)")
            return out
        un = self.unaccounted_gb() or 0.0
        gap = f" reason={self.reason}" if (un > _UNACCOUNTED_WARN_GIB or un < 0) else ""
        gap = gap.replace("reason=None", "reason=none given")
        out.append(
            f"[vram] boot: spent={spent:.2f} of spendable={self.spendable_gb():.2f} "
            f"unaccounted={un:+.2f}{gap} "
            f"tokens={self.max_total_num_tokens} "
            f"bytes_per_token={_num(self.bytes_per_token(), 0)} "
            f"kv_cell_bytes={_num(self.kv_cell_bytes, 0)}"
        )
        if un < 0:
            out.append(
                f"[vram] boot: BUG the pools spent {-un:.2f} GiB more than the budget "
                f"declared, so this account no longer predicts an OOM"
            )
        if self.lk_arena_gb > self.resident_gb() + 0.02:
            out.append(
                f"[vram] boot: BUG lk_arena={self.lk_arena_gb:.2f} exceeds "
                f"resident={self.resident_gb():.2f}; a region allocated while loading "
                f"cannot be larger than what the card lost while loading"
            )
        return out


def _num(value: Optional[float], digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


_TERMS: Optional[BootTerms] = None

# One warm-end line per engine start; reset() clears it with the account.
_warm_end_logged = False


def terms() -> BootTerms:
    global _TERMS
    if _TERMS is None:
        _TERMS = BootTerms()
    return _TERMS


def reset() -> None:
    """One account per engine start; a second engine or a test clears it first."""
    global _TERMS, _warm_end_logged
    _TERMS = None
    _warm_end_logged = False


def note_reason(reason: str) -> BootTerms:
    """Say why the pools spent less than they were given. The account carries one string so
    an unspent remainder is never a mystery a reader has to reproduce by hand."""
    t = terms()
    t.reason = reason if t.reason is None else f"{t.reason}; {reason}"
    return t


def record(**values) -> BootTerms:
    t = terms()
    for key, value in values.items():
        if key == "weights_gb":
            raise AttributeError(
                "weights_gb is a sum over loading windows: use add_weights_gb(). A boot "
                "that loads a target and a draft would otherwise keep only the last one"
            )
        if not hasattr(t, key):
            raise AttributeError(f"BootTerms has no field {key!r}")
        setattr(t, key, value)
    return t


def add_weights_gb(weight_bytes: int) -> BootTerms:
    """Book one loading window's bytes. Every window adds; none of them replaces."""
    t = terms()
    gb = weight_bytes / GIB
    t.weights_gb = gb if t.weights_gb is None else t.weights_gb + gb
    t.weight_loads += 1
    return t


def log_boot() -> BootTerms:
    t = terms()
    for line in t.lines():
        logger.info(line)
    return t


def record_draft_pool_end(free_after_pools_gb: float) -> bool:
    """Re-read the pool window's end when a draft worker's pool closes it.

    A spec-decode boot allocates the draft model's KV pool after the target booked this
    account, so the remainder in that line is bytes the draft worker has already spent. The
    window's end is one measured reading, so the fix is to read it again where the window
    actually ends -- not another term for the same bytes. Nothing is booked when the draft
    pass took no bytes (it can share the target's allocator): a reason string has to
    describe bytes that exist.

    False, and nothing printed, when no earlier reading exists: a draft worker that ran
    before the target's pool pass has no window to close.
    """
    earlier = terms().free_after_pools_gb
    if earlier is None:
        return False
    spent_by_draft = earlier - free_after_pools_gb
    if spent_by_draft <= 0.0:
        return False
    record(free_after_pools_gb=free_after_pools_gb)
    note_reason(
        f"the draft worker's own KV pool cost {spent_by_draft:.2f} GiB after the reading above"
    )
    log_boot()
    return True


# The room a fresh allocation can get, and the promise it is checked against, are both
# readings; rounding sits below this.
_WARM_END_ROOM_WARN_GIB = 0.25


def log_warm_end(source: str = "warmups") -> int:
    """Say how much room a deep prefill can actually get once the warmups are done.

    Measured with the instrument every other ``avail mem=`` line uses, so it is a reading
    rather than a subtraction across families: what the card gives a fresh allocation is
    its free memory plus what torch is already holding without a tensor in it, which the
    next allocation reuses instead of asking the driver. The promise it is checked against
    is the two unallocated terms of the boot line -- the runtime's fraction and whatever
    the pools were given and did not take. What a step will claim from the same room is
    printed as a claim, never as room.

    First strike after a start wins, so any number of triggers is safe; nothing is printed
    before the pools' reading exists. Reclaiming the cache would measure a different
    moment than the one being priced, so the reading passes empty_cache=False.
    """
    global _warm_end_logged
    if _warm_end_logged:
        return 0
    t = terms()
    if t.spent_gb() is None:
        return 0
    _warm_end_logged = True
    import torch

    from sglang.srt.model_executor.step_streams import step_stream_peak_bytes
    from sglang.srt.utils.device import get_available_gpu_memory

    gpu_id = torch.cuda.current_device()
    free = get_available_gpu_memory("cuda", gpu_id, empty_cache=False)
    cache = (
        int(torch.cuda.memory_reserved(gpu_id)) - int(torch.cuda.memory_allocated(gpu_id))
    ) / GIB
    slack = t.slack_effective_gb() or 0.0
    unspent = max(t.unaccounted_gb() or 0.0, 0.0)
    room, promised = free + cache, slack + unspent
    logger.info(
        "[vram] warm end (%s): free=%.2f cache=%.2f room=%.2f | promised=%.2f "
        "(slack+unspent=%.2f+%.2f) step claims=%.2f reserved=%.2f (GiB)",
        source,
        free,
        cache,
        room,
        promised,
        slack,
        unspent,
        step_stream_peak_bytes() / GIB,
        int(torch.cuda.memory_reserved(gpu_id)) / GIB,
    )
    if promised > room + _WARM_END_ROOM_WARN_GIB:
        logger.warning(
            "[vram] warm end: the boot promised %.2f GiB of unallocated room and %.2f GiB "
            "is left, so a deep prefill has that much less than this account predicts -- "
            "the warmups keep it and no term of this account names it.",
            promised,
            room,
        )
    return 1

#!/usr/bin/env python3
"""Read a boot log as a budget, then answer sizing questions without booting.

One boot calibrates everything: what the fixed terms cost and what one token of KV costs.
Every number comes from a line the engine printed -- nothing here re-derives geometry.

A log that never reported its account says so instead of pricing itself, and ``--check``
predicts each later boot from the first one so the model's error is on the screen.

usage: ``tools/kv_budget.py boot.log [--all] [--check] [--slots N] [--util X]``
    ``[--tokens N] [--max-model-len N] [--boot K]``, and more than one log may be given.
"""

from __future__ import annotations

import argparse
import re
import sys

GIB = 1 << 30

BOOT = re.compile(r"server_args=")
TERMS = (
    ("pre", re.compile(r"Load weight begin\. avail mem=([\d.]+) GB")),
    ("load_usage", re.compile(r"Load weight end\..*?mem usage=([\d.]+) GB\.")),
    ("free_after_load", re.compile(r"Load weight end\..*?avail mem=([\d.]+) GB")),
    ("arena", re.compile(r"lk_moe static device arena: ([\d.]+) GB already resident")),
    ("free_after_pools", re.compile(r"Memory pool end\. avail mem=([\d.]+) GB")),
    ("tokens", re.compile(r"max_total_num_tokens=([\d,]+)")),
    ("pool_tokens", re.compile(r"KV pool holds ([\d,]+) tokens")),
    ("frac", re.compile(r"'mem_fraction_static': ([\d.]+)")),
    ("slots", re.compile(r"'?LK_POOL_SLOTS'?[=:] ?(\d+)")),
    # The region plan is the cache domain's own declaration: rows, slots, layers and the
    # prefill floor in one line. Parsed, never recomputed.
    (
        "region",
        re.compile(
            r"\[tier\] global region plan: ([\d.]+) GiB total = max\("
            r"cache ([\d.]+) GiB \[(\d+) rows: LK_POOL_SLOTS=(\d+) x (\d+) layers\]"
            r"(?:, prefill ([\d.]+) GiB \[(\d+) map \+ (\d+) act rows\])?"
            r"\)"
        ),
    ),
    ("row_bytes", re.compile(r"row_bytes=(\d+)")),
    # A boot that died: the refusal states the ratio it needs, which prices it anyway.
    ("minimum_viable", re.compile(r"minimum viable = 1 - available/pre = ([\d.]+)")),
    # The user's own ceiling on tokens: it binds the answer to a slot change, because past it
    # freed bytes buy nothing.
    ("user_cap", re.compile(r"'max_total_tokens':\s*(\d+)")),
    # The account's own complaint about unnamed bytes. The tool echoes it rather than
    # restating the engine's threshold, which would be a second home for that number.
    ("unnamed", re.compile(
        r"\[vram\] boot: (?P<unnamed>[+-][\d.]+) GiB went to memory no term names"
    )),
    # The account line this fork prints since the ledger landed. Named groups, because a
    # field added in the middle must not quietly renumber what every accessor reads.
    (
        "vram_boot",
        re.compile(
            r"\[vram\] boot: pre=(?P<pre>[\d.]+) free_now=(?P<free_now>[\d.]+) "
            r"static=(?P<static>[\d.]+) slack=(?P<slack>[\d.]+)"
            r"(?: slack_floor=\+(?P<floor>[\d.]+))? \| resident=(?P<resident>[\d.]+) "
            r"weights=(?P<weights>n/a|-?[\d.]+)(?: loads=(?P<loads>\d+))?(?: preloaded=(?P<preloaded>[\d.]+))? "
            r"lk_arena=(?P<lk_arena>[\d.]+) undeclared=(?P<undeclared>n/a|-?[\d.]+) "
            r"\| mm=(?P<mm>[\d.]+) lk_reserved=(?P<lk_reserved>[\d.]+)"
            r"(?: mamba=(?P<mamba>[\d.]+))? dflash=(?P<dflash>[\d.]+) "
            r"budget=(?P<budget>[\d.]+) \(GiB\)"
        ),
    ),
    (
        "vram_spend",
        re.compile(
            r"\[vram\] boot: spent=(?P<spent>[\d.]+) of spendable=(?P<spendable>[\d.]+) "
            r"unaccounted=(?P<unaccounted>[+-]?[\d.]+)(?: (?P<reason>reason=.*?))? "
            r"tokens=(?P<tokens>[\d,]+) bytes_per_token=(?P<bpt>n/a|-?[\d.]+) "
            r"kv_cell_bytes=(?P<cell>n/a|-?[\d.]+)"
        ),
    ),
)


class Boot:
    """One engine start, priced from the lines it printed."""

    def __init__(self, index: int, text: str):
        self.index = index
        self.caveats: list[str] = []
        self.found: dict[str, object] = {}
        for name, pattern in TERMS:
            hit = pattern.search(text)
            if not hit:
                continue
            groups = hit.groups()
            self.found[name] = hit.groupdict() or (
                groups[0] if len(groups) == 1 else groups
            )
        stamp = re.search(r"\[([\d-]{10} [\d:]{8})", text)
        self.stamp = stamp.group(1) if stamp else "time unknown"
        for marker, term in (("[vram] boot: pre=", "vram_boot"),
                             ("[vram] boot: spent=", "vram_spend")):
            if marker in text and term not in self.found:
                self._note(
                    f"an account line this version cannot read was printed: {term} falls "
                    "back to other lines, so its numbers are proxies"
                )

    def number(self, name: str, default=None):
        raw = self.found.get(name, default)
        return default if raw is None else float(str(raw).replace(",", ""))

    def missing_to_price(self) -> list[str]:
        missing = []
        if self.number("pre") is None:
            missing.append("'Load weight begin. avail mem='")
        if self.number("tokens") is None:
            missing.append("'max_total_num_tokens='")
        if self.number("frac") is None:
            missing.append("'mem_fraction_static' in server_args")
        if self.number("free_after_load") is None and self.found.get("vram_boot") is None:
            missing.append("'Load weight end. ... avail mem=' or a '[vram] boot' line")
        return missing

    def resident_gb(self) -> float:
        """What loading cost the card: the load window, or the account's own term."""
        boot = self.found.get("vram_boot")
        if boot is not None:
            return float(boot["resident"])
        return self.number("load_usage", 0.0)

    def arena_gb(self) -> float:
        boot = self.found.get("vram_boot")
        if boot is not None:
            return float(boot["lk_arena"])
        return self.number("arena", 0.0)

    def fixed_gb(self) -> float:
        """Everything the budget pays for except the cache domain, CALIBRATED from the boot:
        ``frac x pre - arena - kv``. Assembling it from terms instead would silently blame
        any unaccounted byte on the cache domain, and a slot change would then be priced
        against memory that does not exist. ``accounted_fixed_gb`` is the assembled version,
        and the two disagreeing is the report's business."""
        frac = self.number("frac")
        if frac is None:
            return 0.0
        return frac * self.number("pre") - self.arena_gb() - self.kv_budget_gb()

    def accounted_fixed_gb(self) -> float:
        """The same constant rebuilt from terms, available only when the account printed."""
        boot = self.found.get("vram_boot")
        if boot is None:
            return self.resident_gb() - self.arena_gb()
        return (
            self.resident_gb()
            - self.arena_gb()
            + float(boot["mm"])
            + float(boot["lk_reserved"])
            + float(boot.get("mamba") or 0.0)
            + float(boot["dflash"])
        )

    def kv_budget_gb(self) -> float:
        """The KV byte budget the pool was SIZED from, which is what its token count came out
        of. The measured spend is a different quantity: the same window also hands bytes to
        the Mamba state pool and the draft ring, and pricing against those sells memory no KV
        token sits in. Only a log with no declaration line falls back to the measurement."""
        boot = self.found.get("vram_boot")
        if boot is not None:
            return float(boot["budget"])
        spend = self.found.get("vram_spend")
        if spend is not None:
            self._note(
                "the account's spend line is from before the declaration carried the "
                "mamba carve-out: its budget field is read as the KV budget"
            )
            return float(spend["budget"])
        free_after_load = self.number("free_after_load")
        free_after_pools = self.number("free_after_pools")
        if free_after_load is not None and free_after_pools is not None:
            return free_after_load - free_after_pools
        return self.number("budget", 0.0)

    def cache_geometry(self):
        region = self.found.get("region")
        if region is None:
            return None
        rows_per_slot = int(region[4])
        row_bytes = self.number("row_bytes")
        if row_bytes is None or rows_per_slot == 0:
            return None
        return {
            "rows_per_slot": rows_per_slot,
            "row_bytes": row_bytes,
            "prefill_gb": float(region[5]) if region[5] else 0.0,
            "slots": int(region[3]),
            "cache_gb": float(region[1]),
        }

    def arena_for_slots(self, slots: int) -> float:
        geo = self.cache_geometry()
        if geo is None:
            raise ValueError(
                "this log never printed '[tier] global region plan' with row_bytes, "
                "so slot bytes cannot be priced without recomputing geometry here"
            )
        cache_gb = slots * geo["rows_per_slot"] * geo["row_bytes"] / GIB
        return max(cache_gb, geo["prefill_gb"])

    def average_bytes_per_token(self) -> float:
        spend = self.found.get("vram_spend")
        if spend is not None and spend["bpt"] != "n/a":
            return float(spend["bpt"])
        tokens = int(str(self.found["tokens"]).replace(",", ""))
        return self.kv_budget_gb() * GIB / tokens

    def marginal_bytes_per_token(self) -> float:
        """What one more KV token costs. This is the rate a slot change trades at; the
        average spreads the sizer's fixed overhead over the tokens and would under-sell
        every slot."""
        spend = self.found.get("vram_spend")
        if spend is not None and spend["cell"] != "n/a":
            return float(spend["cell"])
        self._note(
            "no kv_cell_bytes line in this log: the sizer's divisor is unknown, so slot "
            "changes are priced at the AVERAGE rate, which under-sells them"
        )
        return self.average_bytes_per_token()

    def _note(self, caveat: str) -> None:
        if caveat not in self.caveats:
            self.caveats.append(caveat)

    def overhead_gb(self) -> float:
        """The bytes the pool window spent on no tokens (fixed state pools, shard scratch).

        Calibrated from what the pools SPENT, never from the declared budget: a
        --max-total-tokens cap shrinks the token count while the budget stays whole, and that
        remainder would otherwise masquerade as scratch and tax every priced slot with it.
        """
        spend = self.found.get("vram_spend")
        if spend is None or spend["cell"] == "n/a":
            return 0.0
        return float(spend["spent"]) - int(str(self.found["tokens"]).replace(",", "")) * (
            float(spend["cell"]) / GIB
        )

    # Kept for callers that mean the exchange rate, not the pool's average.
    bytes_per_token = marginal_bytes_per_token

    def token_cap(self) -> Optional[int]:
        """The --max-total-tokens ceiling this boot ran with, if the user set one."""
        cap = self.found.get("user_cap")
        return int(cap) if cap is not None else None

    def price(self, *, util=None, slots=None):
        """The KV byte budget and token count under a different frac and/or slot count.

        ``tokens`` is (budget − the fixed overhead inside it) over the sizer's divisor, which
        is the same equation the sizer solved; pricing budget/cell would count its scratch
        as tokens.
        """
        frac = self.number("frac") if util is None else float(util)
        if frac is None:
            raise ValueError("no mem_fraction_static was printed")
        arena = self.arena_gb() if slots is None else self.arena_for_slots(int(slots))
        kv = frac * self.number("pre") - self.fixed_gb() - arena
        tokens = (kv - self.overhead_gb()) * GIB / self.marginal_bytes_per_token()
        cap = self.token_cap()
        if cap is not None and tokens > cap:
            self._note(
                f"--max-total-tokens {cap:,} binds first: the answer is {cap:,} tokens and "
                f"{(tokens - cap) * self.marginal_bytes_per_token() / GIB:.2f} GiB of that "
                "budget buys nothing"
            )
            tokens = float(cap)
        return kv, tokens

    def required_util(self, tokens=None, *, slots=None):
        """The frac that would hold ``tokens`` (or one ``--max-model-len`` context)."""
        need = (self.number("tokens") if tokens is None else int(tokens))
        cap = self.token_cap()
        if cap is not None and need > cap:
            self._note(
                f"--max-total-tokens {cap:,} caps this at {cap:,} tokens: no frac reaches "
                f"{need:,}"
            )
        need_gb = need * self.marginal_bytes_per_token() / GIB + self.overhead_gb()
        arena = self.arena_gb() if slots is None else self.arena_for_slots(int(slots))
        return (need_gb + self.fixed_gb() + arena) / self.number("pre")

    def report(self) -> list[str]:
        missing = self.missing_to_price()
        head = f"boot {self.index} at {self.stamp}  frac={self.number('frac')}"
        if missing:
            return [
                head,
                "  refuses to price itself: no line for " + ", ".join(missing),
                "  a log without an account line predates the boot account: nothing here can "
                "turn it on, so re-run the recipe on a build that prints it",
            ]
        out = [
            head,
            f"  pre={self.number('pre'):.2f}  resident={self.resident_gb():.2f} "
            f"(weights+region)  lk_arena={self.arena_gb():.2f}  "
            f"fixed={self.fixed_gb():.2f} GiB",
            f"  kv budget={self.kv_budget_gb():.2f} GiB = {self.number('tokens'):,.0f} tokens "
            f"at {self.average_bytes_per_token():,.0f} B/token average, "
            f"{self.marginal_bytes_per_token():,.0f} B/token marginal",
        ]
        geo = self.cache_geometry()
        if geo:
            slot_bytes = geo["rows_per_slot"] * geo["row_bytes"]
            out.append(
                f"  cache domain: {geo['slots']} slots x {geo['rows_per_slot']} rows x "
                f"{geo['row_bytes']} B = {geo['cache_gb']:.2f} GiB "
                f"({slot_bytes / (1 << 20):.1f} MiB/slot, "
                f"{geo['prefill_gb']:.2f} GiB prefill floor); "
                f"1 slot costs {slot_bytes / self.marginal_bytes_per_token():,.0f} KV tokens"
            )
        declared = self.number("pool_tokens")
        if declared is not None and int(declared) != int(self.number("tokens")):
            out.append(
                f"  MISMATCH: 'KV pool holds {declared:,.0f} tokens' but "
                f"max_total_num_tokens={self.number('tokens'):,.0f}"
            )
        boot_line = self.found.get("vram_boot")
        spend_line = self.found.get("vram_spend")
        if boot_line is not None:
            # The budget is derived from the measured resident, so this delta can only find the
            # two pre readings disagreeing -- it would blame the cache domain for a baseline.
            baseline = self.number("pre") - float(boot_line["pre"])
            complaint = self.found.get("unnamed")
            verdict = (
                " -- MISMATCH: the account itself says "
                f"{complaint['unnamed']} GiB went to memory no term names"
                if complaint is not None
                else " -- OK"
            )
            out.append(
                f"  fixed terms: accounted {self.accounted_fixed_gb():.2f} GiB, calibrated "
                f"{self.fixed_gb():.2f} ({baseline:+.2f} of that is this tool's pre reading "
                f"vs the boot's){verdict}"
            )
            unused = float(spend_line["unaccounted"]) if spend_line else 0.0
            if unused > 0.05:
                out.append(
                    f"  the budget left {unused:.2f} GiB unsused: "
                    f"{(spend_line.get('reason') or 'reason=none given').strip()}"
                )
        else:
            delta = self.fixed_gb() - self.accounted_fixed_gb()
            out.append(
                f"  fixed terms: calibrated {self.fixed_gb():.2f} vs assembled "
                f"{self.accounted_fixed_gb():.2f} GiB ({delta:+.2f})"
                + (
                    " -- OK"
                    if abs(delta) <= 0.05
                    else " -- MISMATCH: bytes no term names sit in the budget"
                )
            )
        minimum = self.found.get("minimum_viable")
        if minimum is not None:
            out.append(
                f"  this boot refused to start: frac must exceed {float(minimum):.4f}"
            )
        for caveat in self.caveats:
            out.append(f"  caveat: {caveat}")
        return out

    def answer(self, args) -> list[str]:
        out = []
        # Pricing itself discovers the ceilings, so what it learned is printed with the answer
        # rather than in the report above, which already ran.
        priced = len(self.caveats)
        for label, kwargs in (
            ("slots", {"slots": args.slots} if args.slots is not None else None),
            ("util", {"util": args.util} if args.util is not None else None),
        ):
            if kwargs is None:
                continue
            kv, tokens = self.price(**kwargs)
            given = kwargs.get("slots", self.found.get("region", (0, 0, 0, 0))[3]
                               if self.found.get("region") else "?")
            out.append(
                f"  {label}={given}: kv={kv:.2f} GiB = {tokens:,.0f} tokens "
                f"({tokens - self.number('tokens'):+,.0f} vs booted)"
            )
        if args.max_model_len is not None:
            out.append(
                f"  --max-model-len {args.max_model_len:,}: needs frac >= "
                f"{self.required_util(args.max_model_len):.3f}"
            )
        if args.tokens is not None:
            out.append(
                f"  {args.tokens:,} tokens: needs frac >= "
                f"{self.required_util(args.tokens):.3f}"
            )
        for caveat in self.caveats[priced:]:
            out.append(f"  caveat: {caveat}")
        return out


def cross_check(calibration: Boot, other: Boot) -> list[str]:
    """Predict one boot from another's calibration, and say how far off the model was.

    This is the tool's own control: a budget model that only describes the boot it read
    carries no information. Two boots that differ in the cache domain are the cheapest way
    to find out whether the model transfers.
    """
    region = other.found.get("region")
    if region is None:
        return []
    try:
        _, tokens = calibration.price(slots=int(region[3]))
    except ValueError as exc:
        return [f"  cross-check boot {other.index}: refused ({exc})"]
    actual = other.number("tokens")
    verdict = "OK" if abs(tokens - actual) <= 0.02 * actual else "MISMATCH"
    return [
        f"  cross-check boot {other.index} from boot {calibration.index}: "
        f"LK_POOL_SLOTS={region[3]} predicted {tokens:,.0f} vs printed {actual:,.0f} "
        f"({tokens / actual - 1:+.1%}) {verdict}"
    ]


def boots(text: str):
    starts = [m.start() for m in BOOT.finditer(text)] or [0]
    return [
        Boot(i + 1, text[starts[i]:starts[i + 1] if i + 1 < len(starts) else len(text)])
        for i in range(len(starts))
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+", help="one or more boot logs, in chronological order")
    ap.add_argument("--all", action="store_true", help="audit every boot in the log")
    ap.add_argument(
        "--check",
        action="store_true",
        help="predict each later boot from the first one's calibration",
    )
    ap.add_argument("--slots", type=int, help="price a different LK_POOL_SLOTS")
    ap.add_argument("--util", type=float, help="price a different mem-fraction-static")
    ap.add_argument("--tokens", type=int, help="what frac holds this many KV tokens")
    ap.add_argument("--max-model-len", type=int, dest="max_model_len")
    ap.add_argument("--boot", type=int, default=None, help="1-based boot index")
    args = ap.parse_args(argv)

    text = "".join(open(p, encoding="utf-8", errors="replace").read() for p in args.logs)
    found = boots(text)
    if args.check:
        for other in found[1:]:
            for line in cross_check(found[0], other):
                print(line)
        return 0
    chosen = [found[args.boot - 1]] if args.boot else (found if args.all else found[:1])
    rc = 0
    for boot in chosen:
        lines = boot.report()
        for line in lines:
            print(line)
        if any("refuses" in line for line in lines):
            rc = 1
            continue
        for line in boot.answer(args):
            print(line)
    if len(found) > 1 and not args.all:
        print(f"\n{len(found)} boots in these logs: pass --all, --boot N, or --check")
    return rc


if __name__ == "__main__":
    sys.exit(main())

"""The pricer must predict a boot it never read, and say so when it cannot.

A tool that only restates the log it parsed is a grep with a decimal point, so these cases
calibrate on one boot and ask about another.

The last case is the must-fail control: take away the line that declares the sizer's divisor
and the same prediction goes off by tens of percent.
"""

import importlib.util
import unittest
from types import SimpleNamespace
from pathlib import Path

TOOL = Path(__file__).resolve().parents[4] / "tools" / "kv_budget.py"
_spec = importlib.util.spec_from_file_location("kv_budget", TOOL)
kv_budget = importlib.util.module_from_spec(_spec)
assert TOOL.exists(), f"the pricer is not where this test looks: {TOOL}"
_spec.loader.exec_module(kv_budget)

PRE = 15.09
FRAC = 0.82
CELL = 11340  # B per KV token, the sizer's divisor
KVB1, TOK1 = 5.56, 281664  # measured on the 5060Ti pair at 56 slots
OVERHEAD = KVB1 - TOK1 * CELL / kv_budget.GIB


def boot(slots: int, *, with_cell=True, cap=None, reason=None, unnamed=None) -> str:
    arena = slots * 40 * 884736 / kv_budget.GIB
    kv = FRAC * PRE - (FRAC * PRE - 1.85 - KVB1) - arena
    tokens = int((kv - OVERHEAD) * kv_budget.GIB / CELL)
    if cap is not None:
        tokens = min(tokens, cap)
    args = "'model_path': '/m', 'mem_fraction_static': 0.82" + (
        f", 'max_total_tokens': {cap}" if cap is not None else ""
    )
    lines = [
        f"[00:00:00] server_args={{{args}}}",

        "[00:00:01 TP0] Memory baseline taken. mem usage=0.00 GB",
        f"[00:00:02 TP0] Load weight begin. avail mem={PRE:.2f} GB",
        f"[00:00:40 TP0] Load weight end. elapsed=38.00 s, type=M, "
        f"avail mem={PRE - 4.57 - 1.85:.2f} GB, mem usage={4.57 + 1.85:.2f} GB.",
        f"[00:00:41 TP0] lk_moe static device arena: {arena:.2f} GB already resident "
        "(allocated in MOE ctors, excluded from free memory); no additional KV reservation.",
        f"[00:00:41 TP0] [tier] global region plan: {arena:.2f} GiB total = max(cache "
        f"{arena:.2f} GiB [{slots * 40} rows: LK_POOL_SLOTS={slots} x 40 layers], "
        "prefill 1.28 GiB [512 map + 1036 act rows])",
        "[00:00:41 TP0] [tier] wave=256 act_rows=16384 map_rows=512 row_bytes=884736 "
        "(map in pool global region)",
        f"[00:00:44 TP0] Memory pool end. avail mem={PRE - 4.57 - 1.85 - kv:.2f} GB",
        f"[00:00:45 TP0] max_total_num_tokens={tokens}, chunked_prefill_size=4096, "
        "max_running_requests=2",
    ]
    if unnamed is not None:
        lines.append(
            f"[00:00:45 TP0] [vram] boot: {unnamed:+.2f} GiB went to memory no term names. "
            "resident=6.42 but the terms that name it add to 4.57"
        )
    if with_cell:
        # A binding cap makes the pools allocate less, so the synthetic spend shrinks with
        # the capped token count -- otherwise the fixture teaches that a ceiling is scratch.
        gap = f" {reason} " if reason else " "
        spent = min(kv, tokens * CELL / kv_budget.GIB + OVERHEAD)
        lines += [
            f"[00:00:45 TP0] [vram] boot: pre={PRE:.2f} free_now=8.67 static=12.37 "
            f"slack=2.72 | resident=6.42 weights=4.57 loads=1 lk_arena={arena:.2f} "
            "undeclared=0.00 | mm=0.00 lk_reserved=0.00 mamba=0.00 dflash=0.00 "
            f"budget={kv:.2f} (GiB)",
            f"[00:00:45 TP0] [vram] boot: spent={spent:.2f} of spendable={kv:.2f} "
            f"unaccounted={kv - spent:+.2f}{gap}"
            f"tokens={tokens} bytes_per_token={spent * kv_budget.GIB / tokens:.0f} "
            f"kv_cell_bytes={CELL}",
        ]
    return "\n".join(lines) + "\n"


def priced(text: str, slots: int):
    boot_obj = kv_budget.boots(text)[0]
    return boot_obj.price(slots=slots)[1]


class TestKvBudgetPricer(unittest.TestCase):
    def test_it_predicts_the_booted_point_from_its_own_lines(self):
        text = boot(56)
        self.assertAlmostEqual(priced(text, 56), 281664, delta=0.005 * 281664)

    def test_it_predicts_a_different_slot_count_it_never_saw(self):
        # Calibrate on 56 slots, price 96: the answer must land near what that boot really
        # reserved, which is the whole reason the tool exists.
        got = priced(boot(56), 96)
        self.assertGreater(got, 150000)
        self.assertLess(got, 175000)

    def test_the_two_boots_cross_check_cleanly(self):
        first, second = kv_budget.boots(boot(56) + boot(96))
        report = "\n".join(kv_budget.cross_check(first, second))
        self.assertIn("OK", report)
        self.assertNotIn("MISMATCH", report)

    def test_without_the_declared_divisor_the_prediction_is_bad_and_says_so(self):
        # Control for the case above: with no kv_cell_bytes line the same question is priced
        # at the average rate and goes off by tens of percent, and the tool has to admit it.
        text = boot(56, with_cell=False)
        bad = priced(text, 96)
        good = priced(boot(56), 96)
        self.assertGreater(bad, 1.15 * good)
        report = "\n".join(kv_budget.boots(text)[0].report())
        self.assertIn("caveat: no kv_cell_bytes line", report)

    def test_a_declaration_from_before_the_mamba_field_still_prices(self):
        # Logs are history, so the parser reads the older shape too: an optional field's
        # space belongs inside its group, or a line without it silently prices from proxies.
        modern = boot(56)
        older = modern.replace(" lk_reserved=0.00 mamba=0.00 dflash=0.00", " lk_reserved=0.00 dflash=0.00")
        self.assertNotEqual(older, modern)
        obj = kv_budget.boots(older)[0]
        self.assertIn("vram_boot", obj.found)
        self.assertAlmostEqual(
            obj.price(slots=96)[1], kv_budget.boots(modern)[0].price(slots=96)[1], delta=1.0
        )

    def test_an_unreadable_account_line_says_so_instead_of_falling_back_silently(self):
        # The failure this guards is a wrong number that looks fine: the printer changed
        # shape, the parser matched nothing, and the report priced from other lines.
        text = boot(56).replace(" of spendable=", " of poolbudget=")
        obj = kv_budget.boots(text)[0]
        self.assertNotIn("vram_spend", obj.found)
        self.assertIn("cannot read", "\n".join(obj.report()))

    def test_a_token_cap_is_not_mistaken_for_the_sizers_scratch(self):
        # Calibrating overhead against the DECLARED budget turns a binding cap's unused
        # remainder into scratch, and then taxes every priced slot with bytes that are free.
        free = kv_budget.boots(boot(56))[0]
        capped = kv_budget.boots(boot(56, cap=200000))[0]
        self.assertLess(capped.number("tokens"), free.number("tokens"))
        self.assertAlmostEqual(capped.overhead_gb(), free.overhead_gb(), delta=0.02)
        priced = capped.price(slots=96)[1]
        self.assertLess(priced, capped.number("tokens"))

    def test_a_user_token_cap_binds_before_the_byte_budget_does(self):
        # --max-total-tokens is a second ceiling. Pricing a slot change without it promises
        # tokens the boot cannot have and hides that the freed bytes buy nothing.
        uncapped = kv_budget.boots(boot(56))[0].price(slots=40)[1]
        text = boot(56, cap=200000)
        priced = kv_budget.boots(text)[0].price(slots=40)
        self.assertGreater(uncapped, 200000)
        self.assertEqual(priced[1], 200000)
        answer = "\n".join(kv_budget.boots(text)[0].answer(
            SimpleNamespace(slots=40, util=None, tokens=None, max_model_len=None)
        ))
        self.assertIn("buys nothing", answer)
        self.assertIn("200,000 tokens", answer)
        self.assertIn("+0 vs booted", answer)

    def test_an_unspent_budget_prints_the_reason_the_engine_gave(self):
        # The leftover is only useful with its cause, and the cause belongs on the account
        # line: the tool echoes what the boot recorded, it does not re-derive it.
        reason = (
            "reason=--max-total-tokens 200,000 capped the pool at 200,000 of 268,300 "
            "profiled tokens"
        )
        text = boot(56, cap=200000, reason=reason)
        report = "\n".join(kv_budget.boots(text)[0].report())
        self.assertIn("capped the pool at 200,000", report)
        self.assertIn("unsused", report)

    def test_the_accounts_own_complaint_is_the_verdict_not_a_restatement(self):
        # The engine already decides when unnamed bytes are too many. A second threshold here
        # would be a second home for that number and free to drift from it.
        text = boot(56, unnamed=1.80)
        report = "\n".join(kv_budget.boots(text)[0].report())
        self.assertIn("MISMATCH", report)
        self.assertIn("+1.80 GiB went to memory no term names", report)

    def test_a_log_without_an_account_refuses_to_price_itself(self):
        text = "[00:00:00] server_args={'model_path': '/m'}\nnothing else printed\n"
        report = "\n".join(kv_budget.boots(text)[0].report())
        self.assertIn("refuses to price itself", report)

    def test_the_region_line_is_the_only_source_of_slot_bytes(self):
        # A log with a region plan but no row_bytes cannot be priced by slots: the tool must
        # raise rather than invent a bytes-per-expert formula of its own.
        text = boot(56).replace("row_bytes=884736", "row_bytes=REDACTED")
        obj = kv_budget.boots(text)[0]
        with self.assertRaises(ValueError):
            obj.price(slots=96)


if __name__ == "__main__":
    unittest.main()

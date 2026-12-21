"""The boot's printed VRAM line is the account: parse it back and check that it adds up.

Parsing the line rather than the objects is the point -- a decomposition that agrees in memory
but prints a different number is what a human has to re-check by hand.

Every check has a must-fail control: a term is nudged and the sum has to notice. A test that
can only pass says nothing.
"""

import logging
import re
import unittest
from unittest.mock import patch

from sglang.srt.mem_cache import vram_ledger
from sglang.srt.mem_cache.vram_ledger import BootTerms

# One pattern per term, matching the engine's own line. If a field name changes in the
# printer, these stop matching and the test fails: that is the contract holding.
LINE = re.compile(
    r"\[vram\] boot: pre=(?P<pre>-?[\d.]+) free_now=(?P<free_now>-?[\d.]+) "
    r"static=(?P<static>-?[\d.]+) slack=(?P<slack>-?[\d.]+)"
    r"(?: slack_floor=\+(?P<floor>-?[\d.]+))? "
    r"\| resident=(?P<resident>-?[\d.]+) weights=(?P<weights>n/a|-?[\d.]+)"
    r" loads=(?P<loads>\d+) "
    r"(?:preloaded=(?P<preloaded>-?[\d.]+) )?"
    r"lk_arena=(?P<lk_arena>-?[\d.]+) undeclared=(?P<undeclared>n/a|-?[\d.]+) "
    r"\| mm=(?P<mm>-?[\d.]+) lk_reserved=(?P<lk_reserved>-?[\d.]+) "
    r"mamba=(?P<mamba>-?[\d.]+) dflash=(?P<dflash>-?[\d.]+) "
    r"budget=(?P<budget>-?[\d.]+) \(GiB\)"
)
SPEND = re.compile(
    r"\[vram\] boot: spent=(?P<spent>-?[\d.]+) of spendable=(?P<spendable>-?[\d.]+) "
    r"unaccounted=(?P<unaccounted>[+-]?[\d.]+)"
    r"(?: reason=(?P<reason>.*?))? tokens=(?P<tokens>\d+) "
    r"bytes_per_token=(?P<bpt>n/a|-?[\d.]+) "
    r"kv_cell_bytes=(?P<cell>n/a|-?[\d.]+)"
)

TOL_GIB = 0.02

# free memory minus slack is the KV budget, and it has one expression, in vram_ledger. The
# left side is whatever the reading is called; two slacks subtracted are not a budget.
BUDGET_TERM = re.compile(r"(\w+)\s*-\s*\w*slack_gb\b")


def _budget_term_hits(code: str) -> bool:
    found = BUDGET_TERM.search(code)
    return found is not None and not found.group(1).endswith("slack_gb")


def _normalized_for_slack_scan(code: str) -> str:
    """One reading of the slack expression however the fraction is spelled."""
    code = re.sub(r"\s+", "", code)
    code = re.sub(r"\b[a-z_]+\(\)\.?", "", code)
    return code.replace("self.", "")


def terms(**over):
    """A boot that adds up: frac 0.8 of a 22.00 GiB reading, and every GiB accounted for."""
    base = dict(
        pre_model_load_gb=22.0,
        mem_fraction_static=0.8,
        free_at_budget_gb=9.6,
        weights_gb=9.4,
        lk_arena_gb=3.0,
        mm_reserved_gb=0.0,
        dflash_ring_gb=0.0,
        slack_gb=4.4,
        budget_gb=5.2,
        free_after_pools_gb=4.9,
        max_total_num_tokens=430000,
    )
    base.update(over)
    return BootTerms(**base)


def parsed(t: BootTerms):
    lines = t.lines()
    head = LINE.fullmatch(lines[0])
    assert head, f"the terms line no longer matches the account's contract: {lines[0]}"
    spend_lines = [ln for ln in lines if SPEND.match(ln)]
    assert spend_lines, f"no spend line was printed: {lines}"
    spend = SPEND.fullmatch(spend_lines[0])
    assert spend, f"the spend line no longer matches: {spend_lines[0]}"
    return head, spend


class TestVramLedgerIdentity(unittest.TestCase):
    def setUp(self):
        vram_ledger.reset()

    def tearDown(self):
        vram_ledger.reset()

    def test_the_decomposition_sums_to_the_card_delta_and_the_budget(self):
        t = terms()
        head, spend = parsed(t)
        # What the card lost while loading is what the terms that name it add to.
        self.assertAlmostEqual(
            float(head["resident"]),
            float(head["weights"])
            + float(head["lk_arena"])
            + float(head["undeclared"]),
            delta=TOL_GIB,
        )
        # frac's half of the boot reading is the runtime's, the rest is spendable.
        self.assertAlmostEqual(
            float(head["pre"]),
            float(head["static"]) + float(head["slack"]) - float(head["floor"] or 0.0),
            delta=TOL_GIB,
        )
        # And the spendable amount is what the pools actually took plus a named remainder.
        self.assertAlmostEqual(
            float(spend["spendable"]),
            float(spend["spent"]) + float(spend["unaccounted"]),
            delta=TOL_GIB,
        )
        self.assertAlmostEqual(
            float(spend["spendable"]),
            float(head["budget"]) + float(head["mamba"]) + float(head["dflash"]),
            delta=TOL_GIB,
        )
        self.assertAlmostEqual(t.identity_gaps()["static_minus_spending"], 0.0, delta=0.01)

    def test_a_pool_that_spends_more_than_declared_is_reported_as_a_bug(self):
        # Control: the pools take 0.3 GiB more than the account promised. Left alone this is
        # the boot that starts and OOMs later, so the line has to call it a bug.
        base = terms()
        t = terms(free_after_pools_gb=base.free_at_budget_gb - base.budget_gb - 0.3)
        self.assertRegex(
            "\n".join(t.lines()), r"BUG the pools spent 0\.3\d GiB more than the budget"
        )
        self.assertAlmostEqual(t.identity_gaps()["spendable_minus_spent"], -0.3, delta=0.01)

    def test_the_same_spend_within_the_budget_is_not_a_bug(self):
        # The other side of that control: a pool that fits must not print a complaint.
        base = terms()
        t = terms(free_after_pools_gb=base.free_at_budget_gb - 0.5)
        self.assertNotIn("BUG", "\n".join(t.lines()))
        self.assertAlmostEqual(t.identity_gaps()["spendable_minus_spent"], 4.7, delta=0.01)

    def test_a_term_the_engine_never_named_is_reported_not_hidden(self):
        # 1.4 GiB of the card's delta is neither weights nor the expert region: something
        # allocated without telling either family. It has to appear as its own term.
        t = terms(weights_gb=8.0)
        self.assertAlmostEqual(t.undeclared_gb(), 1.4, delta=TOL_GIB)
        self.assertRegex(
            "\n".join(t.lines()), r"\+1\.4\d GiB went to memory no term names"
        )

    def test_a_small_unknown_does_not_cost_a_complaint(self):
        t = terms(weights_gb=9.3)
        self.assertAlmostEqual(t.undeclared_gb(), 0.1, delta=TOL_GIB)
        self.assertNotIn("no term names", "\n".join(t.lines()))

    def test_a_region_larger_than_the_card_lost_is_a_bug(self):
        # The region is allocated while loading, so it cannot exceed the loading delta. If it
        # does, one of the two numbers is lying about a whole domain.
        t = terms(weights_gb=0.0, lk_arena_gb=13.0)
        self.assertRegex(
            "\n".join(t.lines()), r"BUG lk_arena=13\.00 exceeds resident=12\.40"
        )

    def test_the_reserve_and_the_ring_are_charged_where_they_are_printed(self):
        # A term that appears on the line must also be a term in the sum, or the printed
        # account and the arithmetic disagree without saying so.
        t = terms(
            mm_reserved_gb=0.5,
            lk_reserved_gb=0.25,
            dflash_ring_gb=0.75,
            budget_gb=3.7,
            free_after_pools_gb=5.9,
        )
        head, _ = parsed(t)
        self.assertAlmostEqual(
            float(head["static"])
            - (
                float(head["resident"])
                + float(head["mm"])
                + float(head["lk_reserved"])
                + float(head["dflash"])
                + float(head["budget"])
                + float(head["floor"] or 0.0)
            ),
            0.0,
            delta=TOL_GIB,
        )
        self.assertAlmostEqual(t.identity_gaps()["static_minus_spending"], 0.0, delta=0.01)

    def test_slack_kept_above_frac_is_printed_as_a_floor_not_a_mystery(self):
        t = terms(slack_gb=5.0, budget_gb=4.6)
        head, _ = parsed(t)
        self.assertAlmostEqual(float(head["floor"]), 0.6, delta=TOL_GIB)
        self.assertAlmostEqual(t.identity_gaps()["static_minus_spending"], 0.0, delta=0.01)

    def test_bytes_per_token_prefers_the_allocated_pool_bytes(self):
        declared = terms(pool_bytes=4 * vram_ledger.GIB)
        self.assertAlmostEqual(
            declared.bytes_per_token(), 4 * 2**30 / 430000, delta=1e-6
        )
        # Control: with no declared bytes the same boot falls back to the card's delta, so a
        # figure that did not move would mean the declared one was ignored.
        self.assertNotAlmostEqual(
            declared.bytes_per_token(), terms().bytes_per_token(), delta=1.0
        )

    def test_the_exchange_rate_is_the_sizers_divisor_not_the_average(self):
        # A slot buys KV tokens at the marginal rate. With a fixed overhead off the budget,
        # the average is larger, and exchanging at it under-sells every slot change.
        cell = 9000
        t = terms(kv_cell_bytes=cell)
        average = t.bytes_per_token()
        self.assertIsNotNone(average)
        self.assertGreater(average, cell)
        self.assertEqual(t.marginal_bytes_per_token(), float(cell))
        # Control: with no divisor booked, the same boot falls back to the average, so the
        # marginal really is being taken from the declaration and not from the average.
        self.assertEqual(terms().marginal_bytes_per_token(), average)

    def test_the_two_halves_of_the_reading_come_from_one_expression(self):
        self.assertAlmostEqual(
            vram_ledger.runtime_slack_gb(10.0, 0.8), 2.0, delta=1e-9
        )
        self.assertAlmostEqual(
            vram_ledger.static_budget_gb(10.0, 0.8), 8.0, delta=1e-9
        )
        # The two halves of one reading, from two calls on one fraction.
        self.assertAlmostEqual(
            vram_ledger.runtime_slack_gb(10.0, 0.8)
            + vram_ledger.static_budget_gb(10.0, 0.8),
            10.0,
            delta=1e-9,
        )

    def test_each_loading_window_adds_and_an_overwrite_is_refused(self):
        # A spec-decode boot loads a target and a draft: booking only the last window books
        # the target's weights as undeclared bytes, which is the shape this booted on.
        vram_ledger.reset()
        vram_ledger.add_weights_gb(int(4.7 * vram_ledger.GIB))
        vram_ledger.add_weights_gb(int(2.2 * vram_ledger.GIB))
        self.assertAlmostEqual(vram_ledger.terms().weights_gb, 6.9, delta=0.01)
        with self.assertRaises(AttributeError):
            vram_ledger.record(weights_gb=2.2)
        vram_ledger.reset()
        head, _ = parsed(terms(weights_gb=6.9, weight_loads=2))
        self.assertEqual(head["loads"], "2")
        self.assertAlmostEqual(float(head["weights"]), 6.9, delta=0.01)

    def test_the_token_cap_that_binds_says_so_on_the_account(self):
        # An unspent remainder is only useful with its cause, and the cause is known only at
        # the cap site. The control: a ceiling above the profiled value binds nothing.
        from types import SimpleNamespace

        from sglang.srt.mem_cache import kv_cache_configurator as kcc

        cfg = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        for limit, want, expect_reason in ((524288, 524288, True), (900000, 689300, False)):
            vram_ledger.reset()
            with patch.object(
                kcc, "get_schedule", return_value=SimpleNamespace(max_total_tokens=limit)
            ), patch.object(
                kcc, "get_parallel", return_value=SimpleNamespace(pp_size=1)
            ):
                self.assertEqual(cfg._apply_token_constraints(689300), want)
            reason = vram_ledger.terms().reason
            if expect_reason:
                self.assertIn("--max-total-tokens 524,288" if limit == 524288 else "capped",
                              reason or "")
            else:
                self.assertIsNone(reason)
        vram_ledger.reset()

    def test_a_reason_reaches_the_line_that_reports_the_remainder(self):
        vram_ledger.reset()
        vram_ledger.note_reason("--max-total-tokens 524,288 capped the pool")
        self.assertIn("capped the pool", vram_ledger.terms().reason or "")
        # The reason rides on the remainder line, and it is only printed once the remainder is
        # big enough to need one.
        text = "\n".join(
            terms(reason=vram_ledger.terms().reason, free_after_pools_gb=5.1).lines()
        )
        self.assertIn("reason=--max-total-tokens 524,288 capped the pool", text)
        vram_ledger.reset()

    def test_a_carve_out_the_window_allocates_is_added_not_compared(self):
        # The Mamba carve comes out of the KV budget and the same window allocates it, so
        # comparing the spend against the reduced budget invents an over-spend this boot did.
        base = terms()
        t = terms(
            mamba_charge_gb=0.37,
            budget_gb=base.budget_gb - 0.37,
            free_after_pools_gb=base.free_at_budget_gb - base.budget_gb,
        )
        text = "\n".join(t.lines())
        self.assertNotIn("BUG", text)
        self.assertAlmostEqual(t.identity_gaps()["spendable_minus_spent"], 0.0, delta=0.01)
        self.assertAlmostEqual(t.identity_gaps()["static_minus_spending"], 0.0, delta=0.01)

    def test_the_media_decode_process_is_not_a_kv_budget_term(self):
        # A fixed charge for the tokenizer's CUDA context cost a thin-KV boot 46% of its
        # tokens; those bytes are runtime slack, not KV. The knob must not come back.
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.kv_cache_configurator import (
            mm_runtime_reservation_gb as reserve,
        )

        with patch.object(envs.SGLANG_VLM_CACHE_SIZE_MB, "get", return_value=100):
            reserved = reserve(is_multimodal=True, mm_feature_transport="cpu")
        self.assertAlmostEqual(100 / 1024, reserved, delta=1e-9)
        self.assertFalse(
            [name for name in vars(type(envs)) if "MEDIA_CONTEXT" in name],
            "a KV-budget knob for the media-decode process",
        )

    def test_the_static_budget_expression_has_one_home_in_the_tree(self):
        # A second copy of the slack expression is free to drift the day someone adds a term
        # to the first. Comments are skipped: prose about a formula is not a derivation.
        import re as _re
        from pathlib import Path

        def normalized(code: str) -> str:
            # `(1 - get_schedule().mem_fraction_static)` and
            # `(1 - self.mem_fraction_static)` have to look the same to the scan.
            text = _re.sub(r"\s+", "", code)
            text = _re.sub(r"\b[a-z_]+\(\)\.?", "", text)
            return text.replace("self.", "")

        root = Path(vram_ledger.__file__).resolve().parents[1]
        offenders = []
        for path in root.rglob("*.py"):
            if path.name == "vram_ledger.py":
                continue
            for number, text in enumerate(path.read_text().splitlines(), start=1):
                if text.strip().startswith("#"):
                    continue
                code = normalized(text.split("#")[0])
                if "*(1-mem_fraction_static)" in code or "*(1.0-mem_fraction_static)" in code:
                    offenders.append(f"{path.relative_to(root)}:{number}: {text.strip()}")
        self.assertEqual([], offenders, f"a second home for the slack term: {offenders}")

    def test_the_slack_scan_would_see_a_second_copy(self):
        """The control for the scan above: a planted copy has to be reported."""
        planted = "budget = 1024.0 * (1 - get_schedule().mem_fraction_static)"
        self.assertIn("*(1-mem_fraction_static)", _normalized_for_slack_scan(planted))
        self.assertNotIn(
            "*(1-mem_fraction_static)", _normalized_for_slack_scan("x = a - slack_gb")
        )

    def test_the_budget_subtraction_has_one_home_in_the_tree(self):
        """Only kv_budget_gb takes free memory minus slack; a second copy drifts."""
        from pathlib import Path

        self.assertEqual(
            len([s for s in ["rest = available_gpu_memory - slack_gb - mm_gb"] if _budget_term_hits(s)]),
            1,
            "the scan does not see a planted second home for the budget",
        )
        self.assertEqual(
            [s for s in ["raise_gb = raised_slack_gb - slack_gb"] if _budget_term_hits(s)],
            [],
            "the scan counts a difference of two slack figures, which is not the budget",
        )

        root = Path(vram_ledger.__file__).resolve().parents[1]
        offenders = []
        for path in root.rglob("*.py"):
            if path.name == "vram_ledger.py":
                continue
            for number, text in enumerate(path.read_text().splitlines(), start=1):
                if _budget_term_hits(text.split("#")[0]):
                    offenders.append(f"{path.relative_to(root)}:{number}: {text.strip()}")
        self.assertEqual([], offenders, f"a second home for the KV budget: {offenders}")


WARM_END = re.compile(
    r"\[vram\] warm end \(\w+\): free=(?P<free>-?[\d.]+) cache=(?P<cache>-?[\d.]+) "
    r"room=(?P<room>-?[\d.]+) \| promised=(?P<promised>-?[\d.]+) "
    r"\(slack\+unspent=(?P<slack>-?[\d.]+)\+(?P<unspent>-?[\d.]+)\) "
    r"step claims=(?P<claims>-?[\d.]+) reserved=(?P<reserved>-?[\d.]+) \(GiB\)"
)


class TestWarmEndRoom(unittest.TestCase):
    """What a deep prefill can get is read off the card, not derived from the account.

    The fixture is a boot that prices 5.60 GiB of unallocated room: slack 4.40 plus the
    1.20 of KV budget the pools' window left over.
    """

    def setUp(self):
        vram_ledger.reset()
        vram_ledger.record(
            pre_model_load_gb=22.0,
            mem_fraction_static=0.8,
            free_at_budget_gb=9.6,
            lk_arena_gb=3.0,
            slack_gb=4.4,
            budget_gb=5.2,
            free_after_pools_gb=5.6,
            max_total_num_tokens=524288,
        )
        vram_ledger.add_weights_gb(int(9.4 * vram_ledger.GIB))

    def tearDown(self):
        vram_ledger.reset()

    def _strike(self, free_gib=5.40, reserved_gib=15.46, live_gib=14.46, claims=1.31):
        import torch

        from sglang.srt.model_executor import step_streams
        from sglang.srt.utils import device as device_utils

        gib = float(vram_ledger.GIB)
        seen: dict = {}
        logger = logging.getLogger("sglang.srt.mem_cache.vram_ledger")
        records: list = []

        def available(dev, gpu_id, **over):
            seen.update(over)
            return free_gib

        class _Collect(logging.Handler):
            def emit(self, record):
                records.append(record)

        handler = _Collect()
        previous_level = logger.level
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            with (
                patch.object(device_utils, "get_available_gpu_memory", available),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(
                    torch.cuda, "memory_reserved", return_value=int(reserved_gib * gib)
                ),
                patch.object(
                    torch.cuda, "memory_allocated", return_value=int(live_gib * gib)
                ),
                patch.object(
                    step_streams,
                    "step_stream_peak_bytes",
                    return_value=int(claims * gib),
                ),
            ):
                struck = vram_ledger.log_warm_end()
        finally:
            logger.removeHandler(handler)
            logger.setLevel(previous_level)
        return struck, records, seen

    def test_the_room_a_deep_prefill_gets_is_read_off_the_card_not_derived(self):
        # The reading is the instrument every `avail mem=` line uses, so terms that
        # disagree with the card cannot move the number a deep prefill prices.
        struck, records, _ = self._strike(free_gib=2.31, reserved_gib=21.0, live_gib=9.0)
        self.assertEqual(1, struck)
        head = WARM_END.fullmatch(records[0].getMessage())
        self.assertIsNotNone(head, f"the warm-end line no longer matches: {records[0]}")
        self.assertAlmostEqual(float(head["free"]), 2.31, delta=TOL_GIB)
        self.assertAlmostEqual(float(head["cache"]), 21.0 - 9.0, delta=TOL_GIB)
        self.assertAlmostEqual(
            float(head["room"]), float(head["free"]) + float(head["cache"]), delta=TOL_GIB
        )
        self.assertFalse([r for r in records if r.levelno >= logging.WARNING])

    def test_the_reading_does_not_reclaim_the_cache_it_is_measuring(self):
        # empty_cache() would hand the cache back to the driver and price a moment that
        # never existed while the warmups ran.
        _, _, seen = self._strike()
        self.assertIs(False, seen["empty_cache"])

    def test_what_a_step_claims_is_a_claim_on_the_room_not_more_room(self):
        _, records, _ = self._strike(claims=1.31)
        head = WARM_END.fullmatch(records[0].getMessage())
        self.assertIsNotNone(head)
        self.assertAlmostEqual(float(head["promised"]), 4.40 + 1.20, delta=TOL_GIB)
        self.assertAlmostEqual(float(head["claims"]), 1.31, delta=TOL_GIB)
        self.assertGreater(float(head["room"]), float(head["promised"]))

    def test_a_boot_that_ate_its_own_runtime_room_is_named(self):
        # The dsv41/3090 shape: the account's unallocated terms said ~3 GiB while the card
        # was down to a few hundred MiB, and the deep prefill failed in that gap.
        struck, records, _ = self._strike(free_gib=0.11, reserved_gib=15.0, live_gib=14.9)
        self.assertEqual(1, struck)
        warning = [r for r in records if r.levelno >= logging.WARNING]
        self.assertTrue(warning, "a room thinner than the promise printed nothing")
        self.assertRegex(
            warning[0].getMessage(), r"promised 5\.6\d GiB of unallocated room and 0\."
        )

    def test_room_above_the_promise_costs_no_complaint_however_thin_it_looks(self):
        # The other side of that control: this boot prices 5.60 GiB of slack plus unspent
        # budget, and a card above that must not be called out.
        struck, records, _ = self._strike(free_gib=5.40)
        self.assertEqual(1, struck)
        self.assertFalse([r for r in records if r.levelno >= logging.WARNING])

    def test_one_line_per_start_and_a_reset_arms_it_again(self):
        struck, _, _ = self._strike()
        self.assertEqual(1, struck)
        again, _, _ = self._strike()
        self.assertEqual(0, again)
        vram_ledger.reset()
        # A strike before the pools' reading exists is not a line: it would report the
        # boot half-done and burn the one strike a start gets.
        self.assertEqual(0, vram_ledger.log_warm_end())
        self.setUp()
        rearmed, _, _ = self._strike()
        self.assertEqual(1, rearmed)


DRAFT_POOL_GIB = 0.54


def boot(**over):
    """A boot mid-flight: the pools' window measured, the draft worker not yet paid."""
    base = dict(
        pre_model_load_gb=22.0,
        mem_fraction_static=0.8,
        free_at_budget_gb=9.6,
        weights_gb=9.4,
        lk_arena_gb=3.0,
        slack_gb=4.4,
        budget_gb=5.2,
        free_after_pools_gb=5.6,
        max_total_num_tokens=524288,
    )
    base.update(over)
    installed = vram_ledger.terms()
    for name, value in base.items():
        setattr(installed, name, value)
    return installed


class TestDraftPoolEnd(unittest.TestCase):
    """The draft model's KV pool is part of the spend the pool line measured, not of its
    remainder: the window ends when the last pool is allocated, whoever allocated it."""

    def setUp(self):
        vram_ledger.reset()

    def tearDown(self):
        vram_ledger.reset()

    def test_the_draft_workers_pool_moves_the_window_end_it_was_never_in(self):
        t = boot()
        spent_before = t.spent_gb()
        remainder_before = t.unaccounted_gb()
        self.assertTrue(vram_ledger.record_draft_pool_end(5.6 - DRAFT_POOL_GIB))
        self.assertAlmostEqual(t.spent_gb(), spent_before + DRAFT_POOL_GIB, delta=0.01)
        self.assertAlmostEqual(
            t.unaccounted_gb(), remainder_before - DRAFT_POOL_GIB, delta=0.01
        )
        self.assertIn(f"{DRAFT_POOL_GIB:.2f} GiB", t.reason or "")
        # The line re-printed, and the static identity it claims still closes.
        self.assertAlmostEqual(t.identity_gaps()["static_minus_spending"], 0.0, delta=0.01)

    def test_the_draft_pool_is_the_whole_difference_between_spent_and_declared(self):
        # The reading's window ended before the draft worker paid, so its pool came back
        # as a remainder: the two instruments below stop agreeing without this booking.
        t = boot(
            pre_model_load_gb=23.08,
            mem_fraction_static=0.95,
            free_at_budget_gb=10.12,
            weights_gb=7.29,
            lk_arena_gb=5.36,
            slack_gb=1.15,
            mm_reserved_gb=0.10,
            mamba_charge_gb=0.66,
            budget_gb=8.21,
            free_after_pools_gb=3.07,
            pool_bytes=14444 * 524288,
        )
        declared_gb = t.pool_bytes / vram_ledger.GIB
        # Two instruments, one amount, for the target's own pools.
        self.assertAlmostEqual(t.spent_gb(), declared_gb, delta=0.02)
        self.assertAlmostEqual(t.unaccounted_gb(), 1.82, delta=0.02)
        self.assertTrue(vram_ledger.record_draft_pool_end(2.53))
        self.assertAlmostEqual(t.spent_gb() - declared_gb, DRAFT_POOL_GIB, delta=0.02)
        self.assertAlmostEqual(t.unaccounted_gb(), 1.28, delta=0.02)
        self.assertAlmostEqual(t.identity_gaps()["static_minus_spending"], 0.0, delta=0.02)

    def test_a_draft_pass_that_took_no_bytes_books_nothing(self):
        # A draft worker can share the target's allocator. Booking the unchanged reading a
        # second time would invent a draft pool this boot does not have.
        t = boot()
        self.assertFalse(vram_ledger.record_draft_pool_end(5.6))
        self.assertAlmostEqual(t.spent_gb(), 4.0, delta=0.01)
        self.assertIsNone(t.reason)

    def test_a_draft_pool_before_any_pool_reading_books_nothing(self):
        t = boot(free_after_pools_gb=None)
        self.assertFalse(vram_ledger.record_draft_pool_end(2.53))
        self.assertIsNone(t.spent_gb())


if __name__ == "__main__":
    unittest.main()

"""One home for the band loop: no model or layer may walk a plan by hand.

The loop's shape is where a super-chunk goes wrong -- a hand-written walk decides its own
widths, its own tiling check and its own scratch size, and each of those has to agree with
the plan the wrapper built. So the walk, the width measure and the tiling check live in
super_chunk_backend, and a site calls super_chunk_walk or super_chunk_collect.

Every check has a must-fail control: a planted loop or a planted width has to be caught. A
scan that can only pass says nothing.
"""

import ast
import re
import unittest
from pathlib import Path

from sglang.srt.layers.attention.super_chunk_backend import (
    SuperChunkBand,
    SuperChunkPlan,
    super_chunk_widest_rows,
)

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"
HOME = "super_chunk_backend.py"
LOOP_CALLS = ("super_chunk_walk", "super_chunk_collect")

# A loop that reads the plan's bounds instead of going through the shared walk; the names a
# plan travels under, over files that already mention super_chunk.
HAND_WRITTEN = re.compile(
    r"for\b[^#\n]*\bin\s+(?:\w*plan\w*|\w*_?bands?|\w*_bounds|walk)\b"
)
# A band width derived at a site: the widest band has one measure, widest_rows.
LOCAL_WIDTH = re.compile(r"max\(hi\s*-\s*lo\b")

# The linear-attention scan walk carries its own rows and packed cu per band; it is exempt
# for the loop only, and the check below insists it still asks the shared home for its cuts.
EXEMPT = {
    "layers/attention/linear/gdn_backend.py": "compute_super_chunk_token_bounds",
}


def _scanned_files():
    for package in ("models", "layers"):
        for path in (SRT / package).rglob("*.py"):
            if path.name == HOME:
                continue
            text = path.read_text(errors="replace")
            if str(path.relative_to(SRT)) in EXEMPT or "super_chunk" not in text:
                continue
            yield path, text


def _offenders(text):
    return [
        f"{number}: {line.strip()[:70]}"
        for number, line in enumerate(text.splitlines(), start=1)
        if HAND_WRITTEN.search(line) or LOCAL_WIDTH.search(line)
    ]


class TestBandLoopHome(unittest.TestCase):
    def test_a_hand_written_band_loop_and_width_are_caught_by_the_scan(self):
        """The control: both planted shapes have to be reported, or the scan is vacuous."""
        planted = """
def forward(self, hidden_states, plan):
    out = None
    for lo, hi, child_fb in plan:
        out[lo:hi] = self.mlp(hidden_states[lo:hi])
    widest = max(hi - lo for lo, hi, _ in plan)
    return out
"""
        self.assertEqual(
            _offenders(planted),
            [
                line
                for line in _offenders(planted)
                if "for lo" in line or "widest" in line
            ],
            f"the scan reports something other than the two planted shapes: {_offenders(planted)}",
        )
        self.assertEqual(len(_offenders(planted)), 2)
        self.assertEqual(_offenders("def f(a):\n    return a.mlp(a.x[0:1])\n"), [])

    def test_no_site_walks_a_plan_or_measures_a_band_by_hand(self):
        offenders = {
            str(path.relative_to(SRT)): _offenders(text)
            for path, text in _scanned_files()
            if _offenders(text)
        }
        self.assertEqual(
            offenders,
            {},
            "a band loop or a band width was derived outside the shared home: "
            + "; ".join(f"{f} -> {h}" for f, h in offenders.items()),
        )

    def test_an_exempt_site_still_asks_the_shared_home_for_its_cuts(self):
        """The exemption is for the loop, never for the geometry."""
        for relative, shared_call in EXEMPT.items():
            text = (SRT / relative).read_text(errors="replace")
            self.assertIn(
                shared_call,
                text,
                f"{relative} is exempt from the loop scan because it walks the shared cut "
                f"grid, but it no longer calls {shared_call}",
            )

    def test_every_shared_loop_call_hands_over_the_work_as_a_closure(self):
        """A call that names no closure runs nothing per band, so the loop is decoration."""
        found, bad = 0, []
        for path, text in _scanned_files():
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                    continue
                if node.func.id not in LOOP_CALLS:
                    continue
                found += 1
                if not any(
                    isinstance(arg, ast.Lambda)
                    or (isinstance(arg, ast.Name) and arg.id.endswith("_band"))
                    for arg in node.args
                ):
                    bad.append(f"{path.name}:line{node.lineno}")
        self.assertGreater(found, 5, "the scan saw almost no shared loop calls to check")
        self.assertEqual(
            bad, [], f"a band loop was called without saying what runs per band: {bad}"
        )


class TestPlanMeasures(unittest.TestCase):
    def test_the_widest_band_is_measured_once(self):
        plan = SuperChunkPlan([SuperChunkBand(0, 4, None), SuperChunkBand(4, 9, None)])
        self.assertEqual(plan.widest_rows, 5)
        other = SuperChunkPlan([SuperChunkBand(0, 9, None), SuperChunkBand(9, 11, None)])
        self.assertEqual(
            other.widest_rows, 9, "the measure read the first band, not the widest one"
        )

    def test_the_width_measure_does_not_care_what_else_a_band_carries(self):
        """The scan walk's bands carry their own row index beside the range."""
        self.assertEqual(super_chunk_widest_rows([(0, 3, "x", "y"), (3, 10, "x", "y")]), 7)

    def test_tiling_requires_every_row_and_no_row_twice(self):
        rows = 9
        tiled = SuperChunkPlan(
            [SuperChunkBand(0, 4, None), SuperChunkBand(4, rows, None)]
        )
        self.assertTrue(tiled.tiles(rows))
        for bad, why in (
            ([(0, 4), (5, rows)], "a hole leaves a row nobody wrote"),
            ([(0, 5), (4, rows)], "an overlap writes a row twice"),
            ([(1, 4), (4, rows)], "row 0 is never covered"),
            ([(0, 4), (4, rows - 1)], "the last row is never covered"),
        ):
            self.assertFalse(
                SuperChunkPlan(
                    [SuperChunkBand(lo, hi, None) for lo, hi in bad]
                ).tiles(rows),
                why,
            )


if __name__ == "__main__":
    unittest.main()

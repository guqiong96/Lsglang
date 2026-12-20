"""One home for the band loop: no model or layer may walk a plan by hand.

The loop's shape is where a super-chunk goes wrong -- a hand-written walk decides its own
widths, its own tiling check and its own scratch size, and each of those has to agree with
the plan the wrapper built. So the walk, the width measure and the tiling check live in
super_chunk_backend, and a site calls super_chunk_walk or super_chunk_collect.

Every check has a must-fail control: a planted loop, width or batch read has to be caught.
A scan that can only pass says nothing.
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
# The names a band closure must not reach for: the forward's own batch object.
BATCH_NAMES = ("forward_batch", "fb")

# A loop that reads the plan's bounds instead of going through the shared walk; the names a
# plan travels under, over files that already mention super_chunk.
HAND_WRITTEN = re.compile(
    r"for\b[^#\n]*\bin\s+(?:\w*plan\w*|\w*_?bands?|\w*_bounds|walk)\b"
)
# A band width derived at a site: the widest band has one measure, widest_rows.
LOCAL_WIDTH = re.compile(r"max\(hi\s*-\s*lo\b")

# Sites exempt from the loop scan, each with the condition that keeps the exemption honest.
EXEMPT = {
    # The linear-attention scan walk carries its own rows and packed cu per band.
    "layers/attention/linear/gdn_backend.py": "compute_super_chunk_token_bounds",
    # Engram hands its bands the parent batch, because the scheduler stages the whole
    # forward's rows: only sound while the site refuses a plan when staged rows exist.
    "layers/engram.py": "engram_staged_rows",
}


def _files(with_text=False):
    for package in ("models", "layers"):
        for path in (SRT / package).rglob("*.py"):
            if path.name == HOME or str(path.relative_to(SRT)) in EXEMPT:
                continue
            text = path.read_text(errors="replace")
            if "super_chunk" in text:
                yield (path, text) if with_text else path


def _offenders(text):
    return [
        f"{number}: {line.strip()[:70]}"
        for number, line in enumerate(text.splitlines(), start=1)
        if HAND_WRITTEN.search(line) or LOCAL_WIDTH.search(line)
    ]


def _parent_batch_reads(tree, name="a_model.py"):
    """Where a band closure names the enclosing forward's batch instead of its own view."""
    found = {}
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for function in functions:
        params = {a.arg for a in function.args.args if a.arg in BATCH_NAMES}
        if not params:
            continue
        closures = [
            arg
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in LOOP_CALLS
            for arg in node.args
            if isinstance(arg, ast.Lambda)
        ] + [
            node
            for node in ast.walk(function)
            if node is not function
            and isinstance(node, ast.FunctionDef)
            and node.name.endswith("_band")
        ]
        hits = {
            node.id
            for closure in closures
            for node in ast.walk(closure)
            if isinstance(node, ast.Name) and node.id in params
        }
        if hits:
            found.setdefault(name, []).append((function.name, sorted(hits)))
    return found


def _home_names():
    """The names the shared home exports; a site may only use one it imported."""
    home = SRT / "layers" / "attention" / HOME
    return {
        node.name
        for node in ast.parse(home.read_text()).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and not node.name.startswith("_")
    }


def _missing_imports(tree, names, name="a_site.py"):
    """Shared-home names a file calls without importing -- a NameError on an untested path."""
    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module and node.module.endswith(HOME[:-3])
        for alias in node.names
    }
    bound = {
        target.id
        for node in ast.walk(tree)
        for target in getattr(node, "targets", [])
        if isinstance(target, ast.Name)
    }
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id in names}
    missing = sorted(used - imported - bound)
    return {name: missing} if missing else {}


def _every_site_file():
    """Every file that mentions the shared home, including the ones exempt from the loop scan."""
    for path in SRT.rglob("*.py"):
        if path.name == HOME:
            continue
        text = path.read_text(errors="replace")
        if "super_chunk" in text:
            yield path, text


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
            len(_offenders(planted)),
            2,
            f"the scan reports something other than the two planted shapes: {_offenders(planted)}",
        )
        self.assertEqual(_offenders("def f(a):\n    return a.mlp(a.x[0:1])\n"), [])

    def test_a_band_closure_reading_the_parent_batch_is_caught_by_the_scan(self):
        """The control for the batch scan, in both directions."""
        planted = """
class Layer:
    def forward(self, hidden_states, forward_batch):
        def _band(band):
            return self.lookup(hidden_states[band.lo : band.hi], forward_batch)

        return super_chunk_walk(plan, _band)

    def other(self, hidden_states, forward_batch):
        def _band(band):
            return self.lookup(hidden_states[band.lo : band.hi], band.child_fb)

        return super_chunk_walk(plan, _band)
"""
        self.assertEqual(
            _parent_batch_reads(ast.parse(planted)),
            {"a_model.py": [("forward", ["forward_batch"])]},
            "a closure handing the enclosing batch to per-band work slipped past, or a "
            "child-view read was counted: "
            + str(_parent_batch_reads(ast.parse(planted))),
        )

    def test_every_shared_home_name_a_site_calls_is_imported_there(self):
        """A name that resolves only where an import ran is a NameError on the rest.

        The boot that proved it: engram called super_chunk_walk with only super_chunk_bands
        and super_chunk_collect imported, so every offline gate passed and the first real
        prefill died in the arm no gate had entered.
        """
        names = _home_names()
        planted = (
            "from sglang.srt.layers.attention.super_chunk_backend import super_chunk_bands\n"
            "def forward(hidden_states, plan):\n"
            "    return super_chunk_walk(plan, lambda band: band)\n"
        )
        self.assertEqual(
            _missing_imports(ast.parse(planted), names),
            {"a_site.py": ["super_chunk_walk"]},
            "a call into the shared home without its import slipped past, or an imported "
            "name was counted: " + str(_missing_imports(ast.parse(planted), names)),
        )
        offenders = {}
        for path, text in _every_site_file():
            offenders.update(
                _missing_imports(
                    ast.parse(text, filename=str(path)), names, str(path.relative_to(SRT))
                )
            )
        self.assertEqual(
            offenders,
            {},
            "a site calls the shared home through a name it never imported: " + str(offenders),
        )

    def test_no_site_walks_a_plan_or_measures_a_band_by_hand(self):
        offenders = {
            str(path.relative_to(SRT)): _offenders(text)
            for path, text in _files(with_text=True)
            if _offenders(text)
        }
        self.assertEqual(
            offenders,
            {},
            "a band loop or a band width was derived outside the shared home: "
            + "; ".join(f"{f} -> {h}" for f, h in offenders.items()),
        )

    def test_no_band_closure_hands_the_parent_batch_to_per_band_work(self):
        """The parent's row-indexed fields (staged rows, a gather map) are the forward's."""
        offenders = {}
        for path, text in _files(with_text=True):
            found = _parent_batch_reads(
                ast.parse(text, filename=str(path)), path.name
            )
            if found:
                offenders[str(path.relative_to(SRT))] = found
        self.assertEqual(
            offenders,
            {},
            "a band closure reads the parent batch, so it may use whole-forward rows: "
            + str(offenders),
        )

    def test_an_exempt_site_still_meets_the_condition_of_its_exemption(self):
        """An exemption that no longer holds is a bug the scan would otherwise report."""
        for relative, condition in EXEMPT.items():
            text = (SRT / relative).read_text(errors="replace")
            self.assertIn(
                condition,
                text,
                f"{relative} is exempt from the loop scan, but the condition that makes "
                f"that sound ({condition}) is no longer in the file",
            )

    def test_every_shared_loop_call_hands_over_the_work_as_a_closure(self):
        """A call that names no closure runs nothing per band, so the loop is decoration."""
        found, bad = 0, []
        for path, text in _files(with_text=True):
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
                SuperChunkPlan([SuperChunkBand(lo, hi, None) for lo, hi in bad]).tiles(rows),
                why,
            )


if __name__ == "__main__":
    unittest.main()

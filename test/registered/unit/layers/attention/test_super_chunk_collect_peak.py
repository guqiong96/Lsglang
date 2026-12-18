"""A super-chunk step must never hold its whole width twice to join the bands.

A 250K prefill died asking for 256.00 MiB, which is exactly CAP x hidden x bf16: the
bands were collected in a list and torch.cat-ed, so the card carried every band AND the
joined result at once -- the width the step exists to keep off the card. These tests keep
the join exact, keep the bands' own ranges authoritative, and price the peak.

    python -m pytest test/registered/unit/layers/attention/test_super_chunk_collect_peak.py -v
"""

import ast
import unittest
from pathlib import Path

import torch

from sglang.srt.layers.attention.super_chunk_backend import (
    SuperChunkBand,
    super_chunk_collect,
)

WIDTH = 8


def _bands(*rows: int):
    """Bands of the given row counts, laid out contiguously from row 0."""
    out, lo = [], 0
    for rows_in_band in rows:
        out.append(SuperChunkBand(lo, lo + rows_in_band, None))
        lo += rows_in_band
    return out


def _whole(rows: int) -> torch.Tensor:
    # Row-dependent values, so a misplaced or missing band cannot match by luck.
    return torch.arange(rows * WIDTH, dtype=torch.float32).reshape(rows, WIDTH) * 1.0


class TestSuperChunkCollect(unittest.TestCase):
    def test_joining_bands_equals_one_whole_forward_row_for_row(self):
        whole = _whole(20)
        plan = _bands(7, 1, 8, 4)
        got = super_chunk_collect(plan, lambda b: whole[b.lo : b.hi].clone())
        self.assertEqual((20, WIDTH), tuple(got.shape))
        self.assertTrue(torch.equal(whole, got), "a row is not where its band put it")

    def test_one_band_is_handed_back_without_a_copy(self):
        whole = _whole(4)
        got = super_chunk_collect(_bands(4), lambda b: whole)
        self.assertTrue(got.data_ptr() == whole.data_ptr(), "one band needs no join")

    def test_a_band_wider_than_the_rows_it_covers_is_a_bug_not_a_shape(self):
        plan = _bands(4, 4)
        with self.assertRaises(ValueError):
            # Must-fail control for the shape check: 3 rows for a 4-row band.
            super_chunk_collect(plan, lambda b: torch.zeros(3, WIDTH))
        # The same plan with honest geometry joins cleanly, so the check is about geometry.
        joined = super_chunk_collect(plan, lambda b: torch.zeros(b.rows, WIDTH))
        self.assertEqual((8, WIDTH), tuple(joined.shape))

    def test_a_one_row_band_still_lands_on_the_row_axis(self):
        # [1, hidden] is both "one row" and "a length-1 leading axis": the row count,
        # not the convention alone, has to decide where the tokens sit.
        whole = _whole(3)
        got = super_chunk_collect(_bands(1, 1, 1), lambda b: whole[b.lo : b.hi].clone())
        self.assertTrue(torch.equal(whole, got))

    def test_a_packed_result_keeps_its_tokens_on_the_axis_the_scan_writes(self):
        # GDN and absorbed MLA return [1, tokens, heads, dim].
        packed = torch.arange(12 * 2 * 4, dtype=torch.float32).reshape(1, 12, 2, 4)
        got = super_chunk_collect(
            _bands(5, 7), lambda b: packed[:, b.lo : b.hi].clone()
        )
        self.assertTrue(torch.equal(packed, got))

    def test_bands_must_tile_the_forward_and_a_gap_says_so(self):
        whole = _whole(9)
        gap = [SuperChunkBand(0, 4, None), SuperChunkBand(5, 9, None)]
        with self.assertRaises(ValueError):
            super_chunk_collect(gap, lambda b: whole[b.lo : b.hi].clone())
        overlap = [SuperChunkBand(0, 5, None), SuperChunkBand(4, 9, None)]
        with self.assertRaises(ValueError):
            super_chunk_collect(overlap, lambda b: whole[b.lo : b.hi].clone())
        with self.assertRaises(ValueError):
            super_chunk_collect([], lambda b: whole)
        # Control: a list-and-cat of the gapped plan says nothing. It just returns a
        # shorter tensor, which is how the whole width got joined wrongly in silence.
        silent = torch.cat([whole[b.lo : b.hi] for b in gap], dim=0)
        self.assertEqual((8, WIDTH), tuple(silent.shape))

    @unittest.skipUnless(torch.cuda.is_available(), "prices device bytes")
    def test_the_peak_is_the_result_plus_one_band_not_the_forward_twice(self):
        rows, extra = 8192, 16
        whole = _whole(rows).cuda()
        plan = _bands(*([extra] * (rows // extra)))
        whole_bytes = whole.numel() * whole.element_size()

        def peak_of(run):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = torch.cuda.memory_allocated()
            out = run()
            peak = torch.cuda.max_memory_allocated() - start
            self.assertEqual(whole_bytes, out.numel() * out.element_size())
            del out
            return peak

        collected = peak_of(
            lambda: super_chunk_collect(plan, lambda b: whole[b.lo : b.hi].clone())
        )
        concatenated = peak_of(
            lambda: torch.cat([whole[b.lo : b.hi].clone() for b in plan], dim=0)
        )
        # Must-fail control: a collect-then-cat of the same plan is what cost the boot
        # its CAP-sized allocation, so it must measure the whole width more.
        self.assertGreater(concatenated - collected, 80 * whole_bytes // 100)


class TestNoWholeWidthJoinAnywhere(unittest.TestCase):
    def test_no_forward_path_holds_every_band_to_concatenate(self):
        # The contract, as a name: a component that splits a forward writes each band
        # straight into the result. torch.cat(outs) is the shape that doubles the width.
        root = Path(__file__).resolve().parents[5] / "python" / "sglang" / "srt"
        offenders = []
        for path in list((root / "models").rglob("*.py")) + list(
            (root / "layers" / "attention").rglob("*.py")
        ):
            text = path.read_text()
            if "super_chunk" not in text:
                continue
            for node in ast.walk(ast.parse(text)):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "cat"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                    and node.args
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id == "outs"
                ):
                    offenders.append(f"{path.relative_to(root)}:{node.lineno}")
        self.assertEqual([], offenders, "a whole-width collect-then-cat")

    def test_a_wide_forward_names_why_it_ran_untiled_without_a_debug_switch(self):
        # A step's room is judged against what a whole-width forward holds, so the case where the
        # wrapper declines a wide forward has to say its reason without a debug switch.
        source = Path(__file__).resolve().parents[5] / "python" / "sglang" / "srt"
        module = source / "layers" / "attention" / "super_chunk_backend.py"
        tree = ast.parse(module.read_text(), str(module))
        init = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "init_forward_metadata"
        )
        announced = [
            node
            for node in ast.walk(init)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "warning"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value.startswith("[super-chunk] a forward of")
        ]
        self.assertEqual(1, len(announced), "no wide-forward refusal line")
        parents = {}
        for node in ast.walk(init):
            for child in ast.iter_child_nodes(node):
                parents[id(child)] = node
        guarded = []
        cursor = announced[0]
        while id(cursor) in parents:
            cursor = parents[id(cursor)]
            if isinstance(cursor, ast.If):
                guarded.append(cursor)
        names = {
            word.id
            for test in (guard.test for guard in guarded)
            for word in ast.walk(test)
            if isinstance(word, ast.Name)
        }
        self.assertNotIn("_SC_DEBUG", names, "the refusal line is behind the debug switch")
        self.assertIn("rows", names, "the refusal is not keyed on how wide the forward is")


if __name__ == "__main__":
    unittest.main()

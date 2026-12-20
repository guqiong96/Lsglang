"""Staged engram rows are the whole forward's, so a band of them is not addressable.

``Engram.forward`` runs its lookup per super-chunk band. With scheduler staging
(``EngramRowStager``) the rows come from ``forward_batch.engram_staged_rows``: one
``[tokens * hash_cols, dim]`` set per forward, dequantized into the caller's row shape. A band
hands it the band's rows but the forward's staged set, which is the inequality
``dequant_staged`` asserts on. The site therefore runs monolithically while a forward has
staged rows.

Each check carries the control that makes it mean something:

  * the staged forward must run one whole-width pass, and the same forward with the staged
    field cleared must run the band loop (so "one pass" is staging's doing, not a broken
    harness);
  * both arms of the site must answer the same way, and the in-place one must come back with
    no NaN left in x (so every band's rows were written where they were read);
  * the kernel's row check must accept the forward's own row count and refuse a narrower
    one (so the refusal is about the count, not about the call).
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.layers import engram as engram_module
from sglang.srt.layers.attention.super_chunk_backend import (
    SuperChunkBand,
    SuperChunkPlan,
)
from sglang.srt.layers.engram import Engram, EngramEmbedding
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

DIM = 128
HASH_COLS = 2
FORWARD_ROWS = 8
BAND_ROWS = 4


def _staged(rows: int):
    """One layer's staged set: fp8 rows plus e8m0 block scales, and their copy event."""
    weight = torch.zeros(rows * HASH_COLS, DIM, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(
        rows * HASH_COLS, DIM // FP8_BLOCK_SIZE, dtype=torch.float8_e8m0fnu
    )
    event = torch.cuda.Event()
    event.record()
    return [(weight.cuda(), scale.cuda(), event)]


class _RecordingEngram:
    """Just enough of an Engram for `forward`: it records the rows each pass ran."""

    def __init__(self):
        self.passes = []

    def _forward_rows(
        self, x, hash_ids, forward_batch, *, input_ids, cp_all_tokens=False, gate_basis=None
    ):
        self.passes.append(x.shape[0])
        return torch.zeros_like(x)


class TestStagedRowsRunMonolithically(unittest.TestCase):
    def _run(self, staged, plan, inplace=False):
        host = _RecordingEngram()
        fb = SimpleNamespace(engram_staged_rows=staged)
        # NaN marks an unwritten row: the in-place arm that misses a band leaves it NaN.
        x = torch.full((FORWARD_ROWS, 1, DIM), float("nan"))
        bands = SuperChunkPlan(
            [
                SuperChunkBand(0, BAND_ROWS, None),
                SuperChunkBand(BAND_ROWS, FORWARD_ROWS, None),
            ]
        )
        with unittest.mock.patch.object(
            engram_module, "super_chunk_bands", return_value=plan or bands
        ):
            out = Engram.forward(
                host,
                x,
                torch.zeros(FORWARD_ROWS, HASH_COLS, dtype=torch.long),
                fb,
                input_ids=torch.zeros(FORWARD_ROWS, dtype=torch.long),
                inplace=inplace,
            )
        return host.passes, out

    def test_a_staged_forward_runs_one_whole_width_pass(self):
        self.assertEqual(
            self._run(_staged_cpu(), None)[0],
            [FORWARD_ROWS],
            "a forward with staged rows ran the band loop, whose lookup cannot address a "
            "band inside the forward's staged set",
        )

    def test_the_same_forward_without_staged_rows_runs_the_band_loop(self):
        """The control: the one-pass answer above comes from the staged field."""
        self.assertEqual(
            self._run(None, None)[0],
            [BAND_ROWS, BAND_ROWS],
            "the band loop is gone even where the lookup is per band's own rows",
        )

    def test_the_in_place_arm_runs_the_band_loop_and_writes_every_row(self):
        """The arm the caller takes when it replaces its residual, which is dsv4's.

        It walks the plan and copies each band back over x, so unlike the collecting arm it
        reaches super_chunk_walk -- the name that was missing its import until the first boot.
        """
        passes, out = self._run(None, None, inplace=True)
        self.assertEqual(
            passes,
            [BAND_ROWS, BAND_ROWS],
            "the in-place arm ran at something other than the band widths",
        )
        self.assertFalse(torch.isnan(out).any(), "a band left its rows of x unwritten")

    def test_the_in_place_arm_still_refuses_a_staged_forward(self):
        """The guard is in front of both arms, not only the collecting one."""
        passes, out = self._run(_staged_cpu(), None, inplace=True)
        self.assertEqual(passes, [FORWARD_ROWS])
        self.assertFalse(torch.isnan(out).any())


def _staged_cpu():
    """The staged field's shape only: the site never touches the tensors it holds."""
    return [(None, None, None)]


@unittest.skipUnless(torch.cuda.is_available(), "the gather kernel needs a card")
class TestStagedRowCheck(CustomTestCase):
    def test_the_row_check_accepts_the_forward_and_refuses_a_narrower_shape(self):
        staged = _staged(FORWARD_ROWS)
        weight, scale, event = staged[0]
        stub = SimpleNamespace(dim=DIM, mxfp4=False)
        whole = EngramEmbedding.dequant_staged(
            stub, weight, scale, event, (FORWARD_ROWS, HASH_COLS)
        )
        self.assertEqual(tuple(whole.shape), (FORWARD_ROWS, HASH_COLS, DIM))
        with self.assertRaises(AssertionError):
            EngramEmbedding.dequant_staged(
                stub, weight, scale, event, (BAND_ROWS, HASH_COLS)
            )
        self.assertEqual(
            tuple(
                EngramEmbedding.dequant_staged(
                    stub,
                    weight,
                    scale,
                    event,
                    (FORWARD_ROWS * 2, HASH_COLS),
                ).shape
            ),
            (FORWARD_ROWS * 2, HASH_COLS, DIM),
            "padding past the staged rows is the one shape the check exists to allow",
        )


if __name__ == "__main__":
    unittest.main()

"""Where the GDN scan may (and may not) be walked across a long prefill step.

The scan's chunk table costs 1 MiB per 64 rows at the qwen4-35B geometry
(Hv=32, V=K=128, bf16), so a 16384-row EXTEND asks cudaMalloc for 256 MiB in one
piece -- that allocation is what ended a 60K-prompt request in an OOM on a pair
of 15.5 GB cards (2026-12-11). Walking the step in bands makes the table
band-shaped instead.

The bands are the ones ``compute_super_chunk_token_bounds`` cuts at the inner
width the prefill schedule uses: the scan does not read the super-chunk
wrapper's plan, because that plan is off for a forward carrying spec_info, and
a spec-decode prefill needs the bands the most.

Splitting the scan is not free in general: measured on the kernel itself
(test_gdn_band_equivalence.py, 5060 Ti, T=4096/8192/16384), a cut ON a 64-row
chunk edge reproduces the single-pass output, the state and the prefix-cache
checkpoint bit for bit, while a cut BETWEEN two edges changes them (output
4.9e-4, state 4.7e-3). So the legality decisions in ``_scan_walk_bands`` are the
contract, and every one that must refuse is asserted here by name.

Pure-python: no GPU, CPU tensors only.
"""

import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    _SCAN_CHUNK,
    _SCAN_WALK_LOGGED,
)
from sglang.srt.layers.attention.super_chunk_backend import (
    _token_axis_of,
    _write_token_axis,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CHUNK = _SCAN_CHUNK


class _Backend:
    """Just the two methods under test, with the metadata they read."""

    _scan_walk_bands = GDNAttnBackend._scan_walk_bands
    _scan_walk_refused = GDNAttnBackend._scan_walk_refused

    def __init__(self, seq_lens, track_ssm_h_src=None):
        qsl = torch.zeros(len(seq_lens) + 1, dtype=torch.int32)
        qsl[1:] = torch.tensor(seq_lens, dtype=torch.int32).cumsum(0)
        self.forward_metadata = types.SimpleNamespace(
            query_start_loc=qsl,
            track_ssm_h_src=None
            if track_ssm_h_src is None
            else torch.tensor(track_ssm_h_src, dtype=torch.int32),
        )


def _fb(seq_lens, with_lens=True, tokens=None):
    return types.SimpleNamespace(
        extend_seq_lens_cpu=list(seq_lens) if with_lens else None,
        extend_num_tokens=int(sum(seq_lens)) if tokens is None else tokens,
    )


def _walk(backend, fb, rows, inner):
    sched = types.SimpleNamespace(chunked_prefill_size=inner)
    with mock.patch("sglang.srt.runtime_context.get_schedule", lambda: sched):
        return backend._scan_walk_bands(fb, rows)


class TestScanWalkBands(CustomTestCase):
    def setUp(self):
        # Both lines are deduped per process; a clean record keeps every case's own
        # line observable.
        _SCAN_WALK_LOGGED["refused"].clear()
        _SCAN_WALK_LOGGED["widest"] = 0

    def test_a_cut_on_the_chunk_grid_walks_and_covers_every_row(self):
        rows = 8 * CHUNK
        bands = _walk(_Backend([rows]), _fb([rows]), rows, 4 * CHUNK)
        self.assertIsNotNone(bands)
        self.assertEqual(bands[0][0], 0)
        self.assertEqual(bands[-1][1], rows)
        self.assertEqual(sum(hi - lo for lo, hi, _, _ in bands), rows)
        self.assertTrue(all(len(r) == 1 for _, _, r, _ in bands))

    def test_a_cut_between_chunk_edges_scans_in_one_pass(self):
        # An inner width that is not a multiple of the chunk size puts cuts
        # between chunk edges; that is the case the kernel's own numbers forbid.
        rows = 8 * CHUNK
        bands = _walk(_Backend([rows]), _fb([rows]), rows, 3 * CHUNK + CHUNK // 2)
        self.assertIsNone(bands, "a cut between two chunk edges changes the numbers")

    def test_a_request_boundary_needs_no_alignment(self):
        # Requests may start anywhere and every boundary is a cut; that must not
        # be a reason to scan the step in one pass.
        n0, n1 = 4 * CHUNK + 100, 37
        bands = _walk(_Backend([n0, n1]), _fb([n0, n1]), n0 + n1, 2 * CHUNK)
        self.assertIsNotNone(bands)
        self.assertEqual(sum(hi - lo for lo, hi, _, _ in bands), n0 + n1)

    def test_band_rows_and_cu_match_the_packed_sequence_grid(self):
        # Two requests in one step: a band's cu_seqlens counts only the rows that
        # band carries, and it names the state slots of exactly those requests.
        n0, n1 = 4 * CHUNK, 2 * CHUNK
        bands = _walk(_Backend([n0, n1]), _fb([n0, n1]), n0 + n1, 2 * CHUNK)
        self.assertIsNotNone(bands)
        got = [(r.tolist(), [int(x) for x in cu.tolist()]) for _lo, _hi, r, cu in bands]
        self.assertEqual(
            got,
            [([0], [0, 2 * CHUNK]), ([0], [0, 2 * CHUNK]), ([1], [0, 2 * CHUNK])],
        )
        self.assertEqual(sum(hi - lo for lo, hi, _, _ in bands), n0 + n1)

    def test_a_checkpoint_row_lands_in_the_band_that_holds_its_sequence_rows(self):
        # The copy reads the band whose chunk rows contain the row number, so the
        # band offsets and the metadata's row convention must be one list.
        lens = [4 * CHUNK + 32, 2 * CHUNK, 3 * CHUNK]
        rows = sum(lens)
        bands = _walk(_Backend(lens), _fb(lens), rows, 2 * CHUNK)
        self.assertIsNotNone(bands)
        starts = [0]
        for n in lens:
            starts.append(starts[-1] + n)
        by_step = [
            (i, j)
            for i, n in enumerate(lens)
            for j in range((n + CHUNK - 1) // CHUNK)
        ]
        by_band = []
        for lo, hi, rows_at, _cu in bands:
            self.assertEqual(len(rows_at), 1, "a band may not straddle two sequences")
            i = rows_at[0].item() if torch.is_tensor(rows_at[0]) else rows_at[0]
            first = (lo - starts[i]) // CHUNK
            self.assertFalse((lo - starts[i]) % CHUNK, "a cut must sit on the grid")
            by_band += [
                (i, first + j) for j in range((hi - lo + CHUNK - 1) // CHUNK)
            ]
        self.assertEqual(by_band, by_step)

    def test_a_step_that_checkpoints_from_the_chunk_table_still_walks(self):
        # A checkpoint row is a row of the table the bands tile in order, so the
        # walk carries it rather than forcing the step back into one pass.
        rows = 8 * CHUNK
        backend = _Backend([rows], track_ssm_h_src=[3])
        self.assertIsNotNone(_walk(backend, _fb([rows]), rows, 4 * CHUNK))

    def test_rows_that_disagree_with_the_batch_scan_in_one_pass(self):
        # The scan is handed a number of rows; the cuts are made on the batch's
        # own token total. If they disagree, some rows are outside every band.
        rows = 8 * CHUNK
        self.assertIsNone(
            _walk(_Backend([rows]), _fb([rows], tokens=2 * rows), rows, 4 * CHUNK),
            "rows left outside the walk would never be scanned",
        )

    def test_no_per_request_lengths_scans_in_one_pass(self):
        rows = 8 * CHUNK
        self.assertIsNone(
            _walk(_Backend([rows]), _fb([rows], with_lens=False), rows, 4 * CHUNK),
            "without the request grid a straddling cut cannot be ruled out",
        )

    def test_a_step_the_schedule_already_fits_is_todays_path_and_says_so_once(self):
        # One pass here is correct, but it must not be indistinguishable in the log
        # from a step nobody bounded: the line names the width it judged.
        rows = 8 * CHUNK
        name = "sglang.srt.layers.attention.linear.gdn_backend"
        with self.assertLogs(name, level="WARNING") as got:
            self.assertIsNone(_walk(_Backend([rows]), _fb([rows]), rows, 16 * CHUNK))
        self.assertEqual(len(got.output), 1, got.output)
        self.assertIn(f"rows={rows}", got.output[0])
        self.assertIn(f"inner={16 * CHUNK}", got.output[0])
        with self.assertNoLogs(name):
            self.assertIsNone(
                _walk(_Backend([rows]), _fb([rows]), rows, 16 * CHUNK),
                "the same width again is not news",
            )

    def test_no_chunked_prefill_size_scans_in_one_pass(self):
        rows = 8 * CHUNK
        self.assertIsNone(
            _walk(_Backend([rows]), _fb([rows]), rows, 0),
            "with no inner width there is nothing to place a cut on",
        )


class TestBandRowsLandWhereTheStepsRowsAre(CustomTestCase):
    """The bands write one buffer, so the addressing must be exact.

    The alternative -- collect each band's output and concatenate -- holds the
    step's output twice over, which at 32768 rows is 512 MiB on this geometry.
    """

    def _tile(self, src, bands):
        axis = _token_axis_of(src)
        dst = torch.full_like(src, float("nan"))
        for lo, hi in bands:
            _write_token_axis(dst, src.narrow(axis, lo, hi - lo), lo)
        return dst

    def test_bands_tiled_into_one_buffer_are_the_step_row_for_row(self):
        whole = torch.randn(512, 8)
        for src in (whole, whole.unsqueeze(0)):
            for bands in ([(0, 256), (256, 448), (448, 512)], [(0, 64), (64, 512)]):
                with self.subTest(shape=tuple(src.shape), bands=bands):
                    self.assertTrue(
                        torch.equal(self._tile(src, bands), src),
                        "a row that lands anywhere but its own offset changes a number",
                    )

    def test_a_row_written_at_another_offset_is_a_different_result(self):
        whole = torch.randn(512, 8)
        axis = _token_axis_of(whole)
        right = whole.clone()
        wrong = whole.clone()
        _write_token_axis(wrong, whole.narrow(axis, 256, 256), 0)
        self.assertTrue(torch.equal(right, whole), "the untouched copy is the control")
        self.assertFalse(
            torch.equal(wrong, whole),
            "the tiling above must be able to fail by putting rows in the wrong band",
        )


if __name__ == "__main__":
    unittest.main()

"""The sparse-prefill workspace must grow in buckets, not one address per request.

A 250K prefill on a 3090 died asking for 86 MiB while 1.07 GiB sat reserved but
unallocated: each longer request replaced every exact-sized workspace, and every
freed block left a hole. Bucketed capacity keeps the address stable while the
context grows inside a bucket.

    python -m pytest test/registered/unit/layers/attention/ -k workspace_buckets -v
"""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.attention.dsv4 import sparse_prefill_utils as spu
from sglang.srt.model_executor import step_streams

ROW_BYTES = spu.WORKSPACE_DIM * torch.bfloat16.itemsize
BUCKET_ROWS = spu._WORKSPACE_BUCKET_BYTES // ROW_BYTES


class TestWorkspaceBuckets(unittest.TestCase):
    def setUp(self):
        self.buf = spu.SparsePrefillKVBuffer(torch.device("cpu"), "workspace_buckets")

    def _allocs(self):
        """Count the workspace allocations made inside the test's with-block."""
        calls = []
        real = torch.empty

        def spy(*args, **kwargs):
            calls.append(args)
            return real(*args, **kwargs)

        cm = mock.patch.object(torch, "empty", spy)
        return calls, cm

    def test_growing_inside_a_bucket_never_moves_the_buffer(self):
        first = self.buf.get(BUCKET_ROWS // 2)
        addr = first.data_ptr()
        grown = self.buf.get(BUCKET_ROWS // 2 + 500)
        self.assertEqual(
            addr, grown.data_ptr(), "a same-bucket growth moved the buffer"
        )
        self.assertGreaterEqual(self.buf._buffer.shape[0], BUCKET_ROWS // 2 + 500)
        self.assertEqual(
            0, self.buf._buffer.shape[0] % BUCKET_ROWS, "capacity is not a whole bucket"
        )

    def test_the_first_reserve_already_rounds_to_a_bucket(self):
        self.buf.get(1)
        self.assertEqual(BUCKET_ROWS, self.buf._buffer.shape[0])

    def test_capacity_never_shrinks_and_moves_only_on_a_new_bucket(self):
        self.buf.get(3 * BUCKET_ROWS)
        addr_big = self.buf._buffer.data_ptr()
        small = self.buf.get(10)
        self.assertEqual(
            addr_big, small.data_ptr(), "a smaller request freed the workspace"
        )
        self.assertEqual(3 * BUCKET_ROWS, self.buf._buffer.shape[0])

    def test_a_longer_request_ladder_allocates_buckets_not_steps(self):
        rows = list(range(BUCKET_ROWS // 2, 8 * BUCKET_ROWS, BUCKET_ROWS // 3))
        calls, cm = self._allocs()
        with cm:
            for n in rows:
                self.buf.get(n)
        self.assertEqual(
            len(calls), 8, "the ladder should allocate once per bucket crossed"
        )
        # Must-fail control: with the bucket folded to one row the same ladder
        # reallocates at EVERY step, which is the churn that fragmented the pool.
        self.buf = spu.SparsePrefillKVBuffer(
            torch.device("cpu"), "workspace_buckets_control"
        )
        calls2, cm2 = self._allocs()
        with cm2, mock.patch.object(spu, "_WORKSPACE_BUCKET_BYTES", ROW_BYTES):
            for n in rows:
                self.buf.get(n)
        self.assertEqual(len(calls2), len(rows))

    def test_growth_that_moves_the_buffer_invalidates_the_filled_head(self):
        head = ("layer", 3)
        out, filled = self.buf.get_with_head(BUCKET_ROWS // 2, head)
        self.assertFalse(filled)
        out[:10].fill_(1.0)
        out, filled = self.buf.get_with_head(BUCKET_ROWS // 2, head)
        self.assertTrue(filled, "the same head at the same address must not refill")
        out, filled = self.buf.get_with_head(2 * BUCKET_ROWS, head)
        self.assertFalse(filled, "a moved buffer cannot still claim its head rows")

    def test_a_dtype_switch_replaces_the_buffer_whatever_the_bucket_says(self):
        self.buf.get(4, torch.float32)
        cap32 = self.buf._buffer.shape[0]
        out = self.buf.get(4, torch.bfloat16)
        self.assertEqual(torch.bfloat16, out.dtype)
        # Same row count, new dtype: the dtype rule must allocate even though the
        # bucket (in bytes) says the capacity already fits.
        self.assertEqual(cap32 * 2048 // ROW_BYTES, self.buf._buffer.shape[0])


class TestWorkspacePromise(unittest.TestCase):
    def setUp(self):
        step_streams.reset_step_streams()

    def tearDown(self):
        step_streams.reset_step_streams()

    def test_growth_prices_the_capacity_it_just_allocated(self):
        buf = spu.SparsePrefillKVBuffer(torch.device("cpu"), "probe_workspace")
        buf.get(1)
        self.assertEqual(
            step_streams._CAPS["probe_workspace"], BUCKET_ROWS * ROW_BYTES
        )
        buf.get(3 * BUCKET_ROWS)
        self.assertEqual(
            step_streams._CAPS["probe_workspace"], 3 * BUCKET_ROWS * ROW_BYTES
        )
        buf.get(10)
        self.assertEqual(
            step_streams._CAPS["probe_workspace"],
            3 * BUCKET_ROWS * ROW_BYTES,
            "a smaller request must not reprice the stream",
        )

    def test_an_unallocated_workspace_promises_nothing(self):
        # The must-fail control: a declaration at construction would price bytes
        # that were never allocated.
        spu.SparsePrefillKVBuffer(torch.device("cpu"), "quiet_workspace")
        self.assertNotIn("quiet_workspace", step_streams._CAPS)


if __name__ == "__main__":
    unittest.main()

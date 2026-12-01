"""One sequence's row slices must not be copied before scoring.

`_get_pruned_states` gathers, per sequence, the rows that need input logprobs
and then joins them. With one sequence the list has one element, and
``torch.cat`` of a one-element list still allocates and copies the whole thing.
On DeepSeek-V4.1 the packed aux hidden states are ``[rows, 3 * 5120]`` bf16, so a
10,281-row prompt-logprob prefill asked for 302 MiB in a single block while the
forward had ~200 MiB left, and the engine died in this join rather than in the
scoring loop it was blamed for.

The checks below are the ones that make the saving real:

  * a single slice comes back as the same storage (no copy) and mutating the
    source is visible through the result -- that visibility IS the proof;
  * two slices are still concatenated, in order, with the same values as cat;
  * the control flips the one-element case to the old behaviour (copy) and must
    lose the identity, so "no copy" is not a claim that holds for any code.
"""

import unittest

import torch

from sglang.srt.layers.logits_processor import _join_row_slices
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _rows(n: int, width: int = 16) -> torch.Tensor:
    return torch.arange(n * width, dtype=torch.float32).reshape(n, width)


class TestJoinRowSlices(CustomTestCase):
    def test_a_single_slice_is_handed_back_without_copying(self):
        src = _rows(8)
        joined = _join_row_slices([src])

        self.assertIs(joined, src, "the one-element case must not allocate")
        self.assertEqual(joined.data_ptr(), src.data_ptr())
        self.assertEqual(joined.shape, src.shape)

    def test_mutating_the_source_shows_through_a_single_slice(self):
        # Stronger than a pointer comparison: it can only pass if nothing copied.
        src = _rows(8)
        joined = _join_row_slices([src])
        src[3, 5] = -1.0
        self.assertEqual(joined[3, 5].item(), -1.0)

    def test_two_slices_are_still_concatenated_in_order(self):
        a, b = _rows(3), _rows(5) + 1000.0
        joined = _join_row_slices([a, b])
        self.assertEqual(joined.shape[0], 8)
        self.assertTrue(torch.equal(joined, torch.cat([a, b])))
        self.assertNotEqual(joined.data_ptr(), a.data_ptr())

    def test_control_copying_the_single_slice_loses_the_identity(self):
        # The old behaviour, expressed as the control: if the join copied, the
        # identity and the write-through above would both fail.
        src = _rows(8)
        copied = torch.cat([src])
        self.assertIsNot(copied, src)
        self.assertNotEqual(copied.data_ptr(), src.data_ptr())
        src[3, 5] = -1.0
        self.assertNotEqual(copied[3, 5].item(), -1.0)


if __name__ == "__main__":
    unittest.main()

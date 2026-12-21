"""The v41 indexer's score tiles join the step census at the budget they chunk by.

A budget folded into a chunk size but never declared is the census's blind spot:
the promise reads smaller than the step, which is how a long prefill passes boot
and dies deep into a prompt.
"""

import unittest
from unittest import mock

from sglang.srt.layers.attention.dsv4.v41_indexer import scoring
from sglang.srt.model_executor import step_streams


class TestScoreTilePromise(unittest.TestCase):
    def setUp(self):
        step_streams.reset_step_streams()

    def tearDown(self):
        step_streams.reset_step_streams()

    def test_the_deepgemm_site_declares_the_budget_it_tiles_by(self):
        budgets = []

        def spy(**kwargs):
            budgets.append(kwargs["budget_bytes"])
            return iter(())

        with mock.patch.object(
            scoring, "_free_memory_budget_bytes", return_value=64 << 20
        ), mock.patch.object(
            scoring, "flat_index_logits_tiles", side_effect=spy
        ):
            list(scoring.score_tiles(mock.MagicMock(), (None, None)))
        self.assertTrue(budgets)
        self.assertEqual(
            step_streams._CAPS["v41_deepgemm_score_tiles"], budgets[0]
        )

    def test_a_declared_budget_prices_the_value_it_returns(self):
        self.assertEqual(
            scoring._declared_score_budget("probe_scores", 3 << 20), 3 << 20
        )
        self.assertEqual(step_streams._CAPS["probe_scores"], 3 << 20)


if __name__ == "__main__":
    unittest.main()

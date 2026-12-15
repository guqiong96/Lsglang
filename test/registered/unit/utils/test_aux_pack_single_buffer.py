"""Packing a forward's aux captures must cost one buffer, not two.

The list form's second copy, the cat beside the K captures it reads, is what died at 250K.
"""

import unittest
from pathlib import Path

import torch

from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStateList,
    AuxHiddenStatePacker,
    pack_aux_hidden_states,
)

ROWS, CAPTURES, HIDDEN = 256, 8, 4096


def _captures(rows=ROWS, count=CAPTURES, hidden=HIDDEN, device=None):
    return [
        torch.full((rows, hidden), float(i + 1), dtype=torch.bfloat16, device=device)
        for i in range(count)
    ]


class TestAuxPackSingleBuffer(unittest.TestCase):
    def test_both_forms_pack_to_the_same_bytes(self):
        states = _captures(rows=16)
        expected = torch.cat(states, dim=-1)
        for collector in (
            AuxHiddenStateList(),
            AuxHiddenStatePacker(CAPTURES),
        ):
            for state in states:
                collector.capture(state)
            torch.testing.assert_close(
                pack_aux_hidden_states(collector), expected, rtol=0, atol=0
            )

    @unittest.skipUnless(torch.cuda.is_available(), "needs a device to measure a peak")
    def test_the_packer_peak_is_below_the_list_peak(self):
        # The list form is the control: it must cost more, or this test proves
        # nothing about which copy the pool could not find room for.
        states = _captures(device="cuda")

        def peak(form):
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            collector = form()
            for state in states:
                collector.capture(state)
            packed = pack_aux_hidden_states(collector)
            high_water = torch.cuda.max_memory_allocated() - base
            del packed, collector
            return high_water

        list_peak = peak(lambda: AuxHiddenStateList())
        packer_peak = peak(lambda: AuxHiddenStatePacker(CAPTURES))
        pack_bytes = ROWS * CAPTURES * HIDDEN * 2
        self.assertLessEqual(packer_peak, pack_bytes, "one copy of the pack, no more")
        self.assertGreater(list_peak, packer_peak, f"{list_peak} vs {packer_peak}")


class TestQwen4AuxCollectorChoice(unittest.TestCase):
    def _model(self):
        from sglang.srt.models.qwen4_exp import Qwen4ExpModel

        model = Qwen4ExpModel.__new__(Qwen4ExpModel)
        model.layers_to_capture = [1, 2, 3]
        return model

    def test_a_decode_graphs_own_buffer_still_wins(self):
        # Replay writes to the address the graph recorded, so the batch's buffer
        # is used whenever it exists.
        model = self._model()
        buffer = torch.zeros((4, 3 * 8))

        class _Batch:
            aux_hidden_states_buffer = buffer

        collector = model._aux_collector(_Batch())
        for _ in range(3):
            collector.capture(torch.ones((4, 8)))
        self.assertEqual(buffer.data_ptr(), collector.finalize().data_ptr())

    def test_the_eager_path_packs_without_a_reserved_area(self):
        # The pack takes its geometry from the captures, because no row cap belongs
        # here: boot warmup sweeps prefill shapes wider than the chunk size.
        model = self._model()

        class _Batch:
            aux_hidden_states_buffer = None

        collector = model._aux_collector(_Batch())
        for _ in range(3):
            collector.capture(torch.ones((12, 8)))
        packed = pack_aux_hidden_states(collector)
        self.assertEqual((12, 24), tuple(packed.shape))

    def test_the_forward_packs_before_it_returns(self):
        path = (
            Path(__file__).resolve().parents[4]
            / "python"
            / "sglang"
            / "srt"
            / "models"
            / "qwen4_exp.py"
        )
        source = path.read_text()
        self.assertIn("self._aux_collector(forward_batch)", source)
        self.assertIn("pack_aux_hidden_states(aux_hidden_states)", source)
        self.assertNotIn(
            "aux_hidden_states = AuxHiddenStateList()",
            source,
            "the list collector is what doubled the pack's peak",
        )


if __name__ == "__main__":
    unittest.main()

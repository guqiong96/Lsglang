"""What packing a forward's aux captures is allowed to cost.

A 250K prefill died twice in this path: once in the list form's second copy (the
cat beside the K captures it reads), and once in the pack allocating per forward
under a pool that keeps almost nothing free.
"""

import unittest
from pathlib import Path
from unittest import mock

import torch

from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStateList,
    AuxHiddenStatePacker,
    pack_aux_hidden_states,
)

ROWS, CAPTURES, HIDDEN = 256, 8, 4096
PACK_BYTES = ROWS * CAPTURES * HIDDEN * 2


def _captures(rows=ROWS, count=CAPTURES, hidden=HIDDEN, device=None):
    return [
        torch.full((rows, hidden), float(i + 1), dtype=torch.bfloat16, device=device)
        for i in range(count)
    ]


def _cuda_peak(action):
    """Device bytes the action takes, with the allocator's cached blocks emptied
    first so a reused block cannot hide an allocation."""
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = action()
    return torch.cuda.max_memory_allocated() - base, result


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
        list_peak, _ = _cuda_peak(
            lambda: _pack_into(AuxHiddenStateList(), states)
        )
        packer_peak, _ = _cuda_peak(
            lambda: _pack_into(AuxHiddenStatePacker(CAPTURES), states)
        )
        self.assertLessEqual(packer_peak, PACK_BYTES, "one copy of the pack, no more")
        self.assertGreater(list_peak, packer_peak, f"{list_peak} vs {packer_peak}")


def _pack_into(collector, states):
    for state in states:
        collector.capture(state)
    return pack_aux_hidden_states(collector)


class TestAuxPackArea(unittest.TestCase):
    """The standing area: one reservation, no per-forward pack allocation."""

    @unittest.skipUnless(torch.cuda.is_available(), "a reservation is device memory")
    def test_packing_into_the_area_allocates_nothing(self):
        area = torch.empty((ROWS, CAPTURES * HIDDEN), dtype=torch.bfloat16, device="cuda")
        states = _captures(device="cuda")
        peak, packed = _cuda_peak(
            lambda: _pack_into(AuxHiddenStatePacker(CAPTURES, area=area), states)
        )
        self.assertEqual(0, peak, "the pack must land in the area, not in new bytes")
        self.assertEqual(area.data_ptr(), packed.data_ptr())
        self.assertEqual((ROWS, CAPTURES * HIDDEN), tuple(packed.shape))

    @unittest.skipUnless(torch.cuda.is_available(), "a reservation is device memory")
    def test_a_narrower_forward_packs_into_a_view_of_the_same_area(self):
        area = torch.empty((ROWS, CAPTURES * HIDDEN), dtype=torch.bfloat16, device="cuda")
        states = _captures(rows=ROWS // 4, device="cuda")
        peak, packed = _cuda_peak(
            lambda: _pack_into(AuxHiddenStatePacker(CAPTURES, area=area), states)
        )
        self.assertEqual(0, peak)
        self.assertEqual((ROWS // 4, CAPTURES * HIDDEN), tuple(packed.shape))
        self.assertEqual(area.data_ptr(), packed.data_ptr())
        torch.testing.assert_close(packed, torch.cat(states, dim=-1), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "a reservation is device memory")
    def test_a_wider_forward_than_the_area_is_refused(self):
        # The area is as wide as one forward is allowed to be, so a forward that
        # outgrows it is a broken width promise, not a reason to allocate.
        area = torch.empty((ROWS, CAPTURES * HIDDEN), dtype=torch.bfloat16, device="cuda")
        states = _captures(rows=ROWS + 1, device="cuda")
        collector = AuxHiddenStatePacker(CAPTURES, area=area)
        with self.assertRaises(RuntimeError):
            collector.capture(states[0])

    @unittest.skipUnless(torch.cuda.is_available(), "a reservation is device memory")
    def test_a_mismatched_area_width_is_refused(self):
        area = torch.zeros((ROWS, CAPTURES * HIDDEN + 8), dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(ValueError):
            _pack_into(AuxHiddenStatePacker(CAPTURES, area=area), _captures(device="cuda"))

    @unittest.skipUnless(torch.cuda.is_available(), "the census prices device bytes")
    def test_standing_storage_is_priced_once(self):
        from sglang.srt.model_executor.step_streams import (
            reset_step_streams,
            step_stream_terms,
        )

        def terms(form):
            reset_step_streams()
            try:
                _pack_into(form(), _captures(rows=16, device="cuda"))
                return {
                    name: value
                    for name, value in step_stream_terms()
                    if name.startswith("aux_hidden")
                }
            finally:
                reset_step_streams()

        area = torch.empty((ROWS, CAPTURES * HIDDEN), dtype=torch.bfloat16, device="cuda")
        # The census prices a step's streams at the width of one forward, which a
        # unit test has not published; the terms themselves are what is asserted.
        with mock.patch(
            "sglang.srt.model_executor.step_streams.step_rows", return_value=ROWS
        ):
            standing = terms(lambda: AuxHiddenStatePacker(CAPTURES, area=area))
            allocating = terms(lambda: AuxHiddenStatePacker(CAPTURES))
        self.assertEqual({}, standing, "reserved bytes are charged where they are reserved")
        self.assertTrue(allocating, "an unreserved pack is a step-held stream")


class TestQwen4AuxCollectorChoice(unittest.TestCase):
    def _model(self):
        from sglang.srt.models.qwen4_exp import Qwen4ExpModel

        model = Qwen4ExpModel.__new__(Qwen4ExpModel)
        model.layers_to_capture = [1, 2, 3]
        model.aux_pack_area = None

        class _Config:
            hidden_size = 8

        model.config = _Config()
        return model

    class _NoBuffer:
        aux_hidden_states_buffer = None

    def test_a_decode_graphs_own_buffer_still_wins(self):
        # Replay writes to the address the graph recorded, so the batch's buffer
        # is used whenever it exists, area or not.
        model = self._model()
        model.aux_pack_area = torch.zeros((16, 3 * 8))
        buffer = torch.zeros((4, 3 * 8))

        class _Batch:
            aux_hidden_states_buffer = buffer

        collector = model._aux_collector(_Batch())
        for _ in range(3):
            collector.capture(torch.ones((4, 8)))
        self.assertEqual(buffer.data_ptr(), collector.finalize().data_ptr())

    def test_the_reserved_area_is_what_an_eager_forward_packs_into(self):
        model = self._model()
        model.aux_pack_area = area = torch.zeros((16, 3 * 8))
        collector = model._aux_collector(self._NoBuffer())
        for _ in range(3):
            collector.capture(torch.ones((12, 8)))
        packed = pack_aux_hidden_states(collector)
        self.assertEqual((12, 24), tuple(packed.shape))
        self.assertEqual(area.data_ptr(), packed.data_ptr())

    def test_without_an_area_the_pack_still_gets_its_geometry_from_the_captures(self):
        # Two-batch overlap and EAGLE3 reserve nothing, so this form has to work;
        # no row cap belongs here, as boot warmup sweeps wider than the chunk.
        model = self._model()
        collector = model._aux_collector(self._NoBuffer())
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


class TestRunnerReservation(unittest.TestCase):
    """The reservation must size the area by the width of one forward, which is
    not the chunk size: boot warmup runs forwards wider than the chunk."""

    def _runner(self, model):
        from sglang.srt.model_executor.model_runner import ModelRunner

        runner = ModelRunner.__new__(ModelRunner)
        runner.model = model
        runner.is_draft_worker = False
        runner.device = "cuda" if torch.cuda.is_available() else "cpu"
        runner.model_config = mock.Mock(dtype=torch.bfloat16)
        runner.server_args = mock.Mock(enable_two_batch_overlap=False)
        runner.spec_aux_config = mock.Mock(
            dflash_use_aux_hidden_state=True, dflash_target_layer_ids=[1, 2, 3]
        )
        return runner

    def test_the_reserved_rows_are_the_forward_width(self):
        seen = {}

        class _Model:
            def reserve_aux_pack_area(self, *, layer_ids, rows, dtype, device):
                seen["rows"] = rows
                seen["width"] = len(layer_ids) * 8
                return 0

        runner = self._runner(_Model())
        # The control: the chunk size is the value that made the first version of
        # this reservation die at boot, because warmup runs wider forwards.
        runner.server_args = mock.Mock(
            enable_two_batch_overlap=False, chunked_prefill_size=4096
        )
        with mock.patch(
            "sglang.srt.model_executor.step_streams.step_rows", return_value=32768
        ):
            runner.maybe_reserve_aux_pack_area()
        self.assertEqual(32768, seen["rows"])
        self.assertEqual(24, seen["width"])

    def test_two_batch_overlap_leaves_the_pack_per_forward(self):
        calls = []

        class _Model:
            def reserve_aux_pack_area(self, **kwargs):
                calls.append(kwargs)
                return 0

        runner = self._runner(_Model())
        runner.server_args = mock.Mock(enable_two_batch_overlap=True)
        runner.maybe_reserve_aux_pack_area()
        self.assertEqual([], calls)

    def test_a_model_without_capture_does_not_reserve(self):
        runner = self._runner(object())
        runner.maybe_reserve_aux_pack_area()

    def test_the_runner_finds_the_hook_on_the_model_it_holds(self):
        # The runner holds the outer model and the packer lives on the inner one,
        # so a hook on the inner class alone is a reservation that never runs.
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

        self.assertIsNotNone(
            getattr(Qwen4ExpForConditionalGeneration, "reserve_aux_pack_area", None)
        )


if __name__ == "__main__":
    unittest.main()

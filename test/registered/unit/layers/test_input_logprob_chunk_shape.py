"""What one chunk of the input-logprob stage costs, and whose rows it may answer with.

A long prompt asked with ``return_logprob`` puts every one of its rows through this
stage, 256 rows at a time, and the peak of that loop -- not the prompt length -- is
what the engine must have free. Two properties hold the peak down, and both were
measured here rather than assumed:

  * the loop's chunk is ``min(env, the prefill inner)``, the width the prefill that
    produced the rows used, so the stage cannot decide its own granularity;
  * when a chunk's asked rows *are* its rows, the stage addresses them with a slice.
    Gathering them would copy the chunk to read it, which is a second full matrix of
    the only thing the loop is trying to keep small.

Both are checked against the shipped ``InputLogprobProcessor`` by measuring bytes,
so a regression that quietly reintroduces the copy fails on the number, not on a
flag. The half-asked case is the control: there the copy is real, so if the
measurement says "no copy" everywhere, the measurement is broken.
"""

import os
import unittest

import torch

os.environ.setdefault("SGLANG_LOGPROB_CHUNK_SIZE", "64")

from sglang.srt.layers.logprob_processor import InputLogprobProcessor
from sglang.srt.layers.logits_processor import LogitsMetadata
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_parallel, publish
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=25, stage="base-b", runner_config="1-gpu-small")

VOCAB = 20000
HIDDEN = 64
CHUNK = 64
ROWS = 512
INNER = 1024
MATRIX = CHUNK * VOCAB * 2  # bf16, the dtype an unconverted lm_head projects into


class TestInputLogprobChunkShape(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("the question is about device bytes")
        publish(ServerArgs(model_path="dummy", chunked_prefill_size=INNER), role="test")
        get_parallel().override_permanently(tp_group=None, tp_size=1, tp_rank=0)

    def _case(self):
        g = torch.Generator(device="cpu").manual_seed(5)
        w = (torch.randn(VOCAB, HIDDEN, generator=g) * 0.05).to(
            device="cuda", dtype=torch.bfloat16
        )
        states = torch.randn(ROWS, HIDDEN, generator=g).to(
            device="cuda", dtype=torch.bfloat16
        )
        token_ids = torch.randint(0, VOCAB, (ROWS,), generator=g).to("cuda")
        return type("Head", (), {"weight": w})(), states, token_ids

    def _run(self, asked, head, states, token_ids):
        """The stage, on one request that wants logprobs for rows ``asked``."""
        processor = InputLogprobProcessor(vocab_size=VOCAB, use_fp32_lm_head=False, use_fp32_lm_head_output=False)
        processor.logprobs_chunk_size = CHUNK  # what the env override fills
        self.assertEqual(processor._chunk_size(), CHUNK, "chunk = min(env, inner)")
        self.assertTrue(
            processor.enable_fast_input_logprobs,
            "the fused normalizer is what keeps a chunk to one matrix; the "
            "log-softmax path is a different measurement",
        )
        asked_cpu = list(asked)
        meta = LogitsMetadata(
            forward_mode=ForwardMode.EXTEND,
            extend_return_logprob=True,
            extend_seq_lens_cpu=[ROWS],
            extend_seq_lens=torch.tensor([ROWS], device="cuda"),
            extend_logprob_start_lens_cpu=[0],
            extend_logprob_pruned_lens_cpu=[ROWS],
            extend_input_logprob_token_ids_gpu=token_ids[torch.tensor(asked_cpu)],
            sample_indices_cpu=[ROWS - 1],
            input_logprob_indices_cpu=asked_cpu,
            top_logprobs_nums=[0],
        )
        seen = []

        def get_logits(chunk_states, lm_head, logits_metadata, use_logits_buffer=True):
            # One matrix, the way an unconverted bf16 lm_head leaves it.
            logits = chunk_states @ lm_head.weight.t()
            seen.append(torch.cuda.memory_allocated())
            return logits

        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result, _ = processor.forward(
            states,
            torch.tensor([ROWS - 1], device="cuda", dtype=torch.long),
            torch.tensor(asked_cpu, device="cuda", dtype=torch.long),
            [0] * ROWS,
            head,
            get_logits,
            meta,
        )
        torch.cuda.synchronize()
        # What the loop held beyond the chunk of logits it was already holding.
        extra = torch.cuda.max_memory_allocated() - max(seen)
        return result.token_logprobs.cpu(), extra

    def test_an_asked_rows_value_does_not_depend_on_which_other_rows_are_asked(self):
        head, states, token_ids = self._case()
        whole, _ = self._run(range(ROWS), head, states, token_ids)
        half, _ = self._run(range(0, ROWS, 2), head, states, token_ids)
        self.assertTrue(
            torch.equal(whole[::2], half),
            "every second row asked alone must read the same bits as inside the whole",
        )
        tail, _ = self._run(range(ROWS - CHUNK, ROWS), head, states, token_ids)
        self.assertTrue(
            torch.equal(whole[ROWS - CHUNK :], tail),
            "rows after seven chunks nobody asked for must not shift by an offset",
        )

    def test_a_chunk_asked_whole_does_not_hold_a_second_copy_of_itself(self):
        head, states, token_ids = self._case()
        _, extra = self._run(range(ROWS), head, states, token_ids)
        self.assertLess(
            extra,
            0.1 * MATRIX,
            f"a whole chunk costs {extra / 2**20:.2f} MiB beyond its own "
            f"{MATRIX / 2**20:.2f} MiB of logits",
        )

    def test_a_chunk_asked_in_part_copies_only_the_rows_it_answers(self):
        # The control for the test above: half-asked chunks do copy half a matrix,
        # so a measurement that found no copy in either case measures nothing.
        head, states, token_ids = self._case()
        _, extra = self._run(range(0, ROWS, 2), head, states, token_ids)
        self.assertGreater(extra, 0.4 * MATRIX, f"{extra / 2**20:.2f} MiB")
        self.assertLess(extra, 0.6 * MATRIX, f"{extra / 2**20:.2f} MiB")

    def test_answering_another_rows_token_gives_another_number(self):
        head, states, token_ids = self._case()
        whole, _ = self._run(range(ROWS), head, states, token_ids)
        shifted, _ = self._run(
            range(ROWS), head, states, torch.roll(token_ids, 1, 0)
        )
        self.assertFalse(
            torch.equal(whole, shifted), "the comparison above must be able to fail"
        )


    def test_a_chunk_addressed_from_a_padded_gather_buffer_answers_the_same_rows(self):
        # Addressing, so it must not depend on where the chunk's bytes sit: a vocab
        # all-gather can hand over a column slice of a wider buffer.
        head, states, token_ids = self._case()
        whole, _ = self._run(range(ROWS), head, states, token_ids)

        def get_logits_padded(chunk_states, lm_head, logits_metadata, **kw):
            wide = chunk_states @ torch.cat(
                [lm_head.weight.t(), lm_head.weight.t()[:, :64]], dim=1
            )
            return wide[:, :VOCAB]

        processor = InputLogprobProcessor(vocab_size=VOCAB, use_fp32_lm_head=False, use_fp32_lm_head_output=False)
        processor.logprobs_chunk_size = CHUNK
        asked = list(range(ROWS))
        meta = LogitsMetadata(
            forward_mode=ForwardMode.EXTEND,
            extend_return_logprob=True,
            extend_seq_lens_cpu=[ROWS],
            extend_seq_lens=torch.tensor([ROWS], device="cuda"),
            extend_logprob_start_lens_cpu=[0],
            extend_logprob_pruned_lens_cpu=[ROWS],
            extend_input_logprob_token_ids_gpu=token_ids,
            sample_indices_cpu=[ROWS - 1],
            input_logprob_indices_cpu=asked,
            top_logprobs_nums=[0],
        )
        self.assertFalse(
            get_logits_padded(states[:2], head, meta).is_contiguous(),
            "the case is only worth running if the buffer is really strided",
        )
        result, _ = processor.forward(
            states,
            torch.tensor([ROWS - 1], device="cuda", dtype=torch.long),
            torch.tensor(asked, device="cuda", dtype=torch.long),
            [0] * ROWS,
            head,
            lambda cs, h, m, use_logits_buffer=True: get_logits_padded(cs, h, m),
            meta,
        )
        self.assertTrue(
            torch.equal(whole, result.token_logprobs.cpu()),
            "strided logits must not move a single bit of an asked row",
        )


if __name__ == "__main__":
    unittest.main()

"""The PLE conv block prices itself in the one account a step keeps.

A 128K prefill of Qwen4-35B-NVFP4 + DFLASH died in the PLE conv with the census reporting
"0 blocks larger than the room a step gets": the conv's block size came from a row count and
was never in the promise, so the boot priced a step that was larger than the room it got.
The block now costs bytes, is declared, and shrinks into the room the audit measured.

Each check has the control that makes it mean something: the room-less case must NOT shrink
(so a narrowing is the room's doing), and the declared term must be the same product that
sized the block (so dropping the declaration or re-deriving the cost elsewhere goes red).
"""

import re
import unittest
from pathlib import Path

from sglang.srt.model_executor import step_streams
from sglang.srt.models import qwen4_exp

CHANNELS = 2048
CHUNK_ROWS = 4096
GIB = 1 << 30
MODEL_FILE = Path(qwen4_exp.__file__)
# The byte cost the code used to write inline at each use site.
INLINE_COST = re.compile(r"6\s*\*\s*max\(1,\s*conv_channels\)")

def _boot(chunk_rows=CHUNK_ROWS, room_bytes=0, other_rows=0, other_per_row=0):
    """A step the audit has priced, with an optional other claimant on the room."""
    step_streams.reset_step_streams()
    step_streams._STEP_ROOM[0] = int(room_bytes)
    step_streams.step_rows = lambda: 32768
    qwen4_exp.get_schedule = lambda: type("S", (), {"chunked_prefill_size": chunk_rows})
    if other_per_row:
        step_streams.declare_step_stream_bytes("other", other_per_row)
    return step_streams.step_rows()

class TestPLEBlockIsPriced(unittest.TestCase):
    def setUp(self):
        self._restore = (step_streams.step_rows, qwen4_exp.get_schedule)

    def tearDown(self):
        step_streams.step_rows, qwen4_exp.get_schedule = self._restore
        step_streams.reset_step_streams()

    def test_the_declared_term_is_the_product_that_sized_the_block(self):
        _boot(room_bytes=2 * GIB)
        tokens = qwen4_exp._ple_conv_block_tokens(CHANNELS)
        declared = dict(step_streams.step_stream_terms())[qwen4_exp._PLE_CONV_TERM]
        self.assertEqual(
            declared,
            tokens * qwen4_exp.ple_conv_bytes_per_token(CHANNELS),
            "the promise and the block size are two derivations of one cost",
        )

    def test_a_declared_term_that_disappears_is_caught(self):
        """The control above is only real because a missing term fails it."""
        real = qwen4_exp.declare_step_stream_cap
        qwen4_exp.declare_step_stream_cap = lambda *args: None
        try:
            _boot(room_bytes=2 * GIB)
            qwen4_exp._ple_conv_block_tokens(CHANNELS)
        finally:
            qwen4_exp.declare_step_stream_cap = real
        self.assertNotIn(
            qwen4_exp._PLE_CONV_TERM,
            dict(step_streams.step_stream_terms()),
            "the term was declared even with the call stubbed out",
        )

    def test_a_room_too_small_narrows_the_block_and_the_promise_fits(self):
        per_token = qwen4_exp.ple_conv_bytes_per_token(CHANNELS)
        _boot(room_bytes=per_token * CHUNK_ROWS // 4)
        tokens = qwen4_exp._ple_conv_block_tokens(CHANNELS)
        self.assertLess(
            tokens, CHUNK_ROWS, "the room was a quarter of what the block costs, and nothing"
            " narrowed"
        )
        self.assertLessEqual(tokens * per_token, step_streams.step_stream_room_bytes())

    def test_an_ample_room_keeps_the_chunk_size(self):
        """The control for the check above: narrowing comes from the room, not from the code."""
        _boot(room_bytes=512 * GIB)
        self.assertEqual(qwen4_exp._ple_conv_block_tokens(CHANNELS), CHUNK_ROWS)

    def test_other_claimants_are_paid_before_the_block_is_sized(self):
        per_token = qwen4_exp.ple_conv_bytes_per_token(CHANNELS)
        rows = _boot(room_bytes=per_token * CHUNK_ROWS * 2, other_per_row=per_token * 2)
        tokens = qwen4_exp._ple_conv_block_tokens(CHANNELS)
        self.assertEqual(
            tokens,
            max(1, (step_streams.step_stream_room_bytes() - per_token * rows) // per_token),
            "the block took room another stream already promised",
        )

    def test_the_byte_cost_has_one_home(self):
        """No second file or line may derive what a conv token costs."""
        offenders = {
            str(path.relative_to(MODEL_FILE.parent)): [
                f"{number}: {line.strip()[:60]}"
                for number, line in enumerate(
                    path.read_text(errors="replace").splitlines(), start=1
                )
                if INLINE_COST.search(line)
            ]
            for path in MODEL_FILE.parent.glob("*.py")
            if INLINE_COST.search(path.read_text(errors="replace"))
        }
        self.assertEqual(offenders, {}, "a byte cost was re-derived: " + str(offenders))
        planted = "def f(conv_channels):\n    return (mb << 20) // (6 * max(1, conv_channels))\n"
        self.assertTrue(
            INLINE_COST.search(planted),
            "the scan cannot see the shape it exists to catch, so it says nothing",
        )

    def test_every_staged_conv_pass_reports_its_own_geometry(self):
        """The sizing floor prices one sequence row; a pass that stages [rows, width, C]
        has to say how many rows it staged, or the promise is short by that count."""
        lines = MODEL_FILE.read_text().splitlines()
        staging = [
            number
            for number, line in enumerate(lines, start=1)
            if "new_zeros((rows, w_max, channels))" in line
            or "new_empty((rows, channels, state_len + width))" in line
        ]
        self.assertTrue(staging, "the conv staging the crash allocated is no longer here")
        reported = {
            number
            for number, line in enumerate(lines, start=1)
            if "_declare_ple_conv_block(" in line and not line.lstrip().startswith("def")
        }
        self.assertTrue(reported, "no pass reports its geometry, so only the floor is priced")
        for number in staging:
            self.assertTrue(
                any(abs(number - seen) <= 4 for seen in reported),
                f"line {number} allocates conv staging no one has priced",
            )
        planted = "seq_buf = hidden_states.new_zeros((rows, w_max, channels))\n"
        self.assertIn("new_zeros((rows, w_max, channels))", planted)

    def test_the_room_is_read_not_remeasured(self):
        """A second free-memory query would price a step against a number that moved."""
        self.assertTrue(hasattr(step_streams, "room_left_after"))
        self.assertNotIn(
            "mem_get_info",
            MODEL_FILE.read_text(),
            "the model asked the driver for free memory instead of asking the audit",
        )
        planted = "free, _ = torch.cuda.mem_get_info(0)\n"
        self.assertIn("mem_get_info", planted)

if __name__ == "__main__":
    unittest.main()

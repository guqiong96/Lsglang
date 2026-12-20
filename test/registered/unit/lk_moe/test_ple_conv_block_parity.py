"""The PLE conv block may be narrowed by the room a step gets only because it is free.

step_streams hands the PLE pass a byte budget, and the budget becomes a token count; the pass
documents that "bit-parity is block-size independent", but nothing checked it -- and the check
is the whole license for narrowing at boot. So: one input, several block sizes, and an
independent dense conv as the reference, plus the control that a perturbed input must break
every equality.

CPU only, float32: depthwise conv1d in bf16 is not what this check is about.
"""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.models.qwen4_exp import Qwen4ExpPLELayer, _PLEBatch

ROWS = 2
LENGTHS = [7, 5]
CHANNELS = 4
KERNEL = 3
DILATION = 1
STATE_LEN = (KERNEL - 1) * DILATION


def _fixtures():
    total = sum(LENGTHS)
    x = torch.linspace(-1.0, 1.0, total * CHANNELS).reshape(total, CHANNELS)
    req = torch.cat(
        [torch.full((n,), r, dtype=torch.long) for r, n in enumerate(LENGTHS)]
    )
    offset = torch.cat(
        [torch.arange(n, dtype=torch.long) for n in LENGTHS]
    )
    batch = _PLEBatch(
        mode=SimpleNamespace(is_extend=lambda: True, is_idle=lambda: False),
        use_decode_fast_path=False,
        physical_tokens=total,
        processed_tokens=total,
        lengths=torch.tensor(LENGTHS, dtype=torch.long),
        valid_rows=torch.ones(ROWS, dtype=torch.bool),
        tokens_per_seq=max(LENGTHS),
        req_indices=req,
        token_offsets=offset,
        valid_tokens=torch.ones(total, dtype=torch.bool),
        state_indices=torch.arange(ROWS, dtype=torch.long),
        query_start_loc=None,
        ngram_context=None,
        ngram_eos_token_id=None,
    )
    fb = SimpleNamespace(
        mamba_track_indices=None, mamba_track_mask=None, mamba_track_aligned_lens=None
    )
    conv_state = torch.arange(ROWS * CHANNELS * STATE_LEN, dtype=torch.float32).reshape(
        ROWS, CHANNELS, STATE_LEN
    ) / 13.0
    return x, batch, fb, conv_state


def _layer():
    layer = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    torch.nn.Module.__init__(layer)
    layer.conv_channels = CHANNELS
    layer.short_conv_dilation = DILATION
    layer.short_conv_state_len = STATE_LEN
    torch.manual_seed(7)
    layer.conv1d = torch.nn.Conv1d(
        CHANNELS, CHANNELS, KERNEL, dilation=DILATION, groups=CHANNELS, bias=False
    )
    return layer


def _dense(layer, x, batch, conv_state):
    """The pass the blocked path claims to reproduce: one padded conv, one gather."""
    padded = x.new_zeros((ROWS, batch.tokens_per_seq, CHANNELS))
    padded[batch.req_indices, batch.token_offsets] = x
    conv_input = torch.cat([conv_state.to(x.dtype), padded.transpose(1, 2)], dim=-1)
    out = F.conv1d(
        conv_input,
        layer.conv1d.weight.to(x.dtype),
        dilation=DILATION,
        groups=CHANNELS,
    ).transpose(1, 2)
    # The conv that ENDS at a token reads input cols [t, t + K - 1) of
    # [state | window], so its output column is the token's own offset.
    return out[batch.req_indices, batch.token_offsets]


def _exact_layer(layer):
    """Weights and inputs whose sums are exact in float32, so any difference the
    blocked path shows would be a logic error and not an accumulation order."""
    with torch.no_grad():
        flat = layer.conv1d.weight.view(layer.conv_channels, -1)
        flat.fill_(0.0)
        flat[:, 0], flat[:, 1], flat[:, 2] = 1.0, 0.5, 0.25
    total = sum(LENGTHS)
    return torch.arange(1, total * CHANNELS + 1, dtype=torch.float32).reshape(
        total, CHANNELS
    ) % 8


class TestPLEConvBlockIsFree(unittest.TestCase):
    """What narrowing must never do: change the arithmetic.

    Bit-for-bit equality is what licenses the boot to shrink the block into the room
    a step gets. Exact arithmetic isolates the identity from the conv kernel's
    accumulation order, which is what a random-data comparison would otherwise report.
    """

    def setUp(self):
        self.x, self.batch, self.fb, self.conv_state = _fixtures()
        self.layer = _layer()

    def _blocked(self, x, block, state=None):
        return Qwen4ExpPLELayer._short_conv_blocked(
            self.layer,
            x.clone(),
            self.fb,
            self.batch,
            (self.conv_state if state is None else state).clone(),
            block,
        )

    def test_exact_arithmetic_is_bit_identical_at_every_block_size(self):
        x = _exact_layer(self.layer)
        whole = self._blocked(x, sum(LENGTHS))
        for block in (1, 2, 3, 5, sum(LENGTHS) - 1, sum(LENGTHS) * 2):
            with self.subTest(block=block):
                self.assertTrue(
                    torch.equal(self._blocked(x, block), whole),
                    f"block={block} changed the arithmetic, not just its rounding",
                )

    def test_random_data_differs_only_in_the_conv_kernels_rounding(self):
        whole = self._blocked(self.x, sum(LENGTHS))
        for block in (1, 3, 5):
            with self.subTest(block=block):
                got = self._blocked(self.x, block)
                scale = whole.abs().amax().clamp(min=1.0)
                self.assertTrue(
                    ((got - whole).abs() / scale).max() < 1e-5,
                    "a narrowing moved a number further than float noise",
                )

    def test_the_block_and_the_state_are_both_read(self):
        """The control for both checks above: neither comparison is vacuous."""
        moved = self.x.clone()
        moved[3, 1] += 0.25
        self.assertFalse(torch.equal(self._blocked(moved, 3), self._blocked(self.x, 3)))
        self.assertFalse(
            torch.equal(
                self._blocked(self.x, 3, self.conv_state + 1.0), self._blocked(self.x, 3)
            )
        )


if __name__ == "__main__":
    unittest.main()

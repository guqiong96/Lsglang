"""Inference-only Qwen4-Exp MTP speculative decoding."""

import copy
import logging
import os
from contextlib import ExitStack, contextmanager
from typing import Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.model_execution import target_model_quantization
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.utils import get_num_fused_shared_experts
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.models.qwen4_exp import Qwen4ExpModel

try:                                    # the row dumper, silent unless LK_DBG_DUMP
    from sglang.srt.layers.moe.fused_moe_triton.layer import lk_dbg_dump
except Exception:                       # pragma: no cover
    def lk_dbg_dump(tensor, layer_id, stage, forward_batch=None):
        return
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# The draft's forwards must not depend on how many rows they have.
#
# cuBLAS picks its accumulation order from M, and on this box that gives two
# boundaries for the shapes here (bf16, K = 2560 or 5120, measured row-by-row):
#
#   * M == 1 differs from everything else -- 3 of 2560 elements against M = 2,
#     217 of 512 for a [512, 2560] operand;
#   * any M in {2..16} is bit-identical with any other in that set, but every one
#     of them differs from every M >= 32 (14771 of 40960 elements at 16 against
#     32), for fc_hidden, fc_embedding, qkv and o alike.
#
# Both boundaries are on the axis a neighbour moves the draft on. Its decode
# carries one row per request, so a neighbour takes it 1 -> 2. Its input fusion
# calls fc_hidden on a [rows, hc_count, hidden] view, so there the GEMM's M is
# rows x hc_count: a draft EXTEND goes 4 rows -> M 16 alone and 8 rows -> M 32
# with a neighbour, straight across the second boundary. That fusion is where a
# long request's numbers were finally measured to change -- the hidden states the
# target hands over are bit-equal between a solo run and one sharing the step,
# and what the fusion makes of them is not. The target's own verify carries 4
# rows per request, so the same neighbour takes it 4 -> 8, inside the first set,
# which is why it stays reproducible and repeats itself bit for bit instead.
#
# No global switch closes this: torch.use_deterministic_algorithms(True) and
# torch.backends.cuda.preferred_blas_library("cublaslt") each still differ in one
# element. Padding the row axis closes it: past M == 1 a row's answer stops
# depending on what the other rows hold, so tiling a small batch up to a fixed M
# reproduces what a real batch of that M computed, bit for bit (measured at
# 4 -> 8, 4 -> 32, 8 -> 32, 16 -> 32 and 16 -> 64, and with junk rather than
# duplicates in the added rows, which is what shows only the count matters).
#
# The lm_head is shared with the target, so the wrapper is gated on being inside
# a draft forward; outside one it is inert. LK_MTP_MIN2_ROWS=0 turns the whole
# thing off, LK_MTP_PIN_ROWS=0 keeps only the old one-row-to-two rule.
# ---------------------------------------------------------------------------
_LK_MTP_MIN2_ROWS = os.environ.get("LK_MTP_MIN2_ROWS", "1") != "0"
# Fixing the row count, rather than only raising it to two. LK_MTP_MIN2_ROWS=0
# turns both off; LK_MTP_PIN_ROWS=0 keeps the old one-row-to-two rule.
_LK_MTP_PIN_ROWS = os.environ.get("LK_MTP_PIN_ROWS", "1") != "0"
_LK_MIN2_DEPTH = 0
_LK_PIN_ROWS = 0
_LK_DBG_DUMP = os.environ.get("LK_DBG_DUMP", "0") != "0"


@contextmanager
def lk_pin_rows(pin):
    """Pin the row count every draft GEMM must reach (nesting-safe). 0 keeps the
    plain two-row minimum."""
    global _LK_PIN_ROWS
    prev = _LK_PIN_ROWS
    _LK_PIN_ROWS = int(pin)
    try:
        yield
    finally:
        _LK_PIN_ROWS = prev


def lk_draft_pin_rows(forward_batch):
    """The row count this draft forward would reach with a full batch.

    rows per request x the largest batch the server runs at all. Both are
    configuration, so no request mix can move the number, which is the whole
    point: what a draft GEMM's M must not depend on is who else is in the step.
    Returns 0 when the phase carries no per-request width, and the caller falls
    back to the two-row minimum.
    """
    if not _LK_MTP_PIN_ROWS:
        return 0
    spec = getattr(forward_batch, "spec_info", None)
    per = int(getattr(spec, "num_tokens_per_req", 0) or 0)
    if per <= 0:
        return 0
    try:
        from sglang.srt.runtime_context import get_schedule

        bs = int(getattr(get_schedule(), "max_running_requests", 0) or 0)
    except Exception:                             # pragma: no cover
        return 0
    return bs * per if bs > 0 else 0


@contextmanager
def lk_draft_min2_rows():
    """Mark the region as a draft forward (nesting-safe).

    Two things read this marker: the GEMM row padding below, and the record ring
    -- the draft's decoder layer is the target's layer class, so without a
    marker its records land on the target's layer-0 rows and the two cannot be
    told apart afterwards (measured: rows 64/128 holding 1-, 2-, 4- and 8-row
    records from both models in one run). The marker is set regardless of
    LK_MTP_MIN2_ROWS, and it is set at graph CAPTURE time, which is where the
    record row is baked into the replayed launch.
    """
    global _LK_MIN2_DEPTH
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    prev = getattr(FusedMoE, "lk_draft_depth", 0)
    FusedMoE.lk_draft_depth = prev + 1
    _LK_MIN2_DEPTH += 1
    try:
        yield
    finally:
        _LK_MIN2_DEPTH -= 1
        FusedMoE.lk_draft_depth = prev


_LK_CAPTURE_NOTES = set()


def _lk_note_capture(mod, x, rows, pin, padded=True):
    """What a graph capture freezes for one draft GEMM, once per distinct case.

    A replay runs no Python, so the row count a GEMM was captured with can only
    be read AT CAPTURE. With a working pin the frozen M must not depend on which
    bucket (bs=1 or bs=2) is being captured, so one line per (module, operand
    shape) says directly whether the pin reached the graphs -- and if the two
    buckets freeze different M, that is the remaining bug, stated rather than
    inferred from outputs.
    """
    if not _LK_DBG_DUMP or not torch.cuda.is_current_stream_capturing():
        return
    per_row = max(1, int(x[0].numel()) // max(1, int(x.shape[-1])))
    key = (type(mod).__name__, tuple(x.shape), int(pin), bool(padded))
    if key in _LK_CAPTURE_NOTES or len(_LK_CAPTURE_NOTES) >= 64:
        return
    _LK_CAPTURE_NOTES.add(key)
    logger.warning(
        "[min2] capture %s operand=%s rows=%d pin=%d -> frozen GEMM M=%d",
        type(mod).__name__,
        tuple(x.shape),
        rows,
        pin,
        (pin if padded else rows) * per_row,
    )


def lk_min2_rows_wrap(mod):
    """Run `mod` on a row count that does not depend on who else is in the batch.

    The old version only ever padded ONE row to two, which was the whole story
    for the draft's decode -- its operands carry one row per request, so a
    neighbour moved 1 -> 2 and cuBLAS switches path at M == 1. It was NOT the
    whole story: the draft's input fusion calls fc_hidden on a
    [rows, hc_count, hidden] view, so the GEMM's M is rows x hc_count, and a
    neighbour takes a draft EXTEND from 4 rows (M=16) to 8 rows (M=32) -- across
    the {2..16} / {>=32} boundary this box's cuBLAS also splits at. That is the
    first number a neighbour changes in a long request's run, measured: the
    hidden states the target hands the draft are bit-equal and the fusion's
    output is not.

    So the padding now goes up to a row count fixed for the phase, read from
    _LK_PIN_ROWS, and every operand that is smaller than it is tiled up to it.
    Tiling repeats rows, which is what made the 1 -> 2 case bit-equal against a
    real two-row batch; a row's own result must not depend on what the extra
    rows hold, and that is exactly what the paired offline checks assert.
    Idempotent, and inert outside a draft forward.
    """
    inner = getattr(mod, "forward", None)
    if inner is None or getattr(inner, "_lk_min2", False):
        return False

    def forward(x, *args, **kwargs):
        pin = (_LK_PIN_ROWS or 2) if _LK_MIN2_DEPTH else 0
        if (
            pin
            and _LK_MTP_MIN2_ROWS
            and isinstance(x, torch.Tensor)
            and x.is_cuda
            and x.dim() >= 2
            and 0 < x.shape[0] < pin
            and x.dtype.is_floating_point
        ):
            rows = int(x.shape[0])
            reps = -(-pin // rows)
            _lk_note_capture(mod, x, rows, pin, padded=True)
            out = inner(x.repeat(reps, *([1] * (x.dim() - 1)))[:pin], *args, **kwargs)
            if isinstance(out, tuple):
                head = out[0]
                if isinstance(head, torch.Tensor) and head.shape[0] > rows:
                    out = (head[:rows],) + tuple(out[1:])
                return out
            if isinstance(out, torch.Tensor) and out.shape[0] > rows:
                return out[:rows]
            return out
        if pin and isinstance(x, torch.Tensor) and x.dim() >= 2:
            # The other half of the picture: an operand already at or above the
            # pin is left alone, so logging only the padded branch would show
            # one arm's shape and hide the other's.
            _lk_note_capture(mod, x, int(x.shape[0]), pin, padded=False)
        return inner(x, *args, **kwargs)

    forward._lk_min2 = True
    mod.forward = forward
    return True


def _lk_gemm_modules(root):
    """The modules in this tree that run a GEMM on their first argument."""
    from sglang.srt.layers.linear import LinearBase

    out = []
    for m in root.modules():
        if isinstance(m, (nn.Linear, LinearBase, ParallelLMHead)) and not isinstance(
            m, torch.nn.Embedding
        ):
            out.append(m)
    return out


class Qwen4ExpForCausalLMMTP(Qwen3_5ForCausalLMMTP):
    draft_extend_hidden_only = False

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        quant_config = self.own_quant_config(config, quant_config)

        self.is_multimodal = hasattr(config, "text_config")
        if self.is_multimodal:
            config = config.text_config

        # Deepcopy so MTP-only mutations below don't leak into the main model.
        config = copy.deepcopy(config)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.full_attention_interval = 1
        config.ple_layer_ids = []

        self.config = config
        self.quant_config = quant_config
        self.pp_group = get_parallel().pp_group
        # A fused shared expert is loaded into routed slot `num_experts`.
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        # The draft passes the fused HC stream in the inputs_embeds position.
        # Register the replay slot at HC width, not the token embedding width.
        self.input_embeds_hidden_size = self.hidden_size * self.hc_count
        self._mtp_input_fusion = self._init_mtp_input_fusion(config)

        self.model = Qwen4ExpModel(
            config,
            quant_config,
            prefix=add_prefix("mtp", prefix),
            is_nextn=True,
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("model.shared_head.head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)

    def _init_pre_fc_norms(self, config: PretrainedConfig) -> None:
        self.pre_fc_norm_embedding = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        hidden_norm_size = (
            self.hc_count * config.hidden_size
            if self.hc_count > 1
            else config.hidden_size
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            hidden_norm_size, eps=config.rms_norm_eps
        )

    def _init_linear_projections(self, config: PretrainedConfig) -> None:
        self.fc_embedding = nn.Linear(
            config.hidden_size, config.hidden_size, bias=False
        )
        self.fc_hidden = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def _init_standard_fusion(self, config: PretrainedConfig):
        self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self._init_pre_fc_norms(config)
        return self._fuse_standard

    def _init_mtp_input_fusion(self, config: PretrainedConfig):
        if self.hc_count <= 1:
            return self._init_standard_fusion(config)

        self._init_linear_projections(config)
        self._init_pre_fc_norms(config)
        return self._fuse_residual_linear_shared

    def _fuse_residual_linear_shared(
        self, input_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        # Row-parallel (norms and both projections); a super-chunk draft-extend
        # feeds CAP rows here, so block the token axis to keep the fused
        # [rows, hc, hidden] chain at the inner chunk footprint instead of
        # 320MB @16K. Small forwards (decode/verify graphs) keep this exact
        # single-shot path.
        rows = hidden_states.shape[0]
        from sglang.srt.runtime_context import get_schedule

        block = get_schedule().chunked_prefill_size or 0
        if (
            block > 0
            and rows > block
            and hidden_states.is_cuda
            and hidden_states.ndim == 2
        ):
            out = hidden_states.new_empty(
                (rows, self.hc_count, self.hidden_size),
                dtype=self.fc_hidden.weight.dtype,
            )
            for lo in range(0, rows, block):
                sl = slice(lo, min(lo + block, rows))
                emb = self.fc_embedding(
                    self.pre_fc_norm_embedding(input_embeds[sl])
                )
                normed = self.pre_fc_norm_hidden(hidden_states[sl])
                out[sl] = emb.unsqueeze(-2) + self.fc_hidden(
                    normed.view(-1, self.hc_count, self.hidden_size)
                )
            return out.view(rows, self.hc_count * self.hidden_size)

        input_embeds = self.fc_embedding(self.pre_fc_norm_embedding(input_embeds))
        orig_shape = hidden_states.shape
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        decoder_view = hidden_states.view(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        encoder_inputs = self.fc_hidden(decoder_view)
        return (input_embeds.unsqueeze(-2) + encoder_inputs).view(orig_shape)

    def _fuse_standard(
        self, input_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        input_embeds = self.pre_fc_norm_embedding(input_embeds)
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        return self.fc(torch.cat((input_embeds, hidden_states), dim=-1))

    def _npu_quant_context(self):
        exit_stack = ExitStack()
        if (
            is_npu()
            and self.quant_config is None
            and target_model_quantization() is not None
        ):
            exit_stack.enter_context(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(True))
            exit_stack.enter_context(
                envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(False)
            )
        return exit_stack

    def _prepare_input_embeds(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert input_embeds is None
        input_embeds = forward_batch.mm_input_embeds
        if (
            forward_batch.forward_mode.is_extend()
            and forward_batch.contains_mm_inputs()
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            assert input_embeds is not None
            last_indices = (
                forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
            ).long()
            input_embeds[last_indices] = self.model.embed_tokens(
                input_ids[last_indices]
            )
        if input_embeds is None:
            input_embeds = self.model.embed_tokens(input_ids)
        return input_embeds

    def _set_hc_logits_hidden_states(
        self,
        logits_output,
        hc_hidden_states: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> None:
        if hc_hidden_states is None:
            return

        # The EAGLE v2 future map holds one hidden state per request;
        # reduce a token-shaped draft-extend HC tensor to its last token per request.
        if forward_batch.forward_mode.is_draft_extend_v2():
            # Mirror LogitsProcessor: the graph path selects rows via
            # spec_info.select_index and the worker no longer re-indexes them.
            select_index = forward_batch.spec_info.select_index
            if select_index is not None:
                hc_hidden_states = hc_hidden_states[select_index]
        elif (
            forward_batch.extend_seq_lens is not None
            and hc_hidden_states.shape[0] != forward_batch.extend_seq_lens.shape[0]
        ):
            last_index = (
                torch.cumsum(forward_batch.extend_seq_lens.to(torch.int64), dim=0) - 1
            )
            hc_hidden_states = hc_hidden_states[last_index]

        assert hc_hidden_states.shape[-1] == self.hc_count * self.hidden_size
        logits_output.hidden_states = hc_hidden_states

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        with self._npu_quant_context():
            input_embeds = self._prepare_input_embeds(
                input_ids, forward_batch, input_embeds
            )
            hidden_states = forward_batch.spec_info.hidden_states
            # The one boundary that separates "the target handed the draft a
            # different number" from "the draft computed a different number":
            # this is the target's output for these positions, before anything
            # in this model touches it. Print it, and what the fusion made of
            # it, so the two cases cannot be confused -- the draft's first
            # forward was measured to differ between a 1-request and a 2-request
            # batch while its input tokens and read length were identical.
            if _LK_DBG_DUMP:
                lk_dbg_dump(hidden_states, 0, "h", forward_batch)
            if not forward_batch.forward_mode.is_idle():
                hidden_states = self._mtp_input_fusion(input_embeds, hidden_states)
            if _LK_DBG_DUMP:
                lk_dbg_dump(hidden_states, 0, "g", forward_batch)

            with get_global_expert_distribution_recorder().disable_this_region():
                hidden_states, hc_hidden_states, _ = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    hidden_states,
                )

        if (
            self.draft_extend_hidden_only
            and hc_hidden_states is not None
            and forward_batch.forward_mode.is_draft_extend_v2()
        ):
            logits_output = LogitsProcessorOutput(next_token_logits=None)
        else:
            logits_output = self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch
            )
        self._set_hc_logits_hidden_states(
            logits_output, hc_hidden_states, forward_batch
        )
        return logits_output


_real_forward = Qwen4ExpForCausalLMMTP.forward


def _min2_forward(self, *args, **kwargs):
    """Every GEMM in this draft runs at a row count that a neighbour cannot move.

    Attached here rather than defined in the class body because the class already
    defines a forward below, and a second definition in the same body would simply
    replace the real one -- which is how the first version of this looked like it
    did nothing at all.

    The rule, and why it is a row count rather than a "one row means two" test:
    this box's cuBLAS is bit-identical for any M in {2..16} and again for any M
    at or above 32, but the two groups differ from each other (and M == 1 differs
    from everything). The draft's forwards carry one row per request, and its
    input fusion's fc_hidden runs on a [rows, hc_count, hidden] view, so the
    fusion's M is rows x hc_count: 16 for a draft EXTEND of one request and 32 as
    soon as a neighbour shares the step. That single crossing is the first number
    a neighbour changes in a long request's run -- the hidden states the target
    hands over were measured bit-equal, the fusion's output was not. Pinning the
    row axis to a value derived from configuration alone takes both arms to the
    same M whatever the batch happens to hold.
    """
    pin = 0
    if _LK_MTP_MIN2_ROWS:
        # Arming runs on every call: the speculative worker attaches the head
        # after construction (init_lm_head), and on the shared-head path it hands
        # over the TARGET's module, the one object in this tree the target calls
        # too -- which is why the wrapper checks the depth flag instead of acting
        # unconditionally.
        first = not getattr(self, "_lk_min2_logged", False)
        n = sum(1 for m in _lk_gemm_modules(self) if lk_min2_rows_wrap(m))
        fb = kwargs.get("forward_batch")
        if fb is None and len(args) > 2:
            fb = args[2]
        if fb is not None:
            pin = lk_draft_pin_rows(fb)
        if first:
            self._lk_min2_logged = True
            logger.warning(
                "[min2] draft GEMMs pinned: %d modules wrapped, per-phase row"
                " pin %s (this forward's phase wants %d rows)",
                n,
                "on" if _LK_MTP_PIN_ROWS else "off (two rows minimum only)",
                pin,
            )
        else:
            # The number itself, once per phase: "pin on" alone would not show a
            # pin computed as 0, which is the way this silently does nothing.
            mode = str(getattr(getattr(fb, "forward_mode", None), "name", "?"))
            seen = getattr(self, "_lk_min2_seen", None)
            if seen is None:
                seen = self._lk_min2_seen = set()
            if (mode, pin) not in seen and len(seen) < 8:
                seen.add((mode, pin))
                logger.warning(
                    "[min2] phase=%s pinning the draft's GEMM row axis to %d rows"
                    " (%s)",
                    mode,
                    pin or 2,
                    "from max_running_requests x num_tokens_per_req"
                    if pin
                    else "no per-request width: two rows minimum",
                )
    with lk_draft_min2_rows(), lk_pin_rows(pin):
        return _real_forward(self, *args, **kwargs)


Qwen4ExpForCausalLMMTP.forward = _min2_forward

EntryClass = [Qwen4ExpForCausalLMMTP]

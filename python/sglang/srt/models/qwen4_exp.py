"""Inference-only Qwen4-Exp (text + VL) on the Qwen3.5 backbone."""

import math
import os
import re
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, Iterable, Optional, Set, Tuple, Union

import msgspec
import sympy
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
from sglang.kernels.ops.quantization.fp8_emulate import (
    e4m3fn_u8_to_f32,
    fp8_native_supported,
)
from sglang.srt.configs.qwen4_exp import (
    QWEN4_MODEL_TYPES,
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.attention.linear.utils import (
    pp_spec_stable_rows_enabled,
)
from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStateAccumulator,
    AuxHiddenStatePacker,
    pack_aux_hidden_states,
)
from sglang.srt.layers.cp.utils import (
    cp_gather_after_forward,
    cp_shard_hidden_states,
    cp_split_before_forward,
    is_cp_active,
)
from sglang.srt.layers.dp_attention import (
    attn_tp_all_reduce,
    dp_gather_replicate,
    dp_scatter,
    is_allocation_symmetric,
    is_dp_attention_enabled,
)
from sglang.srt.layers.fp8_lm_head import quantize_lm_head_to_fp8_block128
from sglang.srt.layers.hyperconnection import (
    GatedResidual,
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from sglang.srt.layers.layer_boundary import (
    GatedResidualState,
    SumGroup,
    append_stages,
    declare_attn,
    declare_ffn,
    get_attn_tp_context,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe import post_experts_output_is_complete
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_num_fused_shared_experts,
)
from sglang.srt.layers.ple_host_table import (
    PLE_FILE_PREFETCH_MIN_ROWS,
    advise_rows_willneed,
    allocate_ple_host_table,
    device_faults_pageable_pages,
    make_ple_file_prefetcher,
    make_ple_file_rss_trimmer,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
from sglang.srt.layers.quantization.unquant import (
    UnquantizedEmbeddingMethod,
    register_gfx950_unquantized_gemm_shapes,
)
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.mem_cache.engram.embedding import HiCacheVocabParallelEmbedding
from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    _current_capture_var,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
from sglang.srt.models.qwen3_5 import (
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5GatedDeltaNet,
    Qwen3_5LinearDecoderLayer,
    _qwen3_5_is_moe,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.layers.ple_host_table import ple_backend
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_memory,
    get_model,
    get_parallel,
    get_schedule,
    linear_attn_parallel_group,
)
from sglang.srt.utils import (
    get_bool_env_var,
    get_super_chunk_size,
    is_cuda,
    is_gfx95_supported,
    is_npu,
    logger,
)
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.common import lk_nvme_cache_bytes, lk_nvme_direct
from sglang.srt.utils.common import get_ple_block_mb
from sglang.srt.model_executor.step_streams import (
    GIB,
    declare_step_stream_cap,
    room_left_after,
    step_stream_peak_bytes,
    step_stream_room_bytes,
)

# The step-stream name for one padded-conv block's temporaries, and whether the room-driven
# block size has been reported yet (once per process, like every other step-stream line).
_PLE_CONV_TERM = "ple_conv"
_PLE_BLOCK_BYTES_PER_CHANNEL = 6
_PLE_ROOM_LOGGED = [False]

_is_cuda = is_cuda()
_is_npu = is_npu()
_use_aiter = use_aiter()

if _is_npu:
    from sgl_kernel_npu.operators.mamba import short_conv as ple_short_conv

# Decode/verify-sized batches only: at prefill sizes both chains are compute
# bound and serializing them on one stream is faster than contending.
_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = 1024

# Unquantized weights (N, K) whose decode / verify GEMMs take the row-major small-M
# kernel on gfx950 where bf16_tiled_small_m_gemm.ROW_MAJOR tunes them: Qwen4-35B-A3B's
# attention QKV, MoE router and GDN in_proj_qkvz (rows past the packed in_proj).
_GFX950_ROWMAJOR_WEIGHTS = ((9216, 2048), (256, 2048), (12288, 2048))


# Optional row recorder (LK_MOE_ROW_DUMP); a no-op unless the knob is set.
try:
    from sglang.srt.layers.moe.fused_moe_triton.layer import (
        lk_dbg_dump,
        lk_row_record_gate,
        lk_row_record_length,
        lk_row_record_point,
        lk_row_record_write,
    )
except Exception:                                    # pragma: no cover
    def lk_dbg_dump(tensor, layer_id, stage, forward_batch=None):
        return

    def lk_row_record_gate(tensor, layer_id, stage):
        return

    def lk_row_record_length(forward_batch, layer_id):
        return

    def lk_row_record_write(forward_batch, layer_id):
        return


def _PLE_NGRAM_SHARD_KEY(name: str) -> bool:
    return ".ngram_embedding.shard_" in name and name.endswith(".weight")


def _ple_table_fingerprint(emb) -> "str":
    from sglang.srt.layers.ple_host_table import (
        ple_backend,
        ple_table_fingerprint,
    )

    idx = emb.shard_indices
    return ple_table_fingerprint(
        ple_backend(emb.weight),
        tuple(emb.weight.shape),
        str(emb.weight.dtype),
        f"rows{idx.org_vocab_start_index}-{idx.org_vocab_end_index}",
    )


class _PleProbe:
    """LK_PLE_PROBE=1: PLE ngram-row temporal locality + traffic probe.

    Samples gather row ids (every 4th) and reports, per 512K-sample window:
    window unique %, per-mode (P/D/V) look, reuse@{64K,256K,2048K} (hit@N
    style reuse-distance window), 2t@1K (same row within 1K positions),
    TP ownership %, and fetched-bytes rate. Run with --disable-cuda-graph:
    inside a captured graph the gather never re-runs on replay, so decode
    samples would silently vanish.
    """

    _GRID = (65536, 262144, 2097152)
    _TWO = 1024
    _RING = 1 << 23
    _WINDOW = 1 << 19

    def __init__(self):
        import array
        import time

        self.time = time
        self.t0 = time.time()
        self.last = {}
        self.ring = array.array("q", [-1]) * self._RING
        self.mask = self._RING - 1
        self.pos = 0
        self.modes = ("P", "D", "V")
        self.look = dict.fromkeys(self.modes, 0)
        self.lookw = dict.fromkeys(self.modes, 0)
        self.reuse = {m: [0] * len(self._GRID) for m in self.modes}
        self.two = dict.fromkeys(self.modes, 0)
        self.tp = dict.fromkeys(self.modes, 0)
        self.uniq = set()
        self.nsamp = 0
        self.row_bytes = 0
        self.mode = "P"
        self.tlast = time.time()
        from sglang.srt.utils.common import get_lk_ple_probe_dump_path
        self.dump = get_lk_ple_probe_dump_path()
        self.pending = []
        self.win = 0

    def set_mode(self, mode):
        self.mode = "V" if mode.is_target_verify() else "D" if mode.is_decode() else "P"

    def record(self, flat_ids, emb):
        if not self.row_bytes:
            self.row_bytes = emb.weight.nbytes // max(1, emb.weight.shape[0])
        s = flat_ids[: (1 << 22)][0::4]
        if s.numel() > (1 << 19):
            s = s[: (1 << 19)]
        if self.dump:
            self.pending.append((self.mode, s.cpu().numpy()))
        vs = emb.shard_indices.org_vocab_start_index
        ve = emb.shard_indices.org_vocab_end_index
        m = self.mode
        last = self.last
        ring = self.ring
        mask = self.mask
        uniq = self.uniq
        grid = self._GRID
        reuse = self.reuse[m]
        pos = self.pos
        self.look[m] += s.numel()
        self.lookw[m] += s.numel()
        self.nsamp += s.numel()
        for r in s.tolist():
            uniq.add(r)
            p = last.get(r)
            if p is not None:
                d = pos - p
                for gi in range(len(grid)):
                    if d < grid[gi]:
                        reuse[gi] += 1
                if d <= self._TWO:
                    self.two[m] += 1
            last[r] = pos
            old = ring[pos & mask]
            if old != -1:
                last.pop(old, None)
            ring[pos & mask] = r
            if vs <= r < ve:
                self.tp[m] += 1
            pos += 1
        self.pos = pos
        if self.nsamp >= self._WINDOW or (
            self.nsamp and self.time.time() - self.tlast > 20
        ):
            self.log()

    def log(self):
        if self.dump and self.pending:
            import numpy as np

            np.savez(
                f"{self.dump}/w{self.win}.npz",
                **{
                    m: np.concatenate([a for mm, a in self.pending if mm == m])
                    for m in self.modes
                    if any(mm == m for mm, _ in self.pending)
                },
            )
            self.pending = []
            self.win += 1
        tot = self.nsamp or 1
        parts = [f"[ple] t={self.time.time() - self.t0:.0f}s samp={self.nsamp} uniq={len(self.uniq) * 100 // tot}%"]
        for m in self.modes:
            lk = self.lookw[m]
            if lk:
                rs = " ".join(
                    f"@{g // 1024}K={c * 100 // lk}%" for g, c in zip(self._GRID, self.reuse[m])
                )
                parts.append(
                    f"{m}:look={lk} reuse{rs} 2t={self.two[m] * 100 // lk}% tp={self.tp[m] * 100 // lk}%"
                )
        parts.append(f"fetch={self.nsamp * self.row_bytes // 1048576}MB/w")
        logger.info(" ".join(parts))
        self.tlast = self.time.time()
        self.nsamp = 0
        self.uniq.clear()
        for m in self.modes:
            self.lookw[m] = 0
            self.reuse[m] = [0] * len(self._GRID)
            self.two[m] = 0
            self.tp[m] = 0


from sglang.srt.utils.common import is_lk_ple_probe_enabled as _lk_ple_probe_enabled
_PLE_PROBE = _PleProbe() if _lk_ple_probe_enabled() else None


def _ple_table_is_fp8(
    config: Qwen4ExpTextConfig,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> bool:
    """fp8 PLE shards: declared by config, an fp8 checkpoint, or a ModelOpt
    MIXED_PRECISION entry for the ngram table (nvidia/*-Flash-Next-NVFP4)."""
    if config.ple_embedding_dtype == "float8_e4m3fn":
        return True
    if quant_config is None:
        return False
    if quant_config.get_name() == "fp8":
        return True
    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        return quant_config.resolve_quant_algo(prefix) == "FP8"
    return False


@eager_on_graph(True)
def _breakable_qsa_indexer(layer, hidden_states, positions, output):
    """Writes the top-k into ``output``, the caller's rows of the layer's bridge;
    allocates a new bridge when ``output`` is None."""
    # Read the live batch on every replay of this eager break.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    topk = layer._compute_qsa_topk_indices_eager(
        hidden_states=hidden_states,
        positions=positions,
        forward_batch=forward_batch,
    )
    if output is None:
        # Separate buffers cost up to buckets * max_tokens * block_topk * 4B * QSA
        # layers. For 8 buckets / 16K tokens / topk512 / 12 layers: 3 GiB -> 384 MiB
        # shared. Graphs captured on a smaller bridge keep writing and reading it.
        output = topk.new_empty((hidden_states.shape[0], topk.shape[1]))
        layer._qsa_prefill_topk_bridges.insert(0, output)
    output.fill_(0)
    output[: topk.shape[0]].copy_(topk)


def _get_ple_forward_mode(forward_batch: ForwardBatch) -> ForwardMode:
    if forward_batch._original_forward_mode is not None:
        return forward_batch._original_forward_mode
    return forward_batch.forward_mode


def _get_processed_token_count(
    forward_batch: ForwardBatch, physical_tokens: int
) -> int:
    processed_tokens = forward_batch.global_num_token_non_padded_cpu
    if processed_tokens is None and forward_batch.extend_seq_lens_cpu is not None:
        processed_tokens = sum(forward_batch.extend_seq_lens_cpu)
    if processed_tokens is None:
        return physical_tokens
    processed_tokens = int(processed_tokens)
    if not 0 <= processed_tokens <= physical_tokens:
        raise RuntimeError(
            f"invalid PLE token counts: {processed_tokens=}, {physical_tokens=}"
        )
    return processed_tokens


class _PLEBatch(msgspec.Struct, frozen=True):
    mode: ForwardMode
    use_decode_fast_path: bool
    physical_tokens: int
    processed_tokens: int
    lengths: torch.Tensor
    valid_rows: torch.Tensor
    tokens_per_seq: int
    req_indices: torch.Tensor
    token_offsets: torch.Tensor
    valid_tokens: torch.Tensor
    state_indices: torch.Tensor
    query_start_loc: torch.Tensor | None
    ngram_context: Optional[torch.Tensor]
    ngram_eos_token_id: Optional[int]
    intermediate_state_indices: torch.Tensor | None = None


class _BreakablePLEBatch:
    """The live batch's PLE layout for the PLE breaks of one forward. A capture
    records this holder, and ``_breakable_prepare_ple_batch`` refills it at every
    replay."""

    def __init__(self):
        self.batch: Optional[_PLEBatch] = None


@eager_on_graph(True)
def _breakable_prepare_ple_batch(
    input_ids, *, ngram_size, ngram_eos_token_id, holder: _BreakablePLEBatch
):
    holder.batch = _prepare_ple_batch(
        input_ids=input_ids,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
        ngram_size=ngram_size,
        ngram_eos_token_id=ngram_eos_token_id,
    )


@eager_on_graph(True)
def _breakable_ple_prefetch(ple, batch):
    ple.start_prefetch(
        batch=batch.batch,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
    )


@eager_on_graph(True)
def _breakable_ple_forward(ple, hidden_states, batch, output):
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    if batch.batch is None:
        # Idle batch replayed as a dummy extend: join the collective, add nothing.
        ple.forward_idle(forward_batch)
        output.copy_(hidden_states)
        return
    # PLE pads its output to the token bucket after applying the live layout.
    torch.add(
        hidden_states,
        ple(
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            batch=batch.batch,
        ),
        out=output,
    )


@eager_on_graph(True)
def _breakable_commit_ple_batch(batch):
    _commit_ple_batch(
        batch=batch.batch,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
    )


def _prepare_ple_batch(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> Optional[_PLEBatch]:
    """Prepare the token layout and the shared N-gram history once per forward."""

    if forward_batch.tbo_parent_token_range is not None:
        raise NotImplementedError("Qwen4 PLE is not compatible with two-batch overlap")
    spec_algorithm = forward_batch.spec_algorithm
    if spec_algorithm is not None and spec_algorithm.is_ngram():
        raise NotImplementedError("Qwen4 PLE does not support NGRAM speculation")
    if (
        forward_batch.spec_info is not None
        and getattr(forward_batch.spec_info, "topk", 1) != 1
    ):
        raise NotImplementedError("Qwen4 PLE speculative decoding supports only topk=1")

    mode = _get_ple_forward_mode(forward_batch)
    if _PLE_PROBE is not None:
        _PLE_PROBE.set_mode(mode)
    get_req_to_token_pool().ple_window_cache = None
    if mode.is_idle():
        return None
    is_decode = mode.is_decode()
    use_decode_fast_path = is_decode and envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get()

    if input_ids.dim() > 1:
        input_ids = input_ids.reshape(-1)
    physical_tokens = input_ids.shape[0]
    processed_tokens = _get_processed_token_count(forward_batch, physical_tokens)
    tokens = input_ids[:processed_tokens]
    positions = torch.arange(processed_tokens, device=tokens.device, dtype=torch.long)
    packed_query_start_loc = None

    if mode.is_target_verify():
        assert forward_batch.spec_info is not None
        tokens_per_seq = int(forward_batch.spec_info.draft_token_num)
        if tokens_per_seq <= 0 or processed_tokens % tokens_per_seq != 0:
            raise RuntimeError(
                "target verify rows must contain complete draft strides: "
                f"{processed_tokens=} {tokens_per_seq=}"
            )
        sequence_count = processed_tokens // tokens_per_seq
        # Eager verify rows can be shorter than the row stride;
        # ignore the synthetic one-token lengths from DP attention's verify-as-EXTEND.
        lengths = (
            forward_batch.extend_seq_lens[:sequence_count].long()
            if forward_batch.forward_mode.is_target_verify()
            and forward_batch.extend_seq_lens is not None
            else torch.full(
                (sequence_count,),
                tokens_per_seq,
                dtype=torch.long,
                device=tokens.device,
            )
        )
        if lengths.shape[0] != sequence_count:
            raise RuntimeError(
                "target verify length metadata does not match its fixed rows: "
                f"{lengths.shape[0]=} {sequence_count=}"
            )
        req_indices = torch.div(positions, tokens_per_seq, rounding_mode="floor")
        token_offsets = positions - req_indices * tokens_per_seq
    elif is_decode:
        lengths = torch.ones(processed_tokens, dtype=torch.long, device=tokens.device)
        tokens_per_seq = 1
        req_indices = positions
        token_offsets = torch.zeros_like(positions)
    else:
        if forward_batch.extend_seq_lens is None:
            raise RuntimeError(f"PLE requires sequence lengths in {mode!r}")
        lengths = forward_batch.extend_seq_lens.long()
        extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
        tokens_per_seq = (
            max(extend_seq_lens_cpu, default=0)
            if extend_seq_lens_cpu is not None
            else processed_tokens
        )
        query_start_loc = torch.cat(
            [lengths.new_zeros(1), torch.cumsum(lengths, dim=0)]
        )
        if mode in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        ):
            packed_query_start_loc = query_start_loc
        sequence_count = lengths.shape[0]
        req_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
        if processed_tokens:
            req_indices = req_indices.clamp(min=0, max=sequence_count - 1)
        token_offsets = positions - query_start_loc.index_select(0, req_indices)

    sequence_count = lengths.shape[0]
    # Use the forward's resolved slots: the request table may already be reused.
    # Both request rows and state slots reserve row 0 for padding.
    state_indices = (
        get_attn_backend()
        .forward_state_slots(sequence_count, None)
        .working.long()
        .clamp(min=0)
    )
    out_cache_loc = forward_batch.out_cache_loc
    if is_decode:
        if out_cache_loc is not None:
            state_indices = torch.where(
                out_cache_loc[:sequence_count].ne(0), state_indices, 0
            )
        # Decode has one token per row. The masked slots already encode padding.
        valid_rows = state_indices.ne(0)
        valid_tokens = valid_rows
    else:
        valid_rows = lengths.ne(0) & state_indices.ne(0)
        if out_cache_loc is not None and mode.is_target_verify():
            valid_rows = valid_rows & out_cache_loc[:processed_tokens].reshape(
                sequence_count, tokens_per_seq
            ).ne(0).any(dim=1)
        state_indices = torch.where(valid_rows, state_indices, 0)
        valid_tokens = (
            token_offsets < lengths.index_select(0, req_indices)
        ) & valid_rows.index_select(0, req_indices)

    intermediate_state_indices = None
    if mode.is_target_verify() and pp_spec_stable_rows_enabled():
        # Request rows are 1..size; size is live, so discard padding in row 0.
        # Compute once for fused/unfused convolution and the N-gram commit.
        intermediate_state_indices = torch.where(
            valid_rows, forward_batch.req_pool_indices[:sequence_count], 0
        ).to(torch.int32)

    ngram_context = None
    if ngram_size is not None:
        assert ngram_eos_token_id is not None
        if use_decode_fast_path:
            # One token per decode row:
            # this view is the padded tensor the general path would materialize.
            padded = tokens.unsqueeze(1)
        else:
            padded = tokens.new_full(
                (sequence_count, tokens_per_seq), ngram_eos_token_id
            )
            if processed_tokens:
                padded[req_indices, token_offsets] = torch.where(
                    valid_tokens,
                    tokens,
                    tokens.new_full((), ngram_eos_token_id),
                )
        # Read once, before the layer loop: wait for the layer whose host
        # load-back restores the context.
        router = get_token_to_kv_pool().layer_router
        router.wait_for_part(NGRAM_PART)
        history = router.part_view(NGRAM_PART).get_context(state_indices)
        if history.shape[1] != ngram_size - 1:
            raise RuntimeError(
                "Qwen4 PLE N-gram cache has the wrong context width: "
                f"{history.shape[1]=} {ngram_size=}"
            )
        ngram_context = torch.cat([history, padded], dim=1)

    return _PLEBatch(
        mode=mode,
        use_decode_fast_path=use_decode_fast_path,
        physical_tokens=physical_tokens,
        processed_tokens=processed_tokens,
        lengths=lengths,
        valid_rows=valid_rows,
        tokens_per_seq=tokens_per_seq,
        req_indices=req_indices,
        token_offsets=token_offsets,
        valid_tokens=valid_tokens,
        state_indices=state_indices,
        query_start_loc=packed_query_start_loc,
        ngram_context=ngram_context,
        ngram_eos_token_id=ngram_eos_token_id,
        intermediate_state_indices=intermediate_state_indices,
    )


def _commit_ple_batch(batch: Optional[_PLEBatch], forward_batch: ForwardBatch) -> None:
    """Commit the shared N-gram history after every PLE layer consumed it."""

    if batch is None or batch.ngram_context is None or not batch.processed_tokens:
        return

    ngram = get_token_to_kv_pool().layer_router.part_view(NGRAM_PART)
    context = batch.ngram_context
    context_len = context.shape[1] - batch.tokens_per_seq
    if batch.mode.is_target_verify():
        step_contexts = context.unfold(1, context_len, 1)[:, 1:]
        valid_steps = batch.valid_tokens.reshape(
            batch.lengths.shape[0], batch.tokens_per_seq
        )
        dst_indices_raw = batch.intermediate_state_indices
        ngram.set_intermediate_context(
            torch.where(
                valid_steps.unsqueeze(-1),
                step_contexts,
                torch.full_like(step_contexts, batch.ngram_eos_token_id),
            ),
            dst_indices_raw,
        )
        return

    if batch.use_decode_fast_path:
        # Decode advances every two-token history by exactly one column.  Slicing
        # preserves the int64 values while avoiding arange + gather launches.
        next_context = context[:, batch.tokens_per_seq :]
        ngram.set_context(batch.state_indices, next_context)
        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, _ = track
            ngram.set_context(track_indices, next_context)
        return

    context_cols = torch.arange(context_len, device=context.device, dtype=torch.long)
    next_context = context.gather(
        1, batch.lengths.unsqueeze(1) + context_cols.unsqueeze(0)
    )
    ngram.set_context(batch.state_indices, next_context)

    track = _ple_track_targets(forward_batch, batch)
    if track is not None:
        track_indices, track_offsets = track
        ngram.set_context(
            track_indices,
            context.gather(1, track_offsets.unsqueeze(1) + context_cols.unsqueeze(0)),
        )


def _ple_track_targets(
    forward_batch: ForwardBatch, batch: _PLEBatch
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Destination slots and gather offsets for the extra-buffer track snapshot.

    With extra_buffer the radix tree caches the ping-pong track slot,
    not the working slot.
    Both PLE side states are laid out [incoming_state | chunk tokens],
    so the boundary value is the state's own gather at a smaller offset;
    callers differ only in tensor rank, hence offsets rather than a gather.
    Masked-off rows route to reserved slot 0, so the shape stays graph-capturable.
    None when tracking is inactive or its metadata is absent.
    """
    if (
        forward_batch.mamba_track_indices is None
        or forward_batch.mamba_track_mask is None
    ):
        return None
    # Metadata owns physical tracking destinations in eager and graph execution.
    # The batch field is already translated in eager mode but stays virtual on
    # decode graph replay; consuming it here would mix the two address domains.
    track_indices = get_attn_backend().linear_attn_backend.state_tracking_indices
    track_mask = forward_batch.mamba_track_mask
    if track_indices is None:
        return None

    rows = batch.lengths.shape[0]
    track_indices = track_indices[:rows]
    dst = torch.where(track_mask[:rows], track_indices, torch.zeros_like(track_indices))

    if batch.mode.is_decode():
        # One token per step, so the boundary offset is the current one. Decode never
        # carries mamba_track_seqlens, so this path must not consult it.
        return dst, batch.lengths

    aligned = forward_batch.mamba_track_aligned_lens()
    if aligned is None:
        return None

    return dst, aligned[:rows].clamp(min=0).minimum(batch.lengths)


def ple_conv_bytes_per_token(conv_channels: int) -> int:
    """What one token of a padded-conv block costs PER SEQUENCE ROW: the [rows, width, C]
    scatter, its [rows, C, state + width] conv input and the conv output, all bf16. One
    constant prices the block -- the MB override, the promise and the room check read this."""
    return _PLE_BLOCK_BYTES_PER_CHANNEL * max(1, int(conv_channels))


def _declare_ple_conv_block(rows: int, width: int, conv_channels: int) -> int:
    """Say what one pass of the blocked conv holds, and return its bytes.

    The staging is [rows, width, C]: the block's width and the step's sequence count both
    scale it, so a price that names only the width understates a crowded batch by that count.
    Both blocked convs call this; no second copy of the product exists.
    """
    bytes_ = (
        max(1, int(rows))
        * max(1, int(width))
        * ple_conv_bytes_per_token(conv_channels)
    )
    declare_step_stream_cap(_PLE_CONV_TERM, bytes_)
    return bytes_


def _ple_conv_block_tokens(conv_channels: int) -> int:
    """Token budget for one padded-conv pass. A super-chunk forward keeps the
    dense [rows, row_width, C] intermediates at the inner chunk size instead
    of the full CAP; matches the attention backend's inner loop knob.

    The shell's per-block temporaries (projections, norms, gated value) are
    the last block-scale peak inside the loop, so this one knob may go below
    the attention inner size without touching any other component (the pass
    is row-parallel; bit-parity is block-size independent).

    LK_PLE_BLOCK_MB overrides with a TEMPORARY-MEMORY budget priced by
    ple_conv_bytes_per_token, and an override is taken as asked. Otherwise the block pays
    for itself out of the room a step gets: what a crowded boot would have died on in the
    middle of a prefill now shows up as a narrower block, logged once with both numbers.

    A caller with no conv geometry passes 0: the channel count only matters for that
    override, where 0 makes the block large enough to keep the blocked path off --
    the right answer for a layer whose geometry is unknown."""
    per_token = ple_conv_bytes_per_token(conv_channels)
    mb = get_ple_block_mb()
    if mb > 0:
        tokens = max(1, (mb << 20) // per_token)
        _declare_ple_conv_block(1, tokens, conv_channels)
        return tokens
    try:
        size = get_schedule().chunked_prefill_size or 0
    except ValueError:  # config namespace 'schedule' not published
        # Only a layer built outside a booted server gets here; the scheduler's own
        # default is the answer, which is what the line below falls back to.
        size = 0
    tokens = size if size > 0 else 8192
    if step_stream_room_bytes():
        left = room_left_after(_PLE_CONV_TERM)
        tokens = max(1, min(tokens, left // per_token))
        if not _PLE_ROOM_LOGGED[0]:
            _PLE_ROOM_LOGGED[0] = True
            logger.info(
                "[ple] conv block %d tokens (%.2f GiB of block temporaries) inside the %.2f "
                "GiB left of the room a step gets, everything else a step promises %.2f GiB",
                tokens,
                tokens * per_token / GIB,
                left / GIB,
                step_stream_peak_bytes() / GIB,
            )
    _declare_ple_conv_block(1, tokens, conv_channels)
    return tokens


def _pad_token_rows(
    x: torch.Tensor, total_tokens: int, pad_value: int | torch.Tensor = 0
) -> torch.Tensor:
    if x.shape[0] == total_tokens:
        return x
    out = x.new_empty((total_tokens, *x.shape[1:]))
    out[x.shape[0] :] = pad_value
    out[: x.shape[0]] = x
    return out


def _use_qwen4_varlen_prefill(
    mode: ForwardMode,
    query_start_loc: torch.Tensor | None,
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    req_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    dilation: int,
) -> bool:
    if (
        not envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get()
        or not is_cuda()
        or mode
        not in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        )
        or query_start_loc is None
    ):
        return False
    from sglang.kernels.ops.mamba.qwen4_short_conv import (
        can_fuse_qwen4_varlen_conv,
    )

    return can_fuse_qwen4_varlen_conv(
        x,
        weight,
        state,
        state_indices,
        query_start_loc,
        req_indices,
        token_offsets,
        dilation,
    )


def _use_attn_tp_ngram() -> bool:
    return is_dp_attention_enabled() and envs.SGLANG_USE_ATTN_TP_NGRAM.get()


class Qwen4ExpPLEGroupedNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        group_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not _is_npu
            and x.is_cuda
            and self._jit_group_size is not None
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(x, self.weight, self._jit_group_size, self.eps)
        compute_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        else:
            group_shape = x_float.shape[:-1] + (-1, self.group_size)
            variance = x_float.reshape(group_shape).pow(2).mean(dim=-1, keepdim=True)
            variance = variance.expand(group_shape).reshape_as(x_float)
        x_norm = x_float * torch.rsqrt(variance + self.eps)
        weight = self.weight.float() + 1.0
        return (x_norm * weight).to(compute_dtype)


class Qwen4ExpNGramEmbedding(nn.Module):
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PRIME_1 = 10007

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_layer_index: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.ngram_embed_dim = int(embedding_dim)
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = int(ple_layer_index)
        self.unigram_vocab_size = int(config.vocab_size)
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if self.ngram_embed_dim % self.ngram_heads != 0:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{self.ngram_embed_dim} % {self.ngram_heads} != 0"
            )
        self.ngram_vocab_size_base = int(config.ngram_vocab_size_base)
        if self.ngram_vocab_size_base <= 0:
            raise ValueError("ngram_vocab_size_base must be > 0")
        self.make_ngram_vocab_size_divisible_by = int(
            config.make_ngram_vocab_size_divisible_by
        )
        self.head_dim_per_ngram = self.ngram_embed_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.enable_ple_fusion = envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get()

        self.register_buffer(
            "layer_multipliers",
            self._build_layer_multipliers(self.ngram_size),
            persistent=True,
        )
        head_vocab_sizes, head_offsets, total_vocab_size = (
            self._build_head_vocab_and_offsets()
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(head_vocab_sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(head_offsets, dtype=torch.long),
            persistent=True,
        )
        padded_vocab_size = (
            (total_vocab_size + self.make_ngram_vocab_size_divisible_by - 1)
            // self.make_ngram_vocab_size_divisible_by
        ) * self.make_ngram_vocab_size_divisible_by
        self.use_attn_tp_ngram = _use_attn_tp_ngram()
        self.gather_dp_tokens = (
            is_dp_attention_enabled()
            and get_parallel().attn_dp_size > 1
            and not self.use_attn_tp_ngram
        )
        ngram_prefix = f"{prefix}.ngram_embedding" if prefix else "ngram_embedding"
        offload_embedding = bool(config.ple_offload_embedding)
        if get_memory().enable_hi_engram:
            embedding_cls = HiCacheVocabParallelEmbedding
        else:
            embedding_cls = VocabParallelEmbedding
        # Offload only needs this embedding's metadata: build it on meta so the
        # shard is never allocated on the device.
        with torch.device("meta") if offload_embedding else nullcontext():
            engram_options = {}
            if get_memory().enable_hi_engram:
                engram_options = dict(
                    engram_head_bounds=(*head_offsets, total_vocab_size),
                    engram_namespace=ngram_prefix,
                )
            ngram_embedding = embedding_cls(
                padded_vocab_size,
                self.head_dim_per_ngram,
                params_dtype=(
                    torch.float8_e4m3fn
                    if _ple_table_is_fp8(config, quant_config, ngram_prefix)
                    else torch.bfloat16
                ),
                output_dtype=torch.bfloat16,
                use_attn_tp_group=self.use_attn_tp_ngram,
                **engram_options,
            )
        # weight_scale stays a real device tensor.
        ngram_embedding.register_buffer(
            "weight_scale", torch.ones(1, dtype=torch.bfloat16), persistent=True
        )
        if offload_embedding and not get_memory().enable_hi_engram:
            ngram_embedding = Qwen4ExpPinnedHostEmbedding(
                ngram_embedding,
                backend=getattr(config, "ple_offload_backend", "pinned"),
                table_dir=getattr(config, "ple_offload_dir", None),
            )
        self.ngram_embedding = ngram_embedding

    @classmethod
    def _splitmix64(cls, x: int) -> int:
        x = (x + cls._SPLITMIX_GAMMA) & cls._MASK64
        x = ((x ^ (x >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        x = ((x ^ (x >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (x ^ (x >> 31)) & cls._MASK64

    def _build_layer_multipliers(self, size: int) -> torch.Tensor:
        seed = int(getattr(self.config, "seed", 1234))
        max_long = (1 << 63) - 1
        m_max = max_long // max(self.unigram_vocab_size, 1)
        half_bound = max(1, m_max // 2)
        values = []
        base_seed = seed + self._PRIME_1 * self.ple_layer_index
        for idx in range(size):
            x0 = (base_seed + self._SPLITMIX_GAMMA * (idx + 1)) & self._MASK64
            mixed = self._splitmix64(x0)
            values.append(int(2 * (mixed % half_bound) + 1))
        return torch.tensor(values, dtype=torch.long)

    @staticmethod
    def _find_nth_prime_after(start: int, n: int) -> int:
        prime = int(start)
        for _ in range(n):
            prime = int(sympy.nextprime(prime))
        return prime

    def _build_head_vocab_and_offsets(self):
        sizes = []
        offsets = []
        total = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = self._find_nth_prime_after(
                self.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            sizes.append(size)
            offsets.append(total)
            total += size
        return sizes, offsets, total

    def _embed_ngram_ids(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        lookup_ids, semantic_tokens = self._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        embeddings = self.ngram_embedding(lookup_ids)
        embeddings = embeddings * self.ngram_embedding.weight_scale
        return self._finish_embedding_lookup(
            embeddings, semantic_tokens, forward_batch, physical_tokens
        )

    def _prepare_embedding_lookup(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> Tuple[torch.Tensor, int]:
        semantic_tokens = ngram_ids.shape[0]
        if not self.gather_dp_tokens:
            return ngram_ids, semantic_tokens

        # Idle DP ranks still join the global lookup. Padding must name a valid
        # row in every head; zero is outside all but the first head.
        padded_ngram_ids = _pad_token_rows(
            ngram_ids, physical_tokens, pad_value=self.ngram_heads_offsets
        )
        global_tokens = forward_batch.global_dp_buffer_len
        if global_tokens is None:
            raise RuntimeError(
                "global-TP Qwen4 N-gram lookup under DP attention requires a "
                "DP token layout; set SGLANG_USE_ATTN_TP_NGRAM=1 to shard the "
                "table within each attention-TP group"
            )

        global_ngram_ids = ngram_ids.new_empty((global_tokens, *ngram_ids.shape[1:]))
        dp_gather_replicate(
            global_ngram_ids, padded_ngram_ids.contiguous(), forward_batch
        )
        return global_ngram_ids, semantic_tokens

    def _finish_embedding_lookup(
        self,
        embeddings: torch.Tensor,
        semantic_tokens: int,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        if not self.gather_dp_tokens:
            return embeddings
        local_embeddings = embeddings.new_empty(
            (physical_tokens, *embeddings.shape[1:])
        )
        dp_scatter(local_embeddings, embeddings.contiguous(), forward_batch)
        return local_embeddings[:semantic_tokens]

    def _hash_contexts(
        self, contexts: torch.Tensor, *, decode_sized: bool = False
    ) -> torch.Tensor:
        contexts = contexts.to(torch.long)
        if self.enable_ple_fusion and decode_sized:
            from sglang.kernels.ops.embeddings.qwen4_ngram import (
                can_fuse_qwen4_ngram_hash,
                fused_qwen4_ngram_hash,
            )

            if can_fuse_qwen4_ngram_hash(
                contexts,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            ):
                return fused_qwen4_ngram_hash(
                    contexts,
                    self.layer_multipliers,
                    self.ngram_heads_vocab_sizes,
                    self.ngram_heads_offsets,
                    self.eos_token_id,
                )

        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[1] is contexts and cached[2] is not None:
            shifted_tokens = cached[2]
            assert len(shifted_tokens) == self.ngram_size
        else:
            shifted_tokens = [contexts]
            for shift in range(1, self.ngram_size):
                shifted_tokens.append(self._shift_right_ignore_eos(contexts, shift))
            if cached is not None and cached[1] is contexts:
                pool.ple_window_cache = (cached[0], contexts, shifted_tokens)

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            ngram_idx = ngram - 2
            start_idx = ngram_idx * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mix = shifted_tokens[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mix = torch.bitwise_xor(
                    mix, shifted_tokens[pos] * self.layer_multipliers[pos]
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(
                mix[:, -1:].unsqueeze(-1), head_vocab_sizes.view(1, 1, -1)
            )
            ngram_ids = ngram_ids + head_offsets.view(1, 1, -1)
            blocks.append(ngram_ids[:, 0])
        return torch.cat(blocks, dim=-1)

    def _shift_right_ignore_eos(self, tensor: torch.Tensor, n: int) -> torch.Tensor:
        if n == 0:
            return tensor
        batch_size, seq_len = tensor.shape
        idx = torch.arange(seq_len, device=tensor.device, dtype=torch.long)
        eos_mask = tensor == self.eos_token_id
        eos_pos = torch.where(eos_mask, idx, -1)
        prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat(
            [eos_pos.new_full((batch_size, 1), -1), prev_eos_inclusive[:, :-1]],
            dim=1,
        )
        segment_start = prev_eos + 1
        pos_in_segment = idx.unsqueeze(0) - segment_start
        src_idx = idx - n
        gather_idx = torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1)
        shifted = tensor.gather(dim=1, index=gather_idx)
        valid_mask = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
        return torch.where(valid_mask, shifted, tensor.new_full((), self.eos_token_id))

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if not self.gather_dp_tokens:
            return
        input_ids = forward_batch.input_ids.reshape(-1)
        dummy_ids = input_ids.new_zeros((input_ids.shape[0], self.ngram_heads))
        self._embed_ngram_ids(dummy_ids, forward_batch, input_ids.shape[0])

    def forward(
        self,
        batch: _PLEBatch,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        ngram_ids = self.compute_ngram_ids(batch)
        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        return embeddings.flatten(start_dim=-2)

    def compute_ngram_ids(self, batch: _PLEBatch) -> torch.Tensor:
        assert batch.ngram_context is not None
        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[0] is batch:
            contexts = cached[1]
        else:
            if batch.use_decode_fast_path:
                contexts = batch.ngram_context
            else:
                contexts = batch.ngram_context.unfold(1, self.ngram_size, 1)[
                    batch.req_indices, batch.token_offsets
                ]
            contexts = contexts.to(torch.long)
            pool.ple_window_cache = (batch, contexts, None)
        return self._hash_contexts(
            contexts,
            decode_sized=batch.mode.is_decode() or batch.mode.is_target_verify(),
        )


@triton.jit
def _gather_ple_embedding_from_pinned_kernel(
    weight_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    tp_vocab_start,
    tp_vocab_end,
    is_fp8: tl.constexpr,
    BLOCK_D: tl.constexpr,
    native_fp8: tl.constexpr = True,
):
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    if is_fp8 and native_fp8:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
        values = tl.load(
            weight_ptr + local_idx * embedding_dim + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.bfloat16)
    elif is_fp8:
        # SM80/SM86: the arch cannot name tl.float8e4nv at compile time. The
        # table bytes are pure e4m3; read as uint8 and decode in-register
        # (the engram_gather pattern; value-identical).
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
        raw = tl.load(
            weight_ptr + local_idx * embedding_dim + offsets,
            mask=mask,
            other=0,
        )
        values = e4m3fn_u8_to_f32(raw).to(tl.bfloat16)
    else:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        values = tl.load(
            weight_ptr + local_idx * embedding_dim + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.bfloat16)
    tl.store(
        output_ptr + row_id * embedding_dim + offsets,
        tl.where(in_range, values, 0.0),
        mask=mask,
    )



@triton.jit
def _ple_nvme_lookup(ids_ptr, out_ptr, tag_ptr, rows_ptr, d_ticket_ptr,
                     h_ring_ptr, h_cnt_ptr, stat_ptr,
                     S, rb, ring_mask, vlo, vhi, dim,
                     is_fp8: tl.constexpr, BLOCK_D: tl.constexpr):
    r = tl.program_id(0)
    id = tl.load(ids_ptr + r)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < dim
    h_cnt = h_cnt_ptr.to(tl.pointer_type(tl.int64))
    h_ring = h_ring_ptr.to(tl.pointer_type(tl.int64))
    tl.atomic_add(stat_ptr, 1)
    owned = (id >= vlo) & (id < vhi)
    if owned:
        slot = id % S
        t = tl.load(tag_ptr + slot)
        if t == id:
            tl.atomic_add(stat_ptr + 1, 1)
            if is_fp8:
                raw = tl.load(rows_ptr + slot * rb + offs, mask=mask, other=0)
                vals = e4m3fn_u8_to_f32(raw).to(tl.bfloat16)
            else:
                bp = rows_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
                vals = tl.load(bp + slot * (rb // 2) + offs, mask=mask)
            tl.store(out_ptr + r * dim + offs, vals, mask=mask)
        else:
            tl.store(tag_ptr + slot, id | -(1 << 63))
            pos = tl.atomic_add(h_cnt, 1)
            tl.store(h_ring + (pos & ring_mask), id)
            tl.store(d_ticket_ptr + r, pos)
            tl.store(out_ptr + r * dim + offs, tl.zeros([BLOCK_D], tl.bfloat16),
                     mask=mask)
    else:
        tl.store(out_ptr + r * dim + offs, tl.zeros([BLOCK_D], tl.bfloat16),
                 mask=mask)


@triton.jit
def _ple_nvme_merge(ids_ptr, out_ptr, tag_ptr, rows_ptr, d_ticket_ptr,
                    h_stage_ptr, stat_ptr,
                    S, rb, stage_mask, vlo, vhi, dim,
                    is_fp8: tl.constexpr, BLOCK_D: tl.constexpr,
                    BAD: tl.constexpr):
    r = tl.program_id(0)
    id = tl.load(ids_ptr + r)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < dim
    owned = (id >= vlo) & (id < vhi)
    if owned:
        slot = id % S
        t = tl.load(tag_ptr + slot)
        if t == id:
            if is_fp8:
                raw = tl.load(rows_ptr + slot * rb + offs, mask=mask, other=0)
                vals = e4m3fn_u8_to_f32(raw).to(tl.bfloat16)
            else:
                bp = rows_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
                vals = tl.load(bp + slot * (rb // 2) + offs, mask=mask)
            tl.store(out_ptr + r * dim + offs, vals, mask=mask)
        else:
            h_stg = h_stage_ptr.to(tl.pointer_type(tl.uint8))
            tk = tl.load(d_ticket_ptr + r)
            raw = tl.load(h_stg + (tk & stage_mask) * rb + offs, mask=mask,
                          other=0)
            if BAD:
                if tl.min(tl.where(mask, (raw == 255).to(tl.int32), 1)) == 1:
                    tl.atomic_add(stat_ptr + 2, 1)
            if is_fp8:
                vals = e4m3fn_u8_to_f32(raw).to(tl.bfloat16)
                rp = rows_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
                tl.store(rp + slot * rb + offs, raw, mask=mask)
            else:
                bp = h_stage_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
                vals = tl.load(bp + (tk & stage_mask) * (rb // 2) + offs,
                               mask=mask)
                rp = rows_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
                tl.store(rp + slot * (rb // 2) + offs, vals, mask=mask)
            tl.store(tag_ptr + slot, id)
            tl.store(out_ptr + r * dim + offs, vals, mask=mask)
    else:
        tl.store(out_ptr + r * dim + offs, tl.zeros([BLOCK_D], tl.bfloat16),
                 mask=mask)



class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):
    """Host PLE table (pinned or mmap), gathered directly through UVA on NPU.

    The table stays in its checkpoint storage dtype (fp8 with a per-tensor
    weight_scale for fp8 checkpoints, bf16 otherwise); gathers emit bf16.

    The source weight may be on the meta device; only its metadata is used.
    """

    _COPIED_ATTRIBUTES = (
        "quant_config",
        "enable_tp",
        "use_attn_tp_group",
        "tp_size",
        "num_embeddings",
        "org_vocab_size",
        "padding_size",
        "num_added_embeddings",
        "use_presharded_weights",
        "org_vocab_size_padded",
        "num_embeddings_padded",
        "shard_indices",
        "embedding_dim",
        "num_embeddings_per_partition",
        "num_org_embeddings_per_partition",
        "num_added_embeddings_per_partition",
    )

    def __init__(
        self,
        embedding: VocabParallelEmbedding,
        *,
        backend: str = "pinned",
        table_dir: Optional[str] = None,
    ) -> None:
        nn.Module.__init__(self)
        if not isinstance(embedding.quant_method, UnquantizedEmbeddingMethod):
            raise NotImplementedError(
                "PLE embedding offload requires an unquantized embedding table"
            )
        if embedding.weight.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError(
                "PLE embedding offload requires bfloat16 or fp8 weights, got "
                f"{embedding.weight.dtype}"
            )
        if embedding.num_added_embeddings:
            raise NotImplementedError(
                "PLE embedding offload does not support added vocabulary rows"
            )
        for name in self._COPIED_ATTRIBUTES:
            setattr(self, name, getattr(embedding, name))
        # The unquantized CUDA post-load hook is a no-op. Exclude this CPU-only
        # table so the generic loader does not stage it back to GPU unnecessarily.
        self.quant_method = None

        source_weight = embedding.weight
        host_table = allocate_ple_host_table(
            shape=source_weight.shape,
            dtype=source_weight.dtype,
            backend=backend,
            table_dir=table_dir,
            # Each TP rank holds a different vocabulary shard of the same shape.
            tag=(
                f"rows{self.shard_indices.org_vocab_start_index}"
                f"-{self.shard_indices.org_vocab_end_index}"
            ),
        )
        # CUDA prefill gathers may stage file-backed rows on the host.
        table_path = getattr(host_table, "_sglang_ple_file_path", None)
        self._stages_on_host = (
            not _is_npu
            and table_path is not None
            and torch.cuda.is_available()
            and device_faults_pageable_pages(torch.cuda.current_device())
        )
        # The host copy advises its rows' pages through this descriptor first.
        self._table_fd = (
            os.open(table_path, os.O_RDONLY) if self._stages_on_host else None
        )
        # The resident-set trimmer for a file-backed table is built below, once for
        # every non-NPU route. The nvme backend needs none of that: it purges the
        # loader mapping once instead of trimming it as faults creep.
        from sglang.srt.layers.ple_host_table import make_ple_nvme_reader
        self._nvme_reader = make_ple_nvme_reader(host_table)
        self._nvme = self._nvme_reader is not None
        self._nvme_purged = False
        # None = not checked yet; True/False = verified against checkpoint disk.
        self._nvme_skip_verified: Optional[bool] = None
        cpu_weight = nn.Parameter(host_table, requires_grad=False)
        for name, value in vars(source_weight).items():
            setattr(cpu_weight, name, value)
        cpu_weight.weight_loader = self.weight_loader
        self.register_parameter("weight", cpu_weight)
        self._npu_uva_table = None
        if _is_npu:
            from sglang.srt.hardware_backend.npu.ple import create_ple_uva_table

            self._npu_uva_table = create_ple_uva_table(self.weight, backend=backend)
            self._file_prefetcher = None
            logger.info("NPU PLE lookup route: uva (backend=%s)", backend)
        else:
            self._file_prefetcher = make_ple_file_prefetcher(host_table)
        self._file_rss_trimmer = make_ple_file_rss_trimmer(host_table)
        # The scale is tiny; keep it with the model instead of offloading it
        # with the table.
        self.register_buffer("weight_scale", embedding.weight_scale, persistent=True)
        del embedding.weight
        self._block_d = triton.next_power_of_2(self.embedding_dim)
        # V0 VRAM bypass cache (measurement harness; the production engine
        # belongs in lk_moe). Decode-path only, eager only. NOTE (design
        # principles): the V0 gather path pays two per-step syncs that the
        # production kernel must not have — ids .cpu() (host tag lookup) and
        # the inline host->VRAM fill copy. The cache is not a standalone knob:
        # it is intrinsic to the nvme backend (the table lives on disk; the
        # VRAM tag cache + fill is the access path). pinned/file stay as-is.
        # N1 device-side hot cache (nvme backend): raw rows + tags + miss ring
        # + gate counters. Kernels close the loop on-device; lk_moe's fill
        # thread turns need into done. Graph-safe: pure device work per step.
        self._nvme_state = None
        if self._nvme:
            self._nvme_init_state()

    def allocate_output(
        self, shape: Tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        allocation_context = nullcontext()
        if self.tp_size > 1:
            allocation_context = use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            )
        with allocation_context, torch.inference_mode(False):
            # The gather kernel emits bf16 rows regardless of the table dtype.
            return torch.empty(shape, dtype=torch.bfloat16, device=device)

    def gather(
        self, input_ids: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        expected_shape = (*input_ids.shape, self.embedding_dim)
        if out is None:
            output = self.allocate_output(expected_shape, input_ids.device)
        else:
            if tuple(out.shape) != expected_shape:
                raise ValueError(
                    f"invalid PLE prefetch output shape: {tuple(out.shape)} != "
                    f"{expected_shape}"
                )
            if out.dtype != torch.bfloat16 or out.device != input_ids.device:
                raise ValueError(
                    "PLE prefetch output must be bfloat16 on the id device"
                )
            output = out

        flat_ids = input_ids.reshape(-1).long()
        if _PLE_PROBE is not None and flat_ids.numel() and not torch.cuda.is_current_stream_capturing():
            _PLE_PROBE.record(flat_ids, self)
        if flat_ids.numel():
            table, ids = self.weight, flat_ids
            vocab_start = self.shard_indices.org_vocab_start_index
            vocab_end = self.shard_indices.org_vocab_end_index
            if self._gathers_on_host(flat_ids):
                table, ids = self._stage_rows(flat_ids, vocab_start, vocab_end)
                vocab_start, vocab_end = 0, table.shape[0]
            elif self._file_prefetcher is not None:
                self._file_prefetcher.enqueue(
                    flat_ids, vocab_start=vocab_start, vocab_end=vocab_end
                )
            if self._nvme:
                self._nvme_gather(flat_ids, output)
                return output
            mapping = self._npu_uva_table
            weight_ptr = (
                mapping.get_device_pointer(input_ids.device)
                if mapping is not None
                else table.data_ptr()
            )
            _gather_ple_embedding_from_pinned_kernel[(flat_ids.numel(),)](
                weight_ptr,
                ids,
                output,
                embedding_dim=self.embedding_dim,
                tp_vocab_start=vocab_start,
                tp_vocab_end=vocab_end,
                is_fp8=self.weight.dtype == torch.float8_e4m3fn,
                native_fp8=fp8_native_supported(),
                BLOCK_D=self._block_d,
            )
        return output

    def _gathers_on_host(self, flat_ids: torch.Tensor) -> bool:
        """A prefill-sized gather from the file-backed table reads its rows on the host when
        the GPU faults pageable pages through the driver (HMM): from the kernel, every row
        whose page the GPU has not mapped is a fault served one at a time, ~0.5 ms per page,
        seconds per prefill chunk. A GPU that reads through the host's page tables (GB10),
        decode-sized gathers and captured ones stay in the kernel."""
        return (
            self._stages_on_host
            and flat_ids.is_cuda
            and flat_ids.numel() >= PLE_FILE_PREFETCH_MIN_ROWS
            and not torch.cuda.is_current_stream_capturing()
        )

    def _stage_rows(self, flat_ids: torch.Tensor, vocab_start: int, vocab_end: int):
        """This rank's distinct rows of ``flat_ids``, read from the table on the host into
        pinned memory and copied to the device in one transfer, and the ids remapped into
        them (-1 outside the shard). The kernel then converts the staged rows exactly as it
        converts the table's."""
        ids = flat_ids.cpu()  # a prefill chunk's ids: one sync, as the page hint takes
        in_range = (ids >= vocab_start) & (ids < vocab_end)
        rows, inverse = torch.unique(ids[in_range] - vocab_start, return_inverse=True)
        if rows.numel() == 0:
            # The kernel reads row 0 for an id outside the shard before zeroing it.
            rows = torch.zeros(1, dtype=torch.int64)
        # [rows, row bytes], whatever the dtype.
        table = self.weight.data.view(torch.uint8)
        # The copy below runs on one thread: queue every cold row's read first.
        advise_rows_willneed(self._table_fd, rows, table.shape[1])
        staged = torch.empty(
            (rows.numel(), table.shape[1]), dtype=torch.uint8, pin_memory=True
        )
        torch.index_select(table, 0, rows, out=staged)
        local = torch.full(ids.shape, -1, dtype=torch.int64)
        local[in_range] = inverse
        device = flat_ids.device
        staged = staged.to(device, non_blocking=True).view(self.weight.dtype)
        return staged, local.pin_memory().to(device, non_blocking=True)

    def _nvme_init_state(self):
        import os as _os
        import lk_moe

        dev = torch.device("cuda")
        S = 1 << 20
        RING = 1 << 20
        STAGE = 1 << 20
        rb = self.embedding_dim * (
            1 if self.weight.dtype == torch.float8_e4m3fn else 2
        )
        tag = torch.empty(S, dtype=torch.int64, device=dev).fill_(-1)
        rows = torch.zeros((S, rb), dtype=torch.uint8, device=dev)
        stat = torch.zeros(3, dtype=torch.int64, device=dev)
        err = torch.zeros(1, dtype=torch.int64, device=dev)
        h_ring = torch.full((RING,), -1, dtype=torch.int64, device="cpu").pin_memory()
        h_cnt = torch.zeros(2, dtype=torch.int64, device="cpu").pin_memory()
        d_ticket = torch.zeros(1 << 20, dtype=torch.int64, device=dev)
        h_stage = torch.full((STAGE, rb), 255, dtype=torch.uint8, device="cpu").pin_memory()
        fd = _os.open(self._nvme_reader.path, _os.O_RDONLY)
        direct_fd = 0
        if lk_nvme_direct(self._nvme):
            direct_fd = _os.open(self._nvme_reader.path,
                                 _os.O_RDONLY | _os.O_DIRECT)
        cache_bytes = lk_nvme_cache_bytes(self._nvme)
        ok = lk_moe.nvme_filler_attach(
            fd, rb, S,
            self.shard_indices.org_vocab_start_index,
            self.shard_indices.org_vocab_end_index,
            RING - 1,
            h_ring.data_ptr(), h_cnt.data_ptr(),
            [h_stage.data_ptr()], STAGE,
            direct_fd, cache_bytes,
        )
        if not ok:
            raise RuntimeError("PLE nvme filler attach failed")
        self._nvme_state = {
            "tag": tag, "rows": rows, "stat": stat, "err": err,
            "h_ring": h_ring, "h_cnt": h_cnt, "d_ticket": d_ticket,
            "h_stage": h_stage, "S": S, "rb": rb,
            "pin": torch.zeros(3, dtype=torch.int64, device="cpu").pin_memory(),
            "evt": torch.cuda.Event(), "n": 0,
        }

    def _nvme_gather(self, flat_ids, output):
        import lk_moe
        st = self._nvme_state
        if st is None:
            raise RuntimeError("PLE nvme gather before init")
        if not self._nvme_purged:
            self._nvme_reader.purge_after_load()
            self._nvme_purged = True
        n = flat_ids.numel()
        vlo, vhi = (
            self.shard_indices.org_vocab_start_index,
            self.shard_indices.org_vocab_end_index,
        )
        is_fp8 = self.weight.dtype == torch.float8_e4m3fn
        blk = self._block_d
        gate = lambda: lk_moe.nvme_gate(
            st["h_cnt"].data_ptr(), st["err"].data_ptr(), 300000,
            torch.cuda.current_stream().cuda_stream,
        )
        _ple_nvme_lookup[(n,)](
            flat_ids, output, st["tag"], st["rows"], st["d_ticket"],
            st["h_ring"].data_ptr(), st["h_cnt"].data_ptr(), st["stat"],
            S=st["S"], rb=st["rb"], ring_mask=(1 << 20) - 1,
            vlo=vlo, vhi=vhi, dim=self.embedding_dim,
            is_fp8=is_fp8, BLOCK_D=blk,
        )
        gate()
        _ple_nvme_merge[(n,)](
            flat_ids, output, st["tag"], st["rows"], st["d_ticket"],
            st["h_stage"].data_ptr(), st["stat"],
            S=st["S"], rb=st["rb"], stage_mask=(1 << 20) - 1,
            vlo=vlo, vhi=vhi, dim=self.embedding_dim,
            is_fp8=is_fp8, BLOCK_D=blk, BAD=True,
        )
        gate()
        st["n"] += 1
        if st["n"] % 64 == 0 and not torch.cuda.is_current_stream_capturing():
            st["pin"].copy_(st["stat"], non_blocking=True)
            st["evt"].record()
            if st["evt"].query():
                lk, ht, bd = st["pin"].tolist()
                if st["n"] % 1024 == 0:
                    fs = lk_moe.nvme_filler_stats()
                    logger.info(
                        "[ple-nvme] look=%d hit=%.1f%% bad=%d filler(cyc=%d"
                        " rows=%d MB=%d)", lk, ht * 100 / max(1, lk), bd,
                        fs["cycles"], fs["rows"], fs["bytes"] >> 20,
                    )
                    if bd:
                        raise RuntimeError(
                            "PLE nvme gather fault: bad=%d gate_err=%d"
                            % (bd, int(st["err"].sum().item())))
                st["stat"].zero_()

    def reduce(self, output: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
            if self.use_attn_tp_group:
                return attn_tp_all_reduce(output)
            return tensor_model_parallel_all_reduce(output)
        return output

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.gather(input_ids))


class Qwen4ExpPLELayer(nn.Module):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        layer_id: Optional[int] = None,
        ple_layer_index: int = 0,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.ple_embed_dim = config.ple_embed_dim
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            self.ple_embed_dim,
            ple_layer_index=ple_layer_index,
            quant_config=quant_config,
            prefix=f"{prefix}.ple_embedding" if prefix else "ple_embedding",
        )
        self.short_conv_dilation = self.ple_embedding.ngram_size
        self.short_conv_state_len = (
            self.conv_kernel_size - 1
        ) * self.short_conv_dilation
        self.conv_channels = self.hc_hidden_size
        self.key_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.conv_channels,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        norm_hidden = self.hc_hidden_size
        norm_group = self.hidden_size
        self.norm_key = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_query = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_conv = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_channels,
            out_channels=self.conv_channels,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_channels,
            padding=(self.conv_kernel_size - 1) * self.short_conv_dilation,
            dilation=self.short_conv_dilation,
            bias=False,
        )
        nn.init.zeros_(self.conv1d.weight)
        self._prefetch_stream = (
            torch.get_device_module().Stream() if config.ple_offload_embedding else None
        )
        self._graph_prefetch_buffers = {}
        self._eager_prefetch_buffer = None
        self._prefetch_state = None

    def _apply_ple_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        y = norm(x.flatten(-2, -1))
        return y.unflatten(-1, (self.hc_count, self.hidden_size))

    def _short_conv(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        short_conv = get_token_to_kv_pool().layer_router.read(
            self.layer_id, SHORT_CONV_PART
        )
        conv_state = short_conv.view.layer_cache(short_conv.view_layer_id)

        if _use_qwen4_varlen_prefill(
            batch.mode,
            batch.query_start_loc,
            x,
            self.conv1d.weight,
            conv_state,
            batch.state_indices,
            batch.req_indices,
            batch.token_offsets,
            self.short_conv_dilation,
        ):
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                fused_qwen4_varlen_conv,
            )

            track = _ple_track_targets(forward_batch, batch)
            track_indices, track_offsets = track if track is not None else (None, None)
            conv_output = fused_qwen4_varlen_conv(
                x,
                self.conv1d.weight,
                conv_state,
                batch.state_indices,
                batch.query_start_loc,
                batch.req_indices,
                batch.token_offsets,
                self.short_conv_dilation,
                track_indices=track_indices,
                track_offsets=track_offsets,
            )
            return F.silu(conv_output)

        if batch.use_decode_fast_path:
            # With tokens_per_seq=1 the padded/transpose path is x.unsqueeze(-1),
            # and each state boundary is a one-column shift; conv and SiLU stay native.
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                can_fuse_qwen4_short_conv_state,
                fused_qwen4_short_conv_state,
            )

            fused_state = can_fuse_qwen4_short_conv_state(
                conv_state, batch.state_indices, x
            )
            if fused_state:
                conv_input = fused_qwen4_short_conv_state(
                    conv_state, batch.state_indices, x
                )
            else:
                state = conv_state.index_select(0, batch.state_indices).to(
                    dtype=x.dtype
                )
                conv_input = torch.cat([state, x.unsqueeze(-1)], dim=-1)
            # The NPU kernel is graph-capturable and returns [B, C] directly.
            if _is_npu:
                conv_output = ple_short_conv(
                    conv_input,
                    self.conv1d.weight.to(dtype=x.dtype),
                    self.short_conv_dilation,
                    single_token=True,
                )
            else:
                conv_output = F.conv1d(
                    conv_input,
                    self.conv1d.weight.to(dtype=x.dtype),
                    bias=None,
                    dilation=self.short_conv_dilation,
                    groups=self.conv_channels,
                ).squeeze(-1)
            next_state = conv_input[:, :, batch.tokens_per_seq :]
            if not fused_state:
                conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, _ = track
                conv_state[track_indices] = next_state.to(dtype=conv_state.dtype)
            return F.silu(conv_output)

        block = _ple_conv_block_tokens(getattr(self, "conv_channels", 0))
        if batch.tokens_per_seq > block and not batch.mode.is_target_verify():
            return self._short_conv_blocked(x, forward_batch, batch, conv_state, block)

        state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
        padded_seq = x.new_zeros(
            (batch.lengths.shape[0], batch.tokens_per_seq, self.conv_channels)
        )
        padded_seq[batch.req_indices, batch.token_offsets] = x
        conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
        # Decode/verify use the graph-capturable NPU kernel. Its output is
        # already [B, W, C]; ordinary prefill retains native convolution.
        if _is_npu and (batch.mode.is_target_verify() or batch.mode.is_decode()):
            conv_output = ple_short_conv(
                conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                self.short_conv_dilation,
            )
        else:
            conv_output = F.conv1d(
                conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                bias=None,
                dilation=self.short_conv_dilation,
                groups=self.conv_channels,
            ).transpose(1, 2)

        if batch.mode.is_target_verify():
            intermediate_cache = short_conv.view.layer_intermediate_cache(
                short_conv.view_layer_id
            )
            if intermediate_cache is not None:
                if self.short_conv_state_len:
                    intermediate_state = (
                        conv_input.unfold(2, self.short_conv_state_len, 1)[
                            :, :, 1 : batch.tokens_per_seq + 1
                        ]
                        .permute(0, 2, 1, 3)
                        .contiguous()
                    )
                else:
                    intermediate_state = x.new_empty(
                        (
                            batch.lengths.shape[0],
                            batch.tokens_per_seq,
                            self.conv_channels,
                            0,
                        )
                    )
                valid_steps = batch.valid_tokens.reshape(
                    batch.lengths.shape[0], batch.tokens_per_seq, 1, 1
                )
                intermediate_state = torch.where(
                    valid_steps,
                    intermediate_state,
                    torch.zeros_like(intermediate_state),
                )
                intermediate_state = intermediate_state.to(
                    dtype=intermediate_cache.dtype
                )
                dst_indices_raw = batch.intermediate_state_indices
                if dst_indices_raw is None:
                    intermediate_cache[
                        : batch.lengths.shape[0], : batch.tokens_per_seq
                    ].copy_(intermediate_state)
                else:
                    intermediate_cache[
                        dst_indices_raw.to(dtype=torch.long), : batch.tokens_per_seq
                    ] = intermediate_state
        else:
            state_cols = torch.arange(
                self.short_conv_state_len, device=x.device, dtype=torch.long
            )

            def _gather_at(offsets: torch.Tensor) -> torch.Tensor:
                return conv_input.gather(
                    2,
                    (offsets.unsqueeze(1) + state_cols.unsqueeze(0))
                    .unsqueeze(1)
                    .expand(-1, self.conv_channels, -1),
                )

            next_state = _gather_at(batch.lengths)
            conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            # Same boundary mamba uses, into the slot the radix tree reads.
            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, track_offsets = track
                conv_state[track_indices] = _gather_at(track_offsets).to(
                    dtype=conv_state.dtype
                )

        return F.silu(conv_output[batch.req_indices, batch.token_offsets])

    def _short_conv_blocked(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
        conv_state: torch.Tensor,
        block: int,
    ) -> torch.Tensor:
        """Padded-conv over a super-chunk without materializing [rows, CAP, C].

        Each pass convolves one token-axis block per row, prefixed by a gather
        of the state_len tokens right before the window (from x, or from the
        pool state where the request starts inside the block). The depthwise
        receptive field is exactly that window, so outputs and the final state
        match the single dense conv column for column.
        """
        device = x.device
        state_len = self.short_conv_state_len
        channels = self.conv_channels
        total = x.shape[0]
        rows = batch.lengths.shape[0]
        starts = torch.cumsum(batch.lengths, dim=0) - batch.lengths
        state_cols = torch.arange(state_len, device=device, dtype=torch.long)
        state_rows = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
        weight = self.conv1d.weight.to(dtype=x.dtype)
        positions = torch.arange(total, device=device)

        def _tokens_before(ends: torch.Tensor) -> torch.Tensor:
            # local ends -> [rows, C, state_len] holding tokens [ends-S, ends),
            # falling back to the pool state where ends - S + c < 0.
            loc = ends.unsqueeze(1) - state_len + state_cols
            from_x = loc.view(rows, 1, state_len) >= 0
            idx = (starts.unsqueeze(1) + loc).clamp(min=0, max=total - 1)
            token_side = (
                x.index_select(0, idx.reshape(-1))
                .reshape(rows, state_len, channels)
                .transpose(1, 2)
            )
            state_side = torch.gather(
                state_rows,
                2,
                (loc + state_len).clamp(min=0, max=state_len - 1)
                .unsqueeze(1)
                .expand(rows, channels, state_len),
            )
            return torch.where(from_x, token_side, state_side)

        # State commits read x only, so they run before the in-place loop below.
        conv_state[batch.state_indices] = _tokens_before(batch.lengths).to(
            dtype=conv_state.dtype
        )
        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, track_offsets = track
            conv_state[track_indices] = _tokens_before(track_offsets).to(
                dtype=conv_state.dtype
            )

        # Blocks run high to low and write their silu result into x in place:
        # every read (window tokens, left context) lives at or below the block's
        # own range, which earlier iterations never touched. No [total, C]
        # output tensor is ever materialized.
        for hi in range(total, 0, -block):
            lo = max(hi - block, 0)
            window_lo = (lo - starts).clamp(min=0).minimum(batch.lengths)
            window_hi = (hi - starts).clamp(min=0).minimum(batch.lengths)
            width = int((window_hi - window_lo).max().item())
            seq_block = x.new_zeros((rows, width, channels))
            req_block = batch.req_indices[lo:hi]
            edge = starts + window_lo
            # Invalid (padding-slot) tokens keep their value irrelevant by the
            # forward's valid mask, so clamping their column is safe.
            col_block = (
                (positions[lo:hi] - edge.index_select(0, req_block))
                .clamp_(min=0)
                .clamp_(max=width - 1)
            )
            _declare_ple_conv_block(rows, width, channels)
            seq_block[req_block, col_block] = x[lo:hi]
            conv_input = x.new_empty((rows, channels, state_len + width))
            conv_input[:, :, :state_len].copy_(_tokens_before(window_lo))
            conv_input[:, :, state_len:].copy_(seq_block.transpose(1, 2))
            del seq_block
            conv_block = F.conv1d(
                conv_input,
                weight,
                bias=None,
                dilation=self.short_conv_dilation,
                groups=channels,
            ).transpose(1, 2)
            del conv_input
            x[lo:hi] = conv_block[req_block, col_block]
            torch.ops.aten.silu_(x[lo:hi])

        return x

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if self._prefetch_state is not None:
            self._consume_prefetched_embeddings(forward_batch)
        else:
            self.ple_embedding.forward_idle(forward_batch)

    def _allocate_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        offloaded_embedding = self.ple_embedding.ngram_embedding
        return offloaded_embedding.allocate_output(
            (lookup_tokens, self.ple_embed_dim), lookup_ids.device
        )

    def _get_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        # Breakable replays keep capture mode on but prefetch inside an eager
        # break with live token counts, so only real capture uses graph buffers.
        if get_is_capture_mode() and not is_in_breakable_cuda_graph():
            buffer = self._graph_prefetch_buffers.get(lookup_tokens)
            if buffer is None:
                buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
                self._graph_prefetch_buffers[lookup_tokens] = buffer
            return buffer

        buffer = self._eager_prefetch_buffer
        if buffer is None or buffer.shape[0] < lookup_tokens:
            buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
            self._eager_prefetch_buffer = buffer
        return buffer[:lookup_tokens]

    def start_prefetch(
        self,
        batch: Optional[_PLEBatch],
        forward_batch: ForwardBatch,
    ) -> None:
        """Gather PLE rows via UVA while the preceding decoder layer runs."""
        if self._prefetch_stream is None:
            return
        if self._prefetch_state is not None:
            raise RuntimeError("PLE prefetch state was not consumed before reuse")
        if batch is None:
            if not self.ple_embedding.gather_dp_tokens:
                return
            physical_tokens = forward_batch.input_ids.numel()
            ngram_ids = forward_batch.input_ids.new_zeros(
                (physical_tokens, self.ple_embedding.ngram_heads)
            )
        else:
            physical_tokens = batch.physical_tokens
            ngram_ids = self.ple_embedding.compute_ngram_ids(batch)

        lookup_ids, semantic_tokens = self.ple_embedding._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        lookup_tokens = lookup_ids.shape[0]
        if lookup_tokens == 0:
            return
        prefetched = self._get_prefetch_buffer(lookup_tokens, lookup_ids)
        output_view = prefetched.view(lookup_tokens, self.ple_embedding.ngram_heads, -1)
        offloaded_embedding = self.ple_embedding.ngram_embedding

        stream = self._prefetch_stream
        stream.wait_stream(torch.get_device_module().current_stream())
        lookup_ids.record_stream(stream)
        with torch.get_device_module().stream(stream):
            offloaded_embedding.gather(lookup_ids, out=output_view)
        self._prefetch_state = prefetched, semantic_tokens, physical_tokens

    def _consume_prefetched_embeddings(
        self, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if self._prefetch_state is None:
            raise RuntimeError("PLE prefetch state is missing")
        embeddings, semantic_tokens, physical_tokens = self._prefetch_state
        torch.get_device_module().current_stream().wait_stream(self._prefetch_stream)
        embeddings = self.ple_embedding.ngram_embedding.reduce(embeddings)
        embeddings = embeddings * self.ple_embedding.ngram_embedding.weight_scale
        embeddings = self.ple_embedding._finish_embedding_lookup(
            embeddings,
            semantic_tokens,
            forward_batch,
            physical_tokens,
        )
        self._prefetch_state = None
        return embeddings

    def drop_prefetch(self) -> None:
        if self._prefetch_state is not None:
            torch.get_device_module().current_stream().wait_stream(
                self._prefetch_stream
            )
            self._prefetch_state = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
        accumulate_into: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        sp_active = layernorm_sp.runs_sp(_get_ple_forward_mode(forward_batch))
        hidden_rows = hidden_states.shape[0] if sp_active else batch.processed_tokens
        hidden_states = hidden_states[:hidden_rows]
        block = _ple_conv_block_tokens(getattr(self, "conv_channels", 0))
        if (
            not sp_active
            and not batch.use_decode_fast_path
            and not batch.mode.is_target_verify()
            and batch.tokens_per_seq > block
            and not self.ple_embedding.gather_dp_tokens
        ):
            # The blocked path chunks the conv over its own token window and is
            # not sequence-parallel aware, so it stays off whenever SP runs.
            return self._forward_blocked(
                hidden_states, forward_batch, batch, block, accumulate_into
            )
        if self._prefetch_state is not None:
            embeddings = self._consume_prefetched_embeddings(forward_batch)
        else:
            embeddings = self.ple_embedding(batch, forward_batch)
        if sp_active:
            embeddings = _pad_token_rows(embeddings, batch.physical_tokens)
            embeddings = layernorm_sp.shard_token_rows(
                embeddings, group=get_parallel().tp_group
            )
        key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)
        token_count = hidden_states.shape[0]
        hidden_size = self.hidden_size
        hc_count = self.hc_count
        if hidden_states.shape[-1] != hc_count * hidden_size:
            raise RuntimeError(
                "PLE hidden size does not match its hyper-connection layout: "
                f"expected {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
            )
        key = key.reshape(token_count, hc_count, hidden_size)
        query = hidden_states.reshape(token_count, hc_count, hidden_size)
        key_normed = self._apply_ple_norm(self.norm_key, key)
        query_normed = self._apply_ple_norm(self.norm_query, query)
        from sglang.kernels.ops.elementwise.qwen4_gate import (
            can_fuse_qwen4_gate_reduce,
            fused_qwen4_gate_reduce,
        )

        fused_gate_reduce = (
            self.ple_embedding.enable_ple_fusion
            and batch.mode.is_target_verify()
            and can_fuse_qwen4_gate_reduce(key_normed, query_normed, value)
        )
        if fused_gate_reduce:
            gated_value = fused_qwen4_gate_reduce(key_normed, query_normed, value)
        else:
            gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
            gate = gate / math.sqrt(hidden_size)
            fused_gate_value = False
            if batch.use_decode_fast_path:
                from sglang.kernels.ops.elementwise.qwen4_gate import (
                    can_fuse_qwen4_gate_value,
                    fused_qwen4_gate_value,
                )

                fused_gate_value = can_fuse_qwen4_gate_value(gate, value)
            if fused_gate_value:
                gated_value = fused_qwen4_gate_value(gate, value)
            else:
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gate = torch.sigmoid(gate)
                gated_value = gate * value.unsqueeze(-2)
        gated_value_normed = self._apply_ple_norm(self.norm_conv, gated_value)
        gated_value = gated_value.flatten(-2)
        gated_value_normed = gated_value_normed.flatten(-2)
        if (
            not _is_npu
            and self.ple_embedding.enable_ple_fusion
            and batch.mode.is_target_verify()
        ):
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                can_fuse_qwen4_verify_conv,
                fused_qwen4_verify_conv,
            )

            short_conv = get_token_to_kv_pool().layer_router.read(
                self.layer_id, SHORT_CONV_PART
            )
            intermediate_cache = short_conv.view.layer_intermediate_cache(
                short_conv.view_layer_id
            )
            conv_args = (
                gated_value_normed,
                gated_value,
                self.conv1d.weight,
                short_conv.view.layer_cache(short_conv.view_layer_id),
                batch.state_indices,
                batch.valid_tokens,
                batch.tokens_per_seq,
                self.short_conv_dilation,
                intermediate_cache,
            )
            if can_fuse_qwen4_verify_conv(*conv_args):
                output = fused_qwen4_verify_conv(
                    *conv_args,
                    intermediate_state_indices=batch.intermediate_state_indices,
                )
                return _pad_token_rows(output, batch.physical_tokens)
        if sp_active:
            full_conv_input = layernorm_sp.all_gather_token_rows(
                gated_value_normed,
                total_rows=batch.processed_tokens,
                group=get_parallel().tp_group,
            )
            conv_output = self._short_conv(full_conv_input, forward_batch, batch)
            conv_output = layernorm_sp.shard_token_rows(
                _pad_token_rows(conv_output, batch.physical_tokens),
                group=get_parallel().tp_group,
            )
            output = gated_value + conv_output
            if not batch.use_decode_fast_path:
                valid_tokens = layernorm_sp.shard_token_rows(
                    _pad_token_rows(
                        batch.valid_tokens.unsqueeze(-1), batch.physical_tokens
                    ),
                    group=get_parallel().tp_group,
                )
                output = torch.where(
                    valid_tokens,
                    output,
                    torch.zeros_like(output),
                )
            return output
        # One conv call per forward, and it must be this one. _short_conv also writes
        conv_output = self._short_conv(
            gated_value_normed,
            forward_batch,
            batch,
        )
        # gated_value is dead after this sum: fold in place, and mask in place
        # (torch.where + zeros_like would peak at three [tokens, C] tensors).
        output = gated_value.add_(conv_output)
        if not batch.use_decode_fast_path:
            output.masked_fill_(~batch.valid_tokens.unsqueeze(-1), 0.0)
        return _pad_token_rows(output, batch.physical_tokens)

    def _forward_blocked(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
        block: int,
        accumulate_into: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Whole-shell PLE pass in token blocks over a super-chunk.

        The dense pass keeps ~4 CAP-sized token intermediates (embedding
        gather, key/value projections, gated value, its norm). The shell is
        token-parallel, so this blocks all of it: the conv reads its left
        context from a per-row carry buffer (initialised from the pool state,
        updated block by block) instead of a materialised [tokens, C] input.
        Convolving carry+window reproduces the dense conv column for column,
        so state, track snapshots and outputs match the single dense pass.

        With ``accumulate_into`` the per-block result folds straight into the
        residual stream (in place, row ranges never revisited): no CAP-sized
        output tensor and no full-width add; returns None. Without it a fresh
        [tokens, C] output is materialised and returned (dense semantics).
        """
        device = hidden_states.device
        total = hidden_states.shape[0]
        rows = batch.lengths.shape[0]
        channels = self.conv_channels
        state_len = self.short_conv_state_len
        starts = torch.cumsum(batch.lengths, dim=0) - batch.lengths
        state_cols = torch.arange(state_len, device=device, dtype=torch.long)
        pool = get_req_to_token_pool()
        conv_state = pool.short_conv_layer_cache(self.layer_id)
        state_rows = conv_state.index_select(0, batch.state_indices).to(
            dtype=hidden_states.dtype
        )
        carry = state_rows.clone()
        weight = self.conv1d.weight.to(dtype=hidden_states.dtype)
        positions = torch.arange(total, device=device)

        if self._prefetch_state is not None:
            # The prefetch buffer is already [tokens, ple_embed_dim]
            # (allocate_output's shape), same as the dense forward's input.
            embeddings = self._consume_prefetched_embeddings(forward_batch)
            ngram_embedding = None
        else:
            ngram_ids = self.ple_embedding.compute_ngram_ids(batch)
            embeddings = None
            ngram_embedding = self.ple_embedding.ngram_embedding

        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            # Values are buffered and committed after the working state, in
            # the dense pass's write order (state first, track wins).
            track_state = torch.zeros(
                (rows, channels, state_len),
                dtype=hidden_states.dtype,
                device=device,
            )
            track_ready = torch.zeros(rows, dtype=torch.bool, device=device)

        if accumulate_into is not None:
            output = accumulate_into[:total]
            accumulating = True
        else:
            output = hidden_states.new_empty((total, channels))
            accumulating = False

        # Fixed-capacity conv staging, allocated once per pass: a per-block
        # width-varying (re)allocation churns the caching allocator exactly at
        # the memory-tight super-chunk stages (fragmented reserved-but-
        # unusable blocks -> OOM on the next block). Every read below stays
        # inside [0, width + state_len) of the current block's writes
        # (causal depthwise window, carry/track gathers), so stale bytes in
        # the reused tail can never reach an output column.
        w_max = min(block, total)
        _declare_ple_conv_block(rows, w_max, channels)
        seq_buf = hidden_states.new_zeros((rows, w_max, channels))
        conv_buf = hidden_states.new_empty((rows, channels, state_len + w_max))

        for lo in range(0, total, block):
            hi = min(lo + block, total)
            tok = slice(lo, hi)

            if embeddings is not None:
                emb = embeddings[tok]
            else:
                emb = (
                    ngram_embedding(ngram_ids[tok]) * ngram_embedding.weight_scale
                ).flatten(-2)
            key, _ = self.key_proj(emb)
            value, _ = self.value_proj(emb)

            token_count = hi - lo
            key = key.reshape(token_count, self.hc_count, self.hidden_size)
            query = hidden_states[tok].reshape(
                token_count, self.hc_count, self.hidden_size
            )
            key_normed = self._apply_ple_norm(self.norm_key, key)
            query_normed = self._apply_ple_norm(self.norm_query, query)
            gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
            gate = gate / math.sqrt(self.hidden_size)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gate = torch.sigmoid(gate)
            gated_value = gate * value.unsqueeze(-2)
            gated_value_normed = self._apply_ple_norm(
                self.norm_conv, gated_value
            ).flatten(-2)
            gated_value = gated_value.flatten(-2)

            window_lo = (lo - starts).clamp(min=0).minimum(batch.lengths)
            window_hi = (hi - starts).clamp(min=0).minimum(batch.lengths)
            width = int((window_hi - window_lo).max().item())
            req_block = batch.req_indices[tok]
            edge = starts + window_lo
            col_block = (
                (positions[tok] - edge.index_select(0, req_block))
                .clamp_(min=0)
                .clamp_(max=width - 1)
            )
            seq_buf[req_block, col_block] = gated_value_normed
            conv_input = conv_buf
            # Prefix = tokens [window_lo - S, window_lo): the carry where the
            # local offset is inside this forward, the pool state where the
            # request starts (same fallback as the blocked dense-input conv).
            loc = window_lo.unsqueeze(1) - state_len + state_cols
            from_carry = loc.view(rows, 1, state_len) >= 0
            # carry's columns already align with state_cols (its right edge is
            # this block's window_lo for every row it holds), so only the pool
            # side needs a gather (it stays anchored at the request start).
            state_side = torch.gather(
                state_rows,
                2,
                (loc + state_len)
                .clamp(min=0, max=state_len - 1)
                .unsqueeze(1)
                .expand(rows, channels, state_len),
            )
            conv_input[:, :, :state_len].copy_(
                torch.where(from_carry, carry, state_side)
            )
            conv_input[:, :, state_len : state_len + width].copy_(
                seq_buf[:, :width].transpose(1, 2)
            )
            del gated_value_normed

            # Track commit: first block whose window right edge reaches the
            # boundary offset; the state [off-S, off) is fully inside this
            # block's conv_input span (its left end is window_lo - S <= off).
            if track is not None:
                _, track_offsets = track
                hit = (~track_ready) & (window_hi > window_lo) & (
                    track_offsets <= window_hi
                )
                if bool(hit.any()):
                    track_state[hit] = conv_input[hit].gather(
                        2,
                        (track_offsets[hit] - window_lo[hit])
                        .unsqueeze(1)
                        .unsqueeze(-1)
                        .expand(-1, channels, state_len)
                        + state_cols,
                    )
                track_ready |= hit

            conv_block = F.conv1d(
                conv_input,
                weight,
                bias=None,
                dilation=self.short_conv_dilation,
                groups=channels,
            ).transpose(1, 2)
            if state_len:
                # Right edge is the ROW's window_hi, not the shared block
                # width: rows with fewer tokens in this block must not pull
                # the padding columns into their carry.
                present = window_hi > window_lo
                next_carry = torch.gather(
                    conv_input,
                    2,
                    ((window_hi - window_lo).view(rows, 1, 1) + state_cols)
                    .expand(rows, channels, state_len),
                )
                carry = torch.where(present.view(-1, 1, 1), next_carry, carry)

            conv_out = conv_block[req_block, col_block]
            del conv_block
            torch.ops.aten.silu_(conv_out)
            out_block = gated_value.add_(conv_out)
            out_block.masked_fill_(~batch.valid_tokens[tok].unsqueeze(-1), 0.0)
            if accumulating:
                # Query rows were consumed above (into query_normed) and the
                # carry path never reads hidden_states, so an in-place add on
                # this block's rows is safe; padding rows stay as hidden+0.
                output[tok].add_(out_block)
            else:
                output[tok] = out_block

        conv_state[batch.state_indices] = carry.to(dtype=conv_state.dtype)
        if track is not None:
            # Rows never hit (zero-length rows): their boundary is the request
            # start, i.e. exactly the pool state, as the dense pass commits.
            track_state[~track_ready] = state_rows[~track_ready]
            conv_state[track[0]] = track_state.to(dtype=conv_state.dtype)
        if accumulating:
            return None
        return _pad_token_rows(output, batch.physical_tokens)


class _MixStreams:
    """The layer stack's terminal read: the gated mix down to one stream. The
    stack ends on the mix, with no final norm after it."""

    def __init__(self, hyper_connection_mixer, prepared_norm=None):
        self.hyper_connection_mixer = hyper_connection_mixer
        self.prepared_norm = prepared_norm

    def __call__(self, hidden_states):
        return self.hyper_connection_mixer.mix(
            hidden_states, prepared_norm=self.prepared_norm
        )[0]


@dataclass
class _HCNorms:
    """Prepared norms for one layer invocation; never carried across PLE or PP."""

    attn_input: Optional[torch.Tensor]
    next_norm: Optional[GroupedGemmaRMSNorm]
    ffn_input: Optional[torch.Tensor] = None
    output: Optional[torch.Tensor] = None


def _fused_kv_fp4_supported(x: torch.Tensor, head_dim: int) -> bool:
    if not x.is_cuda or head_dim & (head_dim - 1) or head_dim % 16:
        return False
    if _is_cuda:
        return torch.cuda.get_device_capability(x.device) >= (8, 9)
    return is_gfx95_supported()


def _kv_fp4_round_trip(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    if not _fused_kv_fp4_supported(x, head_dim):
        return fake_quant_compressed_kv(x)
    from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import (
        rope_tail_fake_quant_fp4,
    )

    return rope_tail_fake_quant_fp4(
        x.view(x.shape[0], x.shape[1] // head_dim, head_dim),
        None,
        0,
        compressed_kv=True,
    ).view(x.shape)


def _has_ple(layer_id, config) -> bool:
    return (layer_id + 1) in config.ple_layer_ids


def _shards_rows_over_cp(forward_batch: ForwardBatch) -> bool:
    """A CP extend under CP-TP group sharing: every layer runs on this rank's
    zigzag token rows, and the GDN and the PLE gather the sequence in global
    token order where they need it. The batch metadata stays global."""
    return (
        get_parallel().enable_cp_tp_group_sharing
        and forward_batch.attn_cp_metadata is not None
        and is_cp_active(forward_batch)
    )


def _linear_attn_options():
    """Linear attention scans the sequence in token order, and its output owes
    the sum over the group its heads are partitioned over."""
    return dict(
        tp_group=(
            SumGroup.TP if linear_attn_parallel_group() == "tp" else SumGroup.ATTN_TP
        ),
        in_token_order=True,
    )


def _qwen4_exp_stage_facts(config, layer_id, *, residual=None, linear_attention=False):
    """The attention and FFN stages a gated hyper-connection layer of either
    kind declares: the model's shared declaration function (see make_layers),
    which the layer declares itself with. ``residual`` is the layer's own
    reads and updates of the streams; without it, the stages declare what
    those do. A PLE layer's attention read needs every row, for the PLE
    embedding is computed for all of them. ``linear_attention`` for a GDN
    layer."""
    if residual is None:
        residual = GatedResidualState.facts(
            attn_reads_every_row=_has_ple(layer_id, config)
        )
    sparse = _qwen3_5_is_moe(config)
    return (
        declare_attn(
            read=residual.attn_readout,
            update=residual.attn_update,
            **(_linear_attn_options() if linear_attention else {}),
        ),
        declare_ffn(
            sparse=sparse,
            next_layer_sparse=sparse,
            read=residual.ffn_readout,
            update=residual.ffn_update,
        ),
    )


def _build_qwen4_exp_stages(config, layer_id, residual, *, linear_attention=False):
    """The attention and FFN stage boundaries of one gated hyper-connection
    layer, declared by _qwen4_exp_stage_facts with the layer's own reads and
    updates (``residual``).

    Each read normalizes the streams itself, so neither stage binds a norm, and
    the writes are gated injections, so neither stage offers a fused
    add-and-norm candidate.
    """
    attn, ffn = _qwen4_exp_stage_facts(
        config, layer_id, residual=residual, linear_attention=linear_attention
    )
    return append_stages((attn, None), (ffn, None))


def _prepare_decode_moe_comm(mlp):
    # qwen4_decode pulls in CUDA-only communication kernels (tvm_ffi), so
    # only import it where its Blackwell decode path can be enabled.
    if not (_is_cuda and isinstance(mlp, Qwen2MoeSparseMoeBlock)):
        return None
    from sglang.srt.layers.moe.qwen4_decode import prepare_qwen4_decode_comm

    return prepare_qwen4_decode_comm(mlp)


def _sp_moe_keeps_local_rows() -> bool:
    a2a = get_moe_a2a_backend()
    return a2a.is_deepep() or a2a.is_megamoe()


class Qwen4ExpLayerExtensionMixin:
    stage_facts = staticmethod(_qwen4_exp_stage_facts)

    def _init_qwen4_exp_layer_extensions(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        linear_attention: bool = False,
    ) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.ple = None
        self._ple_forward_batch = None
        self._ple_batch = None
        self._hc_norms = None
        self._hc_stream_fb = None

        # The gated reads normalize the streams themselves, so these layers
        # have neither of the norms their base class builds.
        for attr_name in ("input_layernorm", "post_attention_layernorm"):
            if hasattr(self, attr_name):
                delattr(self, attr_name)

        if _has_ple(layer_id, config):
            ple_layer_ids_sorted = sorted(set(config.ple_layer_ids))
            ple_layer_index = {
                abs_id: index for index, abs_id in enumerate(ple_layer_ids_sorted)
            }[layer_id + 1]
            # Strip the block-type segment like the dense mlp (PLE is attn's sibling);
            # else the quant prefix misses the ckpt skip-list -> NaN.
            ple_prefix = prefix.replace(".linear_attn", "").replace(".self_attn", "")
            self.ple = Qwen4ExpPLELayer(
                config,
                quant_config=quant_config,
                prefix=f"{ple_prefix}.ple" if ple_prefix else "ple",
                layer_id=layer_id,
                ple_layer_index=ple_layer_index,
            )

        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )
        _hc_state = GatedResidualState(
            expand=self._widen_streams,
            attn_mix=self._attn_mix,
            ffn_mix=self._ffn_mix,
            attn_combine=self._attn_combine,
            ffn_combine=self._ffn_combine,
            # The PLE embedding is computed for every row.
            attn_reads_every_row=_has_ple(layer_id, config),
        )
        # only the row probe reads this: it says which ring row this layer's
        # combine records into
        _hc_state.lk_layer_id = layer_id
        self.attn_boundary, self.ffn_boundary = _build_qwen4_exp_stages(
            config,
            layer_id,
            _hc_state.residual_ops(),
            linear_attention=linear_attention,
        )

        self._decode_moe_comm = _prepare_decode_moe_comm(self.mlp)

    @contextmanager
    def hc_norms(self, prepared_norm, next_norm):
        norms = _HCNorms(prepared_norm, next_norm)
        # A prepared norm can only follow its residual without row movement.
        self._hc_norms = (
            norms
            if get_parallel().attn_dp_size == 1
            and get_parallel().attn_cp_size == 1
            and get_parallel().moe_ep_size == 1
            and not get_attn_tp_context().input_scattered
            and get_moe_a2a_backend().is_none()
            else None
        )
        try:
            yield norms
        finally:
            self._hc_norms = None

    def _widen_streams(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Open the layer stack's input into one stream per hyper connection.
        An MTP draft is handed streams that are already widened."""
        hc_dim = self.hc_count * self.hidden_size
        if hidden_states.shape[-1] == hc_dim:
            return hidden_states
        assert hidden_states.shape[-1] == self.hidden_size
        stream = self._qwen4_hc_stream(hidden_states.shape[0])
        if stream is not None:
            stream.unflatten(-1, (self.hc_count, self.hidden_size)).copy_(
                hidden_states.unsqueeze(-2)
            )
            return stream
        return torch.cat([hidden_states for _ in range(self.hc_count)], dim=-1)

    def _qwen4_hc_stream(self, rows: int):
        """Static hc-stream slice ([rows, hc*hidden]) for an active super-chunk
        forward, else None (= the allocating path). The buffer is model-owned,
        CAP-sized, allocated before the KV pool profiles memory; the widen
        seeds it with the hc replication and every combine writes back through
        it (row-local math, bit-identical). Decode / capture / no-plan never
        route here."""
        buf = getattr(self, "_hc_stream_buf", None)
        if buf is None or rows == 0 or rows > buf.shape[0]:
            return None
        fb = self._hc_stream_fb
        if fb is None or get_is_capture_mode():
            return None
        from sglang.srt.layers.attention.super_chunk_backend import (
            super_chunk_token_plan,
        )

        if super_chunk_token_plan(fb) is None:
            return None
        return buf[:rows]

    def _attn_mix(self, residual: torch.Tensor):
        """The attention stage's read. A PLE layer's embedding is this layer's
        own contribution to the streams and joins them before the read."""
        if self.ple is not None:
            residual = self._add_ple_embedding(residual)
        prepared_norm = (
            self._hc_norms.attn_input
            if self._hc_norms is not None and self.ple is None
            else None
        )
        return self.attn_hyper_connection.mix(residual, prepared_norm=prepared_norm)

    def _attn_combine(self, hidden_states, residuals):
        in_place = self._qwen4_hc_stream(residuals[0].shape[0]) is not None
        if self._hc_norms is None:
            return self.attn_hyper_connection.combine(
                hidden_states,
                residuals,
                in_place=in_place,
            )
        hidden_states, self._hc_norms.ffn_input = (
            self.attn_hyper_connection.combine_and_normalize(
                hidden_states,
                residuals,
                self.mlp_hyper_connection.hc_norm,
                in_place=in_place,
            )
        )
        return hidden_states

    def _ffn_mix(self, residual):
        prepared_norm = self._hc_norms.ffn_input if self._hc_norms is not None else None
        return self.mlp_hyper_connection.mix(residual, prepared_norm=prepared_norm)

    def _ffn_combine(self, hidden_states, residuals):
        in_place = self._qwen4_hc_stream(residuals[0].shape[0]) is not None
        if self._hc_norms is None:
            return self.mlp_hyper_connection.combine(
                hidden_states,
                residuals,
                in_place=in_place,
            )
        hidden_states, self._hc_norms.output = (
            self.mlp_hyper_connection.combine_and_normalize(
                hidden_states,
                residuals,
                self._hc_norms.next_norm,
                in_place=in_place,
            )
        )
        return hidden_states

    def _add_ple_embedding(self, residual: torch.Tensor) -> torch.Tensor:
        forward_batch, ple_batch = self._ple_forward_batch, self._ple_batch
        if is_in_breakable_cuda_graph() and forward_batch.forward_mode.is_extend():
            output = torch.empty_like(residual)
            _breakable_ple_forward(
                ple=self.ple, hidden_states=residual, batch=ple_batch, output=output
            )
            return output
        if ple_batch is None:
            if not _get_ple_forward_mode(forward_batch).is_idle():
                raise RuntimeError("non-idle Qwen4 PLE forward is missing its batch")
            self.ple.forward_idle(forward_batch)
            return residual
        if _shards_rows_over_cp(forward_batch):
            # The n-gram window and the short conv read the sequence in global
            # token order: run on the gathered rows, keep this rank's rows.
            full_rows = cp_gather_after_forward(residual, forward_batch)
            embedding = self.ple(full_rows, forward_batch, ple_batch)
            return residual + cp_shard_hidden_states(embedding, forward_batch)
        if self._qwen4_hc_stream(residual.shape[0]) is not None:
            # Super-chunk: the PLE shell folds its per-block result straight
            # into the (static) residual stream. No CAP-sized sum tensor.
            embedding = self.ple(
                residual, forward_batch, ple_batch, accumulate_into=residual
            )
            if embedding is None:
                return residual
            residual.add_(embedding)
            return residual
        return residual + self.ple(residual, forward_batch, ple_batch)

    def _prepare_attn_stage(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        ple_batch: Optional[Union[_PLEBatch, _BreakablePLEBatch]],
        captured: Optional[AuxHiddenStateAccumulator] = None,
    ) -> torch.Tensor:
        self._hc_stream_fb = forward_batch
        # The read runs inside prepare and reaches the PLE batch through the
        # layer for the duration of that call.
        self._ple_forward_batch, self._ple_batch = forward_batch, ple_batch
        try:
            hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
        finally:
            self._ple_forward_batch = self._ple_batch = None
        if captured is not None:
            captured.capture(hidden_states)
        return hidden_states

    def _run_ffn_stage(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        self._hc_stream_fb = forward_batch
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        # Draft only (see lk_row_record_point): the three numbers the FFN stage
        # turns over, so that "the graph got the same rows and gave back a
        # different one" says WHICH of these moved.
        lk_row_record_point(hidden_states, "ffn_in")
        if (
            self._decode_moe_comm is not None
            and hidden_states.shape[0] == 1
            and hidden_states.dtype == torch.bfloat16
            and not get_attn_tp_context().input_scattered
            and not torch.compiler.is_compiling()
        ):
            from sglang.srt.layers.moe.qwen4_decode import qwen4_decode_moe

            hidden_states = qwen4_decode_moe(
                hidden_states, self.mlp, self._decode_moe_comm
            )
            lk_row_record_point(hidden_states, "moe_out")
            out = self.ffn_boundary.complete_now(
                hidden_states, forward_batch, already_reduced=True
            )
            lk_row_record_point(out, "layer_out")
            return out
        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
            if isinstance(self.mlp, Qwen2MoeSparseMoeBlock):
                if get_forward().sp_active:
                    if _sp_moe_keeps_local_rows():
                        with get_forward().scoped(sp_active=False):
                            hidden_states = self.mlp(
                                hidden_states,
                                forward_batch,
                                defer_finalize=False,
                            )
                    else:
                        hidden_states = layernorm_sp.run_replicated_token_rows(
                            hidden_states,
                            lambda full_tokens: self.mlp(
                                full_tokens,
                                forward_batch,
                                defer_finalize=False,
                            ),
                            output_is_tp_partial=not post_experts_output_is_complete(
                                is_tp_path=True
                            ),
                        )
                else:
                    hidden_states = self.mlp(
                        hidden_states,
                        forward_batch,
                        defer_finalize=ffn_exit.defer_moe_finalize,
                    )
            else:
                hidden_states = self.mlp(hidden_states)
        lk_row_record_point(hidden_states, "moe_out")
        out = ffn_exit.finish(hidden_states)
        lk_row_record_point(out, "layer_out")
        return out


class Qwen4ExpLinearDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5LinearDecoderLayer
):
    stage_facts = staticmethod(partial(_qwen4_exp_stage_facts, linear_attention=True))

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            alt_stream,
            is_nextn,
            build_stages=False,
        )
        self._init_qwen4_exp_layer_extensions(
            config, layer_id, quant_config, prefix, linear_attention=True
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        **kwargs,
    ):
        forward_batch = kwargs.get("forward_batch", None)

        hidden_states = self._prepare_attn_stage(
            hidden_states,
            forward_batch,
            kwargs.get("ple_batch"),
            kwargs.get("captured_last_layer_outputs"),
        )
        lk_row_record_gate(hidden_states, getattr(self, "layer_id", None), "a")
        lk_dbg_dump(hidden_states, getattr(self, "layer_id", None), "a", forward_batch)

        if not forward_batch.forward_mode.is_idle():
            if get_forward().sp_active:
                hidden_states = layernorm_sp.run_replicated_token_rows(
                    hidden_states,
                    lambda full_tokens: self.linear_attn(full_tokens, forward_batch),
                    output_is_tp_partial=True,
                )
            else:
                hidden_states = self.linear_attn(hidden_states, forward_batch)

        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        lk_row_record_gate(hidden_states, getattr(self, "layer_id", None), "b")
        lk_dbg_dump(hidden_states, getattr(self, "layer_id", None), "b", forward_batch)
        # Draft only. The gate above shares its ring row with the combine
        # recorder, so its per-row columns are the combine's branch sums; this is
        # the same tensor read as plain rows.
        lk_row_record_point(hidden_states, "attn_out")
        # how far the attention that just ran was told to read, and which slots
        # it wrote (row probe)
        lk_row_record_length(forward_batch, getattr(self, "layer_id", None))
        lk_row_record_write(forward_batch, getattr(self, "layer_id", None))
        return self._run_ffn_stage(hidden_states, forward_batch)


class Qwen4ExpAttentionDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5AttentionDecoderLayer
):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        config.attn_output_gate = True
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            alt_stream,
            is_nextn,
            build_stages=False,
        )
        from sglang.srt.layers.attention.qsa.config import is_qwen_qsa
        from sglang.srt.layers.attention.qsa.glue import build_qsa_indexer

        self.is_qsa = is_qwen_qsa(config)
        self.kv_fp4_quant = (
            config.source_model_type in QWEN4_MODEL_TYPES
            and get_model().kv_cache_dtype != "fp4_e4m3_block16"
        )
        # The prefill graphs' top-k bridges, newest first. Buckets share the newest.
        self._qsa_prefill_topk_bridges: list = []
        if self.is_qsa:
            self.indexer = build_qsa_indexer(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.indexer" if prefix else "indexer",
                rotary_emb=self.rotary_emb,
            )
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)

    def _compute_qsa_topk_indices(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if is_in_breakable_cuda_graph() and forward_batch.forward_mode.is_extend():
            rows = hidden_states.shape[0]
            bridges = self._qsa_prefill_topk_bridges
            output = (
                bridges[0][:rows] if bridges and bridges[0].shape[0] >= rows else None
            )
            # A capture records the bridge it is given; the warmup before it
            # allocates one.
            assert output is not None or _current_capture_var.get() is None, (
                "qsa top-k bridge not allocated before capture"
            )
            _breakable_qsa_indexer(
                layer=self,
                hidden_states=hidden_states,
                positions=positions,
                output=output,
            )
            if output is None:  # first run: the break allocated the bridge
                output = bridges[0][:rows]
            return output
        return self._compute_qsa_topk_indices_eager(
            hidden_states=hidden_states,
            positions=positions,
            forward_batch=forward_batch,
        )

    def _compute_qsa_topk_indices_eager(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata

        backend = get_attn_backend()
        child_index = getattr(forward_batch, "super_chunk_child_index", None)
        if child_index is not None:
            # Super-chunk loop: metadata/pool bookkeeping must resolve through
            # the sub-chunk's own backend (== today's per-chunk indexer call).
            child_fn = getattr(backend, "super_chunk_child_backend", None)
            if child_fn is not None:
                backend = child_fn(child_index)
        sparse_backend = backend.resolve(forward_batch.forward_mode)
        should_reuse = getattr(sparse_backend, "should_reuse_mtp_sparse_indices", None)
        if should_reuse is not None and should_reuse(forward_batch):
            # MTP decode steps reuse the draft-extend's target-aligned
            # selection; the indexer never runs inside the decode graph.
            return sparse_backend.lookup_mtp_sparse_indices(
                forward_batch, self.layer_id
            )
        indexer_metadata = get_qsa_indexer_metadata(
            sparse_backend, self.layer_id, forward_batch
        )
        indexer_kwargs = {}
        if _shards_rows_over_cp(forward_batch):
            # Prefill CP: this rank's rows select against the index keys of the
            # whole sequence, gathered in token order with the RoPE positions
            # the model split (the batch keeps them whole).
            indexer_kwargs["cp_global_rope_positions"] = (
                forward_batch.mrope_positions
                if positions.ndim == 2
                else forward_batch.positions
            )
        topk_indices = self.indexer(
            hidden_states,
            positions,
            forward_batch,
            indexer_metadata,
            **indexer_kwargs,
        )
        should_capture = getattr(
            sparse_backend, "should_capture_mtp_sparse_indices", None
        )
        if should_capture is not None and should_capture(forward_batch):
            sparse_backend.capture_mtp_sparse_indices(
                topk_indices, forward_batch, self.layer_id, metadata=indexer_metadata
            )
        return topk_indices

    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        overlap_indexer = (
            self.is_qsa
            and self.alt_stream is not None
            and get_is_capture_mode()
            # Graph breaks must stay off the decode overlap stream.
            and not is_in_breakable_cuda_graph()
            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
        )
        attention_kwargs = {}
        if overlap_indexer:
            # Safe to overlap: the indexer reads only hidden_states/positions,
            # and writes QSA-private pool buffers.
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)

        # Super-chunk forward: run qkv/gate/o_proj inside the sub-chunk loop so
        # no [CAP, qkv] intermediate outlives its chunk (the wrapper-level loop
        # can only slice tensors that were already projected at full size).
        # The indexer joins the loop too (causal; its pool writes and MTP
        # capture follow the same order as today's per-chunk forwards), so no
        # [CAP, ...] indexer tensor outlives its chunk. Capture-mode overlap
        # is mutually exclusive with the plan.
        from sglang.srt.layers.attention.super_chunk_backend import (
            super_chunk_collect,
            super_chunk_token_plan,
        )

        plan = None if overlap_indexer else super_chunk_token_plan(forward_batch)
        if plan is not None:
            # mrope (VL checkpoints) carries positions as [axes, tokens]; the
            # token axis is the LAST one, not dim 0.
            pos_is_2d = positions.ndim == 2

            def _band(band):
                tok = slice(band.lo, band.hi)
                pos_sl = (
                    positions[:, band.lo : band.hi] if pos_is_2d else positions[tok]
                )
                qsa_kwargs = {}
                if self.is_qsa:
                    qsa_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
                        hidden_states[tok], pos_sl, band.child_fb
                    )
                q, k, v, gate = self._prepare_qkv_gate(
                    positions=pos_sl,
                    hidden_states=hidden_states[tok],
                    forward_batch=band.child_fb,
                )
                return self._attend_and_project(
                    q, k, v, gate, band.child_fb, **qsa_kwargs
                )

            return super_chunk_collect(plan, _band)

        q, k, v, gate = self._prepare_qkv_gate(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )
        if self.kv_fp4_quant:
            k = _kv_fp4_round_trip(k, self.head_dim)
            v = _kv_fp4_round_trip(v, self.head_dim)

        if overlap_indexer:
            with torch.cuda.stream(self.alt_stream):
                topk_indices = self._compute_qsa_topk_indices(
                    hidden_states, positions, forward_batch
                )
            current_stream.wait_stream(self.alt_stream)
            # Allocated on alt_stream, consumed by attention on the current
            # stream; tell the caching allocator before alt_stream is reused.
            topk_indices.record_stream(current_stream)
            attention_kwargs["topk_indices"] = topk_indices
        elif self.is_qsa:
            if _shards_rows_over_cp(forward_batch) and not get_is_capture_mode():
                # Every CP rank issues the K/V gather before the index-key
                # gather, overlapping it with the indexer's local computation.
                get_attn_backend().resolve(forward_batch.forward_mode).prefetch_cp_kv(
                    self.attn, k, v, forward_batch
                )
            attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
                hidden_states, positions, forward_batch
            )

        return self._attend_and_project(
            q, k, v, gate, forward_batch, **attention_kwargs
        )

    def _attend_and_project(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        **attention_kwargs,
    ) -> torch.Tensor:
        if gate is not None and "topk_indices" in attention_kwargs and q.is_cuda:
            attention_kwargs["output_gate"] = gate
            gate = None
        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)
        if gate is not None:
            if attn_output.is_cuda:
                # The strided 3D gate view feeds the kernel directly, so the
                # gate reshape copy disappears along with the sigmoid + mul.
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
            else:
                gate = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
                attn_output = attn_output * torch.sigmoid(gate)
        output, _ = self.o_proj(attn_output)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ):
        hidden_states = self._prepare_attn_stage(
            hidden_states,
            forward_batch,
            kwargs.get("ple_batch"),
            kwargs.get("captured_last_layer_outputs"),
        )
        lk_row_record_gate(hidden_states, getattr(self, "layer_id", None), "a")
        lk_dbg_dump(hidden_states, getattr(self, "layer_id", None), "a", forward_batch)

        if not forward_batch.forward_mode.is_idle():
            if get_forward().sp_active:
                hidden_states = layernorm_sp.run_replicated_token_rows(
                    hidden_states,
                    lambda full_tokens: self.self_attention(
                        positions=positions,
                        hidden_states=full_tokens,
                        forward_batch=forward_batch,
                    ),
                    output_is_tp_partial=True,
                    total_rows=positions.shape[-1],
                )
            else:
                hidden_states = self.self_attention(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                )

        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        lk_row_record_gate(hidden_states, getattr(self, "layer_id", None), "b")
        lk_dbg_dump(hidden_states, getattr(self, "layer_id", None), "b", forward_batch)
        # Draft only. The gate above shares its ring row with the combine
        # recorder, so its per-row columns are the combine's branch sums; this is
        # the same tensor read as plain rows.
        lk_row_record_point(hidden_states, "attn_out")
        # how far the attention that just ran was told to read, and which slots
        # it wrote (row probe)
        lk_row_record_length(forward_batch, getattr(self, "layer_id", None))
        lk_row_record_write(forward_batch, getattr(self, "layer_id", None))
        return self._run_ffn_stage(hidden_states, forward_batch)


ALL_DECODER_LAYER_TYPES = {
    "attention": Qwen4ExpAttentionDecoderLayer,
    "full_attention": Qwen4ExpAttentionDecoderLayer,
    "linear_attention": Qwen4ExpLinearDecoderLayer,
}


class Qwen4ExpModel(Qwen3_5ForCausalLM):
    decoder_layer_types = ALL_DECODER_LAYER_TYPES
    capture_final_mix = False
    # Reserved by the runner before the KV pool sizes itself.
    aux_pack_area = None

    def reserve_aux_pack_area(
        self, *, layer_ids, rows: int, dtype: torch.dtype, device
    ) -> int:
        if not layer_ids or rows <= 0:
            return 0
        self.aux_pack_area = torch.empty(
            (int(rows), len(layer_ids) * int(self.config.hidden_size)),
            dtype=dtype,
            device=device,
        )
        return self.aux_pack_area.numel() * self.aux_pack_area.element_size()

    def _aux_collector(self, forward_batch: ForwardBatch):
        """Where this forward's captures go. The packer writes every capture
        straight into its column of one packed buffer; the list form has to hold
        K private captures alive until the cat, so its peak is twice the pack's.
        """
        num_captures = len(self.layers_to_capture)
        if forward_batch.aux_hidden_states_buffer is not None:
            return AuxHiddenStatePacker.for_batch(forward_batch, num_captures)
        return AuxHiddenStatePacker(num_captures, area=self.aux_pack_area)

    def set_dflash_layers_to_capture(self, layers_to_capture: list[int]):
        num_layers = self.config.num_hidden_layers
        self.capture_final_mix = num_layers in layers_to_capture
        super().set_dflash_layers_to_capture(
            [layer_id for layer_id in layers_to_capture if layer_id != num_layers]
        )
        self.layers_to_capture = layers_to_capture

    def _build_embed_tokens(self, config: Qwen4ExpTextConfig) -> nn.Module:
        if not self.pp_group.is_first_rank:
            return PPMissingLayer()
        return VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
            use_attn_tp_group=is_dp_attention_enabled(),
        )

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        is_nextn: bool = False,
    ) -> None:
        if _use_aiter and is_gfx95_supported():
            register_gfx950_unquantized_gemm_shapes(
                rowmajor_weights=_GFX950_ROWMAJOR_WEIGHTS
            )
        super().__init__(config, quant_config, prefix, is_nextn)
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.has_ple = any(
            self.layers[layer_id].ple is not None
            for layer_id in range(self.start_layer, self.end_layer)
        )
        self.ple_ngram_size = int(config.ngram_size) if self.has_ple else None
        self.ple_ngram_eos_token_id = (
            int(config.eos_token_id) if self.ple_ngram_size is not None else None
        )
        if hasattr(self, "norm"):
            delattr(self, "norm")
        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = (
            GatedResidual(hc_config, use_combine=False)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )

        # Super-chunk forwards keep the inter-layer hc stream in ONE static
        # CAP-sized buffer (cat-into at layer 0, in-place combines after each
        # block_output). Allocated at model-init so the KV pool's free-memory
        # profile already accounts for it (same placement rule as the lk_moe
        # arena); decode / capture / non-super-chunk / oversized forwards
        # never touch it and keep the allocating path.
        self._hc_stream_buf = None
        _stream_cap = get_super_chunk_size()
        if _stream_cap > 0 and self.hc_count > 1:
            self._hc_stream_buf = torch.empty(
                (_stream_cap, self.hc_count * self.hidden_size),
                dtype=torch.bfloat16,
                device=torch.cuda.current_device(),
            )
            for _layer in self.layers:
                _layer._hc_stream_buf = self._hc_stream_buf
            # Allocated through the caching allocator before the KV pool
            # profiles free memory, so _profile_available_bytes already
            # charges it; log the exact figure for the pool ledger.
            logger.info(
                "Super-chunk hc stream: static buffer %d x %d bf16 = %.3f GB "
                "per rank (charged to the KV pool profile at init).",
                _stream_cap,
                self.hc_count * self.hidden_size,
                self._hc_stream_buf.numel() * 2 / (1 << 30),
            )

    def prewarm_fused_hc(self) -> None:
        # Every layer's HC sites share one kernel specialization; the mixer has no inject.
        self.layers[self.start_layer].attn_hyper_connection.prewarm_fused_hc()
        if self.pp_group.is_last_rank:
            self.hyper_connection_mixer.prewarm_fused_hc()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_tokens(input_ids)
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            # Only the first stage embeds multimodal inputs; the last stage needs
            # them for the MTP draft prefill, so relay them with the hidden states.
            mm_input_embeds = pp_proxy_tensors.tensors.get("mm_input_embeds")
            if mm_input_embeds is not None:
                forward_batch.mm_input_embeds = mm_input_embeds
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )

        shards_rows = _shards_rows_over_cp(forward_batch)
        if shards_rows:
            hidden_states, positions = cp_split_before_forward(
                hidden_states, positions, forward_batch
            )

        breakable_ple = (
            self.has_ple
            and is_in_breakable_cuda_graph()
            and forward_batch.forward_mode.is_extend()
        )
        ple_batch = None
        if breakable_ple:
            ple_batch = _BreakablePLEBatch()
            _breakable_prepare_ple_batch(
                input_ids=input_ids,
                ngram_size=self.ple_ngram_size,
                ngram_eos_token_id=self.ple_ngram_eos_token_id,
                holder=ple_batch,
            )
        elif self.has_ple:
            ple_batch = _prepare_ple_batch(
                input_ids=input_ids,
                forward_batch=forward_batch,
                ngram_size=self.ple_ngram_size,
                ngram_eos_token_id=self.ple_ngram_eos_token_id,
            )
        aux_hidden_states = (
            self._aux_collector(forward_batch) if self.layers_to_capture else None
        )
        prepared_norm = None
        try:
            for i in range(self.start_layer, self.end_layer):
                layer = self.layers[i]
                if i + 1 < self.end_layer:
                    next_ple = self.layers[i + 1].ple
                    if next_ple is not None:
                        if breakable_ple:
                            _breakable_ple_prefetch(ple=next_ple, batch=ple_batch)
                        else:
                            next_ple.start_prefetch(
                                batch=ple_batch, forward_batch=forward_batch
                            )
                next_norm = None
                if i + 1 < self.end_layer:
                    next_layer = self.layers[i + 1]
                    if next_layer.ple is None:
                        next_norm = next_layer.attn_hyper_connection.hc_norm
                elif self.pp_group.is_last_rank:
                    next_norm = self.hyper_connection_mixer.hc_norm
                with (
                    get_global_expert_distribution_recorder().with_current_layer(i),
                    layer.hc_norms(prepared_norm, next_norm) as norms,
                ):
                    hidden_states = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                        ple_batch=ple_batch,
                        captured_last_layer_outputs=(
                            aux_hidden_states
                            if getattr(layer, "_is_layer_to_capture", False)
                            else None
                        ),
                    )

                prepared_norm = norms.output
        except Exception:
            # Callers may catch a failed forward and reuse the model.
            for i in range(self.start_layer, self.end_layer):
                ple = self.layers[i].ple
                if ple is not None:
                    ple.drop_prefetch()
            raise

        if breakable_ple:
            _breakable_commit_ple_batch(batch=ple_batch)
        else:
            _commit_ple_batch(batch=ple_batch, forward_batch=forward_batch)

        if not self.pp_group.is_last_rank:
            # The streams ride in the widened hidden state: the FFN write-back
            # already wrote them, so to_pp sends no separate residual.
            proxy_tensors = residual_batch.to_pp(hidden_states, forward_batch)
            if forward_batch.mm_input_embeds is not None:
                proxy_tensors["mm_input_embeds"] = forward_batch.mm_input_embeds
            return proxy_tensors

        hc_hidden_states = hidden_states
        hidden_states = residual_batch.final_norm(
            hidden_states,
            forward_batch,
            _MixStreams(self.hyper_connection_mixer, prepared_norm),
        )
        if self.capture_final_mix:
            aux_hidden_states.capture(hidden_states)
        if shards_rows:
            hidden_states = cp_gather_after_forward(hidden_states, forward_batch)
            # Only hidden-state capture reads the streams; gather them for it.
            capture = forward_batch.capture_hidden_mode
            hc_hidden_states = (
                cp_gather_after_forward(hc_hidden_states, forward_batch)
                if capture is not None and capture.need_capture()
                else None
            )
        if forward_batch.forward_mode.is_idle():
            hc_hidden_states = None
        return hidden_states, hc_hidden_states, aux_hidden_states


class Qwen4ExpVLModel(Qwen4ExpModel):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.last_hc_hidden_states = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    @staticmethod
    def _captured_hc_hidden_states(
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Optional[torch.Tensor]:
        if not layernorm_sp.runs_sp(forward_batch.forward_mode):
            return hidden_states
        capture = forward_batch.capture_hidden_mode
        if capture is None or not capture.need_capture():
            return None
        return layernorm_sp.sp_exit_gather(
            hidden_states,
            num_tokens=input_ids.shape[0],
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[Any] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.last_hc_hidden_states = None
        # mm routine passes input_ids=None; PLE needs the real ids.
        if input_ids is None:
            input_ids = forward_batch.input_ids
        model_output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            inputs_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if isinstance(model_output, PPProxyTensors):
            return model_output
        hidden_states, hc_hidden_states, aux_hidden_states = model_output
        if hc_hidden_states is not None:
            hc_hidden_states = self._captured_hc_hidden_states(
                hc_hidden_states,
                input_ids,
                forward_batch,
            )
        self.last_hc_hidden_states = hc_hidden_states
        if self.layers_to_capture:
            return hidden_states, pack_aux_hidden_states(aux_hidden_states)
        return hidden_states


def _expert_mapping_matcher(expert_params_mapping):
    """The entries of ``expert_params_mapping`` whose weight name occurs in a
    checkpoint name, in mapping order: what a scan of the whole mapping visits,
    without testing every expert of every projection for each name."""
    by_weight_name = {}
    for index, mapping in enumerate(expert_params_mapping):
        by_weight_name.setdefault(mapping[1], (index, mapping))
    projections = sorted({name.split(".")[2] for name in by_weight_name})
    if not projections:
        return lambda name: ()
    # Lookahead so overlapping occurrences are found, as substring tests would.
    pattern = re.compile(
        r"(?=(experts\.\d+\.(?:" + "|".join(map(re.escape, projections)) + r")\.))"
    )

    def match(name: str):
        hits = {
            by_weight_name[found]
            for found in pattern.findall(name)
            if found in by_weight_name
        }
        return [mapping for _, mapping in sorted(hits)]

    return match


class Qwen4ExpForConditionalGeneration(Qwen3VLForConditionalGeneration):
    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping
    hf_to_sglang_mapper = None
    capture_hc_with_aux = False

    def should_apply_lora(self, module_name: str) -> bool:
        return module_name.startswith("model.layers.")

    def prepare_before_cuda_graph_capture(self, model_runner) -> None:
        prepare = getattr(self.model, "prepare_before_cuda_graph_capture", None)
        if prepare is not None:
            prepare(model_runner)

    shared_experts_appended_by_layer = True

    @staticmethod
    def is_unused_checkpoint_weight(name: str) -> bool:
        return "rotary_emb.inv_freq" in name or "mtp" in name

    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return Qwen4ExpVLModel.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )

    @staticmethod
    def num_fusable_shared_experts(hf_config) -> int:
        return Qwen4ExpVLModel.num_fusable_shared_experts(hf_config)

    def __init__(
        self,
        config: Qwen4ExpConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        language_model_cls=Qwen4ExpVLModel,
    ) -> None:
        super().__init__(config, quant_config, prefix, language_model_cls)
        # A fused shared expert is loaded into routed slot `num_experts`.
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        rope_config = getattr(self.config, "rope_parameters", None) or getattr(
            self.config, "rope_scaling", {}
        )
        self.is_mrope_enabled = (
            "mrope_section" in rope_config and not self.language_model_only
        )
        self.deepstack_visual_indexes = (
            self.visual.deepstack_visual_indexes if self.visual is not None else []
        )

    def get_embed_and_head(self):
        embed = self.model.embed_tokens.weight if self.pp_group.is_first_rank else None
        head = self.lm_head.weight if self.pp_group.is_last_rank else None
        return embed, head

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            get_embedding=get_embedding,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        hc_hidden_states = self.model.last_hc_hidden_states
        if hc_hidden_states is not None and isinstance(output, LogitsProcessorOutput):
            if not self.capture_aux_hidden_states:
                output.hidden_states = hc_hidden_states
            elif self.capture_hc_with_aux and output.hidden_states is not None:
                output.hidden_states = torch.cat(
                    (output.hidden_states, hc_hidden_states), dim=-1
                )
        return output

    def _load_qwen4_exp_ple_buffer(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        buffers: dict,
        loaded_buffers: Set[str],
    ) -> bool:
        if ".ple.ple_embedding." not in name:
            return False
        buffer_name = name.rsplit(".", 1)[-1]
        if buffer_name.startswith("hashstats_"):
            return True
        if buffer_name == "token_lookup":
            return True
        if buffer_name not in {
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
            "weight_scale",
        }:
            return False
        buffer = buffers.get(name)
        if buffer is None:
            return False
        if buffer.shape != loaded_weight.shape:
            raise ValueError(
                f"Shape mismatch for {name}: expected {tuple(buffer.shape)}, "
                f"got {tuple(loaded_weight.shape)}"
            )
        buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
        loaded_buffers.add(name)
        return True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            # Checkpoints use the qwen3.5 head-first in_proj layout,
            # matching Qwen3_5GatedDeltaNet's forward, not qwen3-next's group-first.
            ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
            ("in_proj_qkvz.", "in_proj_z.", 3),
            ("in_proj_ba.", "in_proj_b.", 0),
            ("in_proj_ba.", "in_proj_a.", 1),
        ]

        num_experts = getattr(self.config, "num_experts", None)
        # A fused shared expert lives in routed slot `num_experts`, so the
        # mapping has to cover one more expert than the config declares.
        num_fused_shared_experts = self.num_fused_shared_experts
        expert_params_mapping = (
            FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=num_experts + num_fused_shared_experts,
            )
            if num_experts is not None
            else []
        )
        fused_expert_params_mapping = [
            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
        ]
        match_expert_params = _expert_mapping_matcher(expert_params_mapping)
        ignore_suffixes = (
            ".bias",
            "_bias",
            ".k_scale",
            "_k_scale",
            ".v_scale",
            "_v_scale",
            ".weight_scale_inv",
            "_weight_scale_inv",
            ".input_scale_inv",
            "_input_scale_inv",
            "_weight_scale",
            "_input_scale",
        )

        def load_fused_expert_weights(
            name: str,
            params_dict: dict,
            loaded_weight: torch.Tensor,
            shard_id: str,
            num_experts: int,
        ) -> bool:
            if name not in params_dict:
                return False
            param = params_dict[name]
            weight_loader = param.weight_loader
            for expert_id in range(num_experts):
                weight_loader(
                    param,
                    loaded_weight[expert_id],
                    name,
                    shard_id,
                    expert_id,
                )
            return True

        def copy_ple_rows_to_tp_embedding(
            emb, loaded_weight: torch.Tensor, row_start: int, row_end: int
        ) -> None:
            tp_start = getattr(
                emb, "storage_row_start", emb.shard_indices.org_vocab_start_index
            )
            tp_end = getattr(
                emb, "storage_row_end", emb.shard_indices.org_vocab_end_index
            )
            ov_start = max(row_start, tp_start)
            ov_end = min(row_end, tp_end)
            if ov_start < ov_end:
                local_start = ov_start - tp_start
                src_start = ov_start - row_start
                n_rows = ov_end - ov_start
                emb.weight.data[local_start : local_start + n_rows].copy_(
                    loaded_weight[src_start : src_start + n_rows].to(
                        device=emb.weight.device, dtype=emb.weight.dtype
                    )
                )

        # Print warning once per load_weights() call
        ple_warned_downcast = False

        def load_qwen4_exp_ple_shard(name: str, loaded_weight: torch.Tensor) -> bool:
            nonlocal ple_warned_downcast

            if ".ngram_embedding.shard_" not in name:
                return False
            import re

            match = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
            if not match:
                return False
            shard_idx = int(match.group(1))
            mod_prefix = name[: name.index(".ngram_embedding.shard_")]
            ple_mod = ple_modules.get(mod_prefix)
            if ple_mod is None:
                return False
            emb = ple_mod.ngram_embedding
            if (
                loaded_weight.dtype == torch.float8_e4m3fn
                and emb.weight.dtype != torch.float8_e4m3fn
            ):
                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # offload gathers from pinned host memory; a swapped-in
                    # pageable tensor would fault in the Triton kernel.
                    raise ValueError(
                        "fp8 PLE auto-switch is unsupported with "
                        "ple_offload_embedding; set "
                        'text_config.ple_embedding_dtype="float8_e4m3fn" instead'
                    )
                logger.info(
                    "PLE embedding switched to fp8 storage: %s (%s)",
                    mod_prefix,
                    tuple(emb.weight.data.shape),
                )
                old_weight_data = emb.weight.data
                # StartupWeightLoadManager enforces tensor identity/dtype; this
                # swap breaks that contract if the model is ever enrolled.
                emb.weight = torch.nn.Parameter(
                    torch.empty_like(old_weight_data, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                del old_weight_data
                # params_dict was snapshotted before the loop; drop the stale
                # entry or it pins the old bf16 storage until load end.
                params_dict.pop(f"{mod_prefix}.ngram_embedding.weight", None)
                torch.cuda.empty_cache()
            if (
                emb.weight.dtype == torch.float8_e4m3fn
                and loaded_weight.dtype != torch.float8_e4m3fn
            ):
                if not ple_warned_downcast:
                    ple_warned_downcast = True
                    logger.warning(
                        "PLE checkpoint shards are %s but the embedding storage "
                        "is fp8 (ple_embedding_dtype / fp8 quant config); "
                        "downcasting is lossy",
                        loaded_weight.dtype,
                    )
            shard_size = (
                emb.org_vocab_size + ple_num_sync_shards - 1
            ) // ple_num_sync_shards
            shard_start = shard_idx * shard_size
            actual_rows = loaded_weight.shape[0]
            shard_end = shard_start + actual_rows
            if (isinstance(emb, Qwen4ExpPinnedHostEmbedding) and emb._nvme):
                skip = emb._nvme_skip_verified
                if skip is None:
                    skip = False
                    reader = emb._nvme_reader
                    tp_start = emb.shard_indices.org_vocab_start_index
                    tp_end = emb.shard_indices.org_vocab_end_index
                    ov_start = max(shard_start, tp_start)
                    ov_end = min(shard_end, tp_end)
                    if reader is not None and ov_start < ov_end:
                        from sglang.srt.layers.ple_host_table import (
                            ple_nvme_matches_checkpoint,
                        )
                        skip = ple_nvme_matches_checkpoint(
                            reader.path,
                            reader.row_bytes,
                            ov_start - tp_start,
                            ov_end - tp_start,
                            loaded_weight[ov_start - shard_start : ov_end - shard_start],
                        )
                        if skip:
                            logger.info(
                                "PLE nvme table verified against this checkpoint "
                                "on disk (%.1f GiB) - skipping load-time rewrite "
                                "for %s",
                                emb._nvme_reader._nbytes / 2**30, mod_prefix)
                    emb._nvme_skip_verified = skip
                if skip:
                    loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
                    return True
            copy_ple_rows_to_tp_embedding(emb, loaded_weight, shard_start, shard_end)
            loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
            return True

        params_dict = dict(self.named_parameters(remove_duplicate=False))
        buffers = dict(self.named_buffers())

        ple_modules = {
            mod_name: mod
            for mod_name, mod in self.named_modules()
            if isinstance(mod, Qwen4ExpNGramEmbedding)
        }
        text_config = getattr(self.config, "text_config", self.config)
        ple_num_sync_shards = int(
            getattr(
                text_config,
                "split_ngram_parts",
                getattr(self.config, "split_ngram_parts", 512),
            )
        )
        loaded_params: Set[str] = set()
        loaded_buffers: Set[str] = set()
        loaded_shard_params: Set[str] = set()
        skipped_visual_count = 0

        # PLE host tables are derived artifacts stored outside the checkpoint.
        # If every table on this rank was fully built for this fingerprint by an
        # earlier boot, the derived file is authoritative: drop the shard keys
        # before get_tensor so a reused boot neither reads nor rewrites them.
        ple_host_embeddings = [
            mod.ngram_embedding
            for mod in ple_modules.values()
            if isinstance(mod.ngram_embedding, Qwen4ExpPinnedHostEmbedding)
        ]
        ple_offload_backends = {
            ple_backend(emb.weight) for emb in ple_host_embeddings
        }
        ple_build_marker = bool(ple_host_embeddings) and ple_offload_backends <= {
            "file",
            "nvme",
        }
        ple_reuse_skipped = False
        if ple_build_marker:
            from sglang.srt.model_loader.weight_utils import (
                add_weight_skip_predicate,
            )
            from sglang.srt.layers.ple_host_table import ple_table_is_ready

            ple_ready = all(
                ple_table_is_ready(emb.weight, _ple_table_fingerprint(emb))
                for emb in ple_host_embeddings
            )
            if ple_ready:
                add_weight_skip_predicate(_PLE_NGRAM_SHARD_KEY)
                for mod_prefix in ple_modules:
                    loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
                ple_reuse_skipped = True
                logger.info(
                    "PLE host tables verified from the ready marker - skipped "
                    "checkpoint load for %d table(s)",
                    len(ple_host_embeddings),
                )
            else:
                ple_reuse_skipped = False

        for name, loaded_weight in weights:
            if self.is_unused_checkpoint_weight(name):
                continue
            if "visual" in name and self.language_model_only:
                skipped_visual_count += 1
                continue
            if "language_model" in name:
                name = name.replace("model.language_model.", "model.")
            if ".self_attn." in name:
                name = name.replace(".self_attn", "")
            if name.endswith(".k_proj.k_scale"):
                name = name.replace(".k_proj.k_scale", ".attn.k_scale")
            elif name.endswith(".v_proj.v_scale"):
                name = name.replace(".v_proj.v_scale", ".attn.v_scale")

            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue

            if self._load_qwen4_exp_ple_buffer(
                name, loaded_weight, buffers, loaded_buffers
            ):
                continue
            if load_qwen4_exp_ple_shard(name, loaded_weight):
                continue
            if ".ple.ple_embedding.ngram_embedding." in name and name.endswith(
                ".weight"
            ):
                raise ValueError(
                    f"unsupported PLE weight layout (expected shard_N shards): {name}"
                )

            if (
                self.config.tie_word_embeddings
                and self.pp_group.is_last_rank
                and "model.embed_tokens.weight" in name
                and "lm_head.weight" in params_dict
            ):
                lm_head_param = params_dict["lm_head.weight"]
                weight_loader = getattr(
                    lm_head_param, "weight_loader", default_weight_loader
                )
                weight_loader(lm_head_param, loaded_weight)

            if (
                not self.pp_group.is_last_rank
                and "model.hyper_connection_mixer." in name
            ):
                continue

            if num_fused_shared_experts > 0 and "mlp.shared_expert." in name:
                # Map mlp.shared_expert.xx_proj to mlp.experts.{num_experts}.xx_proj
                name = name.replace(
                    "mlp.shared_expert.",
                    f"mlp.experts.{num_experts}.",
                )

            is_fused_expert = (
                "experts.gate_up_proj" in name or "experts.down_proj" in name
            )

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "visual" in name or "mlp.experts" in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if (
                    mapped_name.endswith(ignore_suffixes)
                    and mapped_name not in params_dict
                ):
                    continue
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                param.weight_loader(param, loaded_weight, shard_id)
                name = mapped_name
                break
            else:
                is_expert_weight = False
                current_expert_params_mapping = (
                    fused_expert_params_mapping
                    if is_fused_expert
                    else match_expert_params(name)
                )
                for mapping in current_expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    if "visual" in name or self.config.encoder_only:
                        continue
                    is_expert_weight = True
                    mapped_name = name.replace(weight_name, param_name)
                    if is_fused_expert:
                        if "experts.gate_up_proj" in name:
                            gate_weight, up_weight = loaded_weight.chunk(2, dim=-2)
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                gate_weight,
                                "w1",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                up_weight,
                                "w3",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                        else:
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                loaded_weight,
                                shard_id,
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                    else:
                        if (
                            mapped_name.endswith(ignore_suffixes)
                            and mapped_name not in params_dict
                        ):
                            continue
                        param = params_dict[mapped_name]
                        weight_loader = param.weight_loader
                        weight_loader(
                            param,
                            loaded_weight,
                            mapped_name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                    name = mapped_name
                    break
                else:
                    if is_expert_weight:
                        continue
                    if "visual" in name:
                        name = name.replace("attn.qkv.", "attn.qkv_proj.")
                        name = name.replace("model.visual.", "visual.")
                    if name.endswith(ignore_suffixes) and name not in params_dict:
                        continue
                    if name.endswith("_scale") and name not in params_dict:
                        assert abs(loaded_weight.item() - 1.0) < 1e-6, (
                            f"Expected 1.0, got {loaded_weight.item()} in skipped {name}"
                        )
                        continue
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        logger.warning(
                            "Parameter %s not found while loading Qwen4-Exp VL weights",
                            name,
                        )
                        continue
            loaded_params.add(name)

        loaded_params.update(loaded_buffers)
        loaded_params.update(loaded_shard_params)

        if skipped_visual_count > 0:
            logger.info(
                f"[language_model_only] Qwen4 load_weights: skipped "
                f"{skipped_visual_count} visual weights"
            )

        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.finalize_fused_in_proj()

        self._maybe_quantize_lm_head_fp8_blockwise()

        # This run built (or verified) every derived table from the checkpoint:
        # record it so the next boot can skip the read entirely.
        if ple_build_marker and not ple_reuse_skipped:
            from sglang.srt.layers.ple_host_table import ple_table_mark_ready

            for emb in ple_host_embeddings:
                ple_table_mark_ready(emb.weight, _ple_table_fingerprint(emb))

        return loaded_params

    def _maybe_quantize_lm_head_fp8_blockwise(self) -> None:
        # One-shot swap at load time, never lazy: the decode CUDA graphs must
        # capture the final head form. The NEXTN draft shares this module via
        # set_lm_head_from_target, so quantizing here covers both runners.
        if not get_exec().features.enable_fp8_lm_head:
            return
        if not self.pp_group.is_last_rank or self.config.tie_word_embeddings:
            return
        if quantize_lm_head_to_fp8_block128(self.lm_head):
            logger.info("Quantized lm_head to FP8 e4m3 with 128x128 block scales")

    def reserve_aux_pack_area(self, *, layer_ids, rows, dtype, device) -> int:
        if not self.pp_group.is_last_rank or not layer_ids:
            return 0
        return self.model.reserve_aux_pack_area(
            layer_ids=layer_ids, rows=rows, dtype=dtype, device=device
        )

    def precompile_kernels_after_loading(self) -> None:
        from sglang.srt.layers.quantization.unquant import precompile_splitk_tactics

        if precompile_splitk_tactics():
            logger.info("Precompiled BF16 split-K GEMM tactics for Qwen4-Exp")
        self.model.prewarm_fused_hc()

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        text_config = getattr(config, "text_config", config)
        if getattr(text_config, "num_experts", None) is None:
            return None
        return ModelConfigForExpertLocation(
            num_layers=text_config.num_hidden_layers,
            num_logical_experts=text_config.num_experts,
            num_groups=None,
        )


EntryClass = [Qwen4ExpForConditionalGeneration]

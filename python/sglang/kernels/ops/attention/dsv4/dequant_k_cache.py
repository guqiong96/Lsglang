from typing import Optional, Union

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import is_hip_runtime
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.quantization.fp8_bytes import (
    e4m3_from_byte,
    fp8_loads_from_bytes,
)
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.kernels.ops.quantization.fp8_utils import ue8m0_to_fp32 as _ue8m0_to_fp32
from sglang.srt.utils import is_gfx95_supported

fp8_dtype = torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn

# v4 KV cache layout (see kvcache.dsv4_main_kv_store._set_k_and_s_triton_kernel):
#   per-token: 448 fp8 nope + 64 bf16 rope (= 576 contiguous bytes) +
#              7 ue8m0 scales padded to 8 bytes.
#   per-page:  [token 0..P-1 nope+rope (P*576 bytes)] [token 0..P-1 scale (P*8 bytes)]
#              padded up to a multiple of 576.
DIM_NOPE = 448
DIM_ROPE = 64
TILE_SIZE = 64  # one nope scale tile = 64 fp8 values
NUM_SCALE_TILES = DIM_NOPE // TILE_SIZE  # 7
NOPE_ROPE_BYTES = DIM_NOPE + DIM_ROPE * 2  # 576
PADDED_SCALE_PER_TOKEN = NUM_SCALE_TILES + 1  # 8


def dequantize_k_cache_paged_dsv4(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    out: Optional[torch.Tensor] = None,
    layout: Union[KVLayout, str] = KVLayout.V4,
) -> torch.Tensor:
    """Dequantize the DeepSeek v4 paged KV cache for a list of token IDs.

    Args:
        quant_k_cache: (num_pages, bytes_per_page_padded) uint8.
        page_table_1_flattened: (num_tokens,) int — token IDs into the cache.
        page_size: number of tokens per page.
        out: optional (num_tokens, 1, DIM_NOPE + DIM_ROPE) bf16 destination.
            May be a slice of a larger workspace; the kernel uses out.stride(0)
            so contiguous-along-dim-0 slices work.
        layout: the cache's :class:`KVLayout`.

    Returns:
        (num_tokens, 1, DIM_NOPE + DIM_ROPE) bfloat16.
    """
    layout = KVLayout.parse(layout)
    if layout is not KVLayout.V4:
        return dequantize_k_cache_paged_v41(
            quant_k_cache, page_table_1_flattened, page_size, out=out, layout=layout
        )
    assert quant_k_cache.is_contiguous()
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)

    # The buffer's dtype is whatever the pool exposes (often bf16); the
    # underlying storage is uint8. Reinterpret to byte-space first.
    quant_k_cache_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    bytes_per_page = quant_k_cache_u8.shape[-1]
    s_offset_bytes = page_size * NOPE_ROPE_BYTES

    # Three typed views over the same underlying bytes.
    # Triton rejects an fp8e4nv argument before SM89 even if it is never loaded,
    # so the byte-decode path gets the uint8 view in its place; the kernels pick
    # the decode from this pointer's type, with no argument of their own.
    buf_fp8 = (
        quant_k_cache_u8.reshape(-1)
        if fp8_loads_from_bytes()
        else quant_k_cache_u8.view(fp8_dtype).reshape(-1)
    )
    buf_bf16 = quant_k_cache_u8.view(torch.bfloat16).reshape(-1)
    buf_uint8 = quant_k_cache_u8.reshape(-1)

    if out is None:
        out = torch.empty(
            (num_tokens, 1, DIM_NOPE + DIM_ROPE),
            dtype=torch.bfloat16,
            device=quant_k_cache.device,
        )
    else:
        assert out.shape == (num_tokens, 1, DIM_NOPE + DIM_ROPE)
        assert out.dtype == torch.bfloat16

    tokens_per_prog = 4
    _dequantize_k_cache_paged_kernel[(triton.cdiv(num_tokens, tokens_per_prog),)](
        out,
        buf_bf16,
        buf_uint8,
        page_table_1_flattened,
        out.stride(0),
        num_tokens,
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DIM_NOPE=DIM_NOPE,
        DIM_ROPE=DIM_ROPE,
        TILE_SIZE=TILE_SIZE,
        NUM_SCALE_TILES=NUM_SCALE_TILES,
        NOPE_ROPE_BYTES=NOPE_ROPE_BYTES,
        PADDED_SCALE_PER_TOKEN=PADDED_SCALE_PER_TOKEN,
        S_OFFSET_BYTES=s_offset_bytes,
        TOKENS_PER_PROG=tokens_per_prog,
    )
    return out


def dequantize_k_cache_paged_v41(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    out: Optional[torch.Tensor] = None,
    layout: KVLayout = KVLayout.V41,
) -> torch.Tensor:
    """Dequantize a V4.1 paged cache (fp8 ``V41`` / ``V41_NEW`` or fp4 ``V41_FP4`` / ``V41_FP4_NEW``) for a list
    of token IDs into ``(num_tokens, 1, 512)`` bf16.

    Bit-exact with the pure-torch dequantizer of these formats.
    """
    layout = KVLayout.parse(layout)
    assert layout.encoding in (KVLayout.V41, KVLayout.V41_FP4), layout
    if is_hip_runtime():
        supported = is_gfx95_supported()
    else:
        # Without FP8 types (SM80, SM86) the e4m3 bytes are decoded with integer ops.
        supported = current_arch().is_sm_at_least(8)
    if not supported:
        raise RuntimeError(
            "DeepSeek V4.1 KV cache dequantization requires CUDA SM80 or newer, or gfx950"
        )
    assert quant_k_cache.is_contiguous()
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)

    quant_k_cache_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    bytes_per_page = quant_k_cache_u8.shape[-1]
    assert bytes_per_page >= page_size * layout.bytes_per_token, (
        f"{bytes_per_page=} cannot hold {page_size} tokens of {layout}"
    )
    # Triton rejects an fp8e4nv argument before SM89 even if it is never loaded,
    # so the byte-decode path gets the uint8 view in its place; the kernels pick
    # the decode from this pointer's type, with no argument of their own.
    buf_fp8 = (
        quant_k_cache_u8.reshape(-1)
        if fp8_loads_from_bytes()
        else quant_k_cache_u8.view(fp8_dtype).reshape(-1)
    )
    buf_uint8 = quant_k_cache_u8.reshape(-1)

    if out is None:
        out = torch.empty(
            (num_tokens, 1, DIM_NOPE + DIM_ROPE),
            dtype=torch.bfloat16,
            device=quant_k_cache.device,
        )
    else:
        assert out.shape == (num_tokens, 1, DIM_NOPE + DIM_ROPE)
        assert out.dtype == torch.bfloat16
    if num_tokens == 0:
        return out

    kernel = (
        _dequantize_k_cache_paged_v41_fp8_kernel
        if layout.encoding is KVLayout.V41
        else _dequantize_k_cache_paged_v41_fp4_kernel
    )
    data_stride, scale_base, scale_stride = layout.row_addressing(page_size)
    tokens_per_program = 8
    kernel[(triton.cdiv(num_tokens, tokens_per_program),)](
        out,
        buf_fp8,
        buf_uint8,
        page_table_1_flattened,
        num_tokens,
        out.stride(0),
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DATA_BYTES=layout.data_bytes,
        SCALE_BYTES=layout.scale_bytes,
        TILE_SIZE=layout.tile_size,
        DATA_STRIDE=data_stride,
        SCALE_BASE=scale_base,
        SCALE_STRIDE=scale_stride,
        IS_HIP=is_hip_runtime(),
        TOKENS_PER_PROGRAM=tokens_per_program,
        num_warps=2,
    )
    return out


@triton.jit
def _dequantize_combined_kv_paged_kernel(
    combined_kv_ptr,
    swa_buf_bf16_ptr,
    swa_buf_uint8_ptr,
    swa_page_table_ptr,
    extra_buf_bf16_ptr,
    extra_buf_uint8_ptr,
    extra_page_table_ptr,
    swa_topk_lengths_ptr,
    extra_topk_lengths_ptr,
    valid_out_ptr,
    WRITE_VALID: tl.constexpr,
    SWA_PAGE_SIZE: tl.constexpr,
    SWA_BYTES_PER_PAGE: tl.constexpr,
    EXTRA_PAGE_SIZE: tl.constexpr,
    EXTRA_BYTES_PER_PAGE: tl.constexpr,
    N_SWA: tl.constexpr,
    TOPK: tl.constexpr,
    N_EXTRA: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_SCALE_TILES: tl.constexpr,
    NOPE_ROPE_BYTES: tl.constexpr,
    PADDED_SCALE_PER_TOKEN: tl.constexpr,
    SWA_S_OFFSET_BYTES: tl.constexpr,
    EXTRA_S_OFFSET_BYTES: tl.constexpr,
):
    # One program per (query, candidate) pair. The SWA columns [0, N_SWA) come
    # from the SWA pool; the compressed columns [N_SWA, TOPK) come from the
    # extra pool (which may have a different page_size/bytes_per_page). The
    # e4m3 + ue8m0 nope and the bf16 rope tail are decoded once and written
    # directly into the gathered combined_kv[b, topk, 512] buffer.
    pid = tl.program_id(0)
    b_idx = pid // TOPK
    j = pid % TOPK
    is_extra = j >= N_SWA
    jj = tl.where(is_extra, j - N_SWA, j)

    # Fetch the token id; -1 (padded) is clamped to 0 so we never OOB-read,
    # and its row is marked invalid by the length mask below (never attended).
    loc = tl.where(
        is_extra,
        tl.load(extra_page_table_ptr + b_idx * N_EXTRA + jj),
        tl.load(swa_page_table_ptr + b_idx * N_SWA + jj),
    )
    loc = tl.maximum(loc, 0).to(tl.int64)
    page_idx = loc // tl.where(is_extra, EXTRA_PAGE_SIZE, SWA_PAGE_SIZE)
    in_page = loc % tl.where(is_extra, EXTRA_PAGE_SIZE, SWA_PAGE_SIZE)
    page_byte_base = page_idx * tl.where(
        is_extra, EXTRA_BYTES_PER_PAGE, SWA_BYTES_PER_PAGE
    )
    token_data_base = page_byte_base + in_page * NOPE_ROPE_BYTES
    token_scale_base = page_byte_base + tl.where(
        is_extra, EXTRA_S_OFFSET_BYTES, SWA_S_OFFSET_BYTES
    ) + in_page * PADDED_SCALE_PER_TOKEN

    out_row_base = b_idx * TOPK * (DIM_NOPE + DIM_ROPE) + j * (DIM_NOPE + DIM_ROPE)

    nope_offs = tl.arange(0, TILE_SIZE)
    for tile_id in tl.static_range(NUM_SCALE_TILES):
        fp8_vals = e4m3_from_byte(
            tl.load(
                tl.where(is_extra, extra_buf_uint8_ptr, swa_buf_uint8_ptr)
                + token_data_base
                + tile_id * TILE_SIZE
                + nope_offs
            )
        )
        scale_u8 = tl.load(
            tl.where(is_extra, extra_buf_uint8_ptr, swa_buf_uint8_ptr)
            + token_scale_base
            + tile_id
        ).to(tl.int32)
        scale_pow2 = tl.exp2((scale_u8 - 127).to(tl.float32))
        tl.store(
            combined_kv_ptr + out_row_base + tile_id * TILE_SIZE + nope_offs,
            (fp8_vals * scale_pow2).to(combined_kv_ptr.dtype.element_ty),
        )

    rope_offs = tl.arange(0, DIM_ROPE)
    bf16_off = (token_data_base + DIM_NOPE) // 2 + rope_offs
    rope_data = tl.load(
        tl.where(is_extra, extra_buf_bf16_ptr, swa_buf_bf16_ptr) + bf16_off
    )
    tl.store(
        combined_kv_ptr + out_row_base + DIM_NOPE + rope_offs,
        rope_data.to(combined_kv_ptr.dtype.element_ty),
    )

    if WRITE_VALID:
        is_valid = tl.where(
            is_extra,
            jj < tl.load(extra_topk_lengths_ptr + b_idx),
            jj < tl.load(swa_topk_lengths_ptr + b_idx),
        )
        tl.store(valid_out_ptr + b_idx * TOPK + j, is_valid.to(tl.int1))


def dequantize_combined_kv_paged(
    combined_kv: torch.Tensor,
    swa_quant_k_cache: torch.Tensor,
    swa_page_table: torch.Tensor,
    swa_page_size: int,
    extra_quant_k_cache: Optional[torch.Tensor] = None,
    extra_page_table: Optional[torch.Tensor] = None,
    extra_page_size: Optional[int] = None,
    swa_topk_lengths: Optional[torch.Tensor] = None,
    extra_topk_lengths: Optional[torch.Tensor] = None,
    valid_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dequantize the SWA + compressed KV regions directly into a gathered
    ``(batch, topk, 512)`` bf16 buffer in a single Triton pass.

    Columns ``[0, n_swa)`` come from the SWA cache (token ids ``swa_page_table``)
    and columns ``[n_swa, topk)`` from the compressed cache (token ids
    ``extra_page_table``). The two pools may use different ``page_size`` /
    ``bytes_per_page``, so both are carried as kernel constants.

    ``-1`` padding token ids are clamped to 0 (never OOB-read); rows beyond the
    per-query ``*_topk_lengths`` are marked invalid in ``valid_out`` when
    ``WRITE_VALID`` is requested and are never attended to.

    Args:
        combined_kv: (batch, topk, 512) bf16 destination (in-place filled).
        swa_quant_k_cache: SWA pool (num_pages, bytes_per_page_padded) uint8.
        swa_page_table: (batch, n_swa) int32 token ids.
        swa_page_size: tokens per SWA page.
        extra_quant_k_cache: compressed pool or None (SWA-only).
        extra_page_table: (batch, n_extra) int32 token ids or None.
        extra_page_size: tokens per compressed page or None.
        swa_topk_lengths: (batch,) int32; optional, only used for the fused mask.
        extra_topk_lengths: (batch,) int32; optional, only used for the fused mask.
        valid_out: (batch, topk) bool; optional, filled with the fused valid mask.

    Returns:
        combined_kv (the filled buffer).
    """
    assert combined_kv.is_cuda
    assert combined_kv.dtype == torch.bfloat16
    b, topk, dim = combined_kv.shape
    assert dim == DIM_NOPE + DIM_ROPE
    assert combined_kv.is_contiguous()

    n_swa = swa_page_table.shape[-1]
    assert topk >= n_swa

    has_extra = extra_quant_k_cache is not None
    n_extra = 0
    if has_extra:
        assert extra_page_table is not None and extra_page_size is not None
        n_extra = extra_page_table.shape[-1]
        assert topk == n_swa + n_extra

    swa_u8 = swa_quant_k_cache.view(torch.uint8)
    swa_bytes_per_page = swa_u8.shape[-1]
    swa_bf16 = swa_u8.view(torch.bfloat16).reshape(-1)
    swa_u8_flat = swa_u8.reshape(-1)
    swa_s_offset = swa_page_size * NOPE_ROPE_BYTES

    if has_extra:
        extra_u8 = extra_quant_k_cache.view(torch.uint8)
        extra_bytes_per_page = extra_u8.shape[-1]
        extra_bf16 = extra_u8.view(torch.bfloat16).reshape(-1)
        extra_u8_flat = extra_u8.reshape(-1)
        extra_s_offset = extra_page_size * NOPE_ROPE_BYTES
    else:
        # unused sentinels
        extra_u8_flat = swa_u8_flat
        extra_bf16 = swa_bf16
        extra_bytes_per_page = swa_bytes_per_page
        extra_s_offset = swa_s_offset

    write_valid = valid_out is not None
    if write_valid:
        assert swa_topk_lengths is not None
        assert valid_out.shape == (b, topk)
        if has_extra:
            assert extra_topk_lengths is not None

    grid = (b * topk,)
    _dequantize_combined_kv_paged_kernel[grid](
        combined_kv,
        swa_bf16,
        swa_u8_flat,
        swa_page_table,
        extra_bf16,
        extra_u8_flat,
        extra_page_table if has_extra else swa_page_table,
        swa_topk_lengths if write_valid else swa_page_table,
        (extra_topk_lengths if write_valid and has_extra else swa_topk_lengths)
        if write_valid
        else swa_page_table,
        valid_out if write_valid else combined_kv,
        WRITE_VALID=write_valid,
        SWA_PAGE_SIZE=swa_page_size,
        SWA_BYTES_PER_PAGE=swa_bytes_per_page,
        EXTRA_PAGE_SIZE=extra_page_size if has_extra else swa_page_size,
        EXTRA_BYTES_PER_PAGE=extra_bytes_per_page,
        N_SWA=n_swa,
        TOPK=topk,
        N_EXTRA=n_extra,
        DIM_NOPE=DIM_NOPE,
        DIM_ROPE=DIM_ROPE,
        TILE_SIZE=TILE_SIZE,
        NUM_SCALE_TILES=NUM_SCALE_TILES,
        NOPE_ROPE_BYTES=NOPE_ROPE_BYTES,
        PADDED_SCALE_PER_TOKEN=PADDED_SCALE_PER_TOKEN,
        SWA_S_OFFSET_BYTES=swa_s_offset,
        EXTRA_S_OFFSET_BYTES=extra_s_offset,
    )
    return combined_kv


def gather_dequant_requant_fp8_paged_dsv4(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    extra_rows: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather DeepSeek-V4 paged KV cache into a flat FP8 workspace.

    This is the Q8KV8 sparse-prefill adapter for the DeepSeek-V4 packed layout.
    It gathers token IDs from the existing paged cache, dequantizes the 448-dim
    nope region with its UE8M0 per-64 scales, casts the 64-dim BF16 rope tail to
    FP8, and writes the result as ``(num_tokens + extra_rows, 1, 512)`` FP8.

    ``extra_rows`` appends zero rows for kernels that map masked sparse indices
    to a valid zero landing pad.
    """
    assert quant_k_cache.is_contiguous()
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)
    assert extra_rows >= 0

    quant_k_cache_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    total_rows = num_tokens + extra_rows
    bytes_per_page = quant_k_cache_u8.shape[-1]
    s_offset_bytes = page_size * NOPE_ROPE_BYTES

    buf_fp8 = quant_k_cache_u8.view(fp8_dtype).reshape(-1)
    buf_bf16 = quant_k_cache_u8.view(torch.bfloat16).reshape(-1)
    buf_uint8 = quant_k_cache_u8.reshape(-1)

    if out is None:
        out = torch.zeros(
            (total_rows, 1, DIM_NOPE + DIM_ROPE),
            dtype=fp8_dtype,
            device=quant_k_cache.device,
        )
    else:
        assert out.shape == (total_rows, 1, DIM_NOPE + DIM_ROPE)
        assert out.dtype == fp8_dtype
        if extra_rows:
            out[num_tokens:].zero_()

    if num_tokens == 0:
        return out

    _gather_dequant_requant_fp8_paged_kernel[(num_tokens,)](
        out,
        buf_fp8,
        buf_bf16,
        buf_uint8,
        page_table_1_flattened,
        out.stride(0),
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DIM_NOPE=DIM_NOPE,
        DIM_ROPE=DIM_ROPE,
        TILE_SIZE=TILE_SIZE,
        NUM_SCALE_TILES=NUM_SCALE_TILES,
        NOPE_ROPE_BYTES=NOPE_ROPE_BYTES,
        PADDED_SCALE_PER_TOKEN=PADDED_SCALE_PER_TOKEN,
        S_OFFSET_BYTES=s_offset_bytes,
    )
    return out


@triton.jit
def _dequantize_k_cache_paged_kernel(
    output_ptr,
    buf_bf16_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    output_stride_0,
    num_tokens,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_SCALE_TILES: tl.constexpr,
    NOPE_ROPE_BYTES: tl.constexpr,
    PADDED_SCALE_PER_TOKEN: tl.constexpr,
    S_OFFSET_BYTES: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    # TOKENS_PER_PROG tokens per program: one [T, NUM_SCALE_TILES, TILE_SIZE]
    # fp8 load, one [T, NUM_SCALE_TILES] scale load, one [T, DIM_ROPE] bf16
    # load. The one-token-per-program shape issued 64-element loads and left
    # the pass at ~12% of HBM peak; the dequant itself is elementwise, so the
    # grid shape does not change any output bit.
    token_ids = tl.program_id(0).to(tl.int64) * TOKENS_PER_PROG + tl.arange(
        0, TOKENS_PER_PROG
    ).to(tl.int64)
    tmask = token_ids < num_tokens
    loc = tl.load(page_table_ptr + token_ids, mask=tmask, other=0).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * NOPE_ROPE_BYTES
    token_scale_base = (
        page_byte_base + S_OFFSET_BYTES + in_page * PADDED_SCALE_PER_TOKEN
    )
    out_row_base = token_ids * output_stride_0

    # tl.arange needs a power of two; iterate the 8-padded scale row and mask
    # the pad tile off (NUM_SCALE_TILES == 7).
    tiles = tl.arange(0, PADDED_SCALE_PER_TOKEN)
    inner = tl.arange(0, TILE_SIZE)
    tile_mask = tmask[:, None, None] & (tiles < NUM_SCALE_TILES)[None, :, None]
    fp8_off = (
        token_data_base[:, None, None]
        + tiles[None, :, None] * TILE_SIZE
        + inner[None, None, :]
    )
    # Load e4m3 bytes as uint8 and decode in-register. This works on every
    # arch (including Ampere, which cannot materialize Triton's fp8e4nv
    # type) and is numerically lossless: e4m3 widens exactly into fp32.
    fp8_vals = e4m3_from_byte(
        tl.load(buf_uint8_ptr + fp8_off, mask=tile_mask, other=0)
    )
    scale_u8 = tl.load(
        buf_uint8_ptr + token_scale_base[:, None] + tiles[None, :],
        mask=tmask[:, None],
        other=0,
    ).to(tl.int32)
    scale_pow2 = tl.exp2((scale_u8 - 127).to(tl.float32))
    out_off = (
        out_row_base[:, None, None]
        + tiles[None, :, None] * TILE_SIZE
        + inner[None, None, :]
    )
    tl.store(
        output_ptr + out_off,
        (fp8_vals * scale_pow2[:, :, None]).to(output_ptr.dtype.element_ty),
        mask=tile_mask,
    )

    rope_offs = tl.arange(0, DIM_ROPE)
    bf16_off = (token_data_base[:, None] + DIM_NOPE) // 2 + rope_offs[None, :]
    rope_data = tl.load(buf_bf16_ptr + bf16_off, mask=tmask[:, None], other=0.0)
    tl.store(
        output_ptr + out_row_base[:, None] + DIM_NOPE + rope_offs[None, :],
        rope_data,
        mask=tmask[:, None],
    )


@triton.jit
def _e2m1_code_to_fp32(code):
    # The 4-bit e2m1 code: bit 3 is the sign, bits 0-2 index into
    # [0, 0.5, 1, 1.5, 2, 3, 4, 6].
    m = code & 7
    e = m >> 1
    f = (m & 1).to(tl.float32)
    mag = tl.where(e == 0, 0.5 * f, tl.exp2((e - 1).to(tl.float32)) * (1.0 + 0.5 * f))
    # Set the sign bit directly: a negated zero must stay -0.0 (code 0x8).
    sign = (code & 8).to(tl.int32) << 28
    return (mag.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.jit
def _v41_dequant_to_bf16(value, IS_HIP: tl.constexpr):
    result = value.to(tl.bfloat16)
    if IS_HIP:
        # HIP conversion can produce negative NaNs; match the torch format
        # reference's canonical positive BF16 NaN without changing finite bits.
        bits = result.to(tl.uint16, bitcast=True)
        bits = tl.where((bits & 0x7FFF) > 0x7F80, 0x7FC0, bits).to(tl.uint16)
        result = bits.to(tl.bfloat16, bitcast=True)
    return result


@triton.jit
def _dequantize_k_cache_paged_v41_fp8_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    num_tokens,
    output_stride_0,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    IS_HIP: tl.constexpr,
    TOKENS_PER_PROGRAM: tl.constexpr,
):
    # V41: 512 e4m3 values per token, then 16 ue8m0 scales (one per 32 values).
    tl.static_assert(DATA_BYTES == 512 and SCALE_BYTES == 16 and TILE_SIZE == 32)
    token_id = tl.program_id(0).to(tl.int64) * TOKENS_PER_PROGRAM + tl.arange(
        0, TOKENS_PER_PROGRAM
    ).to(tl.int64)
    token_mask = token_id < num_tokens
    loc = tl.load(page_table_ptr + token_id, mask=token_mask, other=0).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * DATA_STRIDE
    token_scale_base = page_byte_base + SCALE_BASE + in_page * SCALE_STRIDE

    offs = tl.arange(0, DATA_BYTES)
    mask = token_mask[:, None]
    if buf_fp8_ptr.dtype.element_ty == tl.uint8:
        vals = e4m3_from_byte(
            tl.load(
                buf_uint8_ptr + token_data_base[:, None] + offs[None, :],
                mask=mask,
                other=0,
            )
        )
    else:
        vals = tl.load(
            buf_fp8_ptr + token_data_base[:, None] + offs[None, :], mask=mask
        ).to(tl.float32)
    scale_u8 = tl.load(
        buf_uint8_ptr + token_scale_base[:, None] + (offs // TILE_SIZE)[None, :],
        mask=mask,
        other=0,
    )
    out = vals * _ue8m0_to_fp32(scale_u8)
    tl.store(
        output_ptr + token_id[:, None] * output_stride_0 + offs[None, :],
        _v41_dequant_to_bf16(out, IS_HIP),
        mask=mask,
    )


@triton.jit
def _dequantize_k_cache_paged_v41_fp4_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    num_tokens,
    output_stride_0,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    IS_HIP: tl.constexpr,
    TOKENS_PER_PROGRAM: tl.constexpr,
):
    # V41_FP4: 512 e2m1 codes packed two per byte (even index in the low nibble),
    # then 32 e4m3 scales (one per 16 values).
    tl.static_assert(DATA_BYTES == 256 and SCALE_BYTES == 32 and TILE_SIZE == 16)
    token_id = tl.program_id(0).to(tl.int64) * TOKENS_PER_PROGRAM + tl.arange(
        0, TOKENS_PER_PROGRAM
    ).to(tl.int64)
    token_mask = token_id < num_tokens
    loc = tl.load(page_table_ptr + token_id, mask=token_mask, other=0).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * DATA_STRIDE
    token_scale_base = page_byte_base + SCALE_BASE + in_page * SCALE_STRIDE

    boffs = tl.arange(0, DATA_BYTES)
    mask = token_mask[:, None]
    packed = tl.load(
        buf_uint8_ptr + token_data_base[:, None] + boffs[None, :], mask=mask, other=0
    )
    # Byte j holds elements 2j (low nibble) and 2j + 1, both in tile (2j) // 16.
    scale_off = token_scale_base[:, None] + ((2 * boffs) // TILE_SIZE)[None, :]
    if buf_fp8_ptr.dtype.element_ty == tl.uint8:
        scale = e4m3_from_byte(tl.load(buf_uint8_ptr + scale_off, mask=mask, other=0))
    else:
        scale = tl.load(buf_fp8_ptr + scale_off, mask=mask).to(tl.float32)
    lo = _v41_dequant_to_bf16(_e2m1_code_to_fp32(packed & 0xF) * scale, IS_HIP)
    hi = _v41_dequant_to_bf16(_e2m1_code_to_fp32(packed >> 4) * scale, IS_HIP)
    cols = tl.arange(0, 2 * DATA_BYTES)
    tl.store(
        output_ptr + token_id[:, None] * output_stride_0 + cols[None, :],
        tl.interleave(lo, hi),
        mask=mask,
    )


@triton.jit
def _gather_dequant_requant_fp8_paged_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_bf16_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    output_stride_0,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_SCALE_TILES: tl.constexpr,
    NOPE_ROPE_BYTES: tl.constexpr,
    PADDED_SCALE_PER_TOKEN: tl.constexpr,
    S_OFFSET_BYTES: tl.constexpr,
):
    token_id = tl.program_id(0)
    loc = tl.load(page_table_ptr + token_id).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * NOPE_ROPE_BYTES
    token_scale_base = (
        page_byte_base + S_OFFSET_BYTES + in_page * PADDED_SCALE_PER_TOKEN
    )
    out_row_base = token_id * output_stride_0

    nope_offs = tl.arange(0, TILE_SIZE)
    for tile_id in tl.static_range(NUM_SCALE_TILES):
        fp8_off = token_data_base + tile_id * TILE_SIZE + nope_offs
        fp8_vals = e4m3_from_byte(tl.load(buf_uint8_ptr + fp8_off))

        scale_u8 = tl.load(buf_uint8_ptr + token_scale_base + tile_id).to(tl.int32)
        scale_pow2 = tl.exp2((scale_u8 - 127).to(tl.float32))

        out_off = out_row_base + tile_id * TILE_SIZE + nope_offs
        tl.store(
            output_ptr + out_off,
            (fp8_vals * scale_pow2).to(output_ptr.dtype.element_ty),
        )

    rope_offs = tl.arange(0, DIM_ROPE)
    bf16_off = (token_data_base + DIM_NOPE) // 2 + rope_offs
    rope_data = tl.load(buf_bf16_ptr + bf16_off)
    tl.store(
        output_ptr + out_row_base + DIM_NOPE + rope_offs,
        rope_data.to(output_ptr.dtype.element_ty),
    )

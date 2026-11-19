"""Fused HC low-rank mix for decode-size batches.

One persistent kernel replaces the five-kernel `GatedResidual._mix_compute` chain.
One CTA per SM keeps every CTA resident, so the software grid barrier cannot deadlock;
the barrier is a monotonic round-ticket counter that is never reset, so a captured
CUDA graph replays cleanly without any reset-vs-arrive race.
Row counts beyond ``_FUSED_MIX_MAX_ROWS`` stay on the torch.compile path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.srt.utils import is_npu

_is_npu = is_npu()

_FUSED_MIX_MAX_ROWS = 16


@triton.jit
def _grid_barrier(counter_ptr, num_ctas):
    # Round-ticket barrier: arrivals number themselves globally; a CTA waits
    # for its own round [base, base+num_ctas) to fill. The counter only ever
    # increases, so NOTHING needs resetting -- graph replay, back-to-back
    # launches and the old reset-vs-arrive races all disappear. int64 keeps
    # overflow at arm's length. Volatile-load spin; closing acq_rel RMW gives
    # the acquire edge.
    t = tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    target = t - t % num_ctas + num_ctas
    while tl.load(counter_ptr, volatile=True) < target:
        pass
    tl.atomic_add(counter_ptr, 0, sem="acq_rel", scope="gpu")


@triton.jit
def _hc_mix_persistent_kernel(
    x_ptr,
    w_down_ptr,
    w_up_ptr,
    t_raw_ptr,
    t_part_ptr,
    out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # Run-deterministic: the down projection lands in per-tile private slots
    # (store, not atomic) and is summed in fixed slot order by a single owner,
    # so replayed launches are bit-identical. Atomic accumulation here drifted
    # ~1ulp per decode step and flipped greedy argmax within ~40 tokens.
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(LOWRANK, BLOCK_N)
    k_chunks = tl.cdiv(K, BLOCK_K)
    for tile in range(pid, n_blocks * k_chunks, num_ctas):
        nb = tile % n_blocks
        kc = tile // n_blocks
        n = nb * BLOCK_N + offs_n
        k = kc * BLOCK_K + offs_k
        mask_n = n < LOWRANK
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            w_down_ptr + n[:, None] * K + k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(xt, tl.trans(w))
        tl.store(
            t_part_ptr
            + tile * ROWS * BLOCK_N
            + offs_m[:, None] * BLOCK_N
            + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )
    _grid_barrier(counters_ptr, num_ctas)

    # Fixed-order reduction into t_raw, one owner per column block: CTA nb%
    # num_ctas sums the k-chunk slots ascending (slot id = kc*n_blocks + nb,
    # matching phase 2's tile = kc*n_blocks + nb enumeration). Determinism
    # comes from the fixed LOAD order per tile, not from a serial pid-0 loop;
    # the previous pid-0-only walk serialized the whole grid on its latency
    # chain (~hundreds of dependent loads) and cost decode ~one barrier's
    # worth of idle SMs per step.
    for nb in range(pid, n_blocks, num_ctas):
        acc_n = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        for kc in range(0, k_chunks):
            acc_n += tl.load(
                t_part_ptr
                + (kc * n_blocks + nb) * ROWS * BLOCK_N
                + offs_m[:, None] * BLOCK_N
                + offs_n[None, :]
            )
        n0 = nb * BLOCK_N + offs_n
        tl.store(
            t_raw_ptr + offs_m[:, None] * LOWRANK + n0[None, :],
            acc_n,
            mask=(n0 < LOWRANK)[None, :],
        )
    _grid_barrier(counters_ptr + 1, num_ctas)

    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    j_blocks = tl.cdiv(HS, BLOCK_J)
    for jb in range(pid, j_blocks, num_ctas):
        j = jb * BLOCK_J + offs_j
        mask_j = j < HS
        gj = offs_g[:, None] * HS + j[None, :]
        gj_flat = tl.reshape(gj, (HC * BLOCK_J,))
        mask_gj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
        )
        acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
        for r0 in range(0, LOWRANK, BLOCK_R):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_r[None, :],
                other=0.0,
            )
            a = a * inv_hc
            t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
            w = tl.load(
                w_up_ptr + gj_flat[:, None] * LOWRANK + r[None, :],
                mask=mask_gj[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc = tl.dot(t, tl.trans(w), acc)
        gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
        xg = tl.load(
            x_ptr
            + offs_m[:, None, None] * (HC * HS)
            + offs_g[None, :, None] * HS
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )

_counters_cache = {}


def _get_counters(device: torch.device) -> torch.Tensor:
    buf = _counters_cache.get(device)
    if buf is None:
        buf = torch.zeros(2, dtype=torch.int64, device=device)
        _counters_cache[device] = buf
    return buf


_t_part_cache = {}


def _get_t_part(device, tiles: int, rows_pad: int, block_n: int) -> torch.Tensor:
    key = (device, tiles, rows_pad, block_n)
    buf = _t_part_cache.get(key)
    if buf is None:
        buf = torch.empty(
            (tiles, rows_pad, block_n), dtype=torch.float32, device=device
        )
        _t_part_cache[key] = buf
    return buf


def fused_hc_mix_supported(
    hyper_input_normed: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    # The persistent kernel sums the down projection through private per-tile
    # slots in fixed (ascending k-chunk) order, so replays are bit-identical.
    return (
        not _is_npu
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and hyper_input_normed.shape[0] <= _FUSED_MIX_MAX_ROWS
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[1] % 2048 == 0
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    rows_pad = 16
    device = hyper_input_normed.device
    num_ctas = current_arch().num_sms
    t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out
    t_part = _get_t_part(
        device,
        tiles=((lowrank + 31) // 32) * ((k + 255) // 256),
        rows_pad=rows_pad,
        block_n=32,
    )
    _hc_mix_persistent_kernel[(num_ctas,)](
        hyper_input_normed,
        w_down,
        w_up,
        t_raw,
        t_part,
        out,
        _get_counters(device),
        k,
        lowrank,
        hs,
        rows,
        num_ctas,
        1.0 / hc,
        ROWS=rows_pad,
        HC=hc,
        BLOCK_N=32,
        BLOCK_K=256,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=8,
    )
    return out

"""Translate committed cache locations to the draft SWA pool."""

import torch
import triton
import triton.language as tl


# ``N`` is bs * verify_len, so a constexpr N recompiled this kernel per batch
# size; the run path's pointers are also alignment-specialized. One binary each.
@triton.jit(
    do_not_specialize=["LOC", "MAP", "LENS", "OUT", "N", "MAP_SIZE"],
)
def _committed_swa_locations(
    LOC,
    MAP,
    LENS,
    OUT,
    N,
    WIDTH: tl.constexpr,
    MAP_SIZE,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(LENS + i // WIDTH, i < N, other=0)
    committed = (i < N) & (i % WIDTH < length)
    loc = tl.load(LOC + i, committed, other=0).to(tl.int64)
    # Preserve torch indexing for an unused negative location.
    loc = tl.where(loc < 0, loc + MAP_SIZE, loc)
    swa = tl.load(MAP + loc, committed, other=-1).to(tl.int32)
    tl.store(OUT + i, swa, i < N)


def committed_swa_locations(cache_loc, full_to_swa_mapping, commit_lens, width):
    assert cache_loc.numel() == commit_lens.numel() * width
    out = torch.empty_like(cache_loc, dtype=torch.int32)
    if cache_loc.numel():
        _committed_swa_locations[(triton.cdiv(cache_loc.numel(), 256),)](
            cache_loc,
            full_to_swa_mapping,
            commit_lens,
            out,
            cache_loc.numel(),
            width,
            full_to_swa_mapping.numel(),
            256,
        )
    return out


def prewarm_committed_swa_locations(full_to_swa_mapping: torch.Tensor, width: int):
    """Compile and load the kernel at boot, from scratch tensors.

    The first real call is the first decode's commit -- after warmup, outside
    any CUDA graph -- where a cold ``cuModuleLoadData`` sits in the event loop
    (same GSP wedge as ``prewarm_get_and_clear_swa_pages`` warns about). Both
    index dtypes are walked because the run path reaches this with whatever the
    id and accept-length buffers happen to hold.
    """
    if full_to_swa_mapping.device.type != "cuda" or width <= 0:
        return
    device = full_to_swa_mapping.device
    scratch_map = torch.zeros(64, dtype=full_to_swa_mapping.dtype, device=device)
    for lens_dtype in (torch.int32, torch.int64):
        commit_lens = torch.ones(1, dtype=lens_dtype, device=device)
        for loc_dtype in (torch.int32, torch.int64):
            cache_loc = torch.zeros(width, dtype=loc_dtype, device=device)
            committed_swa_locations(cache_loc, scratch_map, commit_lens, width)
    torch.cuda.synchronize()

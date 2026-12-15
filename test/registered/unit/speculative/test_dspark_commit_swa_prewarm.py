"""committed_swa_locations: numbers, one binary per width, and a boot prewarm
that actually covers the first decode.

The kernel is reached only by a decode verify -- after warmup and outside every
CUDA graph -- so a module it still has to compile is loaded inside the event
loop, where a cold cuModuleLoadData can wedge both ranks on the open-module
driver. That makes "which binaries exist by then" a correctness property.
"""

import subprocess
import sys

import pytest
import torch

from sglang.kernels.ops.speculative.dspark.commit_swa import (
    _committed_swa_locations,
    committed_swa_locations,
    prewarm_committed_swa_locations,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=45, stage="base-b", runner_config="1-gpu-small-amd")

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

CASES = [
    (bs, width, loc_dtype, lens_dtype)
    for width in (1, 5)
    for bs in (1, 2, 7, 64)
    for loc_dtype in (torch.int32, torch.int64)
    for lens_dtype in (torch.int32, torch.int64)
]


def _compiled_binaries():
    return sum(len(t[0]) for _, t in _committed_swa_locations.device_caches.items())


def _case(bs, width, rows, loc_dtype, lens_dtype, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mapping = torch.randint(0, rows, (rows,), generator=gen, dtype=torch.int32).cuda()
    loc = (
        torch.randint(0, rows, (bs * width,), generator=gen, dtype=torch.int64)
        .to(loc_dtype)
        .cuda()
    )
    loc[(torch.rand(bs * width, generator=gen) < 0.1).cuda()] = -1
    lens = torch.randint(1, width + 1, (bs,), generator=gen, dtype=lens_dtype).cuda()
    return loc, mapping, lens


def _reference(loc, mapping, lens, width):
    """torch form of the rule: committed columns only, negatives wrap."""
    flat = loc.to(torch.int64)
    committed = (torch.arange(flat.numel(), device=flat.device) % width) < lens.to(
        torch.int64
    ).repeat_interleave(width)
    wrapped = torch.where(flat < 0, flat + mapping.numel(), flat)
    picked = mapping.to(torch.int64)[wrapped.clamp_min(0)]
    return torch.where(committed, picked, torch.tensor(-1, dtype=torch.int64)).to(
        torch.int32
    )


@requires_cuda
@pytest.mark.parametrize("case", CASES, ids=[str(c) for c in CASES])
def test_rows_outside_the_commit_gate_are_skipped(case):
    bs, width, loc_dtype, lens_dtype = case
    loc, mapping, lens = _case(bs, width, 4096, loc_dtype, lens_dtype, seed=bs)
    assert torch.equal(
        committed_swa_locations(loc, mapping, lens, width),
        _reference(loc, mapping, lens, width),
    )


@requires_cuda
def test_a_wrong_gate_or_mapping_changes_the_result():
    loc, mapping, lens = _case(8, 5, 4096, torch.int64, torch.int32, seed=8)
    real = committed_swa_locations(loc, mapping, lens, 5)
    perm = torch.randperm(mapping.numel(), generator=torch.Generator().manual_seed(9))
    assert not torch.equal(committed_swa_locations(loc, mapping[perm], lens, 5), real)
    ones = torch.ones(lens.shape, dtype=torch.int32, device="cuda")
    full = torch.full(lens.shape, 5, dtype=torch.int32, device="cuda")
    assert not torch.equal(
        committed_swa_locations(loc, mapping, ones, 5),
        committed_swa_locations(loc, mapping, full, 5),
    )
    assert not torch.equal(
        committed_swa_locations(loc, torch.full_like(mapping, -1), full, 5),
        committed_swa_locations(loc, mapping, full, 5),
    )


def test_prewarm_declines_without_something_to_warm():
    """A CPU mapping or a zero width must not reach the driver at all."""
    before = _compiled_binaries()
    prewarm_committed_swa_locations(torch.zeros(8, dtype=torch.int32), 5)
    assert _compiled_binaries() == before


@requires_cuda
def test_row_count_and_pointer_alignment_share_one_binary():
    """bs varies every step; a per-shape binary would make every batch cold."""
    before = _compiled_binaries()
    for bs in (1, 3, 16, 33, 97):
        loc, mapping, lens = _case(bs, 5, 1024, torch.int64, torch.int32, seed=bs)
        committed_swa_locations(loc, mapping, lens, 5)
        padded = torch.zeros(loc.numel() + 1, dtype=torch.int64, device="cuda")
        padded[1:] = loc
        assert torch.equal(
            committed_swa_locations(padded[1:], mapping, lens, 5),
            committed_swa_locations(loc, mapping, lens, 5),
        )
    assert _compiled_binaries() == before


# Runs in a child process: coverage means "nothing was compiled before the
# prewarm", which only a process that has not decoded yet can show.
_CHILD = """
import torch
from sglang.kernels.ops.speculative.dspark.commit_swa import (
    _committed_swa_locations,
    committed_swa_locations,
    prewarm_committed_swa_locations,
)

def count():
    return sum(len(t[0]) for _, t in _committed_swa_locations.device_caches.items())

mapping = torch.zeros(8192, dtype=torch.int32, device="cuda")
prewarm_committed_swa_locations(mapping, 5)
warmed = count()
assert warmed == 4, warmed
for bs in (1, 2, 5, 8, 64, 129):
    for ld in (torch.int32, torch.int64):
        for nd in (torch.int32, torch.int64):
            loc = torch.zeros(bs * 5, dtype=ld, device="cuda")
            lens = torch.full((bs,), 5, dtype=nd, device="cuda")
            committed_swa_locations(loc, mapping, lens, 5)
assert count() == warmed, (count(), warmed)
"""


@requires_cuda
def test_prewarm_covers_the_first_decode_without_compiling():
    done = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]


@requires_cuda
def test_prewarm_needs_the_run_path_width():
    """Booting with another width leaves the real verify cold: the width is a
    constexpr, so it is the one value the prewarm cannot guess away."""
    done = subprocess.run(
        [sys.executable, "-c", _CHILD.replace("mapping, 5)", "mapping, 7)")],
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "0"},
        timeout=600,
    )
    assert done.returncode != 0

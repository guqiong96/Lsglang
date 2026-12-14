# Host pools pin memory in separate <=1 GiB chunks (driver limit), so a staged
# write-back copy must stay inside one chunk's registration range.
import pytest
import torch

from sglang.kernels.ops.kvcache.hicache import (
    can_use_write_back_jit_kernel,
    transfer_hicache_all_layer_staged_lf_pf,
)
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_cuda(),
    reason="Host registration boundaries are a CUDA runtime contract.",
)

DEVICE = "cuda"
PAGE_SIZE = 16
CHUNK_PAGES = 4
HOST_PAGES = 2 * CHUNK_PAGES
DEVICE_PAGES = 8
DTYPE = torch.bfloat16


def _register_two_chunks(tensor: torch.Tensor) -> list[tuple[int, int]]:
    cudart = torch.cuda.cudart()
    base = tensor.data_ptr()
    total = tensor.numel() * tensor.element_size()
    half = total // 2
    ranges = [(base, half), (base + half, half)]
    for ptr, size in ranges:
        assert int(cudart.cudaHostRegister(ptr, size, 0)) == 0
    return ranges


def _unregister(ranges: list[tuple[int, int]]) -> None:
    cudart = torch.cuda.cudart()
    for ptr, _ in reversed(ranges):
        cudart.cudaHostUnregister(ptr)


def _page_slots(pages: list[int], device: str, dtype=torch.int64) -> torch.Tensor:
    return torch.cat(
        [
            torch.arange(p * PAGE_SIZE, (p + 1) * PAGE_SIZE, device=device, dtype=dtype)
            for p in pages
        ]
    )


def _run_backup(*, num_layers: int, element_dim: int, host_pages: list[int]):
    torch.manual_seed(0)
    host_k = torch.zeros(HOST_PAGES * PAGE_SIZE, num_layers, element_dim, dtype=DTYPE)
    host_v = torch.zeros_like(host_k)
    ranges = []
    try:
        for tensor in (host_k, host_v):
            ranges.extend(_register_two_chunks(tensor))
        device_k = [
            torch.randn(DEVICE_PAGES * PAGE_SIZE, element_dim, dtype=DTYPE, device=DEVICE)
            for _ in range(num_layers)
        ]
        device_v = [
            torch.randn(DEVICE_PAGES * PAGE_SIZE, element_dim, dtype=DTYPE, device=DEVICE)
            for _ in range(num_layers)
        ]
        k_ptrs = torch.tensor(
            [t.data_ptr() for t in device_k], dtype=torch.uint64, device=DEVICE
        )
        v_ptrs = torch.tensor(
            [t.data_ptr() for t in device_v], dtype=torch.uint64, device=DEVICE
        )
        device_pages = [1, 2, 3, 4]
        src_indices = _page_slots(device_pages, DEVICE)
        dst_indices = _page_slots(host_pages, "cpu")
        tokens = len(host_pages) * PAGE_SIZE
        staging_k = torch.empty(tokens, num_layers, element_dim, dtype=DTYPE, device=DEVICE)
        staging_v = torch.empty_like(staging_k)
        transfer_hicache_all_layer_staged_lf_pf(
            k_ptrs,
            v_ptrs,
            src_indices,
            dst_indices,
            staging_k,
            staging_v,
            host_k,
            host_v,
            page_size=PAGE_SIZE,
        )
        torch.cuda.synchronize()
        return host_k, host_v, device_k, device_v, host_pages, device_pages
    finally:
        try:
            torch.cuda.synchronize()
        finally:
            _unregister(ranges)


def _assert_pages_copied(host, device_layers, host_pages, device_pages, num_layers):
    for layer_id in range(num_layers):
        for host_page, device_page in zip(host_pages, device_pages):
            h = slice(host_page * PAGE_SIZE, (host_page + 1) * PAGE_SIZE)
            d = slice(device_page * PAGE_SIZE, (device_page + 1) * PAGE_SIZE)
            assert torch.equal(host[h, layer_id].cpu(), device_layers[layer_id][d].cpu())
    untouched = [p for p in range(HOST_PAGES) if p not in host_pages]
    for page in untouched:
        h = slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE)
        assert torch.equal(host[h].cpu(), torch.zeros_like(host[h].cpu()))


@pytest.mark.parametrize("case", ["copies_crossing", "copies_inside"])
def test_staged_write_back_registration_boundary(case: str):
    num_layers, element_dim = 2, 128
    assert can_use_write_back_jit_kernel(
        element_size=element_dim * DTYPE.itemsize
    )
    if case == "copies_crossing":
        # Pages 3 and 4 sit on opposite sides of the registration boundary.
        host_pages = [3, 4, 5, 6]
    else:
        host_pages = [0, 1, 2, 3]
    host_k, host_v, device_k, device_v, hpages, dpages = _run_backup(
        num_layers=num_layers, element_dim=element_dim, host_pages=host_pages
    )
    _assert_pages_copied(host_k, device_k, hpages, dpages, num_layers)
    _assert_pages_copied(host_v, device_v, hpages, dpages, num_layers)
    # Must-fail control: a wrong page identity does not compare equal.
    src_page = slice(dpages[0] * PAGE_SIZE, (dpages[0] + 1) * PAGE_SIZE)
    dst_page = slice(hpages[0] * PAGE_SIZE, (hpages[0] + 1) * PAGE_SIZE)
    other = slice(dpages[1] * PAGE_SIZE, (dpages[1] + 1) * PAGE_SIZE)
    assert not torch.equal(host_k[dst_page, 0].cpu(), device_k[0][other].cpu())
    assert torch.equal(host_k[dst_page, 0].cpu(), device_k[0][src_page].cpu())


def test_staged_write_back_registration_boundary_large_page_batch_path():
    # 128 KiB pages take the cudaMemcpyBatchAsync path; the fallback still
    # must not merge the two pages into one copy.
    num_layers, element_dim = 8, 512
    page_bytes = PAGE_SIZE * num_layers * element_dim * DTYPE.itemsize
    assert page_bytes >= 128 * 1024
    host_k, host_v, device_k, device_v, hpages, dpages = _run_backup(
        num_layers=num_layers, element_dim=element_dim, host_pages=[3, 4, 5, 6]
    )
    _assert_pages_copied(host_k, device_k, hpages, dpages, num_layers)
    _assert_pages_copied(host_v, device_v, hpages, dpages, num_layers)

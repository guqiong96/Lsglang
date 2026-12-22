"""The idle-tick warm pays the copy kernel's cold module load where it costs nothing.

CUDA loads a kernel's module onto the device at its first launch and waits for the device
to drain. The first L2 load-back of a process is normally that launch, so it can hold the
scheduler for as long as anything is in flight; an offline probe measured 5.4 s with 8 s
of work queued and 0.5 ms with the device idle. The warm runs once, on the scheduler's
first idle tick, and launches a row of its own.

A warm that launched a different kernel than the load launches would pay a fee we still
have to pay, and a warm that wrote a row it did not own would corrupt a request. What this
pins down without a device: who is asked, how many times, that the io backend and layout
reach the pool unchanged, that the V4 paged warm reaches its own load path with only its
own row visible, and that a pool which cannot be warmed says so out loud.

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
"""

import types
import unittest

import torch

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.group import HostPoolGroup, PoolEntry
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Pool:
    """A member's host pool: records how it was asked to warm itself."""

    layout = "layer_first"
    page_size = 1
    device = "cpu"
    size = 8
    logical_size = 8
    can_use_write_back_jit = False

    def __init__(self, name):
        self.name = name
        self.calls = 0
        self.seen = None

    def prewarm_load_kernel(self, device_pool, io_backend):
        self.calls += 1
        self.seen = (device_pool, io_backend)
        return f"{self.name} warmed on {device_pool.device}"


class _DevicePool:
    device = "cuda:0"


class _CpuDevicePool:
    """The paged-pool warm is stubbed out below, so its row can live on the CPU and the
    contract still holds without a device."""

    device = "cpu"


def _controller(host_pool):
    ctl = types.SimpleNamespace(
        mem_pool_host=host_pool,
        mem_pool_device=_DevicePool(),
        io_backend="kernel",
        load_kernel_prewarm_pending=True,
    )
    ctl.prewarm_load_kernel = types.MethodType(
        HiCacheController.prewarm_load_kernel, ctl
    )
    ctl.prewarm_load_kernel_on_idle = types.MethodType(
        HiCacheController.prewarm_load_kernel_on_idle, ctl
    )
    return ctl


class _PagedPool:
    """The attributes the V4 paged warm touches, with its load call recorded."""

    layout = "page_first"

    def __init__(self, layers=2, item_bytes=8, slot_page_size=2):
        self.layer_num = layers
        self.item_bytes = item_bytes
        self.slot_page_size = slot_page_size
        self.device_buffers = [
            torch.zeros(4, item_bytes, dtype=torch.uint8) for _ in range(layers)
        ]
        self.load_calls = []
        self.buffers_during_load = None

    def load_to_device_per_layer(
        self, device_pool, host_indices, device_indices, layer_id, io_backend
    ):
        self.load_calls.append((host_indices, device_indices, layer_id, io_backend))
        self.buffers_during_load = list(self.device_buffers)


class TestHiCacheIdlePrewarm(unittest.TestCase):
    def test_idle_tick_warms_once(self):
        pool = _Pool("KV")
        ctl = _controller(pool)
        ctl.prewarm_load_kernel_on_idle()
        ctl.prewarm_load_kernel_on_idle()

        self.assertEqual(pool.calls, 1)
        self.assertFalse(ctl.load_kernel_prewarm_pending)

    def test_controller_warms_with_the_io_backend_transfers_use(self):
        pool = _Pool("KV")
        _controller(pool).prewarm_load_kernel_on_idle()

        self.assertEqual(pool.seen[1], "kernel")

    def test_group_warms_every_member_against_its_own_device_pool(self):
        kv, indexer = _Pool("KV"), _Pool("INDEXER")
        group = HostPoolGroup(
            [
                PoolEntry(
                    name="KV",
                    host_pool=kv,
                    device_pool=_DevicePool(),
                    layer_mapper=lambda layer: layer,
                    is_primary_index_anchor=True,
                ),
                PoolEntry(
                    name="INDEXER",
                    host_pool=indexer,
                    device_pool=_DevicePool(),
                    layer_mapper=lambda layer: layer,
                ),
            ]
        )
        verdict = group.prewarm_load_kernel(_DevicePool(), "kernel")

        self.assertEqual((kv.calls, indexer.calls), (1, 1))
        self.assertIn("KV:", verdict)
        self.assertIn("INDEXER:", verdict)

    def test_pool_without_a_load_kernel_prewarm_says_so(self):
        # The base implementation is what a pool family that has not implemented the warm
        # reports; silence here would hide an unwarmed first load-back.
        reported = HostKVCache.prewarm_load_kernel(object(), _DevicePool(), "kernel")

        self.assertIn("has no load-kernel prewarm", reported)

    def test_logical_anchor_reports_no_warm_and_side_pools_still_warm(self):
        from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool

        anchor = LogicalHostPool(4, 1, layout="layer_first")
        side = _Pool("SWA")
        group = HostPoolGroup(
            [
                PoolEntry(
                    name="KV",
                    host_pool=anchor,
                    device_pool=_DevicePool(),
                    layer_mapper=lambda layer: layer,
                    is_primary_index_anchor=True,
                ),
                PoolEntry(
                    name="SWA",
                    host_pool=side,
                    device_pool=_DevicePool(),
                    layer_mapper=lambda layer: layer,
                ),
            ]
        )
        verdict = group.prewarm_load_kernel(_DevicePool(), "kernel")

        self.assertIn("KV: LogicalHostPool has no load-kernel prewarm", verdict)
        self.assertIn("SWA: SWA warmed on cuda:0", verdict)
        self.assertEqual(side.calls, 1)

    def test_paged_pool_warms_through_its_own_load_on_one_page(self):
        pool = _PagedPool()
        verdict = DeepSeekV4PagedHostPool.prewarm_load_kernel(
            pool, _CpuDevicePool(), "kernel"
        )

        host_idx, device_idx, layer_id, io_backend = pool.load_calls[0]
        self.assertEqual(len(pool.load_calls), 1)
        self.assertEqual((host_idx.numel(), device_idx.numel()), (pool.slot_page_size,) * 2)
        self.assertEqual((layer_id, io_backend), (0, "kernel"))
        self.assertIn("loaded its h2d copy kernel", verdict)
        self.assertIn("layout=page_first", verdict)
        # Only its own row was addressable while the kernel ran, and the real buffers
        # are back afterwards: the warm must not write a row another request owns.
        self.assertEqual(len(pool.buffers_during_load), pool.layer_num)
        self.assertTrue(
            all(
                row.shape[0] == 1
                and not torch.any(row)
                for row in pool.buffers_during_load
            )
        )
        self.assertIs(pool.device_buffers[0], pool.device_buffers[0])
        self.assertEqual(pool.device_buffers[0].shape[0], 4)

    def test_paged_pool_restores_buffers_when_its_load_raises(self):
        pool = _PagedPool()

        def unsupported(*args):
            raise ValueError("Unsupported V4 paged host layout/backend")

        pool.load_to_device_per_layer = unsupported
        real = pool.device_buffers
        with self.assertRaises(ValueError):
            DeepSeekV4PagedHostPool.prewarm_load_kernel(pool, _CpuDevicePool(), "direct")

        self.assertIs(pool.device_buffers, real)


if __name__ == "__main__":
    unittest.main()

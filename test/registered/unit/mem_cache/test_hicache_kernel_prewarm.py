"""The idle-tick warm pays the copy kernel's cold module load where it costs nothing.

CUDA loads a kernel's module onto the device at its first launch and waits for the device
to drain. The first L2 load-back of a process is normally that launch, so it can hold the
scheduler for as long as anything is in flight; an offline probe measured 5.4 s with 8 s
of work queued and 0.5 ms with the device idle. The warm runs once, on the scheduler's
first idle tick, and launches a page of its own scratch rows.

What this pins down without a device: who is asked, how many times, and that a pool which
cannot be warmed says so out loud instead of being skipped.

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
"""

import types
import unittest

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.group import HostPoolGroup, PoolEntry
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Pool:
    """A member's host pool: records how often it was asked to warm itself."""

    layout = "layer_first"
    page_size = 1
    device = "cpu"
    size = 8
    logical_size = 8
    can_use_write_back_jit = False

    def __init__(self, name):
        self.name = name
        self.calls = 0

    def prewarm_load_kernel(self, device):
        self.calls += 1
        return f"{self.name} warmed on {device}"


class _DevicePool:
    device = "cuda:0"


def _controller(host_pool):
    ctl = types.SimpleNamespace(
        mem_pool_host=host_pool,
        mem_pool_device=_DevicePool(),
        load_kernel_prewarm_pending=True,
    )
    ctl.prewarm_load_kernel_on_idle = types.MethodType(
        HiCacheController.prewarm_load_kernel_on_idle, ctl
    )
    return ctl


class TestHiCacheIdlePrewarm(unittest.TestCase):
    def test_idle_tick_warms_once(self):
        pool = _Pool("KV")
        ctl = _controller(pool)
        ctl.prewarm_load_kernel_on_idle()
        ctl.prewarm_load_kernel_on_idle()

        self.assertEqual(pool.calls, 1)
        self.assertFalse(ctl.load_kernel_prewarm_pending)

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
        verdict = group.prewarm_load_kernel("cuda:0")

        self.assertEqual((kv.calls, indexer.calls), (1, 1))
        self.assertIn("KV:", verdict)
        self.assertIn("INDEXER:", verdict)

    def test_pool_without_a_load_kernel_prewarm_says_so(self):
        # The base implementation is what a pool family that has not implemented the warm
        # reports; silence here would hide an unwarmed first load-back.
        reported = HostKVCache.prewarm_load_kernel(object(), "cuda:0")

        self.assertIn("has no load-kernel prewarm", reported)


if __name__ == "__main__":
    unittest.main()

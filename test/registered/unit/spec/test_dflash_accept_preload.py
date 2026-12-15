"""The DFLASH accept arm's cubins have to be resident before the first request.

The accept step runs above the model forward, so no dummy replay launches these
kernels; unloaded, the first sampled request pays cuModuleLoadData where the pool
leaves almost nothing free.
"""

import unittest

import torch

from sglang.kernels.ops.speculative import dflash, reject_sampling
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")

_BLOCK = 4
# Two 4096-wide tiles: below that the split arm never runs, so this test would
# pass without ever loading the block-split kernels.
_VOCAB = 8192


def _modules(jit):
    """(resident, compiled) cubin counts for one JIT function."""
    resident = compiled = 0
    for caches in jit.device_caches.values():
        for specialization in caches[0].values():
            compiled += 1
            resident += specialization.module is not None
    return resident, compiled


class TestDflashAcceptPreload(CustomTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "cubins load onto a device")
    def test_the_preload_loads_every_kernel_the_accept_step_launches(self):
        dflash.preload_dflash_accept_kernels(
            torch.device(torch.cuda.current_device()),
            batch_size=2,
            vocab_size=_VOCAB,
            block_size=_BLOCK,
        )
        for kernel in (
            dflash._dflash_commit_block_kernel,
            reject_sampling._block_split_tile_kernel,
            reject_sampling._block_split_mass_kernel,
            reject_sampling._block_split_final_kernel,
        ):
            resident, compiled = _modules(kernel)
            self.assertGreater(compiled, 0, f"{kernel.__name__} was never compiled")
            self.assertEqual(compiled, resident, f"{kernel.__name__} left a cubin unloaded")
        # The arms these shapes did not reach are the other sample paths; whatever
        # of them did run must not be left unloaded either.
        for kernel in (
            reject_sampling.speculative_sampling_classic_kernel,
            reject_sampling._split_cdf_kernel,
            reject_sampling._split_sum_kernel,
        ):
            resident, compiled = _modules(kernel)
            self.assertEqual(compiled, resident, f"{kernel.__name__} left a cubin unloaded")


if __name__ == "__main__":
    unittest.main()

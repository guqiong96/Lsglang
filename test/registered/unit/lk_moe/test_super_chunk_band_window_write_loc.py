# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""A super-chunk band writes its own sliding-window rows.

A band's `out_cache_loc` is the parent's [lo, hi) slice, so for lo > 0 it is
not a prefix of the parent's. Its `iteration_ids` is the parent's plan, and the
window write ids a rail gets come from that plan through `RunnerIds.write_ids`,
which narrows the plan's window with the batch's `iteration_cols`. A band that
carries no `iteration_cols` therefore asks for the whole step's window, and
`KVWriteLoc`'s narrowing then turns it into the step's prefix (see
`test_the_narrowing_of_a_window_loc_is_its_prefix`): every band writes band 0's
window rows and none of its own. Two-batch overlap is the existing precedent
for the fix: it sets `iteration_cols` on its halves (`cols_slice`).

  python -m pytest test/registered/unit/lk_moe/test_super_chunk_band_window_write_loc.py -v
"""

import copy
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.super_chunk_backend import (
    build_super_chunk_children,
)
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator, ChainRoles
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.iteration_ids import TokenSpan
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.layout.mha import MHASubPoolSpec
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    FakeUnifiedSWAKVPool,
    arena_of,
    stand_in_views,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_DEV = "cpu"
_PS = 2
_BAND = 2  # tokens per band; the step writes 4, so the cut makes two bands
_STEP = 4


class TestSuperChunkBandWindowWriteLoc(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

        full_spec = MHASubPoolSpec(
            name="full",
            layer_num=1,
            head_num=2,
            head_dim=4,
            store_dtype=torch.bfloat16,
            grow_direction="down",
        )
        swa_spec = MHASubPoolSpec(
            name="swa",
            layer_num=1,
            head_num=2,
            head_dim=4,
            store_dtype=torch.bfloat16,
            grow_direction="up",
        )
        n_full, n_swa = 32, 16
        pool = arena_of(
            total_bytes=n_full * full_spec.entry_bytes()
            + n_swa * swa_spec.entry_bytes(),
            sub_pool_specs=[full_spec, swa_spec],
            device=_DEV,
            enable_memory_saver=False,
            page_size=_PS,
        )
        kvcache = FakeUnifiedSWAKVPool(pool)
        self.allocator = ChainAllocator(
            roles=ChainRoles(owner="full", window="swa"),
            arena=pool,
            kvcache=kvcache,
            views=stand_in_views(ChainRoles(owner="full", window="swa"), kvcache),
            device=_DEV,
            full_max_total_num_tokens=n_full,
            swa_max_total_num_tokens=n_swa,
            page_size=_PS,
            need_sort=False,
            forward_stream=None,
        )
        self.target = RunnerIds(
            req_to_token=torch.zeros((4, 16), dtype=torch.int32),
            token_to_kv_pool_allocator=self.allocator,
            token_to_kv_pool=kvcache,
            page_size=_PS,
            device=_DEV,
        )
        self.req_to_token = self.target.req_to_token

        # Two requests, two new tokens each, laid out request-contiguous: the
        # step's token axis is [req0 a, req0 b, req1 a, req1 b].
        self.rpi = torch.tensor([1, 2], dtype=torch.int64)
        window = []
        for row in (1, 2):
            ids = self.allocator.alloc(2 * _PS)
            self.assertIsNotNone(ids)
            self.req_to_token[row, : 2 * _PS] = ids.to(torch.int32)
            window.append(ids.to(torch.int64)[_PS:])
        self.write_virtual = torch.cat(window)
        self.assertEqual(self.write_virtual.shape[0], _STEP)

        plan = self.target.plan(
            req_pool_indices=self.rpi,
            seq_lens=torch.tensor([3, 3], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([3, 3], dtype=torch.int64),
            write_virtual=self.write_virtual,
            read_extent=1,
        )
        parent = SimpleNamespace(
            batch_size=2,
            input_ids=torch.arange(_STEP, dtype=torch.int64),
            positions=torch.arange(_STEP, dtype=torch.int64),
            forward_mode=None,
            spec_info=None,
            req_pool_indices=self.rpi,
            req_pool_indices_cpu=None,
            seq_lens=torch.tensor([3, 3], dtype=torch.int64),
            extend_seq_lens_cpu=[_STEP // 2, _STEP // 2],
            extend_prefix_lens_cpu=[_PS, _PS],
            extend_num_tokens=_STEP,
            mrope_positions=None,
            out_cache_loc_dsv4=None,
            tbo_children=None,
            tbo_parent_token_range=None,
            tbo_padded_len=None,
            forward_metadata_ready=False,
            super_chunk=None,
        )
        plan.bind(parent, self.target)
        self.parent = parent
        self.plan = plan
        self.bands = build_super_chunk_children(
            parent, [(lo, lo + _BAND) for lo in range(0, _STEP, _BAND)]
        )
        self.assertEqual(len(self.bands), 2)

    def _own_window_ids(self, band):
        """What the band's `out_cache_loc` says it writes in the window
        sub-pool: its own rows, in that sub-pool's ids."""
        lo = int(band.positions[0])
        hi = lo + band.out_cache_loc.shape[0]
        return self.plan.write_ids(
            self.target, kind=IdSpaceKind.SLIDING_WINDOW, cols=TokenSpan(lo, hi)
        )

    def _rail_ids(self, band):
        """The window write ids the seam hands the band's rail: what
        `_set_window_write_ids` puts on the rail for this band."""
        return self.target.write_ids(band, IdSpaceKind.SLIDING_WINDOW)

    def test_a_band_writes_its_own_window_rows(self):
        band = self.bands[1]
        self.assertGreater(int(band.positions[0]), 0, "band 1 must not start at 0")
        write_loc = KVWriteLoc.for_batch(
            band, window_locs={"swa": self._rail_ids(band)}
        )
        self.assertTrue(
            torch.equal(write_loc.window_loc("swa"), self._own_window_ids(band)),
            "band 1 writes the window rows "
            f"{write_loc.window_loc('swa').tolist()} of the step's prefix instead "
            f"of its own {self._own_window_ids(band).tolist()}",
        )

    def test_a_band_declares_the_columns_of_its_own_token_span(self):
        # The coverage test's invariant, stated where it can be checked: a band
        # whose token axis is a slice of the step's must name that slice, so
        # every per-token field it inherits is narrowed the same way.
        for index, band in enumerate(self.bands):
            lo = index * _BAND
            self.assertEqual(
                band.out_cache_loc.tolist(),
                self.parent.out_cache_loc[lo : lo + _BAND].tolist(),
            )
            self.assertIsNotNone(
                band.iteration_cols,
                f"band {index} carries the parent's plan but no columns of its "
                "own token span, so a per-token field it inherits through that "
                "plan is read at the step's width",
            )

    def test_the_narrowing_of_a_window_loc_is_its_prefix(self):
        # The trap the two tests above have to see through: KVWriteLoc narrows a
        # too-long window loc to its prefix, so a band handed the step's window
        # writes band 0's rows. Stated on the narrowing itself, independently of
        # whether a caller gets the length right.
        whole = self.plan.write_ids(
            self.target, kind=IdSpaceKind.SLIDING_WINDOW
        )
        band = self.bands[1]
        write_loc = KVWriteLoc.for_batch(band, window_locs={"swa": whole})
        self.assertEqual(write_loc.window_loc("swa").shape[0], band.out_cache_loc.shape[0])
        self.assertTrue(torch.equal(write_loc.window_loc("swa"), whole[:_BAND]))
        self.assertFalse(
            torch.equal(write_loc.window_loc("swa"), self._own_window_ids(band))
        )

    def test_the_first_band_writes_band_zero_rows_by_prefix(self):
        # Isolates the factor: lo == 0 is right today because its slice happens
        # to be the prefix, so the failure in band 1 is the slice, not the fixture.
        band = self.bands[0]
        self.assertEqual(int(band.positions[0]), 0)
        write_loc = KVWriteLoc.for_batch(
            band, window_locs={"swa": self._rail_ids(band)}
        )
        self.assertTrue(
            torch.equal(write_loc.window_loc("swa"), self._own_window_ids(band))
        )
        self.assertFalse(
            torch.equal(
                write_loc.window_loc("swa"), self._own_window_ids(self.bands[1])
            )
        )


if __name__ == "__main__":
    unittest.main()

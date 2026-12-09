"""A child's token field is a VIEW of the parent, so its address is checked, not only its value."""

import math
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.super_chunk_backend import (
    build_super_chunk_children,
    compute_super_chunk_token_bounds,
)
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator, ChainRoles
from sglang.srt.mem_cache.kv.alloc.iteration_ids import TokenSpan  # noqa: F401  (fixture parity)
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.layout.mha import MHASubPoolSpec
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    FakeUnifiedSWAKVPool,  # noqa: F401  (fixture parity)
    arena_of,
    stand_in_views,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_DEV = "cpu"
_PS = 2
_STEP = 4


class TestSuperChunkChildSliceAddress(CustomTestCase):
    """One request of 4 tokens, cut every row: `lo` = 0,1,2,3, so odd cuts are exercised."""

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
        ids = self.allocator.alloc(2 * _PS)
        self.assertIsNotNone(ids)
        self.target.req_to_token[1, : 2 * _PS] = ids.to(torch.int32)
        self.write_virtual = ids.to(torch.int64)

        plan = self.target.plan(
            req_pool_indices=torch.tensor([1], dtype=torch.int64),
            seq_lens=torch.tensor([_PS + _STEP], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([_PS + _STEP], dtype=torch.int64),
            write_virtual=self.write_virtual,
            read_extent=1,
        )
        parent = SimpleNamespace(
            batch_size=1,
            input_ids=torch.arange(_STEP, dtype=torch.int64),
            positions=torch.arange(_STEP, dtype=torch.int64),
            forward_mode=None,
            spec_info=None,
            req_pool_indices=torch.tensor([1], dtype=torch.int64),
            req_pool_indices_cpu=None,
            seq_lens=torch.tensor([_PS + _STEP], dtype=torch.int64),
            extend_seq_lens_cpu=[_STEP],
            extend_prefix_lens_cpu=[_PS],
            extend_num_tokens=_STEP,
            mrope_positions=None,
            out_cache_loc_dsv4=None,
            tbo_children=None,
            tbo_parent_token_range=None,
            tbo_padded_len=None,
            forward_metadata_ready=False,
            super_chunk=None,
        )
        self.parent = parent
        plan.bind(parent, self.target)
        self.children = build_super_chunk_children(
            parent, [(lo, lo + 1) for lo in range(_STEP)]
        )

    def _token_fields(self, child):
        return {
            "input_ids": child.input_ids,
            "positions": child.positions,
            "out_cache_loc": child.out_cache_loc,
        }

    def test_every_cut_of_every_child_is_aligned_to_the_element(self):
        """The guarantee our kernels actually rely on, at the odd cuts the grid can produce."""
        for lo, child in enumerate(self.children):
            for name, field in self._token_fields(child).items():
                parent_field = getattr(self.parent, name)
                self.assertEqual(
                    field.shape[0],
                    1,
                    f"child {lo} field {name} covers {field.shape[0]} of 1 token",
                )
                self.assertEqual(
                    field.data_ptr() % field.element_size(),
                    0,
                    f"child {lo} field {name} of dtype {field.dtype} starts at an "
                    f"address that is not a whole element",
                )
                self.assertEqual(
                    field.tolist(),
                    parent_field[lo : lo + 1].tolist(),
                    f"child {lo} field {name} is not parent row {lo}",
                )

    def test_a_child_view_starts_where_its_span_starts_not_at_a_fresh_base(self):
        """The address is base + lo * itemsize: this is where a 16B requirement would bite."""
        base = self.parent.input_ids.data_ptr()
        for lo, child in enumerate(self.children):
            view = child.input_ids
            self.assertEqual(
                view.data_ptr() - base,
                lo * view.element_size(),
                f"child {lo}: the slice no longer starts at parent row {lo}; if this "
                f"now starts at a fresh base, the copy that made it so is the aligned "
                f"slot this file warns about -- update the contract here as well",
            )
            self.assertEqual(view.storage_offset(), lo)
            if lo % 2 and view.element_size() < 16:
                self.assertNotEqual(
                    (view.data_ptr() - base) % 16,
                    0,
                    f"child {lo} unexpectedly 16B-aligned relative to its parent",
                )

    def test_a_one_token_request_makes_an_odd_cut_and_the_floor_is_the_element(self):
        """Distinct addresses are not aligned addresses: the floor this slice guarantees is 4/8 B."""
        ride = SimpleNamespace(extend_num_tokens=_STEP, extend_seq_lens_cpu=[1, _STEP - 1])
        bounds = compute_super_chunk_token_bounds(ride, _STEP)
        starts = [lo for lo, _ in bounds]
        self.assertIn(
            1,
            starts,
            f"a 1-token request no longer puts a cut at row 1 (got {starts}); an odd cut is "
            f"what makes the byte floor below worth measuring",
        )

        for name in ("input_ids", "positions", "out_cache_loc"):
            parent_field = getattr(self.parent, name)
            base = parent_field.data_ptr()
            offsets = [getattr(c, name).data_ptr() - base for c in self.children]
            self.assertEqual(
                len(set(offsets)),
                len(offsets),
                f"{name}: two bands share an address, so a defect could hide behind either",
            )
            floor = 0
            for off in offsets:
                floor = math.gcd(floor, off)
            self.assertEqual(
                floor,
                parent_field.element_size(),
                f"{name}: the byte floor over the cuts the planner makes is {floor}, not the "
                f"element {parent_field.element_size()}; if this rose to 16 the aligned slot "
                f"exists and this file's warning is obsolete -- delete the warning here",
            )
            self.assertLess(
                floor,
                16,
                f"{name}: a store kernel that requires 16-byte data would reject these views "
                f"at cut {next(o for o in offsets if o % 16)}, and every value test stays green",
            )

    def test_gathering_the_same_rows_introduces_no_offset(self):
        """The shape of an aligned slot: same rows and values, but no offset carried in."""
        rows = torch.arange(1, 2, dtype=torch.int64)
        view = self.parent.input_ids[1:2]
        gathered = self.parent.input_ids.index_select(0, rows)
        self.assertEqual(view.tolist(), gathered.tolist())
        self.assertNotEqual(view.storage_offset(), 0, "the view carries no offset to compare")
        self.assertEqual(gathered.storage_offset(), 0, "a gather must start at its own base")
        self.assertEqual(gathered.data_ptr() % 16, 0, "a fresh storage is not 16B-aligned")


if __name__ == "__main__":
    unittest.main()

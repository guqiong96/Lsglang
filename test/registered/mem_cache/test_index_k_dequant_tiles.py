"""The fp4 index-K dequant reads a request's whole compressed context.

Untiled, one context row costs ~10x its output in wide temporaries, so the read is
the allocation a long prefill dies on. It is bounded by one fixed budget, and the
step census quotes the same constant.
"""

import contextlib
import unittest
from unittest.mock import patch

import torch

from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool_module
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4IndexerPool,
    index_k_columns,
    index_k_dequant_tile_rows,
)
from sglang.srt.model_executor import step_streams
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=25, stage="base-b", runner_config="1-gpu-small")

PAGE = 64
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


class _Pool:
    """Only the attributes the readback touches."""

    def __init__(self, buffer: torch.Tensor):
        self.index_k_with_scale_buffer = [buffer]
        self.start_layer = 0
        self.page_size = PAGE
        self.size = buffer.shape[0] * PAGE
        self.use_fp4_indexer = True

    def dequant(self, slots=None):
        return DeepSeekV4IndexerPool.get_index_k_dequant(self, 0, slots)


def _buffer(rows: int, seed: int, scale_lo=0, scale_hi=256) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    pages = (rows + PAGE - 1) // PAGE
    payload = pool_module.INDEX_K_PAYLOAD_BYTES
    scales = pool_module.INDEX_K_SCALE_BYTES
    buffer = torch.randint(
        0,
        256,
        (pages, PAGE * (payload + scales)),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    buffer[:, PAGE * payload :].copy_(
        torch.randint(
            scale_lo,
            scale_hi,
            (pages, PAGE * scales),
            device="cuda",
            generator=generator,
        ).to(torch.uint8)
    )
    return buffer


def _untiled(buffer: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """The expression before tiling, as the A/B side of the equality check."""
    from sglang.srt.layers.quantization.fp8 import DSV4_DEQUANT_FP4_TABLE

    slots = slots.to(torch.int64)
    page, payload_cols, scale_cols = index_k_columns(slots, PAGE)
    packed = buffer[page, payload_cols].view(torch.uint8)
    codes = torch.stack([packed & 0x0F, (packed >> 4) & 0x0F], dim=-1)
    vals = DSV4_DEQUANT_FP4_TABLE.to(buffer.device)[codes.long()].flatten(1)
    exps = buffer[page, scale_cols].to(torch.int32) & 0xFF
    scales = torch.exp2(exps.float() - 127).repeat_interleave(32, dim=-1)
    return (vals * scales).to(torch.bfloat16)


def _independent_decode(buffer: torch.Tensor, rows: int) -> torch.Tensor:
    """e2m1 values from the value list, scales as 2 ** (exponent - 127)."""
    rows_axis = torch.arange(rows, device="cuda")
    page, off = rows_axis // PAGE, rows_axis % PAGE
    packed = buffer[
        page[:, None], off[:, None] * 64 + torch.arange(64, device="cuda")
    ].long()
    values = torch.tensor(E2M1 + [-v for v in E2M1], device="cuda", dtype=torch.float64)
    vals = torch.stack([values[packed & 15], values[packed >> 4]], dim=-1).reshape(
        rows, 128
    )
    exps = buffer[
        page[:, None], PAGE * 64 + off[:, None] * 4 + torch.arange(4, device="cuda")
    ].to(torch.int64)
    scales = torch.exp2(exps.double() - 127.0).repeat_interleave(32, dim=-1)
    return (vals * scales).to(torch.bfloat16)


class TestIndexKDequantTiles(CustomTestCase):
    def setUp(self):
        step_streams.reset_step_streams()

    def test_matches_independent_e2m1_decode(self):
        # Scale exponents stay in the normal range so fp32 and fp64 agree on the
        # exact product before it is rounded to bf16.
        buffer = _buffer(4096, seed=7, scale_lo=100, scale_hi=156)
        got = _Pool(buffer).dequant(torch.arange(4096, device="cuda"))
        self.assertTrue(torch.equal(got, _independent_decode(buffer, 4096)))

    def test_matches_untiled_decode_at_every_tile_count(self):
        # A scale exponent of 255 is 2**128, i.e. inf, and inf * 0 is NaN -- which
        # no two implementations can compare equal. Real scales stop below it.
        for rows in (63, 4096, 100_000):
            for budget in (None, 4 << 20):
                with self.subTest(rows=rows, budget=budget):
                    buffer = _buffer(rows, seed=11 + rows, scale_lo=1, scale_hi=255)
                    slots = (
                        torch.randperm(rows, device="cuda")
                        if rows % 2
                        else torch.arange(rows, device="cuda")
                    )
                    if budget is None:
                        got = _Pool(buffer).dequant(slots)
                    else:
                        with patch.object(
                            pool_module, "INDEX_K_DEQUANT_BUDGET_BYTES", budget
                        ):
                            got = _Pool(buffer).dequant(slots)
                    self.assertTrue(torch.equal(got, _untiled(buffer, slots)))
                    del buffer, slots, got
                    torch.cuda.empty_cache()

    def test_other_rows_do_not_read_the_same_bytes(self):
        # The must-fail side of both equality tests: a gather index that ignored
        # `slots` would still pass them.
        buffer = _buffer(4096, seed=21, scale_lo=1, scale_hi=255)
        pool = _Pool(buffer)
        in_order = pool.dequant(torch.arange(4096, device="cuda"))
        shuffled = pool.dequant(torch.randperm(4096, device="cuda"))
        self.assertFalse(torch.equal(in_order, shuffled))

    def test_tile_rows_follow_the_fixed_budget(self):
        rows = 100_000
        tile = index_k_dequant_tile_rows(rows)
        self.assertGreater(tile, 0)
        self.assertLessEqual(
            tile * pool_module.INDEX_K_DEQUANT_ROW_BYTES,
            pool_module.INDEX_K_DEQUANT_BUDGET_BYTES,
        )
        fits = (
            pool_module.INDEX_K_DEQUANT_BUDGET_BYTES
            // pool_module.INDEX_K_DEQUANT_ROW_BYTES
            - 1
        )
        self.assertEqual(index_k_dequant_tile_rows(fits), fits)

    def test_the_tile_decision_asks_the_device_for_nothing(self):
        # The must-fail control for the fixed budget: a free-memory query would
        # both sync every scoring site and retile the context when memory moves.
        rows = 100_000
        tile = index_k_dequant_tile_rows(rows)
        with patch.object(
            torch.cuda, "mem_get_info", side_effect=AssertionError("synced")
        ):
            self.assertEqual(index_k_dequant_tile_rows(rows), tile)

    def test_reads_no_rows_without_a_tile(self):
        # A request with nothing visible asks for zero rows; sizing a tile of zero
        # rows would be a loop step of zero.
        buffer = _buffer(256, seed=5, scale_lo=1, scale_hi=255)
        out = _Pool(buffer).dequant(torch.arange(0, device="cuda"))
        self.assertEqual(out.shape, (0, pool_module.INDEX_K_DIM))
        self.assertGreater(index_k_dequant_tile_rows(0), 0)

    def test_peak_bytes_follow_the_budget_not_the_context(self):
        rows = 100_000
        buffer = _buffer(rows, seed=31, scale_lo=1, scale_hi=255)
        slots = torch.arange(rows, device="cuda")

        def peak_with(forced_budget):
            cm = (
                contextlib.nullcontext()
                if forced_budget is None
                else patch.object(
                    pool_module, "INDEX_K_DEQUANT_BUDGET_BYTES", forced_budget
                )
            )
            with cm:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                out = _Pool(buffer).dequant(slots)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - base
            del out
            torch.cuda.empty_cache()
            step_streams.reset_step_streams()
            return peak

        out_bytes = rows * pool_module.INDEX_K_DIM * 2
        self.assertGreater(out_bytes, 0)
        tiled = peak_with(None)
        self.assertLessEqual(
            tiled, out_bytes + 2 * pool_module.INDEX_K_DEQUANT_BUDGET_BYTES
        )
        # The regression this guards: an untiled read prices itself by the context.
        untiled = peak_with(1 << 34)
        self.assertGreater(untiled, tiled)

    def test_the_declared_cap_is_the_enforced_constant(self):
        index_k_dequant_tile_rows(100_000)
        index_k_dequant_tile_rows(8)
        self.assertEqual(
            step_streams._CAPS["index_k_dequant"],
            pool_module.INDEX_K_DEQUANT_BUDGET_BYTES,
        )


if __name__ == "__main__":
    unittest.main()

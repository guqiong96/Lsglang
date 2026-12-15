"""A compiled-but-never-launched specialization must be device-loaded at idle.

The QSA slot resolver was compiled during warmup and first LAUNCHED by a 250K
prefill, hours in: the module load landed under the pool's tight headroom. The
sweep in triton_load_watch.preload_compiled_kernels() loads every cubin the
process has already compiled before serving starts, so first use never pays a
cold cuModuleLoad.

    python -m pytest test/registered/unit/utils/test_triton_preload_sweep.py -v
"""

import ast
import unittest
from pathlib import Path

import torch
import triton
import triton.language as tl

from sglang.srt.utils import triton_load_watch


@triton.jit
def _swept_kernel(x_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(x_ptr + offs, tl.load(x_ptr + offs) + 1.0, mask=offs < BLOCK)


def _compiled_entries(fn):
    return [
        kernel
        for caches in (getattr(fn, "device_caches", None) or {}).values()
        for kernel in caches[0].values()
    ]


class TestPreloadCompiledKernels(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "loads cubins onto a device")
    def test_a_compiled_unlaunched_specialization_is_loaded_by_the_sweep(self):
        x = torch.zeros(16, dtype=torch.float32, device="cuda")
        _swept_kernel.warmup(x, BLOCK=16, grid=(1,))
        entries = _compiled_entries(_swept_kernel)
        self.assertTrue(entries, "warmup registered no cache entry to sweep")
        # Must-fail control for the sweep itself: an entry warmup compiled but
        # never launched carries no module, which is the state that cost the boot.
        self.assertTrue(
            any(k.module is None for k in entries),
            "warmup launched the kernel, so the sweep had nothing to prove",
        )
        loaded = triton_load_watch.preload_compiled_kernels()
        self.assertGreaterEqual(loaded, 1)
        for kernel in _compiled_entries(_swept_kernel):
            self.assertIsNotNone(kernel.module, "a compiled kernel stayed cold")
        # And the preloaded cubin runs.
        _swept_kernel[(1,)](x, BLOCK=16)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(x, torch.ones_like(x)))

    @unittest.skipUnless(torch.cuda.is_available(), "loads cubins onto a device")
    def test_the_sweep_is_idempotent_and_counts_only_real_loads(self):
        x = torch.zeros(16, dtype=torch.float32, device="cuda")
        _swept_kernel.warmup(x, BLOCK=32, grid=(1,))
        self.assertGreaterEqual(
            triton_load_watch.preload_compiled_kernels(),
            1,
            "a freshly compiled specialization was missed",
        )
        self.assertEqual(
            0,
            triton_load_watch.preload_compiled_kernels(),
            "the second sweep re-counted loads it did not do",
        )


class TestSweepIsWiredBeforeServing(unittest.TestCase):
    def test_the_event_loop_preloads_before_arming_the_late_load_hook(self):
        # Contract, as a name: the loads must happen before mark_serving_started,
        # or the sweep's own loads are diagnosed (and in crash mode, fatal).
        path = (
            Path(triton_load_watch.__file__).resolve().parents[1]
            / "managers"
            / "scheduler.py"
        )
        tree = ast.parse(path.read_text())
        fn = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "run_event_loop"
        )
        calls = [
            node.func.attr
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "triton_load_watch"
        ]
        self.assertIn("preload_compiled_kernels", calls)
        self.assertLess(
            calls.index("preload_compiled_kernels"),
            calls.index("mark_serving_started"),
            "the sweep would load after the watch armed",
        )
        # Warmup batches launch their kernels after the loop-top sweep, so the
        # loop must arm a re-sweep for the first idle tick, before arming.
        self.assertIn("preload_on_next_idle", calls)
        self.assertLess(
            calls.index("preload_on_next_idle"),
            calls.index("mark_serving_started"),
        )
        idle = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "on_idle"
        )
        self.assertIn(
            "maybe_preload_on_idle",
            [
                node.func.attr
                for node in ast.walk(idle)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "triton_load_watch"
            ],
            "the idle tick never runs the armed re-sweep",
        )

    def test_the_armed_resweep_runs_exactly_once(self):
        from unittest import mock

        triton_load_watch.maybe_preload_on_idle()  # disarm any leftover arm
        with mock.patch.object(
            triton_load_watch, "preload_compiled_kernels", return_value=0
        ) as sweep:
            triton_load_watch.preload_on_next_idle()
            triton_load_watch.maybe_preload_on_idle()
            triton_load_watch.maybe_preload_on_idle()
            self.assertEqual(1, sweep.call_count, "the re-sweep swept more than once")
            # Must-fail control: unarmed ticks never sweep.
            triton_load_watch.maybe_preload_on_idle()
            self.assertEqual(1, sweep.call_count, "an unarmed idle tick ran a sweep")


if __name__ == "__main__":
    unittest.main()

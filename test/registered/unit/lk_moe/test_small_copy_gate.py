"""The small-copy gate: which fill the decode step uses, decided by one predicate.

``_small_copy_enabled()`` keeps the Triton ``_small_copy_kernel`` off by default.
Its first-touch ``cuModuleLoadData`` is keyed on the runtime pointer alignment of
the forward-batch sources, so a decode replay can load a fresh specialization on
the live TP critical path while the peer is already spinning in the custom
allreduce kernel, which wedges the batch (observed on 3090 TP2). The fallback
costs microseconds for the handful of decode staging slots.

Upstream's own registry test pins only the knob-on arm, so nothing there fails if
the default ever flips. Both arms are pinned here: with the environment untouched
the kernel must not be tried at all, and with the knob set it must be tried once.

    python3 -m pytest test/registered/unit/lk_moe/test_small_copy_gate.py -v
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor import cuda_graph_buffer_registry as registry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _slot():
    # A staging slot stands in for an int32 forward-batch buffer: only .is_cuda
    # and .dtype are read before the copy is issued.
    return SimpleNamespace(is_cuda=True, dtype=torch.int32)


class TestSmallCopyGate(CustomTestCase):
    def _issue_one_copy(self, *, env):
        """Runs one grouped copy with the given environment; returns call counts."""
        calls = {"small_copy": 0, "foreach": 0}

        def try_small_copy(dsts, srcs):
            calls["small_copy"] += 1
            return False  # not handled: the caller must fall through

        def foreach(dsts, srcs):
            calls["foreach"] += 1

        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(registry, "_has_foreach_copy", True),
            patch(
                "sglang.kernels.ops.memory.small_field_copy.cached_small_field_copy",
                return_value=False,
            ),
            patch(
                "sglang.kernels.ops.memory.small_copy.try_small_copy",
                side_effect=try_small_copy,
            ),
            patch.object(torch, "_foreach_copy_", side_effect=foreach),
        ):
            registry._grouped_foreach_copy_([_slot()], [_slot()])
        return calls

    def test_the_default_never_touches_the_small_copy_kernel(self):
        # Deleting the gate makes this fail: the kernel would be tried, which is
        # exactly the behaviour that wedged 3090 TP2.
        calls = self._issue_one_copy(env={})
        self.assertEqual(calls["small_copy"], 0)
        self.assertEqual(calls["foreach"], 1)

    def test_the_knob_on_routes_through_the_small_copy_kernel(self):
        calls = self._issue_one_copy(env={"SGLANG_ENABLE_SMALL_COPY": "1"})
        self.assertEqual(calls["small_copy"], 1)
        self.assertEqual(calls["foreach"], 1)

    def test_any_value_other_than_one_keeps_the_gate_closed(self):
        for value in ("0", "", "true", "True"):
            with self.subTest(value=value):
                calls = self._issue_one_copy(env={"SGLANG_ENABLE_SMALL_COPY": value})
                self.assertEqual(calls["small_copy"], 0)


if __name__ == "__main__":
    unittest.main()

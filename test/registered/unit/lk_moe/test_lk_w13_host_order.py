"""Which half gate_proj lands in follows the READER of the bytes (GitHub #41).

``FusedMoE._load_w13`` may swap the two halves of w13, because the flashinfer
device kernels want ``[up, gate]`` where the logical order is ``[gate, up]``. A
layer whose experts the host engine reads must NOT take that swap: lk_moe's
packer reads gate from ``rows[0, I)`` and up from ``rows[I, 2I)``
(moe_v2_impl.hpp, the two pack_layer calls), so the swap silently turns
``silu(gate) * up`` into ``silu(up) * gate`` -- fluent text-shaped numbers, and
a deterministic perplexity, not noise.

So the question ``_load_w13`` asks has to be "who reads these bytes", which is
``is_gpu_resident_layer``. It used to ask "is this layer a cache member", and
those two answers differ everywhere the cache is not on for the layer:

  * ``LK_POOL_SLOTS=0`` builds no registry at all, so every layer answered "no"
    and every layer took the device swap while the host engine read it;
  * a per-layer cache exclusion on an otherwise cached run answers "no" for the
    excluded layer only.

The contrast rows are what make this file non-vacuous: the old predicate FAILS
``test_host_layer_..._pool_is_off`` (no registry to consult) and the old
comment's claim that a missing pool "means the swap does" FAILS
``..._pool_is_on``, and a fix keyed to the kernel rather than the reader fails
the resident row, which is the one row that genuinely wants the swap.

    python3 -m pytest test/registered/unit/lk_moe/test_lk_w13_host_order.py -v
"""

import os
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.fused_moe_triton import layer as layer_mod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HIDDEN = 8
INTERMEDIATE = 4  # rows per half of w13, after TP


class _KernelLayoutMethod:
    """A quant method that reports the device kernel's demand, which is what
    ModelOptNvFp4FusedMoEMethod.load_up_proj_weight_first does on an
    SM12x auto run."""

    load_up_proj_weight_first = True


class _Layer(layer_mod.FusedMoE):
    """A FusedMoE without the real constructor: this judges the layout one
    loader call produces, not the layer's plumbing."""

    def __init__(self, resident: bool):
        torch.nn.Module.__init__(self)
        self.is_gpu_resident_layer = resident
        self.moe_runner_config = SimpleNamespace(is_gated=True)
        self.quant_method = _KernelLayoutMethod()
        self.use_padded_loading = False
        self.use_presharded_weights = False
        self.moe_tp_size = 1
        self.moe_tp_rank = 0


class TestW13HostOrder(CustomTestCase):
    def setUp(self):
        self._slots = os.environ.pop("LK_POOL_SLOTS", None)

    def tearDown(self):
        if self._slots is not None:
            os.environ["LK_POOL_SLOTS"] = self._slots

    def _load(self, resident, slots):
        """Load gate and up separately into one w13 buffer and return the two
        half-blocks the way the host packer addresses them."""
        os.environ["LK_POOL_SLOTS"] = str(slots)
        layer = _Layer(resident)
        gate = torch.full((INTERMEDIATE, HIDDEN), 1.0)
        up = torch.full((INTERMEDIATE, HIDDEN), 7.0)
        w13 = torch.zeros(2 * INTERMEDIATE, HIDDEN)
        for shard_id, weight in (("w1", gate), ("w3", up)):
            layer_mod.FusedMoE._load_w13(
                layer,
                expert_data=w13,
                shard_dim=0,
                shard_id=shard_id,
                loaded_weight=weight,
            )
        return w13[:INTERMEDIATE], w13[INTERMEDIATE:]

    def test_host_layer_keeps_gate_first_when_the_cache_is_off(self):
        """The world the issue reported: no registry, host engine reading."""
        gate_half, up_half = self._load(resident=False, slots=0)
        self.assertTrue(torch.all(gate_half == 1.0), "gate must be rows [0, I)")
        self.assertTrue(torch.all(up_half == 7.0), "up must be rows [I, 2I)")

    def test_host_layer_keeps_gate_first_when_the_cache_is_on(self):
        """Cache size is not a layout knob: the same layer must not move."""
        gate_half, up_half = self._load(resident=False, slots=56)
        self.assertTrue(torch.all(gate_half == 1.0))
        self.assertTrue(torch.all(up_half == 7.0))

    def test_resident_layer_takes_the_kernel_order(self):
        """The one row that wants the swap: a device kernel does read these."""
        gate_half, up_half = self._load(resident=True, slots=56)
        self.assertTrue(torch.all(gate_half == 7.0), "up must be rows [0, I)")
        self.assertTrue(torch.all(up_half == 1.0), "gate must be rows [I, 2I)")


if __name__ == "__main__":
    unittest.main()

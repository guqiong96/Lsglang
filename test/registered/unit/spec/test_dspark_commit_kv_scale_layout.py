"""The stacked wkv weight scale the fused commit-KV proj hands to the block-FP8 GEMM
must be laid out like the one an unstacked linear has.

`fp8_utils` gives the GEMM `weight_scale.T`, and every backend that reads weight scales
wants that view K-major (`stride(0) == 1`), i.e. the stacked scale row-major contiguous.
The SM120 CUTLASS kernel keeps only the pointer and builds its scale layout from packed
strides, so a column-major stack is read with every block scale transposed -- it drew a
40% error there before that kernel learned to verify strides, and a hard failure after.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.speculative.dspark import dspark_draft_model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

BLOCK, OUT, HIDDEN, STAGES = 128, 256, 512, 3


def _block_fp8_linear(seed):
    g = torch.Generator().manual_seed(seed)
    weight = (torch.randn(OUT, HIDDEN, generator=g) * 0.02).to(torch.float8_e4m3fn)
    scale = torch.rand(OUT // BLOCK, HIDDEN // BLOCK, generator=g) + 0.5
    quant_method = SimpleNamespace(
        block_quant=True,
        quant_config=SimpleNamespace(weight_block_size=[BLOCK, BLOCK]),
        w8a8_block_fp8_linear=staticmethod(lambda **kw: None),
    )
    return SimpleNamespace(weight=weight, weight_scale_inv=scale, quant_method=quant_method)


def _stacked_scale(linears):
    return dspark_draft_model._build_stacked_wkv_weight(wkv_linears=linears).fp8_scale


class TestStackedWkvScaleLayout(CustomTestCase):
    def setUp(self):
        dspark_draft_model._STACKED_WEIGHT_CACHE.clear()

    def tearDown(self):
        dspark_draft_model._STACKED_WEIGHT_CACHE.clear()

    def test_scale_keeps_the_values_of_the_stacked_linears(self):
        linears = [_block_fp8_linear(s) for s in range(STAGES)]
        got = _stacked_scale(linears)
        want = torch.cat([lin.weight_scale_inv for lin in linears], dim=0)
        self.assertEqual(tuple(got.shape), tuple(want.shape))
        self.assertTrue(torch.equal(got, want))

    def test_scale_view_is_the_k_major_one_the_gemms_read(self):
        linears = [_block_fp8_linear(s) for s in range(STAGES)]
        scale = _stacked_scale(linears)
        # fp8_utils passes weight_scale.T; that view must be K-major.
        self.assertEqual(scale.t().stride(0), 1)
        self.assertTrue(scale.is_contiguous())

    def test_the_predicate_sees_a_column_major_stack(self):
        """The bar above must be able to fail: a column-major stack of the same values is
        what used to be built here, and it must not pass it."""
        linears = [_block_fp8_linear(s) for s in range(STAGES)]
        row_major = _stacked_scale(linears)
        column_major = row_major.t().contiguous().t()
        self.assertTrue(torch.equal(row_major, column_major))
        # The GEMM sees column_major.T: [K/128, N/128] with stride(0) == N/128, which is
        # the "expected 1 but got N/128" the SM120 host check reports.
        self.assertEqual(column_major.t().stride(0), column_major.shape[0])
        self.assertNotEqual(column_major.t().stride(0), 1)


if __name__ == "__main__":
    unittest.main()

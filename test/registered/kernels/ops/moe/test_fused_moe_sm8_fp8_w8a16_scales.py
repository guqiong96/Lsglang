"""The e4m3 byte route must broadcast each block scale over the tile that loaded it;
a tile no wider than one scale group loads a scalar. Reached by constexpr, not by arch."""

import itertools
import unittest

import torch
import triton.language as tl

from sglang.kernels.ops.moe.fused_moe_triton_kernels import fused_moe_kernel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@unittest.skipUnless(torch.cuda.is_available(), "Requires a CUDA device")
class TestFusedMoeFp8W8a16Scales(CustomTestCase):
    def test_scale_broadcast(self):
        torch.manual_seed(0)
        m, n, k = 19, 256, 256
        block_m, group_n, group_k = 32, 128, 128
        # Small integers keep the fp32 dot exact: the dot runs with tf32
        # operands, which would otherwise set the error floor above the scales'.
        a = torch.randint(-2, 3, (m, k), device="cuda").float()
        b_fp8 = torch.randint(-2, 3, (1, n, k), device="cuda").float().to(
            torch.float8_e4m3fn
        )
        # The route hands the kernel the weight bytes, not an fp8 dtype.
        b = b_fp8.view(torch.uint8)
        b_scale = torch.rand(1, n // group_n, k // group_k, device="cuda") + 0.1
        weights = torch.rand(m, 1, device="cuda")
        sorted_ids = torch.cat(
            [
                torch.arange(m - 1, -1, -1, device="cuda", dtype=torch.int32),
                torch.full((block_m - m,), m, device="cuda", dtype=torch.int32),
            ]
        )
        expert_ids = torch.zeros(1, device="cuda", dtype=torch.int32)
        padded = torch.tensor([block_m], device="cuda", dtype=torch.int32)
        a_dequant = a.double()
        b_dequant = b_fp8[0].double() * b_scale[0].double().repeat_interleave(
            group_n, dim=0
        ).repeat_interleave(group_k, dim=1)
        reference = (a_dequant @ b_dequant.T).float() * weights

        def launch(scale, out, block_n):
            fused_moe_kernel[(n // block_n,)](
                a_ptr=a,
                a_desc=None,
                b_ptr=b,
                b_desc=None,
                bias_ptr=None,
                c_ptr=out,
                a_scale_ptr=None,
                b_scale_ptr=scale,
                topk_weights_ptr=weights,
                sorted_token_ids_ptr=sorted_ids,
                expert_ids_ptr=expert_ids,
                num_tokens_post_padded_ptr=padded,
                add_mask_ptr=None,
                N=n,
                K=k,
                EM=block_m,
                num_valid_tokens=m,
                stride_am=a.stride(0),
                stride_ak=a.stride(1),
                stride_be=b.stride(0),
                stride_bk=b.stride(2),
                stride_bn=b.stride(1),
                stride_bias_e=0,
                stride_bias_n=0,
                stride_cm=out.stride(0),
                stride_cn=out.stride(1),
                stride_asm=0,
                stride_ask=0,
                stride_bse=scale.stride(0),
                stride_bsk=scale.stride(2),
                stride_bsn=scale.stride(1),
                group_n=group_n,
                group_k=group_k,
                BLOCK_SIZE_M=block_m,
                BLOCK_SIZE_N=block_n,
                BLOCK_SIZE_K=group_k,
                GROUP_SIZE_M=1,
                MUL_ROUTED_WEIGHT=True,
                top_k=1,
                compute_type=tl.float32,
                use_fp8_w8a8=False,
                use_fp8_w8a16=True,
                use_int8_w8a8=False,
                use_int8_w8a16=False,
                per_channel_quant=False,
                even_Ks=True,
                c_sorted=False,
                swap_ab=False,
                FUSE_ADD_TO_OUTPUT=False,
                MASK_OUTPUT=False,
                FUSE_SUM_ALL_REDUCE=False,
                ROUTER_TOPK=1,
                num_warps=4,
                num_stages=2,
            )

        # A tile no wider than one scale group (<= group_n) loads a scalar scale, a
        # wider tile one per group; the doubled scales keep the check from being vacuous.
        for block_n, doubled in itertools.product((64, 128, 256), (False, True)):
            with self.subTest(block_n=block_n, wrong_scales=doubled):
                out = torch.empty(m, n, device="cuda", dtype=torch.float32)
                scale = b_scale * 2 if doubled else b_scale
                launch(scale, out, block_n)
                if doubled:
                    self.assertFalse(
                        torch.allclose(out, reference, rtol=2e-4, atol=2e-4),
                        "the kernel ignored the scales it loaded",
                    )
                else:
                    torch.testing.assert_close(out, reference, rtol=2e-4, atol=2e-4)


if __name__ == "__main__":
    unittest.main()

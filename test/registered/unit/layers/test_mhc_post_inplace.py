"""``mhc_post`` may write its result over the residual it just read.

The kernel copies one residual tile into shared memory and only then writes that
same tile of the output, so passing ``residual_out=residual`` is safe. Without it
every boundary allocates another ``[rows, hc, hidden]`` bf16 buffer -- 42 MiB at
the 1024-row prefill sub-chunk this stack actually runs, 402 MiB for a whole
10k-row extend. The fused prefill boundary writes in place for that reason, but
it is Blackwell-only, so elsewhere this function is the only place the saving can
come from -- on every architecture that reaches it, not just SM86.

Each check carries the control that makes it mean something:

  * in place must equal the allocating call bit for bit, while perturbing one
    input element must break that equality (so the comparison is not vacuous);
  * the returned tensor must be the caller's buffer, and a *different* buffer
    must be written while the original residual stays untouched (so "wrote where
    told" is shown, not assumed);
  * a NaN-prefilled output buffer must come back fully written -- NaN writes are
    the one way an unwritten tile stays invisible;
  * the wrong-shaped request must raise instead of silently allocating.
"""

import unittest

import torch

from sglang.kernels.ops.layernorm.mhc import mhc_post
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=180, stage="nightly", runner_config="1-gpu-small")

# The real model: hc_mult=4, hidden=5120. Rows cover a decode-sized batch and
# one prefill sub-chunk (the inner super-chunk size this stack runs).
CASES = ((64, 5120), (1024, 5120))


def _inputs(rows: int, hidden: int, seed: int = 0):
    # device="cpu" everywhere: six tests in this suite call
    # torch.set_default_device("cuda") in setUpClass without restoring it, so the
    # process-wide default here is whatever ran last. Building the inputs on an
    # explicit device keeps this file order-independent.
    device = "cuda"
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def cpu(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32, device="cpu")

    hc = 4
    x = cpu(rows, hidden).to(torch.bfloat16).to(device)
    residual = cpu(rows, hc, hidden).to(torch.bfloat16).to(device)
    # A comb with off-diagonal mass: if the kernel read a channel it had already
    # overwritten, the in-place result would differ from the allocating one.
    post = cpu(rows, hc, 1).to(device)
    comb = cpu(rows, hc, hc).to(device)
    return x, residual, post, comb


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestMhcPostInPlace(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # The kernel reads the DSA prefill-CP switch, which reads the published
        # parallel config; without it every call raises before touching CUDA.
        super().setUpClass()
        reset_context()
        cls.addClassCleanup(reset_context)
        server_args = ServerArgs(model_path="dummy", device="cuda")
        publish(server_args, role="test", ranks=SpawnRanks(world_rank=0))

    def test_in_place_matches_the_allocating_call(self):
        for rows, hidden in CASES:
            with self.subTest(rows=rows, hidden=hidden):
                x, residual, post, comb = _inputs(rows, hidden)
                reference = mhc_post(x, residual, post, comb)

                buf = residual.clone()
                got = mhc_post(x, buf, post, comb, residual_out=buf)

                self.assertEqual(
                    got.data_ptr(),
                    buf.data_ptr(),
                    "residual_out was ignored: the result is a fresh allocation",
                )
                self.assertTrue(
                    torch.equal(got, reference),
                    "in-place result differs from the allocating result",
                )

    def test_control_perturbing_one_input_must_break_the_match(self):
        # Without this, the equality above could hold for a kernel that ignores
        # its inputs -- the control has to be able to go red.
        x, residual, post, comb = _inputs(64, 5120)
        reference = mhc_post(x, residual, post, comb)

        x2 = x.clone()
        x2[0, 0] = x2[0, 0] + 1.0
        perturbed = mhc_post(x2, residual, post, comb)
        self.assertFalse(torch.equal(perturbed, reference))

        comb2 = comb.clone()
        comb2[0, 1, 0] = comb2[0, 1, 0] + 1.0
        perturbed_comb = mhc_post(x, residual, post, comb2)
        self.assertFalse(torch.equal(perturbed_comb, reference))

    def test_a_foreign_buffer_is_written_and_the_residual_is_left_alone(self):
        x, residual, post, comb = _inputs(64, 5120)
        reference = mhc_post(x, residual, post, comb)
        keep = residual.clone()

        target = torch.empty_like(residual)
        got = mhc_post(x, residual, post, comb, residual_out=target)

        self.assertEqual(got.data_ptr(), target.data_ptr())
        self.assertTrue(torch.equal(got, reference))
        self.assertTrue(
            torch.equal(residual, keep),
            "the kernel wrote over its input although a separate buffer was given",
        )

    def test_nan_prefilled_output_comes_back_fully_written(self):
        x, residual, post, comb = _inputs(1024, 5120)
        reference = mhc_post(x, residual, post, comb)

        # Output buffer only: the input residual stays the real one, so any NaN
        # that survives marks a tile the kernel never wrote.
        buf = torch.full_like(residual, float("nan"))
        got = mhc_post(x, residual, post, comb, residual_out=buf)

        self.assertFalse(
            torch.isnan(got).any(),
            "a tile was left unwritten: NaN survived in the output",
        )
        self.assertTrue(torch.equal(got, reference))

    def test_the_boundary_helper_threads_the_buffer_through(self):
        # The call site `run_attn_post` uses off Blackwell: `post()` must hand the
        # buffer down and return the same object, not a copy of it. 1024 rows keeps
        # this off the narrow split_h branch some devices take for small batches.
        from sglang.srt.models.deepseek_v4_mhc import HcConfig, post

        cfg = HcConfig(
            mult=4,
            sinkhorn_iters=20,
            eps=1e-6,
            rms_eps=1e-6,
            hidden=5120,
            pre_from_prev=True,
            cp_prefill=False,
        )
        x, residual, post_mix, comb = _inputs(1024, 5120)
        reference = post(cfg, x, residual, post_mix, comb)

        buf = residual.clone()
        got = post(cfg, x, buf, post_mix, comb, residual_out=buf)

        self.assertIs(
            got,
            buf,
            "post() allocated instead of writing the buffer it was handed",
        )
        self.assertTrue(torch.equal(got, reference))

    def test_a_strided_buffer_falls_back_to_allocating(self):
        # Shard views are legitimate and may be strided; the kernel addresses rows
        # directly, so it must allocate rather than mis-address. Correctness first:
        # the answer still has to match, and the strided buffer must be untouched.
        x, residual, post, comb = _inputs(64, 5120)
        reference = mhc_post(x, residual, post, comb)

        wide = torch.empty(
            residual.shape[0] * 2,
            *residual.shape[1:],
            dtype=residual.dtype,
            device=residual.device,
        )
        strided = wide[::2]
        self.assertFalse(strided.is_contiguous())
        keep = strided.clone()

        got = mhc_post(x, residual, post, comb, residual_out=strided)

        self.assertNotEqual(
            got.data_ptr(),
            strided.data_ptr(),
            "a strided buffer was used directly instead of being replaced",
        )
        self.assertTrue(torch.equal(got, reference))
        self.assertTrue(torch.equal(strided, keep))

    def test_wrong_shaped_residual_out_is_rejected(self):
        x, residual, post, comb = _inputs(64, 5120)
        with self.assertRaises(AssertionError):
            mhc_post(
                x,
                residual,
                post,
                comb,
                residual_out=torch.empty_like(residual)[:32],
            )


if __name__ == "__main__":
    unittest.main()

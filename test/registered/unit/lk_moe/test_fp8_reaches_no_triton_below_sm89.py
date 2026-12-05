"""No fp8-typed tensor may reach the Triton compiler on a GPU before SM89.

Below Ada Triton has no ``fp8e4nv`` type at all: it raises while building the IR, so one
fp8 tensor argument is enough to kill a boot with
``type fp8e4nv not supported in this architecture``. All three places this fork hands fp8
to Triton keep the bytes out of it -- dense through ``sm8_w8a16_block_fp8_linear``, MoE
through the in-register decode in ``fused_moe_kernel``, the MLA fp8 KV write through the
in-register encode in ``set_mla_kv_buffer_kernel`` -- and this file is what catches it when
one of them starts handing fp8 over again, as a 3090 boot with no resident expert layer did.
Every model the launch directory names must boot on SM80+.

The census below records what each Triton launch is handed and asks Triton's own option
parser which fp8 names an arch compiles; the rule is never re-derived here. Cells run in a
fresh process because the fp8 selectors are ``lru_cache``'d, so an in-process
``LK_TEST_FAKE_CAP`` change would be answered from the previous cell's cache.

    python3 -m pytest test/registered/unit/lk_moe/test_fp8_reaches_no_triton_below_sm89.py -v
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_emulate import e4m3fn_u8_to_f32
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=330, stage="base-b", runner_config="1-gpu-small")

BELOW_SM89 = (80, 86)
AT_OR_ABOVE_SM89 = (89, 120)
# Both block recipes the production launch scripts point at: 128 for Qwen4-35B-A3B-FP8
# and DeepSeek-V4-Flash, 32 for DeepSeek-V4.1-Flash.
BLOCK_RECIPES = (128, 32)
# hidden, moe intermediate, experts, top-k, tokens: the Qwen4-35B-A3B layer shape the
# census runs, with fewer experts and tokens than the model has.
GEOMETRY = (2048, 512, 32, 8, 8)
CHILD = "--fp8-census-child"


def _host_runs_fp8():
    """Whether fp8e4nv MMA can execute here (SM89+), not merely be compiled for.

    Below it a cell cannot use the native fp8 route as its reference, which is why the numeric
    cells compare against torch and the compile cells ask Triton to build for another arch.
    """
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)


@triton.jit
def _decode_bytes(Values, Out, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(Out + offs, e4m3fn_u8_to_f32(tl.load(Values + offs)))


def supported_fp8_names(capability):
    """Which fp8 names Triton accepts for one compute capability, from Triton itself."""
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend

    options = CUDABackend(GPUTarget("cuda", capability, 32)).parse_options(
        {"num_warps": 4, "num_ctas": 1, "num_stages": 3})
    return set(options.supported_fp8_dtypes)


def launch_script_models():
    """The model directories the launch directory references, expanded and de-duplicated."""
    launch = Path(__file__).resolve()
    for _ in range(6):
        launch = launch.parent
        if (launch / "launch").is_dir():
            break
    else:
        return []
    models = set()
    for script in sorted((launch / "launch").glob("*.sh")):
        fields = script.read_text(errors="replace").split()
        for index, field in enumerate(fields):
            if field in ("--model", "--model-path") and index + 1 < len(fields):
                models.add(os.path.expanduser(fields[index + 1]))
    return sorted(models)


def fp8_block_recipces_on_box():
    """{model basename: block size} for referenced checkpoints that are block-fp8 here."""
    found = {}
    for model in launch_script_models():
        config = Path(model) / "config.json"
        if not config.is_file():
            continue
        text = json.loads(config.read_text(errors="replace"))
        quant = (text.get("quantization_config") or {}).get(
            "total_config", text.get("quantization_config") or {})
        if quant.get("quant_method") == "fp8" and quant.get("weight_block_size"):
            found[Path(model).name] = quant["weight_block_size"][0]
    return found


def run_census(component, fake_capability, block, save_path=None, perturb=None,
               compile_for=None, mode="route"):
    """Ask a fresh process what its Triton launches carry, believing it is another GPU.

    compile_for makes Triton build every kernel for that arch before running it, which is how
    a cell answers "would this boot on that chip" instead of only "which dtypes moved".
    mode="reference" runs the same numbers in torch instead of Triton, which is the only
    reference a GPU without fp8 MMA can execute.
    Returns (fp8 argument list, how many launches ran, how the run ended).
    """
    env = dict(os.environ, LK_TEST_FAKE_CAP=str(fake_capability),
               LK_TEST_COMPILE_FOR=str(compile_for or ""))
    cache_dir = None
    if compile_for:
        # Triton's cache key ignores override_arch, so a shared cache dir would hand back the
        # host arch's binary and turn the verdict into a lie.
        cache_dir = tempfile.mkdtemp(prefix="fp8-census-")
        env["TRITON_CACHE_DIR"] = cache_dir
    command = [sys.executable, __file__, CHILD, component, str(block),
               str(save_path or "-"), str(perturb or "-"), mode]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=1800,
                                env=env)
    finally:
        if cache_dir:
            shutil.rmtree(cache_dir, ignore_errors=True)
    lines = [line for line in result.stdout.splitlines() if line.startswith("CENSUS|")]
    if not lines:
        tail = (result.stderr or result.stdout).strip().splitlines()[-3:]
        raise AssertionError(f"census child produced no verdict: {tail}")
    _, carried, launches, note = lines[0].split("|", 3)
    return json.loads(carried), int(launches), note


_CHILD_SOURCE = r'''
import json
import os
import sys

import torch
import triton.language as tl
import triton.runtime.jit as jit

RECORDED = []
TOTAL = [0]
_RUN = jit.JITFunction.run


def fp8_name(value):
    if isinstance(value, tl.dtype):
        return value.name if value.name.startswith("fp8") else None
    if isinstance(value, torch.Tensor):
        name = str(value.dtype)
        if "float8_e4m3fnuz" in name:
            return "fp8e4b8"
        if "float8_e4m3" in name:
            return "fp8e4nv"
        if "float8_e5m2" in name:
            return "fp8e5"
    return None


def run_and_record(self, *args, **kwargs):
    # Record what the launcher hands Triton before running it: on a GPU that cannot compile fp8
    # the run raises, and the launch it attempted is still the verdict being asked for.
    names = list(getattr(self, "arg_names", []))
    bound = list(args) + [v for k, v in kwargs.items() if k in names]
    carried = []
    for index, arg in enumerate(bound):
        name = fp8_name(arg)
        if name:
            carried.append([self.fn.__name__, names[index] if index < len(names)
                            else f"pos{index}", name])
    TOTAL[0] += 1
    if carried:
        RECORDED.extend(carried)
    return _RUN(self, *args, **kwargs)


jit.JITFunction.run = run_and_record

component, block = sys.argv[2], int(sys.argv[3])
save_path = sys.argv[4] if len(sys.argv) > 4 else "-"
perturb = sys.argv[5] if len(sys.argv) > 5 else "-"
mode = sys.argv[6] if len(sys.argv) > 6 else "route"
compile_for = os.environ.get("LK_TEST_COMPILE_FOR")
if compile_for:
    # Read at compile time; the JIT cache ignores it, so this process must compile before it
    # launches anything for the verdict to mean "would this boot on that chip".
    import triton.knobs

    triton.knobs.runtime.override_arch = compile_for
torch.cuda.init()
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import ServerArgs
from sglang.kernels.ops.quantization import fp8_emulate

publish(ServerArgs(model_path="dummy"), role="test")
fp8_emulate.fp8_native_supported.cache_clear()

H, I, E, TOPK, M = GEOMETRY
device = "cuda"
f8 = torch.float8_e4m3fn


def e4m3(*shape):
    """Finite e4m3 values; every run of this child must see the same bytes."""
    return torch.randn(*shape, device=device).to(f8)


def block_scales(*shape):
    return torch.rand(*shape, device=device) * 0.5 + 0.75


torch.manual_seed(0)

if component == "moe":
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
        try_get_optimal_moe_config,
    )
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    w1 = e4m3(E, 2 * I, H)
    w2 = e4m3(E, H, I)
    scales = {1: block_scales(E, 2 * I // block, H // block),
              2: block_scales(E, H // block, I // block)}
    ids = torch.randint(0, E, (M, TOPK), device=device, dtype=torch.int32)
    weights = torch.rand(M, TOPK, device=device)
    chosen = try_get_optimal_moe_config(w1.shape, w2.shape, TOPK, None, M,
                                        block_shape=[block, block])
    config = chosen[0] if isinstance(chosen, tuple) else chosen

    STAGES = (
        (torch.randn(M, H, dtype=torch.bfloat16, device=device), w1, scales[1], TOPK, 2 * I),
        (torch.randn(M * TOPK, I, dtype=torch.bfloat16, device=device), w2, scales[2], 1, H),
    )

    def go():
        outs = []
        for A, W, scale, top_k, out_width in STAGES:
            sorted_ids, expert_ids, padded = moe_align_block_size(
                ids, config["BLOCK_SIZE_M"], E, None)
            out = torch.empty(A.shape[0], top_k, out_width, dtype=torch.bfloat16,
                              device=device)
            invoke_fused_moe_kernel(
                A, W, None, out, None, scale, None, weights, ids, sorted_ids, expert_ids,
                padded, False, top_k, config, tl.bfloat16, True, False, False, False,
                False, [block, block])
            outs.append(out.flatten(0, 1))
        return torch.cat(outs, dim=1)

    if mode == "reference":
        # The arithmetic both Triton routes claim, done in torch fp32, so that a GPU without
        # fp8 MMA still has a reference the route it ships can be faced with.
        def go():
            outs = []
            for A, W, scale, top_k, out_width in STAGES:
                experts = ids.reshape(-1).long()
                rows = torch.arange(experts.numel(), device=device) // top_k
                result = torch.empty(experts.numel(), out_width, dtype=torch.float32,
                                     device=device)
                for expert in range(E):
                    chosen = experts == expert
                    if not bool(chosen.any()):
                        continue
                    dequant = (W[expert].float()
                               * scale[expert].repeat_interleave(block, 0)
                               .repeat_interleave(block, 1))
                    result[chosen] = A.float()[rows[chosen]] @ dequant.t()
                outs.append(result)
            return torch.cat(outs, dim=1)
elif component == "kv":
    from sglang.kernels.ops.kvcache.mla_buffer import set_mla_kv_buffer_cast_triton

    NOPE_DIM, ROPE_DIM, SLOTS = 512, 64, 32
    ROWS = min(M, SLOTS // 2)
    nope = torch.randn(ROWS, NOPE_DIM, dtype=torch.bfloat16, device=device)
    rope = torch.randn(ROWS, ROPE_DIM, dtype=torch.bfloat16, device=device)
    LOC = torch.randperm(SLOTS, device=device, dtype=torch.int64)[:ROWS]

    def go():
        # NaN-filled rows: a byte the write forgets stays visible in the saved result.
        rows = torch.full((SLOTS, NOPE_DIM + ROPE_DIM), float("nan"),
                          dtype=torch.bfloat16, device=device).to(f8)
        set_mla_kv_buffer_cast_triton(rows, LOC, nope, rope,
                                      dcp_world_size=1, dcp_rank=0)
        return rows.view(torch.uint8).float()

    if mode == "reference":
        # torch's own e4m3 cast is what SM89+ hardware does, and it runs on every arch, so it
        # is the only bit-exact reference an Ampere card can execute for this write.
        def go():
            rows = torch.full((SLOTS, NOPE_DIM + ROPE_DIM), float("nan"),
                              dtype=torch.bfloat16, device=device).to(f8).view(torch.uint8)
            rows[LOC] = torch.cat([nope, rope], dim=1).to(f8).view(torch.uint8)
            return rows.float()
else:
    from sglang.srt.layers.quantization.fp8_utils import dispatch_w8a8_block_fp8_linear

    K, N = H, 4 * H
    W = e4m3(N, K)
    SCALE = block_scales(N // block, K // block)

    def go():
        return dispatch_w8a8_block_fp8_linear(weight_block_size=[block, block])(
            torch.randn(M, K, dtype=torch.bfloat16, device=device), W,
            [block, block], SCALE)

if perturb == "shift":
    # A shift the compared output must notice: one block along K for a GEMM (what a wrong
    # block-scale index would do), one row for the KV write (what a wrong loc would do).
    if component == "moe":
        # In place: the stage tuple holds these same tensors, so rebinding the dict would roll
        # a copy and the control would move nothing.
        for value in scales.values():
            value.copy_(torch.roll(value, shifts=1, dims=value.ndim - 1))
    elif component == "kv":
        LOC = (LOC + 1) % SLOTS
    else:
        SCALE = torch.roll(SCALE, shifts=1, dims=SCALE.ndim - 1)

try:
    result = go()
    note = "ran"
    if save_path != "-":
        torch.save(result.float().cpu(), save_path)
except Exception as error:
    # A compile refusal buries the fp8 line under the kernel source, so name it explicitly.
    prefix = "Triton refused the arch: " if (
        "not supported in this architecture" in str(error)) else ""
    note = prefix + f"{type(error).__name__}: {str(error)[:90]}"
print("CENSUS|" + json.dumps(RECORDED) + "|" + str(TOTAL[0]) + "|" + note)
'''


class TestFp8ReachesNoTritonBelowSm89(unittest.TestCase):
    @staticmethod
    def _uncompilable(carried):
        bad = []
        for cap in BELOW_SM89:
            allowed = supported_fp8_names(cap)
            bad += [f"{kernel}.{arg}={name} on sm{cap}"
                    for kernel, arg, name in carried if name not in allowed]
        return bad

    def test_triton_refuses_fp8e4nv_below_sm89(self):
        """The premise, read from Triton: no fp8e4nv type exists below SM89."""
        for cap in BELOW_SM89:
            self.assertNotIn("fp8e4nv", supported_fp8_names(cap),
                             f"sm{cap} unexpectedly accepts fp8e4nv")
        for cap in AT_OR_ABOVE_SM89:
            self.assertIn("fp8e4nv", supported_fp8_names(cap),
                          f"sm{cap} unexpectedly rejects fp8e4nv: the census is blind")

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU to run the launchers")
    def test_moe_block_fp8_sends_no_fp8_arg_below_sm89(self):
        """Asking for Ampere must not leave an fp8 tensor in the MoE launch."""
        for block in BLOCK_RECIPES:
            carried, launches, note = run_census("moe", 8.6, block)
            self.assertNotEqual(launches, 0, f"no launch ran at all ({note})")
            bad = self._uncompilable(carried)
            self.assertFalse(
                bad,
                f"block {block}x{block}: the MoE Triton launcher hands fp8 bytes to an arch "
                f"that cannot compile them, so a 3090 boot dies inside fused_moe_kernel. "
                f"Offenders: {sorted(set(bad))}. invoke_fused_moe_kernel is meant to pass "
                f"B.view(torch.uint8) with use_fp8_w8a16 when fp8_native_supported() is false.")

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU to run the launchers")
    def test_dense_block_fp8_sends_no_fp8_arg_below_sm89(self):
        """The dense half must keep fp8 bytes out of Triton on Ampere silicon too.

        A cell that launches nothing is not evidence: the auto selector reads real device
        facts as well, so on a SM89+ card it may pick a non-Triton family. On a SM80/SM86
        card every dense route ends in the Triton family, so every cell decides there.
        """
        for block in BLOCK_RECIPES:
            carried, launches, note = run_census("dense", 8.6, block)
            self.assertEqual(self._uncompilable(carried), [],
                             f"dense block {block} ({launches} launches): "
                             f"{sorted({tuple(item) for item in carried})} ({note})")

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU to run the launchers")
    def test_mla_fp8_kv_write_sends_no_fp8_arg_below_sm89(self):
        """The MLA fp8 KV write is the third place an fp8 value could reach Triton.

        It needs the same treatment as a GEMM: Triton refuses fp8e4nv however it appears,
        so the fused cast-on-store kernel has to encode the byte itself.
        """
        carried, launches, note = run_census("kv", 8.6, BLOCK_RECIPES[0])
        self.assertNotEqual(launches, 0, f"no launch ran at all ({note})")
        bad = self._uncompilable(carried)
        self.assertFalse(
            bad,
            f"the MLA fp8 KV write hands fp8 to an arch that cannot compile it, so an "
            f"MLA model with --kv-cache-dtype fp8_e4m3 dies at its first write. "
            f"Offenders: {sorted(set(bad))}. set_mla_kv_buffer_cast_triton is meant to "
            f"pass the buffer as bytes with E4M3_BYTES when fp8_native_supported() is false.")

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU to run the launchers")
    def test_the_e4m3_byte_decode_matches_the_fp8_type(self):
        """The in-register decode must be what Triton's own fp8 type would have read.

        Every byte except the two NaN encodings, exactly: this is the one place the bit
        pattern is written down, and a wrong exponent bias would only show up as drift.
        """
        values = torch.arange(256, dtype=torch.uint8, device="cuda")
        decoded = torch.empty(256, dtype=torch.float32, device="cuda")
        _decode_bytes[(1,)](values, decoded, BLOCK=256)
        expected = values.view(torch.float8_e4m3fn).to(torch.float32)
        nan_bytes = torch.tensor([0x7F, 0xFF], dtype=torch.uint8, device="cuda")
        # The two NaN encodings are excluded below: they compare unequal to themselves.
        mismatch = ~torch.isin(values, nan_bytes) & ~torch.eq(decoded, expected)
        self.assertFalse(bool(mismatch.any()),
                         f"the e4m3 byte decode no longer matches float8_e4m3fn at bytes "
                         f"{values[mismatch].tolist()}: {decoded[mismatch].tolist()} vs "
                         f"{expected[mismatch].tolist()}")
        # Decoding by shift and add has no NaN to give those two, so they land on the largest
        # magnitude it builds. A quantized checkpoint must never hold them.
        self.assertEqual(decoded[[0x7F, 0xFF]].tolist(), [480.0, -480.0])

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU to run the launchers")
    def test_the_ampere_route_computes_the_experts_the_byte_route_claims(self):
        """The route Ampere ships must compute what decoding the same bytes in torch computes.

        The fp8-dot route cannot be the reference on this silicon: fp8e4nv MMA is an SM89
        instruction, so asking for it here only makes Triton refuse to build it. The reference
        is therefore the arithmetic the kernel claims -- the same e4m3 bytes decoded, scaled per
        block, accumulated in fp32 -- and the gap left to explain is bf16 output rounding. The
        control shifts every block scale one block along K, what a wrong scale index would do.
        """
        with tempfile.TemporaryDirectory() as work:

            def run(name, capability=None, perturb=None, mode="route"):
                path = os.path.join(work, name)
                _, launches, note = run_census("moe", capability or 8.6, BLOCK_RECIPES[0],
                                               save_path=path, perturb=perturb, mode=mode)
                if mode == "reference":
                    self.assertEqual(launches, 0,
                                     f"{name}: a torch reference launched {launches} Triton "
                                     f"kernels, so it is not independent of the route")
                else:
                    self.assertGreater(launches, 0, f"{name}: nothing ran ({note})")
                self.assertEqual(note, "ran", f"{name}: {note}")
                return torch.load(path, weights_only=True)

            reference = run("reference", mode="reference")
            route = run("w8a16")
            control = run("shifted-scales", perturb="shift")
            scale = reference.norm().clamp_min(1.0)
            gap = float((route - reference).norm() / scale)
            control_gap = float((control - reference).norm() / scale)

        self.assertTrue(torch.isfinite(route).all(), "the Ampere route produced NaNs")
        self.assertLess(
            gap, 0.01,
            f"the byte route is {gap:.4f} away from decoding the same bytes in torch, more "
            f"than bf16 output rounding explains: the byte decode or the block-scale indexing "
            f"is wrong")
        self.assertGreater(
            control_gap, 3 * gap,
            f"shifting the block scales moved the output by {control_gap:.4f} against the "
            f"{gap:.4f} being asserted, so this comparison could not tell a scale-index "
            f"mistake from a correct result")
        if _host_runs_fp8():
            # Where fp8 MMA executes the two Triton routes can be faced with each other too;
            # e4m3 activations are the whole difference then.
            with tempfile.TemporaryDirectory() as work:
                path = os.path.join(work, "fp8-dot")
                _, launches, note = run_census("moe", 12.0, BLOCK_RECIPES[0], save_path=path)
                self.assertGreater(launches, 0, f"the fp8-dot route ran nothing ({note})")
                self.assertEqual(note, "ran", f"the fp8-dot route: {note}")
                native = torch.load(path, weights_only=True)
            native_gap = float((native - reference).norm() / scale)
            self.assertLess(
                native_gap, 0.06,
                f"the fp8-dot route is {native_gap:.4f} away from the same arithmetic in torch, "
                f"more than quantizing the activations to e4m3 explains")

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU to run the launchers")
    def test_the_ampere_kv_write_stores_the_same_bytes_as_the_native_one(self):
        """The byte route must store what the hardware cast would have, byte for byte.

        Nothing is lost on this route -- the encoder is the e4m3 cast done in int/fp32 -- so
        the comparison is exact rather than approximate. Shifting the loc is the control that
        proves the two buffers are being read and not just allocated the same size.
        """
        with tempfile.TemporaryDirectory() as work:

            def run(capability, name, perturb=None, mode="route"):
                path = os.path.join(work, name)
                _, launches, note = run_census("kv", capability, BLOCK_RECIPES[0],
                                               save_path=path, perturb=perturb, mode=mode)
                self.assertEqual(launches, 1 if mode == "route" else 0,
                                 f"{name}: {1 if mode == 'route' else 'no'} Triton write was "
                                 f"expected ({note})")
                self.assertEqual(note, "ran", f"{name}: {note}")
                return torch.load(path, weights_only=True)

            reference = run(8.6, "torch-cast", mode="reference")
            route = run(8.6, "bytes")
            control = run(8.6, "shifted", perturb="shift")
            native = run(12.0, "native") if _host_runs_fp8() else None

        self.assertTrue(torch.equal(reference, route),
                        f"the byte route differs from torch's e4m3 cast in "
                        f"{int((reference != route).sum())} of {reference.numel()} bytes: the "
                        f"in-kernel e4m3 encode is not the cast")
        self.assertFalse(bool(torch.equal(reference, control)),
                         "even a shifted write agreed, so this comparison sees no data")
        if native is not None:
            self.assertTrue(torch.equal(native, route),
                            f"the fused cast kernel and the byte route differ in "
                            f"{int((native != route).sum())} bytes on a GPU that can run both")

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU to run the launchers")
    def test_the_route_we_choose_compiles_for_the_chip_we_ship(self):
        """Compile the chosen route *for* SM80 rather than infer it from the dtypes.

        override_arch is read at compile time and the JIT cache ignores it, so the cell has
        to be a process that compiles for that arch before it launches anything. The fp8-dot
        route is compiled the same way as the control: it must be the one that is refused.
        """
        for block in BLOCK_RECIPES:
            carried, launches, note = run_census("moe", 8.6, block, compile_for="sm80")
            self.assertNotIn("refused", note,
                             f"block {block}: the route chosen for Ampere does not compile for "
                             f"SM80 ({note})")
            control_carried, _, control = run_census("moe", 12.0, block, compile_for="sm80")
            control_args = sorted({tuple(item) for item in control_carried})[:3]
            self.assertIn("refused", control,
                          f"block {block}: the fp8-dot route {control_args} also built for "
                          f"SM80, so this verdict proves nothing ({control})")

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU to run the launchers")
    def test_the_kv_write_we_choose_compiles_for_sm80(self):
        """The compile verdict for the KV writer, with the native write as its control."""
        _, launches, note = run_census("kv", 8.6, BLOCK_RECIPES[0], compile_for="sm80")
        self.assertNotEqual(launches, 0, f"nothing ran at all ({note})")
        self.assertNotIn("refused", note,
                         f"the KV write chosen for Ampere does not compile for SM80 ({note})")
        _, _, control = run_census("kv", 12.0, BLOCK_RECIPES[0], compile_for="sm80")
        self.assertIn("refused", control,
                      f"the native fp8 write also built for SM80, so this verdict proves "
                      f"nothing ({control})")

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU to run the launchers")
    def test_census_sees_fp8_where_the_arch_allows_it(self):
        """Non-vacuity: choosing the native route must put fp8 in the launch, and be seen doing it.

        What is counted is what the launcher hands Triton, so a GPU that then refuses to compile
        fp8e4nv still gives the verdict -- the census would otherwise be blind exactly on the
        cards this file is about.
        """
        carried, launches, note = run_census("moe", 12.0, 128)
        self.assertGreater(launches, 0, f"nothing was launched ({note})")
        self.assertTrue([name for _, _, name in carried],
                        f"the census cannot see fp8 at all ({note}): its other verdicts "
                        f"would pass on an empty record")

    def test_launch_scripts_point_at_block_fp8_models_we_claim_to_boot(self):
        """The block recipes tested above still cover the referenced fp8 checkpoints."""
        found = fp8_block_recipces_on_box()
        if not found:
            self.skipTest("no referenced checkpoint with config.json on this box")
        missing = {name: size for name, size in found.items()
                   if size not in BLOCK_RECIPES}
        self.assertFalse(
            missing,
            f"launch scripts reference block-fp8 models with an untested block size: "
            f"{missing}; add it to BLOCK_RECIPES (models covered: {sorted(found)})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == CHILD:
        exec(_CHILD_SOURCE)
    else:
        unittest.main()

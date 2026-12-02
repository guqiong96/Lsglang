from __future__ import annotations

import torch
import triton
import triton.language as tl

from typing import Optional, Tuple

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import is_hip_runtime, is_musa_runtime


def cuda_capability_uses_fp8_e4b15(cuda_capability: Tuple[int, int]) -> bool:
    """Triton names E4M3 as fp8e4b15 before SM89 -- and on SM89 itself.

    Ada is grouped with Ampere on purpose: 8.9 is the one capability whose fp8
    kernels nothing here has validated, and a 4x4090 deployment only reached
    them because of the ``>= (8, 9)`` split.
    """
    return cuda_capability < (8, 9) or cuda_capability == (8, 9)


def use_fp8_e4b15_for_e4m3fn(
    device: Optional[int] = None,
    cuda_capability: Optional[Tuple[int, int]] = None,
) -> bool:
    """Triton names E4M3 as fp8e4b15 on CUDA architectures before SM89.

    Pass ``cuda_capability`` to ask about a specific chip, or ``device`` to ask
    about one torch ordinal: on a mixed-arch host an answer taken from device 0
    silently picks the wrong Triton dtype name for the other ranks. Asked about
    nothing, the answer comes from the arch sglang already detected.
    """
    if cuda_capability is None:
        if is_hip_runtime() or is_musa_runtime() or not torch.cuda.is_available():
            return False
        if device is None:
            # current_arch() answers from detection already done, so a probe at
            # import time does not build a CUDA context.
            arch = current_arch().cuda
            if arch is None:  # non-CUDA device that still reports CUDA available
                return False
            cuda_capability = arch.capability
        else:
            cuda_capability = torch.cuda.get_device_capability(device)
    return cuda_capability_uses_fp8_e4b15(cuda_capability)


@triton.jit
def ue8m0_to_fp32(scale_u8):
    # Byte 0 is 2**-127, byte 255 is NaN, otherwise 2**(byte - 127).
    normal = (scale_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    denormal = tl.full(scale_u8.shape, 0x00400000, tl.int32).to(
        tl.float32, bitcast=True
    )
    scale = tl.where(scale_u8 == 0, denormal, normal)
    return tl.where(scale_u8 == 255, float("nan"), scale)


def fp8_dtype_to_triton(fp8_dtype: torch.dtype):
    if fp8_dtype == torch.float8_e4m3fn:
        if use_fp8_e4b15_for_e4m3fn():
            return tl.float8e4b15
        return tl.float8e4nv
    if fp8_dtype == torch.float8_e4m3fnuz:
        return tl.float8e4b8
    if fp8_dtype == torch.float8_e5m2:
        return tl.float8e5
    raise ValueError(f"Unsupported FP8 dtype: {fp8_dtype}")

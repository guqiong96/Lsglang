"""fp8 e4m3 bit helpers for GPUs whose Triton has no ``fp8e4nv`` type.

Triton before Ada (SM89) cannot even name ``tl.float8e4nv``: both a pointer to
it (``.to(tl.pointer_type(tl.float8e4nv))``) and a value cast (``x.to(tl.float8e4nv)``)
fail during ``to_ir`` with ``type fp8e4nv not supported in this architecture``.
These helpers reproduce the two uses those kernels need — decode a raw e4m3 byte,
and round a float to the nearest e4m3 value (round-half-to-even, the e4m3 cast) —
entirely in int/fp32 so the fp8 type is never materialized. SM89+ keeps its
native hardware path; this module is only reached when gated off by
:func:`fp8_native_supported`.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@lru_cache(maxsize=1)
def fp8_native_supported() -> bool:
    """Whether Triton can name ``fp8e4nv`` on this device (SM89 / Ada and newer).

    The one answer for every route that would put fp8 in a Triton kernel: below Ada the
    type fails to build however it appears -- an fp8 tensor argument, a load, a cast on
    store, or a ``tl.dot`` -- so those routes must carry raw e4m3 bytes and use the
    helpers here. Ada is treated like Ampere on purpose: the route only a 40-series card
    takes is the one a 4x4090 field report shows garbling block-fp8 weights.
    """
    # Non-CUDA builds name fp8 their own way; this gate is about NVIDIA Triton only.
    if torch.version.hip is not None or not torch.cuda.is_available():
        return True
    from sglang.kernels.ops.quantization.cap_override import device_capability

    cap = device_capability()
    return cap >= (8, 9) and cap != (8, 9)


def kv_cache_reads_as_e4m3_bytes(dtype: torch.dtype) -> bool:
    """Whether a KV cache of this dtype has to be read as raw e4m3 bytes.

    Only e4m3 takes that route: Triton has named fp8e5 since SM80, so an e5m2 cache reads
    natively on every arch here, and fp8e4nv is the only type missing below Ada.
    """
    return dtype == torch.float8_e4m3fn and not fp8_native_supported()


# The encoder that pairs with e4m3fn_u8_to_f32, for the store side of a kernel on a
# GPU where Triton cannot form an fp8e4nv pointer (see fp8_native_supported). Moved
# here from the DSA act-quant kernel so every in-register e4m3 store shares it.
#
@triton.jit
def f32_to_e4m3fn_u8(x):
    """Encode f32 -> ``e4m3fn`` (1-4-3, exp bias 7, max 448, no inf) raw uint8
    bits, for Ampere (SM80/SM86/SM89) where Triton cannot materialize the
    ``fp8e4nv`` type in a kernel. Round-to-nearest-even (RNE), saturates
    |x| > 448 to +/-448, and maps a NaN magnitude to zero (a quantizer that
    saturates never stores a NaN byte).

    NOTE: the upstream vLLM reference (``fp8_utils._f32_to_e4m3_uint8``) derives
    the exponent via ``tl.log2``, which on our Triton rounds ``log2(v)`` up to
    the next integer for values just below a power of two (e.g. ``log2(127.99)``
    -> 7.0), wrongly routing them through the subnormal path and encoding to a
    tiny value (127.99 -> ~0.0156 instead of ~128). That is a real bug for
    activation quantization (activations routinely reach ~128). This version
    derives the exponent exactly from the fp32 bit pattern (no ``tl.log2``), so
    it is correct at every power-of-two boundary.
    """
    x = x.to(tl.float32)
    # The sign comes from the bit, not from `x < 0`: that comparison is False for
    # -0.0 and for -NaN, which would store +0 where the hardware cast stores -0.
    sign = (x.to(tl.int32, bitcast=True) >> 31) & 1
    a = tl.abs(x)
    a = tl.where(a != a, 0.0, a)  # NaN -> 0 magnitude
    a = tl.minimum(a, 448.0)
    is_zero = a == 0.0
    a_safe = tl.where(is_zero, 1.0, a)
    bits = a_safe.to(tl.int32, bitcast=True)
    exp8 = (bits >> 23) & 0xFF
    man = bits & 0x7FFFFF

    # ---- fp8 normal output (a >= 2^-6): exact via fp32 bit manipulation ----
    # value = 2^(exp8-127) * (1 + man/2^23).  e4m3 keeps 4 mantissa bits
    # (1 implicit + 3), so RNE-round the 24-bit mantissa to a multiple of 2^20.
    man24 = (1 << 23) | man  # in [2^23, 2^24)
    low20 = man24 & 0xFFFFF
    r = man24 + (1 << 19)  # add half ulp (2^19)
    is_tie = low20 == (1 << 19)
    bit20 = (man24 >> 20) & 1  # LSB of the kept 4-bit mantissa
    r = tl.where(is_tie & (bit20 == 0), r - 1, r)  # ties-to-even
    e4 = exp8 - 120  # e4m3 biased exponent
    m4 = (r >> 20) - 8  # strip implicit leading 1
    carry = r >= (1 << 24)
    m4 = tl.where(carry, 0, m4)
    e4 = e4 + carry
    e4 = tl.minimum(e4, 15)  # overflow -> max (a<=448 so e4<=15 normally)
    byte_n = (sign << 7) | (e4 << 3) | m4

    # ---- fp8 subnormal output (a < 2^-6): value = m * 2^-9, m in [0,7] ----
    # m = RNE(a * 512).  a*512 in [0, 8); RNE via round-half-to-even.
    t = a * 512.0
    ti = tl.floor(t)
    frac = t - ti
    rne = ti + tl.where(
        frac > 0.5,
        1.0,
        tl.where(frac == 0.5, tl.where((ti.to(tl.int32) & 1) == 1, 1.0, 0.0), 0.0),
    )
    m_s = rne.to(tl.int32)  # in [0, 8]
    is_promote = m_s >= 8  # rounds up to min normal 2^-6
    m_s2 = tl.where(is_promote, 0, m_s)
    byte_s = tl.where(
        is_promote, (sign << 7) | (1 << 3), (sign << 7) | m_s2
    )

    byte = tl.where(a >= 0.015625, byte_n, byte_s)  # 2^-6 boundary
    byte = tl.where(is_zero, (sign << 7), byte)  # +0 -> 0x00, -0 -> 0x80
    return byte.to(tl.uint8)


@triton.jit
def e4m3fn_u8_to_f32(u):
    """Decode an ``e4m3fn`` byte (1-4-3, exp bias 7) to f32, every one of the 256
    patterns matching a cast of Triton's own ``fp8e4nv`` -- NaN stays NaN."""
    ui = u.to(tl.int32)
    sign = (ui >> 7) & 1
    exp = (ui >> 3) & 0xF
    man = ui & 0x7
    mant = man.to(tl.float32) * 0.125
    val = tl.where(
        exp != 0,
        tl.exp2((exp - 7).to(tl.float32)) * (1.0 + mant),
        0.015625 * mant,
    )
    # S.1111.111 is e4m3fn's only NaN (it has no infinity); shift-and-add has no
    # NaN to give it, so it is written in, and a corrupt cache row stays loud.
    val = tl.where((exp == 0xF) & (man == 0x7), float("nan"), val)
    return tl.where(sign != 0, -val, val)


@triton.jit
def round_to_e4m3fn_f32(x):
    """Round ``x`` to the nearest ``e4m3fn`` value and return it as f32 — the
    value cast ``x.to(tl.float8e4nv).to(tl.float32)`` done without that type.

    Round-half-to-even via ``rint`` on the quantized mantissa. The exponent is
    read from the IEEE bits (exact at binade boundaries, unlike ``log2``) and
    clamped to e4m3's minimum normal exponent (-6) so the subnormal range uses a
    fixed 2**-9 grid. ``|x|`` is saturated to 448 first, matching the saturating
    fp8 cast (e4m3fn has no value in (448, 512)).
    """
    a = tl.minimum(tl.abs(x), 448.0)
    bits = a.to(tl.int32, bitcast=True)
    e32 = (bits >> 23) & 0xFF
    is_sub = bits < 0x00800000
    e = tl.where(is_sub, -126, e32 - 127)
    e_step = tl.maximum(e, -6)
    step = tl.exp2(e_step.to(tl.float32) - 3.0)
    q = libdevice.rint(a / step)
    mag = q * step
    return tl.where(x < 0, -mag, mag)

"""Paired-4:8 sparse NVFP4 experts ("MoESQ", layout pair-bitmask) read as dense.

The checkpoint stores each quantized projection as ``X.weight_sparse_packed`` --
4 E2M1 codes per 8 weights -- plus ``X.weight_sparse_mask``, which 4 of the 8, and
keeps the dense format's FP8-E4M3 scale every 32 DENSE weights (design doc:
opencode/designs/moesq_paired48_nvfp4.md). Since the scale already sits where the
dense format puts it, turning that back into ``X.weight_packed`` is a load-time
insert of zero nibbles and nothing else: lk_moe.paired48 does it and its own gate
says which readings are wrong (a mis-read gives weights that look fine while
keeping 5-13 % instead of 71 % of the source energy).

Doing it here, over the stream of (name, tensor) pairs, rather than inside a
quant scheme is what keeps the feature this small:

  * a scheme's weight_loader sees one tensor at a time, and the two halves of a
    projection are not neighbours in the stream -- the multi-threaded safetensors
    iterator yields in completion order, not file order -- so a scheme would carry
    this buffer anyway;
  * FusedMoE's stacked-parameter plumbing would need a name it does not have, on
    top of the expert / shard_id / TP sharding it already resolves;
  * after this transform there is ONE name, the dense one, so everything below --
    TP sharding, the w1/w2 shard split, the scales, the global scale, and the
    numerical gates written for dense NVFP4 -- is the path it already runs.

Nothing downstream learns the bytes were ever sparse, which is the point: the
sparse form costs storage, not a second weight path.
"""

from typing import Iterator, Optional, Tuple

import torch

LAYOUT = "pair-bitmask"
VERSION = 1
PACKED_SUFFIX = "weight_sparse_packed"
MASK_SUFFIX = "weight_sparse_mask"
DENSE_SUFFIX = "weight_packed"


def paired48_description(model_config) -> Optional[dict]:
    """The checkpoint's paired48_sparse description, or None if it does not use it.

    Raises for a description whose layout or version this code does not implement:
    decoding an unknown layout as pairs produces plausible weights, so the one
    thing worth stopping a launch for is exactly that.
    """
    quant_config = getattr(model_config, "hf_quant_config", None) or {}
    description = quant_config.get("paired48_sparse")
    if description is None:
        return None
    layout = description.get("layout")
    version = description.get("version")
    if layout != LAYOUT or version != VERSION:
        raise ValueError(
            f"checkpoint declares paired48_sparse layout={layout!r} version={version!r}; "
            f"this build implements layout={LAYOUT!r} version={VERSION}. Reading a "
            "different layout as pairs yields weights that look fine, so it is refused."
        )
    return description


def unpack_paired48_weights(
    weights: Iterator[Tuple[str, torch.Tensor]],
    description: Optional[dict],
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Replace every (sparse packed, mask) pair by the dense weight it describes.

    A no-op when the checkpoint does not declare the format. Otherwise it MUST see
    at least one pair: an unmatched sparse tensor, or a checkpoint whose declared
    format went nowhere near the model, raises -- a name the model does not know is
    otherwise skipped silently and the experts stay dummy.
    """
    if description is None:
        yield from weights
        return

    from lk_moe.paired48 import unpack  # lazy: pulls the native library

    pending: dict[str, dict[str, torch.Tensor]] = {}
    unpacked = 0
    for name, tensor in weights:
        suffix = next((s for s in (PACKED_SUFFIX, MASK_SUFFIX)
                       if name.endswith(s)), None)
        if suffix is None:
            yield name, tensor
            continue
        # Either half may arrive first -- the iterator's order is the threads'
        # completion order -- so an incomplete projection is only detectable at the
        # end, when the stream is exhausted and something is still pending.
        stem = name[: -len(suffix)]
        halves = pending.setdefault(stem, {})
        halves["packed" if suffix == PACKED_SUFFIX else "mask"] = tensor
        if len(halves) < 2:
            continue
        del pending[stem]
        packed, mask = halves["packed"], halves["mask"]
        if packed.shape[:-1] != mask.shape[:-1] or mask.shape[-1] * 4 != packed.shape[-1]:
            raise ValueError(
                f"{stem}: {packed.shape[-1]} packed bytes do not go with "
                f"{mask.shape[-1]} mask bytes: one mask byte describes two groups "
                f"of 8, so {packed.shape[-1] // 4} were expected")
        rows = packed.numel() // packed.shape[-1]
        cols = packed.shape[-1] * 4
        dense = unpack(packed.reshape(rows, packed.shape[-1]),
                       mask.reshape(rows, mask.shape[-1]), rows, cols)
        unpacked += 1
        yield stem + DENSE_SUFFIX, dense

    if pending:
        raise ValueError(
            f"{len(pending)} projections never got both halves: "
            f"{[(stem, sorted(halves)) for stem, halves in sorted(pending.items())][:3]}"
        )
    if unpacked == 0:
        raise ValueError(
            f"config declares paired48_sparse={description} but the checkpoint "
            f"carried no {PACKED_SUFFIX} tensor at all: config and weights disagree"
        )

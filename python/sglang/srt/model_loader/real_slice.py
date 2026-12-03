"""Load one real layer into an otherwise dummy model.

The question this exists to answer is "does the code path work", which a dummy
checkpoint cannot answer (every tensor is random, so shapes are the only thing a
launch can prove) and a full checkpoint answers only at full price. Here the model
keeps its real config, its real class and its real quantisation, and one layer's
tensors are read from a real checkpoint on top of the dummy fill; everything else
stays random. Routing, expert staging, graph capture, the activation and the
quantised GEMMs then all run for real over weights that exist.

What is real and what is not has to be impossible to miss, so this module is loud
in three places: a banner at load time, a per-layer report of which layers got real
weights, and a check that every tensor the slice carried actually landed. That last
one is not decoration -- sglang's model ``load_weights`` skips a name it cannot
resolve and counts it as loaded, so a slice whose names do not match the model would
otherwise leave the experts holding dummy bytes while the launch looked clean.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import torch

logger = logging.getLogger(__name__)

LAYER_RE = re.compile(r"^(.*?)\.layers\.(\d+)\.(.*)$")
_EXPERT_RE = re.compile(r"experts\.(\d+)\.w[123]\.")
# Enough of a tensor to tell one from another: 16 bytes is below any plausible
# collision for weights that differ, and reading it costs nothing.
FINGERPRINT_BYTES = 16

SLICE_CONFIG_KEY = "real_slice"


def parse_slice_config(extra_config, load_format):
    # Returns None (nothing asked for) or (files, checkpoint layer numbers).
    """(files, checkpoint layer numbers), or None when nothing was asked for.

    The only accepted form is
        {"real_slice": {"paths": [...], "layers": [1]}}
    with paths pointing at .safetensors files or at a directory holding them, and
    layers naming the LAYER NUMBERS IN THE CHECKPOINT. Anything vaguer -- a count,
    a range, "the first layer" -- would let a typo quietly change which weights are
    real, so it is refused.
    """
    if extra_config is None:
        return None
    unknown = set(extra_config) - {SLICE_CONFIG_KEY}
    if unknown:
        raise ValueError(f"unknown model_loader_extra_config keys: {sorted(unknown)}")
    spec = extra_config.get(SLICE_CONFIG_KEY)
    if not isinstance(spec, dict):
        raise ValueError(f"{SLICE_CONFIG_KEY} must be an object, got {spec!r}")
    left = set(spec) - {"paths", "layers"}
    if left:
        raise ValueError(f"{SLICE_CONFIG_KEY} has unknown keys: {sorted(left)}")
    paths, layers = spec.get("paths"), spec.get("layers")
    if not paths or not layers:
        raise ValueError(f"{SLICE_CONFIG_KEY} needs both paths and layers")
    files: list[Path] = []
    for entry in paths if isinstance(paths, list) else [paths]:
        path = Path(entry).expanduser()
        if path.is_dir():
            found = sorted(path.glob("*.safetensors"))
            if not found:
                raise ValueError(f"{path} holds no .safetensors file")
            files.extend(found)
        elif path.suffix == ".safetensors" and path.is_file():
            files.append(path)
        else:
            raise ValueError(f"{entry} is neither a .safetensors file nor a directory")
    if not isinstance(layers, list) or any(
        not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in layers
    ):
        raise ValueError(f"{SLICE_CONFIG_KEY} layers must be non-negative ints")
    return files, list(layers)


def remap_layer(name: str, layers: Sequence[int]) -> str | None:
    """Checkpoint layer L becomes model layer <its position in layers>; None if the
    tensor belongs to a layer that was not asked for. Names without a layer number
    (embeddings, lm_head, the final norm) pass through."""
    match = LAYER_RE.match(name)
    if match is None:
        return name
    prefix, number, rest = match.groups()
    number = int(number)
    if number not in layers:
        return None
    return f"{prefix}.layers.{layers.index(number)}.{rest}"


def slice_tensors(
    files: Sequence[Path], layers: Sequence[int]
) -> tuple[Iterator[tuple[str, torch.Tensor]], dict[str, bytes]]:
    """(name, tensor) for the asked-for layers, and the fingerprint of each.

    One file is opened at a time: a real layer is gigabytes, and holding them all
    would make the point of loading a slice moot.
    """
    from safetensors import safe_open

    keys: dict[str, bytes] = {}

    def walk() -> Iterator[tuple[str, torch.Tensor]]:
        for path in files:
            with safe_open(str(path), framework="pt") as handle:
                for name in handle.keys():  # noqa: SIM118 -- safetensors has no __iter__
                    target = remap_layer(name, layers)
                    if target is None:
                        continue
                    tensor = handle.get_tensor(name)
                    keys[target] = _fingerprint(tensor)
                    yield target, tensor

    return walk(), keys


def slice_stream(
    files: Sequence[Path], layers: Sequence[int], model_config=None
) -> tuple[Iterator[tuple[str, torch.Tensor]], dict[str, bytes]]:
    """(stream, keys) for a slice: filtered by layer, renumbered, unpacked if the
    checkpoint stores its experts as paired-4:8 sparse, and fitted to a config that
    names fewer experts than the checkpoint has.

    The unpack belongs here rather than in the caller. A K3 slice is sparse on disk and
    dense by the time the model sees it, so the names and bytes the model is meant to
    receive are the ones the LAST transform in the chain emits; taking the fingerprints
    before it would have the coverage check refuse every expert. With no model_config,
    or a checkpoint that does not declare the format, this is ``slice_tensors``.
    """
    from sglang.srt.model_loader.paired48 import (  # lazy: pulls the native library
        paired48_description,
        unpack_paired48_weights,
    )

    weights, _ = slice_tensors(files, layers)
    weights = unpack_paired48_weights(weights, paired48_description(model_config))
    num_experts = config_num_experts(model_config)
    if num_experts:
        weights = fit_expert_axis(weights, num_experts)
    return record_stream(weights)


# The router is the only part of a MoE layer that carries the expert count as an axis:
# the expert weights themselves are one tensor per expert, and dropping the ids above
# the config's count leaves every other tensor the right shape.
ROUTER_WEIGHT_SUFFIXES = (
    "block_sparse_moe.gate.weight",
    "block_sparse_moe.gate.e_score_correction_bias",
)


def config_num_experts(model_config) -> int:
    """The number of experts the model was BUILT with, or 0 if it does not say."""
    hf_config = getattr(model_config, "hf_config", None)
    for cfg in (hf_config, getattr(hf_config, "text_config", None)):
        count = getattr(cfg, "num_experts", 0) or 0
        if count:
            return int(count)
    return 0


def fit_expert_axis(
    weights: Iterable[tuple[str, torch.Tensor]], num_experts: int
) -> Iterator[tuple[str, torch.Tensor]]:
    """Cut the router's table down to the experts this model actually has.

    A slice whose config names fewer experts than the checkpoint has -- the usual way to
    fit a trial model in memory -- keeps the checkpoint's router. The model then builds
    a [num_experts, ...] gate and default_weight_loader refuses an oversized weight with
    a shape assertion, which looks like a broken slice.

    So this shortens ONLY the router rows, and only the checkpoint's first ``num_experts``
    of them: those are exactly the expert ids the model owns, and expert weights are
    matched by id, so ids 0..n-1 stay consistent across the whole layer. Routing is
    therefore restricted to the kept experts -- stated in the log line, because a model
    that can only pick from 64 of 896 experts is not the shipped model.

    A SHORTER table cannot be fixed here: rows would have to be invented. It is left
    alone to fail with the same assertion, which is the honest answer.
    """
    for name, tensor in weights:
        if name.endswith(ROUTER_WEIGHT_SUFFIXES) and tensor.dim() and \
                tensor.shape[0] > num_experts:
            logger.info(
                "[slice] %s: keeping the first %d of the checkpoint's %d rows. This "
                "model routes among %d experts, so the experts cut here can never be "
                "selected and the run is not the shipped model's routing.",
                name, num_experts, tensor.shape[0], num_experts,
            )
            tensor = tensor[:num_experts]
        yield name, tensor


def record_stream(weights: Iterable[tuple[str, torch.Tensor]]):
    """(stream, keys) -- fingerprint each (name, tensor) as it LEAVES the stream.

    Used instead of ``slice_tensors``' own keys whenever something between the file
    and the model rewrites tensors: a paired-4:8 slice is sparse on disk and dense by
    the time the model sees it, so checking coverage against the bytes and names in
    the shard would fail on every expert. What has to arrive is what the last
    transform handed out.
    """
    keys: dict[str, bytes] = {}

    def walk() -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in weights:
            keys[name] = _fingerprint(tensor)
            yield name, tensor

    return walk(), keys


def _fingerprint(tensor: torch.Tensor) -> bytes:
    """The tensor's first bytes. Content, not shape: a model that reshapes a tensor
    on its way to a parameter (K3 squeezes a 4-D block-scale to 2-D) still hands the
    same bytes over, and that is still the tensor arriving.

    reshape(-1) before the view because K3's weight_global_scale and
    input_global_scale are 0-D float32, and viewing a 0-D float as bytes is an error
    -- flattening first also keeps two scalars of different value apart, which a
    fingerprint that skipped them would not.
    """
    flat = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    return bytes(flat[:FINGERPRINT_BYTES].cpu().numpy().tobytes())


def check_slice_coverage(keys: dict[str, bytes], seen: Iterable[bytes],
                         num_experts: int) -> None:
    """Stop unless every tensor the slice carried reached a parameter.

    ``keys`` maps each slice tensor's (post-remap) name to its first bytes; ``seen``
    is what the model's own weight loaders were handed. Experts above ``num_experts``
    are the deliberate truncation a shrunken config asks for, and are the only
    tensors allowed to go unmatched.
    """
    remaining = Counter(seen)
    unmatched = []
    for name, key in keys.items():
        if remaining[key]:
            remaining[key] -= 1
        elif not _out_of_range_expert(name, num_experts):
            unmatched.append(name)
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} of {len(keys)} slice tensors matched no parameter, so "
            f"the model is holding dummy bytes for them: {unmatched[:5]}. Check that "
            "the slice's tensor names and the config's architecture agree -- sglang "
            "skips a name it cannot resolve and counts it as loaded."
        )
    real_layers = sorted(
        {int(m.group(2)) for name in keys if (m := LAYER_RE.match(name))}
    )
    logger.info(
        "[slice] %d real tensors from %d checkpoint layer(s) %s; every other tensor "
        "in this model is RANDOM -- no number from this run describes accuracy",
        len(keys),
        len(real_layers),
        real_layers or ["(none: no per-layer tensors in the slice)"],
    )


def _out_of_range_expert(name: str, num_experts: int) -> bool:
    match = _EXPERT_RE.search(name)
    return match is not None and int(match.group(1)) >= num_experts


def record_load_calls(model: torch.nn.Module):
    """(fingerprints seen, restore) -- note what each parameter was actually handed.

    Every parameter gets a wrapper: the ones without a ``weight_loader`` would go
    through ``default_weight_loader``, and a slice tensor that lands there is exactly
    as real as one that lands in a sharded expert, so leaving it unwatched would
    report it missing. Nothing in sglang branches on the presence of the attribute
    except one qwen3_5 path, and restoring puts the model back as it was.
    """
    from sglang.srt.model_loader.weight_utils import default_weight_loader

    seen: list[bytes] = []
    original: list[tuple[torch.nn.Parameter, object]] = []
    for _, param in model.named_parameters():
        loader = getattr(param, "weight_loader", None)
        original.append((param, loader))
        param.weight_loader = _watch(loader or default_weight_loader, seen)

    def restore():
        for param, loader in original:
            if loader is None:
                del param.weight_loader
            else:
                param.weight_loader = loader

    return seen, restore


def _watch(loader, seen: list[bytes]):
    def watched(*args, **kwargs):
        for value in (*args, *kwargs.values()):
            # The parameter itself is the first argument every loader takes; the
            # checkpoint tensor is the next one.
            if isinstance(value, torch.Tensor) and not isinstance(
                value, torch.nn.Parameter
            ):
                seen.append(_fingerprint(value))
                break
        return loader(*args, **kwargs)

    return watched

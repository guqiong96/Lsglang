"""Build a one-MoE-layer K3 checkpoint out of a real one, without downloading it.

A Kimi-K3 layer's weights live in exactly one shard -- 13468 tensors in
``model-0000N-of-00094.safetensors`` -- so "load one layer for real" is a
byte-selection problem, not a truncation problem. This tool reads the shard headers
over HTTP, Range-reads the tensors it needs, and writes them out unchanged next to a
derived ``config.json``; ``--load-format dummy`` with a ``real_slice`` then puts them
into an otherwise dummy model (see ``sglang/srt/model_loader/real_slice.py``).

What the derived config changes, and why each one is forced:

  * ``num_hidden_layers: 1``            -- the model is one layer; without this the
    build allocates 93 layers and the exercise is over before it starts.
  * ``first_k_dense_replace: 0``        -- with 1, the only layer would be a dense
    MLP and no MoE code would run at all.
  * ``linear_attn_config.kda_layers``   -- K3 lists layer numbers starting at 1
    (``is_kda_layer(i)`` asks for ``i + 1``), so ``[1]`` means "layer 0 is KDA". K3
    has no MLA layers to fall back on: layer 1 and layer 4 carry the same
    ``A_log``/``dt_bias``/``*_conv1d`` tensors, so the KDA path is what the real
    weights describe and it has to run.
  * ``num_experts``                     -- experts are independent, so 64 of them
    exercise the same code as 896 while costing 720 MiB instead of 10 GiB. Grouping
    must still divide evenly, which is checked rather than assumed.

Everything else -- hidden size, intermediate size, head counts, the SiTU activation
pair, the nvfp4 quantisation block and its ``paired48_sparse`` declaration -- is
copied through untouched, because those are the things under test.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

RESOLVE = "https://modelscope.cn/models/{repo}/resolve/master/{name}"
EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")
MAX_SHARD_BYTES = 2 * 1024**3
# Names, not a bf16/uint8 assumption: the nvfp4 block scales are float8_e4m3 in this
# checkpoint (192 of the 993 tensors), and carrying them across as opaque bytes would
# quietly change what the scale paths are being tested on.
_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16,
    "BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2, "I64": torch.int64, "I32": torch.int32,
    "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool,
}


def _get(url: str, cache: Path, byte_range: str | None = None) -> bytes:
    if byte_range is None and cache.exists():
        return cache.read_bytes()
    cmd = ["curl", "-sL", "-f"]
    if byte_range:
        cmd += ["-r", byte_range]
    out = subprocess.run(cmd + [url], capture_output=True, check=True).stdout
    if byte_range is None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(out)
    return out


def _header(shard: str, repo: str, cache: Path) -> tuple[dict, int]:
    path = cache / "headers" / f"{shard}.json"
    if not path.exists():
        url = RESOLVE.format(repo=repo, name=shard)
        size = struct.unpack("<Q", _get(url, path, "0-7"))[0]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_get(url, path, f"8-{7 + size}"))
    return json.loads(path.read_bytes()), 8 + path.stat().st_size


def _tensor(name: str, shard: str, repo: str, cache: Path) -> torch.Tensor:
    table, data_at = _header(shard, repo, cache)
    meta = table[name]
    lo, hi = meta["data_offsets"]
    raw = _get(RESOLVE.format(repo=repo, name=shard), None, f"{data_at + lo}-"
                                                          f"{data_at + hi - 1}")
    dtype = _DTYPES.get(meta["dtype"])
    if dtype is None:
        raise SystemExit(f"no torch dtype for the checkpoint's {meta['dtype']} "
                         f"({name}) -- add it to _DTYPES rather than skipping it")
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(
        dtype).reshape(meta["shape"])


def select(index: dict, layer: int, experts: int, prefix: str,
           with_embed: bool) -> list[str]:
    """The tensor names to copy: one layer's worth, ``experts`` of its experts, and
    the layer-free tensors that make a forward pass mean something."""
    head = f"{prefix}layers.{layer}."
    root = f"{prefix.split('.')[0]}."       # the text weights all live under this
    chosen = []
    for name in index:
        if head in name:
            match = EXPERT_RE.search(name)
            if match and int(match.group(1)) >= experts:
                continue
            chosen.append(name)
        elif ".layers." not in name and name.startswith(root):
            # The layer-free text weights: embeddings, lm_head, the final norm and
            # the output residual pair. vision_tower and mm_projector names carry no
            # layer number either, and a language_only run never reads them.
            if "embed" in name or "lm_head" in name:
                if with_embed:
                    chosen.append(name)
            elif "norm" in name or "_proj" in name:
                chosen.append(name)
    return sorted(chosen)


def derive(config: dict, layer: int, experts: int) -> dict:
    text = config.get("text_config", config)
    groups = text.get("num_expert_groups", 1) or 1
    if experts % groups:
        raise SystemExit(
            f"--experts {experts} does not divide into the config's "
            f"{groups} expert groups; use a multiple of it")
    top_k = text.get("num_experts_per_token") or text.get("num_experts_per_tok") or 1
    if top_k > experts:
        raise SystemExit(f"--experts {experts} cannot serve top-k {top_k}")
    # Which attention the single model layer gets is decided by is_kda_layer alone, and
    # that reads K3's 1-based list, so the derived entry is [1] for a KDA layer and []
    # for any other. Both lists are kept complements of each other: a model with a layer
    # in neither list, or in both, describes an attention type that is never built.
    # sglang builds a full-attention backend whatever the layer count, and a KDA-only
    # model has no full KV pool for it to read, so the layer that has to be sliced for a
    # first run is a full-attention one (layers_attention/triton_backend.py _value_widths).
    la = text.setdefault("linear_attn_config", {})
    kda_layer = layer in (la.get("kda_layers") or [])
    kda_layers, full_attn_layers = ([1], []) if kda_layer else ([], [1])
    changed = {
        "num_hidden_layers": (text.get("num_hidden_layers"), 1),
        "first_k_dense_replace": (text.get("first_k_dense_replace"), 0),
        "num_experts": (text.get("num_experts"), experts),
        "linear_attn_config.kda_layers": (la.get("kda_layers"), kda_layers),
        "linear_attn_config.full_attn_layers": (
            la.get("full_attn_layers"), full_attn_layers),
    }
    text["num_hidden_layers"] = 1
    text["first_k_dense_replace"] = 0
    text["num_experts"] = experts
    la["kda_layers"] = kda_layers
    la["full_attn_layers"] = full_attn_layers
    config["language_only"] = True
    if "text_config" not in config:
        return config, changed
    config["text_config"] = text
    return config, changed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ISTA-DASLab/Kimi-K3-P48NVFP4-MoESQ")
    ap.add_argument("--layer", type=int, default=1,
                    help="layer NUMBER IN THE CHECKPOINT to keep real")
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default="language_model.model.")
    ap.add_argument("--skip-embed", action="store_true",
                    help="leave embeddings and lm_head to the dummy fill")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cache = args.out / ".cache"
    config = json.loads(_get(RESOLVE.format(repo=args.repo, name="config.json"),
                             cache / "config.json"))
    index = json.loads(_get(
        RESOLVE.format(repo=args.repo, name="model.safetensors.index.json"),
        cache / "index.json"))["weight_map"]

    names = select(index, args.layer, args.experts, args.prefix,
                   not args.skip_embed)
    by_shard = collections.Counter(index[n] for n in names)
    experts_kept = len({EXPERT_RE.search(n).group(1) for n in names
                        if EXPERT_RE.search(n)})
    print(f"  {len(names)} tensors from {args.layer + 1} checkpoint layer(s): "
          f"{by_shard.most_common()}")
    print(f"  {experts_kept} experts of layer {args.layer}, "
          f"embeddings {'skipped' if args.skip_embed else 'included'}")
    if args.dry_run:
        _, changes = derive(json.loads(json.dumps(config)), args.layer, args.experts)
        for key, (was, now) in changes.items():
            print(f"  {key}: {str(was)[:40]} -> {str(now)[:40]}")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    buckets: list[dict[str, torch.Tensor]] = [{}]
    sizes = [0]
    for name in names:
        tensor = _tensor(name, index[name], args.repo, cache)
        if sizes[-1] + tensor.numel() * tensor.element_size() > MAX_SHARD_BYTES:
            buckets.append({})
            sizes.append(0)
        buckets[-1][name] = tensor
        sizes[-1] += tensor.numel() * tensor.element_size()
        if len(buckets[-1]) % 200 == 0:
            print(f"  {len(buckets[-1])} tensors in shard {len(buckets)}", end="\r")
    print()
    weight_map = {}
    for i, bucket in enumerate(buckets):
        shard = f"micro-{i + 1:05d}-of-{len(buckets):05d}.safetensors"
        save_file(bucket, str(args.out / shard), metadata={"format": "pt"})
        for name in bucket:
            weight_map[name] = shard
    (args.out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(sizes)},
                    "weight_map": weight_map}, indent=1))

    derived, changed = derive(json.loads(json.dumps(config)), args.layer, args.experts)
    (args.out / "config.json").write_text(json.dumps(derived, indent=2))
    for extra in ("tokenizer_config.json", "generation_config.json",
                  "tokenizer.json", "tiktoken.model",
                  # The K3 tokenizer and processor are remote code. tokenizer_config
                  # names tokenization_kimi.TikTokenTokenizer (which imports
                  # encoding_k3), and sglang builds the model's multimodal processor
                  # from preprocessor_config even for a language_only run, so a slice
                  # without these files dies before the first request.
                  "tokenization_kimi.py", "encoding_k3.py",
                  "configuration_kimi_k3.py", "kimi_k3_processor.py",
                  "kimi_k3_vision_processing.py", "media_utils.py",
                  "preprocessor_config.json"):
        try:
            (args.out / extra).write_bytes(
                _get(RESOLVE.format(repo=args.repo, name=extra), cache / extra))
        except subprocess.CalledProcessError:
            print(f"  (no {extra} in the repo)")
    note = {"repo": args.repo, "layer": args.layer, "experts": args.experts,
            "tensors": len(names), "bytes": sum(sizes),
            "config_changed": {k: [str(a)[:60], str(b)[:60]]
                               for k, (a, b) in changed.items()}}
    (args.out / "MICRO_NOTE.json").write_text(json.dumps(note, indent=2))
    print(f"  wrote {len(buckets)} shard(s), {sum(sizes) / 2**30:.2f} GiB to {args.out}")
    for key, (was, now) in changed.items():
        print(f"  {key}: {str(was)[:44]} -> {str(now)[:44]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

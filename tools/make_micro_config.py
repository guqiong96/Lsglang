"""Build a few-layer K3 checkpoint out of a real one, without downloading it.

A Kimi-K3 layer's weights live in exactly one shard -- 5404 tensors in
``model-0000N-of-00094.safetensors`` -- so "load a few layers for real" is a
byte-selection problem, not a truncation problem. This tool reads the shard headers
over HTTP, Range-reads the tensors it needs, renumbers them for the model it is
building and writes them out next to a derived ``config.json``. The result is an
ordinary small checkpoint: sglang loads it on its normal path, and nothing in the
loader or the model knows it was cut out of something bigger.

What the derived config changes, and why each one is forced:

  * ``num_hidden_layers``               -- the model has as many layers as were
    sliced; without this the build allocates 93 and measures layers nobody filled.
  * the two ``linear_attn_config`` lists -- K3 numbers them from 1 (``is_kda_layer(i)``
    asks for ``i + 1``) and sglang picks each layer's attention class from them, so
    they have to say what the sliced layers ARE. They are read off the checkpoint's
    tensor names -- ``*_conv1d`` is KDA, ``kv_a_proj_with_mqa`` is MLA -- rather than
    off the config's own lists, because a slice whose config disagrees with its own
    weights dies in the loader: an MLA-named layer asks for ``qkv_conv1d``, which its
    checkpoint layer never had. At least one MLA layer is required: sglang builds a
    full-attention backend for a hybrid model whatever the layer count, and with no
    MLA layer the full KV pool is empty (triton_backend._value_widths ->
    memory_pool.get_v_head_dim -> IndexError).
  * ``first_k_dense_replace``           -- counts dense-MLP layers from the start, so
    it is the number of leading sliced layers whose names say ``mlp``; a dense layer
    after a sparse one cannot be expressed, and the tool says so rather than building
    a model that is not the slice.
  * ``num_experts``                     -- experts are independent, so 64 of them
    exercise the same code as 896 while costing 0.7 GiB instead of 10 GiB a layer.
    The router's two tensors carry the expert axis and are cut to match; the expert
    weights are named per expert and keep no such axis. Grouping must still divide
    evenly, which is checked rather than assumed.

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


def renamed(name: str, layers: list[int], prefix: str) -> str:
    """The slice's name for a checkpoint tensor: model layer i is checkpoint layer
    ``layers[i]``, so the numbers in the names are renumbered the way the derived
    config counts them.

    Doing it here is what keeps the model loader out of it. A slice whose tensors were
    still called ``layers.4.*`` would make sglang build 5 layers to hold 4, and the
    alternative -- renumbering during the load -- is a loader path that exists only to
    serve slices.
    """
    match = re.match(rf"({re.escape(prefix)}layers\.\d+)\.", name)
    if match is None:
        return name
    number = int(match.group(1).rsplit(".", 1)[1])
    if number not in layers:
        raise SystemExit(
            f"{name}: its checkpoint layer {number} is not in --layers {layers}, so "
            "it has no model layer to be renumbered into. Writing it out with its "
            "original number would make the model build more layers than were sliced.")
    return f"{prefix}layers.{layers.index(number)}." + name[match.end(1) + 1:]


def fit_expert_axis(name: str, tensor: torch.Tensor, checkpoint_experts: int,
                    experts: int) -> torch.Tensor:
    """Keep the first ``experts`` rows of a tensor whose leading axis is the
    checkpoint's expert count.

    Only the router tensors have that axis -- the expert weights are named per expert
    and carry no expert axis at all -- so this is what makes a 64-expert slice load
    into a model whose config says 64. Doing it in the builder rather than in the
    loader means the slice is a checkpoint that agrees with its own config, and an
    out-of-range expert id can never be reached by asking for a tensor.
    """
    if (
        tensor.ndim == 0
        or ".experts." in name
        or tensor.shape[0] != checkpoint_experts
        or checkpoint_experts == experts
    ):
        return tensor
    return tensor[:experts].contiguous()


def select(index: dict, layers: list[int], experts: int, prefix: str,
           with_embed: bool) -> list[str]:
    """The tensor names to copy: ``layers``' worth, ``experts`` of their experts, and
    the layer-free tensors that make a forward pass mean something."""
    root = f"{prefix.split('.')[0]}."       # the text weights all live under this
    chosen = []
    heads = [f"{prefix}layers.{layer}." for layer in layers]
    for name in index:
        head = next((h for h in heads if h in name), None)
        if head is not None:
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


def layer_kind(index: dict, layer: int, prefix: str) -> tuple[str, str]:
    """(attention, feed forward) this checkpoint layer actually stores, read off its
    tensor names rather than off the config.

    The whole point of deriving from names: the model class sglang builds for a layer
    is decided by is_kda_layer() reading the config's lists, and if the config says
    KDA for a layer whose weights are MLA the loader asks for a parameter that the
    checkpoint never wrote (KeyError on qkv_conv1d, and the reverse leaves a real
    layer with random weights). A slice whose config is read off its own weights
    cannot get that wrong, so no model file has to be taught anything.
    """
    head = f"{prefix}layers.{layer}."
    names = [n for n in index if n.startswith(head)]
    if not names:
        raise SystemExit(f"checkpoint layer {layer} has no tensors in this index")
    attn_names = [n for n in names if f"{head}self_attn." in n]
    if any("conv1d" in n for n in attn_names):
        attn = "kda"
    elif any("kv_a_proj_with_mqa" in n for n in attn_names):
        attn = "full"
    else:
        raise SystemExit(
            f"checkpoint layer {layer}: its self_attn tensors are neither the KDA "
            f"(*_conv1d) nor the MLA (kv_a_proj_with_mqa) family, so nothing here "
            "says which attention to configure for it")
    has_moe = any(f"{head}block_sparse_moe." in n for n in names)
    has_dense = any(f"{head}mlp." in n for n in names)
    if has_moe and has_dense:
        raise SystemExit(
            f"checkpoint layer {layer} carries both block_sparse_moe and mlp tensors; "
            "first_k_dense_replace cannot describe a layer that is both")
    return attn, ("moe" if has_moe else "dense")


def check_written(names: list[str], kda_layers: list[int],
                  full_attn_layers: list[int], num_layers: int, prefix: str) -> None:
    """Every written name must agree with the config the same run wrote.

    This is the one place that proves the slice needs no help at load time: sglang
    chooses a layer's attention class from the config lists, and its loader then asks
    that class for parameters by name. If the two disagree, the load dies on a missing
    parameter (a KDA-named layer asked to provide qkv_conv1d) or, worse, quietly leaves
    a real layer with random weights. Names are the ground truth here.
    """
    seen = set()
    for i in range(num_layers):
        head = f"{prefix}layers.{i}."
        attn = [n for n in names if f"{head}self_attn." in n]
        if not attn:
            raise SystemExit(
                f"model layer {i} was written no attention tensors, so the config's "
                f"claim about it cannot be checked")
        seen.add(i)
        if any("conv1d" in n for n in attn):
            found = "kda_layers"
        elif any("kv_a_proj_with_mqa" in n for n in attn):
            found = "full_attn_layers"
        else:
            raise SystemExit(
                f"model layer {i}: its written self_attn tensors are neither the KDA "
                "(*_conv1d) nor the MLA (kv_a_proj_with_mqa) family")
        says_kda, says_full = (i + 1) in kda_layers, (i + 1) in full_attn_layers
        if says_kda != (found == "kda_layers") or says_full != (
                found == "full_attn_layers"):
            raise SystemExit(
                f"model layer {i} holds {found} tensors but the config puts it in "
                f"kda_layers={says_kda} "
                f"full_attn_layers={says_full}: the loader would ask "
                "the wrong class for its parameters")
    extra = {int(n.split(f"{prefix}layers.")[1].split(".")[0])
             for n in names if f"{prefix}layers." in n} - seen
    if extra:
        raise SystemExit(
            f"names for model layers {sorted(extra)} were written for a model with "
            f"{num_layers} layers")


def derive(config: dict, layers: list[int], experts: int,
           kinds: dict[int, tuple[str, str]]) -> dict:
    """The config for exactly this slice. ``kinds[layer]`` is what each checkpoint
    layer's tensor names say it is, from layer_kind()."""
    text = config.get("text_config", config)
    groups = text.get("num_expert_groups", 1) or 1
    if experts % groups:
        raise SystemExit(
            f"--experts {experts} does not divide into the config's "
            f"{groups} expert groups; use a multiple of it")
    top_k = text.get("num_experts_per_token") or text.get("num_experts_per_tok") or 1
    if top_k > experts:
        raise SystemExit(f"--experts {experts} cannot serve top-k {top_k}")
    # The two lists are 1-based model-layer numbers and must stay complements: a layer
    # in neither, or in both, is an attention type that never gets built.
    kda_layers = [i + 1 for i, layer in enumerate(layers) if kinds[layer][0] == "kda"]
    full_attn_layers = [i + 1 for i, layer in enumerate(layers)
                        if kinds[layer][0] == "full"]
    la = text.setdefault("linear_attn_config", {})
    if not full_attn_layers:
        raise SystemExit(
            f"layers {layers} are all KDA: sglang still builds a full-attention "
            "backend for a hybrid model, and with no MLA layer the full KV pool is "
            "empty, so it fails reading it. Add an MLA checkpoint layer "
            "(this checkpoint's are 3, 7, 11, ...).")
    # first_k_dense_replace counts dense-MLP layers FROM THE START, so a sliced set
    # that is dense, sparse, dense cannot be described by it.
    dense = [kinds[layer][1] == "dense" for layer in layers]
    first_k_dense_replace = 0
    while first_k_dense_replace < len(dense) and dense[first_k_dense_replace]:
        first_k_dense_replace += 1
    if any(dense[first_k_dense_replace:]):
        raise SystemExit(
            f"layers {layers} put a dense-MLP layer after a sparse one, which "
            "first_k_dense_replace cannot express; reorder the slice")
    changed = {
        "num_hidden_layers": (text.get("num_hidden_layers"), len(layers)),
        "first_k_dense_replace": (
            text.get("first_k_dense_replace"), first_k_dense_replace),
        "num_experts": (text.get("num_experts"), experts),
        "linear_attn_config.kda_layers": (la.get("kda_layers"), kda_layers),
        "linear_attn_config.full_attn_layers": (
            la.get("full_attn_layers"), full_attn_layers),
    }
    text["num_hidden_layers"] = len(layers)
    text["first_k_dense_replace"] = first_k_dense_replace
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
    ap.add_argument("--layers", type=lambda s: [int(x) for x in s.split(",") if x],
                    default=[1],
                    help="layer NUMBERS IN THE CHECKPOINT to keep real, in the order "
                         "they become model layers 0,1,... (e.g. 1,2,3,4)")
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

    names = select(index, args.layers, args.experts, args.prefix,
                   not args.skip_embed)
    if not args.layers:
        raise SystemExit("--layers needs at least one checkpoint layer number")
    if len(set(args.layers)) != len(args.layers):
        raise SystemExit(
            f"--layers {args.layers} repeats a layer: a checkpoint layer becomes "
            "the model layer at its position in that list, so a repeated number "
            "would fill only one model layer and leave the other random")
    kinds = {layer: layer_kind(index, layer, args.prefix) for layer in args.layers}
    by_shard = collections.Counter(index[n] for n in names)
    experts_kept = len({EXPERT_RE.search(n).group(1) for n in names
                        if EXPERT_RE.search(n)})
    print(f"  {len(names)} tensors from {len(args.layers)} checkpoint layer(s) "
          f"{args.layers}: {by_shard.most_common(4)}")
    print("  read off the tensor names, so the config below is not a guess:")
    for i, layer in enumerate(args.layers):
        attn, ffn = kinds[layer]
        print(f"    checkpoint layer {layer} -> model layer {i}: {attn} attention, "
              f"{ffn} feed forward")
    print(f"  {experts_kept} experts per layer, "
          f"embeddings {'skipped' if args.skip_embed else 'included'}")
    if args.dry_run:
        _, changes = derive(json.loads(json.dumps(config)), args.layers,
                            args.experts, kinds)
        for key, (was, now) in changes.items():
            print(f"  {key}: {str(was)[:40]} -> {str(now)[:40]}")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    buckets: list[dict[str, torch.Tensor]] = [{}]
    sizes = [0]
    checkpoint_experts = (config.get("text_config") or config).get("num_experts")
    trimmed: list[str] = []
    for name in names:
        tensor = _tensor(name, index[name], args.repo, cache)
        out = renamed(name, args.layers, args.prefix)
        fitted = fit_expert_axis(out, tensor, checkpoint_experts, args.experts)
        if fitted is not tensor:
            trimmed.append(out)
        tensor = fitted
        if sizes[-1] + tensor.numel() * tensor.element_size() > MAX_SHARD_BYTES:
            buckets.append({})
            sizes.append(0)
        buckets[-1][out] = tensor
        sizes[-1] += tensor.numel() * tensor.element_size()
        if len(buckets[-1]) % 200 == 0:
            # flushed: without this the whole read is silent when the output is a log
            # file, and "is it stuck or just slow" is unanswerable at 4am.
            print(f"  {len(buckets[-1])} tensors in shard {len(buckets)}",
                  end="\r", flush=True)
    print()
    if trimmed:
        print(f"  {len(trimmed)} tensors whose leading axis was the checkpoint's "
              f"{checkpoint_experts} experts were cut to {args.experts}:")
        for name in sorted(trimmed)[:8]:
            print(f"    {name}")
    weight_map = {}
    for i, bucket in enumerate(buckets):
        shard = f"micro-{i + 1:05d}-of-{len(buckets):05d}.safetensors"
        save_file(bucket, str(args.out / shard), metadata={"format": "pt"})
        for name in bucket:
            weight_map[name] = shard
    (args.out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(sizes)},
                    "weight_map": weight_map}, indent=1))

    derived, changed = derive(json.loads(json.dumps(config)), args.layers,
                              args.experts, kinds)
    (args.out / "config.json").write_text(json.dumps(derived, indent=2))
    text = derived.get("text_config") or derived
    check_written(list(weight_map), text["linear_attn_config"]["kda_layers"],
                  text["linear_attn_config"]["full_attn_layers"], len(args.layers),
                  args.prefix)
    print("  written names agree with the config layer by layer: nothing in the "
          "loader or the model has to know this directory was cut out of a bigger one")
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
    note = {"repo": args.repo, "layers": args.layers,
            "kinds": {str(layer): list(kinds[layer]) for layer in args.layers},
            "experts": args.experts,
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

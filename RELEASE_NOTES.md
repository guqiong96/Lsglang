# lsglang 1.8.7 (from 1.8.6)

Needs lk_moe 2.9.5 -- the two ship as a pair.

```
pip install lsglang==1.8.7
```

Follows upstream sglang main at 65c616dda8, 2026-12-18.

A MoE layer used to ask its architecture whether an expert holds one matrix or two, so a checkpoint
whose experts hold one -- Nemotron Shortcut, and anything else built that way -- was read as if it
held two and answered from the bytes of the neighbouring expert. The layer's own argument decides
that now, and such an expert that squares a softly clamped value gets the clamp it names.

GPT-OSS and MiniMax M3 carry their expert function in a slope and a scale rather than in the
activation's name; the slope never reached the expert and neither did the +1, so those experts
computed silu(gate) * up. Experts that cap silu's result -- Step3.5, Step5, Bailing-MoE-V3 -- had
that cap applied to silu's input, so a prompt that never reaches the cap answers the same and one
that reaches it answers differently.

The first load of KV back from host memory in a process now pays for its copy kernel on an idle tick
instead of inside the request that triggers it. Asking a hybrid cache whose anchor is a logical pool
for that kernel used to end the scheduler at startup; the anchor now says it has none.

The DeepSeek-V4.1 draft model used to read the whole target checkpoint and keep only the draft
weights; it now reads the three shards that hold them, 7.4 GiB instead of 475.

Filling an expert slot used to stage the expert through pinned scratch and wait for a free slab, a
wait that could hold the fill a whole step. The launch scripts here now set LK_POOL_NO_STAGE=1, which
fills the slot straight from the host pages. The library's own default is still the waiting path, so
a launch that writes its own command line sets that variable to get the fill without the wait.

And the scratch DeepSeek-V4.1's index scoring and Qwen4's position-embedding convolution take during
a step is counted in the memory a step keeps, which is where a long prompt ran out of memory; a 250K
prompt has not been re-run end to end since that change.

# lsglang 1.8.6 (from 1.8.5)

Needs lk_moe 2.9.4 -- the two ship as a pair.

```
pip install lsglang==1.8.6
```

Follows upstream sglang main at 79da21d7a6, 2026-12-15.

A long prefill needs less memory while it runs. A prompt long enough to run in pieces writes each
piece into the rows it owns, so the card holds one forward's width once instead of twice, and on a
DeepSeek-V4 checkpoint the scratch that scoring the index over a long context needs is bounded by a
byte budget rather than by the context length. Prompts that ran before answer the same.

# lsglang 1.8.5 (from 1.8.4)

Needs lk_moe 2.9.4 -- the two ship as a pair.

```
pip install lsglang==1.8.5
```

An answer that depended on what else had been cached no longer does. On a checkpoint where some
layers attend over a short window, a long prompt whose front was already cached, or two prompts
prefilled in one step, could come back as repeated nonsense with nothing logged: the window half
of the cache had recorded those tokens under rows belonging to whatever was written first. Prompts
that run in a single piece, and checkpoints without a sliding-window layer, are unchanged.

`launch/` adds five recipes: Qwen4-35B-A3B in NVFP4 on 2x 3090, on 2x 5060 Ti, and on the 5060 Ti
with its PLE table on NVMe, plus DFlash2 recipes for Qwen3.8 and Qwen4-35B on 2x 5060 Ti. The
DFlash2 pair listens on 8072 so it can run beside the others.

# lsglang 1.8.4 (from 1.8.3)

Needs lk_moe 2.9.4 -- the two ship as a pair.

```
pip install lsglang==1.8.4
```

Two answers that depended on who else was in the forward no longer do. On the GPU-prefill path
(`LK_GPU_PREFILL_SUB_M`), a prompt long enough to run in pieces roped the rows of the pieces in
front of it -- wrong positions on a multimodal checkpoint, and a neighbour's rows when a second
request shared the forward -- and where your prompt got cut came from whichever request happened
to run in front. A request that runs alone is cut where it was cut before.

An fp8 KV cache or fp8 block-quantized experts used to fail at the first forward on a GPU before
SM89 -- a 3090, an A100 -- because the kernels named a type Triton cannot compile there. They
carry the bytes and read them back inside the kernel now. Checked byte for byte against the
reference here; no end-to-end 3090 number yet.

`launch/` has the qwen38 5060 Ti recipe with its PLE table on nvme. The README links the Qwen4
recipe for 2x 3090.

# lsglang 1.8.3 (from 1.8.1)

Needs lk_moe 2.9.3 -- the two ship as a pair.

```
pip install lsglang==1.8.3
```

Adds model support for Qwen4-35B-A3B-FP8; run scripts are in the README. They are untuned
first drafts -- retune their memory knobs for the VRAM they run on.

# lsglang 1.8.1 (from 1.8.0)

Needs lk_moe 2.9.3 -- the two ship as a pair.

```
pip install lsglang==1.8.1
```

Serves Gemma-4-26B-A4B-NVFP4 on 2x 5060 Ti (TP2, 80-82 tok/s decode, no draft tensors in
the checkpoint) and Kimi-K3's routed experts, including a checkpoint that stores them
paired-4:8.

Fixed: Gemma-4's experts compute the `gelu_pytorch_tanh` the checkpoint names instead of
silu; a cross-rank autotune disagreement no longer aborts boot; decode with
`LK_POOL_SLOTS=0` was wrong (Issue: #41); a 32-element nvfp4 expert scale and dspark's wkv
weight scales were read at the wrong granularity; the 0731 recipe no longer sizes every
forward above what the model builds.

# lsglang 1.8.0 (from 1.7.8)

Needs lk_moe 2.9.2 -- the two ship as a pair.

```
pip install lsglang==1.8.0
```

## The same prompt, the same answer

Editing the end of a prompt no longer moves the rows before it. QSA's decode top-k breaks
ties by block index by default, so a decode step reads the same blocks on every run;
prefill's half of the same thing is opt-in (`SGLANG_QSA_DETERMINISTIC_TOPK=1`) because there
the sort is the whole long-prefill gap -- cold 32K / 128K / 250K requests take 14.6 / 58.4 /
118.3 s without it and 15.2 / 67.9 / 151.8 s with it (about +2.4 s per 32768-token chunk at
128K of context, +4.2 s at 250K). A decode row that shares its step with another request
still moves, and the four variables that settle it are `LK_POOL_ROW_CONTRACT=1 LK_POOL_LANE_JOIN=1
LK_POOL_PUBLISH_AGE=1 LK_POOL_DET_SPLIT=1` with the expert cache on -- with them, one
32000-token greedy request is bit-identical run alone and run beside a neighbour. It
costs about a third of decode (57.8 against 80-83 tok/s on 2x 5060 Ti, 74.7 against
104.4-105.4 on 2x 3090, accept length unchanged), so no `launch/` recipe ships them.

Still moves, for three different reasons:

* `sglang_serve_qwen38_tp2_5060ti.sh`, `sglang_serve_qwen38_mtp_tp2_5060ti.sh` -- only
  `LK_GPU_PREFILL_ENGINE=flashinfer`; `=cutlass` is measured to settle both.
* `sglang_serve_qwen36_mtp_tp2_5060ti.sh` -- the engine line too, plus its 11 cached
  Mamba states: an 800-token prompt disagrees with itself on 243 of 800 rows with the
  experts on the CPU, where the prefill engine is not in the run at all.
* `sglang_serve_0731_dspark_tp2_5060ti.sh` -- already on `cutlass` and still moves from
  row 2052 on, whatever the prefill, speculative and logprob settings. Quality is fine
  (nll 0.010-0.040, perplexity 7.12, `Paris`).

And one measurement with no explanation yet: with those variables on, the 3090 stalled for
5 s or more in 80 of every 1000 decode steps (p99 29 s, worst 44 s) against 22 of 1000
with them off; the 5060 Ti showed none in 62 steps either way.

## New base

Upstream `54d68123dc` (2026-11-19): 3,915 upstream commits since 1.7.8, so this build
carries everything upstream added in that range. Two of the new paths are held to what
1.7.8 already did rather than to what upstream does: DeepSeek-V4.1's 20480-wide prenorm
tile takes the largest divisible block instead of being refused at load time, and the
decoder tail's row-bucket graphs stay eager while the expert-cache hybrid is on.

## Bug fixes

- **A partly host-cached prefix no longer takes the scheduler down.** With
  `--enable-hierarchical-cache`, a request whose cached prefix had been written to host
  memory while part of it was still on the GPU was refused outright, and the refusal ended
  the scheduler process. 1.7.8 reported this gone; a case it left open is closed here.

## Knobs

- The super-chunk diagnostics are renamed `LK_SC_*` to `LK_SUPER_CHUNK_*`, with no alias, so
  a script that set the old names needs updating. `LK_SUPER_CHUNK_DEBUG=false` means off
  now; it used to mean on.

# lsglang 1.7.8 (from 1.7.7)

Needs lk_moe 2.9.0 -- the two ship as a pair, and everything below is what
1.7.8 together with 2.9.0 does.

```
pip install lsglang==1.7.8
```

## The draft model now uses the expert cache

A speculative draft used to be kept out of the expert cache: its layer was pinned
resident. On the Qwen3.8 MTP recipe the draft loaded 1.96 GB per rank, and 0.74 GB of
that was its 512 experts sitting in private VRAM and contributing nothing to the hit
rate. A draft now registers in the same cache as the real layers: its experts are
cached, filled and evicted exactly like a real layer's, and instead of a private
0.74 GB it takes one layer's worth of slots inside the region the real layers already
book -- the same cache cost as one more ordinary layer.

Booted both ways on one machine, same recipe: the draft's weight load went from
1.96 GB to 1.22 GB per rank, the shared cache grew by that one layer's slots
(4.26 -> 4.35 GiB, 48 pool layers becoming 49), the KV pool kept the same 524,288
tokens, and the VRAM left at the end of boot went from 2.20 GB to 2.86 GB per rank.
That margin is what long prompts were dying on.

## BF16 drafts cost no extra VRAM

16-bit experts take the expert cache like every other weight type now, so a draft
whose experts are plain BF16 lives in the shared cache instead of asking for memory
on the side. Before, 16-bit experts could not be pooled at all, so a BF16 draft cost
its own expert weights in VRAM on top of everything the real layers use.

## Bug fixes

- **A partly host-cached prefix no longer aborts the request.** With
  `--enable-hierarchical-cache`, a long request whose prefix had been backed up to
  host memory while some of its nodes stayed on the GPU was promised back in full but
  could only be loaded back in part. The mismatch refused the request and took the
  scheduler process down with it. Measured on the DeepSeek-V4.1 recipe: 105,216 tokens
  promised against 101,632 the load-back could commit, a gap of 3,584. The promise now
  counts only the host copies that actually need a transfer back, so the request is
  admitted and served.
- **Starting a draft model no longer reports a spurious device fault.** With MTP
  speculative decoding, the startup warmup ran the accepted-token path with zero
  accepted tokens, which read one column before the index table -- a page that
  page-aligned allocations leave unmapped, so the fault (`NVRM Xid 31`) was blamed on
  whichever kernel launched next. Real requests always accept at least one token and
  were never affected.

## Knobs

- Three knobs are retired and are not read any more: `LK_POOL_LAYERS` (pool membership
  is global -- `LK_POOL_SLOTS`), `LK_POOL_STAGE` (the fill path is `LK_POOL_NO_STAGE`
  alone) and `LK_GPU_PREFILL_SM120_W4A4` (use `LK_GPU_PREFILL_QUANT=w4a4`). Setting
  them has no effect and prints nothing.
- `LK_GPU_PREFILL_QUANT` no longer picks a different precision for you: a (GPU, engine,
  precision) combination the legality table does not carry aborts startup with the
  combination in the message, where it used to warn and run something else.

# lsglang 1.7.7 (from 1.7.6)

Needs lk_moe 2.8.5.

```
pip install lsglang==1.7.7
```

## Correctness fixes

- **Mixed-GPU tensor-parallel groups no longer hang.** A machine that mixes GPU
  generations (e.g. RTX 3090 with RTX 5000/6000-class) used to decide which
  communication graphs to capture by reading the GPU generation card by card. One
  disagreeing card made the cards capture different graphs, which showed up either as
  a hang at startup or as a decode that silently stops with the GPUs busy. Every
  decision that changes the communication pattern is now taken once for the whole
  group, at startup; the answer every card can execute wins. Uniform-GPU machines get
  their own local answer and are unaffected.
- **Speculative decode no longer stalls mid-request.** Two draft-model code paths
  loaded their device code the first time a decode step touched them, so whichever
  request hit them first stalled in the middle of its decode. Both paths are now
  loaded at startup -- the eager draft path at init, the QSA draft-graph metadata at
  the end of graph capture -- before any request is served.

## Logprobs

- Every launch recipe now sets `SGLANG_LOGPROB_CHUNK_SIZE` to a value the card fits
  (the default of 2048 does not fit a 24 GB card, and a logprobs request could
  exhaust memory while computing it).

## Memory diagnostics

- The idle pool-leak check warns instead of exiting by default: if a KV pool's
  token ledger drifts, the server logs the numbers and keeps serving. Set
  `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=1` to restore fail-fast (a check
  that exits also kills a server that was still perfectly usable).
- Setting `SGLANG_DEBUG_POOL_LEDGER=1` logs every change to the KV cache's
  evictable/protected counters together with the transition that caused it. Off by
  default, and verbose -- use it when the leak warning appears.

# lsglang 1.7.6 (from 1.7.5)

Needs lk_moe 2.8.5.

```
pip install lsglang==1.7.6
```

## Correctness fixes

- **Banded auxiliary captures now tile the column they were built for.** A band that
  skipped rows left allocator bytes in the draft model's input, and one that overlapped
  rewrote rows that were already correct; both are refused instead of silently handing
  the model wrong hidden states.
- **DeepSeek-V4.1 with DSPARK and bounded replay no longer crashes on long requests.**
  Those recipes built a capture packer sized for CAP rows and then refused to write the
  replay tail, so the first request large enough to enter the super-chunk inner loop died
  with "DSPARK capture lost its super-chunk plan mid-forward"; short requests never got
  there and boot was fine. The layer loop and the collector now read the same tail
  predicate.

## QSA K/V host offload (Qwen3.8)

`--enable-qsa-kv-offload` keeps the full-attention K/V of the QSA layers in pinned host
memory and holds only the blocks the indexer selects on the card, in a per-request hot
cache. On 2x RTX 3090 the KV pool drops from 19.6 GB to 16.2 GB per card at the same
262,144 tokens, and the logical pool can grow to 524,288. Weights, indexer and prefix
reuse are untouched, and the packed K/V is bit-identical to the fully device-resident
path (checked against the pool gather).

```
--enable-qsa-kv-offload
--qsa-kv-offload-host-size 8        # GB per rank
--qsa-kv-offload-hot-blocks 2048    # draft tokens x 512 with MTP, otherwise 1024
```

It cannot be combined with `--enable-hierarchical-cache`, and it does not offload the
Mamba state, so a hybrid model's prefix reuse is still bounded by the Mamba pool.

## Recipes

- **Every recipe pins the tree core to Python** (`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`).
  The Rust tree core is compiled from source on demand whenever a checkout and cargo are
  present, which silently changed the backend between machines and between days for the
  same version.
- **Hybrid linear-attention recipes enable the hierarchical cache** (Qwen3.8, Qwen3.6,
  GLM-5.3, ratio 4). A radix hit there needs a donated Mamba state; the 11-slot device
  pool cannot hold one per long context, and the host tier keeps those states
  recoverable instead of silently recomputing the whole prefix.
- **Qwen3.6's MTP recipes declare the KV dtype explicitly** (`--kv-cache-dtype fp8_e4m3`
  with `--speculative-draft-kv-cache-dtype fp8_e4m3`) so the draft pool matches the
  target's fp8 cache; the hierarchical cache refuses to boot otherwise.
- **DeepSeek-V4.1 recipes enable the same hierarchical cache** (ratio 4). Mind the host
  budget: one TP rank already takes about 338 GB for the CPU expert pool, so the tier
  fits only when the machine is not also running another engine.
- New: `SGLANG_DEBUG_MAMBA_CHECKPOINT=1` logs what a finished request donates to the
  radix cache and what each match reuses. Off by default.

## Measured quality

Same gate, same frozen corpus, 2x RTX 3090: Qwen3.6 MTP 8.105 (8.108 with the
hierarchical cache), 0731 DSpark 6.983, GLM-5.3 6.503, all `GATE PASSED`.

# lsglang 1.7.5 (from 1.7.4)

Needs lk_moe 2.8.5.

```
pip install lsglang==1.7.5
```

The deep_gemm build with the SM120 kernels is not a package dependency: PyPI refuses
requirements that point at a URL, so installing this package cannot pull it for you.
Install it once by hand (Python 3.12, linux x86_64) — skip this if it already works:

```
pip install https://github.com/guqiong96/Lsglang/releases/download/lsglang-v1.7.4/deep_gemm-2.8.0+local-cp312-cp312-linux_x86_64.whl
```

On an environment that still has `sgl-deep-gemm` from an older release, remove it
first — both provide the `deep_gemm` module:

```
pip uninstall -y sgl-deep-gemm
```

## FP4 x FP4 prefill on SM120

The 2x RTX 5060 Ti recipes now run prefill with 4-bit activations against 4-bit weights:
packed codes and scale factors go straight to the card's block-scaled GEMM instead of
being dequantized to bf16 first. It is one knob, resolved per checkpoint:

```
LK_GPU_PREFILL_QUANT=w4a4     # auto | w4a4 | w4a8 | w4a16 | w8a8
```

Only an engine that carries the W4A4 arm can serve that request;
`LK_GPU_PREFILL_ENGINE` picks the engine (`cutlass` by default):

| engine | `w4a4` on SM120 | checkpoints |
|--------|-----------------|-------------|
| `cutlass` | yes | NVFP4 and MXFP4 — the new arm in this release |
| `triton` | — | never had it |
| `flashinfer` | yes | NVFP4 only |

`auto` is the default and keeps each checkpoint on a mode it can run. A mode the engine
does not implement for these weights degrades to the safe one and says so at boot, so an
older `lk_moe` or an older card costs you speed, not the boot. The boot line reports the
mode that is actually live; no W4A4 line means the recipe asked for it and did not get
it.

## Thinking conversations keep their cache

Two prefix-cache faults, both only visible inside a real conversation:

* A thinking conversation stopped extending its cache at the first assistant turn -- the
  cached length froze while the prompt kept growing, so the hit rate slid as the chat got
  longer (#36). Reasoning the client sends back is now replayed as the turn that produced
  it: over four turns on DeepSeek-V4-Flash-0731, 0, 0, 0 cached tokens became 256, 512,
  512, with non-thinking conversations unchanged. The V4.1 format renders the same turn
  the same way and carries the same fix, covered by the same tests.
* A conversation that started with a partial hit on another conversation's prefix
  contributed nothing of its own, so the cache never grew for it, however many turns it
  ran (#37).

Both are covered by CPU tests, each with a case that must not match; the thinking fix is
additionally measured on hardware, the #37 one is not yet measured with two live
conversations on this build.

## 2x RTX 5060 Ti serves the 0731 checkpoint

The recipe boots and serves: 262,144 tokens of KV, **792 t/s** prefill at 32K and
**862 t/s** at 128K, **56-69 t/s** decode sampled from live OpenWebUI turns at
3.5K-11.3K context. A 256K prompt still does not fit two 16 GB cards, so treat 128K as
the ceiling there and use a 3090 recipe for 256K.

## Long-prompt memory

Scoring memory for a long prompt used to be counted when the plan was made and taken
later; it is now held from the start, so a long prefill no longer dies on memory its own
plan had already counted. What a long prompt costs is unchanged.

# lsglang 1.7.4 (from 1.7.3)

Needs lk_moe 2.8.4.

```
pip install lsglang==1.7.4
```

The deep_gemm build with the SM120 kernels comes with the package (Python 3.12,
linux x86_64), and can also be installed by hand:

```
pip install https://github.com/guqiong96/Lsglang/releases/download/lsglang-v1.7.4/deep_gemm-2.8.0+local-cp312-cp312-linux_x86_64.whl
```

On an environment that still has `sgl-deep-gemm` from an older release, remove it
first — both provide the `deep_gemm` module:

```
pip uninstall -y sgl-deep-gemm
```

## Faster decode on SM120

DeepSeek-V4.1 decode now runs the card's own FP8 paths end to end — the dense
GEMMs, the wo_a absorb and the sparse indexer — instead of portable fallbacks.
The published 32x32 block-scale checkpoints are used as they are, and keeping
wo_a in FP8 leaves room for a 256K context on 16 GB cards.

## Prefix cache works with the default SWA replay

Long conversations reuse their prefix again instead of re-prefilling it. Reuse is
only enabled where the model can restore its state; where it cannot, the previous
behaviour is kept, so answers stay correct. Thanks to @Orange4483 (PR #33) for the
report and the first fix.

## 2x RTX 5060 Ti recipe

New: `launch/sglang_serve_dsv41_tp2_5060ti.sh` — DeepSeek-V4.1 on the 5060 Ti pair
with 256K context.

## Notes

- Retaining the SWA window behind the replay boundary is back-ported from
  sgl-project/sglang#46008, still open upstream.
- `SGLANG_SWA_REPLAY_REBUILD_WINDOW` is a debug switch, off by default.
- Perplexity 5.49 here against 5.19 in the 1.7.3 note: those were different builds,
  not a regression from these changes.

# lsglang 1.7.3 (from 1.7.2)

Needs lk_moe 2.8.3.

Measured on DeepSeek-V4.1-Flash-1017: 2x RTX 3090 24 GB (TP2), 2x AMD EPYC 7642
(96 cores / 192 threads, AVX2 only -- Zen 2 has no AVX-512), 1 TB DDR4,
8 NUMA nodes, CUDA 13.0 / torch 2.14.1 / driver 610.57.04.

## Long context works

| context | prefill | throughput |
|---|---|---|
| 32K | 22.0 s | 1499 tok/s |
| 64K | 44.9 s | 1461 tok/s |
| 128K | 90.3 s | 1454 tok/s |
| **256K** | **228 s** | **1109 tok/s** |

256K (253,565 tokens) peaks at 24.1 GB per card on a 24 GB 3090. Decode:
45-53 tok/s at 4K with DSPARK, 41 tok/s measured at 2-4K on a real request.

## Correctness

- **Per-token scores (prompt logprobs) were wrong on long prompts**; correct
  now: PPL 38,593 -> 5.24, NLL 5.43 -> 0.039 at 440 rows. Same recipe.
- **The first cache-hit request after a restart** no longer stalls for minutes:
  593 s -> 1.6-2.6 s (reported on 4090 + RTX PRO 5000, TP2, DSPARK, HiCache).
  Thanks to @Orange4483 (PR #32).
- Quality gate on 2x3090 / DeepSeek-V4.1: PPL 5.19, NLL 0.04/0.04/0.02/0.01.

## Recipes

- **DeepSeek-V4.1 + DSPARK** (`launch/sglang_serve_dsv41_tp2_3090_dspark.sh`):
  45-53 tok/s at 4K against 26-28 plain, with 4.65 GB left per card.
- **Triton prefill variants** (`*_triton.sh`): same recipe, higher quality
  (PPL 5.02 against 5.19) at ~30% lower prefill throughput. Use it to check
  whether a quality question is a kernel or a recipe problem.
- **`--max-prefill-tokens` is gone** from the dsv4.1 recipes. It caps one batch
  while `LK_GPU_PREFILL_SUB_M` only splits inside a batch, so a `SUB_M` larger
  than the cap does nothing: raise the cap only when you raise `SUB_M`, and
  never past it. Dropping it lets a 32K prompt run as two batches instead of
  three, which is faster.

## Build

`docs/integration.md` is gone: the integration surface follows the model, pool
and scheduler code, so a single guide aged into a liability. Use the recipes
under `launch/`.

#!/usr/bin/env bash

# The CLI lives in the project environment: a tool/harness launch has no conda
# activation, and relying on the caller's PATH fails as
# "sglang: command not found" before the first token (2026-11-06, official gate).
LOG="${LOG:-/tmp/opencode/serve_logs/sglang_serve_qwen38_mtp_tp2_5060ti.log}"
mkdir -p /tmp/opencode/serve_logs
echo "===== $(date "+%F %T") launch pid=$$ =====" >> "$LOG"
if [ -t 1 ]; then
    # interactive terminal: console and log both live (closing the
    # terminal is a deliberate stop)
    exec > >(tee -a "$LOG") 2>&1
else
    # detached/tool launch: plain file append, no coprocess that a
    # session teardown could kill (EPIPE would take the engine down)
    exec >> "$LOG" 2>&1
fi
# Qwen3.8-Flash-Next-NVFP4 · 2× RTX 5060 Ti (SM120), TP2, MTP speculative decode (NEXTN).
#
# SGLANG_LOGPROB_CHUNK_SIZE=256 exists because the default does not fit this card.
# Input-logprob requests (the quality gate computes NLL/PPL) cut at
# min(chunk_size, chunked_prefill_size) = 1024 rows, and one row is the whole vocab
# in fp32: 1024 * 248320 * 4 = 970 MiB for a single `logits.float()`. Measured
# 2026-11-15: that is exactly the allocation that killed the server at
# --mem-fraction-static 0.82 (OOM with 544 MiB free), so the gate could not run at
# all. 256 rows is 242 MiB and the numbers are unchanged -- it is a staging size.
#
# LK_GPU_PREFILL_ENGINE=cutlass: the flashinfer SM12x tier combines its top-k rows
# with an unguarded fp32 atomic_add in its second GEMM, so the last bits follow the
# order the expert tiles arrive in -- the same prompt on the same idle server is not
# byte-reproducible (top_k 10 moved 33 of 1024 rows across two identical launches;
# top_k 1, which has no combine and therefore no atomic, was byte-identical and
# launch-order independent: ledger S227/S230). cutlass combines in a fixed order,
# and on it this recipe's gate (32000 prompt / 1024 generated, temperature 0, CUDA
# graphs on) is bit-identical run alone and run beside a neighbour: nine executions
# over seven boots (S232/S233/S236/S237/S238/S239). This undoes the cutlass part of
# 5d3985b429, which reverted 0a8db3de9f for routing around a bug instead of fixing
# it. The bugs behind the other three reverted knobs now have root fixes: the two
# expert halves can sum in a fixed order and join in fp64 with one rounding
# (that compensation is off by default), the mailbox row loop reads
# each row's own bytes whatever the batch width (lk_moe), and the trtllm sparse
# kernel's KV split stops depending on how many rows shared the step
# (SGLANG_QSA_TRTLLM_MIN_ROWS, default 12).
#
# Do not put a comment line inside the env chain below: a line ending in `\` joins
# with the next before comments are parsed, so a `#` there ENDS the command and
# sglang starts without every assignment above it -- it then lands on a 3090 by
# default device order and OOMs during weight load (hit twice, 2026-11-28).

CUDA_DEVICE_ORDER=PCI_BUS_ID \
GLIBC_TUNABLES=glibc.malloc.thp_enabled=0 \
GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo \
CUDA_VISIBLE_DEVICES=1,2 \
SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0 \
SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
LK_MOE_HYBRID_ENABLED=1 \
LK_THREADS=48 \
OMP_NUM_THREADS=1 \
LK_THREAD_BINDING=NUMA_NODE \
LK_GPU_PREFILL_MIN_TOKENS=1024 \
LK_GPU_PREFILL_ENGINE=cutlass \
LK_GPU_PREFILL_QUANT=w4a4 \
LK_GPU_PREFILL_SUB_M=32768 \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_NUMA_INTERLEAVE=1 \
LK_POWER_SAVING=1 \
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_GPU_RESIDENT_MOE_LAYERS_SPEC="" \
LK_POOL_NO_STAGE=1 \
LK_POOL_SLOTS=16 \
FLASHINFER_DISABLE_VERSION_CHECK=1 \
SGLANG_LOGPROB_CHUNK_SIZE=256 \
sglang serve --sleep-on-idle \
  --model ~/Models/Qwen3.8-Flash-Next-NVFP4-W4A16-ATTN-FP8-MTP-NVFP4 \
  --served-model-name Qwen3.8-Flash-Next-NVFP4 \
  --host 0.0.0.0 \
  --port 8070 \
  --admin-api-key lkmoe-admin \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --max-running-requests 2 \
  --disable-shared-experts-fusion \
  --ple-offload-embedding \
  --ple-offload-backend pinned \
  --chunked-prefill-size 1024 \
  --max-total-tokens 524288 \
  --enable-hierarchical-cache \
  --hicache-ratio 4 \
  --mem-fraction-static 0.82 \
  --warmups prefill_shapes \
  --mm-feature-transport=cpu \
  --mm-attention-backend flashinfer_cudnn \
  --image-processor-backend pil \
  --mm-process-config '{"image":{"max_pixels":3686400,"min_pixels":200704}}' \
  --mamba-radix-cache-strategy extra_buffer_lazy \
  --mamba-max-states-per-path 2 \
  --mamba-track-interval 256 \
  --max-mamba-cache-size 11 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --default-chat-template-kwargs '{"thinking":true,"reasoning_effort":"medium"}'

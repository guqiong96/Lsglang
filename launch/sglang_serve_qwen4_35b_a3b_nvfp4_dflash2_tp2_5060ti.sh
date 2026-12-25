#!/usr/bin/env bash

# The CLI lives in the project environment: a harness launch has no conda activation,
# so relying on the caller's PATH fails as "sglang: command not found".
LOG="${LOG:-/tmp/opencode/serve_logs/sglang_serve_qwen4_35b_a3b_nvfp4_dflash2_tp2_5060ti.log}"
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
# Qwen4-35B-A3B-NVFP4 · 2× RTX 5060 Ti (SM120), TP2, DFlash2 speculative decode (DFLASH).
# The FP8 n-gram PLE table (19 GiB) stays in host RAM, so the VRAM is the experts'.

# SGLANG_LOGPROB_CHUNK_SIZE=256: an input-logprob row is the whole vocab in fp32, so
# the default 1024-row chunk is a 970 MiB allocation that OOMed this card at 0.82.

# LK_GPU_PREFILL_ENGINE=cutlass: the flashinfer SM12x tier combines top-k rows with an
# unguarded fp32 atomic, so its last bits follow tile arrival order; cutlass does not.

# Do not put a comment line inside the env chain below: a line ending in `\\` joins
# with the next before comments are parsed, so a `#` there ENDS the command.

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
LK_GPU_RESIDENT_MOE_LAYERS_SPEC="0" \
LK_POOL_NO_STAGE=1 \
LK_POOL_SLOTS=56 \
FLASHINFER_DISABLE_VERSION_CHECK=1 \
SGLANG_LOGPROB_CHUNK_SIZE=256 \
sglang serve --sleep-on-idle \
  --model /home/guqiong/Models/Qwen4-35B-A3B-NVFP4 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 \
  --port 8070 \
  --admin-api-key lkmoe-admin \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --max-running-requests 2 \
  --disable-shared-experts-fusion \
  --ple-offload-embedding \
  --ple-offload-backend pinned \
  --chunked-prefill-size 4096 \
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
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /home/guqiong/Models/Qwen4-35B-A3B-Dflash2 \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --default-chat-template-kwargs '{"thinking":true,"reasoning_effort":"medium"}'

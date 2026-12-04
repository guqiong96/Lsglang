#!/usr/bin/env bash

# The CLI lives in the project environment: a tool/harness launch has no conda
# activation, and relying on the caller's PATH fails as
# "sglang: command not found" before the first token (2026-11-06, official gate).
LOG="${LOG:-/tmp/opencode/serve_logs/sglang_serve_gemma4_tp2_5060ti.log}"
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
# Gemma-4-26B-A4B-NVFP4 · 2× RTX 5060 Ti (SM120), TP2, plain decode (no
# speculation), resident 0-1 + pool. 30 layers x 128 experts, top_k 8, moe_inter 704.

# Same resource numbers as sglang_serve_qwen36_mtp_tp2_5060ti.sh; three of its flags are
# not available to this checkpoint.

# No speculative flags: the checkpoint carries no mtp/nextn tensors, and NEXTN with
# draft = target builds a second copy of the model in this process.

# LK_GPU_PREFILL_ENGINE=cutlass: the flashinfer SM12x tier wants the per-rank intermediate
# divisible by 64, and 704 / TP2 = 352 is not, so its probe raises at layer 2.

# No --mamba-* flags: on a non-mamba architecture that option is a hard error at startup.

# The experts' activation is gelu_pytorch_tanh, which arrives as lk_moe's gelu_tanh type;
# an lk_moe without that type computes relu(up)^2 here and silu on the host.

# Which library an engine actually mapped is worth checking before trusting a number:
#   grep -o "/[^ ]*_lk_moe_C[^ ]*\.so" /proc/<pid>/maps | sort -u

# Image input is not covered: nothing here sets --mm-* flags, and the start log says so.

CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=1,2 \
SGLANG_SKIP_P2P_CHECK=1 \
SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0 \
SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
LK_MOE_HYBRID_ENABLED=1 \
LK_THREAD_BINDING=NUMA_NODE \
LK_THREADS=48 \
OMP_NUM_THREADS=1 \
LK_POWER_SAVING=1 \
LK_NUMA_INTERLEAVE=1 \
LK_GPU_PREFILL_MIN_TOKENS=1024 \
LK_GPU_PREFILL_ENGINE=cutlass \
LK_GPU_PREFILL_QUANT=w4a4 \
LK_GPU_PREFILL_SUB_M=32768 \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_GPU_RESIDENT_MOE_LAYERS=0-1 \
LK_POOL_SLOTS=128 \
SGLANG_LOGPROB_CHUNK_SIZE=256 \
sglang serve --sleep-on-idle \
    --model ~/Models/Gemma-4-26B-A4B-NVFP4 \
    --served-model-name Gemma-4-26B-A4B-NVFP4 \
    --host 0.0.0.0 \
    --port 8070 \
    --admin-api-key lkmoe-admin \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --max-running-requests 2 \
    --chunked-prefill-size 4096 \
    --max-total-tokens 262144 \
    --kv-cache-dtype fp8_e4m3 \
    --enable-hierarchical-cache \
    --hicache-ratio 4 \
    --mem-fraction-static 0.90 \
    --tool-call-parser auto \
    --reasoning-parser auto \
    --disable-shared-experts-fusion \
    --cuda-graph-backend-prefill disabled \
    --warmups prefill_shapes \
    --moe-runner-backend sm12x_nvfp4_bf16

#!/usr/bin/env bash

# The CLI lives in the project environment: a tool/harness launch has no conda
# activation, and relying on the caller's PATH fails as
# "sglang: command not found" before the first token (2026-11-06, official gate).
LOG="${LOG:-/tmp/opencode/serve_logs/sglang_serve_qwen36_mtp_tp2_5060ti.log}"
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
# Qwen3.6-35B-A3B-NVFP4 · 2× RTX 5060 Ti (SM120), TP2, NEXTN d4 (MTP), resident 0-1,33-34 + pool.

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
LK_GPU_PREFILL_ENGINE=flashinfer \
LK_GPU_PREFILL_QUANT=w4a4 \
LK_GPU_PREFILL_SUB_M=32768 \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_GPU_RESIDENT_MOE_LAYERS=0-1,33-34 \
LK_POOL_SLOTS=128 \
SGLANG_LOGPROB_CHUNK_SIZE=256 \
sglang serve --sleep-on-idle \
    --model ~/Models/Qwen3.6-35B-A3B-NVFP4 \
    --served-model-name Qwen3.6-35B-A3B-NVFP4 \
    --host 0.0.0.0 \
    --port 8070 \
    --admin-api-key lkmoe-admin \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --max-running-requests 2 \
    --chunked-prefill-size 4096 \
    --max-total-tokens 262144 \
    --kv-cache-dtype fp8_e4m3 \
    --speculative-draft-kv-cache-dtype fp8_e4m3 \
    --enable-hierarchical-cache \
    --hicache-ratio 4 \
    --mem-fraction-static 0.90 \
    --tool-call-parser auto \
    --reasoning-parser auto \
    --disable-shared-experts-fusion \
    --mamba-radix-cache-strategy extra_buffer_lazy \
    --mamba-max-states-per-path 2 \
    --mamba-track-interval 256 \
    --max-mamba-cache-size 11 \
    --cuda-graph-backend-prefill disabled \
    --warmups prefill_shapes \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --moe-runner-backend sm12x_nvfp4_bf16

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
# Gemma-4-26B-A4B-NVFP4 · 2× RTX 5060 Ti (SM120), TP2, plain decode (no speculation),
# resident 0-1 + pool. 30 layers x 128 experts (top_k 8, moe_inter 704), expert
# weights NVFP4 group 16, dense/attn halves bf16, KV fp8.
#
# Derived from sglang_serve_qwen36_mtp_tp2_5060ti.sh (same resource numbers).
# Three differences are forced by this checkpoint, measured 2026-12-03:
#   * no speculative flags: the checkpoint carries no mtp/nextn tensors, and NEXTN
#     aliases to EAGLE with draft path = target, so sglang built a SECOND full copy
#     of the 30-layer model as the draft. That second world re-granted census cell
#     0 and died in the MOE ctor with "[tier] member index 0 claims its cache rows
#     twice" (measured 22:39). A draft has to stay out of this process until it has
#     its own weights.
#   * LK_GPU_PREFILL_ENGINE=cutlass: the flashinfer SM12x tier needs
#     H % 128 == 0 and I % 64 == 0, and this model's per-rank intermediate is
#     704 / TP2 = 352, so its probe raises at layer 2. cutlass takes w4a4 here
#     ("cutlass planes wired from tier", [prefill] w4a4=True).
#   * no --mamba-* flags: --mamba-radix-cache-strategy on a non-mamba arch is a hard
#     error ("needs mamba state, got Gemma4ForConditionalGeneration").
# Image input is NOT covered by this recipe: nothing here sets --mm-* flags and the
# start logs "Bidirectional attention for image tokens requires TritonAttnBackend".
#
# THE EXPERT ACTIVATION: the checkpoint says hidden_activation = gelu_pytorch_tanh,
# and until 2026-12-03 that arrived at the kernels as silu. Measured, not read --
# /tmp/opencode/gemma4_activation_wiring_check.py runs sglang's own mapping block
# and has controls that must disagree with it.
#
# What it now maps to: lk_moe's ACTIVATION==4 (gelu_tanh(gate) * up), added in
# lk_moe f156abc (host moe_gelu_tanh_mul, CUDA moe_gelu_tanh_fuse*_kernel, and the
# _act branch every triton path shares -- the two halves were then checked to agree
# BITWISE, 0 of 4194304 elements differing, which is what the activation contract
# exists to guarantee) and mapped here by this repo's b5f8e21e79.
#
# IMPORTANT: that only takes effect against an lk_moe that HAS type 4. Check the
# binary this process actually mapped before believing anything about gelu:
#   grep -o "/[^ ]*_lk_moe_C[^ ]*\.so" /proc/<pid>/maps | sort -u
#   strings -a <that.so> | grep MOE_GELU_TANH_ACTIVATION_V1
# An older one silently computes relu(up)^2 in the GPU pool (type 4 is not a branch
# in its _act, so it reaches the relu2 fall-through) or plain silu on the host. The
# instance that produced this script's numbers mapped
# site-packages/lk_moe/_lk_moe_C_avx2.so, which has no such tag -- those numbers are
# SILU numbers. The numerical size of the silu -> gelu change was never measured.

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

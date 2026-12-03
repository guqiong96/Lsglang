#!/usr/bin/env bash
# Kimi-K3 micro: ONE real MoE layer on 2x RTX 5060 Ti (SM120), TP2.
# Derived from sglang_serve_dsv41_tp2_5060ti.sh (the MoE/lk_moe base recipe); the
# diff is printed by `git diff` -- what changed and why:
#
#   --model /tmp/opencode/k3_micro        built by tools/make_micro_config.py from
#       ISTA-DASLab/Kimi-K3-P48NVFP4-MoESQ: layer 1's 64 experts (paired-4:8 sparse
#       nvfp4, unpacked at load), that layer's KDA attention + router + shared
#       expert, and the real embeddings / lm_head. 993 tensors, ~5 GiB.
#   --load-format dummy + real_slice      every tensor the slice does not cover is
#       RANDOM. The point of this launch is the code path: config, weight shapes,
#       the nvfp4 unpack, routing to 64 experts, pool staging, graph capture,
#       SiTU, decode and prefill. No number it prints describes accuracy.
#   --port 8072                           the only port this box uses for tests.
#   LK_POOL_SLOTS=64                      one layer x 64 experts, so the whole
#       layer fits in cache; the byte budget is 64 x ~17 MiB = ~1.1 GiB.
#   --max-total-tokens 16384              K3's config advertises a 256K context; a
#       smoke test needs none of it and the KDA state rows are per-token.
#   dropped vs the base                   every DeepSeek-specific flag (SWA replay,
#       engram host table, paged-MQA logits, wo_a fp8, hc prenorm, SWA match debug)
#       and the hicache pair: nothing here is DeepSeek, and hierarchical cache is a
#       second variable in a run whose only question is "does the MoE path load and
#       run".
#   kept from the base                    CUDA_DEVICE_ORDER=PCI_BUS_ID with the
#       index form CUDA_VISIBLE_DEVICES=1,2 (lk_moe and sglang's allreduce
#       int()-parse it; a UUID silently degrades both), the lo interface names, the
#       hybrid/thread/NUMA block, and cutlass w4a4 prefill.
#
# Not tuned: this recipe has never been booted before, so nothing in it is a
# previously-measured resource setting.
LOG="${LOG:-/tmp/opencode/serve_logs/sglang_serve_k3micro_tp2_5060ti.log}"
mkdir -p /tmp/opencode/serve_logs
echo "===== $(date "+%F %T") launch pid=$$ =====" >> "$LOG"
if [ -t 1 ]; then
    exec > >(tee -a "$LOG") 2>&1
else
    exec >> "$LOG" 2>&1
fi

CUDA_DEVICE_ORDER=PCI_BUS_ID \
GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo \
GLIBC_TUNABLES=glibc.malloc.thp_enabled=0 \
CUDA_VISIBLE_DEVICES=1,2 \
SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
LK_MOE_HYBRID_ENABLED=1 \
LK_THREADS=48 \
OMP_NUM_THREADS=1 \
LK_THREAD_BINDING=NUMA_NODE \
LK_GPU_PREFILL_MIN_TOKENS=1024 \
LK_GPU_PREFILL_ENGINE=cutlass \
LK_GPU_PREFILL_QUANT=w4a4 \
LK_GPU_PREFILL_SUB_M=8192 \
LK_GPU_PREFILL_D_SLOTS=16384 \
LK_GPU_PREFILL_WAVE_EXPERTS=64 \
LK_NUMA_INTERLEAVE=1 \
LK_POWER_SAVING=1 \
LK_GPU_RESIDENT_MOE_LAYERS="" \
LK_POOL_SLOTS=64 \
LK_POOL_NO_STAGE=0 \
LK_POOL_LOG=0 \
SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0 \
SGLANG_LOGPROB_CHUNK_SIZE=64 \
SGLANG_SKIP_P2P_CHECK=1 \
FLASHINFER_USE_CUDA_NORM=1 \
SGLANG_TORCH_PROFILER_DIR=/tmp/opencode/profiles \
sglang serve --sleep-on-idle \
  --model /tmp/opencode/k3_micro \
  --served-model-name Kimi-K3-micro \
  --load-format dummy \
  --model-loader-extra-config '{"real_slice": {"paths": ["/tmp/opencode/k3_micro"], "layers": [1]}}' \
  --host 0.0.0.0 \
  --port 8072 \
  --admin-api-key lkmoe-admin \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --max-running-requests 2 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --disable-shared-experts-fusion \
  --chunked-prefill-size 1024 \
  --max-total-tokens 16384 \
  --mem-fraction-static 0.88 \
  --cuda-graph-backend-prefill disabled

#!/usr/bin/env bash
# Kimi-K3-P48NVFP4-MoESQ sliced to 4 real MoE layers by tools/make_micro_config.py,
# on 2x RTX 5060 Ti (SM120), TP2. Its numbers are not accuracy numbers.
LOG="${LOG:-/tmp/opencode/serve_logs/sglang_serve_k3micro_tp2_5060ti.log}"
mkdir -p /tmp/opencode/serve_logs
echo "===== $(date "+%F %T") launch pid=$$ =====" >> "$LOG"
if [ -t 1 ]; then
    exec > >(tee -a "$LOG") 2>&1
else
    exec >> "$LOG" 2>&1
fi

# The library the engines will get. site-packages carries its own lk_moe, and a
# recipe that never says which one it means has measured a stale binary before.
export PYTHONPATH="/home/guqiong/Downloads/lk_moe${PYTHONPATH:+:$PYTHONPATH}"
echo "[launch] lk_moe package: $(python -c "import lk_moe, os; print(os.path.dirname(lk_moe.__file__))" 2>/dev/null)"
echo "[launch] native library: $(python -c "
import re
maps = [l.split()[-1] for l in open('/proc/self/maps') if '_lk_moe_C' in l]
print(sorted(set(maps))[0] if maps else 'not mapped yet')" 2>/dev/null)"
/home/guqiong/.conda/envs/Lsglang/bin/python -c "import lk_moe; print('[launch] lk_moe:', lk_moe.__file__); print('[launch] so:', sorted({f.split()[-1] for f in open('/proc/self/maps') if '_lk_moe_C' in f}))"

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
  --model ~/Downloads/models/k3_micro4 \
  --served-model-name Kimi-K3-P48NVFP4-MoESQ \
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

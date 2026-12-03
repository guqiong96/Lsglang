"""lk_moe configuration surface: env parsing, layer predicates and the
expert-pool pump park helper.

Everything LK_* lives here so the knobs have a single source of truth; callers
keep importing the names from ``sglang.srt.utils.common`` (compat re-export).
"""

import logging
import os
import warnings

import torch

from contextlib import contextmanager

from sglang.srt.utils.env_vars import (
    get_bool_env_var,
    get_int_env_var,
    get_str_env_var,
)

logger = logging.getLogger(__name__)


@contextmanager
def park_lk_moe_expert_pool(drain: bool = True):
    """Park the pool's DMA worker so it is not inside libcuda while we capture or
    launch. ``drain`` also waits for copies already queued on its lane -- needed
    only by a caller that invalidates rows inside the window (prefill freeze); a
    replay orders its own stream against the copy fences instead, and paying the
    drain there costs one host-side stream sync per decode step."""
    if not is_lk_pool_enabled():
        yield
        return
    import lk_moe

    pause = lk_moe.pool_capture_pause
    resume = lk_moe.pool_capture_resume
    pause(drain)
    try:
        yield
    finally:
        resume()


def wait_lk_moe_pool_fences(stream_ptr: int) -> None:
    """Attach the expert-pool copy fences to ``stream_ptr`` (pre-replay).

    With det_split on, slots are published before their copies land, so a
    replay that reads them must wait on the fences first.
    """
    if not is_lk_pool_enabled():
        return
    import lk_moe

    wait = getattr(lk_moe, "pool_wait_all_fences", None)
    if wait is not None:
        wait(stream_ptr)


def is_lk_moe_feature_enabled() -> bool:
    return get_bool_env_var("LK_MOE_HYBRID_ENABLED", default="false")

def is_numa_interleave_enabled() -> bool:
    return get_bool_env_var("LK_NUMA_INTERLEAVE", default="true")

def get_gpu_prefill_min_tokens() -> int:
    return get_int_env_var("LK_GPU_PREFILL_MIN_TOKENS", 1024)

def get_gpu_prefill_engine() -> str:
    if not is_lk_gpu_prefill_enabled():
        return ""
    # The engine string is the C++ tier-membership bit (pool_member ORs on it),
    # so it must never come back empty while the tier is on.
    return (get_str_env_var("LK_GPU_PREFILL_ENGINE", "cutlass")
            or "cutlass").lower()

_LK_PREFILL_QUANT_OK = {
    # (arch, engine, quant)
    ("sm120", "cutlass",    "w4a4"),
    ("sm120", "cutlass",    "w4a16"),
    ("other", "cutlass",    "w4a16"),
    ("sm120", "triton",     "w4a16"),
    ("other", "triton",     "w4a16"),
    ("sm120", "flashinfer", "w4a16"),
    ("sm120", "flashinfer", "w4a4"),
}


def get_gpu_prefill_quant() -> str:
    engine = get_gpu_prefill_engine()
    if not engine:
        return ""
    mode = get_str_env_var("LK_GPU_PREFILL_QUANT", "w4a16").lower()
    arch = "sm120" if torch.cuda.get_device_capability()[0] == 12 else "other"
    if (arch, engine, mode) not in _LK_PREFILL_QUANT_OK:
        raise ValueError(f"LK_GPU_PREFILL_QUANT={mode}: not in "
                         f"_LK_PREFILL_QUANT_OK on {arch} for engine {engine!r}")
    return mode


def is_prefill_w4a4(weight_format: str) -> bool:
    return get_gpu_prefill_quant() == "w4a4" and weight_format in ("nvfp4", "mxfp4")


def get_pool_window() -> int:
    # Floor 8: a perf knob must never disable the pool.
    return max(8, get_int_env_var("LK_POOL_WINDOW", 32))

def is_lk_gpu_prefill_enabled() -> bool:
    return is_lk_moe_feature_enabled() and get_gpu_prefill_min_tokens() > 0

def get_super_chunk_size() -> int:
    # The MoE big-segment width: max()ed with --chunked-prefill-size into the token
    # width of one forward. It raises that width and never narrows it.
    if not is_lk_gpu_prefill_enabled():
        return 0
    return get_int_env_var("LK_GPU_PREFILL_SUB_M", default=0)


def get_forward_token_width(chunked_prefill_size: int | None) -> int:
    # The token width of ONE forward. Every reader takes it from here so none of them can
    # settle a different width than the scheduler did.
    return max(chunked_prefill_size or 0, get_super_chunk_size())

def get_pool_inflight() -> int:
    # Pump in-flight depth; backpressure caps at 8x it. 12 false-positived.
    return get_int_env_var("LK_POOL_INFLIGHT", 16)

def get_verify_pump() -> bool:
    return get_bool_env_var("LK_VERIFY_PUMP", "false")


def get_verify_resident() -> bool:
    # Draft rows ride the residency the real tokens built: 130 -> 109 ms.
    return get_bool_env_var("LK_VERIFY_RESIDENT", "true")


def get_hf_mbox() -> bool:
    # Early-start the CPU half of the decode over the mailbox.
    return get_bool_env_var("LK_HF_MBOX", "true")


def get_pool_log() -> int:
    # Step interval of the C++ [pool] stats line.
    return get_int_env_var("LK_POOL_LOG", default=0)

def is_lk_prefill_debug() -> bool:
    return get_bool_env_var("LK_PP_DEBUG", default="false")


def get_pp_debug_every() -> int:
    return get_int_env_var("LK_PP_DEBUG_EVERY", 0)


def is_lk_pool_det_split() -> bool:
    # Cache-side publish semantics: inert unless the cache half is on.
    return is_lk_pool_cache_enabled() and get_bool_env_var(
        "LK_POOL_DET_SPLIT", default="false")


def is_lk_pool_split_probe() -> bool:
    return is_lk_pool_cache_enabled() and get_bool_env_var(
        "LK_POOL_SPLIT_PROBE", default="false")


# ---------------------------------------------------------------------------
# Super-chunk (super-mix prefill) diagnostics. Parsed by get_bool_env_var like
# ---------------------------------------------------------------------------

def is_super_chunk_debug() -> bool:
    # The one switch for the super-chunk wrapper's and the model-side plan's
    # diagnostic lines.
    return get_bool_env_var("LK_SUPER_CHUNK_DEBUG", default="false")


def super_chunk_loop_disabled(name: str) -> bool:
    """Off-switches for the model-side per-sub-chunk loops (projection,
    compressor, ...). LK_SUPER_CHUNK_NO_LOOPS turns them all off at once - the
    attention wrapper still sub-chunks, so that separates "wrapper child path"
    from "model-side loop" - and LK_SUPER_CHUNK_NO_<NAME> turns one off.
    Diagnosis only: the loops they gate are already correct."""
    if not name:
        return False
    if get_bool_env_var("LK_SUPER_CHUNK_NO_LOOPS", default="false"):
        return True
    return get_bool_env_var(f"LK_SUPER_CHUNK_NO_{name.upper()}", default="false")


# ---------------------------------------------------------------------------
# Engram-on-NVMe gate tuning, read once here so one export cannot mean two things
# depending on which module parsed it last.
# ---------------------------------------------------------------------------

def get_engram_gate_soft_us() -> int:
    # Past this wait the completion gate flags err (a slow-disk signal) but keeps
    # waiting: the gate never releases on time.
    return get_int_env_var("LK_ENGRAM_GATE_SOFT_US", default=300_000)


def is_engram_gate_release_on_limit() -> bool:
    # A/B harness only: restores the legacy release-on-timeout semantics.
    return get_bool_env_var("LK_ENGRAM_GATE_RELEASE_ON_LIMIT", default="false")


def is_engram_fault_loud() -> bool:
    # A/B harness only: off keeps storming after a fault instead of raising, so a
    # legacy-semantics arm can expose silent damage. Never off in production.
    return get_bool_env_var("LK_ENGRAM_FAULT_LOUD", default="true")


def get_ple_block_mb() -> int:
    # Override for the PLE short-conv block, in MB (0 = derive it from the
    # channel count). Byte conversion stays with the caller that owns the layout.
    return get_int_env_var("LK_PLE_BLOCK_MB", default=0)


def is_spec_probe_enabled() -> bool:
    return get_bool_env_var("LK_SPEC_PROBE", default="false")


def is_qsa_share_disabled() -> bool:
    return get_bool_env_var("LK_DISABLE_QSA_SHARE", default="false")


def get_prefill_wave_experts() -> int:
    # Wave width is cutlass-only; normalise it here, not in the tier. With the
    # tier off the knob is inert: no warning out of a path nobody runs.
    if not is_lk_gpu_prefill_enabled():
        return -1
    wave = get_int_env_var("LK_GPU_PREFILL_WAVE_EXPERTS", -1)
    if wave > 0:
        engine = get_gpu_prefill_engine()
        if engine != "cutlass":
            warnings.warn(
                f"LK_GPU_PREFILL_WAVE_EXPERTS={wave} is cutlass-only; ignoring "
                f"it for engine={engine} (auto = one wave per layer)"
            )
            return -1
    return wave


def get_prefill_d_slots() -> int:
    # Act window in slot rows; default sub_m*topk + 7*E covers one pass.
    return get_int_env_var("LK_GPU_PREFILL_D_SLOTS", 0)


def get_model_type_from_layer_name(layer_name: str) -> str:
    if not layer_name:
        return "main"
    
    if layer_name.startswith('stages.'):
        return "dspark"
    if layer_name.startswith('mtp.') or '.mtp.' in layer_name:
        return "mtp"
    return "main"

def get_gpu_resident_env_var(model_type: str = "main") -> str | None:
    """Resident (never pooled) layers, per ROLE.

    The main list applies to MAIN only: draft ids restart at 0, so inheriting
    it would mark the draft's layer 0 resident and keep the draft out of the
    pool. An unset draft variable means the draft joins.
        LK_GPU_RESIDENT_MOE_LAYERS_SPEC    (all spec kinds, wins first)
        LK_GPU_RESIDENT_MOE_LAYERS_MTP     (mtp / NextN drafts)
        LK_GPU_RESIDENT_MOE_LAYERS_DSPARK  (dspark drafts)
    """
    if model_type in ("dspark", "mtp"):
        env_value = get_str_env_var("LK_GPU_RESIDENT_MOE_LAYERS_SPEC", None)
        if env_value:
            return env_value
        role_env = (
            "LK_GPU_RESIDENT_MOE_LAYERS_MTP"
            if model_type == "mtp"
            else "LK_GPU_RESIDENT_MOE_LAYERS_DSPARK"
        )
        return get_str_env_var(role_env, None)

    return get_str_env_var("LK_GPU_RESIDENT_MOE_LAYERS", None)

def is_lk_ple_probe_enabled() -> bool:
    """PLE ngram-row locality/traffic probe master switch."""
    return get_bool_env_var("LK_PLE_PROBE", default="false")

def get_lk_ple_probe_dump_path() -> str | None:
    """Probe row-dump path, or None (empty string means off)."""
    return get_str_env_var("LK_PLE_PROBE_DUMP", None) or None

def is_lk_moe_gpu_resident_layer(layer_id: str, model_type: str = "main") -> bool:
    if not is_lk_moe_feature_enabled():
        return True
     
    disabled_layers_env = get_gpu_resident_env_var(model_type)
    if not disabled_layers_env:
        return False   
    
    disabled_layers_env = disabled_layers_env.strip()
    
    disabled_layers = set()
    for part in disabled_layers_env.split(','):
        part = part.strip()
        if not part:
            continue
        
        if '-' in part:
            try:
                start, end = map(int, part.split('-')) 
                if start <= end:
                    disabled_layers.update(range(start, end + 1))
            except ValueError: 
                continue
        else:
            try:
                disabled_layers.add(int(part))
            except ValueError: 
                continue
     
    return layer_id in disabled_layers

# Pool switches: MACHINERY is not SIZE. Every knob ANDs with exactly its
# parent -- cache half || prefill tier -- pinned by test_lk_switch_chain.py.

def get_pool_slots() -> int:
    # Cache size: expert rows each member layer keeps resident. Keep >= top_k.
    return get_int_env_var("LK_POOL_SLOTS", 0)

def get_draft_pool_slots() -> int:
    # Draft rows' LRU cap under the same addressing: 0 = share the process
    # slot count. Keep it >= top_k.
    return get_int_env_var("LK_POOL_DRAFT_SLOTS", 0)

def is_lk_pool_cache_enabled() -> bool:
    # The CACHE half: with 0 rows it stores nothing (hits ~0) but never
    # closes the pool world.
    return is_lk_moe_feature_enabled() and get_pool_slots() > 0

def is_lk_pool_enabled() -> bool:
    # The pool MACHINERY (registry, pump, fences, region): the cache half
    # needs slots, the prefill tier does not -- the C++ membership rule itself.
    return is_lk_pool_cache_enabled() or is_lk_gpu_prefill_enabled()

_pool_main_layers: list = []
_pool_draft_layers: list = []
_pool_ids: dict = {}


def is_main_layer(model_type: str) -> bool:
    return model_type == "main"


def is_draft_layer(model_type: str) -> bool:
    return model_type != "main"


def regist_lk_pool_member(layer_name: str, model_type: str) -> None:
    # Key by layer NAME, not model-local index: draft restarts at 0.
    lid = str(layer_name)
    if lid in _pool_ids:
        return
    _pool_ids[lid] = len(_pool_main_layers) + len(_pool_draft_layers)
    if get_pool_log() > 0:
        logger.info(
            "[pool] registry-add %s type=%s id=%d (main=%d draft=%d)",
            lid, model_type, _pool_ids[lid],
            len(_pool_main_layers), len(_pool_draft_layers))
    (_pool_main_layers if is_main_layer(model_type)
     else _pool_draft_layers).append(lid)


def lk_pool_id(layer_name: str) -> int:
    # Pool-registry key: one counter for main and draft. -1 = not a member.
    return _pool_ids.get(str(layer_name), -1)


_spec_draft_moe_layers: int = 0


def record_spec_draft_moe_layers(n: int) -> None:
    # The region is sized before any draft layer exists, so it declares its count.
    global _spec_draft_moe_layers
    if get_pool_log() > 0:
        logger.info("[pool] registry-spec record n=%d pid=%d (was %d)", int(n),
                    os.getpid(), _spec_draft_moe_layers)
    _spec_draft_moe_layers = max(_spec_draft_moe_layers, int(n))


def get_pool_member_layers() -> int:
    # The draft layers may not have registered yet, so take the larger source.
    _n = len(_pool_main_layers) + max(len(_pool_draft_layers),
                                      _spec_draft_moe_layers)
    if get_pool_log() > 0:
        logger.info(
            "[pool] registry-count main=%d draft=%d spec_declared=%d -> %d",
            len(_pool_main_layers), len(_pool_draft_layers),
            _spec_draft_moe_layers, _n)
    return _n


def is_lk_pool_layer(layer_name: str) -> bool:
    return str(layer_name) in _pool_main_layers or \
        str(layer_name) in _pool_draft_layers

def lk_route_probe_enabled() -> bool:
    return is_lk_pool_cache_enabled() and get_bool_env_var(
        "LK_ROUTE_PROBE", default="false")

def is_lk_pool_decode_enabled() -> bool:
    # The GPU half computes from CACHED rows; LK_POOL_DECODE only narrows
    # inside the cache half, never past it (inert below a closed tier).
    return is_lk_pool_cache_enabled() and get_bool_env_var(
        "LK_POOL_DECODE", default="true")

def is_lk_pool_decode_layer(layer_name: str) -> bool:
    return is_lk_pool_decode_enabled() and is_lk_pool_layer(layer_name)

def is_lk_pool_cache_layer(layer_name: str) -> bool:
    # cfg.pool_cache in one place: membership says it joins, the cache half
    # says rows exist.
    return is_lk_pool_cache_enabled() and is_lk_pool_layer(layer_name)

def is_pool_mbox_split() -> bool:
    # Default off: overlapping the CPU half with the resident kernels gained nothing.
    return is_lk_pool_cache_enabled() and get_bool_env_var(
        "LK_POOL_MBOX_SPLIT", default="false")


def is_lk_pool_publish_age() -> bool:
    """Publish each slot claim one pump step after it was issued, so the GPU/CPU
    split is a function of the routing history rather than of DMA completion.

    The pool publishes a slot to mean "the GPU half computes this expert".
    Today that verdict asks whether the H2D copy has finished, so the same routing
    splits differently from one run to the next: 620/914 same-routing decode calls
    had a different number of experts on the GPU half. A row computed on both
    halves differs bitwise, so that churn alone is what makes decode outputs
    change while the model runs. Publishing by claim age instead removes the
    dependence on DMA timing; the copy fence still orders the read (the C++ side
    falls back to the old rule when a row cannot be proven covered, and counts
    that in pool_stats()['age_timeout'], which must stay 0). CUDA-graph replay has
    to wait on those fences first, which the park window already does.
    """
    return is_lk_pool_cache_enabled() and get_bool_env_var(
        "LK_POOL_PUBLISH_AGE", default="false")


def enabled_layerwise_load() -> bool:
    return get_bool_env_var("LK_MOE_LAYERWISE_LOAD", default="false")



def expert_weight_alloc_device(layer) -> object:
    """Device to allocate a MoE layer's expert weights on, or None to leave the
    choice to torch (what the framework does without lk_moe).

    Asking torch.cuda.current_device() unconditionally is wrong three ways over:
    it allocates CUDA tensors in a run that never asked for a GPU (upstream
    builds real FusedMoE layers under ``override_server_args(device="cpu")`` and
    asserts the loaded weights stay on CPU), it moves a pool layer's host-resident
    weights onto the device, and it drags the weights of a holder that is not a
    FusedMoE at all (Inkling's batch-dense shared expert) onto the GPU behind the
    holder's back, which is what the borrowed-weight contract forbids.

    So: only a FusedMoE that lk_moe keeps GPU-resident is allocated on the device.
    """
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.runtime_context import get_device

    try:
        run_device = get_device().device
    except ValueError:
        # No runtime context yet (weights built before server args exist, or by a unit
        # test): let torch decide; reaching for CUDA here would invent a device.
        return None
    if run_device != "cuda":
        # Never reach for CUDA in a run that is not on CUDA.
        return run_device
    if isinstance(layer, FusedMoE):
        if layer.is_gpu_resident_layer:
            return torch.cuda.current_device()
        return "cpu"
    # Not a FusedMoE: no residency to honour, so allocate the way the framework
    # does and let the model loader move it.
    return None


# lk_moe NVMe knobs: single registration point for every consumer (engram / PLE
def lk_nvme_direct(master_enabled: bool) -> bool:
    return bool(master_enabled) and get_bool_env_var("LK_NVME_DIRECT", "false")


def is_lk_engram_nvme_enabled() -> bool:
    # Engram-on-NVMe: single spelling, single point.
    return get_bool_env_var("LK_ENGRAM_NVME", default="false")


def get_lk_engram_nvme_cache_bytes() -> int:
    # Budget in MB (byte conversion lives here; the env UI never speaks bytes).
    return get_int_env_var("LK_ENGRAM_NVME_CACHE_MB", 1024) << 20


def get_lk_engram_nvme_staging_bytes() -> int:
    return get_int_env_var("LK_ENGRAM_NVME_STAGING_MB", 128) << 20


def lk_nvme_cache_bytes(master_enabled: bool) -> int:
    if not master_enabled:
        return 0
    return get_int_env_var("LK_NVME_CACHE_MB", 1024) << 20

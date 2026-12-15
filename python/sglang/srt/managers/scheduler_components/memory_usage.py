from __future__ import annotations

from collections.abc import Mapping

import torch

from sglang.srt.model_executor.graph_memory_usage import merge_graph_memory_usage

GIB = 1024**3


def combine_graph_memory_usage(
    target: Mapping[str, float] | None,
    draft: Mapping[str, float] | None,
) -> dict[str, float]:
    return merge_graph_memory_usage(target, draft)


def allocator_readings(
    *, stats: Mapping[str, int], free_bytes: int, total_bytes: int
) -> dict[str, float]:
    """Split what this rank's card lost into the three kinds of holder.

    Every byte the card gave up is either a live tensor, a segment the caching allocator is
    holding for reuse, or outside torch (context, graphs, NCCL, cubins), so the three add to
    what the card reports. Only ``device_free_gb`` comes from the card itself; a rank that
    uses more than its peers is then attributed to one of them instead of guessed at.
    """
    allocated_bytes = stats["allocated_bytes.all.current"]
    reserved_bytes = stats["reserved_bytes.all.current"]
    return {
        "torch_allocated_gb": allocated_bytes / GIB,
        "allocator_cached_gb": (reserved_bytes - allocated_bytes) / GIB,
        "outside_torch_gb": (total_bytes - free_bytes - reserved_bytes) / GIB,
        "device_free_gb": free_bytes / GIB,
        "alloc_retries": float(stats["num_alloc_retries"]),
        "ooms": float(stats["num_ooms"]),
    }


def device_allocator_readings() -> dict[str, float]:
    """``allocator_readings`` for the device this process is running on."""
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return allocator_readings(
        stats=torch.cuda.memory_stats(), free_bytes=free_bytes, total_bytes=total_bytes
    )


def build_memory_usage(
    *,
    weight_gb: float,
    kv_cache_gb: float,
    startup_available_gb: float,
    token_capacity: int,
    token_capacity_swa: int | None,
    token_capacity_window: Mapping[str, int],
    target_graph_memory_usage: Mapping[str, float] | None,
    draft_graph_memory_usage: Mapping[str, float] | None,
    allocator: Mapping[str, float],
) -> dict:
    graph_memory_usage = combine_graph_memory_usage(
        target_graph_memory_usage,
        draft_graph_memory_usage,
    )
    return {
        "weight": round(weight_gb, 3),
        "kvcache": round(kv_cache_gb, 3),
        "startup_available": round(startup_available_gb, 3),
        "token_capacity": int(token_capacity),
        # The target's own window's capacity, as before windows were named.
        "token_capacity_swa": (
            None if token_capacity_swa is None else int(token_capacity_swa)
        ),
        # Each sliding-window pool's capacity, by the window's name.
        "token_capacity_window": {
            name: int(capacity) for name, capacity in token_capacity_window.items()
        },
        "graph": {
            phase: round(memory_gb, 3)
            for phase, memory_gb in graph_memory_usage.items()
        },
        # Who holds this rank's card: live tensors, allocator cache, and what is outside
        # torch. With ``device_free`` these four add to the card's whole memory.
        "allocator": {name: round(value, 3) for name, value in allocator.items()},
    }

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Opt-in Reasoner config overrides; bundles are not performance-qualified."""

from typing import Any

# vLLM uses the same boundary for its larger default batch budgets.
LARGE_GPU_MIN_MEMORY_GIB = 70.0


def _presets(
    gpu_memory_gib: float, tensor_parallel_size: int
) -> dict[str, dict[str, dict[str, Any]]]:
    # Batch-level encoder DP distributes media across TP ranks.
    encoder = {"mm_encoder_tp_mode": "data"} if tensor_parallel_size > 1 else {}
    ttft_tokens = 32768 if gpu_memory_gib >= LARGE_GPU_MIN_MEMORY_GIB else 16384
    return {
        "TTFT": {
            "speculative": {"method": "none"},
            "batching": {"max_num_batched_tokens": ttft_tokens},
            "multimodal": encoder,
        },
        "TPOT": {
            "speculative": {"method": "dflash"},
            "batching": {"max_num_batched_tokens": 4096},
            "multimodal": {"disable_chunked_mm_input": False, **encoder},
        },
    }


def preset_overrides(
    name: str | None,
    *,
    gpu_memory_gib: float,
    tensor_parallel_size: int,
    disable_chunked_mm_input: bool | None,
    min_unchunked_mm_batch_tokens: int,
) -> dict[str, dict[str, Any]]:
    """Preset values keyed by config group; explicit settings win over them.

    ``disable_chunked_mm_input`` is the explicit setting, or None when unset.
    """
    if name is None:
        return {}
    presets = _presets(gpu_memory_gib, tensor_parallel_size)
    normalized = name.strip().upper()
    if normalized not in presets:
        raise ValueError(
            f"COSMOS3_ACCELERATION__OPTIMIZATION_PRESET: unknown preset {name!r}; "
            f"supported names: {', '.join(presets)}"
        )
    preset = presets[normalized]
    if disable_chunked_mm_input is None:
        disable_chunked_mm_input = preset["multimodal"].get("disable_chunked_mm_input", True)
    if disable_chunked_mm_input:
        batching = preset["batching"]
        batching["max_num_batched_tokens"] = max(
            batching["max_num_batched_tokens"], min_unchunked_mm_batch_tokens
        )
    return {group: values for group, values in preset.items() if values}

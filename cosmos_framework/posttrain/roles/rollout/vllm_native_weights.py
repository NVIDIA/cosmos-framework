# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Observe native vLLM updates for i4 coverage and live-value checks.

vLLM's public update RPC discards load_weights' return value. This observer records that real
result without replacing the native transfer, loader, or layerwise processing implementation.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from cosmos_framework.posttrain.comm.weight_digest import tensor_digest_metadata
from cosmos_framework.posttrain.comm.weight_transfer import WeightWitnessSpec


def source_q_witness(
    named: list[tuple[str, torch.Tensor]],  # tensors: [*wire_shape]
    witness: WeightWitnessSpec,
) -> dict[str, Any] | None:
    """Digest this TP worker's Q slice before the native loader consumes its IPC source."""
    q = source_q_shard(named, witness)  # [Q_local,H] or None
    return None if q is None else tensor_digest_metadata(q)


def source_q_shard(
    named: list[tuple[str, torch.Tensor]],  # tensors: [*wire_shape]
    witness: WeightWitnessSpec,
) -> torch.Tensor | None:  # [Q_local,H], a view of the source
    """This TP worker's Q slice of the witness source in ``named``, or None when the bucket lacks it."""
    for name, tensor in named:  # tensor: [*wire_shape]
        if name != witness.wire_name:
            continue
        if tuple(tensor.shape) != witness.shape or str(tensor.dtype) != witness.dtype:
            raise ValueError("native IPC QKV witness source metadata mismatch")
        if witness.layout != "packed_qkv" or witness.packed_part != "q":
            raise ValueError("native IPC witness requires packed_qkv/q")
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        world = get_tensor_model_parallel_world_size()
        rank = get_tensor_model_parallel_rank()
        if tensor.ndim != 2 or tensor.shape[0] % world:
            raise ValueError("native IPC QKV witness rows must be divisible by TP size")
        rows = tensor.shape[0] // world
        return tensor.narrow(0, rank * rows, rows)  # [Q_local,H]
    return None


def update_with_coverage(
    worker: Any,
    update_info: dict[str, Any],
    witness: WeightWitnessSpec | None,
) -> tuple[set[str] | None, dict[str, Any] | None]:
    """Call the native worker update and retain its actual loaded names and expected Q digest."""
    model = worker.get_model()
    original = model.load_weights
    had_override = "load_weights" in vars(model)
    prior_override = vars(model).get("load_weights")
    loaded_names: set[str] | None = set()
    expected_q: dict[str, Any] | None = None
    called = False

    def observe(weights: Iterable[tuple[str, torch.Tensor]]) -> Any:  # tensors: [*wire_shape]
        nonlocal loaded_names, expected_q, called
        named = list(weights)
        if witness is not None:
            expected_q = source_q_witness(named, witness) or expected_q
        loaded = original(named)
        called = True
        if loaded_names is not None:
            loaded_names = None if loaded is None else loaded_names | set(loaded)
        return loaded

    model.load_weights = observe
    try:
        worker.update_weights(update_info)
    finally:
        try:
            # Native IPC views and its staging buffer may be reused after this RPC returns,
            # including when a loader raises after scheduling a copy.
            torch.cuda.synchronize()
        finally:
            if had_override:
                model.load_weights = prior_override
            else:
                del model.load_weights
    if not called:
        raise RuntimeError("native IPC update did not invoke the model weight loader")
    return loaded_names, expected_q

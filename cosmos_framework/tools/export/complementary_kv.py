# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Fold a fixed checkpoint's complementary K/V factors during Diffusers export."""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from cosmos_framework.checkpoint.formats.checkpoint_readers import MappedCheckpointSource


def fold_complementary_kv(
    source: MappedCheckpointSource, *, rank: int | None, scale: float, dtype: torch.dtype
) -> MappedCheckpointSource:
    """Export the effective projection used by ComplementaryKVLinear.forward.

    Cast factors before multiplying, as BF16 inference does. Do not compute a
    higher-precision merge and then cast: that changes the rounding contract.
    Load one projection's factors at a time, outside the normal streaming window.
    """
    factors = {name for name in source.tensor_names if name.endswith((".delta_a.weight", ".delta_b.weight"))}
    if rank is None:
        if factors:
            raise ValueError("Checkpoint contains K/V delta factors but its model config does not enable them")
        return source
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0 or not math.isfinite(scale) or scale == 0:
        raise ValueError("Complementary K/V requires a positive integer rank and finite nonzero scale")
    if not factors:
        raise ValueError("Model config enables complementary K/V but checkpoint factors are missing")

    projections = {
        name.removesuffix("weight")
        for name in source.tensor_names
        if name.endswith((".k_proj_moe_gen.weight", ".v_proj_moe_gen.weight"))
    }
    expected = {prefix + f"delta_{kind}.weight" for prefix in projections for kind in ("a", "b")}
    if factors != expected or not projections:
        raise ValueError("Incomplete or unexpected complementary K/V factors")
    for prefix in projections:
        weight = source.metadata(prefix + "weight")
        a = source.metadata(prefix + "delta_a.weight")
        b = source.metadata(prefix + "delta_b.weight")
        if (
            weight.ndim != 2
            or a.ndim != 2
            or b.ndim != 2
            or a.shape[0] != weight.shape[0]
            or b.shape[1] != weight.shape[1]
            or a.shape[1] != b.shape[0]
            or b.shape[0] % rank
        ):
            raise ValueError(f"Invalid complementary K/V factor shapes for {prefix}")

    def merge(name: str, weight: torch.Tensor) -> torch.Tensor:
        prefix = name.removesuffix("weight")
        if prefix not in projections:
            return weight
        a = source.load(prefix + "delta_a.weight").to(dtype=dtype)
        b = source.load(prefix + "delta_b.weight").to(dtype=dtype)
        # A is dense across heads; a per-head product would change the model.
        # Use FP32 GEMM to avoid the slow BF16 CPU fallback.
        # Round the delta to BF16 before scaling and adding the base weight.
        delta = (a.float() @ b.float()).to(dtype=dtype)
        effective_weight = weight.to(dtype=dtype) + scale * delta
        return effective_weight

    def load(name: str) -> torch.Tensor:
        return merge(name, source.load(name))

    def load_many(names: list[str]) -> dict[str, torch.Tensor]:
        values = (
            source.load_many(names) if source.load_many is not None else {name: source.load(name) for name in names}
        )
        for name in names:
            values[name] = merge(name, values[name])
        return values

    return replace(
        source,
        tensor_names=[name for name in source.tensor_names if name not in factors],
        load=load,
        load_many=load_many,
    )

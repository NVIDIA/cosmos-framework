# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Fold a fixed checkpoint's complementary K/V factors during Diffusers export."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import replace
from time import perf_counter

import torch

from cosmos_framework.checkpoint.formats.checkpoint_readers import (
    MappedCheckpointSource,
    TensorFragment,
)
from cosmos_framework.runtime.logging import log


def fold_complementary_kv(
    source: MappedCheckpointSource, *, rank: int | None, scale: float, dtype: torch.dtype
) -> MappedCheckpointSource:
    """Export the effective projection used by ComplementaryKVLinear.forward.

    Cast factors before multiplying, as BF16 inference does. Do not compute a
    higher-precision merge and then cast: that changes the rounding contract.
    Read the factors with the base weights in the current streaming window.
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

    def load_many(names: list[str]) -> dict[str, torch.Tensor]:
        factor_names = {
            name: (prefix + "delta_a.weight", prefix + "delta_b.weight")
            for name in names
            if (prefix := name.removesuffix("weight")) in projections
        }
        read_names = [*names, *(factor for pair in factor_names.values() for factor in pair)]
        load_start = perf_counter()
        values = (
            source.load_many(read_names)
            if source.load_many is not None
            else {name: source.load(name) for name in read_names}
        )
        fold_start = perf_counter()
        for name, (a_name, b_name) in factor_names.items():
            weight = values[name]
            a = values.pop(a_name).to(dtype=dtype)
            b = values.pop(b_name).to(dtype=dtype)
            # A is dense across heads; a per-head product would change the model.
            # Use FP32 GEMM to avoid the slow BF16 CPU fallback.
            # Round the delta to BF16 before scaling and adding the base weight.
            delta = (a.float() @ b.float()).to(device=weight.device, dtype=dtype)
            values[name] = weight.to(dtype=dtype) + scale * delta
        if factor_names:
            fold_seconds = perf_counter() - fold_start
            log.info(
                f"Loaded {len(read_names)} tensors in {fold_start - load_start:.2f}s "
                f"and folded {len(factor_names)} complementary K/V projections in {fold_seconds:.2f}s "
                f"with {torch.get_num_threads()} torch CPU threads",
                rank0_only=False,
            )
        return values

    def load(name: str) -> torch.Tensor:
        return load_many([name])[name]

    def load_fragments_with_folded_kv(names: Sequence[str]) -> Iterator[TensorFragment]:
        assert source.load_fragments is not None
        names_to_read = []
        names_to_fold = []
        for name in names:
            if name.removesuffix("weight") in projections:
                names_to_fold.append(name)
            else:
                names_to_read.append(name)

        yield from source.load_fragments(names_to_read)
        for name in names_to_fold:
            yield TensorFragment(name, load(name))

    return replace(
        source,
        tensor_names=[name for name in source.tensor_names if name not in factors],
        load=load,
        load_many=load_many,
        load_fragments=load_fragments_with_folded_kv if source.load_fragments is not None else None,
    )

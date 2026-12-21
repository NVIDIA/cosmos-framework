# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Fail-loud branches of ``generate_spread`` that return before any Ray call."""

from __future__ import annotations

from typing import Any

import pytest

from cosmos_framework.posttrain.workers.sample_placement import generate_spread
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, ReplicaLanes

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _lanes() -> ReplicaLanes:
    def submit_fn(replica: int, method: str, args: tuple) -> list[Any]:
        raise AssertionError("a fail-loud branch must not submit")

    return ReplicaLanes(name="rollout", shape=(2, 1), submit_fn=submit_fn)


def test_generate_spread_rejects_stray_knobs() -> None:
    with pytest.raises(TypeError, match="forwards no generate knobs"):
        generate_spread(_lanes(), object(), 4, chunk_size=None, version=1, temperature=0.5)


def test_generate_spread_requires_the_weight_version() -> None:
    with pytest.raises(ValueError, match="requires the policy weight version"):
        generate_spread(_lanes(), object(), 4, chunk_size=None, version=None)


def test_generate_spread_requires_per_cell_prompt_sources() -> None:
    with pytest.raises(TypeError, match="needs per-cell prompt sources"):
        generate_spread(_lanes(), ["a", "b"], 4, chunk_size=None, version=1)


@pytest.mark.parametrize("shape", [(2, 2), (3, 1), (1, 2)])
def test_generate_spread_requires_one_single_rank_prompt_source_per_engine(shape: tuple[int, int]) -> None:
    # A multi-rank producer (e.g. (2, 2) on two engines) is refused like grouped routing refuses it,
    # rather than read only at rank 0, which would miss the other ranks' data or failures.
    cells = {(r, k): object() for r in range(shape[0]) for k in range(shape[1])}
    prompts = CollectiveHandle(cells, shape, getter=lambda ref: ref)
    with pytest.raises(ValueError, match="one single-rank prompt source per engine"):
        generate_spread(_lanes(), prompts, 4, chunk_size=None, version=1)

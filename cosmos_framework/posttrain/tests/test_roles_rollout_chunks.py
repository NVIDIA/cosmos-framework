# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The spread planner reproduces the frozen in-loop placement exactly."""

from __future__ import annotations

import hashlib

import pytest

from cosmos_framework.posttrain.roles.rollout.chunks import SampleChunk, plan_spread, sample_ranges


def _legacy_assign(
    sources: list[list[str]], group: int, engines: int, chunk_size: int | None, version: int
) -> tuple[list[list[SampleChunk]], list[list[int]], list[list[tuple[int, int]]]]:
    # Frozen copy of the a25a792ade5 loop in control/loop/chunk_dispatch.py with ref -> (source, position).
    ranges = sample_ranges(group, engines, chunk_size)
    chunks: list[list[SampleChunk]] = [[] for _ in range(engines)]
    inputs: list[list[tuple[int, int]]] = [[] for _ in range(engines)]
    counts = [[0] * engines for _ in range(engines)]
    seen: set[str] = set()
    first = 0
    for source, indexed in enumerate(sources):
        for position, prompt_id in enumerate(indexed):
            if not prompt_id or prompt_id in seen:
                raise ValueError(f"expected a unique nonempty prompt id, got {prompt_id!r}")
            seen.add(prompt_id)
            for i, (start, count) in enumerate(ranges):
                engine = (first + i) % engines
                chunks[engine].append(SampleChunk(prompt_id, start, count, version))
                inputs[engine].append((source, position))
                counts[engine][source] += count
            # Rotate the larger/partial ranges as well when a prompt spans every engine.
            first = (first + (len(ranges) % engines or 1)) % engines
    return chunks, counts, inputs


def _layouts(engines: int) -> list[list[int]]:
    return [
        [2] * engines,
        [0, 3] + [0] * (engines - 2),
        [1] + [0] * (engines - 1),
        [3, 1] + [2] * (engines - 2),
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_plan_spread_matches_legacy_assignment() -> None:
    for engines in range(2, 6):
        for group in range(1, 10):
            for chunk_size in [None, *range(1, group + 2)]:
                for layout in _layouts(engines):
                    sources = [[f"s{s}-{i}" for i in range(n)] for s, n in enumerate(layout)]
                    plan = plan_spread(sources, group=group, engines=engines, chunk_size=chunk_size, version=3)
                    chunks, counts, inputs = _legacy_assign(sources, group, engines, chunk_size, 3)
                    assert [[c for _, _, c in a] for a in plan.assignments] == chunks
                    assert plan.counts == tuple(tuple(row) for row in counts)
                    assert [[(s, p) for s, p, _ in a] for a in plan.assignments] == inputs
                    assert plan.ranges == tuple(sample_ranges(group, engines, chunk_size))


@pytest.mark.L0
@pytest.mark.CPU
def test_plan_spread_rejects_duplicate_and_empty_ids() -> None:
    with pytest.raises(ValueError, match="unique nonempty prompt id"):
        plan_spread([["a"], ["a"]], group=2, engines=2, chunk_size=None, version=0)
    with pytest.raises(ValueError, match="unique nonempty prompt id"):
        plan_spread([[""]], group=2, engines=2, chunk_size=None, version=0)


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_ranges_cover_each_sample_once() -> None:
    assert sample_ranges(32, 16, None) == [(i, 2) for i in range(0, 32, 2)]
    assert sample_ranges(7, 3, None) == [(0, 3), (3, 2), (5, 2)]
    assert sample_ranges(2, 16, None) == [(0, 1), (1, 1)]
    assert sample_ranges(7, 3, 4) == [(0, 4), (4, 3)]


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_chunk_seed_is_stable() -> None:
    expected = int.from_bytes(hashlib.blake2b(b"11\x007\x00p\x002", digest_size=8).digest(), "big") % (1 << 62)
    assert SampleChunk("p", 2, 3, 7).seed(11) == expected

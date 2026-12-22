# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A statically assigned range of siblings for a single vLLM request."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SampleChunk:
    prompt_id: str
    start: int
    count: int
    version: int

    def seed(self, base: int) -> int:
        # Distinct RNG streams for siblings on different engines, independent of completion order.
        data = f"{base}\0{self.version}\0{self.prompt_id}\0{self.start}".encode()
        return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big") % (1 << 62)


def sample_ranges(group: int, engines: int, chunk_size: int | None) -> list[tuple[int, int]]:
    """Return (start, count) for each sibling range. Automatic placement uses every available engine."""
    if chunk_size is not None:
        return [(i, min(chunk_size, group - i)) for i in range(0, group, chunk_size)]
    lanes = min(group, engines)
    width, extra = divmod(group, lanes)
    return [(i * width + min(i, extra), width + int(i < extra)) for i in range(lanes)]


@dataclass(frozen=True)
class SpreadPlan:
    """A pure spread placement: the sibling ranges, each engine's ordered assignments and per-source counts.

    Fields: ``ranges`` are the (start, count) sibling ranges; ``assignments[engine]`` is the ordered
    ``(source, position, chunk)`` list that engine generates; ``counts[engine][source]`` is the number of
    samples that engine produces for that source.
    """

    ranges: tuple[tuple[int, int], ...]
    # Per engine: ordered (source, position_in_source, chunk).
    assignments: tuple[tuple[tuple[int, int, SampleChunk], ...], ...]
    counts: tuple[tuple[int, ...], ...]  # counts[engine][source] = samples that engine produces for that source


def plan_spread(
    sources: Sequence[Sequence[str]], *, group: int, engines: int, chunk_size: int | None, version: int
) -> SpreadPlan:
    """Assign every sibling range of every prompt to an engine.

    This is the placement policy seam: pure, with no Ray or mesh handles. The realizer turns a plan into
    engine calls.
    """
    ranges = sample_ranges(group, engines, chunk_size)
    assignments: list[list[tuple[int, int, SampleChunk]]] = [[] for _ in range(engines)]
    counts = [[0] * len(sources) for _ in range(engines)]
    seen: set[str] = set()
    first = 0
    for source, prompt_ids in enumerate(sources):
        for position, prompt_id in enumerate(prompt_ids):
            if not prompt_id or prompt_id in seen:
                raise ValueError(f"expected a unique nonempty prompt id, got {prompt_id!r}")
            seen.add(prompt_id)
            for i, (start, count) in enumerate(ranges):
                engine = (first + i) % engines
                assignments[engine].append((source, position, SampleChunk(prompt_id, start, count, version)))
                counts[engine][source] += count
            # Rotate the larger/partial ranges as well when a prompt spans every engine.
            first = (first + (len(ranges) % engines or 1)) % engines
    return SpreadPlan(
        ranges=tuple(ranges),
        assignments=tuple(tuple(a) for a in assignments),
        counts=tuple(tuple(row) for row in counts),
    )

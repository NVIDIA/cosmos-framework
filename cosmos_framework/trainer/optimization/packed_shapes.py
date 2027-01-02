# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Local matrix layouts derived from DION2's final parameter batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cosmos_framework.trainer.optimization.dion2_with_aux_adamw import LogicalRowSplit


@dataclass(frozen=True)
class DenseLayout:
    shards: int
    actual: int
    capacity: int
    local: tuple[int, int]
    logical: tuple[tuple[int, int, int], ...]

    @classmethod
    def build(
        cls, shape: tuple[int, int], actual: int, shards: int, rank: int, split: LogicalRowSplit | None
    ) -> DenseLayout:
        """Match Shard(0) chunking, including a short final shard and ranks with no rows."""
        m, n = shape
        if min(m, n, actual, shards) < 1 or not 0 <= rank < shards:
            raise ValueError("Invalid dense layout")
        chunk = (m + shards - 1) // shards
        local = min(chunk, max(0, m - rank * chunk))
        width = (actual + shards - 1) // shards
        # NS sees complete matrices after redistribution. Equal Q/K/V or MLP parts
        # are stacked in their original order by _dion2_orthogonalize_dense_batch.
        if split is None:
            logical = ((width, m, n),)
        else:
            groups: dict[tuple[int, int], int] = {}
            for i in range(split.count):
                part = split.logical_shape(i, m if split.split_columns else n)
                groups[part] = groups.get(part, 0) + width
            logical = tuple((count, *part) for part, count in groups.items())
        return cls(shards, actual, shards * width, (local, n), logical)

    def matches(self, size: tuple[int, ...], capacity: int, actual: int) -> bool:
        return bool(self.local[0] and size == self.local and capacity == self.capacity and actual == self.actual)

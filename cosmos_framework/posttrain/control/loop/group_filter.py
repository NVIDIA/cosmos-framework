# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""GRPO group selection rules shared by Agent admission and single-turn queues."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, fields
from typing import Any, Self

REWARD_DROP_REASONS = frozenset({"all_zero", "all_one"})


def reward_filtered_stats(rewards: Iterable[float | None], reasons: Collection[str]) -> tuple[float, int]:
    """Count raw scores only when disabling the reward filters would have kept this group."""
    if not reasons or not REWARD_DROP_REASONS.issuperset(reasons):
        return 0.0, 0
    scores = [reward for reward in rewards if reward is not None]
    return sum(scores), len(scores)


@dataclass
class GroupFilterConfig:
    """Match all enabled rules before the caller applies the prompt's retry policy once."""

    min_group_size: int | None = None
    drop_all_zero: bool = False
    drop_all_one: bool = False

    def __post_init__(self) -> None:
        self.resolve_minimum(None)
        for key in ("drop_all_zero", "drop_all_one"):
            if type(getattr(self, key)) is not bool:
                raise TypeError(f"group_filter.{key} must be a boolean")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | Self) -> Self:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError("group_filter must be a mapping or GroupFilterConfig")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) != f.default}

    def resolve_minimum(self, legacy: int | None) -> int | None:
        """Accept the previous sibling key while preserving one effective minimum."""
        for size in (self.min_group_size, legacy):
            if size is not None and (type(size) is not int or size < 2):
                raise ValueError("group_filter.min_group_size must be an integer >= 2")
        if legacy is None:
            return self.min_group_size
        if self.min_group_size is not None and self.min_group_size != legacy:
            raise ValueError("Conflicting min_group_size and group_filter.min_group_size settings")
        return legacy

    @property
    def filters_rewards(self) -> bool:
        return self.drop_all_zero or self.drop_all_one

    def reasons(self, *, undersized: bool, rewards: Iterable[float | None]) -> tuple[str, ...]:
        """The usable row count and the scores in the training baseline can cover different members."""
        matches = ["incomplete"] if undersized else []
        if self.filters_rewards:
            scores = {score for score in rewards if score is not None}
            if self.drop_all_zero and scores == {0.0}:
                matches.append("all_zero")
            if self.drop_all_one and scores == {1.0}:
                matches.append("all_one")
        return tuple(matches)

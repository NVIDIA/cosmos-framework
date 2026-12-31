# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Rank-local frozen KL scores for a window of ordered segment packs."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Literal

import torch

from cosmos_framework.posttrain.schema.trajectory import RecordedSegment, Trajectory
from cosmos_framework.posttrain.utils.dist import run_rank_converged

_PackKey = tuple[tuple[str, RecordedSegment], ...]


def _key(batch: list[Trajectory]) -> _PackKey:
    parts: list[tuple[str, RecordedSegment]] = []
    for row in batch:
        (transition,) = row.transitions
        if transition.recorded is None:
            raise ValueError(f"row {row.id}: missing recorded segment for reference scoring")
        parts.append((row.id, transition.recorded))
    return tuple(parts)  # An empty rank still participates in both forwards.


class ReferenceLogprobWindow:
    """One score per selected token, never logits or a graph. Not π_old or checkpoint state.

    Dispatch strips the micro index. Match each slot against the admitted recording (including
    digest, exclusions and weight version), not just the number of tokens or the row's position.
    """

    def __init__(self, score: Callable[[list[Trajectory]], torch.Tensor]) -> None:
        self._score = score
        self._slots: deque[tuple[_PackKey, torch.Tensor | None]] = deque()
        self._phase: Literal["idle", "score", "replay"] = "idle"

    @property
    def active(self) -> bool:
        return self._phase != "idle"

    def begin(self) -> None:
        if self.active:
            raise RuntimeError("reference window already active")
        self._phase = "score"

    @torch.no_grad()
    def record(self, batch: list[Trajectory]) -> None:
        def prepare() -> _PackKey:
            if self._phase != "score":
                raise RuntimeError("reference scoring requires an open score pass")
            return _key(batch)

        key = run_rank_converged(prepare, "reference score slot")
        scores = self._score(batch)  # [K]
        count = sum(recorded.trained_tokens for _, recorded in key)
        if key and scores.shape != (count,):
            raise RuntimeError(f"reference returned {tuple(scores.shape)} for {count} tokens in {len(key)} rows")
        # A selected column can still own the entire projection's storage through its base.
        self._slots.append((key, scores.detach().clone() if key else None))

    def begin_replay(self, expected: int) -> None:
        if self._phase != "score" or len(self._slots) != expected:
            raise RuntimeError(f"reference pass has {len(self._slots)} slots, expected {expected} including probes")
        self._phase = "replay"

    def take(self, batch: list[Trajectory]) -> torch.Tensor | None:
        """Consume once, inside the objective's rank-converged input preflight."""
        if self._phase != "replay" or not self._slots:
            raise RuntimeError("missing reference scores for policy replay")
        key = _key(batch)
        expected = self._slots[0][0]
        if key != expected:
            raise RuntimeError(f"reference replay row mismatch: expected {expected}, got {key}")
        return self._slots.popleft()[1]

    def finish(self) -> None:
        if self._phase != "replay" or self._slots:
            raise RuntimeError(
                f"incomplete reference replay before optimizer step: {len(self._slots)} unconsumed slots"
            )
        self.clear()

    def clear(self) -> None:
        self._slots.clear()
        self._phase = "idle"

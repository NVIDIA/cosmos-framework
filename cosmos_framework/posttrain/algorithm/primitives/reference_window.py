# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Rank-local frozen KL scores for a window of single-segment training rows."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Literal

import torch

from cosmos_framework.posttrain.schema.trajectory import RecordedSegment, Trajectory
from cosmos_framework.posttrain.utils.dist import run_rank_converged

_RowKey = tuple[str, RecordedSegment] | None


def _key(batch: list[Trajectory]) -> _RowKey:
    if not batch:
        return None  # An empty rank still participates in both forwards.
    (row,) = batch
    (transition,) = row.transitions
    if transition.recorded is None:
        raise ValueError(f"row {row.id}: missing recorded segment for reference scoring")
    return row.id, transition.recorded


class ReferenceLogprobWindow:
    """One score per selected token, never logits or a graph. Not π_old or checkpoint state.

    Dispatch strips the micro index. Match each slot against the admitted recording (including
    digest, exclusions and weight version), not just the number of tokens or the row's position.
    """

    def __init__(self, score: Callable[[list[Trajectory]], torch.Tensor]) -> None:
        self._score = score
        self._slots: deque[tuple[_RowKey, torch.Tensor | None]] = deque()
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
        def prepare() -> _RowKey:
            if self._phase != "score":
                raise RuntimeError("reference scoring requires an open score pass")
            return _key(batch)

        key = run_rank_converged(prepare, "reference score slot")
        scores = self._score(batch)  # [K]
        if key is not None and scores.shape != (key[1].trained_tokens,):
            raise RuntimeError(
                f"row {key[0]}: reference returned {tuple(scores.shape)} for {key[1].trained_tokens} tokens"
            )
        # A selected column can still own the entire projection's storage through its base.
        self._slots.append((key, scores.detach().clone() if key is not None else None))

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

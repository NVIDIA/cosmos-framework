# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Agent GRPO and MOPD decisions shared by the synchronous draw and the async queue."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from cosmos_framework.posttrain.control.loop.group_filter import GroupFilterConfig

if TYPE_CHECKING:
    from cosmos_framework.posttrain.roles.env.agent_episodes import Admission

GroupDecision = Literal["keep", "drop", "retry"]


def training_score(manifest: dict) -> float | None:
    """Use only finite grader outputs, leaving the original verifier receipt untouched."""
    rewards = manifest.get("rewards") or {}
    score = manifest.get("primary_score")
    if rewards.get("infra_error") or rewards.get("grader_error") or manifest.get("harness_failure"):
        return None
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        return None
    return float(score)


def usable_count(verdicts: Sequence[Admission]) -> int:
    return sum(v.admitted and v.filtered is None and v.trained_rows > 0 for v in verdicts)


def group_decision(
    config: Any, verdicts: Sequence[Admission], retries: int, *, matched: list[str] | None = None
) -> GroupDecision:
    """Return one action per generation. Optionally report every rule that matched it."""
    if len(verdicts) != config.group_size:
        raise ValueError("Group does not cover every planned slot")
    if not all(v.admitted for v in verdicts):
        return "drop"  # A broken training contract is never a recoverable missing row.
    # MOPD without a threshold requires every slot, including its opt-in vision
    # placeholders. Ordinary sampling misses never satisfied that contract.
    if config.min_group_size is None:
        undersized = any(v.filtered not in (None, "invalid_tokens") for v in verdicts)
    else:
        undersized = usable_count(verdicts) < config.min_group_size
    filters: GroupFilterConfig | None = getattr(config, "group_filter", None)
    if filters is not None:
        reasons = filters.reasons(undersized=undersized, rewards=(v.effective_reward for v in verdicts))
        if matched is not None:
            matched.extend(reasons)
        rejected = bool(reasons)
    else:
        rejected = undersized
    if not rejected:
        return "keep"
    if config.unused_group_policy == "retry" and retries < config.max_group_retries:
        return "retry"
    return "drop"



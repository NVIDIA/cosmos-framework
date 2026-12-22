# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Freeze raw binary outcome facts while complete rollout groups are still local."""

from collections import defaultdict
from collections.abc import Callable

from cosmos_framework.posttrain.algorithm.annotators.advantage import (
    _group_reward_facts,
    _stamp_group_reward_facts,
)
from cosmos_framework.posttrain.algorithm.reward import RewardContractError
from cosmos_framework.posttrain.algorithm.reward.contract import _terminal_reward
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.schema.trajectory import FINISH_REASON_KEY

BINARY_GROUP_SIZE = "binary_group_size"
BINARY_GROUP_SUCCESSES = "binary_group_successes"
BINARY_GROUP_REVISION = "binary_group_revision"
BINARY_OUTCOME_REVISION = "binary-complete-group.v1"


def binary_outcomes(group_size: int) -> Callable[[list[Trajectory]], None]:
    """Annotate exact binary, single-turn, complete groups without writing advantages.

    A token-budget truncation is a failed answer, even if its prefix happens to
    parse. Its generated tokens remain eligible for the negative NFT loss.
    Validate the entire batch before mutating it; RewardWorker additionally owns
    rollback of reward/annotation changes if any later annotator fails.
    """
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:
        raise ValueError("binary outcome group_size must be an integer >= 2")

    def annotate(trajectories: list[Trajectory]) -> None:
        groups: dict[str, list[Trajectory]] = defaultdict(list)
        rewards: dict[str, float] = {}
        for trajectory in trajectories:
            if not trajectory.group_id or len(trajectory.transitions) != 1:
                raise RewardContractError("binary outcomes require identified single-transition groups")
            if trajectory.id in rewards:
                raise RewardContractError("binary outcome trajectory ids must be unique")
            reward = _terminal_reward(trajectory)
            if reward not in (0.0, 1.0):
                raise RewardContractError("binary outcomes require rewards exactly in {0, 1}")
            finish = trajectory.transitions[0].policy_info.get(FINISH_REASON_KEY)
            if finish not in ("stop", "length"):
                raise RewardContractError("binary outcomes require an explicit stop or length finish reason")
            rewards[trajectory.id] = 0.0 if finish == "length" else reward
            groups[trajectory.group_id].append(trajectory)
        if any(len(members) != group_size for members in groups.values()):
            raise RewardContractError("binary outcomes require complete groups before dispatch")
        for members in groups.values():
            values = [rewards[member.id] for member in members]
            _stamp_group_reward_facts(members, _group_reward_facts(values))
            for member in members:
                transition = member.transitions[0]
                assert transition.reward is not None
                transition.reward["final"] = rewards[member.id]
                transition.algo_extra.update(
                    {
                        BINARY_GROUP_SIZE: group_size,
                        BINARY_GROUP_SUCCESSES: int(sum(values)),
                        BINARY_GROUP_REVISION: BINARY_OUTCOME_REVISION,
                    }
                )

    return annotate

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""L0/CPU contracts for GRPO settings and their use in text objectives."""

from __future__ import annotations

import pytest

from cosmos_framework.posttrain.config.build import build_objective, build_reward_annotators
from cosmos_framework.posttrain.config.rl import GRPOConfig, GRPORefConfig
from cosmos_framework.posttrain.schema import FINAL_REWARD_KEY, ObsBundle, Status, Trajectory, Transition

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _anchored(**fields: object) -> GRPOConfig:
    return GRPOConfig(
        grpo_surrogate="clipped", kl_beta=0.001, ref=GRPORefConfig(build_ref=True, update_every=0), **fields
    )


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: GRPOConfig(grpo_surrogate="clipped", kl_value_clamp=10.0), "requires kl_beta>0"),
        (lambda: _anchored(kl_value_clamp=10.0, kl_coeff_clamp=5.0), "exclusive"),
        (lambda: _anchored(kl_value_clamp=0.0), "positive finite"),
        (lambda: GRPOConfig(trajectory_filter=["timeout", "oom"]), "distinct reasons"),
        (lambda: GRPOConfig(trajectory_filter=["timeout", "timeout"]), "distinct reasons"),
        (lambda: GRPOConfig(trajectory_selection="shortest"), "trajectory_selection"),
        (lambda: GRPOConfig(advantage_std_correction=2), "0 or 1"),
        (lambda: GRPOConfig(unbiased_advantage=True, advantage_std_correction=1), "never divides"),
    ],
)
def test_invalid_settings_are_refused_at_construction(make, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make()


@pytest.mark.parametrize(
    "fields",
    [{"trajectory_selection": "longest"}, {"trajectory_filter": ["timeout"]}],
)
def test_a_text_objective_refuses_the_agent_settings(fields: dict) -> None:
    with pytest.raises(ValueError, match="agent GRPO settings reach a text GRPO objective"):
        build_objective(GRPOConfig(grpo_surrogate="clipped", **fields), "unused")
    with pytest.raises(ValueError, match="agent GRPO settings reach a text GRPO objective"):
        build_objective(_anchored(kl_value_clamp=10.0), "unused")


def _group(rewards: list[float]) -> list[Trajectory]:
    return [
        Trajectory(
            transitions=[Transition(obs=ObsBundle(id="p"), step_idx=0, done=True, reward={FINAL_REWARD_KEY: reward})],
            id=f"t{index}",
            status=Status.COMPLETED,
            group_id="p",
        )
        for index, reward in enumerate(rewards)
    ]


def test_the_text_advantage_reads_the_std_correction() -> None:
    advantages = {}
    for correction in (0, 1):
        (annotator,) = build_reward_annotators(GRPOConfig(group_size=4, advantage_std_correction=correction), "unused")
        group = _group([1.0, 0.0, 0.0, 0.0])
        annotator(group)
        advantages[correction] = group[0].transitions[0].advantage
    # mean 1/4: population std sqrt(3)/4, sample std 1/2.
    assert advantages[0] == pytest.approx(0.75 / (3**0.5 / 4 + 1e-6))
    assert advantages[1] == pytest.approx(0.75 / (0.5 + 1e-6))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A frozen reference is read only when the recipe needs one: recorded rows carry, join and train without it."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from cosmos_framework.posttrain.algorithm.ppo.batch import prepare_ppo_row_targets, requires_reference
from cosmos_framework.posttrain.algorithm.ppo.losses import sampled_k3_kl
from cosmos_framework.posttrain.algorithm.ppo.row_objective import PROMPT_MEAN
from cosmos_framework.posttrain.algorithm.ppo.rows import row_scores
from cosmos_framework.posttrain.config.rl import PPOConfig
from cosmos_framework.posttrain.data.packer.agent_episode import load_segment
from cosmos_framework.posttrain.model.value import DenseValueModel
from cosmos_framework.posttrain.roles.critic import PPOCriticRole
from cosmos_framework.posttrain.roles.reference import PPOReferenceRole
from cosmos_framework.posttrain.roles.trainer.ppo import PPOPolicyTrainer
from cosmos_framework.posttrain.tests.helpers.ppo_rows import ToyCriticBase, ToyPolicy, admitted_rows, chain_plans

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

LAYOUT = {"A": [(chain_plans(True), 1.0)], "B": [(chain_plans(False), 0.0)]}


def _critic() -> PPOCriticRole:
    model = DenseValueModel(ToyCriticBase())
    return PPOCriticRole(
        model, torch.optim.SGD(model.parameters(), lr=0.0), recorded_rows=True, loss_reduction=PROMPT_MEAN
    )


def _policy(reference_kl_coef: float, **kwargs: float) -> PPOPolicyTrainer:
    model = ToyPolicy()
    return PPOPolicyTrainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.0),
        gamma=1.0,
        gae_lambda=1.0,
        reference_kl_coef=reference_kl_coef,
        recorded_rows=True,
        loss_reduction=PROMPT_MEAN,
        old_logprob_source="bypass",  # the recorded behavior logprobs are pi_old
        **kwargs,
    )


def test_the_kl_reward_or_the_jsd_term_needs_the_reference() -> None:
    assert not requires_reference(reference_kl_coef=0.0, jsd_coef=0.0)
    assert requires_reference(reference_kl_coef=0.01, jsd_coef=0.0)
    assert requires_reference(reference_kl_coef=0.0, jsd_coef=0.1)
    # Text PPO's own defaults keep reading a reference.
    defaults = PPOConfig()
    assert requires_reference(reference_kl_coef=defaults.reference_kl_coef, jsd_coef=defaults.jsd_coef)


def test_rows_without_a_reference_join_and_train_with_no_kl_term(tmp_path: Path) -> None:
    rows = admitted_rows(tmp_path, LAYOUT)
    targets = _policy(0.0).prepare_batch(list(_critic().predict(rows)))
    joined = [row_scores(trajectory) for trajectory in targets]
    assert all(reference is None for _row, _critic_score, reference, _targets in joined)
    for row, _critic_score, _reference, item in joined:
        last = row.row == row.rows - 1
        assert item.action_rewards == (0.0,) * (len(row.positions) - last) + ((row.terminal_reward,) if last else ())


def test_a_kl_reward_without_reference_logprobs_is_refused(tmp_path: Path) -> None:
    valued = list(_critic().predict(admitted_rows(tmp_path, LAYOUT)))
    with pytest.raises(ValueError, match="needs its reference logprobs"):
        _policy(0.05).prepare_batch(valued)
    with pytest.raises(ValueError, match="needs its reference logprobs"):
        prepare_ppo_row_targets([row_scores(t)[:3] for t in valued], gamma=1.0, gae_lambda=1.0, reference_kl_coef=0.05)


def test_a_reference_shapes_every_chain_reward_when_the_kl_reward_needs_it(tmp_path: Path) -> None:
    rows = admitted_rows(tmp_path, LAYOUT)
    reference_model = ToyPolicy(seed=7)
    referenced = PPOReferenceRole(reference_model, top_k=4, recorded_rows=True).score(rows)
    targets = _policy(0.05).prepare_batch(list(_critic().predict(list(referenced))))
    for trajectory in targets:
        row, _critic_score, reference, item = row_scores(trajectory)
        sequence = load_segment(row.recording)
        logp = torch.log_softmax(reference_model.full_logits(sequence.token_ids), dim=-1)  # [L,V]
        positions = torch.tensor(row.positions)  # [N]
        expected = logp[positions - 1, sequence.token_ids[positions]]  # [N]
        assert reference.action_logprobs == pytest.approx(expected.tolist(), abs=1e-6)
        shaped = -0.05 * sampled_k3_kl(
            torch.tensor(reference.action_logprobs, dtype=torch.float64),
            torch.tensor(row.old_logprobs, dtype=torch.float64),
        )  # [N]
        if row.row == row.rows - 1:
            shaped[-1] += row.terminal_reward
        assert item.action_rewards == pytest.approx(shaped.tolist(), abs=1e-12)


def test_recorded_rows_have_no_jsd_or_entropy_term() -> None:
    for kwargs in ({"jsd_coef": 0.1}, {"entropy_coef": 0.01}):
        with pytest.raises(ValueError, match="without entropy or JSD"):
            _policy(0.0, **kwargs)
    # The run's sampling temperature is no such term: the rows train at it (serving/sampling.py).
    assert _policy(0.0, temperature=0.7).objective.identity["temperature"] == 0.7

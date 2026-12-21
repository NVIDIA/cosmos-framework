# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU reference and analytical tests; no pretrained model or GPU required."""

import math

import pytest
import torch

from cosmos_framework.posttrain.algorithm.annotators.advantage import GROUP_REWARD_MEAN
from cosmos_framework.posttrain.algorithm.annotators.binary_outcome import (
    BINARY_GROUP_SIZE,
    BINARY_GROUP_SUCCESSES,
    binary_outcomes,
)
from cosmos_framework.posttrain.algorithm.primitives.language_nft import token_loss
from cosmos_framework.posttrain.algorithm.reward import RewardContractError
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory, Transition

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_hand_value_and_gradient_oracle(reward: float) -> None:
    delta = torch.tensor([-2.0, 0.0, 0.4, 11.0], dtype=torch.float64, requires_grad=True)  # [4]
    old = torch.zeros_like(delta, requires_grad=True)  # [4]
    rewards = torch.full_like(delta, reward)  # [4]
    p = torch.full_like(delta, 0.25, requires_grad=True)  # [4]
    losses = token_loss(delta, old, rewards, p)  # [4]
    losses.sum().backward()
    if reward:
        expected_loss = [1.5, 0.0, -0.3, -7.5]
        expected_grad = [-0.75, -0.75, -0.75, 0.0]
    else:
        expected_loss = [-0.75 * math.log((1 - 0.25 * math.exp(-2)) / 0.75), 0.0, 0.0, 0.0]
        expected_grad = [0.75 * 0.25 * math.exp(-2) / (1 - 0.25 * math.exp(-2)), 0.25, 0.25 * math.exp(0.4), 0.0]
    torch.testing.assert_close(losses, torch.tensor(expected_loss, dtype=torch.float64))
    torch.testing.assert_close(delta.grad, torch.tensor(expected_grad, dtype=torch.float64))
    assert old.grad is None and p.grad is None


def test_on_policy_mean_centered_gradient_not_standardized_advantage() -> None:
    current = torch.tensor([-3.0, -4.0, -2.0], requires_grad=True)  # [3]
    rewards = torch.tensor([1.0, 0.0, 0.0])  # [3]
    rates = torch.full_like(current, 1 / 3)  # [3]
    losses = token_loss(current, current.detach(), rewards, rates)  # [3]
    torch.testing.assert_close(losses, torch.zeros_like(losses))
    losses.sum().backward()
    torch.testing.assert_close(current.grad, rates - rewards)


def test_pinned_padded_reference_and_sharding() -> None:
    # Independent literal transcription of dp_actor.py at the revision in the
    # production module. Fixed inputs; CI never regenerates or downloads a golden.
    current = torch.tensor([[-2.0, -1.0, -4.0], [-0.2, -5.0, -3.0]], dtype=torch.float64, requires_grad=True)  # [2,3]
    old = torch.tensor([[-3.0, -0.5, -4.0], [-1.0, -3.0, -3.0]], dtype=torch.float64)  # [2,3]
    rewards = torch.tensor([[1.0], [0.0]], dtype=torch.float64).expand_as(current)  # [2,3]
    rates = torch.tensor([[0.01], [0.99]], dtype=torch.float64).expand_as(current)  # [2,3]
    ratio = torch.exp(torch.clamp(current - old, max=10))  # [2,3]
    p = torch.clamp(rates, min=0.02, max=0.98)  # [2,3]
    neg = (1 - p * ratio) / (1 - p)  # [2,3]
    floor = neg + (torch.clamp(neg, min=1) - neg).detach()  # [2,3]
    expected = (1 - p) * (-rewards * torch.log(ratio) - (1 - rewards) * torch.log(floor))  # [2,3]
    actual = token_loss(current.flatten(), old.flatten(), rewards.flatten(), rates.flatten())  # [6]
    torch.testing.assert_close(actual, expected.flatten())
    expected_grad = torch.autograd.grad(expected.sum() / 1000, current, retain_graph=True)[0]  # [2,3]
    actual_grad = torch.autograd.grad(actual.sum() / 1000, current)[0]  # [2,3]
    torch.testing.assert_close(actual_grad, expected_grad)
    pieces = [
        token_loss(c, b, r, p_)
        for c, b, r, p_ in zip(
            current.flatten().split([2, 0, 4]),
            old.flatten().split([2, 0, 4]),
            rewards.flatten().split([2, 0, 4]),
            rates.flatten().split([2, 0, 4]),
            strict=True,
        )
    ]
    torch.testing.assert_close(torch.cat(pieces), expected.flatten())


@pytest.mark.parametrize("rate", [0.0, 1.0, -0.1, float("nan")])
def test_reject_bad_or_tied_rate(rate: float) -> None:
    x = torch.zeros(1)  # [1]
    with pytest.raises(ValueError):
        token_loss(x, x, x, torch.full_like(x, rate))


def _trajectory(index: int, reward: float, finish: str = "stop") -> Trajectory:
    return Trajectory(
        id=str(index),
        group_id="prompt",
        transitions=[Transition(obs=ObsBundle(), reward={"final": reward}, policy_info={"finish_reason": finish})],
    )


def test_group_facts_are_frozen_before_dispatch_without_advantages() -> None:
    rows = [_trajectory(i, float(i == 0)) for i in range(4)]
    binary_outcomes(4)(rows)
    for row in rows:
        tr = row.transitions[0]
        assert tr.advantage is None
        assert tr.algo_extra[GROUP_REWARD_MEAN] == 0.25
        assert tr.algo_extra[BINARY_GROUP_SIZE] == 4
        assert tr.algo_extra[BINARY_GROUP_SUCCESSES] == 1
    assert rows[:1][0].transitions[0].algo_extra[GROUP_REWARD_MEAN] != 1.0


def test_truncation_is_failure_but_does_not_change_token_mask() -> None:
    rows = [_trajectory(0, 1.0, "length"), _trajectory(1, 1.0)]
    rows[0].transitions[0].mask = [True, True]
    binary_outcomes(2)(rows)
    assert rows[0].transitions[0].reward == {"final": 0.0}
    assert rows[0].transitions[0].mask == [True, True]
    assert rows[1].transitions[0].algo_extra[GROUP_REWARD_MEAN] == 0.5


@pytest.mark.parametrize("reward", [True, float("nan"), float("inf"), 0.5])
def test_binary_annotation_rejects_invalid_reward_atomically(reward: float) -> None:
    rows = [_trajectory(0, 0.0), _trajectory(1, reward)]
    with pytest.raises((RewardContractError, ValueError, TypeError)):
        binary_outcomes(2)(rows)
    assert rows[0].transitions[0].algo_extra == {}


def test_incomplete_group_is_rejected() -> None:
    with pytest.raises(RewardContractError, match="complete groups"):
        binary_outcomes(4)([_trajectory(0, 1.0)])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_likelihoods_are_rejected(dtype: torch.dtype) -> None:
    x = torch.zeros(1, dtype=dtype)  # [1]
    with pytest.raises(ValueError, match="dtype"):
        token_loss(x, x, x, torch.full_like(x, 0.98))


def test_underflow_fails_closed() -> None:
    current = torch.tensor([-1000.0])  # [1]
    with pytest.raises(ValueError, match="underflow"):
        token_loss(current, torch.zeros_like(current), torch.ones_like(current), torch.full_like(current, 0.5))


def test_negative_proxy_below_zero_has_live_straight_through_gradient() -> None:
    current = torch.tensor([-1.0], dtype=torch.float64, requires_grad=True)  # [1]
    old = torch.tensor([-1.0 - math.log(5)], dtype=torch.float64)  # [1]
    loss = token_loss(current, old, torch.zeros_like(current), torch.full_like(current, 0.25))  # [1]
    loss.sum().backward()
    assert loss.item() == 0.0
    assert current.grad.item() == pytest.approx(1.25)

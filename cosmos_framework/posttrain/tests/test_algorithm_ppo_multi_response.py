# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Multi-response PPO rows: one GAE over each episode's whole chain, however the episode splits into rows."""

from __future__ import annotations

import dataclasses
import random

import pytest
import torch

from cosmos_framework.posttrain.algorithm.ppo.batch import prepare_ppo_row_targets, prepare_ppo_training_batch
from cosmos_framework.posttrain.algorithm.ppo.gae import compute_gae
from cosmos_framework.posttrain.algorithm.ppo.losses import normalize_advantages, sampled_k3_kl
from cosmos_framework.posttrain.algorithm.ppo.records import CriticScore, PPOEpisode, ReferenceScore
from cosmos_framework.posttrain.algorithm.ppo.rows import (
    PPOResponse,
    PPOSequenceRow,
    RowCriticScore,
    RowReferenceScore,
    attach_row_overlays,
    row_batch_digest,
    row_digest,
    row_scores,
    row_to_trajectory,
)
from cosmos_framework.posttrain.schema import RecordedSegment

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# One episode's chain: three responses of 3, 2 and 4 actions.
LENGTHS = (3, 2, 4)


def _recording(name: str, version: int = 0) -> RecordedSegment:
    return RecordedSegment("/recorded", 0, "0" * 64, f"{name}-last", "s", name, 400, 40, version)


def _chain_values(seed: int) -> tuple[list[float], list[float]]:
    """V before every chain action, and each response's closing value."""
    rng = random.Random(seed)
    return [rng.uniform(-1, 1) for _ in range(sum(LENGTHS))], [rng.uniform(-1, 1) for _ in LENGTHS]


def _episode_rows(
    split: list[list[int]],
    *,
    episode: str = "e",
    group: str = "g",
    reward: float = 1.0,
    truncated: bool = False,
    seed: int = 0,
    gap: int = 7,
    prompt_tokens: int = sum(LENGTHS),
) -> list[tuple[PPOSequenceRow, RowCriticScore, RowReferenceScore]]:
    """The chain split into rows (``split``: each row's response indices), observations of ``gap`` tokens between
    responses, the old values of ``_chain_values(seed)`` and reference logprobs a fixed offset from behavior.
    ``prompt_tokens`` is M_p: the chain actions of every episode of the prompt in the batch."""
    values, closing = _chain_values(seed)
    starts = [sum(LENGTHS[:index]) for index in range(len(LENGTHS))]
    rows = []
    for number, members in enumerate(split):
        positions: list[int] = []
        responses = []
        position = 5
        for index in members:
            responses.append(PPOResponse(f"{episode}-r{index}", index, len(positions), LENGTHS[index]))
            positions += range(position, position + LENGTHS[index])
            position += LENGTHS[index] + gap
        chain = [starts[index] + offset for index in members for offset in range(LENGTHS[index])]
        old = tuple(-0.01 * (1 + c) for c in chain)
        row = PPOSequenceRow(
            row_id=f"{episode}/{number:03d}",
            episode_id=episode,
            group_id=group,
            row=number,
            rows=len(split),
            policy_version=0,
            recording=_recording(f"{episode}-{number}"),
            positions=tuple(positions),
            old_logprobs=old,
            responses=tuple(responses),
            excluded=(),
            terminal_reward=reward,
            terminated=not truncated,
            truncated=truncated,
            prompt_tokens=prompt_tokens,
        )
        critic = RowCriticScore(tuple(values[c] for c in chain), tuple(closing[index] for index in members))
        rows.append((row, critic, RowReferenceScore(tuple(value - 0.05 for value in old))))
    return rows


def _by_action(rows, targets) -> dict[tuple[str, int], tuple[float, float, float, float]]:
    """Targets keyed by (request id, action index within the response)."""
    out = {}
    for (row, _critic, _reference), item in zip(rows, targets, strict=True):
        for response in row.responses:
            for offset in range(response.length):
                index = response.start + offset
                out[(response.request_id, offset)] = (
                    item.action_rewards[index],
                    item.advantages[index],
                    item.returns[index],
                    item.value_advantages[index],
                )
    return out


def _reference_gae(
    *, gamma: float, gae_lambda: float, kl: float, truncated: bool, seed: int = 0, reward: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GAE over the flat chain: per-action rewards, raw advantages and returns."""
    values, closing = _chain_values(seed)
    count = sum(LENGTHS)
    old = torch.tensor([-0.01 * (1 + c) for c in range(count)], dtype=torch.float64)  # [N]
    rewards = -kl * sampled_k3_kl(old - 0.05, old) if kl else torch.zeros(count, dtype=torch.float64)  # [N]
    rewards[-1] += reward
    advantages, returns = compute_gae(
        rewards[None],
        torch.tensor([[*values, closing[-1]]], dtype=torch.float64),
        torch.ones((1, count), dtype=torch.bool),
        torch.tensor([not truncated]),
        torch.tensor([truncated]),
        gamma=gamma,
        gae_lambda=gae_lambda,
    )  # [1,N] x2
    return rewards, advantages[0], returns[0]


@pytest.mark.parametrize("gae_lambda", [0.0, 0.8, 1.0])
@pytest.mark.parametrize("gamma", [1.0, 0.9])
@pytest.mark.parametrize("truncated", [False, True], ids=["terminated", "truncated"])
def test_targets_are_one_gae_over_the_chain_whatever_the_row_split(
    gamma: float, gae_lambda: float, truncated: bool
) -> None:
    rewards, advantages, returns = _reference_gae(gamma=gamma, gae_lambda=gae_lambda, kl=0.05, truncated=truncated)
    normalized = normalize_advantages(advantages[None], torch.ones((1, advantages.numel()), dtype=torch.bool))[0]
    expected = {}
    for index, length in enumerate(LENGTHS):
        for offset in range(length):
            chain = sum(LENGTHS[:index]) + offset
            expected[(f"e-r{index}", offset)] = (rewards[chain], normalized[chain], returns[chain], advantages[chain])
    for split in ([[0, 1, 2]], [[0, 1], [2]], [[0], [1, 2]], [[0], [1], [2]]):
        rows = _episode_rows(split, truncated=truncated)
        # Rows arrive in any order: the rank shares of a batch concatenate in rank order.
        shuffled = list(reversed(rows))
        targets = prepare_ppo_row_targets(shuffled, gamma=gamma, gae_lambda=gae_lambda, reference_kl_coef=0.05)
        got = _by_action(shuffled, targets)
        assert set(got) == set(expected), split
        for key, values in expected.items():
            assert got[key] == pytest.approx(tuple(float(v) for v in values), abs=1e-12), (split, key)


def test_observations_between_responses_are_not_time_steps() -> None:
    near, far = (_episode_rows([[0, 1], [2]], gap=gap) for gap in (1, 50))
    targets = [prepare_ppo_row_targets(rows, gamma=0.9, gae_lambda=0.8, reference_kl_coef=0.0) for rows in (near, far)]
    assert _by_action(near, targets[0]) == _by_action(far, targets[1])


def test_the_terminal_reward_lands_once_on_the_chains_last_action() -> None:
    rows = _episode_rows([[0], [1, 2]], reward=0.75)
    targets = prepare_ppo_row_targets(rows, gamma=1.0, gae_lambda=1.0, reference_kl_coef=0.0)
    rewards = [value for item in targets for value in item.action_rewards]
    assert rewards == [0.0] * (sum(LENGTHS) - 1) + [0.75]
    # gamma = lambda = 1 without shaping: every action's return is the episode's reward, its raw advantage R - V.
    values, _closing = _chain_values(0)
    assert [value for item in targets for value in item.returns] == pytest.approx([0.75] * sum(LENGTHS))
    raw = [value for item in targets for value in item.value_advantages]
    assert raw == pytest.approx([0.75 - value for value in values])


def test_episodes_of_one_prompt_never_chain_into_each_other() -> None:
    alone = {
        name: _by_action(rows, prepare_ppo_row_targets(rows, gamma=0.9, gae_lambda=0.8, reference_kl_coef=0.0))
        for name, rows in (
            ("a", _episode_rows([[0, 1], [2]], episode="a", seed=1)),
            ("b", _episode_rows([[0], [1, 2]], episode="b", seed=2, reward=0.0)),
        )
    }
    # Together the prompt's two episodes hold twice the chain actions (M_p).
    both = _episode_rows([[0, 1], [2]], episode="a", seed=1, prompt_tokens=2 * sum(LENGTHS)) + _episode_rows(
        [[0], [1, 2]], episode="b", seed=2, reward=0.0, prompt_tokens=2 * sum(LENGTHS)
    )
    together = _by_action(both, prepare_ppo_row_targets(both, gamma=0.9, gae_lambda=0.8, reference_kl_coef=0.0))
    for name in ("a", "b"):
        for key, (reward, _advantage, returned, raw) in alone[name].items():
            # Normalization is batch-wide; the rewards, returns and raw advantages are the episode's own.
            assert together[key][0] == reward and together[key][2:] == pytest.approx((returned, raw), abs=1e-12)


def test_single_response_rows_reproduce_text_ppo_targets() -> None:
    """The text PPO episode is the one-row, one-response case: identical targets, bit for bit."""
    episodes, references, critics, rows = [], [], [], []
    for index, (old, values, ref, reward) in enumerate(
        [
            ((-1.25, -0.75, -0.5), (0.4, 0.5, 0.6, 0.7), (-1.0, -0.5, -0.4), 1.0),
            ((-0.3, -2.0, -0.1), (0.1, -0.2, 0.3, 0.0), (-0.2, -1.5, -0.3), 0.0),
        ]
    ):
        episode = PPOEpisode(
            episode_id=f"e{index}",
            policy_version=0,
            rendered_prompt="p",
            prompt_token_ids=(5, 6, 7),
            action_token_ids=(2, 3, 4),
            action_mask=(True, True, True),
            terminated=True,
            truncated=False,
            old_logprobs=old,
            terminal_reward=reward,
        )
        identity = {
            name: getattr(episode, name)
            for name in (
                "episode_id",
                "policy_version",
                "rendered_prompt",
                "prompt_token_ids",
                "action_token_ids",
                "action_mask",
                "media",
            )
        }
        episodes.append(episode)
        references.append(
            ReferenceScore(
                **identity,
                action_logprobs=ref,
                support_token_ids=((0,),) * 3,
                support_probabilities=((0.5,),) * 3,
                residual_probabilities=(0.5,) * 3,
            )
        )
        critics.append(CriticScore(**identity, values=values))
        row = PPOSequenceRow(
            row_id=f"e{index}/000",
            episode_id=f"e{index}",
            group_id=f"g{index}",
            row=0,
            rows=1,
            policy_version=0,
            recording=_recording(f"e{index}"),
            positions=(3, 4, 5),
            old_logprobs=old,
            responses=(PPOResponse(f"e{index}-r", 0, 0, 3),),
            excluded=(),
            terminal_reward=reward,
            terminated=True,
            truncated=False,
            prompt_tokens=3,
        )
        rows.append((row, RowCriticScore(values[:3], values[3:]), RowReferenceScore(ref)))
    text = prepare_ppo_training_batch(episodes, references, critics, gamma=0.99, gae_lambda=0.9, reference_kl_coef=0.05)
    recorded = prepare_ppo_row_targets(rows, gamma=0.99, gae_lambda=0.9, reference_kl_coef=0.05)
    for expected, got in zip(text, recorded, strict=True):
        for name in ("action_rewards", "advantages", "returns", "value_advantages"):
            assert getattr(got, name) == getattr(expected, name), name


def test_a_row_travels_as_one_transition_and_keeps_its_identity() -> None:
    rows = _episode_rows([[0, 1], [2]])
    trajectories = [row_to_trajectory(row) for row, _critic, _reference in rows]
    scored = attach_row_overlays(trajectories[0], critic=rows[0][1])
    assert row_scores(scored) == (rows[0][0], rows[0][1], None, None)
    # Overlays never change a row's identity, and a batch's identity is its rows', in any order.
    assert row_digest(scored) == row_digest(trajectories[0])
    assert row_batch_digest(trajectories) == row_batch_digest(list(reversed(trajectories)))
    with pytest.raises(ValueError, match="do not align"):
        attach_row_overlays(trajectories[0], critic=rows[1][1])


def _edit(rows, number: int, **changes):
    row, critic, reference = rows[number]
    rows[number] = (dataclasses.replace(row, **changes), critic, reference)
    return rows


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        pytest.param(
            lambda rows: [(rows[0][0], RowCriticScore(rows[0][1].values[:-1], rows[0][1].bootstraps), rows[0][2])]
            + rows[1:],
            "critic values do not align",
            id="values-misaligned",
        ),
        pytest.param(
            lambda rows: _edit(rows, 1, responses=(PPOResponse("e-r2", 3, 0, LENGTHS[2]),)),
            "is step 3, not 2",
            id="missing-step",
        ),
        pytest.param(
            lambda rows: _edit(rows, 1, responses=(PPOResponse("e-r2", 1, 0, LENGTHS[2]),)),
            "is step 1, not 2",
            id="one-request-in-two-rows",
        ),
        pytest.param(lambda rows: rows[:1], "rows \\[0\\] of 2", id="missing-row"),
        pytest.param(lambda rows: _edit(rows, 1, terminal_reward=0.0), "disagree", id="episode-facts-disagree"),
    ],
)
def test_a_chain_that_does_not_line_up_is_refused(corrupt, message: str) -> None:
    rows = corrupt(_episode_rows([[0, 1], [2]]))
    with pytest.raises(ValueError, match=message):
        prepare_ppo_row_targets(rows, gamma=1.0, gae_lambda=1.0, reference_kl_coef=0.0)

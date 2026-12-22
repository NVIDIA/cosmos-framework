# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Recorded-row PPO objectives: one forward per row, every prompt weighs the same, and neither the episodes'
split into rows nor the rows' split over data-parallel ranks changes the window's loss or gradient."""

from __future__ import annotations

import dataclasses
import json
import traceback
from pathlib import Path

import pytest
import torch

from cosmos_framework.posttrain.algorithm.ppo.batch import ppo_row_minibatches, prepare_ppo_row_targets
from cosmos_framework.posttrain.algorithm.ppo.row_objective import (
    PROMPT_MEAN,
    TOKEN_MEAN,
    make_ppo_row_policy_objective,
    make_ppo_row_value_objective,
    materialize_row,
)
from cosmos_framework.posttrain.algorithm.ppo.rows import (
    RowCriticScore,
    attach_row_overlays,
    row_scores,
    row_to_trajectory,
    trajectory_to_row,
)
from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM
from cosmos_framework.posttrain.data.packer.agent_episode import load_segment
from cosmos_framework.posttrain.model.value import DenseValueModel
from cosmos_framework.posttrain.roles.env.agent_episodes import AttemptRecord
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import TRAIN_SAMPLING
from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group, run_spawned_ranks
from cosmos_framework.posttrain.tests.helpers.ppo_rows import (
    ToyCriticBase,
    ToyPolicy,
    chain_plans,
    rows_of,
    write_tasks,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

CLIP = 0.2
# Task A's episodes are recorded in two segments and in one; task B's in one: prompts still weigh the same.
LAYOUT = {
    "A": [(chain_plans(True), 1.0), (chain_plans(False), 0.0)],
    "B": [(chain_plans(False), 0.0), (chain_plans(False), 1.0)],
}


def _scored(rows: list[Trajectory], value: float = 0.25) -> list[Trajectory]:
    """Rows with constant old values and their fixed targets (gamma = lambda = 1)."""
    valued = []
    for trajectory in rows:
        row = row_scores(trajectory)[0]
        critic = RowCriticScore((value,) * len(row.positions), (value,) * len(row.responses))
        valued.append(attach_row_overlays(trajectory, critic=critic))
    joined = [row_scores(trajectory) for trajectory in valued]
    targets = prepare_ppo_row_targets(
        [(row, critic, None) for row, critic, _reference, _targets in joined],
        gamma=1.0,
        gae_lambda=1.0,
        reference_kl_coef=0.0,
    )
    return [attach_row_overlays(trajectory, targets=item) for trajectory, item in zip(valued, targets, strict=True)]


def _window(objective, model: torch.nn.Module, rows: list[Trajectory]) -> torch.Tensor:
    """One process's optimizer window: the accumulated numerators over the summed masses."""
    numerators, weights = [], []
    for row in rows:
        loss, metrics = objective(model, [row])
        numerators.append(loss * metrics[OBJECTIVE_WEIGHT_SUM])
        weights.append(metrics[OBJECTIVE_WEIGHT_SUM])
    return torch.stack(numerators).sum() / sum(weights)


def _prompt_mean(token_losses: dict[str, list[tuple[torch.Tensor, int]]]) -> torch.Tensor:
    """(1/P) Σ_p Σ_t ℓ_t / M_p."""
    return sum(sum(loss.sum() for loss, _m in items) / items[0][1] for items in token_losses.values()) / len(
        token_losses
    )


def _policy_reference(model: ToyPolicy, rows: list[Trajectory], temperature: float = 1.0) -> torch.Tensor:
    """The clipped surrogate written out from full-sequence logits at ``temperature``."""
    by_prompt: dict[str, list[tuple[torch.Tensor, int]]] = {}
    for trajectory in rows:
        row, _critic, _reference, targets = row_scores(trajectory)
        sequence = load_segment(row.recording)
        logp = torch.log_softmax(model.full_logits(sequence.token_ids) / temperature, dim=-1)  # [L,V]
        positions = torch.tensor(row.positions)  # [N]
        ratio = torch.exp(logp[positions - 1, sequence.token_ids[positions]] - torch.tensor(row.old_logprobs))
        advantage = torch.tensor(targets.advantages)  # [N]
        loss = -torch.minimum(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage)  # [N]
        by_prompt.setdefault(row.group_id, []).append((loss, row.prompt_tokens))
    return _prompt_mean(by_prompt)


def _value_reference(model: DenseValueModel, rows: list[Trajectory]) -> torch.Tensor:
    """The clipped value loss written out from the base's last hidden state."""
    by_prompt: dict[str, list[tuple[torch.Tensor, int]]] = {}
    for trajectory in rows:
        row, critic, _reference, targets = row_scores(trajectory)
        sequence = load_segment(row.recording)
        values = model.value_head(model.base_model.hidden(sequence.token_ids)).squeeze(-1)  # [L]
        current = values[torch.tensor(row.positions) - 1].double()  # [N]
        old, returns = torch.tensor(critic.values).double(), torch.tensor(targets.returns).double()  # [N]
        clipped = old + (current - old).clamp(-CLIP, CLIP)  # [N]
        loss = torch.maximum(0.5 * (current - returns).square(), 0.5 * (clipped - returns).square())  # [N]
        by_prompt.setdefault(row.group_id, []).append((loss, row.prompt_tokens))
    return _prompt_mean(by_prompt)


def _critic() -> DenseValueModel:
    model = DenseValueModel(ToyCriticBase())
    with torch.no_grad():  # a non-zero head, so the base's gradient is not identically zero
        model.value_head.weight.copy_(torch.linspace(-0.5, 0.5, model.value_head.weight.numel()).reshape(1, -1))
    return model


def _grads(model: torch.nn.Module) -> list[torch.Tensor]:
    return [parameter.grad.clone() for parameter in model.parameters() if parameter.grad is not None]


@pytest.mark.parametrize("role", ["policy", "value"])
def test_window_loss_and_gradient_are_prompt_mean_token_mean(tmp_path: Path, role: str) -> None:
    rows = _scored(rows_of(write_tasks(tmp_path, LAYOUT)))
    if role == "policy":
        model, objective = (
            ToyPolicy(),
            make_ppo_row_policy_objective(
                policy_clip=CLIP, loss_reduction=PROMPT_MEAN, old_logprob_source="bypass", temperature=1.0
            ),
        )
        reference = _policy_reference
    else:
        model = _critic()
        objective = make_ppo_row_value_objective(value_clip=CLIP, value_coef=1.0, loss_reduction=PROMPT_MEAN)
        reference = _value_reference
    window = _window(objective, model, rows)
    window.backward()
    replayed = _grads(model)
    model.zero_grad()
    direct = reference(model, rows)
    direct.backward()
    assert window.item() == pytest.approx(direct.item(), rel=1e-6)
    for got, expected in zip(replayed, _grads(model), strict=True):
        torch.testing.assert_close(got, expected.to(got.dtype), rtol=1e-5, atol=1e-7)
    # Reverse control: a mean per row would weigh task A's 3- and 4-action segments like whole episodes.
    per_row = []
    for row in rows:
        loss, metrics = objective(model, [row])
        per_row.append(loss.item() * metrics[OBJECTIVE_WEIGHT_SUM] / metrics["ppo_valid_tokens"])
    assert sum(per_row) / len(per_row) != pytest.approx(direct.item(), rel=1e-3)


@pytest.mark.parametrize("temperature", [0.7, 1.0, 1.3])
def test_the_policy_window_scores_at_the_sampling_temperature(tmp_path: Path, temperature: float) -> None:
    sampling = {**TRAIN_SAMPLING, "temperature": temperature}
    rows = _scored(rows_of(write_tasks(tmp_path, LAYOUT, sampling=sampling), temperature=temperature))
    model = ToyPolicy()
    objective = make_ppo_row_policy_objective(
        policy_clip=CLIP, loss_reduction=PROMPT_MEAN, old_logprob_source="bypass", temperature=temperature
    )
    window = _window(objective, model, rows)
    window.backward()
    replayed = _grads(model)
    model.zero_grad()
    direct = _policy_reference(model, rows, temperature)
    direct.backward()
    assert window.item() == pytest.approx(direct.item(), rel=1e-6)
    for got, expected in zip(replayed, _grads(model), strict=True):
        torch.testing.assert_close(got, expected.to(got.dtype), rtol=1e-5, atol=1e-7)
    if temperature != 1.0:  # reverse control: the untempered surrogate is another loss
        assert _policy_reference(model, rows).item() != pytest.approx(direct.item(), rel=1e-5)


def test_token_mean_weighs_every_action_alike(tmp_path: Path) -> None:
    rows = _scored(rows_of(write_tasks(tmp_path, LAYOUT)))
    model = ToyPolicy()
    objective = make_ppo_row_policy_objective(
        policy_clip=CLIP, loss_reduction=TOKEN_MEAN, old_logprob_source="bypass", temperature=1.0
    )
    total, count = 0.0, 0
    for row in rows:
        loss, metrics = objective(model, [row])
        total += loss.item() * metrics[OBJECTIVE_WEIGHT_SUM]
        count += metrics["ppo_valid_tokens"]
    assert _window(objective, model, rows).item() == pytest.approx(total / count, rel=1e-6)
    # With equal episode lengths the two reductions differ only through M_p: here every prompt has 14 actions.
    prompt_mean = make_ppo_row_policy_objective(
        policy_clip=CLIP, loss_reduction=PROMPT_MEAN, old_logprob_source="bypass", temperature=1.0
    )
    assert _window(prompt_mean, model, rows).item() == pytest.approx(total / count, rel=1e-6)


def test_the_row_split_of_an_episode_does_not_change_the_window(tmp_path: Path) -> None:
    model = ToyPolicy()
    objective = make_ppo_row_policy_objective(
        policy_clip=CLIP, loss_reduction=PROMPT_MEAN, old_logprob_source="bypass", temperature=1.0
    )
    windows = {}
    for split in (False, True):
        layout = {"A": [(chain_plans(split), 1.0), (chain_plans(split), 0.0)]}
        rows = _scored(rows_of(write_tasks(tmp_path / str(split), layout)))
        model.zero_grad()
        window = _window(objective, model, rows)
        window.backward()
        windows[split] = (window.item(), _grads(model), len(rows))
    assert windows[False][2] == 2 and windows[True][2] == 4
    assert windows[False][0] == pytest.approx(windows[True][0], rel=1e-6)
    for whole, split in zip(windows[False][1], windows[True][1], strict=True):
        torch.testing.assert_close(whole, split, rtol=1e-5, atol=1e-7)


def test_a_probe_forward_carries_no_weight(tmp_path: Path) -> None:
    model = ToyPolicy()
    objective = make_ppo_row_policy_objective(
        policy_clip=CLIP, loss_reduction=PROMPT_MEAN, old_logprob_source="bypass", temperature=1.0
    )
    loss, metrics = objective(model, [])
    loss.backward()
    assert loss.item() == 0.0 and metrics[OBJECTIVE_WEIGHT_SUM] == 0.0 and metrics["ppo_rows"] == 0
    assert all(float(grad.abs().sum()) == 0.0 for grad in _grads(model))
    assert model.calls == [(1, 2)]
    critic = _critic()
    value_loss, value_metrics = make_ppo_row_value_objective(
        value_clip=CLIP, value_coef=1.0, loss_reduction=PROMPT_MEAN
    )(critic, [])
    value_loss.backward()
    assert value_loss.item() == 0.0 and value_metrics[OBJECTIVE_WEIGHT_SUM] == 0.0


def test_a_row_must_replay_sampled_tokens_and_their_recorded_logprobs(tmp_path: Path) -> None:
    (row,) = [trajectory_to_row(t) for t in rows_of(write_tasks(tmp_path, {"A": [(chain_plans(False), 1.0)]}))]
    assert row.positions == (3, 4, 5, 7, 8, 9, 10)
    assert materialize_row(row_to_trajectory(row)).actions.tolist() == [10, 11, 12, 13, 14, 15, 16]
    # Position 6 holds the observation token 6, which the policy never sampled.
    moved = dataclasses.replace(row, positions=(3, 4, 5, 6, 8, 9, 10))
    with pytest.raises(ValueError, match="not a token the policy sampled"):
        materialize_row(row_to_trajectory(moved))
    shifted = dataclasses.replace(row, old_logprobs=(row.old_logprobs[0] - 0.5, *row.old_logprobs[1:]))
    with pytest.raises(ValueError, match="behavior logprobs differ"):
        materialize_row(row_to_trajectory(shifted))


def _dp_worker(rank: int, world: int, rendezvous: str, queue, root: str, role: str) -> None:
    import torch.distributed as dist

    try:
        init_gloo_process_group(rank, world, rendezvous)
        attempts = [AttemptRecord(**item) for item in json.loads((Path(root) / "attempts.json").read_text())]
        rows = _scored(rows_of(attempts))
        if role == "policy":
            model = ToyPolicy()
            objective = make_ppo_row_policy_objective(
                policy_clip=CLIP, loss_reduction=PROMPT_MEAN, old_logprob_source="bypass", temperature=1.0
            )
        else:
            model = _critic()
            objective = make_ppo_row_value_objective(value_clip=CLIP, value_coef=1.0, loss_reduction=PROMPT_MEAN)
        (minibatch,) = ppo_row_minibatches(rows, epochs=1, num_minibatches=1, seed=3, dp_rank=rank, dp_world=world)
        by_id = {row.id: row for row in rows}
        masses = []
        for micro in minibatch.microbatches:
            # The trainer's TOKEN_SUM accumulation: each call's loss times its DP-mean mass is its numerator.
            loss, metrics = objective(model, [by_id[row_id] for row_id in micro])
            (loss * metrics[OBJECTIVE_WEIGHT_SUM]).backward()
            masses.append(metrics[OBJECTIVE_WEIGHT_SUM])
        grads = []
        for parameter in model.parameters():
            if parameter.grad is None:
                continue
            dist.all_reduce(parameter.grad)  # FSDP's gradient mean over the data-parallel ranks
            grads.append((parameter.grad / world / sum(masses)).tolist())
        queue.put(
            (
                rank,
                {
                    "grads": grads,
                    "forwards": len(minibatch.microbatches),
                    "rows": sum(map(bool, minibatch.microbatches)),
                },
            )
        )
    except BaseException:
        queue.put((rank, {"worker_error": traceback.format_exc()}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("role", ["policy", "value"])
def test_the_rank_split_of_a_window_does_not_change_its_gradient(tmp_path: Path, role: str) -> None:
    # Three prompts of two episodes in 9 rows: the two ranks receive 5 and 4, and the short one walks a probe.
    layout = {**LAYOUT, "C": [(chain_plans(True), 1.0), (chain_plans(True), 1.0)]}
    attempts = write_tasks(tmp_path, layout)
    (tmp_path / "attempts.json").write_text(json.dumps([dataclasses.asdict(attempt) for attempt in attempts]))
    rows = _scored(rows_of(attempts))
    model = ToyPolicy() if role == "policy" else _critic()
    objective = (
        make_ppo_row_policy_objective(
            policy_clip=CLIP, loss_reduction=PROMPT_MEAN, old_logprob_source="bypass", temperature=1.0
        )
        if role == "policy"
        else make_ppo_row_value_objective(value_clip=CLIP, value_coef=1.0, loss_reduction=PROMPT_MEAN)
    )
    _window(objective, model, rows).backward()
    expected = _grads(model)
    results = run_spawned_ranks(
        _dp_worker,
        world_size=2,
        rendezvous_path=tmp_path / "rendezvous",
        args=(str(tmp_path), role),
        timeout_seconds=120,
    )
    assert results[0]["forwards"] == results[1]["forwards"] == 5
    assert sorted((results[0]["rows"], results[1]["rows"])) == [4, 5] and len(rows) == 9
    for rank in (0, 1):
        for got, want in zip(results[rank]["grads"], expected, strict=True):
            torch.testing.assert_close(torch.tensor(got, dtype=want.dtype), want, rtol=1e-5, atol=1e-7)

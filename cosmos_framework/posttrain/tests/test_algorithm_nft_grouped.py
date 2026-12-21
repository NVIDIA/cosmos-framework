# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Independent mathematical and full-window contracts for grouped velocity NFT."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.posttrain.algorithm.annotators.advantage import distributed_group_relative
from cosmos_framework.posttrain.algorithm.nft import NFTObjectiveConfig, make_objective, nft_loss_terms
from cosmos_framework.posttrain.config.nft_batch import NFTBatchConfig
from cosmos_framework.posttrain.entrypoints.nft import _aggregate_advantage_window
from cosmos_framework.posttrain.roles.trainer.diffusion import DiffusionTrainer
from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group
from cosmos_framework.posttrain.tests.helpers.grouped_nft import DetachedNFTToy, grouped_trajectories


@pytest.mark.L0
@pytest.mark.CPU
def test_detached_velocity_loss_has_reward_signed_gradient_not_mse_gradient() -> None:
    prediction = torch.tensor([[0.2, 0.8], [-0.3, 0.9], [0.5, -0.7]], requires_grad=True)  # [B,D]
    target = torch.tensor([[0.1, -0.2], [0.4, 0.3], [-0.2, 0.5]])  # [B,D]
    advantages = torch.tensor([-5.0, 0.0, 5.0])  # [B]
    loss, _ = nft_loss_terms(
        x0=torch.zeros_like(prediction),
        x_t=torch.zeros_like(prediction),
        t_effective=torch.ones(3, 1),
        v_policy=prediction,
        v_old=prediction.detach(),
        v_ref=None,
        advantages=advantages,
        target_velocity=target,
        config=NFTObjectiveConfig(kl_beta=0, policy_loss_scale=1, loss_type="velocity"),
    )
    loss.backward()
    expected = 2 * (advantages / 5)[:, None] * (prediction.detach() - target) / prediction.numel()  # [B,D]
    torch.testing.assert_close(prediction.grad, expected)
    torch.testing.assert_close(loss.detach(), (prediction.detach() - target).square().mean())


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("fail_draw", [0, 13])
def test_grouped_window_matches_full_sample_mean_and_rejects_late_nan(fail_draw: int) -> None:
    plan = NFTBatchConfig(ranks_per_group=1, local_rollouts=6, timestep_samples=10, loss_microbatch_size=4).resolve(
        world_size=1,
        group_size=6,
    )
    assert plan.chunk_sizes == (4, 2) and plan.backward_calls == 20
    config = NFTObjectiveConfig(kl_beta=0, policy_loss_scale=1, loss_type="velocity")
    model = DetachedNFTToy(fixed_noise=True, fail_draw=fail_draw)
    reference = DetachedNFTToy(fixed_noise=True)
    before = {key: value.clone() for key, value in model.net.state_dict().items()}
    trainer = DiffusionTrainer(
        model, make_objective(config, batch_plan=plan), torch.optim.SGD(model.net.parameters(), lr=0.01), grad_accum=20
    )
    ref_trainer = DiffusionTrainer(
        reference, make_objective(config), torch.optim.SGD(reference.net.parameters(), lr=0.01)
    )
    batch = grouped_trajectories(0, ranks_per_group=1)
    result = trainer.train_window(batch, microbatch_size=4, repeats=10)
    assert model.net_old is None and model.net_ref is None
    if fail_draw:
        assert result["optim/update_outcome"] == "skipped"
        assert trainer.iteration() == 0 and len(model.draw_sizes) == fail_draw
        for key, tensor in model.net.state_dict().items():
            torch.testing.assert_close(tensor, before[key], rtol=0, atol=0)
    else:
        reference_result = ref_trainer.train(batch)
        assert result["optim/update_outcome"] == "applied" and trainer.iteration() == 1
        assert model.draw_sizes == [4] * 10 + [2] * 10
        for actual, expected in zip(model.net.parameters(), reference.net.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        assert result["train/loss_avg"] == pytest.approx(reference_result["train/loss_avg"], rel=1e-6)


def _grouped_worker(rank: int, world_size: int, rendezvous: str, bad_rank: bool) -> None:
    init_gloo_process_group(rank, world_size, rendezvous)
    try:
        batch = grouped_trajectories(rank)
        if bad_rank and rank == 3:
            batch.pop()
        estimator = distributed_group_relative(group_size=12, correction=0, eps=1e-4, ranks_per_group=2)
        if bad_rank:
            with pytest.raises(RuntimeError, match="missing or extra rank-local members"):
                estimator(batch)
            return
        estimator(batch)
        expected = torch.arange(12, dtype=torch.float32)  # [G]
        expected = (expected - expected.mean()) / (expected.std(correction=0) + 1e-4)
        actual = torch.tensor([item.transitions[0].advantage for item in batch])  # [G_local]
        torch.testing.assert_close(actual, expected[(rank % 2) * 6 : (rank % 2 + 1) * 6])
        metrics = _aggregate_advantage_window([estimator.metrics()])
        assert metrics["rollout/reward_group_informative"] == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
@pytest.mark.parametrize("bad_rank", [False, True])
def test_two_reward_groups_are_independent_and_fail_rank_convergently(tmp_path: Path, bad_rank: bool) -> None:
    mp.spawn(_grouped_worker, args=(4, str(tmp_path / "rendezvous"), bad_rank), nprocs=4, join=True)


def _full_epoch_std_worker(rank: int, world_size: int, rendezvous: str) -> None:
    init_gloo_process_group(rank, world_size, rendezvous)
    try:
        batch = grouped_trajectories(rank)
        estimator = distributed_group_relative(
            group_size=12,
            correction=0,
            eps=1e-4,
            ranks_per_group=2,
            advantage_std_type="std_full_epoch",
        )
        estimator(batch)
        rewards = torch.arange(24, dtype=torch.float32)  # [W*G_local]
        group_start = (rank // 2) * 12
        group = rewards[group_start : group_start + 12]  # [G]
        expected = (group - group.mean()) / (rewards.std(correction=0) + 1e-4)  # [G]
        local_start = (rank % 2) * 6
        actual = torch.tensor([item.transitions[0].advantage for item in batch])  # [G_local]
        torch.testing.assert_close(actual, expected[local_start : local_start + 6])
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
def test_full_epoch_std_uses_one_global_update_scale_with_per_prompt_means(tmp_path: Path) -> None:
    mp.spawn(_full_epoch_std_worker, args=(4, str(tmp_path / "rendezvous")), nprocs=4, join=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_explicit_local_reward_group_needs_no_process_group() -> None:
    batch = grouped_trajectories(0, local=6, ranks_per_group=1)
    estimator = distributed_group_relative(group_size=6, correction=0, ranks_per_group=1)
    estimator(batch)
    assert _aggregate_advantage_window([estimator.metrics()])["rollout/reward_group_informative"] == 1

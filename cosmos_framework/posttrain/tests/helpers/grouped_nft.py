# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Small real detached-velocity model for grouped NFT integration tests."""

from __future__ import annotations

import torch

from cosmos_framework.posttrain.model.protocol import FlowCondition, FlowConditionMask, NFTVelocityPredictions
from cosmos_framework.posttrain.schema import (
    WFM_CONDITIONING_KEY,
    ObsBundle,
    Status,
    Trajectory,
    Transition,
    WFMConditioningInput,
)
from cosmos_framework.posttrain.tests.helpers.toy_model import ToyVideoFlowModel


class DetachedNFTToy(ToyVideoFlowModel):
    """A linear velocity policy with no active old or reference model."""

    def __init__(self, *, fixed_noise: bool = False, fail_draw: int = 0) -> None:
        super().__init__(dim=2, seed=3)
        self.net_old = None
        self.net_ref = None
        self.fixed_noise = fixed_noise
        self.fail_draw = fail_draw
        self.draw_sizes: list[int] = []

    def draw_nft_sigma_epsilon(self, x0_shape: torch.Size, cond: FlowCondition) -> tuple[torch.Tensor, torch.Tensor]:
        del cond
        self.draw_sizes.append(x0_shape[0])
        shape = (x0_shape[0],) + (1,) * (len(x0_shape) - 1)
        sigma = torch.full(shape, 0.4) if self.fixed_noise else torch.rand(shape)  # [B,1,...]
        epsilon = torch.ones(x0_shape) if self.fixed_noise else torch.randn(x0_shape)  # [B,...]
        if len(self.draw_sizes) == self.fail_draw:
            epsilon.fill_(float("nan"))
        return sigma, epsilon

    def nft_velocity_predictions(
        self,
        *,
        x0: torch.Tensor,
        cond: FlowCondition,
        sigma: torch.Tensor,
        epsilon: torch.Tensor,
        condition_mask: FlowConditionMask,
    ) -> NFTVelocityPredictions:
        del cond, condition_mask
        x_t = (1 - sigma) * x0 + sigma * epsilon  # [B,...,D]
        prediction = self.net(x_t)  # [B,...,D]
        return NFTVelocityPredictions(
            x_t=x_t,
            t_effective=sigma,
            v_policy=prediction,
            v_old=prediction.detach(),
            v_ref=None,
            target_velocity=epsilon - x0,
        )


def grouped_trajectories(rank: int, *, local: int = 6, ranks_per_group: int = 2) -> list[Trajectory]:
    group_id = f"group-{rank // ranks_per_group}"
    conditioning = WFMConditioningInput(
        id=group_id,
        template_identity=f"geometry-rank-{rank}",
        prompt=group_id,
        model_batch={"x": torch.tensor([[0.3, -0.2]])},  # [1,D]
    )
    return [
        Trajectory(
            id=f"rank{rank}-sample{index}",
            group_id=group_id,
            status=Status.COMPLETED,
            transitions=[
                Transition(
                    obs=ObsBundle(id=group_id, representations={WFM_CONDITIONING_KEY: conditioning}),
                    action=torch.tensor([[0.1 * index, -0.2]]),  # [1,D]
                    reward={"final": float(rank * local + index)},
                    advantage=float(index - 3),
                    done=True,
                )
            ],
        )
        for index in range(local)
    ]

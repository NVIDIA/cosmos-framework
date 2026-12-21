# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Signed-RF run configuration on the online DiffusionNFT runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cosmos_framework.posttrain.algorithm.signed_rf import SignedRFObjectiveConfig
from cosmos_framework.posttrain.config.rl import NFTConfig


@dataclass
class SignedRFConfig(NFTConfig):
    """`config.rl` for online Signed-RF.

    Rollout, reward, advantage, optimizer, checkpoint and reference/old-policy fields are those
    of `NFTConfig` and keep their meaning. `kl_beta` is the frozen-reference price and
    `policy_price` the moving-old-policy price, which needs the snapshot mode with
    `old.update_every > 1`; with `policy_price = 0`, `prediction_mode="detached_policy"` runs
    without an old-policy network. The DiffusionNFT objective fields (`beta`,
    `policy_loss_scale`, `advantage_low/high`, `r_map`, `r_tau`, `loss_type`) are not read.
    """

    form: Literal["signed", "detached"] = "signed"
    policy_price: float = 0.0
    advantage_scale: float = 1.0
    uniform_timestep: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.batch.ranks_per_group:
            raise ValueError("Signed-RF does not support explicit NFT sample-reuse batching")
        if self.policy_price > 0 and self.prediction_mode != "snapshot":
            raise ValueError("Signed-RF policy_price>0 needs the moving old policy (prediction_mode=snapshot)")
        if self.policy_price > 0 and self.old.update_every == 1:
            raise ValueError(
                "Signed-RF policy_price>0 needs rl.old.update_every>1: an old policy refreshed after every applied "
                "update equals the policy at every training forward, so its anchor would be identically zero"
            )
        self.objective_config()

    def objective_config(self) -> SignedRFObjectiveConfig:
        """The validated objective settings; `NFTConfig` already ties `kl_beta>0` to `ref.build_ref`."""
        return SignedRFObjectiveConfig(
            form=self.form,
            ref_price=float(self.kl_beta),
            policy_price=float(self.policy_price),
            advantage_scale=float(self.advantage_scale),
            uniform_timestep=bool(self.uniform_timestep),
        )

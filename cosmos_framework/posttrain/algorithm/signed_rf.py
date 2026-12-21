# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Signed-RF fixed-price signed regression for online flow-matching policies.

This implements the ``constraint`` variant of signed regression.
The generated final latent is ``x0``. At one sampled forward-process point the policy velocity
regresses onto the flow-matching target with the sample's signed, group-relative advantage as
its weight, and is held near a frozen reference and/or the moving old policy by fixed
nonnegative prices. Only the current policy is differentiable. The signed and detached forms
have equal first gradients at each forward, but different loss values and Hessians.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Literal

import torch

from cosmos_framework.posttrain.algorithm.nft import unpack_nft_batch
from cosmos_framework.posttrain.algorithm.primitives.objective import MetricAdapter, Objective, Reduction
from cosmos_framework.posttrain.model.protocol import FlowCondition, FlowConditionMask, OnlineFlowPolicy
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.utils.dist import raise_if_any_rank_failed, run_rank_converged


@dataclass(frozen=True)
class SignedRFObjectiveConfig:
    """Fixed nonnegative anchor prices; zero omits that anchor from the loss."""

    form: Literal["signed", "detached"] = "signed"
    ref_price: float = 1.0
    policy_price: float = 0.0
    advantage_scale: float = 1.0
    uniform_timestep: bool = True

    def __post_init__(self) -> None:
        if self.form not in ("signed", "detached"):
            raise ValueError("Signed-RF form must be 'signed' or 'detached'")
        for name in ("ref_price", "policy_price"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError(f"Signed-RF {name} must be finite and >= 0")
        total = self.ref_price + self.policy_price
        if not isfinite(total) or total <= 0:
            raise ValueError("Signed-RF requires a finite positive total anchor price")
        if isinstance(self.advantage_scale, bool) or not isfinite(self.advantage_scale) or self.advantage_scale <= 0:
            raise ValueError("Signed-RF advantage_scale must be finite and > 0")
        if not isinstance(self.uniform_timestep, bool):
            raise TypeError("Signed-RF uniform_timestep must be a bool")


def signed_rf_loss_terms(
    *,
    v_policy: torch.Tensor,
    target_velocity: torch.Tensor,
    advantages: torch.Tensor,
    v_ref: torch.Tensor | None,
    v_old: torch.Tensor | None,
    config: SignedRFObjectiveConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Mean_i A_i MSE(v_i,Y_i) + sum_j lambda_j MSE(v_i,anchor_ji).

    Native RF uses Y = epsilon - x0 and sigma = 1 - t_research. Flipping every field preserves
    this quadratic and its parameter gradients. Fields are computed in fp32 even for bf16 model
    outputs; the reference then policy centers are folded with fp64 prices, in the reference
    implementation's order.
    """
    if v_policy.ndim < 2 or v_policy.numel() == 0:
        raise ValueError("Signed-RF velocities require nonempty [B,...] fields")
    expected = tuple(v_policy.shape)
    fields = {"target_velocity": target_velocity}
    anchors: list[tuple[float, torch.Tensor]] = []
    for name, price, velocity in (("reference", config.ref_price, v_ref), ("policy", config.policy_price, v_old)):
        if price > 0:
            if velocity is None:
                raise ValueError(f"Signed-RF {name} price requires its anchor prediction")
            fields[name] = velocity
            anchors.append((price, velocity.detach().float()))
    for name, value in fields.items():
        if tuple(value.shape) != expected or value.device != v_policy.device:
            raise ValueError(f"Signed-RF {name} must match policy shape and device {expected}")
    if tuple(advantages.shape) != (expected[0],) or advantages.device != v_policy.device:
        raise ValueError("Signed-RF advantages must have shape [B] on the policy device")
    if not bool(torch.isfinite(advantages).all()):
        raise ValueError("Signed-RF advantages must be finite")

    policy = v_policy.float()  # [B,...], the only live field
    target = target_velocity.detach().float()  # [B,...]
    advantage = advantages.detach().float() * config.advantage_scale  # [B]
    dims = tuple(range(1, policy.ndim))
    reward_term = advantage * (policy - target).square().mean(dim=dims)  # [B]
    anchor_term = torch.zeros_like(reward_term)  # [B]
    for price, velocity in anchors:
        anchor_term = anchor_term + price * (policy - velocity).square().mean(dim=dims)  # [B]
    signed_loss = (reward_term + anchor_term).mean()  # []
    if config.form == "signed":
        loss = signed_loss
    else:
        total, center = anchors[0]
        for price, velocity in anchors[1:]:
            weight = policy.new_tensor(total / (total + price))  # [], fp64 ratio rounded once to fp32
            center = weight * center + (1.0 - weight) * velocity  # [B,...]
            total += price
        coefficient = (advantage * policy.new_tensor(1.0 / total)).view(-1, *([1] * (policy.ndim - 1)))
        detached_target = (center + coefficient * (target - policy.detach())).detach()  # [B,...]
        loss = total * (policy - detached_target).square().mean()  # []
    return loss, {
        "signed_rf_loss": loss.detach(),
        "signed_rf_signed_loss": signed_loss.detach(),
        "signed_rf_reward_term": reward_term.mean().detach(),
        "signed_rf_anchor_term": anchor_term.mean().detach(),
        "signed_rf_advantage_mean": advantage.mean().detach(),
    }


def signed_rf_objective(
    model: OnlineFlowPolicy,
    trajectories: list[Trajectory],
    config: SignedRFObjectiveConfig,
    *,
    sigma: torch.Tensor | None = None,
    epsilon: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Prepare rank-local inputs, run the policy/old/reference forwards, and evaluate Signed-RF.

    Preparation follows ``nft_objective``: a rank-local failure reaches every peer before any
    rank enters the model collectives. Only text conditioning is accepted; a nonzero clean-frame
    mask is rejected before the forwards instead of regressing fixed frames.
    """
    reference_error = (
        ValueError("Signed-RF ref_price>0 requires an independent frozen reference network")
        if config.ref_price > 0 and model.net_ref is None
        else None
    )
    raise_if_any_rank_failed(reference_error, "Signed-RF frozen-reference requirement")
    prepared: tuple[torch.Tensor, torch.Tensor, FlowCondition, FlowConditionMask, torch.Tensor, torch.Tensor] | None
    prepared = None
    preparation_error: Exception | None = None
    try:
        if (sigma is None) != (epsilon is None):
            raise ValueError("Signed-RF sigma and epsilon overrides must be supplied together or both omitted")
        source_batch, x0, advantages = unpack_nft_batch(trajectories)
        _unused_source_x0, cond = model.encode_and_condition(source_batch)
        condition_mask = model.condition_mask(cond)
        if condition_mask is not None and any(bool(torch.count_nonzero(mask)) for mask in condition_mask):
            raise ValueError("Signed-RF currently requires text-only conditioning (no fixed latent frames)")
        if sigma is None or epsilon is None:
            sigma_value, epsilon_value = model.draw_nft_sigma_epsilon(x0.shape, cond)
            if config.uniform_timestep:
                # Same draw order as NFT: keep the ordinary epsilon+sigma draw, replace only the timestep.
                sigma_value = torch.rand(sigma_value.shape, device=sigma_value.device, dtype=sigma_value.dtype).clamp(
                    1e-3, 1.0 - 1e-3
                )  # adapter-defined sigma shape
        else:
            sigma_value = sigma.to(device=x0.device, dtype=x0.dtype)
            epsilon_value = epsilon.to(device=x0.device, dtype=x0.dtype)
        prepared = (x0, advantages, cond, condition_mask, sigma_value, epsilon_value)
    except Exception as error:  # noqa: BLE001 — converge before policy/reference FSDP forwards
        preparation_error = error
    raise_if_any_rank_failed(preparation_error, "Signed-RF objective preparation")
    if prepared is None:
        raise RuntimeError("Signed-RF objective preparation converged without prepared inputs")
    x0, advantages, cond, condition_mask, sigma_value, epsilon_value = prepared
    predictions = model.nft_velocity_predictions(
        x0=x0,
        cond=cond,
        sigma=sigma_value,
        epsilon=epsilon_value,
        condition_mask=condition_mask,
    )
    return run_rank_converged(
        lambda: signed_rf_loss_terms(
            v_policy=predictions.v_policy,
            target_velocity=(
                predictions.target_velocity
                if predictions.target_velocity is not None
                else epsilon_value.float() - x0.detach().float()
            ),
            advantages=advantages,
            v_ref=predictions.v_ref,
            v_old=predictions.v_old,
            config=config,
        ),
        "Signed-RF objective finalization",
    )


def make_objective(config: SignedRFObjectiveConfig) -> Objective:
    """Bind Signed-RF to the generic diffusion-trainer objective contract."""

    def objective(
        model: OnlineFlowPolicy, trajectories: list[Trajectory]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return signed_rf_objective(model, trajectories, config)

    return Objective(
        objective,
        reduction=Reduction.MEAN,
        metric_adapter=MetricAdapter(
            internal_prefix="signed_rf_",
            names={
                "signed_rf_loss": "loss_avg",
                "signed_rf_signed_loss": "signed_loss",
                "signed_rf_reward_term": "reward_term",
                "signed_rf_anchor_term": "anchor_term",
                "signed_rf_advantage_mean": "advantage_mean",
            },
            phases=frozenset({"train"}),
        ),
        identity={"algorithm": "signed_rf", "version": 1, **asdict(config)},
    )

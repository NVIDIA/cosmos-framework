# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Select a causal training engine independently of the model implementation."""

from typing import Literal

from cosmos_framework.posttrain.roles.trainer.llm import CausalPolicyTrainer
from cosmos_framework.posttrain.utils.log import logger

#: The exact-resume identity entry the framework backend adds, so a checkpoint names the engine that wrote it.
FRAMEWORK_BACKEND_IDENTITY = "framework-v1"


def causal_trainer_type(backend: str) -> type[CausalPolicyTrainer]:
    if backend == "posttrain":
        from cosmos_framework.posttrain.roles.trainer import LLMTrainer

        return LLMTrainer
    if backend == "framework":
        from cosmos_framework.posttrain.integrations.framework_trainer.trainer import FrameworkTrainer

        return FrameworkTrainer
    raise ValueError(f"unsupported trainer backend {backend!r}; expected 'posttrain' or 'framework'")


def ppo_role_type(backend: str, role: Literal["policy", "critic"]) -> type[CausalPolicyTrainer]:
    """The PPO policy or critic role bound to the selected engine: one lifecycle, the engine's `train`."""
    if role not in ("policy", "critic"):
        raise ValueError(f"unsupported PPO trainable role {role!r}; expected 'policy' or 'critic'")
    if backend == "posttrain":
        from cosmos_framework.posttrain.roles.critic.ppo import PPOCriticRole
        from cosmos_framework.posttrain.roles.trainer.ppo import PPOPolicyTrainer

        return PPOPolicyTrainer if role == "policy" else PPOCriticRole
    if backend == "framework":
        from cosmos_framework.posttrain.integrations.framework_trainer.ppo import (
            FrameworkPPOCriticRole,
            FrameworkPPOPolicyTrainer,
        )

        # Verification state, not a refusal: the CPU parity suite covers both roles, but no GPU, Ray or
        # multi-rank PPO run has been made on this backend, and the framework engine has no rank-converged
        # gradient reset (`_begin_update_attempt` is not called; see `PPOTrainableRole`).
        logger.warning(
            "PPO %s on rl.trainer_backend=framework is CPU-verified only (no GPU/Ray/multi-rank run yet)", role
        )
        return FrameworkPPOPolicyTrainer if role == "policy" else FrameworkPPOCriticRole
    raise ValueError(f"unsupported trainer backend {backend!r}; expected 'posttrain' or 'framework'")


def backend_objective_identity(backend: str) -> dict[str, str]:
    """The objective-identity entries a backend adds at construction; the posttrain engine adds none.

    A preflight that compares identities before the trainer exists must add the same entries, or every
    framework-backend resume would be reported as a mismatch.
    """
    if backend == "posttrain":
        return {}
    if backend == "framework":
        return {"trainer_backend": FRAMEWORK_BACKEND_IDENTITY}
    raise ValueError(f"unsupported trainer backend {backend!r}; expected 'posttrain' or 'framework'")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The PPO policy and critic roles on the framework trainer backend (``rl.trainer_backend="framework"``).

The role lifecycles (`roles/trainer/ppo.py::PPOPolicyLifecycle`, `roles/critic/ppo.py::PPOCriticLifecycle`)
are engine-agnostic; only the engine beneath them changes. Every PPO hook body reaches this engine through
the executor: ``_prepare_update_model`` (`executor.py::ObjectiveExecutor.training_step`),
``_validate_post_optimizer_step`` (``on_after_optimizer_step``), the scheduler clock
(``should_step_scheduler`` -> ``_advance_batch_clock_due``) and the durable ``optimizer_step`` counter
(``_commit_update``). ``_begin_update_attempt`` is not a seam of this engine: the framework ``Trainer``
resets gradients itself when its window opens (``run_microbatch``), so PPO's rank-converged reset wrapper
applies on the posttrain engine only.
"""

from __future__ import annotations

from cosmos_framework.posttrain.integrations.framework_trainer.trainer import FrameworkTrainer
from cosmos_framework.posttrain.roles.critic.ppo import PPOCriticLifecycle
from cosmos_framework.posttrain.roles.trainer.ppo import PPOPolicyLifecycle


class FrameworkPPOPolicyTrainer(PPOPolicyLifecycle, FrameworkTrainer):
    """`PPOPolicyTrainer`'s lifecycle over the embedded framework ``Trainer``."""


class FrameworkPPOCriticRole(PPOCriticLifecycle, FrameworkTrainer):
    """`PPOCriticRole`'s lifecycle over the embedded framework ``Trainer``."""


__all__ = ["FrameworkPPOCriticRole", "FrameworkPPOPolicyTrainer"]

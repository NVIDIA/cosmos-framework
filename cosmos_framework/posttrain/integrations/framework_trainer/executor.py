# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Existing posttrain objectives and update policy, executed by the framework Trainer."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import torch

from cosmos_framework.trainer.executor import Executor
from cosmos_framework.posttrain.algorithm.primitives.objective import (
    OBJECTIVE_WEIGHT_SUM,
    Reduction,
    normalization_scale,
)
from cosmos_framework.posttrain.roles.trainer.finite import (
    all_ranks_gradients_finite,
    all_ranks_tensor_finite,
    all_ranks_tensor_true,
)
from cosmos_framework.posttrain.roles.trainer.llm import CausalPolicyTrainer
from cosmos_framework.posttrain.utils.dist import run_rank_converged


class ObjectiveExecutor(Executor):
    """The objective chooses normalization and admission; Trainer owns every backward and step."""

    trainer: CausalPolicyTrainer
    _fsdp_local_foreach_clip: bool
    rejection: Literal["nonfinite_loss", "nonfinite_gradient", "zero_gradient"] | None
    learning_rate: float
    metrics: dict[str, Any]

    def __init__(self, trainer: CausalPolicyTrainer, *, fsdp_local_foreach_clip: bool = False) -> None:
        super().__init__(trainer._net(), {})
        self.trainer = trainer
        self._fsdp_local_foreach_clip = fsdp_local_foreach_clip
        self._layout_reported = False
        self.rejection = None
        self.learning_rate = 0.0
        self.metrics = {}

    def training_step(self, data_batch: Any, iteration: int) -> tuple[dict[str, Any], torch.Tensor]:
        trainer = self.trainer
        self.rejection = None
        trainer._prepare_update_model()
        validator = getattr(trainer.objective, "validate_training_batch", None)
        if validator is not None:
            run_rank_converged(lambda: validator(data_batch, iteration), "objective training-batch contract")
        schedule = getattr(trainer._net(), "_flex_backward_schedule", None)
        if schedule is not None and schedule._first:
            run_rank_converged(lambda: schedule.require_reference(trainer), "Check first policy Flex prerequisites")

            def forward_and_join() -> tuple[torch.Tensor, dict[str, Any]]:
                with schedule.first_forward():
                    return trainer.objective(trainer.model, data_batch)

            loss, metrics = run_rank_converged(forward_and_join, "First Policy forward and native Flex preparation")
        else:
            loss, metrics = trainer.objective(trainer.model, data_batch)  # [], metrics
        trainer._replay_pinned(active=bool(data_batch))
        metrics.update(trainer._replay_metrics())
        self.metrics = metrics
        return metrics, loss  # metrics, []

    def prepare_backward(
        self, output: dict[str, Any], loss: torch.Tensor, *, accumulation_steps: int
    ) -> torch.Tensor | None:  # loss: [], returns [] or None
        if not all_ranks_tensor_finite(loss):
            self.rejection = "nonfinite_loss"
            return None
        trainer = self.trainer
        denominator = output.get(OBJECTIVE_WEIGHT_SUM)
        if trainer.objective.reduction is Reduction.MEAN:
            backward_loss = loss / accumulation_steps  # []
        elif trainer.objective.reduction is Reduction.TOKEN_SUM:
            if accumulation_steps == 1:
                backward_loss = loss  # []
            elif denominator is None:
                raise NotImplementedError("token_sum with grad_accum>1 requires the objective weight sum")
            else:
                backward_loss = loss * denominator  # []
        else:
            raise AssertionError(f"unhandled reduction {trainer.objective.reduction}")
        trainer._denom_accum += float(denominator or 0.0)
        return backward_loss  # []

    def on_after_backward(self, iteration: int = 0) -> None:
        self.trainer._accum += 1

    def on_before_optimizer_step(self, optimizer: Any, scheduler: Any, iteration: int) -> None:
        trainer = self.trainer
        trainer._prepare_optimizer_step()
        parameters = [parameter for parameter in self.pipeline.parameters() if parameter.grad is not None]
        if trainer.grad_accum > 1 and trainer.objective.reduction is Reduction.TOKEN_SUM:
            scale = normalization_scale(trainer._denom_accum)
            for parameter in parameters:
                parameter.grad.mul_(scale)  # [*parameter]
        trainer._denom_at_last_step = trainer._denom_accum
        trainer._denom_accum = 0.0
        if trainer.force_finite_grads and not all_ranks_gradients_finite(
            parameters, require_gradients=trainer.require_gradients
        ):
            self.rejection = "nonfinite_gradient"
            return
        if trainer.max_grad_norm > 0 or trainer.skip_zero_grad:
            limit = trainer.max_grad_norm if trainer.max_grad_norm > 0 else float("inf")
            if self._fsdp_local_foreach_clip:
                from cosmos_framework.posttrain.integrations.framework_trainer.fsdp_clip import clip_grad_norm_

                norm, _ = clip_grad_norm_(parameters, limit)  # []
            else:
                norm = torch.nn.utils.clip_grad_norm_(parameters, limit)  # []
            if not all_ranks_tensor_finite(norm):
                self.rejection = "nonfinite_gradient"
                return
            to_local = getattr(norm, "to_local", None)
            local_norm = to_local() if callable(to_local) else norm  # []
            detached_norm = local_norm.detach()  # []
            self.metrics["train/grad_norm"] = float(detached_norm)
            if trainer.max_grad_norm > 0:
                coefficient = min(1.0, trainer.max_grad_norm / (float(detached_norm) + 1e-6))
                self.metrics["train/grad_clip_coef"] = coefficient
                self.metrics["train/grad_clipped"] = float(coefficient < 1.0)
            if trainer.skip_zero_grad and all_ranks_tensor_true(detached_norm == 0):  # []
                self.rejection = "zero_gradient"
        first_opt = optimizer.optimizers[0] if hasattr(optimizer, "optimizers") else optimizer
        self.learning_rate = float(first_opt.param_groups[0]["lr"])

    def optimizer_step_allowed(self, optimizer: Any, scheduler: Any, iteration: int, output: dict[str, Any]) -> bool:
        return self.rejection is None

    def should_step_scheduler(self, output: dict[str, Any], *, applied: bool) -> bool:
        return (applied or self.rejection == "zero_gradient") and self.trainer._advance_batch_clock_due()

    def on_after_optimizer_step(self, optimizer: Any, scheduler: Any, iteration: int) -> None:
        self.trainer._validate_post_optimizer_step()
        if not self._layout_reported:
            net = self.trainer._net()
            settings = getattr(net, "_trainer_layout_report", None)
            if settings is not None:
                from cosmos_framework.posttrain.utils.log import info0

                counts = dict(getattr(net, "_rs_pack_stats", {}))
                schedule = getattr(net, "_flex_backward_schedule", None)
                sac = getattr(net, "_sac_stats", {})
                routes = getattr(getattr(self.trainer, "_reference_window", None), "route_counts", {})
                info0(
                    f"Trainer first update RS={counts} async_flex_started={bool(getattr(schedule, '_started', False))} "
                    f"SAC={sac.get('hits', 0)}/{sac.get('saves', 0)} first_routes={routes}"
                )
            self._layout_reported = True

    def run_update_stage(self, action: Callable[[], None], *, stage: str) -> None:
        if stage == "optimizer_step" and getattr(self.trainer, "policy_rpc_gc", False):
            from cosmos_framework.posttrain.integrations.framework_trainer.policy_gc import original_optimizer_gc

            with original_optimizer_gc():
                return self._run_stage(action, stage=stage)
        return self._run_stage(action, stage=stage)

    def _run_stage(self, action: Callable[[], None], *, stage: str) -> None:
        if stage == "optimizer_step":
            from cosmos_framework.posttrain.integrations.framework_trainer.performance import active, phase

            if (update := active()) is not None:

                def measured_action() -> None:
                    with phase("optimizer_action"):
                        action()

                with update.optimizer():
                    run_rank_converged(measured_action, f"framework trainer {stage}")
                return
        run_rank_converged(action, f"framework trainer {stage}")

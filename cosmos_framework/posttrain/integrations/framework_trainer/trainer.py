# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Framework execution behind the shared causal-policy role lifecycle."""

from __future__ import annotations

import os
import sys
from time import perf_counter
from typing import Any, Literal

import torch
import torch.distributed as dist

from cosmos_framework.checkpoint.training_state import (
    model_state_dict,
    optimizer_state_dict,
    restore_model_state_dict,
    restore_optimizer_state_dict,
)
from cosmos_framework.trainer.trainer import Trainer, TrainingStepReceipt
from cosmos_framework.posttrain.algorithm.primitives.objective import (
    OBJECTIVE_INPUT_POSITIONS,
    OBJECTIVE_INPUT_PREPARE_S,
    Objective,
)
from cosmos_framework.posttrain.integrations.framework_trainer import performance
from cosmos_framework.posttrain.integrations.framework_trainer.assembly import execution_config
from cosmos_framework.posttrain.integrations.framework_trainer.executor import ObjectiveExecutor
from cosmos_framework.posttrain.roles.trainer.factory import backend_objective_identity
from cosmos_framework.posttrain.roles.trainer.llm import CausalPolicyTrainer, PreparedMetrics
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.utils.dist import collective_device, world_size_or_1
from cosmos_framework.posttrain.utils.log import logger


def input_imbalance(positions: torch.Tensor, shard_degree: int) -> dict[str, float]:
    """Mean microbatch max/mean ratios over a policy window. positions: [rank,micro] on CPU."""
    groups = positions.reshape(-1, shard_degree, positions.shape[-1]).double()  # [group,rank_in_group,micro]
    peaks = groups.amax(dim=1)  # [group,micro]
    within = (peaks / groups.mean(dim=1)).mean(dim=1)  # [group]
    metrics = {f"train/fsdp_group_{group}_input_max_over_mean": ratio for group, ratio in enumerate(within.tolist())}
    if len(within) > 1:
        metrics["train/fsdp_group_peaks_max_over_mean"] = (peaks.amax(dim=0) / peaks.mean(dim=0)).mean().item()  # []
    return metrics


class FrameworkTrainer(CausalPolicyTrainer):
    """Keep posttrain orchestration while one canonical Trainer executes every update."""

    _supports_multi_optimizer: bool = True

    execution: Trainer
    executor: ObjectiveExecutor
    train_phase_timing: bool
    policy_rpc_gc: bool
    shard_degree: int
    _pending_metrics: list[PreparedMetrics]
    defer_window_metrics: bool
    _micro_positions: list[int]

    def __init__(
        self,
        model: Any,
        objective: Objective,
        optimizer: Any,
        *,
        train_phase_timing: bool = False,
        fsdp_local_foreach_clip: bool = False,
        policy_rpc_gc: bool = False,
        shard_degree: int = 1,
        defer_window_metrics: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, objective, optimizer, **kwargs)
        self.objective_identity = {**self.objective_identity, **backend_objective_identity("framework")}
        self.train_phase_timing = train_phase_timing
        self._performance: performance.Update | None = None
        self._last_performance: dict[str, Any] | None = None
        self.policy_rpc_gc = policy_rpc_gc
        self.shard_degree = shard_degree
        self._micro_positions = []
        self.defer_window_metrics = defer_window_metrics
        self._pending_metrics = []
        self.executor = ObjectiveExecutor(self, fsdp_local_foreach_clip=fsdp_local_foreach_clip)
        self.execution = Trainer(execution_config(self.grad_accum), embedded=True)
        self.execution.initialize(
            self._net(),
            executor=self.executor,
            # Single-optimizer runs pass `self.opt` so the framework's state ports preserve the raw optimizer's
            # per-parameter FQN layout; multi-optimizer containers (`len > 1`) pass `self.optimizers`.
            optimizer=self._execution_optimizer(),
            scheduler=self.lr_scheduler,
            device=None,
            restore=False,
        )

    @property
    def opt(self) -> Any:
        return super().opt

    @opt.setter
    def opt(self, optimizer: Any) -> None:
        # The execution session steps the optimizer it was initialized with; a rebound `opt` (tests swap one in on a
        # built trainer) must be the one it steps as well as the one the checkpoint ports save.
        CausalPolicyTrainer.opt.fset(self, optimizer)
        if hasattr(self, "execution"):
            self.execution.optimizer = self._execution_optimizer()

    def set_accumulation_window(self, n_micro: int, *, defer_window_metrics: bool | None = None) -> None:
        super().set_accumulation_window(n_micro)
        self.execution.set_accumulation_window(n_micro)
        if defer_window_metrics is not None:
            self.defer_window_metrics = defer_window_metrics

    def begin_reference_window(self, n_micro: int) -> None:
        if os.environ.get("POSTTRAIN_PERF_DIR"):
            self._performance = performance.Update(self._iter + 1)
        with performance.observe(self._performance), performance.phase("reference_onload"):
            super().begin_reference_window(n_micro)

    def compute_reference_logprobs(self, batch: list[Trajectory]) -> None:
        with performance.observe(self._performance), performance.phase("reference_rpc"):
            super().compute_reference_logprobs(batch)

    def begin_policy_replay(self) -> None:
        with performance.observe(self._performance), performance.phase("reference_handoff"):
            super().begin_policy_replay()
        if self._performance is not None:
            self._performance.begin_policy()

    def abort_update_window(self) -> None:
        self._performance = None
        if self._partial_update_error is not None:
            return
        self._pending_metrics.clear()
        super().abort_update_window()
        active_error = sys.exc_info()[1] is not None
        try:
            self.execution.abort_window()
        except BaseException as error:  # noqa: BLE001 -- cleanup must preserve the failed operation
            if not active_error:
                raise
            logger.error(f"framework gradient-window cleanup failed: {error}")

    def train(self, batch: list[Trajectory]) -> dict[str, Any]:
        update = self._performance
        if update is None:
            return self._policy_rpc(batch)
        with performance.observe(update), performance.phase("policy_rpc"):
            report = self._policy_rpc(batch)
        if report.get("optim/update_outcome") == "applied":
            self._performance = None
            self._last_performance = update.finish()
            report["_posttrain_perf"] = update.step
        return report

    def training_performance(self) -> dict[str, Any] | None:
        """The most recent rank-local sample, retrieved separately from reduced train metrics."""
        return self._last_performance

    def _policy_rpc(self, batch: list[Trajectory]) -> dict[str, Any]:
        if self.policy_rpc_gc:
            from cosmos_framework.posttrain.integrations.framework_trainer.policy_gc import policy_rpc

            with policy_rpc(self):
                return self._train_rpc(batch)
        return self._train_rpc(batch)

    def _train_rpc(self, batch: list[Trajectory]) -> dict[str, Any]:
        started = perf_counter() if self.train_phase_timing else None
        self._poll_checkpoint_writes()
        self._raise_if_partial_update_poisoned()
        if self._skip_remaining:
            self._skip_remaining -= 1
            cache = getattr(self.objective, "old_logp_cache", None)
            if cache is not None:
                cache.skip_chunk()
            return self._outcome_metrics("discarded")
        if self._accum == 0:
            self._attempt_id += 1
            self._micro_positions.clear()
            self._pending_metrics.clear()
        try:
            receipt = self.execution.run_microbatch(batch, iteration=self._iter)
        except BaseException as error:
            failed = self.execution.last_step_receipt
            if failed is not None and failed.update_started:
                stage: Literal["optimizer_step", "scheduler", "post_optimizer_step"]
                if failed.stage == "optimizer_step":
                    stage = "optimizer_step"
                elif failed.stage == "scheduler":
                    stage = "scheduler"
                else:
                    stage = "post_optimizer_step"
                raise self._record_partial_update_error(stage=stage, cause=error) from error
            if getattr(self.objective, "validate_training_batch", None) is not None:
                self.abort_update_window()
            raise

        if self._performance is not None:
            for name in ("forward", "backward"):
                self._performance.add(f"policy_{name}", self.execution.training_timer.results[name][-1])
        if started is None or receipt.outcome == "skipped":
            return self._finish_microbatch(receipt)
        epilogue_start = perf_counter()
        collate_s = receipt.output.get(OBJECTIVE_INPUT_PREPARE_S, 0.0)
        results = self.execution.training_timer.results
        forward_s = results["forward"][-1]
        backward_s = results["backward"][-1]
        optimizer_s = results["optimizer_step"][-1] if receipt.outcome == "applied" else 0.0
        metrics = self._finish_microbatch(receipt)
        if OBJECTIVE_INPUT_POSITIONS in receipt.output:
            self._micro_positions.append(receipt.output[OBJECTIVE_INPUT_POSITIONS])
            if receipt.outcome == "applied":
                world = world_size_or_1()
                device = collective_device() if world > 1 else torch.device("cpu")
                local = torch.tensor(self._micro_positions, dtype=torch.int64, device=device)  # [micro]
                if world > 1:
                    gathered = local.new_empty(world * local.numel())  # [rank*micro]
                    dist.all_gather_into_tensor(gathered, local)
                else:
                    gathered = local  # [micro]
                metrics.update(input_imbalance(gathered.cpu().reshape(world, -1), self.shard_degree))  # [rank,micro]
        metrics.update(
            {
                "timer-train/prepare_s": epilogue_start - started - forward_s - backward_s - optimizer_s + collate_s,
                "timer-train/forward_loss_s": forward_s - collate_s,
                "timer-train/backward_s": backward_s,
                "timer-train/optimizer_s": optimizer_s,
                "timer-train/worker_epilogue_s": perf_counter() - epilogue_start,
            }
        )
        return metrics

    def _reduce_window_metrics(self, metrics: dict[str, Any]) -> list[dict[str, Any]]:
        """Reduce each microstep independently, sharing the three typed collectives across the window."""
        if not self._pending_metrics:
            return [self._reduce_metrics(metrics)]
        rows = [*self._pending_metrics, self._prepare_metrics(metrics)]
        self._pending_metrics.clear()
        # Namespace each row so the existing reducer applies its own weight, dtype and extrema
        # to each metric. In particular, a mean of per-microstep maxima is not a window maximum.
        combined = PreparedMetrics(
            {f"{i}/{k}": v for i, row in enumerate(rows) for k, v in row.public.items()},
            {f"{i}/{k}": (f"{i}/{w}", v) for i, row in enumerate(rows) for k, (w, v) in row.weights.items()},
            tuple(f"{i}/{k}" for i, row in enumerate(rows) for k in row.counts),
            [v for row in rows for v in row.count_values],
            tuple(f"{i}/{k}" for i, row in enumerate(rows) for k in row.maxima),
        )
        reduced = self._reduce_prepared_metrics(combined)
        return [{k: reduced[f"{i}/{k}"] for k in row.public} for i, row in enumerate(rows)]

    def _finish_microbatch(self, receipt: TrainingStepReceipt) -> dict[str, Any]:
        metrics = receipt.output
        if receipt.outcome == "accumulating":
            if self.defer_window_metrics:
                self._pending_metrics.append(self._prepare_metrics(metrics))
                return self._outcome_metrics("accumulating")
            metrics = self._reduce_metrics(metrics)
            metrics.update(self._outcome_metrics("accumulating"))
            return metrics
        if receipt.outcome == "skipped":
            self._pending_metrics.clear()  # The GRPO driver stops on a rejected window.
            reason = self.executor.rejection
            if reason in {"nonfinite_loss", "nonfinite_gradient"}:
                return self._skip_nonfinite(metrics, reason, clear_gradients=False)
            if reason != "zero_gradient":
                raise RuntimeError("framework skipped an update without a declared objective rejection")
            self._accum = 0
            self._denom_accum = 0.0
            self._zero_grad_skips_total += 1
            metrics = self._reduce_metrics(metrics)
            metrics["train/learning_rate"] = self.executor.learning_rate
            metrics.update(self._outcome_metrics("skipped"))
            return metrics

        reports = self._run_partial_update_stage(
            stage="metric_reduction", action=lambda: self._reduce_window_metrics(metrics)
        )
        metrics = reports.pop()
        self._commit_update()
        metrics["train/learning_rate"] = self.executor.learning_rate
        metrics.update(self._outcome_metrics("applied"))
        self._run_partial_update_stage(stage="callback", action=lambda: self.callbacks.on_train_step(self, metrics))
        if reports:
            metrics["_prior_train_metrics"] = reports
        return metrics

    def _checkpoint_model_state(self, *, full_state_dict: bool = False, cpu_offload: bool = False) -> dict[str, Any]:
        return model_state_dict(
            self._net(), full_state_dict=full_state_dict, cpu_offload=cpu_offload
        )  # [*parameter] values

    def _checkpoint_optimizer_state(self) -> dict[str, Any]:
        return optimizer_state_dict(self._net(), self._execution_optimizer())  # [*optimizer-state] values

    def _apply_checkpoint_model_state(self, state: dict[str, Any]) -> None:
        restore_model_state_dict(self._net(), state)

    def _apply_checkpoint_optimizer_state(self, state: dict[str, Any]) -> None:
        restore_optimizer_state_dict(self._net(), self._execution_optimizer(), state)

    def _trainer_state(self) -> dict[str, Any]:
        return {
            **super()._trainer_state(),
            "framework_execution": self.execution.capture_training_state(("training_state",))["trainer"],
        }

    def _restore_trainer_state_local(self, trainer_state: dict[str, Any]) -> int:
        self._validate_objective_identity(trainer_state)
        execution_state = trainer_state.get("framework_execution")
        if not isinstance(execution_state, dict):
            raise RuntimeError("framework checkpoint is missing its execution state")
        if execution_state.get("optimizer_steps") != trainer_state.get("optimizer_step"):
            raise RuntimeError("framework and posttrain checkpoint update clocks differ")
        self.execution.abort_window()
        self.execution.restore_training_state({"trainer": execution_state})
        return super()._restore_trainer_state_local(trainer_state)

    def finalize_checkpoints(self) -> None:
        super().finalize_checkpoints()
        self.execution.finalize()

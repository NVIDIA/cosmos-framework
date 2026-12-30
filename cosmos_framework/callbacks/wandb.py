# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.utils.data

try:
    import wandb
except ImportError:
    wandb = None  # type: ignore[assignment]

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime import device as misc
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.logging import wandb as wandb_util

try:
    from megatron.core import parallel_state
except ImportError:
    parallel_state = None


if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.base import PipelineBase


class WandBCallback(Callback):
    """The callback class for logging to Weights and Biases (W&B).

    By default, WandBCallback logs the following training stats to W&B every config.trainer.logging_iter:
    - iteration: The current iteration number (useful for visualizing the training progress over time).
    - train/loss: The computed overall loss in the training batch.
    - optim/lr: The current learning rate.
    - timer/*: The averaged timing results of each code block recorded by trainer.training_timer.
    For validation, WandBCallback logs:
    - val/loss: The computed overall loss in the validation dataset.
    """

    def __init__(self, *args: Any, log_train_loss_to_console: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, _deprecation_warning_stacklevel=3, **kwargs)
        self.log_train_loss_to_console = log_train_loss_to_console

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        wandb_util.init_wandb(self.config, model=model)
        self._train_objective_numerator: torch.Tensor | None = None
        self._train_objective_denominator: torch.Tensor | None = None

    def on_training_step_batch_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        del model, data_batch, loss, iteration
        numerator = output_batch.get("train_objective_numerator")
        denominator = output_batch.get("train_objective_denominator")
        if numerator is None or denominator is None:
            return
        if self._train_objective_numerator is None:
            self._train_objective_numerator = numerator.detach().clone()
            self._train_objective_denominator = denominator.detach().clone()
        else:
            self._train_objective_numerator.add_(numerator)
            assert self._train_objective_denominator is not None
            self._train_objective_denominator.add_(denominator)

    def on_before_optimizer_step(
        self,
        model: PipelineBase,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:  # Log the curent learning rate.
        if iteration % self.config.trainer.logging_iter == 0 and distributed.is_rank0() and wandb is not None:
            wandb.log({"optim/lr": scheduler.get_last_lr()[0]}, step=iteration)
            wandb.log({"optim/grad_scale": grad_scaler.get_scale()}, step=iteration)

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:  # Log the timing results (over a number of iterations) and the training loss.
        if iteration % self.config.trainer.logging_iter == 0:
            timer_results = self.trainer.training_timer.compute_average_results()

            if self._train_objective_numerator is not None:
                assert self._train_objective_denominator is not None
                loss_sum = self._train_objective_numerator
                sample_size = self._train_objective_denominator
                dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(sample_size, op=dist.ReduceOp.SUM)
                avg_loss = loss_sum.item() / max(sample_size.item(), 1e-8)
                self._train_objective_numerator = None
                self._train_objective_denominator = None
            else:
                sample_size = torch.tensor(misc.get_data_batch_size(data_batch), device="cuda")
                loss_sum = loss * sample_size
                dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(sample_size, op=dist.ReduceOp.SUM)
                avg_loss = loss_sum.item() / sample_size.item()

            if distributed.is_rank0():
                if self.log_train_loss_to_console:
                    log.info(f"train/loss_avg: {avg_loss:.5f} (iteration {iteration})")
                if wandb is not None:
                    wandb.log({f"timer/{key}": value for key, value in timer_results.items()}, step=iteration)
                    wandb.log({"train/loss": avg_loss, "train/loss_avg": avg_loss}, step=iteration)
                    wandb.log({"iteration": iteration}, step=iteration)
            self.trainer.training_timer.reset()

    def on_validation_start(
        self, model: PipelineBase, dataloader_val: torch.utils.data.DataLoader, iteration: int = 0
    ) -> None:
        # Cache for collecting data/output batches.
        self._val_cache: dict[str, Any] = dict(
            data_batches=[],
            output_batches=[],
            loss=torch.tensor(0.0, device="cuda"),
            sample_size=torch.tensor(0.0, device="cuda"),
            objective_token_count=torch.tensor(0, device="cuda", dtype=torch.int64),
            token_ce_sum=torch.tensor(0.0, device="cuda"),
            valid_token_count=torch.tensor(0, device="cuda"),
            exact_stats_expected=bool(getattr(model, "emits_exact_validation_stats", False)),
        )

    def on_validation_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:  # Collect the validation batch and aggregate the overall loss.
        # Collect the validation batch and aggregate the overall loss.
        # Preferred path: aggregate the configured objective and ordinary token CE independently
        # from local numerators/denominators produced by the SAME loss pass. This preserves weighted
        # CE as val/loss while exposing a layout-invariant val/token_ce, without constructing a second
        # FP32 logits copy. Legacy models retain the original physical-sample-weighted fallback.
        if self._val_cache["exact_stats_expected"]:
            required = {
                "val_objective_numerator",
                "val_objective_denominator",
                "val_token_ce_sum",
                "val_n_valid_tokens",
            }
            missing = required - output_batch.keys()
            if missing:
                raise KeyError(f"model declared exact validation stats but omitted {sorted(missing)}")
            self._val_cache["loss"] += output_batch["val_objective_numerator"]
            denominator = output_batch["val_objective_denominator"]
            if denominator.is_floating_point():
                self._val_cache["sample_size"] += denominator
            else:
                self._val_cache["objective_token_count"] += denominator
            self._val_cache["token_ce_sum"] += output_batch["val_token_ce_sum"]
            self._val_cache["valid_token_count"] += output_batch["val_n_valid_tokens"]
        else:
            batch_size = misc.get_data_batch_size(data_batch)
            self._val_cache["loss"] += loss * batch_size
            self._val_cache["sample_size"] += batch_size

    def on_validation_end(self, model: PipelineBase, iteration: int = 0) -> None:
        # Compute the average validation loss across all devices.
        dist.all_reduce(self._val_cache["loss"], op=dist.ReduceOp.SUM)
        dist.all_reduce(self._val_cache["sample_size"], op=dist.ReduceOp.SUM)
        objective_token_count = 0
        token_ce: float | None = None
        if self._val_cache["exact_stats_expected"]:
            dist.all_reduce(self._val_cache["token_ce_sum"], op=dist.ReduceOp.SUM)
            counts = torch.stack((self._val_cache["objective_token_count"], self._val_cache["valid_token_count"]))
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            objective_token_count, valid_token_count = counts.tolist()
            token_ce = self._val_cache["token_ce_sum"].item() / max(valid_token_count, 1e-8)
        # sample_size holds fractional objective weights or the legacy sample count.
        # Per-token CE keeps its integer denominator through the global sum.
        sample_size = self._val_cache["sample_size"].item()
        total = objective_token_count + sample_size if sample_size else objective_token_count
        loss = self._val_cache["loss"].item() / max(total, 1e-8)
        # Log data/stats of validation set to W&B.
        if distributed.is_rank0():
            log.info(f"Validation objective (iteration {iteration}): {loss:4f}")
            metrics = {"val/loss": loss, "val/objective": loss}
            if token_ce is not None:
                metrics["val/token_ce"] = token_ce
            if wandb is not None:
                wandb.log(metrics, step=iteration)

    def on_train_end(self, model: PipelineBase, iteration: int = 0) -> None:
        if wandb is not None:
            wandb.finish()

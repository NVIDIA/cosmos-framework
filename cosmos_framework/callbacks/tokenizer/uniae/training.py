# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from cosmos_framework.callbacks.tokenizer.uniae.common import (
    HAS_WANDB,
    Any,
    Callback,
    distributed,
    logging,
    torch,
    wandb,
)


class GradientClippingCallback(Callback):
    """Callback for gradient clipping before optimizer step.

    This callback applies global norm gradient clipping after all gradient
    accumulation steps are complete, right before the optimizer step.

    Args:
        max_grad_norm: Maximum gradient norm for clipping. Set to None to disable.
        excluded_parameter_prefixes: Parameter-name prefixes left unmodified by
            the global clipping operation.
    """

    def __init__(
        self,
        max_grad_norm: float | None = 1.0,
        excluded_parameter_prefixes: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        self.max_grad_norm: float | None = max_grad_norm
        self.excluded_parameter_prefixes: tuple[str, ...] = tuple(excluded_parameter_prefixes)

    def on_before_optimizer_step(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        """Apply gradient clipping before optimizer step.

        This is called once per optimizer step, after all gradient accumulation
        steps are complete. This is the correct place for gradient clipping
        when using gradient accumulation.

        Args:
            model: The (unwrapped) model.
            optimizer: The optimizer.
            scheduler: The learning rate scheduler.
            grad_scaler: The gradient scaler for mixed precision.
            iteration: Current training iteration.
        """
        if self.max_grad_norm is None:
            return

        parameters = [
            parameter
            for name, parameter in model.named_parameters()
            if parameter.grad is not None and not name.startswith(self.excluded_parameter_prefixes)
        ]
        if not parameters:
            return

        # GradScaler otherwise unscales inside step(), after this callback. Clipping
        # scaled gradients changes the effective threshold whenever AMP is enabled.
        grad_scaler.unscale_(optimizer)
        global_norm = torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)  # []

        # Log clipping info periodically on rank 0
        # Use iteration+1 to align with on_training_step_end's iteration
        if (iteration + 1) % 500 == 0 and distributed.is_rank0():
            clip_coef_clamped = torch.clamp(self.max_grad_norm / (global_norm + 1e-6), max=1.0)  # []
            logging.info(
                f"[Iter {iteration + 1}] grad_norm: {global_norm.item():.4f}, clip_coef: {clip_coef_clamped.item():.4f}"
            )


class GradientMonitorCallback(Callback):
    """Callback for monitoring gradient statistics.

    Note: Uses on_before_optimizer_step to log gradients BEFORE they are zeroed.
    This is critical for correct gradient monitoring with gradient accumulation.

    Args:
        log_interval: Interval (in iterations) for logging.
    """

    def __init__(self, log_interval: int = 500) -> None:
        super().__init__()
        self.log_interval: int = log_interval
        self._pending_grad_stats: dict[str, float] | None = None

    def on_before_optimizer_step(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        """Compute and cache gradient statistics before optimizer step.

        This is called BEFORE optimizer.step() and zero_grad(), so gradients
        are still available. We cache the stats here and log them in
        on_training_step_end to align with other metrics' step numbers.

        Note: We check (iteration + 1) because on_training_step_end receives
        the incremented iteration value.
        """
        # Check with iteration+1 to align with on_training_step_end's iteration
        if not distributed.is_rank0() or (iteration + 1) % self.log_interval != 0:
            self._pending_grad_stats = None
            return

        self._pending_grad_stats = self._compute_grad_stats(model)

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Log cached gradient statistics after optimizer step.

        Args:
            model: The model.
            data_batch: Input data batch.
            output_batch: Output from training_step.
            loss: Loss tensor.
            iteration: Current iteration.
        """
        if self._pending_grad_stats is None:
            return

        if not distributed.is_rank0():
            self._pending_grad_stats = None
            return

        grad_stats = self._pending_grad_stats

        logging.info(
            f"[Iter {iteration}] grad_norm: {grad_stats['grad_norm']:.4f} | grad_max: {grad_stats['grad_max']:.4f}"
        )

        # Log to wandb
        if HAS_WANDB and wandb.run is not None:
            wandb.log(
                {
                    "gradients/norm": grad_stats["grad_norm"],
                    "gradients/max": grad_stats["grad_max"],
                },
                step=iteration,
            )

        self._pending_grad_stats = None

    def _compute_grad_stats(self, model: torch.nn.Module) -> dict[str, float]:
        """Compute gradient statistics for model parameters.

        Args:
            model: PyTorch model.

        Returns:
            Dictionary with gradient statistics.
        """
        # Handle model wrapper
        if hasattr(model, "network"):
            params = model.network.parameters()
        else:
            params = model.parameters()

        grads = [param.grad.detach() for param in params if param.grad is not None]
        if not grads:
            return {"grad_norm": 0.0, "grad_max": 0.0}

        per_parameter_norms = torch.stack([torch.linalg.vector_norm(grad) for grad in grads])  # [P]
        total_norm = torch.linalg.vector_norm(per_parameter_norms).item()
        per_parameter_maxima = torch.stack([grad.abs().max() for grad in grads])  # [P]
        max_grad = per_parameter_maxima.max().item()

        return {
            "grad_norm": total_norm,
            "grad_max": max_grad,
        }


__all__ = ["GradientClippingCallback", "GradientMonitorCallback"]

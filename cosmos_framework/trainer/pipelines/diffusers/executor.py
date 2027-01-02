# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CF Trainer entry points for supervised Diffusers updates."""

from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from cosmos_framework.configs.core import LazyDict, instantiate
from cosmos_framework.trainer.executor import Executor
from cosmos_framework.trainer.pipelines.diffusers.distributed import agree_on_inputs
from cosmos_framework.trainer.pipelines.diffusers.pipeline import DiffusersPipeline


class DiffusersExecutor(Executor):
    """Leave backward, optimizer steps and scheduler updates to Trainer."""

    pipeline: DiffusersPipeline

    def __init__(self, pipeline: DiffusersPipeline, config: Any = None) -> None:
        super().__init__(pipeline, config)

    def init_optimizer_scheduler(
        self, optimizer_config: LazyDict, scheduler_config: LazyDict
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        parameters = [p for p in self.pipeline.transformer.parameters() if p.requires_grad]
        optimizer = instantiate(optimizer_config, params=parameters)
        return optimizer, instantiate(scheduler_config, optimizer=optimizer)

    def _all_finite(self, value: torch.Tensor) -> bool:
        finite = torch.isfinite(value.detach()).to(dtype=torch.int32)
        if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.world_size > 1:
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        return bool(finite.item())

    def training_step(self, data_batch: dict[str, Any], iteration: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        with agree_on_inputs(self.pipeline.transformer):
            batch = self.pipeline.prepare_inputs(data_batch)
        result = self.pipeline.training_forward(batch)
        loss = result.loss
        # Reject an invalid update on every rank before any rank starts FSDP backward.
        if not self._all_finite(loss):
            raise FloatingPointError(f"Non-finite Diffusers loss at iteration {iteration}")
        metric = loss.detach()
        return {
            "loss": metric,
            "train_objective_numerator": metric,
            "train_objective_denominator": metric.new_ones(()),
        }, loss

    @torch.no_grad()
    def validation_step(
        self, data_batch: dict[str, Any], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        return self.training_step(data_batch, iteration)

    def optimizer_step_allowed(self, optimizer: Any, scheduler: Any, iteration: int, output: dict[str, Any]) -> bool:
        """Reject a bad window through Trainer so it clears gradients and resets accumulation."""
        limit = self.pipeline.config.max_grad_norm
        parameters = self.pipeline.transformer.parameters()
        if limit is None:
            norm = torch.nn.utils.get_total_norm([p.grad for p in parameters if p.grad is not None])
        else:
            norm = torch.nn.utils.clip_grad_norm_(parameters, limit, error_if_nonfinite=False)
        # A sharded norm can still be a partial DTensor. Check its global value on every worker.
        if isinstance(norm, DTensor):
            norm = norm.full_tensor()
        return self._all_finite(norm)

    def should_step_scheduler(self, output: dict[str, Any], *, applied: bool) -> bool:
        return applied

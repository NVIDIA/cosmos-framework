# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Log how often sync-free HybridEP dispatches drop rows past the capacity factor's receive capacity."""

import torch
import torch.distributed as dist

try:
    import wandb
except ImportError:
    wandb = None  # type: ignore[assignment]

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.parallelism.strategies import ep_backends
from cosmos_framework.trainer.pipelines.base import PipelineBase


class HybridEpTokenDropMonitor(Callback):
    """Log the HybridEP capacity factor's dropping dispatches to W&B every ``every_n`` iterations.

    With expert parallelism on and ``parallelism.expert_parallel_capacity_factor`` set (sync-free HybridEP,
    which the backend config enforces), each training-forward HybridEP dispatch counts itself (validation and
    sampling forwards, which run without grad, do not),
    and whether it dropped rows, on the device (``ep_backends.hybrid_ep_token_drop_counts``). Every
    ``every_n`` iterations this sums those counts over all ranks (one small all-reduce and host read),
    logs them for the window since the previous log, and resets them:

    - ``moe_capacity/dispatches``: forward MoE dispatches, over all ranks.
    - ``moe_capacity/dropping_dispatches``: those that dropped at least one routed row.
    - ``moe_capacity/dropping_dispatch_fraction``: their ratio.
    - ``moe_capacity/dropping_ranks``: ranks with at least one dropping dispatch.

    Without a capacity factor, or with EP off, nothing can drop, and the callback does nothing (no collective).
    """

    def __init__(self, every_n: int = 50) -> None:
        super().__init__()
        self.every_n = every_n
        self._enabled = False

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        parallelism = getattr(getattr(model, "config", None), "parallelism", None)
        self._enabled = (
            getattr(parallelism, "expert_parallel_shard_degree", 1) > 1
            and getattr(parallelism, "expert_parallel_capacity_factor", None) is not None
        )
        ep_backends.reset_hybrid_ep_token_drop_counts()

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        del model, data_batch, output_batch, loss
        if not self._enabled or iteration % self.every_n != 0:
            return
        counts = ep_backends.hybrid_ep_token_drop_counts()
        if counts is None:
            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
            local = torch.zeros(2, dtype=torch.int64, device=device)  # [dispatches, dropping]
        else:
            local = counts.clone()  # [dispatches, dropping]
        ep_backends.reset_hybrid_ep_token_drop_counts()
        stats = torch.cat([local, (local[1:] > 0).to(torch.int64)])  # [dispatches, dropping, dropping ranks]
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats)
        dispatches, dropping, dropping_ranks = stats.tolist()
        # All ranks must contribute their counts even when only rank zero has W&B installed.
        if not distributed.is_rank0() or wandb is None or not wandb.run:
            return
        wandb.log(
            {
                "moe_capacity/dispatches": dispatches,
                "moe_capacity/dropping_dispatches": dropping,
                "moe_capacity/dropping_dispatch_fraction": dropping / max(dispatches, 1),
                "moe_capacity/dropping_ranks": dropping_ranks,
            },
            step=iteration,
        )

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Run the native SFT entry point with read-only PyTorch optimizer step observers."""

import json
import os
from pathlib import Path

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

from cosmos_framework.parallelism.context import get_local_tensor_if_DTensor


def sample(tensor: torch.Tensor) -> torch.Tensor:
    """Read at most 128 local elements without gathering or flattening a full non-contiguous shard."""
    shard = get_local_tensor_if_DTensor(tensor).detach()
    if not shard.numel():
        return shard.new_empty(0)
    # The gradient can have different strides. Always sample matching coordinates.
    if shard.ndim > 1:
        shard = shard[(0,) * (shard.ndim - 1)]
    return shard.reshape(-1)[:128]


class StepObserver:
    """Observe gradients and matching local parameter coordinates without changing optimizer inputs."""

    def __init__(self, stream):
        self.stream = stream
        self.pending = {}
        self.count = 0

    @torch.no_grad()
    def before(self, optimizer, args, kwargs):
        params, weights, grads, rates = [], [], [], []
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                weight = sample(parameter)
                if weight.numel():
                    params.append(parameter)
                    weights.append(weight)
                    grads.append(sample(parameter.grad))
            rates.append(float(group["lr"]))
        if params:
            # cat snapshots only the samples before the optimizer mutates tensors in place.
            self.pending[id(optimizer)] = params, torch.cat(weights).float(), torch.cat(grads).float(), rates

    @torch.no_grad()
    def after(self, optimizer, args, kwargs):
        snapshot = self.pending.pop(id(optimizer), None)
        if snapshot is None:
            return
        params, start, grad, rates = snapshot
        delta = torch.cat([sample(p) for p in params]).float() - start
        finite = bool(torch.isfinite(grad).all() & torch.isfinite(delta).all())
        self.count += 1
        row = {
            "rank": int(os.environ.get("RANK", "0")),
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "step": self.count,
            "optimizer": type(optimizer).__name__,
            "learning_rates": rates,
            "sampled_tensors": len(params),
            "sampled_elements": start.numel(),
            "finite": finite,
            "max_abs_grad": float(grad.abs().max()) if finite else None,
            "max_abs_delta": float(delta.abs().max()) if finite else None,
            "changed_with_gradient": int(((delta != 0) & (grad != 0)).sum()) if finite else 0,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(start.device) if start.is_cuda else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(start.device) if start.is_cuda else None,
        }
        print(json.dumps(row, allow_nan=False), file=self.stream, flush=True)


def main() -> int:
    from cosmos_framework.scripts.train import main as train

    root = Path(os.environ["COSMOS_STEP_REPORT_DIR"])
    root.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    with (root / f"rank-{rank}.jsonl").open("x") as stream:
        observer = StepObserver(stream)
        with register_optimizer_step_pre_hook(observer.before), register_optimizer_step_post_hook(observer.after):
            return train()


if __name__ == "__main__":
    raise SystemExit(main())

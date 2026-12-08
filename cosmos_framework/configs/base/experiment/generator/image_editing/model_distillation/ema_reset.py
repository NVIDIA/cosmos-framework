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

"""Distillation-local full-state warm start with one-time EMA seeding, never on recovery.

Matches the accepted cosmos3p5_ga_60bm30b_v2_two_level_ema_reset runtime policy.
"""

import json
import math
import os
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.checkpoint.dcp import DistributedCheckpointer
from cosmos_framework.parallelism.context import get_local_tensor_if_DTensor as dt2lt


def initialize_ema(model: Any, iteration: int, *, warm_start: bool) -> dict[str, Any]:
    """Seed only a fresh production initialization, never a recovered editing EMA."""
    # Same-experiment recovery may be beyond the original 20k ablation horizon.
    # The trainer owns the configured endpoint; only fresh seeding is fixed here.
    if model.config.ema.iteration_shift != -741260 or iteration < 741260:
        raise ValueError("Unexpected EMA schedule or restored iteration")
    if not warm_start:
        return dict(verified=True, iteration=iteration, ema_reset=False, saved_ema_preserved=True)
    if iteration != 741260:
        raise ValueError("EMA seeding is permitted only at production iteration 741260")
    source = dict(model.net.named_parameters())
    target = dict(model.net_ema.named_parameters())
    if source.keys() != target.keys() or any(source[name].shape != target[name].shape for name in source):
        raise ValueError("Regular and EMA parameter names or shapes differ")
    source_buffers = dict(model.net.named_buffers())
    target_buffers = dict(model.net_ema.named_buffers())
    if source_buffers.keys() != target_buffers.keys():
        raise ValueError("Regular and EMA buffer names differ")
    with torch.no_grad():
        model.net_ema_worker.copy_to(src_model=model.net, tgt_model=model.net_ema)
        for name, value in source_buffers.items():
            dt2lt(target_buffers[name]).copy_(dt2lt(value))  # [*buffer.shape]
        for regular_state, ema_state in ((source, target), (source_buffers, target_buffers)):
            for name, value in regular_state.items():
                regular = dt2lt(value)  # [*local_tensor.shape]
                ema = dt2lt(ema_state[name])  # [*local_tensor.shape]
                if not torch.equal(ema, regular.to(dtype=ema.dtype)):
                    raise ValueError(f"EMA initialization mismatch: {name}")
    return dict(
        verified=True,
        iteration=iteration,
        ema_reset=True,
        iteration_shift=-741260,
        parameter_tensors=len(source),
        buffer_tensors=len(source_buffers),
        local_ema_equals_regular=True,
    )


def audit_scheduler(scheduler: Any) -> list[dict[str, Any]]:
    """Read restored rates without changing optimizer or scheduler state."""
    observed = []
    for child in scheduler.schedulers:
        if child.last_epoch < 741260:
            raise ValueError("Scheduler age was reset")
        rates = [float(group["lr"]) for group in child.optimizer.param_groups]
        expected = [
            float(base * schedule(child.last_epoch))
            for base, schedule in zip(child.base_lrs, child.lr_lambdas, strict=True)
        ]
        if not all(
            math.isclose(rate, target, rel_tol=1e-8, abs_tol=1e-12)
            for rate, target in zip(rates, expected, strict=True)
        ):
            raise ValueError("Optimizer LR differs from restored schedule")
        observed.append(
            dict(base_lrs=[float(rate) for rate in child.base_lrs], actual_lrs=rates, last_epoch=int(child.last_epoch))
        )
    # Preserve float32 production scalars; normalize only receipt serialization.
    if not observed or not math.isclose(
        max(rate for child in observed for rate in child["base_lrs"]), 1e-4, rel_tol=1e-6
    ):
        raise ValueError("Expected inherited 1e-4 base LR")
    return observed


class EMAResetDistributedCheckpointer(DistributedCheckpointer):
    """Keep native DCP restore/save and add the accepted one-time EMA reset audit."""

    def load(self, model: Any, optimizer: Any = None, scheduler: Any = None, grad_scaler: Any = None) -> int:
        _, source = self.keys_to_resume_during_load()
        if source is None or (
            source.warm_start
            and not source.path.rstrip("/").endswith("60bm30b_v2p5_pretrain/checkpoints/iter_000741260")
        ):
            raise ValueError("Expected full production initialization or same-experiment recovery")
        iteration = super().load(model, optimizer, scheduler, grad_scaler)
        receipt = initialize_ema(model, iteration, warm_start=source.warm_start)
        receipt.update(
            full_state_load_completed=True,
            checkpoint=source.path,
            configured_base_lr=1e-4,
            ema_rate=float(model.config.ema.rate),
            restored_scheduler_audit=audit_scheduler(scheduler),
            scheduler_state_preserved=True,
        )
        rank = int(os.environ["SLURM_PROCID"])
        target = Path(os.environ["SLURM_LOG_DIR"]) / f"ema-reset-rank-{rank}.json"
        with target.open("x") as stream:
            json.dump(receipt, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        print("EMA_RESET_FULL_STATE_RESTORE_AUDITED " + json.dumps(receipt), flush=True)
        return iteration

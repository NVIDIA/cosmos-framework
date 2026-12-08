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

"""Pre-allocate Adam-family optimizer state so a checkpoint's optimizer state dict is complete from the first save.

Adam-family optimizers allocate per-parameter ``exp_avg``/``exp_avg_sq`` lazily on the first ``step()`` that sees a
gradient for the parameter. A parameter that the optimizer owns but that never receives a gradient (a selected module
the current data never exercises, a phase that has not stepped yet) therefore has no state in the saved checkpoint,
and a strict resume fails with ``Missing key in checkpoint state_dict: state.<param>.exp_avg``. Allocating the state up
front keeps the optimizer state dict structure stable from iteration 0 without changing any parameter.
"""

from __future__ import annotations

from typing import cast

import torch
from loguru import logger as log

from cosmos_framework.trainer.optimization.interactive.phase_optimizer import iter_torch_optimizers


class UncategorizedMuonParametersError(RuntimeError):
    """Muon cannot initialize checkpoint state before its first parameter categorization."""


def eager_init_optimizer_state(optimizer: object, key: str) -> bool:
    """Pre-allocate Adam-family optimizer state without changing parameters.

    Adam-family optimizers allocate per-parameter exp_avg/exp_avg_sq lazily on
    the first step() call. With `warmup_critic_steps>0` the student/generator
    does not step until after several checkpoints have been saved, so the
    async checkpointer's pinned-memory companion state_dict is built without
    student optimizer state. Once the student starts stepping, the source
    state_dict structure changes and the next save raises CompanionMismatch
    in `_copy_state_dict`. Pre-allocating both opts up front keeps the
    state_dict structure stable from iter 0.
    """
    inner_optimizers = list(iter_torch_optimizers(optimizer))
    if len(inner_optimizers) != 1 or inner_optimizers[0] is not optimizer:
        ready = [eager_init_optimizer_state(inner, f"{key}:{idx}") for idx, inner in enumerate(inner_optimizers)]
        return all(ready)

    torch_optimizer = cast(torch.optim.Optimizer, optimizer)
    initialize = getattr(torch_optimizer, "initialize_state_for_checkpoint", None)
    if callable(initialize):
        # Muon / AdamH own their state layout (momentum buffers, group steps); they allocate it themselves.
        log.info(f"[eager-init] key='{key}': {type(torch_optimizer).__name__}.initialize_state_for_checkpoint()")
        try:
            initialize()
        except UncategorizedMuonParametersError as error:
            log.info(f"[eager-init] key='{key}': deferred, {error}")
            return False
        return True
    if not is_adam_family(torch_optimizer):
        # Only Adam-family state is known here; another optimizer (Dion2, SGD, ...) keeps its own lazy allocation.
        log.info(f"[eager-init] key='{key}': {type(torch_optimizer).__name__} is not Adam-family, nothing allocated")
        return True
    log.info(f"[eager-init] allocating optimizer state for key='{key}'")
    uses_group_step = _uses_group_step(torch_optimizer)
    _eager_init_master_weights(torch_optimizer)
    for group in torch_optimizer.param_groups:
        _eager_init_group_state(torch_optimizer, group)
        for param in group["params"]:
            if not param.requires_grad:
                continue
            state = torch_optimizer.state[param]
            if "exp_avg" not in state:
                state["exp_avg"] = _optimizer_zero_like(param, uses_group_step)
            if "exp_avg_sq" not in state:
                state["exp_avg_sq"] = _optimizer_zero_like(param, uses_group_step)
            if group.get("amsgrad", False) and "max_exp_avg_sq" not in state:
                state["max_exp_avg_sq"] = _optimizer_zero_like(param, uses_group_step)
            if not uses_group_step and "step" not in state:
                step_device = param.device if group.get("capturable", False) or group.get("fused", False) else "cpu"
                state["step"] = torch.zeros((), dtype=torch.float32, device=step_device)  # []
    return True


_ADAM_FAMILY_NAMES = frozenset({"Adam", "AdamW", "FusedAdam", "FusedAdamW", "RAdam"})


def is_adam_family(optimizer: torch.optim.Optimizer) -> bool:
    """Whether the optimizer's per-parameter state is exactly ``exp_avg`` / ``exp_avg_sq`` (+ ``step``): torch Adam,
    AdamW, RAdam and TE FusedAdam. Adamax (``exp_inf``) and NAdam (``mu_product``) keep more and allocate their own."""
    if isinstance(optimizer, (torch.optim.Adamax, torch.optim.NAdam)):
        return False
    if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW, torch.optim.RAdam)):
        return True
    return type(optimizer).__name__ in _ADAM_FAMILY_NAMES


def _uses_group_step(optimizer: torch.optim.Optimizer) -> bool:
    """Return whether the optimizer keeps the step counter on each param group.

    The marker is a ``capturable`` *attribute*: our TE-fused family (FusedAdam,
    MuonWithAuxAdamW, Dion2WithAuxAdamW) sets one and stores the step on the group,
    whereas ``torch.optim`` keeps ``capturable`` in the param groups and the step in
    the per-param state.
    """
    return hasattr(optimizer, "capturable")


def _optimizer_zero_like(param: torch.nn.Parameter, force_fp32: bool) -> torch.Tensor:
    """Create an optimizer moment tensor matching the target optimizer convention."""
    value = torch.zeros_like(param)  # [*param.shape]
    return value.float() if force_fp32 else value  # [*param.shape]


def _eager_init_master_weights(optimizer: torch.optim.Optimizer) -> None:
    """Create FusedAdam-style FP32 master weights when the optimizer owns them."""
    if not hasattr(optimizer, "param_groups_master") or optimizer.param_groups_master is not None:
        return
    ensure = getattr(optimizer, "ensure_master_weights", None)
    if callable(ensure):
        # FusedAdam builds its own: side-list copies, or with ``masters_in_state`` the state masters that the
        # side list aliases (no second copy, no KeyError on the first step, DMD's critic sync sees the real ones).
        ensure()
        return
    master_weights = bool(getattr(optimizer, "master_weights", False))
    optimizer.param_groups_master = []
    for group in optimizer.param_groups:
        optimizer.param_groups_master.append(
            {
                "params": [
                    param.clone().detach().float() if master_weights else None  # [*param.shape]
                    for param in group["params"]
                ]
            }
        )


def _eager_init_group_state(optimizer: torch.optim.Optimizer, group: dict) -> None:
    """Create FusedAdam-style group state without advancing the optimizer."""
    if not _uses_group_step(optimizer) or len(group["params"]) == 0:
        return
    device = group["params"][0].device
    if getattr(optimizer, "capturable", False):
        if "step" not in group:
            group["step"] = torch.zeros(1, dtype=torch.int, device=device)  # [1]
        elif isinstance(group["step"], torch.Tensor):
            group["step"] = group["step"].to(device=device)  # [1]
        else:
            group["step"] = torch.tensor([group["step"]], dtype=torch.int, device=device)  # [1]
        if not isinstance(group["lr"], torch.Tensor):
            group["lr"] = torch.tensor(group["lr"], dtype=torch.float32, device=device)  # []
        else:
            group["lr"] = group["lr"].to(device=device)  # []
    elif "step" not in group:
        group["step"] = 0

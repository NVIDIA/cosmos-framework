# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Restore the existing raw AdamW checkpoint format, including lazy moments."""

import hashlib
import json
import os
from typing import Any

import torch
from torch.distributed.checkpoint.metadata import Metadata, TensorStorageMetadata

from cosmos_framework.checkpoint.dcp import DistributedCheckpointer
from cosmos_framework.runtime.logging import log


def materialize_adamw_state(
    optimizer: torch.optim.AdamW, metadata: Metadata, cuda_scalar_transport: bool = False
) -> int:
    """Build only saved moment slots; DCP cannot load keys absent from its target.

    Keep the historical numeric parameter IDs and raw AdamW schema unchanged.
    Never perform an optimizer step or manufacture state for an unused parameter.
    """
    saved: dict[int, dict[str, TensorStorageMetadata]] = {}
    for name, value in metadata.state_dict_metadata.items():
        if name.startswith("state."):
            _, index, field = name.split(".")
            if not isinstance(value, TensorStorageMetadata):
                raise ValueError("Expected tensor-valued native AdamW state")
            saved.setdefault(int(index), {})[field] = value
    if optimizer.state:
        raise ValueError("Restore must begin with a fresh, unstepped AdamW instance")
    serialized = optimizer.state_dict()
    found: set[int] = set()
    for group, stored_group in zip(optimizer.param_groups, serialized["param_groups"], strict=True):
        if any(group.get(flag) for flag in ("amsgrad", "capturable", "fused")):
            raise ValueError("This checkpoint format uses noncapturable, nonfused AdamW without AMSGrad")
        for parameter, index in zip(group["params"], stored_group["params"], strict=True):
            if index not in saved:
                continue
            fields = saved[index]
            if set(fields) != {"step", "exp_avg", "exp_avg_sq"}:
                raise ValueError("Unexpected AdamW moment schema")
            for field in ("exp_avg", "exp_avg_sq"):
                if fields[field].size != parameter.shape or fields[field].properties.dtype != parameter.dtype:
                    raise ValueError("Saved AdamW moment shape/dtype differs from its parameter")
            if fields["step"].size != torch.Size([]):
                raise ValueError("Saved AdamW step is not scalar")
            optimizer.state[parameter] = dict(
                # NCCL cannot broadcast CPU leaves in the native dedup loader.
                # Move these tiny transport slots back to CPU after restoration.
                step=torch.zeros(
                    (),
                    dtype=fields["step"].properties.dtype,
                    device=parameter.device if cuda_scalar_transport else "cpu",
                ),  # []
                exp_avg=torch.zeros_like(parameter),  # [*parameter_shape], preserves FSDP DTensor placement
                exp_avg_sq=torch.zeros_like(parameter),  # [*parameter_shape], preserves FSDP DTensor placement
            )
            found.add(index)
    if found != saved.keys():
        raise ValueError("Saved optimizer parameter IDs do not match the current model")
    return len(found)


def restore_cpu_adamw_steps(optimizer: torch.optim.Optimizer) -> list[float]:
    """Return NCCL transport scalars to the original raw AdamW CPU placement."""
    states = list(optimizer.state.values())
    step_values = torch.stack([state["step"] for state in states]).cpu()  # [Nstates]
    for index, state in enumerate(states):
        state["step"] = step_values[index].clone()  # [], independent CPU scalar as in native AdamW
    return [float(value) for value in step_values.tolist()]


class FireRedFullResumeCheckpointer(DistributedCheckpointer):
    def load(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> int:
        keys, source = self.keys_to_resume_during_load()
        expected = None
        if source is not None and "optim" in keys:
            if not isinstance(optimizer, torch.optim.AdamW):
                raise TypeError("FireRed full-state resume requires its original AdamW optimizer")
            metadata = self.get_storage_reader(os.path.join(source.path, "optim"), source).read_metadata()
            cuda_transport = (
                self.config_checkpoint.dcp_load_dedup
                and torch.distributed.is_initialized()
                and torch.distributed.get_backend() == "nccl"
            )
            expected = materialize_adamw_state(optimizer, metadata, cuda_transport)
        iteration = super().load(model, optimizer, scheduler, grad_scaler)
        if expected is not None:
            assert optimizer is not None
            states = list(optimizer.state.values())
            if len(states) != expected:
                raise ValueError("DCP did not restore every saved AdamW moment/step slot")
            if expected == 0:
                assert source is not None
                if iteration != 0 or "trainer" not in keys:
                    raise ValueError("Empty AdamW state requires an iteration-0 checkpoint")
                trainer_metadata = self.get_storage_reader(os.path.join(source.path, "trainer"), source).read_metadata()
                # A non-strict load can leave the default iteration at zero if the checkpoint omitted it.
                if "iteration" not in trainer_metadata.state_dict_metadata:
                    raise ValueError("Empty AdamW state requires a saved trainer iteration")
                return iteration
            steps = restore_cpu_adamw_steps(optimizer)
            if not all(0 < step <= iteration for step in steps):
                raise ValueError("DCP did not restore every saved AdamW moment/step slot")
            moment = states[0]["exp_avg"]  # [*parameter_shape]
            local_moment = moment.to_local() if hasattr(moment, "to_local") else moment  # [*local_shard_shape]
            if not torch.isfinite(local_moment).all().item():
                raise ValueError("The sampled restored AdamW moment is nonfinite")
            record = dict(
                rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else 0,
                iteration=iteration,
                states=expected,
                minimum_step=min(steps),
                maximum_step=max(steps),
                step_sha256=hashlib.sha256(json.dumps(steps).encode()).hexdigest(),
                # Diagnostic only. A saved shard can be all zero.
                sampled_moment_nonzero=local_moment.ne(0).any().item(),
                sampled_moment_finite=True,
            )
            log.info("FireRed AdamW full-state restored: " + json.dumps(record), rank0_only=False)
        return iteration

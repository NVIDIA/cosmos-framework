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

"""Shape-batched dense Muon updates for tokenizer DDP training."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from cosmos_framework.parallelism.context import get_local_tensor_if_DTensor
from cosmos_framework.trainer.optimization.aux_optimizer_utils import (
    compute_pre_ns_update,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)
from cosmos_framework.trainer.optimization.muon_with_aux_adamw import MuonWithAuxAdamW


class BatchedMuonWithAuxAdamW(MuonWithAuxAdamW):
    """Batch same-shaped dense matrices while retaining Muon's state semantics.

    The shared optimizer launches one Newton--Schulz graph per matrix. Tokenizer
    DDP models contain hundreds of replicated matrices but only a small number
    of shapes, so bounded shape batches remove launch and small-GEMM overhead.
    DTensor and capturable paths retain the shared implementation.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        *,
        max_dense_muon_ns_matrices: int = 8,
        **kwargs: Any,
    ) -> None:
        if (
            isinstance(max_dense_muon_ns_matrices, bool)
            or not isinstance(max_dense_muon_ns_matrices, int)
            or max_dense_muon_ns_matrices < 2
        ):
            raise ValueError(
                "max_dense_muon_ns_matrices must be a non-boolean integer of at least 2; "
                "use MuonWithAuxAdamW to disable batching."
            )
        super().__init__(params, **kwargs)
        self.max_dense_muon_ns_matrices = max_dense_muon_ns_matrices

    def _can_batch_dense_muon(self) -> bool:
        """Return whether every active dense Muon parameter uses the supported path."""
        if self.capturable:
            return False
        return not any(parameter.grad is not None and isinstance(parameter, DTensor) for parameter in self.muon_params)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load shared Muon state without casting FP32 moments through BF16."""
        saved_to_live: dict[int, nn.Parameter] = {}
        saved_groups = state_dict.get("param_groups", [])
        if isinstance(saved_groups, list) and len(saved_groups) == len(self.param_groups):
            for saved_group, live_group in zip(saved_groups, self.param_groups, strict=True):
                saved_ids = saved_group.get("params", []) if isinstance(saved_group, dict) else []
                live_parameters = live_group.get("params", [])
                if isinstance(saved_ids, list) and len(saved_ids) == len(live_parameters):
                    saved_to_live.update(zip(saved_ids, live_parameters, strict=True))
        super().load_state_dict(state_dict)
        saved_state = state_dict.get("state", {})
        if isinstance(saved_state, dict):
            for saved_id, fields in saved_state.items():
                parameter = saved_to_live.get(saved_id)
                if parameter is None or not isinstance(fields, dict):
                    continue
                for field_name in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
                    value = fields.get(field_name)
                    if torch.is_tensor(value):
                        restored = value.detach().to(device=parameter.device, dtype=torch.float32).clone()  # [*shape]
                        self.state[parameter][field_name] = restored  # [*shape]
        # Optimizer.load_state_dict replaces each parameter-group dictionary.
        # Direct/legacy resumes must therefore rebuild the LR/WD lookup; the
        # tokenizer DCP adapter performs the same repair defensively.
        self._param_group_map = {id(parameter): group for group in self.param_groups for parameter in group["params"]}

    def _apply_dense_update(self, parameter: nn.Parameter, update: torch.Tensor) -> None:
        """Apply one orthogonalized update with the shared Muon LR rule."""
        base_lr = self._base_lr_for(parameter)
        weight_decay = self._wd_for(parameter)
        adjusted_lr = self._get_adjusted_lr(parameter.shape, base_lr)
        local_parameter = get_local_tensor_if_DTensor(parameter)  # [M,N]
        local_parameter.mul_(1 - base_lr * weight_decay)  # [M,N]
        local_parameter.add_(update.to(local_parameter.dtype) * (-adjusted_lr))  # [M,N]

    def _step_single_dense_muon(self, parameter: nn.Parameter, grad: torch.Tensor, momentum: torch.Tensor) -> None:
        """Keep singleton buckets on the shared single-matrix kernels."""
        pre_ns = compute_pre_ns_update(  # [M,N]
            grad,
            momentum,
            momentum=self.muon_momentum,
            nesterov=self.nesterov,
        )
        update = zeropower_via_newtonschulz5(pre_ns, steps=self.ns_steps)  # [M,N]
        self._apply_dense_update(parameter, update)

    def _step_dense_muon_batch(
        self,
        chunk: list[nn.Parameter],
    ) -> None:
        """Update one stable-capacity same-shaped chunk."""
        active: list[tuple[int, nn.Parameter, torch.Tensor, torch.Tensor]] = []
        for index, parameter in enumerate(chunk):
            if parameter.grad is None:
                continue
            grad = get_local_tensor_if_DTensor(parameter.grad)  # [M,N]
            state = self.state[parameter]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(parameter).float()  # [M,N]
            momentum = get_local_tensor_if_DTensor(state["momentum_buffer"])  # [M,N]
            active.append((index, parameter, grad, momentum))
        if not active:
            return
        if len(active) == 1:
            _, parameter, grad, momentum = active[0]
            self._step_single_dense_muon(parameter, grad, momentum)
            return

        reference = get_local_tensor_if_DTensor(chunk[0])  # [M,N]
        zero = torch.zeros_like(reference, dtype=torch.bfloat16)  # [M,N]
        slots = [zero] * self.max_dense_muon_ns_matrices  # S * [M,N]
        for index, _parameter, grad, momentum in active:
            slots[index] = compute_pre_ns_update(  # [M,N]
                grad,
                momentum,
                momentum=self.muon_momentum,
                nesterov=self.nesterov,
                output_dtype=torch.bfloat16,
            )
        packed_pre_ns = torch.stack(slots, dim=0)  # [S,M,N]
        packed_updates = zeropower_via_newtonschulz5_batched(packed_pre_ns, steps=self.ns_steps)  # [S,M,N]
        for index, parameter, _grad, _momentum in active:
            self._apply_dense_update(parameter, packed_updates[index])  # [M,N]

    def _step_muon(self) -> None:
        """Run bounded shape-batched NS for plain dense tokenizer parameters."""
        if not self._can_batch_dense_muon():
            super()._step_muon()
            return

        buckets: dict[
            tuple[tuple[int, ...], torch.device, torch.dtype],
            list[nn.Parameter],
        ] = defaultdict(list)
        for parameter in self.muon_params:
            local_parameter = get_local_tensor_if_DTensor(parameter)  # [M,N]
            key = (tuple(parameter.shape), local_parameter.device, local_parameter.dtype)
            buckets[key].append(parameter)

        for bucket in buckets.values():
            for offset in range(0, len(bucket), self.max_dense_muon_ns_matrices):
                chunk = bucket[offset : offset + self.max_dense_muon_ns_matrices]
                self._step_dense_muon_batch(chunk)

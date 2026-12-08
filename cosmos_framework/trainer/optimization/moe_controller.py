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


from collections.abc import Callable, Iterator, Sequence

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial

from cosmos_framework.contracts.training import (
    GenerationMoEControllerStatePort,
    MoESyncCallbackPort,
    MoEUpdateCallbackPort,
    RouterBiasStatePort,
)


def update_ema_bias(
    self: RouterBiasStatePort,
    device_mesh: "torch.distributed.device_mesh.DeviceMesh | None" = None,
) -> None:
    """Update the token-constant EMA bias from accumulated per-step statistics."""
    if self.input_centering != "ema":
        return

    with torch.no_grad():
        total_sum = self.router_bias_sum.clone()  # [D]
        total_count = self.router_bias_count.clone()  # [1]
        if device_mesh is not None:
            from torch.distributed.tensor import DTensor, Partial

            total_sum = DTensor.from_local(
                total_sum,
                device_mesh=device_mesh,
                placements=[Partial()] * device_mesh.ndim,
            ).full_tensor()  # [D]
            total_count = DTensor.from_local(
                total_count,
                device_mesh=device_mesh,
                placements=[Partial()] * device_mesh.ndim,
            ).full_tensor()  # [1]
        if total_count.item() > 0:
            batch_mean = total_sum / total_count  # [D]
            self.router_bias.mul_(self.ema_momentum).add_(batch_mean * (1.0 - self.ema_momentum))  # [D]
        self.router_bias_sum.zero_()  # [D]
        self.router_bias_count.zero_()  # [1]


# Keep the baseline class-method docstring bytes during relocation.
# fmt: off
@torch.no_grad()
def update_bias_from_global_counts(self: GenerationMoEControllerStatePort, counts: torch.Tensor) -> None:  # counts: [E]
    """Apply one routing-bias update from counts already reduced across data-parallel ranks."""
    if not self.aux_loss_free_load_balancing_config.enabled:
        return
    avg = counts.mean()  # []
    error = avg - counts  # [E]
    update = self.aux_loss_free_load_balancing_config.update_speed * torch.sign(error)  # [E]
    self.expert_bias.add_(update)
    # Recenter so the running mean stays at zero (right-skewed counts
    # otherwise cause monotonic drift that saturates the clamp).
    self.expert_bias.sub_(self.expert_bias.mean())
    max_bias = self.aux_loss_free_load_balancing_config.max_bias
    if max_bias is not None:
        self.expert_bias.clamp_(min=-max_bias, max=max_bias)
    self.tokens_per_expert.zero_()


def update_router_bias(
    self: GenerationMoEControllerStatePort,
    device_mesh: "torch.distributed.device_mesh.DeviceMesh | None" = None,
) -> None:
    """EMA-update the token-constant  buffer ``router_bias``.

        ``forward`` accumulates the per-step token sum + count locally on each rank; this
        reduces them across the data-parallel mesh (so every rank computes the same global
        batch mean ``m = sum_t(x) / count``), then applies the EMA
        ``router_bias ← momentum·router_bias + (1-momentum)·m`` and resets the accumulators.
        Called from the trainer's optimizer-step hook. Gradient-free;"""
    update_ema_bias(self.cosine_router, device_mesh=device_mesh)
# fmt: on


def _sum_over_mesh(local: torch.Tensor, device_mesh: DeviceMesh | None) -> torch.Tensor:
    """Sum a per-rank tensor over every rank of ``device_mesh`` (unchanged without a mesh)."""
    if device_mesh is None:
        return local
    return DTensor.from_local(local, device_mesh=device_mesh, placements=[Partial()] * device_mesh.ndim).full_tensor()




def build_moe_controller_callbacks(
    _iter_generation_moe_blocks: Callable[[torch.nn.Module], Iterator[tuple[str, GenerationMoEControllerStatePort]]],
) -> tuple[MoEUpdateCallbackPort, MoEUpdateCallbackPort, MoESyncCallbackPort, MoESyncCallbackPort]:
    def update_expert_biases(
        net: torch.nn.Module,
        device_mesh: DeviceMesh | None = None,
    ) -> None:
        """Update every routing-load bias after one batched reduction of all layer counts."""
        blocks = [
            module
            for _, module in _iter_generation_moe_blocks(net)
            if module.aux_loss_free_load_balancing_config.enabled
        ]
        if not blocks:
            return

        global_counts = torch.stack([module.tokens_per_expert for module in blocks])  # [L,E]
        if device_mesh is not None:
            global_counts = DTensor.from_local(
                global_counts,
                device_mesh=device_mesh,
                placements=[Partial()] * device_mesh.ndim,
            ).full_tensor()  # [L,E]

        for module, counts in zip(blocks, global_counts, strict=True):  # counts: [E]
            update_bias_from_global_counts(module, counts)

    def update_router_biases(net: torch.nn.Module, device_mesh: DeviceMesh | None = None) -> None:
        """Update EMA router biases on every enabled generation-tower MoE block."""
        for _, module in _iter_generation_moe_blocks(net):
            if module.cosine_router.input_centering == "ema":
                update_router_bias(module, device_mesh=device_mesh)

    @torch.no_grad()
    def sync_expert_biases_to_ema(net: torch.nn.Module, net_ema: torch.nn.Module) -> None:
        """Mirror generation-tower expert-bias buffers from ``net`` into ``net_ema``."""
        ema_blocks = {
            name: module
            for name, module in _iter_generation_moe_blocks(net_ema)
            if module.aux_loss_free_load_balancing_config.enabled
        }
        for name, source in _iter_generation_moe_blocks(net):
            target = ema_blocks.get(name)
            if (
                source.aux_loss_free_load_balancing_config.enabled
                and target is not None
                and hasattr(target, "expert_bias")
            ):
                target.expert_bias.copy_(source.expert_bias)  # [E]

    @torch.no_grad()
    def sync_router_biases_to_ema(net: torch.nn.Module, net_ema: torch.nn.Module) -> None:
        """Mirror generation-tower router-bias buffers from ``net`` into ``net_ema``."""
        ema_blocks = {
            name: module
            for name, module in _iter_generation_moe_blocks(net_ema)
            if module.cosine_router.input_centering == "ema"
        }
        for name, source in _iter_generation_moe_blocks(net):
            target = ema_blocks.get(name)
            if source.cosine_router.input_centering == "ema" and target is not None:
                target.cosine_router.router_bias.copy_(source.cosine_router.router_bias)  # [D]

    return update_expert_biases, update_router_biases, sync_expert_biases_to_ema, sync_router_biases_to_ema

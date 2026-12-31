# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import torch

try:
    import wandb
except ImportError:
    wandb = None  # type: ignore[assignment]
from torch.distributed.tensor import DTensor, Partial

from cosmos_framework.callbacks.every_n import EveryN
from cosmos_framework.callbacks.moe_callback_utils import first_dtensor_device_mesh, tower_moe_block
from cosmos_framework.trainer.pipelines.base import PipelineBase

if TYPE_CHECKING:
    from cosmos_framework.trainer.trainer import Trainer
from cosmos_framework.parallelism import context as distributed


def compute_expert_heatmap(vfm: torch.nn.Module) -> dict[str, torch.Tensor]:
    """
    Compute the heatmap for the MoE blocks in the language model.

    The heatmap is a dictionary with keys set to ["und", "gen"] and values set to
    a tensor of shape (num_layers, num_experts).

    Each element of the tensor is the average number of tokens routed to each expert for a
    given layer. The sum of the elements in each row should be equal to that tower's
    experts-per-token (``mlp_module.top_k``), which is ``config.num_experts_per_tok`` unless
    the gen tower overrides it via ``gen_moe_top_k``.

    For dense models, the heatmap is an empty dictionary. A tower the model was built without
    (e.g. no und pathway when the generator is paired with an external reasoner) is omitted.

    Without a device mesh (no DTensor parameters, e.g. single-process debugging) the result is an
    empty dictionary as well, like the stability and co-activation metrics, and the routing
    counters are left untouched: reading them resets them.
    """
    with torch.no_grad():
        num_layers = len(vfm.language_model.model.layers)

        device_mesh = first_dtensor_device_mesh(vfm.language_model.model.layers)
        if device_mesh is None:
            return {}

        expert_heatmaps = {}
        for tower in ["und", "gen"]:
            expert_heatmaps_per_layer = []

            for layer_idx in range(num_layers):
                layer_module = vfm.language_model.model.layers[layer_idx]
                mlp_module = tower_moe_block(layer_module, tower)
                if mlp_module is not None:
                    # This is accumulated across all iterations.
                    total_tokens_per_expert = mlp_module.get_total_tokens_per_expert()
                    total_tokens = mlp_module.get_total_tokens()

                    # Compute the average across all ranks.
                    total_tokens_per_expert = DTensor.from_local(
                        total_tokens_per_expert,
                        device_mesh=device_mesh,
                        placements=[Partial()] * device_mesh.ndim,
                    ).full_tensor()
                    total_tokens = DTensor.from_local(
                        total_tokens,
                        device_mesh=device_mesh,
                        placements=[Partial()] * device_mesh.ndim,
                    ).full_tensor()

                    mean_tokens_per_expert = total_tokens_per_expert.float() / total_tokens.float()  # [num_experts]
                    expert_heatmaps_per_layer.append(mean_tokens_per_expert)

            if len(expert_heatmaps_per_layer) > 0:
                expert_heatmaps[tower] = torch.stack(expert_heatmaps_per_layer, dim=0)  # [num_layers,num_experts]

        return expert_heatmaps


class ExpertHeatmap(EveryN):
    """
    Plots the expert heatmap for the MoE blocks in the language model.

    Args:
        every_n (int): Number of iterations to log the expert heatmap.
    """

    def __init__(self, every_n: int = 1000) -> None:
        super().__init__(every_n=every_n)

    def every_n_impl(
        self,
        trainer: Trainer,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int,
    ) -> None:
        expert_heatmaps = compute_expert_heatmap(model.net)

        if distributed.is_rank0() and wandb.run:
            for tower, heatmap in expert_heatmaps.items():
                fig, ax = plt.subplots()
                im = ax.imshow(heatmap.cpu().numpy())
                ax.set_xlabel("Experts")
                ax.set_ylabel("Layers")
                plt.colorbar(im, ax=ax)
                wandb.log(
                    {
                        f"expert_heatmap/{tower}": fig,
                    },
                    step=iteration,
                )
                plt.close(fig)

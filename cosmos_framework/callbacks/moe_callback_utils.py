# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Model lookups shared by the MoE monitoring callbacks.

The callbacks must not assume that both MoT pathways exist. A MoT built without its
understanding pathway (for example a generator paired with an external, frozen reasoner)
has neither the und attention projections (``q_proj``, ...) nor the und MLP (``mlp``), and
one built without its generation pathway has no ``mlp_moe_gen``.
"""

from __future__ import annotations

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import Qwen3VLMoeTextSparseMoeBlock

# Decoder-layer attribute that holds each tower's MLP.
_TOWER_MLP_ATTRIBUTES: dict[str, str] = {"und": "mlp", "gen": "mlp_moe_gen"}


def first_dtensor_device_mesh(module: torch.nn.Module) -> DeviceMesh | None:
    """Return the device mesh of the first DTensor parameter in ``module``, or ``None`` if it has none.

    Used to all-reduce the MoE routing counters over the ranks that shard the decoder layers,
    without naming a particular parameter that one pathway may not have.
    """
    for parameter in module.parameters():
        if isinstance(parameter, DTensor):
            return parameter.device_mesh
    return None


def tower_moe_block(layer: torch.nn.Module, tower: str) -> Qwen3VLMoeTextSparseMoeBlock | None:
    """Return ``layer``'s MoE block for ``tower`` (``"und"`` or ``"gen"``).

    ``None`` when the layer's MLP for that tower is dense, or when the model was built without
    that tower's pathway, so callers skip the tower instead of raising ``AttributeError``.
    """
    mlp = getattr(layer, _TOWER_MLP_ATTRIBUTES[tower], None)
    return mlp if isinstance(mlp, Qwen3VLMoeTextSparseMoeBlock) else None

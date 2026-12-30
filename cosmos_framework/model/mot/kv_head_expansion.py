# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Grow the generation pathway's K/V projections from GQA to more KV heads (e.g. MHA).

A GQA layer with ``H`` query heads and ``H_kv`` KV heads lets query head ``h`` read KV head
``h // (H / H_kv)``. Repeating each KV head of the K/V projections ``n_rep`` times along the
output dim (``repeat_interleave``) therefore yields a layer with ``H_kv * n_rep`` KV heads that
computes exactly the same attention. Training then breaks the symmetry on its own: the copies
of one KV head serve different query heads, so they receive different gradients.
"""

import torch
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor

# Parameter-name suffixes of the generation-pathway K/V projections whose output dim is
# ``num_kv_heads * head_dim``.
GEN_KV_PROJECTION_SUFFIXES: tuple[str, ...] = (
    "k_proj_moe_gen.weight",
    "k_proj_moe_gen.bias",
    "v_proj_moe_gen.weight",
    "v_proj_moe_gen.bias",
)
_GEN_KV_WEIGHT_SUFFIXES: tuple[str, ...] = tuple(
    suffix for suffix in GEN_KV_PROJECTION_SUFFIXES if suffix.endswith(".weight")
)


def is_gen_kv_projection_key(key: str, *, weight_only: bool = False) -> bool:
    """Return True iff ``key`` names a generation-pathway K/V projection parameter (exact module segment)."""
    suffixes = _GEN_KV_WEIGHT_SUFFIXES if weight_only else GEN_KV_PROJECTION_SUFFIXES
    return any(key == suffix or key.endswith("." + suffix) for suffix in suffixes)


def repeat_kv_heads(tensor: torch.Tensor, head_dim: int, n_rep: int) -> torch.Tensor:
    """Repeat each KV head of a K/V projection weight ``[H_kv*D, in]`` or bias ``[H_kv*D]``.

    Returns ``[H_kv*n_rep*D, ...]`` whose head ``j`` is input head ``j // n_rep``. A ``DTensor`` is
    gathered, expanded, and re-sharded with its original mesh and placements, so every rank must
    call this collectively.
    """
    if tensor.shape[0] % head_dim != 0:
        raise ValueError(f"Leading dim {tensor.shape[0]} is not a multiple of head_dim={head_dim}")
    if isinstance(tensor, DTensor):
        expanded = repeat_kv_heads(tensor.full_tensor(), head_dim, n_rep)
        # ``src_data_rank=None``: every rank holds the same full tensor, so each just keeps its shard.
        return distribute_tensor(expanded, tensor.device_mesh, tensor.placements, src_data_rank=None)
    return tensor.unflatten(0, (-1, head_dim)).repeat_interleave(n_rep, dim=0).flatten(0, 1)


def find_gen_attention_head_dim(model: nn.Module) -> int:
    """Return the ``head_dim`` shared by every generation-pathway attention module in ``model``."""
    head_dims = {
        int(module.head_dim)
        for module in model.modules()
        if hasattr(module, "k_proj_moe_gen") and isinstance(getattr(module, "head_dim", None), int)
    }
    if len(head_dims) != 1:
        raise ValueError(f"Expected one generation-pathway attention head_dim, found {sorted(head_dims)}")
    return head_dims.pop()

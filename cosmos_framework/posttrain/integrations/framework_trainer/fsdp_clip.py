# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Preserve PyTorch 2.13's DTensor L2 clipping while dispatching the two foreach calls locally."""

from typing import cast

import torch
from torch.distributed.tensor import DTensor, Shard


@torch.no_grad()
def clip_grad_norm_(parameters: list[torch.nn.Parameter], max_norm: float) -> tuple[torch.Tensor, str]:
    """Return the original global norm and the implementation used for this step."""
    grads = [p.grad for p in parameters if p.grad is not None]
    first = grads[0] if grads else None
    if (
        torch.__version__.split(".")[:2] != ["2", "13"]
        or type(first) is not DTensor
        or first.device.type not in ("cpu", "cuda")
        or first.device_mesh.ndim != 1
        or any(
            type(g) is not DTensor
            or g.device_mesh != first.device_mesh
            or g.placements != (Shard(0),)
            or g.device != first.device
            or g.dtype != torch.float32
            or g.layout != torch.strided
            for g in grads
        )
    ):
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm), "stock"

    # This private placement is specific to the pinned DTensor implementation.
    # Stock stack(_foreach_norm(grads, 2.0)) holds one partial norm per parameter.
    # Keep empty shards and the list order. Reducing a local total instead would
    # change the FP32 reduction tree and the coefficient near the clip threshold.
    from torch.distributed.tensor._ops._math_ops import _NormPartial

    # The guard above checked every gradient on this mesh, including empty shards.
    shards = [g.to_local() for g in cast(list[DTensor], grads)]  # list of [*local_shard]
    local_norms = torch.stack(torch._foreach_norm(shards, 2.0))  # [P]
    norms = DTensor.from_local(
        local_norms, device_mesh=first.device_mesh, placements=(_NormPartial(norm_type=2.0),), run_check=False
    )  # [P]
    total = torch.linalg.vector_norm(norms, 2.0)  # [] replicated
    coefficient = torch.clamp(float(max_norm) / (total + 1e-6), max=1.0)  # [] replicated
    # Elementwise operations on the replicated norm preserve its DTensor placement.
    torch._foreach_mul_(shards, cast(DTensor, coefficient).to_local())
    return total, "fsdp_local_foreach"

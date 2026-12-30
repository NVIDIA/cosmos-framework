# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""All-gather a bucket's FSDP shards straight into caller-owned destination views.

`DTensor.full_tensor()` allocates the gathered tensor, and publication then copies it into the
transfer buffer. Gathering into the transfer buffer's own views removes that allocation and copy.

Whether an entry gathers directly is a function of its global shape, placements and mesh only, so
every rank of a collective takes the same branch and issues the same NCCL calls in the same order.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard


class SendScratch:
    """Reusable per-dtype buffers for casting a LOCAL shard to the wire dtype before its gather.

    Casting the shard instead of the gathered tensor keeps the temporary at 1/world of the
    entry. Entries run one after another on one stream, and the blocking collective orders the
    next cast after the previous gather, so one buffer per dtype serves the whole stream.
    """

    def __init__(self) -> None:
        self._flat: dict[torch.dtype, torch.Tensor] = {}

    def prepare(self, sources: Mapping[str, Any], views: Mapping[str, torch.Tensor]) -> None:
        """Validate the whole bucket and reserve local casts before ranks enter its collectives."""
        for source, out, group in _entries(sources, views):  # tensors: [*full_shape] or sharded
            if group is not None and source.dtype != out.dtype:
                self._view(source.to_local(), out.dtype)

    def _view(self, shard: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:  # returns [*shard_shape]
        n = shard.numel()
        flat = self._flat.get(dtype)
        if flat is None or flat.numel() < n:
            flat = torch.empty(n, dtype=dtype, device=shard.device)
            self._flat[dtype] = flat
        return flat[:n].view(shard.shape)  # [*shard_shape]

    def cast(self, shard: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:  # returns [*shard_shape]
        out = self._view(shard, dtype)  # [*shard_shape]
        out.copy_(shard)
        return out


def direct_gather_group(source: Any) -> Any | None:
    """The process group that gathers `source` along dim 0 with one collective, or None.

    Direct gathering needs the rank-ordered concatenation of equal dim-0 shards: a single
    `Shard(0)` mesh dimension (every other one `Replicate`, as in HSDP) whose size divides dim 0.
    Everything else -- plain tensors, uneven shards, other placements -- takes the
    `full_tensor()` path.
    """
    if not isinstance(source, DTensor):
        return None
    placements = source.placements
    shard_dims = [dim for dim, placement in enumerate(placements) if isinstance(placement, Shard)]
    if len(shard_dims) != 1 or placements[shard_dims[0]].dim != 0:
        return None
    if any(not isinstance(p, Replicate) for dim, p in enumerate(placements) if dim != shard_dims[0]):
        return None
    mesh = source.device_mesh
    if source.shape[0] % mesh.size(shard_dims[0]):
        return None
    return mesh.get_group(shard_dims[0])


def _entries(
    sources: Mapping[str, Any], views: Mapping[str, torch.Tensor]
) -> Iterator[tuple[Any, torch.Tensor, Any | None]]:
    if set(sources) != set(views):
        raise ValueError(
            f"gather sources and destinations disagree: only in sources {sorted(set(sources) - set(views))}, "
            f"only in destinations {sorted(set(views) - set(sources))}"
        )
    for name in sorted(views):
        source, out = sources[name], views[name]
        if tuple(source.shape) != tuple(out.shape):
            raise ValueError(f"{name!r} has shape {tuple(source.shape)} but its destination is {tuple(out.shape)}")
        yield source, out, direct_gather_group(source)


def gather_into(
    sources: Mapping[str, Any],  # values: shards, DTensors or plain tensors
    views: Mapping[str, torch.Tensor],  # values: [*wire_shape], contiguous
    scratch: SendScratch,
) -> None:
    """Write every entry's full tensor into its destination view, casting to the view's dtype.

    Args:
        sources: name -> sharded or plain source tensor; keys must equal `views`.
        views: name -> writable destination of the entry's full wire shape and dtype.
        scratch: send-side cast buffers shared by the entries of one stream.
    """
    for source, out, group in _entries(sources, views):  # tensors: [*full_shape] or sharded
        if group is None:
            full_tensor = getattr(source, "full_tensor", None)
            out.copy_((full_tensor() if callable(full_tensor) else source).detach())
            continue
        shard = source.detach().to_local()  # [rows/world, *rest]
        if shard.dtype != out.dtype:
            shard = scratch.cast(shard, out.dtype)
        dist.all_gather_into_tensor(out.view(-1), shard.contiguous().view(-1), group=group)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Read immutable image and routing columns for generation and training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.data.agent.rows import IMAGE_FIELDS, ROUTE_FIELDS, validate_ref
from cosmos_framework.posttrain.storage import get_storage_client

if TYPE_CHECKING:
    import torch


def _packed(column: torch.Tensor) -> torch.Tensor:
    """TQ already packed variable-length requests in key order. Borrow its contiguous buffer."""
    import torch

    if not column.is_nested:
        return column.flatten(0, 1)
    lengths = getattr(column, "lengths", None)
    if column.layout == torch.jagged and column.is_contiguous() and lengths is not None and lengths() is None:
        return column.values()
    return torch.cat(column.unbind(), dim=0)


def fetch(
    ns: str | None,
    sid: str,
    pieces: Sequence[Mapping[str, Any]],
    images: Sequence[Mapping[str, Any]],
) -> tuple[torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]]]:
    """One batch per shard and field set. Preserve repeats and the segment's request order."""
    client = get_storage_client()
    groups: dict[tuple[int, str, tuple[str, ...]], list[str]] = {}

    def add(obj: Mapping[str, Any], key: str, fields: tuple[str, ...]) -> None:
        ref = obj["tq"]
        validate_ref(ref, ns, key, client.launch_id)
        groups.setdefault((ref["shard"], ref["namespace"], fields), []).append(key)

    for piece in pieces:
        add(piece, f"route/{sid}/{piece['request_id']}", ROUTE_FIELDS)
    unique = {}
    for image in images:
        digest = image["sha256"]
        if digest in unique:
            if unique[digest] != image["tq"]:
                raise ValueError("Conflicting references for the same processed image")
            continue
        add(image, f"image/{digest}", IMAGE_FIELDS)
        unique[digest] = image["tq"]
    by_key = {}
    routing = None
    batches = client.tensor_batches(groups)
    for group, batch in batches.items():
        keys = groups[group]
        if group[2] == ROUTE_FIELDS:
            column = batch["routing"]
            if len(keys) != len(pieces):
                raise ValueError("Routing for a single session spans multiple shards")
            for piece, value in zip(pieces, column.unbind(), strict=True):
                if tuple(value.shape) != tuple(piece["shape"]) or str(value.dtype) != f"torch.{piece['dtype']}":
                    raise ValueError(f"Unexpected routing layout for request {piece['request_id']}")
            routing = _packed(column)
        else:
            for key, pixels, grid in zip(
                keys, batch["pixel_values"].unbind(), batch["image_grid_thw"].unbind(), strict=True
            ):
                by_key[key] = (pixels, grid)
    items = [by_key[ref["tq"]["key"]] for ref in images]
    for ref, (_, grid) in zip(images, items, strict=True):
        if "grid_thw" in ref and grid.tolist() != ref["grid_thw"]:
            raise ValueError("Stored grid differs from the admitted image grid")
    return routing, items

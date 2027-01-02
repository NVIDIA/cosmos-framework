# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Pack selected-token forwards over variable-length recorded rows."""

from typing import Any

import torch

# Retain document boundaries until the model validates each grid against its own placeholders.
IMAGE_COUNTS = "_recorded_image_counts"


def _images(media: list[dict[str, torch.Tensor]]) -> dict[str, Any]:
    """Keep original document and within-document image order, including empty text rows."""
    counts, patches, grids = [], [], []
    for i, item in enumerate(media):
        if not item:
            counts.append(0)
            continue
        if set(item) != {"pixel_values", "image_grid_thw"}:
            raise ValueError(f"Recorded document {i} requires paired image pixels and grids only")
        x, grid = item["pixel_values"], item["image_grid_thw"]  # [P,D], [I,3]
        if (
            not isinstance(x, torch.Tensor)
            or not isinstance(grid, torch.Tensor)
            or x.ndim != 2
            or not x.shape[1]
            or x.device.type != "cpu"
            or not x.is_floating_point()
            or grid.ndim != 2
            or grid.device.type != "cpu"
            or grid.shape[1] != 3
            or not len(grid)
            or grid.dtype != torch.long
            or bool((grid <= 0).any())
            or x.shape[0] != int(grid.prod(dim=1).sum())
        ):
            raise ValueError(f"Recorded document {i} has invalid image patches or grids")
        if patches and (x.dtype != patches[0].dtype or x.shape[1] != patches[0].shape[1]):
            raise ValueError("Recorded images in one pack must have the same patch width and dtype")
        counts.append(len(grid))
        patches.append(x)
        grids.append(grid)
    if not patches:
        return {}
    return {
        "pixel_values": torch.cat(patches, dim=0) if len(patches) > 1 else patches[0],
        "image_grid_thw": torch.cat(grids, dim=0) if len(grids) > 1 else grids[0],
        IMAGE_COUNTS: tuple(counts),
    }


def pack_recorded_batch(
    input_ids: list[torch.Tensor], positions: list[torch.Tensor], *, media: list[dict[str, torch.Tensor]] | None = None
) -> dict[str, Any]:
    """Concatenate CPU rows [1,L_i] and shift each row's local predictor indices [K_i].

    The last position of each document must never predict the first token of the next one.
    Logical document lengths describe attention boundaries; they differ from the counts of
    selected targets, which stay in row-major order for the objective and teacher signals.
    """
    if not input_ids or len(input_ids) != len(positions):
        raise ValueError("packing requires a nonempty list of rows and one predictor list per row")
    lengths: list[int] = []
    absolute: list[torch.Tensor] = []
    offset = 0
    for ids, keep in zip(input_ids, positions, strict=True):
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 2:
            raise ValueError(f"expected a recorded input of shape [1,L] with L >= 2, got {tuple(ids.shape)}")
        length = ids.shape[1]
        if keep.ndim != 1 or keep.dtype != torch.long or not keep.numel():
            raise ValueError("expected a nonempty vector of recorded predictor indices")
        if bool(((keep < 0) | (keep >= length - 1)).any()):
            raise ValueError("a recorded predictor must target a token inside its own document")
        lengths.append(length)
        absolute.append(keep + offset)  # [K_i]
        offset += length

    if media is not None and len(media) != len(lengths):
        raise ValueError("Expected an image entry for each recorded document")
    tokens = torch.cat(input_ids, dim=1)  # [1,T]
    return {
        "input_ids": tokens,
        "attention_mask": torch.ones_like(tokens),  # [1,T]
        "logits_to_keep": torch.cat(absolute),  # [sum K_i]
        "sequence_lengths": lengths,
        **(_images(media) if media is not None else {}),
    }

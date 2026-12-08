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

"""Sparse/dense tensor conversion and temporal tensor utilities for the UniAE model.

Model-side members of the source ``uniae/models/utils.py`` (tensor operations, temporal
utilities and sparse/dense media conversion). Crop/resize preprocessing lives in
``cosmos_framework.data.tokenizer.visual.model_batch`` and ``SampleLogger`` in
``cosmos_framework.evaluation.tokenizer.visual.sample_logger``.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from einops import rearrange

from cosmos_framework.data.tokenizer.visual.task_types import TaskFamily, task_type_is
from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
    _compute_coord_hash as _compute_coord_hash,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
    _match_target_coordinates as _match_target_coordinates,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
    _reconstruct_in_target_batch_order as _reconstruct_in_target_batch_order,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
    reconstruct_from_temporal_slices as reconstruct_from_temporal_slices,
)

_MAX_SPARSE_COORDINATE = 1023
_SPARSE_COORDINATE_DTYPES = frozenset(
    {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.uint16, torch.uint32, torch.uint64}
)

# =============================================================================
# Tensor Operations
# =============================================================================


def average_with_scatter_add(features: torch.Tensor, batch_mapping: torch.Tensor) -> torch.Tensor:
    """Average features per batch using scatter_add.

    Args:
        features: Feature tensor of shape (N, feature_dim).
        batch_mapping: Tensor mapping each feature to its batch index.

    Returns:
        Averaged features of shape (num_batches, feature_dim).
    """
    device = features.device
    feature_dim = features.shape[1]
    num_original_batches = batch_mapping.max().item() + 1

    averaged_feats = torch.zeros((num_original_batches, feature_dim), dtype=features.dtype, device=device)
    batch_mapping = batch_mapping.long()

    counts = torch.zeros(num_original_batches, dtype=torch.float32, device=device)
    counts.scatter_add_(0, batch_mapping, torch.ones_like(batch_mapping, dtype=torch.float32))

    averaged_feats.scatter_add_(0, batch_mapping.unsqueeze(1).expand(-1, feature_dim), features)

    counts = counts.clamp(min=1)
    averaged_feats = averaged_feats / counts.unsqueeze(1)

    return averaged_feats


# =============================================================================
# Temporal Utilities
# =============================================================================


def split_temporal_dimension(x: torch.Tensor, t_fix: int) -> tuple[torch.Tensor, int, int, int, int, int, int, int]:
    """Split a 5D tensor along temporal dimension for batch processing.

    Args:
        x: Input tensor of shape (B, C, T, H, W).
        t_fix: Fixed temporal dimension to split into.

    Returns:
        Tuple of (x_flat, b, t_i, t_fix, h, w, c, padding).
    """
    b, c, t, h, w = x.shape
    padding = 0
    if t % t_fix != 0:
        padding = t_fix - t % t_fix
    if padding > 0:
        pad = (0, padding, 0, 0, 0, 0)
        x = rearrange(x, "b c t h w -> (b c) h w t")
        x = torch.nn.functional.pad(x, pad, mode="reflect")
        x = rearrange(x, "(b c) h w t -> b c t h w", b=b)
    t_padded = t + padding
    t_i = t_padded // t_fix
    x_flat = rearrange(
        x,
        "b c (t_i t_fix) h w -> (b t_i) c t_fix h w",
        t_i=t_i,
        t_fix=t_fix,
    )
    return x_flat, b, t_i, t_fix, h, w, c, padding


def restore_original_shape(
    x_processed: torch.Tensor,
    b: int,
    t_i: int,
    t_fix: int,
    h: int,
    w: int,
    c: int,
    padding: int,
) -> torch.Tensor:
    """Restore original shape after temporal split processing.

    Args:
        x_processed: Processed tensor.
        b: Original batch size.
        t_i: Number of temporal splits.
        t_fix: Fixed temporal dimension.
        h: Height.
        w: Width.
        c: Channels.
        padding: Amount of temporal padding applied.

    Returns:
        Tensor restored to original shape.
    """
    x_original_padded = rearrange(
        x_processed,
        "(b t_i) t_fix c h w -> b c (t_i t_fix) h w",
        t_i=t_i,
        t_fix=t_fix,
        b=b,
        h=h,
        w=w,
        c=c,
    )
    if padding > 0:
        x_original = x_original_padded[:, :, :-padding, :, :]
    else:
        x_original = x_original_padded
    return x_original


# =============================================================================
# Image/Video Processing
# =============================================================================


@lru_cache(maxsize=128)
def _get_cached_sparse_coords(
    batch: int,
    num_temporal_patches: int,
    num_height_patches: int,
    num_width_patches: int,
    feature_shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Size, tuple[slice, ...]]:
    """Build and cache canonical sparse metadata for fixed input shapes.

    Coordinate templates are cached on CPU so the LRU does not pin GPU memory
    across many distinct shapes or devices.
    """
    coords = (
        torch.stack(
            torch.meshgrid(
                torch.arange(batch),
                torch.arange(num_temporal_patches),
                torch.arange(num_height_patches),
                torch.arange(num_width_patches),
                torch.arange(1),
                indexing="ij",
            ),
            dim=-1,
        )
        .reshape(-1, 5)
        .int()
    )
    tokens_per_batch = num_temporal_patches * num_height_patches * num_width_patches
    layout = tuple(
        slice(batch_idx * tokens_per_batch, (batch_idx + 1) * tokens_per_batch) for batch_idx in range(batch)
    )
    shape = torch.Size((batch, *feature_shape))
    return coords, shape, layout


def batch_tensor_to_sparse(batch_tensor: torch.Tensor, patch_size: tuple[int, int, int]) -> SparseTensor:
    """Convert a batch tensor to SparseTensor.

    Args:
        batch_tensor: Input tensor of shape [B, C, H, W], [B, H, W, C], or [B, T, H, W, C].
        patch_size: Patch size (Pt, Ph, Pw).

    Returns:
        SparseTensor with patches as features.
    """
    Pt, Ph, Pw = patch_size
    if batch_tensor.dim() == 4:
        if batch_tensor.shape[1] == 3:
            batch_tensor = rearrange(batch_tensor, "b c h w -> b h w c")  # [B,H,W,C]
        batch_tensor = batch_tensor.unsqueeze(1)  # [B,1,H,W,C]
        if Pt > 1:
            temporal_padding = batch_tensor.new_zeros(
                (batch_tensor.shape[0], Pt - 1, *batch_tensor.shape[2:])
            )  # [B,Pt-1,H,W,C]
            batch_tensor = torch.cat((batch_tensor, temporal_padding), dim=1)  # [B,Pt,H,W,C]
    batch, T, H, W, _ = batch_tensor.shape
    assert T % Pt == 0 and H % Ph == 0 and W % Pw == 0
    num_temporal_patches = T // Pt
    num_height_patches = H // Ph
    num_width_patches = W // Pw
    # reshape to (T//Pt, H//Ph, W//Pw, Pt*Ph*Pw*C)
    feats = rearrange(
        batch_tensor,
        "b (nt pt) (nh ph) (nw pw) c -> (b nt nh nw) (pt ph pw c)",
        nt=num_temporal_patches,
        nh=num_height_patches,
        nw=num_width_patches,
        pt=Pt,
        ph=Ph,
        pw=Pw,
    )
    coords, shape, layout = _get_cached_sparse_coords(
        batch,
        num_temporal_patches,
        num_height_patches,
        num_width_patches,
        tuple(feats.shape[1:]),
    )
    if coords.device != feats.device:
        coords = coords.to(device=feats.device)
    return SparseTensor(
        feats=feats,
        coords=coords,
        shape=shape,
        layout=list(layout),
        has_special_tokens=False,
    )


def _infer_uniform_batch_grid_shape(sparse_tensor: SparseTensor) -> tuple[int, int, int, int] | None:
    """Infer a uniform (T, H, W, Z) patch grid for all batches when possible."""
    if sparse_tensor.shape[0] == 0:
        return 0, 0, 0, 0

    if sparse_tensor.coords.shape[0] == 0 or sparse_tensor.coords.shape[1] != 5:
        return None
    if sparse_tensor.coords.dtype not in _SPARSE_COORDINATE_DTYPES:
        return None

    batch_size = int(sparse_tensor.shape[0])
    coords = sparse_tensor.coords.long()  # [N,5]
    batch_indices = coords[:, 0]  # [N]
    spatial_coords = coords[:, 1:]  # [N,4]
    invalid_coordinate_mask = (coords < 0) | (coords > _MAX_SPARSE_COORDINATE)  # [N,5]
    invalid_coordinate_mask[:, 0] |= batch_indices >= batch_size  # [N,5]
    if bool(invalid_coordinate_mask.any()):
        return None

    seq_lens = sparse_tensor.get_batch_seq_lens()
    if len(seq_lens) != batch_size or not seq_lens or any(seq_len <= 0 for seq_len in seq_lens):
        return None
    if len(set(seq_lens)) != 1:
        return None

    device = sparse_tensor.coords.device

    max_per_axis = []
    for axis in range(spatial_coords.shape[1]):
        axis_max = torch.full((batch_size,), -1, dtype=torch.long, device=device)  # [B]
        axis_max = axis_max.scatter_reduce(
            0,
            batch_indices,
            spatial_coords[:, axis],
            reduce="amax",
            include_self=True,
        )  # [B]
        max_per_axis.append(axis_max)

    grid_shape = torch.stack(max_per_axis, dim=1) + 1  # [B,4]
    temporal_min = torch.full((batch_size,), torch.iinfo(torch.long).max, dtype=torch.long, device=device)  # [B]
    temporal_min = temporal_min.scatter_reduce(
        0,
        batch_indices,
        spatial_coords[:, 0],
        reduce="amin",
        include_self=True,
    )  # [B]
    image_like_batches = temporal_min == grid_shape[:, 0] - 1  # [B]
    if bool(image_like_batches.all()):
        grid_shape[:, 0] = 1
    elif bool((temporal_min != 0).any()):
        return None

    if not torch.equal(grid_shape, grid_shape[0].unsqueeze(0).expand_as(grid_shape)):
        return None

    t, h, w, z = (int(dim) for dim in grid_shape[0].tolist())
    if seq_lens[0] != t * h * w * z:
        return None

    return t, h, w, z


def _canonical_sparse_features(
    sparse_tensor: SparseTensor,
    grid_shape: tuple[int, int, int, int],
) -> torch.Tensor | None:
    """Return features in canonical `[batch, time, height, width, depth]` row order."""
    batch_size = int(sparse_tensor.shape[0])
    T, H, W, Z = grid_shape
    coords = sparse_tensor.coords.long()  # [N,5]
    batch_indices = coords[:, 0]  # [N]
    temporal_coords = coords[:, 1]  # [N]
    if T == 1:
        temporal_origins = torch.full(
            (batch_size,), torch.iinfo(torch.long).max, dtype=torch.long, device=coords.device
        )  # [B]
        temporal_origins = temporal_origins.scatter_reduce(
            0,
            batch_indices,
            temporal_coords,
            reduce="amin",
            include_self=True,
        )  # [B]
        temporal_coords = temporal_coords - temporal_origins[batch_indices]  # [N]

    linear_indices = (((batch_indices * T + temporal_coords) * H + coords[:, 2]) * W + coords[:, 3]) * Z + coords[
        :, 4
    ]  # [N]
    canonical_indices = torch.arange(linear_indices.numel(), device=coords.device)  # [N]
    if torch.equal(linear_indices, canonical_indices):
        return sparse_tensor.feats
    canonical_order = torch.argsort(linear_indices)  # [N]
    sorted_indices = linear_indices[canonical_order]  # [N]
    if not torch.equal(sorted_indices, canonical_indices):
        return None
    return sparse_tensor.feats.index_select(0, canonical_order)  # [N,P]


def sparse_to_batched_tensor(
    sparse_tensor: SparseTensor,
    patch_size: tuple[int, int, int],
    var_patch_axis: int = 0,
    task_type: str = "image",
    channels: int = 3,
) -> torch.Tensor | None:
    """Convert a uniform SparseTensor batch to a dense `[B, T, C, H, W]` tensor."""
    Pt, Ph, Pw = patch_size
    full_patch_size = [Pt, Ph, Pw, channels]
    variable_factor = np.prod(full_patch_size) // sparse_tensor.feats.shape[1]
    select_size = full_patch_size[var_patch_axis] // variable_factor
    if var_patch_axis == 0:
        Pt = select_size
    else:
        raise ValueError("variable_axis value wrong")

    grid_shape = _infer_uniform_batch_grid_shape(sparse_tensor)
    if grid_shape is None:
        return None

    batch_size = sparse_tensor.shape[0]
    if batch_size == 0:
        return sparse_tensor.feats.new_empty((0, 0, channels, 0, 0))

    T, H, W, Z = grid_shape
    if Z != 1:
        return None

    canonical_feats = _canonical_sparse_features(sparse_tensor, grid_shape)  # [N,P]
    if canonical_feats is None:
        return None

    images = rearrange(
        canonical_feats,
        "(b t h w) (Pt Ph Pw c) -> b (t Pt) c (h Ph) (w Pw)",
        b=batch_size,
        t=T,
        h=H,
        w=W,
        Pt=Pt,
        Ph=Ph,
        Pw=Pw,
    )

    if task_type_is(task_type, TaskFamily.IMAGE_RECONSTRUCTION) and images.shape[1] > 1:
        images = images[:, 0:1]

    return images


def sparse_to_img_list(
    sparse_tensor: SparseTensor,
    patch_size: tuple[int, int, int],
    var_patch_axis: int = 0,
    task_type: str = "image",
    channels: int = 3,
) -> list[torch.Tensor]:
    """Convert SparseTensor to a list of image tensors.

    Args:
        sparse_tensor: Input SparseTensor to convert.
        patch_size: Tuple of (Pt, Ph, Pw) patch dimensions.
        var_patch_axis: Axis with variable patch size.
        task_type: Type of task (e.g., "image", "video").
        channels: Number of channels.

    Returns:
        List of image tensors. Empty batch elements use shape ``[0, C, 0, 0]``.
    """
    Pt, Ph, Pw = patch_size

    # Select patch_size based on input
    full_patch_size = [Pt, Ph, Pw, channels]
    variable_factor = np.prod(full_patch_size) // sparse_tensor.feats.shape[1]
    select_size = full_patch_size[var_patch_axis] // variable_factor
    if var_patch_axis == 0:
        Pt = select_size
    else:
        raise ValueError("variable_axis value wrong")

    batched_tensor = sparse_to_batched_tensor(
        sparse_tensor,
        patch_size,
        var_patch_axis=var_patch_axis,
        task_type=task_type,
        channels=channels,
    )
    if batched_tensor is not None:
        return [image for image in batched_tensor]

    images = []
    for batch_idx in range(sparse_tensor.shape[0]):
        batch_sparse_tensor = sparse_tensor[batch_idx]
        if batch_sparse_tensor.coords.shape[0] == 0:
            empty_image = batch_sparse_tensor.feats.new_empty((0, channels, 0, 0))  # [0,C,0,0]
            images.append(empty_image)
            continue
        grid_shape = _infer_uniform_batch_grid_shape(batch_sparse_tensor)
        canonical_feats = None if grid_shape is None else _canonical_sparse_features(batch_sparse_tensor, grid_shape)
        if grid_shape is None or canonical_feats is None:
            raise ValueError(
                f"Sparse batch {batch_idx} cannot be converted to dense media because its coordinate grid "
                "contains duplicate, missing, or out-of-range positions."
            )
        T, H, W, Z = grid_shape
        if Z != 1:
            raise ValueError(f"Sparse batch {batch_idx} has unsupported depth grid size Z={Z}; expected Z=1.")
        img = rearrange(
            canonical_feats,
            "(t h w) (Pt Ph Pw c) -> (t Pt) c (h Ph) (w Pw)",
            t=T,
            h=H,
            w=W,
            Pt=Pt,
            Ph=Ph,
            Pw=Pw,
        )

        if task_type_is(task_type, TaskFamily.IMAGE_RECONSTRUCTION) and img.shape[0] > 1:
            img = img[0:1]

        images.append(img)

    return images

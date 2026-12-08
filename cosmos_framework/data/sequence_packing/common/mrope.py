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

"""Utility functions for generating 3D multi-modal RoPE (mRoPE) position IDs.

3D mRoPE uses three axes (temporal, height, width) for position embedding,
following the Qwen3VL design for multi-modal RoPE:

- **Text tokens**: All three axes share the same monotonically increasing position IDs.
  For example: (0,0,0), (1,1,1), (2,2,2), ...
- **Vision tokens** (image/video latents): Creates a local 3D grid (T, H, W) with a
  temporal offset. For each frame t in [0, T), for each row h in [0, H), for each
  column w in [0, W), the position is (temporal_offset + t, h_offset, w_offset).

The ``reset_spatial_indices`` flag controls spatial axis behavior:
- ``True`` (default): Spatial (H, W) indices start from 0 for each vision segment,
  giving the model absolute spatial position within each image/video.
- ``False`` (Qwen2VL-style): All axes are offset by ``temporal_offset``.

After each segment, the ``temporal_offset`` is updated to ``max(all_positions) + 1``
(Qwen3VL design), ensuring subsequent segments start at a non-overlapping position.

**FPS Modulation** (optional):
When ``fps`` is provided, the temporal position IDs are scaled to reflect real time
rather than just frame indices. The formula is:
    scaled_time = (frame_index + start_frame_offset) / tps * base_tps
where:
    tps = fps / temporal_compression_factor
    base_tps = base_fps / base_temporal_compression_factor

This ensures that videos with different FPS values have comparable temporal position
embeddings, allowing the model to understand temporal relationships across different
video sources.
"""

import math

import torch


def get_3d_mrope_ids_text_tokens(
    num_tokens: int,
    temporal_offset: int | float,
    use_float_positions: bool = False,
) -> tuple[torch.Tensor, int | float]:
    """Generate 3D mRoPE position IDs for text tokens.

    For text tokens, all three axes (temporal, height, width) share the same
    monotonically increasing position IDs, starting from ``temporal_offset``.

    Args:
        num_tokens: Number of text tokens.
        temporal_offset: Current temporal offset to start from. Can be float when
            FPS modulation is enabled for vision tokens.
        use_float_positions: If ``True``, generate float position IDs (for consistency
            with FPS-modulated vision tokens). If ``False``, generate integer IDs.

    Returns:
        Tuple of:
            - Position IDs tensor of shape ``(3, num_tokens)`` where each row is identical.
            - Updated temporal offset (``temporal_offset + num_tokens``).
    """
    if use_float_positions:
        # Float mode: for consistency with FPS-modulated vision tokens
        ids = torch.arange(num_tokens, dtype=torch.float32) + temporal_offset  # [num_tokens]
    else:
        # Integer mode (default)
        ids = torch.arange(num_tokens, dtype=torch.long) + int(temporal_offset)  # [num_tokens]

    mrope_ids = ids.unsqueeze(0).expand(3, -1).contiguous()  # [3,num_tokens]
    next_temporal_offset = temporal_offset + num_tokens
    return mrope_ids, next_temporal_offset


def get_3d_mrope_ids_vae_tokens(
    grid_t: int,
    grid_h: int,
    grid_w: int,
    temporal_offset: int | float,
    reset_spatial_indices: bool = True,
    fps: float | None = None,
    base_fps: float = 24.0,
    temporal_compression_factor: int = 4,
    base_temporal_compression_factor: int | None = None,
    start_frame_offset: int = 0,
    temporal_positions: torch.Tensor | None = None,
    temporal_position_period: int | None = None,
    spatial_position_scale: tuple[float, float] | None = None,
) -> tuple[torch.Tensor, int | float]:
    """Generate 3D mRoPE position IDs for VAE vision tokens (image/video latents).

    Creates a 3D position grid for vision tokens with shape ``(T, H, W)``, then flattens
    to produce position IDs for each axis. The flattening order is T-major:
    for each temporal frame, iterate over height then width.

    Args:
        grid_t: Number of temporal frames in the latent grid.
        grid_h: Height of the latent grid (after patchification).
        grid_w: Width of the latent grid (after patchification).
        temporal_offset: Current temporal offset. Always applied to the temporal axis.
            When ``reset_spatial_indices=False``, also applied to spatial axes.
            Can be float when FPS modulation is enabled.
        reset_spatial_indices: If ``True``, spatial (height, width) indices start from 0
            for each vision segment, giving the model absolute spatial position
            within each image/video. If ``False``, spatial indices are also offset by
            ``temporal_offset`` (Qwen2VL-style behavior).
        fps: Frames per second of the video. ``None`` disables fps modulation
            (integer positions); pass the real fps for fps-scaled, possibly
            fractional positions. Honored at grid_t=1 too (per-frame AR packs),
            where it collapses to ``scaled_t[0] = temporal_offset``.
        base_fps: Base FPS for normalization. Default is 24.0.
        temporal_compression_factor: VAE temporal compression factor. Default is 4.
        base_temporal_compression_factor: Base temporal compression factor. If ``None``,
            defaults to ``temporal_compression_factor`` (typical case where base matches actual).
        start_frame_offset: Offset added to frame indices before FPS scaling.
            Use 1 for action embeddings so they start at frame 1 instead of 0.
        temporal_positions: Optional explicit temporal coordinates for each latent
            frame, in source-frame / temporal-compression-factor units.
            When provided, positions can be fractional and must have shape ``(grid_t,)``.
        temporal_position_period: Optional period for latent-index temporal coordinates.
            Multiview camera-major grids set this to the latent frames per view.
        spatial_position_scale: Optional ``(scale_h, scale_w)`` mapping this grid into the
            coordinates of a finer reference grid, e.g. a low-resolution latent conditioning a
            high-resolution target. Patch ``i`` then sits at the reference coordinate of its
            center, ``(i + 0.5) * scale - 0.5``, so the spatial axes become fractional and the
            returned IDs are float32. Requires ``reset_spatial_indices=True``.

    Returns:
        Tuple of:
            - Position IDs tensor of shape ``(3, grid_t * grid_h * grid_w)``.
              Row 0: temporal axis (float if FPS modulation enabled, else long).
              Row 1: height axis (long), Row 2: width axis (long).
            - Updated temporal offset for the next segment. When FPS modulation is
              enabled, this is a float representing the next scaled time position.
              Otherwise, it's ``max(all_positions) + 1`` (Qwen3VL design).
    """
    # Enabled whenever fps is provided, including grid_t=1 (per-frame AR packs).
    # Callers that want integer positions (e.g. images) pass fps=None.
    fps_modulation_enabled = fps is not None
    explicit_temporal_positions = temporal_positions is not None
    if temporal_position_period is not None and temporal_position_period <= 0:
        raise ValueError(f"temporal_position_period must be positive, got {temporal_position_period}.")

    # Default base_temporal_compression_factor to temporal_compression_factor if not specified
    effective_base_tcf = (
        base_temporal_compression_factor
        if base_temporal_compression_factor is not None
        else temporal_compression_factor
    )
    if explicit_temporal_positions:
        assert temporal_positions is not None
        if temporal_positions.ndim != 1 or temporal_positions.shape[0] != grid_t:
            raise ValueError(
                f"temporal_positions must have shape (grid_t,), got {tuple(temporal_positions.shape)} for {grid_t=}."
            )
        # Explicit coordinates are in latent-time units. Convert nonzero start-frame
        # offsets from source-frame units into the same coordinate space.
        frame_indices = temporal_positions.to(dtype=torch.float32)  # [grid_t]
        if start_frame_offset != 0:
            frame_indices = frame_indices + start_frame_offset / temporal_compression_factor  # [grid_t]

        if fps_modulation_enabled:
            scaled_t = (
                frame_indices * temporal_compression_factor * (base_fps / effective_base_tcf) / fps + temporal_offset
            )  # [grid_t]
        else:
            scaled_t = frame_indices + temporal_offset  # [grid_t]

        t_index = scaled_t.view(-1, 1).expand(-1, grid_h * grid_w).flatten()  # [grid_t*grid_h*grid_w]
    elif fps_modulation_enabled:
        # FPS modulation: scale temporal indices to reflect real time
        # tps = tokens per second (fps divided by temporal compression)
        # base_tps = base tokens per second
        tps = fps / temporal_compression_factor
        base_tps = base_fps / effective_base_tcf

        # Frame indices: 0, 1, 2, ..., grid_t-1
        frame_indices = torch.arange(grid_t, dtype=torch.float32)  # [grid_t]
        if temporal_position_period is not None:
            frame_indices = frame_indices.remainder(temporal_position_period)  # [grid_t]

        # Apply FPS scaling: scaled_time = (frame_index + start_frame_offset) / tps * base_tps
        scaled_t = (frame_indices + start_frame_offset) / tps * base_tps + temporal_offset  # [grid_t]

        # Expand temporal indices for all spatial positions
        t_index = scaled_t.view(-1, 1).expand(-1, grid_h * grid_w).flatten()  # [grid_t*grid_h*grid_w]
    else:
        # No FPS modulation: use integer frame indices
        # Apply start_frame_offset for cross-modality alignment (e.g., action tokens start at frame 1)
        frame_indices = torch.arange(grid_t, dtype=torch.long)  # [grid_t]
        if temporal_position_period is not None:
            frame_indices = frame_indices.remainder(temporal_position_period)  # [grid_t]
        t_index = (
            frame_indices.view(-1, 1).expand(-1, grid_h * grid_w).flatten()  # [grid_t*grid_h*grid_w]
            + int(temporal_offset)
            + start_frame_offset
        )

    # Height axis: for each temporal frame, cycles through h values, each repeated w times
    device = t_index.device
    h_index = (
        torch.arange(grid_h, dtype=torch.long, device=device).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten()
    )  # [grid_t*grid_h*grid_w]

    # Width axis: for each temporal frame and height, cycles through w values
    w_index = (
        torch.arange(grid_w, dtype=torch.long, device=device).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten()
    )  # [grid_t*grid_h*grid_w]

    if not reset_spatial_indices:
        if spatial_position_scale is not None:
            raise ValueError("spatial_position_scale requires reset_spatial_indices=True.")
        # Qwen2VL-style: offset all axes by temporal_offset (use int for spatial)
        spatial_offset = int(temporal_offset)
        h_index = h_index + spatial_offset  # [grid_t*grid_h*grid_w]
        w_index = w_index + spatial_offset  # [grid_t*grid_h*grid_w]

    if spatial_position_scale is not None:
        scale_h, scale_w = (float(scale) for scale in spatial_position_scale)
        if not (math.isfinite(scale_h) and math.isfinite(scale_w) and scale_h > 0 and scale_w > 0):
            raise ValueError(f"spatial_position_scale must be finite and positive, got {spatial_position_scale}.")
        h_index = (h_index.to(torch.float32) + 0.5) * scale_h - 0.5  # [grid_t*grid_h*grid_w]
        w_index = (w_index.to(torch.float32) + 0.5) * scale_w - 0.5  # [grid_t*grid_h*grid_w]

    # Stack into (3, T*H*W) tensor
    # Note: When FPS modulation, explicit temporal positions, or scaled spatial positions are
    # enabled, an axis is float. Convert every axis to float32 for stacking.
    if fps_modulation_enabled or explicit_temporal_positions or spatial_position_scale is not None:
        mrope_ids = torch.stack(
            [t_index.to(torch.float32), h_index.to(torch.float32), w_index.to(torch.float32)], dim=0
        )  # [3,grid_t*grid_h*grid_w]
    else:
        mrope_ids = torch.stack([t_index, h_index, w_index], dim=0)  # [3,grid_t*grid_h*grid_w]

    # Compute next temporal offset: max position + 1
    # Use the actual computed positions to handle FPS modulation correctly
    max_position = mrope_ids.max().item()
    next_temporal_offset = math.ceil(max_position) + 1

    return mrope_ids, next_temporal_offset

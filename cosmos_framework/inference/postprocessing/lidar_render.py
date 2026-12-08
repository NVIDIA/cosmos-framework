# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LiDAR range-view and BEV renderers of the route's product outputs (RF-032-4 T4d, D-T4d-5a).

The three renderers the LiDAR savers call (``render_lidar_range_video``, ``render_lidar_intensity_video``,
``render_lidar_angled_bev_video``; legacy ``callbacks/lidar_{range,bev}_view.py`` → the scaffold's
``evaluation/visualization/lidar_{range,bev}_view.py``) and the rendering closure they need from the LiDAR tokenizer's visualizer
(legacy ``tokenizer/lidar_tokenizer/visualize.py`` → ``evaluation/tokenizer/lidar/visualize.py``: ``render_normalized_range_frames``,
``build_bev_video``, ``build_angled_bev_video`` and their helpers / constants) live here because the inference layer may not import
``evaluation`` (layer matrix) and the evaluation homes are release-excluded while the Sim-Auto LiDAR outputs are product. The
evaluation modules keep thin re-exports (the mother's callbacks and tests import them there); the reconstruction/report builders
(``build_reconstruction_channel_videos``, ``save_reconstruction_visualization``, …) stay in evaluation. Bodies verbatim
(pairs ``checks/rf032_4_t4c_a_pairs.txt``); only the import block differs.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch

from cosmos_framework.data.tokenizer.lidar.postprocessing import (
    DEFAULT_MASK_INPUT_EPS,
    DEFAULT_MASK_INPUT_MIN_VALUE,
    DEFAULT_RANGE_SMOOTHING,
    as_lidar_clip,
    prepare_range_for_display,
    validity_from_range_sentinel,
)
from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    MAX_RANGE_METERS,
    MIN_RANGE_METERS,
    TOKENIZER_WIDTH,
    RangeMapDownsampler,
    unnormalize_range_map,
)
from cosmos_framework.model.tokenizer.lidar.geometry import (
    range_map_to_xyz,  # exact import (refactor_rules: inference_exact_imports)
)

try:
    from matplotlib import colormaps as _matplotlib_colormaps
except Exception:
    _matplotlib_colormaps = None


_DEFAULT_BEV_SIZE_PX = 512


_DEFAULT_BEV_RADIUS_M = 80.0


_DEFAULT_BEV_LOOK_AT_M = (10.0, 0.0, 0.0)


_DEFAULT_BEV_ELEVATION_DEG = 35.0


_DEFAULT_BEV_AZIMUTH_DEG = 180.0


_DEFAULT_BEV_DISTANCE_M = 90.0


_DEFAULT_BEV_VERTICAL_FOV_DEG = 45.0


_DEFAULT_BEV_ASPECT_RATIO = 16.0 / 9.0


_WORLD_UP = np.array([0.0, 0.0, 1.0])


_BEV_NEAR_PLANE_M = 0.5


_DISPLAY_WIDTH = TOKENIZER_WIDTH


def _nearest_resize_width(array: np.ndarray, width: int) -> np.ndarray:
    """Resample the last axis to ``width`` with torch ``nearest-exact`` centers."""
    source_width = array.shape[-1]
    if source_width == width:
        return array
    centers = (np.arange(width, dtype=np.float64) + 0.5) * source_width / width
    index = np.clip(np.floor(centers).astype(np.int64), 0, source_width - 1)
    return array[..., index]


def reduce_range_azimuth_for_display(
    metric: np.ndarray,
    values: np.ndarray | None = None,
    *,
    display_width: int = _DISPLAY_WIDTH,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Narrow ``[T,H,W]`` metric ranges to ``display_width`` azimuth columns.

    Wide range maps (3600 columns) alias badly when a GIF viewer point-samples
    them down, which makes static scenes shimmer and translation read as yaw.
    Group columns by the integer factor first, keeping each group's nearest
    return so thin structures survive, then resample any remainder. ``values``
    (e.g. intensity) follows the range map's nearest-return selection.
    Invalid rays must already be zero so that ``metric > 0`` stays the mask.
    """
    if display_width < 1:
        raise ValueError(f"display_width must be positive, got {display_width}")
    if metric.ndim != 3:
        raise ValueError(f"Expected metric [T,H,W], got {metric.shape}")
    if values is not None and values.shape != metric.shape:
        raise ValueError(f"values must match metric shape {metric.shape}, got {values.shape}")
    width = metric.shape[-1]
    if width <= display_width:
        return metric, values

    factor = width // display_width
    if factor > 1 and width % factor == 0:
        downsampler = RangeMapDownsampler(col_factor=factor)
        if values is None:
            metric = downsampler(metric)
        else:
            metric, values = downsampler.downsample_with_values(metric, values)
    metric = _nearest_resize_width(metric, display_width)
    if values is not None:
        values = _nearest_resize_width(values, display_width)
    return metric, values


def normalized_range_to_display_metric(
    normalized: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    min_range: float = MIN_RANGE_METERS,
    max_range: float = MAX_RANGE_METERS,
    display_width: int | None = _DISPLAY_WIDTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert normalized ``[T,H,W]`` ranges to display-ready meters and mask.

    ``min_range`` / ``max_range`` must be the bounds the data was normalized
    with. Non-finite entries are treated as dropped returns.
    """
    if normalized.ndim != 3:
        raise ValueError(f"Expected normalized range [T,H,W], got {tuple(normalized.shape)}")
    finite = torch.isfinite(normalized)
    if valid is None:
        valid = validity_from_range_sentinel(normalized, mask_input_eps=1e-6)
    else:
        valid = valid.to(torch.bool) & finite
    sanitized = torch.where(finite, normalized, torch.full_like(normalized, -1.0))
    metric, _ = unnormalize_range_map(
        sanitized,
        min_range=min_range,
        max_range=max_range,
        valid_mask=valid,
    )
    metric_np = metric.detach().float().cpu().numpy()
    if display_width is not None:
        metric_np, _ = reduce_range_azimuth_for_display(metric_np, display_width=display_width)
    return metric_np, metric_np > 0


def render_normalized_range_frames(
    normalized: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    min_range: float = MIN_RANGE_METERS,
    max_range: float = MAX_RANGE_METERS,
    color_min_range: float | None = None,
    color_max_range: float | None = None,
    colormap: str = "viridis",
    scale: str = "linear",
    display_width: int | None = _DISPLAY_WIDTH,
) -> list[np.ndarray]:
    """Colorize normalized ``[T,H,W]`` ranges as a list of RGB ``[H,W,3]`` frames.

    Color bounds default to the normalization span (``min_range`` / ``max_range``)
    so each pipeline colors over the range it actually encodes.
    """
    color_lo = float(min_range if color_min_range is None else color_min_range)
    color_hi = float(max_range if color_max_range is None else color_max_range)
    metric, mask = normalized_range_to_display_metric(
        normalized,
        valid=valid,
        min_range=min_range,
        max_range=max_range,
        display_width=display_width,
    )
    return [
        colorize_range_map(
            metric[index],
            mask[index],
            min_range=color_lo,
            max_range=color_hi,
            colormap=colormap,
            scale=scale,
        )
        for index in range(metric.shape[0])
    ]


def _colormap_lut(name: str = "viridis") -> np.ndarray:
    """Return a ``[256,3]`` uint8 colormap, falling back to grayscale."""
    if _matplotlib_colormaps is not None:
        try:
            lut = _matplotlib_colormaps[name](np.linspace(0.0, 1.0, 256))[:, :3]  # [256,3]
            return (lut * 255.0 + 0.5).astype(np.uint8)  # [256,3]
        except Exception:
            pass
    ramp = np.linspace(0, 255, 256).astype(np.uint8)  # [256]
    return np.stack([ramp, ramp, ramp], axis=1)  # [256,3]


def colorize_range_map(
    metric: np.ndarray,
    valid: np.ndarray,
    *,
    min_range: float = MIN_RANGE_METERS,
    max_range: float = MAX_RANGE_METERS,
    colormap: str = "viridis",
    scale: str = "linear",
) -> np.ndarray:
    """Colorize a metric range map ``[H,W]`` to RGB ``[H,W,3]`` uint8.

    ``scale="log"`` spreads color geometrically, which keeps near-field
    structure legible across a wide span such as ``[1, 300]`` m where a linear
    ramp would compress most returns into a few colors. Requires a positive
    ``min_range``. Invalid rays render black so dropped returns stay distinct.
    """
    lut = _colormap_lut(colormap)  # [256,3]
    if scale == "linear":
        unit = (metric - min_range) / (max_range - min_range)  # [H,W]
    elif scale == "log":
        if min_range <= 0:
            raise ValueError(f"log color scale needs min_range > 0, got {min_range}")
        clipped = np.clip(metric, min_range, max_range)  # [H,W]
        unit = np.log(clipped / min_range) / np.log(max_range / min_range)  # [H,W]
    else:
        raise ValueError(f"Unknown color scale {scale!r}, expected 'linear' or 'log'")
    unit = np.clip(unit, 0.0, 1.0)  # [H,W]
    index = (unit * 255.0 + 0.5).astype(np.int64)  # [H,W]
    rgb = lut[index]  # [H,W,3]
    rgb[~valid] = 0  # [H,W,3]
    return rgb


def render_bev(
    xyz: np.ndarray,
    *,
    color_values: np.ndarray | None = None,
    size_px: int = _DEFAULT_BEV_SIZE_PX,
    radius_m: float = _DEFAULT_BEV_RADIUS_M,
    color_min: float | None = None,
    color_max: float | None = None,
    colormap: str = "turbo",
) -> np.ndarray:
    """Rasterize a point cloud to a square top-down BEV RGB image.

    Image convention: forward (+X) is up, left (+Y) is left. Empty cells are
    black. When multiple points fall in one cell, the closest (min XY range)
    is kept. ``color_values`` defaults to point height (Z).
    """
    if size_px < 8:
        raise ValueError(f"size_px must be >= 8, got {size_px}")
    if radius_m <= 0:
        raise ValueError(f"radius_m must be > 0, got {radius_m}")
    canvas = np.zeros((size_px, size_px, 3), dtype=np.uint8)
    if xyz.shape[0] == 0:
        return canvas

    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    in_window = (np.abs(x) <= radius_m) & (np.abs(y) <= radius_m) & np.isfinite(x) & np.isfinite(y)
    if not in_window.any():
        return canvas

    x = x[in_window]
    y = y[in_window]
    z = z[in_window]
    values = z if color_values is None else np.asarray(color_values, dtype=np.float64)[in_window]

    # Forward (+X) → image up; left (+Y) → image left.
    v = ((radius_m - x) / (2.0 * radius_m) * size_px).astype(np.int64)
    u = ((radius_m - y) / (2.0 * radius_m) * size_px).astype(np.int64)
    valid_uv = (u >= 0) & (u < size_px) & (v >= 0) & (v < size_px)
    u, v, x, y, values = u[valid_uv], v[valid_uv], x[valid_uv], y[valid_uv], values[valid_uv]
    if u.size == 0:
        return canvas

    _paint_nearest_point_per_cell(
        canvas,
        u,
        v,
        # Nearest XY return wins a contested cell under a top-down camera.
        np.hypot(x, y),
        values,
        color_min=color_min,
        color_max=color_max,
        colormap=colormap,
    )
    return canvas


def _paint_nearest_point_per_cell(
    canvas: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    occlusion_key: np.ndarray,
    values: np.ndarray,
    *,
    color_min: float | None,
    color_max: float | None,
    colormap: str,
) -> None:
    """Color the lowest-``occlusion_key`` point of each ``(v,u)`` cell into ``canvas``."""
    size_px = canvas.shape[1]
    # Group by cell and sort each group so the first entry is the winning point.
    cell = v * size_px + u
    order = np.lexsort((occlusion_key, cell))
    cell_sorted = cell[order]
    first = np.concatenate(([True], cell_sorted[1:] != cell_sorted[:-1]))
    keep = order[first]
    u_k, v_k, values_k = u[keep], v[keep], values[keep]

    lo = float(np.min(values_k) if color_min is None else color_min)
    hi = float(np.max(values_k) if color_max is None else color_max)
    if not np.isfinite([lo, hi]).all() or hi - lo < 1e-6:
        lo, hi = -2.0, 2.0
    lut = _colormap_lut(colormap)
    unit = np.clip((values_k - lo) / (hi - lo), 0.0, 1.0)
    canvas[v_k, u_k] = lut[(unit * 255.0 + 0.5).astype(np.int64)]


def look_at_camera_basis(elevation_deg: float, azimuth_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit ``(front, right, up)`` axes for a zero-roll look-at camera.

    ``front`` points from the target *toward* the camera, matching the usual
    orbit convention where the camera position is ``target + distance * front``;
    the view direction is its negation. ``azimuth_deg`` sweeps from +X toward
    +Y, so 180 deg puts the camera directly behind the ego. Roll is zero by
    construction, since ``right`` is taken perpendicular to world up.
    """
    elevation = math.radians(elevation_deg)
    azimuth = math.radians(azimuth_deg)
    cos_e = math.cos(elevation)
    front = np.array([cos_e * math.cos(azimuth), cos_e * math.sin(azimuth), math.sin(elevation)])  # [3]
    view = -front  # [3]
    right = np.cross(view, _WORLD_UP)  # [3]
    right /= np.linalg.norm(right)
    return front, right, np.cross(right, view)


def render_angled_bev(
    xyz: np.ndarray,
    *,
    color_values: np.ndarray | None = None,
    size_px: int = _DEFAULT_BEV_SIZE_PX,
    aspect_ratio: float = _DEFAULT_BEV_ASPECT_RATIO,
    radius_m: float = _DEFAULT_BEV_RADIUS_M,
    look_at_m: tuple[float, float, float] = _DEFAULT_BEV_LOOK_AT_M,
    elevation_deg: float = _DEFAULT_BEV_ELEVATION_DEG,
    azimuth_deg: float = _DEFAULT_BEV_AZIMUTH_DEG,
    distance_m: float = _DEFAULT_BEV_DISTANCE_M,
    vertical_fov_deg: float = _DEFAULT_BEV_VERTICAL_FOV_DEG,
    color_min: float | None = None,
    color_max: float | None = None,
    colormap: str = "turbo",
) -> np.ndarray:
    """Rasterize a point cloud from a virtual look-at camera above the ego.

    The camera sits at ``look_at_m + distance_m * front``, where ``front`` comes
    from ``elevation_deg`` above the horizon and ``azimuth_deg`` around from +X
    toward +Y, and points back at ``look_at_m``. That target lands at frame
    center, so the pose fully determines the framing; there is no separate fit
    to ``radius_m``. With the default azimuth near 180 deg the camera is behind
    the ego, forward (+X) recedes up-frame, and left (+Y) stays image-left.

    The perspective division is the point: an *orthographic* tilt of a LiDAR
    sweep is indistinguishable from nadir, because a few meters of height cannot
    register against a footprint hundreds of meters wide. Foreshortening is what
    separates near from far, stands vertical structure up off the ground, and
    splays the scan rings out radially the way a point-cloud viewer shows them.

    The output is ``size_px`` tall by ``size_px * aspect_ratio`` wide, and
    ``vertical_fov_deg`` sets the focal length. Widening the panel widens the
    horizontal FOV at a fixed vertical one, which is the cheap way to buy
    lateral coverage: the alternative, a very wide vertical FOV on a square
    panel, costs the same coverage in rectilinear corner stretch. Pass the
    aspect of whatever panel this lands in so none of it goes to letterbox.

    Ground behind the camera falls away entirely. Empty cells are black, the
    point nearest the camera wins a contested pixel, and ``color_values``
    defaults to height (Z).
    """
    if size_px < 8:
        raise ValueError(f"size_px must be >= 8, got {size_px}")
    if aspect_ratio <= 0.0:
        raise ValueError(f"aspect_ratio must be > 0, got {aspect_ratio}")
    if radius_m <= 0:
        raise ValueError(f"radius_m must be > 0, got {radius_m}")
    # The poles are excluded because roll is undefined when the view direction
    # is parallel to world up, which leaves the right axis degenerate. Use
    # render_bev for a true nadir view.
    if not 0.0 < elevation_deg < 90.0:
        raise ValueError(f"elevation_deg must be in (0, 90), got {elevation_deg}")
    if distance_m <= 0:
        raise ValueError(f"distance_m must be > 0, got {distance_m}")
    if not 0.0 < vertical_fov_deg < 180.0:
        raise ValueError(f"vertical_fov_deg must be in (0, 180), got {vertical_fov_deg}")
    target = np.asarray(look_at_m, dtype=np.float64)  # [3]
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError(f"look_at_m must be 3 finite coordinates, got {look_at_m!r}")
    height_px = size_px
    width_px = max(8, round(size_px * aspect_ratio))
    canvas = np.zeros((height_px, width_px, 3), dtype=np.uint8)
    if xyz.shape[0] == 0:
        return canvas

    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    # Z is finite-checked as well because this camera projects it, not just colors it.
    in_window = (np.abs(x) <= radius_m) & (np.abs(y) <= radius_m) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if not in_window.any():
        return canvas

    values = z[in_window] if color_values is None else np.asarray(color_values, dtype=np.float64)[in_window]

    front, right_axis, up_axis = look_at_camera_basis(elevation_deg, azimuth_deg)
    position = target + distance_m * front  # [3]
    eye = np.stack([x[in_window], y[in_window], z[in_window]], axis=1) - position  # [N,3]
    depth = eye @ -front  # [N]
    right = eye @ right_axis  # [N]
    up = eye @ up_axis  # [N]

    center_x = 0.5 * width_px
    center_y = 0.5 * height_px
    focal_px = 0.5 * height_px / math.tan(0.5 * math.radians(vertical_fov_deg))

    in_front = depth > _BEV_NEAR_PLANE_M
    if not in_front.any():
        return canvas
    depth, right, up, values = depth[in_front], right[in_front], up[in_front], values[in_front]

    # Round to the nearest pixel center rather than truncating: a projected point
    # is a continuous image coordinate, not a bin index, and the framed edges land
    # exactly on row 0, which truncation would push to -1 and drop.
    u = np.rint(center_x + focal_px * right / depth).astype(np.int64)
    v = np.rint(center_y - focal_px * up / depth).astype(np.int64)
    valid_uv = (u >= 0) & (u < width_px) & (v >= 0) & (v < height_px)
    u, v, depth, values = u[valid_uv], v[valid_uv], depth[valid_uv], values[valid_uv]
    if u.size == 0:
        return canvas

    _paint_nearest_point_per_cell(
        canvas,
        u,
        v,
        depth,
        values,
        color_min=color_min,
        color_max=color_max,
        colormap=colormap,
    )
    return canvas


def _bev_frame_clouds(
    normalized: torch.Tensor,
    *,
    valid: torch.Tensor | None,
    min_range: float,
    max_range: float,
    mask_input_min_value: float,
    mask_input_eps: float,
) -> tuple[list[np.ndarray], float, float]:
    """Unproject normalized ``[T,H,W]`` ranges to per-sweep clouds plus height color bounds.

    The bounds are shared across the clip so a fixed height reads as a fixed
    color for the whole video rather than being rescaled every sweep.
    """
    if normalized.ndim != 3:
        raise ValueError(f"Expected normalized range [T,H,W], got {tuple(normalized.shape)}")
    if valid is None:
        valid = torch.isfinite(normalized) & (normalized > (mask_input_min_value + mask_input_eps))
    elif valid.shape != normalized.shape:
        raise ValueError(f"Expected validity shape {tuple(normalized.shape)}, got {tuple(valid.shape)}")

    metric, _ = unnormalize_range_map(
        normalized.clamp(-1.0, 1.0),
        min_range=min_range,
        max_range=max_range,
        valid_mask=valid,
    )
    metric_np = metric.detach().float().cpu().numpy()
    valid_np = valid.detach().cpu().numpy().astype(bool)
    frame_clouds = [range_map_to_xyz(metric_np[frame], valid_np[frame])[0] for frame in range(metric_np.shape[0])]

    z_samples = [xyz[:, 2] for xyz in frame_clouds if xyz.size]
    if z_samples:
        all_z = np.concatenate(z_samples)
        color_min = float(np.percentile(all_z, 2))
        color_max = float(np.percentile(all_z, 98))
        if color_max - color_min < 1e-3:
            color_min, color_max = -2.0, 2.0
    else:
        color_min, color_max = -2.0, 2.0
    return frame_clouds, color_min, color_max


def build_bev_video(
    normalized: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    min_range: float = MIN_RANGE_METERS,
    max_range: float = MAX_RANGE_METERS,
    mask_input_min_value: float = -1.0,
    mask_input_eps: float = 0.02,
    bev_size_px: int = _DEFAULT_BEV_SIZE_PX,
    bev_radius_m: float = _DEFAULT_BEV_RADIUS_M,
    colormap: str = "turbo",
) -> list[np.ndarray]:
    """Unproject normalized ``[T,H,W]`` ranges into top-down BEV frames.

    Each frame is one square ``bev_size_px`` orthographic view colored by
    height. See ``build_angled_bev_video`` for the look-at camera version.
    """
    frame_clouds, color_min, color_max = _bev_frame_clouds(
        normalized,
        valid=valid,
        min_range=min_range,
        max_range=max_range,
        mask_input_min_value=mask_input_min_value,
        mask_input_eps=mask_input_eps,
    )
    return [
        render_bev(
            xyz,
            size_px=bev_size_px,
            radius_m=bev_radius_m,
            color_min=color_min,
            color_max=color_max,
            colormap=colormap,
        )
        for xyz in frame_clouds
    ]


def build_angled_bev_video(
    normalized: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    min_range: float = MIN_RANGE_METERS,
    max_range: float = MAX_RANGE_METERS,
    mask_input_min_value: float = -1.0,
    mask_input_eps: float = 0.02,
    bev_size_px: int = _DEFAULT_BEV_SIZE_PX,
    bev_aspect_ratio: float = _DEFAULT_BEV_ASPECT_RATIO,
    bev_radius_m: float = _DEFAULT_BEV_RADIUS_M,
    look_at_m: tuple[float, float, float] = _DEFAULT_BEV_LOOK_AT_M,
    bev_elevation_deg: float = _DEFAULT_BEV_ELEVATION_DEG,
    azimuth_deg: float = _DEFAULT_BEV_AZIMUTH_DEG,
    distance_m: float = _DEFAULT_BEV_DISTANCE_M,
    vertical_fov_deg: float = _DEFAULT_BEV_VERTICAL_FOV_DEG,
    colormap: str = "turbo",
) -> list[np.ndarray]:
    """Unproject normalized ``[T,H,W]`` ranges into angled look-at camera frames.

    Each frame is a ``bev_size_px`` tall perspective view from a camera
    ``distance_m`` out at ``bev_elevation_deg`` / ``azimuth_deg`` looking back at
    ``look_at_m``, and ``bev_size_px * bev_aspect_ratio`` wide.
    """
    frame_clouds, color_min, color_max = _bev_frame_clouds(
        normalized,
        valid=valid,
        min_range=min_range,
        max_range=max_range,
        mask_input_min_value=mask_input_min_value,
        mask_input_eps=mask_input_eps,
    )
    return [
        render_angled_bev(
            xyz,
            size_px=bev_size_px,
            aspect_ratio=bev_aspect_ratio,
            radius_m=bev_radius_m,
            look_at_m=look_at_m,
            elevation_deg=bev_elevation_deg,
            azimuth_deg=azimuth_deg,
            distance_m=distance_m,
            vertical_fov_deg=vertical_fov_deg,
            color_min=color_min,
            color_max=color_max,
            colormap=colormap,
        )
        for xyz in frame_clouds
    ]


def render_lidar_range_video(lidar_range: torch.Tensor, *, colormap: str = "viridis") -> np.ndarray:
    """Colorize one prepared V0 or V1 sample as uint8 ``[T,3,H,W]``."""
    normalized, valid, min_range, max_range = prepare_range_for_display(lidar_range)
    frames = render_normalized_range_frames(
        normalized,
        valid=valid,
        min_range=min_range,
        max_range=max_range,
        colormap=colormap,
    )
    return np.stack(frames).transpose(0, 3, 1, 2)  # [T,3,H,W]


def render_lidar_intensity_video(lidar_intensity: torch.Tensor) -> np.ndarray:
    """Render one intensity sample as grayscale uint8 ``[T,3,H,W]``.

    Channel 1 is unit intensity on every clip this path can see: a dataloader clip
    and either tokenizer's ``decode()`` output all carry ``[0, 1]``, with V0 reading
    zero throughout because its frozen network predicts no intensity. The ``[-1, 1]``
    network space exists only between ``metric_lidar_to_network`` and
    ``network_lidar_to_metric``, inside the tokenizer; tokenizer training
    reconstructions are rendered by ``build_reconstruction_channel_videos``, which
    unnormalizes them itself.
    """
    clip = as_lidar_clip(lidar_intensity, name="LiDAR intensity")
    intensity = clip[1] if clip.shape[0] >= 2 else clip[0]
    finite = torch.isfinite(intensity)
    sanitized = torch.where(finite, intensity, torch.zeros_like(intensity)).clamp(0.0, 1.0)
    grayscale = (sanitized * 255.0).round().to(torch.uint8).numpy()  # [T,H,W]
    return np.repeat(grayscale[:, None], 3, axis=1)  # [T,3,H,W]


class PreparedBevClip(NamedTuple):
    """A clip resolved to filtered range, validity, and colour bounds."""

    normalized: torch.Tensor
    valid: torch.Tensor
    min_range: float
    max_range: float


def prepare_bev_clip(lidar_range: torch.Tensor) -> PreparedBevClip:
    """Resolve a clip once for everything a BEV preview needs to say about it.

    The range map is filtered by ``DEFAULT_RANGE_SMOOTHING`` before it is
    unprojected, which is where a generated clip's per-ray error would otherwise
    turn into BEV scatter. That filter is the expensive part of a render, so a
    caller that wants both the picture and a count of the rays in it prepares
    here and reads both off one pass.
    """
    normalized, valid, min_range, max_range = prepare_range_for_display(lidar_range, smoothing=DEFAULT_RANGE_SMOOTHING)
    if valid is None:
        # A clip with fewer than three channels leaves validity to the sentinel read,
        # which is the same cut the renderer would apply to it internally.
        valid = torch.isfinite(normalized) & (normalized > (DEFAULT_MASK_INPUT_MIN_VALUE + DEFAULT_MASK_INPUT_EPS))
    return PreparedBevClip(normalized, valid, min_range, max_range)


def render_lidar_bev_video(
    lidar_range: torch.Tensor,
    *,
    colormap: str = "turbo",
    size_px: int = 512,
    radius_m: float = 80.0,
    prepared: PreparedBevClip | None = None,
) -> np.ndarray:
    """Colorize one prepared V0 or V1 sample as top-down BEV uint8 ``[T,3,size_px,size_px]``.

    This is the training-preview view: a straight-down orthographic BEV, where a
    pixel's position is metric and comparable across sweeps and runs.

    ``prepared`` reuses an earlier :func:`prepare_bev_clip` instead of filtering
    ``lidar_range`` again.
    """
    clip = prepare_bev_clip(lidar_range) if prepared is None else prepared
    frames = build_bev_video(
        clip.normalized,
        valid=clip.valid,
        min_range=clip.min_range,
        max_range=clip.max_range,
        colormap=colormap,
        bev_size_px=size_px,
        bev_radius_m=radius_m,
    )
    return np.stack(frames).transpose(0, 3, 1, 2)


def render_lidar_angled_bev_video(
    lidar_range: torch.Tensor,
    *,
    colormap: str = "turbo",
    size_px: int = 512,
    radius_m: float = 80.0,
    aspect_ratio: float | None = None,
    prepared: PreparedBevClip | None = None,
) -> np.ndarray:
    """Colorize one prepared V0 or V1 sample as angled BEV uint8 ``[T,3,H,W]``.

    This is the inference-preview view: a virtual look-at camera set high and
    behind the ego, which trades the top-down view's metric readability for
    perspective that stands vertical structure up off the ground plane. The
    camera pose stays with ``build_angled_bev_video`` so there is one place to
    tune it.

    ``aspect_ratio`` should be the aspect of the panel this is destined for, so
    the view fills it instead of being letterboxed into it; ``None`` keeps the
    default wide framing.

    ``prepared`` reuses an earlier :func:`prepare_bev_clip` instead of filtering
    ``lidar_range`` again.
    """
    clip = prepare_bev_clip(lidar_range) if prepared is None else prepared
    aspect_kwargs = {} if aspect_ratio is None else {"bev_aspect_ratio": aspect_ratio}
    frames = build_angled_bev_video(
        clip.normalized,
        valid=clip.valid,
        min_range=clip.min_range,
        max_range=clip.max_range,
        colormap=colormap,
        bev_size_px=size_px,
        bev_radius_m=radius_m,
        **aspect_kwargs,
    )
    return np.stack(frames).transpose(0, 3, 1, 2)

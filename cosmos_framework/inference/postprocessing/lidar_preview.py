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

"""LiDAR preview panel helpers of the Transfer / joint cam+LiDAR savers (RF-032-4 T4d J3, plan section 12).

Moved verbatim from main T ``packages/cosmos3/cosmos3/transfer.py``: ``_lidar_clip_to_video`` (:2334), ``_resize_lidar_panel``
(:2340), ``_match_lidar_panel_width`` (:2352), ``_stack_lidar_preview_panels`` (:2365), ``_as_cthw`` (:2408), ``_camera_clip_to_unit``
(:2419), ``_stretch_temporal`` (:2435), the surround-board constants (:2456-2480), ``_span_cells`` (:2482), ``_iter_ring_cells``
(:2487), ``_fit_panel_in_cell`` (:2508), ``_even_dim`` (:2525), ``_preview_cell_hw`` (:2531), ``_paste_panel`` (:2547),
``_surround_layout`` (:2562), ``_camera_aspect`` (:2596) and ``_stack_cam_lidar_surround`` (:2604). The renderers these helpers are
applied to are the landed visualization owners (``evaluation/visualization/lidar_{range,bev}_view.py``); the savers that compose them
live in ``ar_multiview_joint_outputs.py``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch


def _lidar_clip_to_video(clip: torch.Tensor, render: Callable[[torch.Tensor], object]) -> torch.Tensor:
    """Colorize a metric LiDAR clip to ``[3,T,H,W]`` in ``[0, 1]``."""
    frames = render(clip.detach().float().cpu())
    return torch.from_numpy(frames).permute(1, 0, 2, 3).float() / 255.0


def _resize_lidar_panel(panel: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
    """Resize a ``[3,T,H,W]`` panel to ``(height, width)``."""
    frames = panel.permute(1, 0, 2, 3).float()  # [T,3,H,W]
    frames = torch.nn.functional.interpolate(
        frames,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    return frames.permute(1, 0, 2, 3)


def _match_lidar_panel_width(panel: torch.Tensor, width: int) -> torch.Tensor:
    """Center-pad or crop a ``[3,T,H,W]`` panel to ``width``."""
    current_width = panel.shape[3]
    if current_width == width:
        return panel
    if current_width > width:
        start = (current_width - width) // 2
        return panel[:, :, :, start : start + width]
    pad_left = (width - current_width) // 2
    pad_right = width - current_width - pad_left
    return torch.nn.functional.pad(panel, (pad_left, pad_right))


def _stack_lidar_preview_panels(
    range_panels: list[torch.Tensor],
    bev_panel: torch.Tensor,
) -> torch.Tensor:
    """Stack range-style strips on the left and BEV on the right at BEV height.

    Control / range / intensity stay in their wide aspect ratio, stacked
    vertically. BEV keeps its native size so it is not shrunk to the 128 px
    range-view height.
    """
    if not range_panels:
        raise ValueError("At least one range-style LiDAR panel is required")
    num_frames = min(panel.shape[1] for panel in (*range_panels, bev_panel))
    range_panels = [panel[:, :num_frames] for panel in range_panels]
    bev_panel = bev_panel[:, :num_frames]

    bev_height = bev_panel.shape[2]
    strip_height = max(1, bev_height // len(range_panels))
    strip_heights = [strip_height] * len(range_panels)
    strip_heights[-1] += bev_height - strip_height * len(range_panels)

    left_panels: list[torch.Tensor] = []
    for panel, height in zip(range_panels, strip_heights, strict=True):
        _, _, panel_h, panel_w = panel.shape
        width = max(1, round(panel_w * height / panel_h))
        left_panels.append(_resize_lidar_panel(panel, height=height, width=width))
    left_width = max(panel.shape[3] for panel in left_panels)
    left_column = torch.cat(
        [_match_lidar_panel_width(panel, left_width) for panel in left_panels],
        dim=-2,
    )
    if left_column.shape[2] != bev_panel.shape[2]:
        # Rescale by height only; forcing a square here would squash the wide
        # angled view.
        target_height = left_column.shape[2]
        bev_panel = _resize_lidar_panel(
            bev_panel,
            height=target_height,
            width=max(1, round(bev_panel.shape[3] * target_height / bev_panel.shape[2])),
        )
    return torch.cat([left_column, bev_panel], dim=-1)


def _as_cthw(video: torch.Tensor) -> torch.Tensor:
    """Squeeze a batched clip to ``[C,T,H,W]``."""
    if video.ndim == 5:
        if video.shape[0] != 1:
            raise ValueError(f"Expected one video clip, got shape {tuple(video.shape)}")
        video = video[0]
    if video.ndim != 4:
        raise ValueError(f"Expected video [C,T,H,W] or [1,C,T,H,W], got {tuple(video.shape)}")
    return video


def _camera_clip_to_unit(video: torch.Tensor, *, value_range: tuple[float, float] | None = None) -> torch.Tensor:
    """Convert a camera clip to ``[3,T,H,W]`` in ``[0, 1]``.

    The conversion is chosen from the clip's ``(max, min)``. ``value_range`` supplies that pair
    from a larger whole instead, so views converted one at a time (e.g. on different ranks) take
    the same branch as converting all of them together would.
    """
    video = _as_cthw(video).float()
    value_max, value_min = (video.max(), video.min()) if value_range is None else value_range
    if value_max > 1.5:
        video = video / 255.0
    elif value_min < 0:
        video = (1.0 + video) / 2
    return video.clamp(0, 1)


def _stretch_temporal(panel: torch.Tensor, num_frames: int) -> torch.Tensor:
    """Nearest-neighbor stretch or crop time to ``num_frames``."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    current = panel.shape[1]
    if current == num_frames:
        return panel
    if current == 1:
        return panel.expand(-1, num_frames, -1, -1).contiguous()
    idx = torch.linspace(0, current - 1, num_frames, device=panel.device).round().long()
    return panel[:, idx]


# 4x4 vehicle-spatial board. LiDAR BEV is the 2x2 center. Left/right camera
# pairs occupy mirrored cells. Front-tele is omitted from the preview so the
# remaining 10 views fill the ring symmetrically (bottom corners stay empty).
#
#   left_fish    front_fish    front_wide    right_fish
#   cross_left        [  LiDAR BEV 2x2  ]    cross_right
#   rear_left                                rear_right
#   (empty)      rear_fish     rear_tele     (empty)
_SURROUND_GRID_ROWS = 4
_SURROUND_GRID_COLS = 4
_SURROUND_LIDAR_SPAN = (1, 1, 2, 2)  # row0, col0, row1, col1 inclusive
# Keep the preview inside a 4K envelope with even dims for yuv420p. Native 11-view
# 480p cells on a 4x4 board are 3328x1920, which already fits.
_SURROUND_PREVIEW_MAX_WIDTH = 3840
_SURROUND_PREVIEW_MAX_HEIGHT = 2160
_MADS_SURROUND_SKIP_KEYS = frozenset({"camera_front_tele_30fov"})
_MADS_SURROUND_CAMERA_CELLS: dict[str, tuple[int, int]] = {
    "camera_left_fisheye_200fov": (0, 0),
    "camera_front_fisheye_200fov": (0, 1),
    "camera_front_wide_120fov": (0, 2),
    "camera_right_fisheye_200fov": (0, 3),
    "camera_cross_left_120fov": (1, 0),
    "camera_cross_right_120fov": (1, 3),
    "camera_rear_left_70fov": (2, 0),
    "camera_rear_right_70fov": (2, 3),
    "camera_rear_fisheye_200fov": (3, 1),
    "camera_rear_tele_30fov": (3, 2),
}


def _span_cells(span: tuple[int, int, int, int]) -> set[tuple[int, int]]:
    row0, col0, row1, col1 = span
    return {(row, col) for row in range(row0, row1 + 1) for col in range(col0, col1 + 1)}


def _iter_ring_cells(rows: int, cols: int) -> list[tuple[int, int]]:
    """Walk the outer ring clockwise from the top-left cell."""
    cells: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    def add(row: int, col: int) -> None:
        if 0 <= row < rows and 0 <= col < cols and (row, col) not in seen:
            seen.add((row, col))
            cells.append((row, col))

    for col in range(cols):
        add(0, col)
    for row in range(1, rows):
        add(row, cols - 1)
    if rows > 1:
        for col in range(cols - 2, -1, -1):
            add(rows - 1, col)
    if cols > 1:
        for row in range(rows - 2, 0, -1):
            add(row, 0)
    return cells


def _fit_panel_in_cell(panel: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
    """Aspect-preserving resize, then center-pad to ``(height, width)``."""
    _, _, panel_h, panel_w = panel.shape
    if panel_h == height and panel_w == width:
        return panel
    scale = min(height / panel_h, width / panel_w)
    new_h = max(1, round(panel_h * scale))
    new_w = max(1, round(panel_w * scale))
    resized = _resize_lidar_panel(panel, height=new_h, width=new_w)
    pad_y = height - new_h
    pad_x = width - new_w
    top = pad_y // 2
    left = pad_x // 2
    return torch.nn.functional.pad(resized, (left, pad_x - left, top, pad_y - top))


def _even_dim(value: int) -> int:
    """Largest even size that is at least 2 and no larger than ``value`` when ``value>=2``."""
    return max(2, value - (value % 2))


def _preview_cell_hw(native_h: int, native_w: int, *, rows: int, cols: int) -> tuple[int, int]:
    """Cell size that keeps the surround board inside the H.264 preview envelope."""
    scale = min(
        1.0,
        _SURROUND_PREVIEW_MAX_WIDTH / (cols * native_w),
        _SURROUND_PREVIEW_MAX_HEIGHT / (rows * native_h),
    )
    cell_h = _even_dim(round(native_h * scale))
    cell_w = _even_dim(round(native_w * scale))
    while cols * cell_w > _SURROUND_PREVIEW_MAX_WIDTH and cell_w > 2:
        cell_w -= 2
    while rows * cell_h > _SURROUND_PREVIEW_MAX_HEIGHT and cell_h > 2:
        cell_h -= 2
    return cell_h, cell_w


def _paste_panel(
    canvas: torch.Tensor,
    panel: torch.Tensor,
    span: tuple[int, int, int, int],
    *,
    cell_h: int,
    cell_w: int,
) -> None:
    """Write ``panel`` into the inclusive cell rectangle on ``canvas``."""
    row0, col0, row1, col1 = span
    y0, y1 = row0 * cell_h, (row1 + 1) * cell_h
    x0, x1 = col0 * cell_w, (col1 + 1) * cell_w
    canvas[:, :, y0:y1, x0:x1] = _fit_panel_in_cell(panel, height=y1 - y0, width=x1 - x0)


def _surround_layout(
    camera_keys: list[str],
) -> tuple[int, int, tuple[int, int, int, int], dict[str, tuple[int, int]]]:
    """Return ``(rows, cols, lidar_span, camera_cells)`` for the preview board."""
    if not camera_keys:
        raise ValueError("cam+lidar surround preview requires at least one camera view")

    if any(key in _MADS_SURROUND_CAMERA_CELLS for key in camera_keys):
        rows, cols, lidar_span = _SURROUND_GRID_ROWS, _SURROUND_GRID_COLS, _SURROUND_LIDAR_SPAN
        camera_cells = {
            key: _MADS_SURROUND_CAMERA_CELLS[key] for key in camera_keys if key in _MADS_SURROUND_CAMERA_CELLS
        }
    else:
        if len(camera_keys) <= 8:
            rows, cols = 3, 3
            lidar_span = (1, 1, 1, 1)
        else:
            rows, cols = _SURROUND_GRID_ROWS, _SURROUND_GRID_COLS
            lidar_span = _SURROUND_LIDAR_SPAN
        camera_cells = {}

    leftover = [key for key in camera_keys if key not in camera_cells]
    occupied = set(camera_cells.values()) | _span_cells(lidar_span)
    free = [cell for cell in _iter_ring_cells(rows, cols) if cell not in occupied]
    if len(leftover) > len(free):
        raise ValueError(
            f"cam+lidar surround preview has {len(camera_keys)} views but only "
            f"{len(free) + len(camera_cells)} slots around the LiDAR cell"
        )
    for key, cell in zip(leftover, free, strict=False):
        camera_cells[key] = cell
    return rows, cols, lidar_span, camera_cells


def _camera_aspect(camera_videos: dict[str, torch.Tensor]) -> float:
    """Width/height of the surround board's camera cells, which the LiDAR cell shares."""
    panels = [panel for key, panel in camera_videos.items() if key not in _MADS_SURROUND_SKIP_KEYS]
    if not panels:
        raise ValueError("cam+lidar surround preview requires at least one camera view")
    return float(panels[0].shape[3]) / float(panels[0].shape[2])


def _stack_cam_lidar_surround(
    camera_videos: dict[str, torch.Tensor],
    lidar_bev: torch.Tensor,
) -> torch.Tensor:
    """LiDAR BEV in the middle, camera views in vehicle-spatial cells around it."""
    camera_videos = {key: panel for key, panel in camera_videos.items() if key not in _MADS_SURROUND_SKIP_KEYS}
    panels = [*camera_videos.values(), lidar_bev]
    if any(panel.ndim != 4 or panel.shape[0] != 3 for panel in panels):
        raise ValueError("Each cam+lidar surround panel must be [3,T,H,W]")
    num_frames = max(panel.shape[1] for panel in panels)
    camera_videos = {key: _stretch_temporal(panel, num_frames) for key, panel in camera_videos.items()}
    lidar_bev = _stretch_temporal(lidar_bev, num_frames)

    rows, cols, lidar_span, camera_cells = _surround_layout(list(camera_videos))
    first_camera = next(iter(camera_videos.values()))
    cell_h, cell_w = _preview_cell_hw(
        int(first_camera.shape[2]),
        int(first_camera.shape[3]),
        rows=rows,
        cols=cols,
    )
    canvas = first_camera.new_zeros(3, num_frames, rows * cell_h, cols * cell_w)
    _paste_panel(canvas, lidar_bev, lidar_span, cell_h=cell_h, cell_w=cell_w)
    for key, panel in camera_videos.items():
        row, col = camera_cells[key]
        _paste_panel(canvas, panel, (row, col, row, col), cell_h=cell_h, cell_w=cell_w)
    return canvas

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

"""Deterministic media budgeting and predecoded resize parity for train/eval."""

from __future__ import annotations

import math

import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode

_PREDECODED_VIDEO_CHANNEL_COUNTS = frozenset({1, 3, 4})
_PREDECODED_VIDEO_LAYOUTS_BY_RANK = {
    3: frozenset({"chw", "hwc"}),
    4: frozenset({"cthw", "tchw", "thwc"}),
}
PREDECODED_VIDEO_LAYOUT_KEY: str = "video_layout"


def resolve_predecoded_video_frame_size(
    height: int,
    width: int,
    *,
    frame_count: int,
    max_video_tokens: int,
    min_video_tokens: int,
    patch_size: int,
    temporal_patch_size: int,
    merge_size: int,
) -> tuple[int, int]:
    """Resolve one aligned frame grid before complete-frame token capping.

    The total clip budget is enforced later by complete-frame subsampling.
    Spatial resizing therefore needs to make one frame fit, not divide the
    budget by every source frame. This preserves temporal coverage for small
    frames and avoids enlarging them before discarding most of the clip.
    """
    geometry_values = {
        "height": height,
        "width": width,
        "frame_count": frame_count,
        "max_video_tokens": max_video_tokens,
        "min_video_tokens": min_video_tokens,
        "patch_size": patch_size,
        "temporal_patch_size": temporal_patch_size,
        "merge_size": merge_size,
    }
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in geometry_values.values()):
        raise ValueError(f"Predecoded video geometry values must be positive integers, got {geometry_values!r}.")
    if max_video_tokens < min_video_tokens:
        raise ValueError(f"max_video_tokens={max_video_tokens} must be at least min_video_tokens={min_video_tokens}.")

    from qwen_vl_utils.vision_process import smart_resize

    merged_patch_size = patch_size * merge_size
    pixels_per_token = merged_patch_size**2 * temporal_patch_size
    total_max_pixels = max_video_tokens * pixels_per_token
    if total_max_pixels < merged_patch_size**2:
        raise ValueError(
            f"max_video_tokens={max_video_tokens} cannot fit one {merged_patch_size}x{merged_patch_size} frame."
        )

    # When the source already fits, align downward so downstream full-frame
    # preprocessing can freeze this exact geometry without an implicit upscale.
    if height * width <= total_max_pixels:
        resized_height = max(merged_patch_size, height // merged_patch_size * merged_patch_size)
        resized_width = max(merged_patch_size, width // merged_patch_size * merged_patch_size)
        if resized_height * resized_width <= total_max_pixels:
            return resized_height, resized_width

    resized_height, resized_width = smart_resize(
        height,
        width,
        factor=merged_patch_size,
        min_pixels=merged_patch_size**2,
        max_pixels=total_max_pixels,
    )
    if resized_height * resized_width > total_max_pixels:
        downscale = math.sqrt(total_max_pixels / (resized_height * resized_width))
        resized_height = max(
            merged_patch_size,
            math.floor(resized_height * downscale / merged_patch_size) * merged_patch_size,
        )
        resized_width = max(
            merged_patch_size,
            math.floor(resized_width * downscale / merged_patch_size) * merged_patch_size,
        )
    if resized_height * resized_width > total_max_pixels:
        resized_width = max(
            merged_patch_size,
            math.floor(total_max_pixels / resized_height / merged_patch_size) * merged_patch_size,
        )
    if resized_height * resized_width > total_max_pixels:
        resized_height = max(
            merged_patch_size,
            math.floor(total_max_pixels / resized_width / merged_patch_size) * merged_patch_size,
        )
    if resized_height * resized_width > total_max_pixels:
        raise ValueError(
            f"Cannot fit one predecoded video frame inside total_max_pixels={total_max_pixels}: "
            f"resolved size is {(resized_height, resized_width)}."
        )
    return resized_height, resized_width


def canonicalize_predecoded_video_layout(
    video: torch.Tensor,
    *,
    layout: str | None = None,
) -> torch.Tensor:
    """Convert an explicitly or unambiguously laid-out tensor to ``[T,H,W,3]``.

    Shape inference intentionally fails when multiple layouts fit. For
    example, ``[3,4,H,W]`` can be either CTHW or TCHW and cannot be resolved
    from dimensions alone. Callers with layout provenance must pass it.
    """
    if not isinstance(video, torch.Tensor):
        raise TypeError(f"video must be a torch.Tensor, got {type(video)!r}.")

    valid_layouts = _PREDECODED_VIDEO_LAYOUTS_BY_RANK.get(video.ndim)
    if valid_layouts is None:
        raise ValueError(f"Predecoded video tensor must be rank 3 or 4, got shape {tuple(video.shape)}.")

    resolved_layout: str
    if layout is not None:
        if not isinstance(layout, str):
            raise TypeError(f"Predecoded video layout must be a string, got {type(layout)!r}.")
        resolved_layout = layout.strip().lower()
        if resolved_layout not in valid_layouts:
            raise ValueError(
                f"Predecoded rank-{video.ndim} video layout must be one of {sorted(valid_layouts)}, got {layout!r}."
            )
    else:
        candidate_layouts: list[str] = []
        if video.ndim == 3:
            if int(video.shape[-1]) in _PREDECODED_VIDEO_CHANNEL_COUNTS:
                candidate_layouts.append("hwc")
            if int(video.shape[0]) in _PREDECODED_VIDEO_CHANNEL_COUNTS:
                candidate_layouts.append("chw")
        else:
            if int(video.shape[-1]) in _PREDECODED_VIDEO_CHANNEL_COUNTS:
                candidate_layouts.append("thwc")
            if int(video.shape[1]) in _PREDECODED_VIDEO_CHANNEL_COUNTS:
                candidate_layouts.append("tchw")
            if int(video.shape[0]) in _PREDECODED_VIDEO_CHANNEL_COUNTS:
                candidate_layouts.append("cthw")
        if not candidate_layouts:
            raise ValueError(
                f"Cannot infer a channel axis for predecoded video shape {tuple(video.shape)}; "
                f"pass an explicit layout from {sorted(valid_layouts)}."
            )
        if len(candidate_layouts) != 1:
            raise ValueError(
                f"Ambiguous predecoded video shape {tuple(video.shape)} matches layouts {candidate_layouts}; "
                "pass an explicit video_layout discriminator."
            )
        resolved_layout = candidate_layouts[0]

    channel_axis_by_layout = {
        "chw": 0,
        "hwc": 2,
        "cthw": 0,
        "tchw": 1,
        "thwc": 3,
    }
    channel_count = int(video.shape[channel_axis_by_layout[resolved_layout]])
    if channel_count not in _PREDECODED_VIDEO_CHANNEL_COUNTS:
        raise ValueError(
            f"Predecoded video layout {resolved_layout!r} requires 1, 3, or 4 channels, got shape {tuple(video.shape)}."
        )
    if min(int(dimension) for dimension in video.shape) <= 0:
        raise ValueError(f"Predecoded video dimensions must be nonempty, got shape {tuple(video.shape)}.")

    if resolved_layout == "hwc":
        video = video.unsqueeze(0)  # [1,H,W,C]
    elif resolved_layout == "chw":
        video = video.permute(1, 2, 0).unsqueeze(0)  # [1,H,W,C]
    elif resolved_layout == "tchw":
        video = video.permute(0, 2, 3, 1)  # [T,H,W,C]
    elif resolved_layout == "cthw":
        video = video.permute(1, 2, 3, 0)  # [T,H,W,C]
    else:
        video = video  # [T,H,W,C]

    if video.shape[-1] == 1:
        video = video.expand(-1, -1, -1, 3)  # [T,H,W,3]
    elif video.shape[-1] == 4:
        video = video[..., :3]  # [T,H,W,3]
    if video.shape[-1] != 3:
        raise ValueError(f"Predecoded video must contain nonempty RGB frames, got shape {tuple(video.shape)}.")
    return video.contiguous()  # [T,H,W,3]


def normalize_predecoded_video_tensor(
    video: torch.Tensor,
    *,
    layout: str | None = None,
) -> torch.Tensor:
    """Convert a common rank-3/4 video tensor layout to RGB uint8 ``[T,H,W,3]``."""
    video = canonicalize_predecoded_video_layout(video, layout=layout)  # [T,H,W,3]
    video = video.detach().cpu()  # [T,H,W,3]
    if video.dtype == torch.bool:
        video = video.to(torch.uint8) * 255  # [T,H,W,3]
    elif video.dtype.is_floating_point or video.dtype.is_complex:
        if video.dtype.is_complex:
            raise TypeError(f"Complex predecoded video tensors are unsupported, got dtype={video.dtype}.")
        video = video.float()  # [T,H,W,3]
        if video.numel() > 0 and float(video.max()) <= 1.0:
            video = video * 255.0  # [T,H,W,3]
        video = video.clamp(0, 255).to(torch.uint8)  # [T,H,W,3]
    else:
        video = video.clamp(0, 255).to(torch.uint8)  # [T,H,W,3]
    return video.contiguous()  # [T,H,W,3]


def resize_predecoded_video_tensor(
    video: torch.Tensor,  # [T,H,W,C]
    *,
    height: int,
    width: int,
) -> torch.Tensor:  # returns [T,H',W',C]
    """Resize a canonical THWC tensor with the shared train/eval kernel."""
    if video.ndim != 4 or video.shape[-1] not in {1, 3, 4}:
        raise ValueError(f"video must be rank-4 THWC, got shape {tuple(video.shape)}.")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError(f"height must be a positive integer, got {height!r}.")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"width must be a positive integer, got {width!r}.")
    if (height, width) == (int(video.shape[1]), int(video.shape[2])):
        return video

    video_tchw = video.permute(0, 3, 1, 2).contiguous()  # [T,C,H,W]
    resized_tchw = transforms.functional.resize(
        video_tchw,
        [height, width],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )  # [T,C,H',W']
    return resized_tchw.permute(0, 2, 3, 1).contiguous()  # [T,H',W',C]


def allocate_integer_row_budget(
    total_budget: int,
    item_count: int,
    *,
    weights: list[float] | None = None,
    min_per_item: int = 1,
) -> list[int] | None:
    """Allocate an exact integer row budget with deterministic largest remainders.

    Invalid or unavailable weights intentionally fall back to equal allocation.
    ``None`` means that the row budget cannot satisfy the per-item minimum.
    """
    if isinstance(total_budget, bool) or not isinstance(total_budget, int) or total_budget <= 0:
        raise ValueError(f"total_budget must be a positive integer, got {total_budget!r}.")
    if isinstance(item_count, bool) or not isinstance(item_count, int) or item_count <= 0:
        raise ValueError(f"item_count must be a positive integer, got {item_count!r}.")
    if isinstance(min_per_item, bool) or not isinstance(min_per_item, int) or min_per_item <= 0:
        raise ValueError(f"min_per_item must be a positive integer, got {min_per_item!r}.")
    if total_budget < item_count * min_per_item:
        return None

    resolved_weights = [1.0] * item_count
    if weights is not None and len(weights) == item_count:
        try:
            candidate_weights = [float(weight) for weight in weights]
        except (TypeError, ValueError, OverflowError):
            candidate_weights = []
        if len(candidate_weights) == item_count and all(
            math.isfinite(weight) and weight > 0.0 for weight in candidate_weights
        ):
            max_weight = max(candidate_weights)
            resolved_weights = [weight / max_weight for weight in candidate_weights]

    allocations = [0] * item_count
    active_indices = list(range(item_count))
    remaining_budget = total_budget
    while active_indices:
        active_weight = sum(resolved_weights[index] for index in active_indices)
        raw_shares = {index: remaining_budget * resolved_weights[index] / active_weight for index in active_indices}
        below_minimum = [index for index in active_indices if raw_shares[index] < min_per_item]
        if below_minimum:
            for index in below_minimum:
                allocations[index] = min_per_item
                remaining_budget -= min_per_item
            below_minimum_set = set(below_minimum)
            active_indices = [index for index in active_indices if index not in below_minimum_set]
            continue

        floored_shares = {index: math.floor(raw_shares[index]) for index in active_indices}
        for index, allocation in floored_shares.items():
            allocations[index] = allocation
        remainder = remaining_budget - sum(floored_shares.values())
        remainder_order = sorted(
            active_indices,
            key=lambda index: (-(raw_shares[index] - floored_shares[index]), index),
        )
        for index in remainder_order[:remainder]:
            allocations[index] += 1
        break

    if sum(allocations) != total_budget or any(allocation < min_per_item for allocation in allocations):
        raise RuntimeError(
            f"Invalid media-budget allocation {allocations!r} for total={total_budget}, "
            f"count={item_count}, minimum={min_per_item}."
        )
    return allocations


__all__ = [
    "PREDECODED_VIDEO_LAYOUT_KEY",
    "allocate_integer_row_budget",
    "canonicalize_predecoded_video_layout",
    "normalize_predecoded_video_tensor",
    "resize_predecoded_video_tensor",
    "resolve_predecoded_video_frame_size",
]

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

"""Training sample visualization helpers for tokenizer canary reviews.

The callback renders task-specific diagnostic cards:
- Grounding: red ground-truth and blue generated bbox_2d/point_2d overlays.
- Multi-image rows: labeled contact sheets route ``Image-N``/``Picture N`` geometry
  to the corresponding tile. If answers use ``<frame n>`` trajectory syntax, frame
  labels are zero-based and ``<frame 2>`` draws on the tile labeled ``Frame 2``.
- Video rows: frame strips from the sparse visual payload. Temporal canaries rely on
  the adapter's timestamp overlay being present in the reconstructed frames.

These visualizations are review aids only; they do not affect training data.
"""

from __future__ import annotations

from contextlib import nullcontext

from cosmos_framework.callbacks.tokenizer.uniae.common import (
    HAS_WANDB,
    NEMOTRON_2B_EOS_TOKEN_ID,
    NEMOTRON_2B_NEWLINE_TOKEN_ID,
    NEMOTRON_2B_VISION_END_TOKEN_ID,
    QWEN3_IM_END_TOKEN_ID,
    QWEN3_NEWLINE_TOKEN_ID,
    QWEN3_VISION_END_TOKEN_ID,
    Any,
    Callback,
    _extract_vqa_question_text_from_prompt,
    distributed,
    logging,
    re,
    torch,
    wandb,
)
from cosmos_framework.callbacks.tokenizer.uniae.sample_logger import SampleLogger
from cosmos_framework.data.tokenizer.visual.task_types import (
    TaskFamily,
    normalize_task_type,
    task_type_is,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    NEMOTRON_2B_SPEC,
    NEMOTRON_2B_THINK_END_TOKEN,
    NEMOTRON_2B_THINK_START_TOKEN,
)
from cosmos_framework.runtime.backends.precision import model_compute_autocast, model_compute_dtype


def _strip_visual_placeholder_for_display(question_text: str) -> str:
    """Remove visual placeholders from a question intended for display only."""
    display_text = re.sub(r"(?m)^\s*(?:Picture\s+\d+:\s*)?<image>\s*\n?", "", question_text)
    display_text = re.sub(r"(?m)^\s*Picture\s+\d+:\s*$\n?", "", display_text)
    display_text = re.sub(r"\n{3,}", "\n\n", display_text)
    return display_text.strip()


def _normalize_callback_task_type(task_type: Any, default: str) -> str:
    """Match the model's task-label normalization for callback batch metadata."""
    return normalize_task_type(task_type, default=default)


def _get_packed_segment_metadata(
    data_batch: dict[str, Any],
    metadata_key: str,
    *,
    packed_group_index: int,
    segment_id: int,
) -> str | None:
    """Return metadata aligned with one packed output group and segment."""
    packed_values = data_batch.get(metadata_key)
    if not isinstance(packed_values, list) or packed_group_index >= len(packed_values):
        return None
    group_values = packed_values[packed_group_index]
    if not isinstance(group_values, list) or segment_id >= len(group_values):
        return None
    value = group_values[segment_id]
    if value is None:
        return None
    return str(value)


def _get_packed_image_token_counts_by_visual(
    data_batch: dict[str, Any],
    *,
    packed_group_index: int,
    segment_id: int,
) -> list[int] | None:
    """Return per-visual merged-token counts for one packed sample."""
    packed_counts = data_batch.get("packed_image_token_counts_by_visual")
    if not isinstance(packed_counts, list) or packed_group_index >= len(packed_counts):
        return None
    group_counts = packed_counts[packed_group_index]
    if not isinstance(group_counts, list) or segment_id >= len(group_counts):
        return None
    visual_counts = group_counts[segment_id]
    if not isinstance(visual_counts, list) or not visual_counts:
        return None
    return [int(token_count) for token_count in visual_counts]


def _get_packed_image_token_block_counts_by_visual(
    data_batch: dict[str, Any],
    *,
    packed_group_index: int,
    segment_id: int,
) -> list[list[int]] | None:
    """Return per-visual token-block counts for one packed sample."""
    packed_counts = data_batch.get("packed_image_token_block_counts_by_visual")
    if not isinstance(packed_counts, list) or packed_group_index >= len(packed_counts):
        return None
    group_counts = packed_counts[packed_group_index]
    if not isinstance(group_counts, list) or segment_id >= len(group_counts):
        return None
    visual_block_counts = group_counts[segment_id]
    if not isinstance(visual_block_counts, list) or not visual_block_counts:
        return None
    return [[int(token_count) for token_count in block_counts] for block_counts in visual_block_counts]


def _get_packed_image_token_block_prefixes_by_visual(
    data_batch: dict[str, Any],
    *,
    packed_group_index: int,
    segment_id: int,
) -> list[list[str]] | None:
    """Return per-visual text prefixes for one packed sample's token blocks."""
    packed_prefixes = data_batch.get("packed_image_token_block_prefixes_by_visual")
    if not isinstance(packed_prefixes, list) or packed_group_index >= len(packed_prefixes):
        return None
    group_prefixes = packed_prefixes[packed_group_index]
    if not isinstance(group_prefixes, list) or segment_id >= len(group_prefixes):
        return None
    visual_block_prefixes = group_prefixes[segment_id]
    if not isinstance(visual_block_prefixes, list) or not visual_block_prefixes:
        return None
    return [[str(prefix) for prefix in block_prefixes] for block_prefixes in visual_block_prefixes]


def _get_packed_visual_media_types(
    data_batch: dict[str, Any],
    *,
    packed_group_index: int,
    segment_id: int,
) -> list[str] | None:
    """Return ordered image/video labels for one packed sample."""
    packed_media_types = data_batch.get("packed_visual_media_types")
    if not isinstance(packed_media_types, list) or packed_group_index >= len(packed_media_types):
        return None
    group_media_types = packed_media_types[packed_group_index]
    if not isinstance(group_media_types, list) or segment_id >= len(group_media_types):
        return None
    visual_media_types = group_media_types[segment_id]
    if not isinstance(visual_media_types, list) or not visual_media_types:
        return None
    return [str(media_type) for media_type in visual_media_types]


def _select_vqa_ground_truth_display_tokens(
    text_inputs: torch.Tensor | None,
    text_targets: torch.Tensor,
    *,
    text_decoder_family: str,
    eos_token_ids: tuple[int, ...],
    think_token_id: int | None = None,
    end_think_token_id: int | None = None,
) -> torch.Tensor:
    """Select first-answer tokens for W&B display without losing masked think openers."""
    valid_positions = (text_targets != -100).nonzero(as_tuple=True)[0]  # [N_valid]
    if valid_positions.numel() == 0:
        return text_targets.new_empty((0,))  # [0]

    valid_target_tokens = text_targets[valid_positions]  # [N_valid]
    if text_decoder_family == NEMOTRON_2B_SPEC.family:
        eos_token_tensor = torch.tensor(eos_token_ids, device=text_targets.device, dtype=text_targets.dtype)  # [E]
        answer_end_offsets = torch.isin(valid_target_tokens, eos_token_tensor).nonzero(as_tuple=True)[0]  # [N_eos]
    else:
        answer_end_offsets = (valid_target_tokens == QWEN3_IM_END_TOKEN_ID).nonzero(as_tuple=True)[0]  # [N_eos]

    if answer_end_offsets.numel() > 0:
        first_answer_end = int(answer_end_offsets[0].item()) + 1
        selected_positions = valid_positions[:first_answer_end]  # [N_answer]
        selected_target_tokens = valid_target_tokens[:first_answer_end]  # [N_answer]
    else:
        selected_positions = valid_positions  # [N_answer]
        selected_target_tokens = valid_target_tokens  # [N_answer]

    if text_inputs is None:
        return selected_target_tokens  # [N_answer]

    display_start = int(selected_positions[0].item())
    if (
        text_decoder_family == NEMOTRON_2B_SPEC.family
        and think_token_id is not None
        and end_think_token_id is not None
        and display_start > 0
        and int(text_inputs[display_start - 1].item()) == int(think_token_id)
        and bool((selected_target_tokens == int(end_think_token_id)).any().item())
    ):
        return torch.cat((text_inputs[display_start - 1 : display_start], selected_target_tokens), dim=0)  # [S_display]
    return selected_target_tokens  # [N_answer]


def _extract_grounding_boxes(text: str) -> list[tuple[float, float, float, float]]:
    """Extract grounding boxes from JSON, tuple, XML tag, or referring-region text."""
    bbox_2d_pattern = re.compile(
        r"[\"']bbox_2d[\"']\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
        r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
    )
    bbox_tag_pattern = re.compile(
        r"<bbox>\s*[\[\(]?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
        r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]?\s*</bbox>",
        flags=re.IGNORECASE,
    )
    tuple_box_pattern = re.compile(
        r"(?<![\w\]])\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
        r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)"
    )
    bracket_box_pattern = re.compile(
        r"(?<![\w\"'])\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
        r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
    )

    boxes: list[tuple[float, float, float, float]] = []
    seen_boxes: set[tuple[float, float, float, float]] = set()
    for pattern in (bbox_2d_pattern, bbox_tag_pattern, tuple_box_pattern, bracket_box_pattern):
        for match in pattern.finditer(text):
            box = tuple(float(value) for value in match.groups())
            if box not in seen_boxes:
                boxes.append(box)
                seen_boxes.add(box)
    return boxes


def _extract_grounding_points(text: str) -> list[tuple[float, float]]:
    """Extract grounding points from JSON or referring-point text."""
    point_2d_pattern = re.compile(r"[\"']point_2d[\"']\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")
    labeled_point_pattern = re.compile(
        r"\b(?:point|coordinate|coordinates)\b[^\[\(]{0,24}[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,"
        r"\s*(-?\d+(?:\.\d+)?)\s*[\]\)]",
        flags=re.IGNORECASE,
    )

    points: list[tuple[float, float]] = []
    seen_points: set[tuple[float, float]] = set()
    for pattern in (point_2d_pattern, labeled_point_pattern):
        for match in pattern.finditer(text):
            point = tuple(float(value) for value in match.groups())
            if point not in seen_points:
                points.append(point)
                seen_points.add(point)
    return points


def _has_grounding_geometry(text: str) -> bool:
    """Return whether display text contains drawable grounding geometry."""
    return bool(_extract_grounding_boxes(text) or _extract_grounding_points(text))


_VISUAL_REFERENCE_PATTERN = re.compile(r"\b(?:picture|image)\s*[-_ ]?\s*(\d+)\b", flags=re.IGNORECASE)


def _resolve_visual_reference_indices(text: str, visual_count: int) -> list[int]:
    """Resolve explicit image/picture references to zero-based visual indices."""
    ordinals = [int(match.group(1)) for match in _VISUAL_REFERENCE_PATTERN.finditer(text)]
    uses_zero_based_indices = 0 in ordinals
    indices: list[int] = []
    for ordinal in ordinals:
        visual_index = ordinal if uses_zero_based_indices else ordinal - 1
        if 0 <= visual_index < visual_count and visual_index not in indices:
            indices.append(visual_index)
    return indices


def _is_frame_contact_sheet(
    *,
    image_count: int,
    visual_text: str,
    image_token_counts_by_visual: list[int] | None,
) -> bool:
    """Distinguish reconstructed video frames from independent image visuals."""
    if re.search(r"<frame\s+\d+>", visual_text, flags=re.IGNORECASE):
        return True
    if image_count <= 1:
        return False
    if image_token_counts_by_visual is not None:
        return len(image_token_counts_by_visual) != image_count
    return image_count > 4


def _split_grounding_text_by_visual(
    text: str,
    *,
    visual_count: int,
    fallback_visual_indices: list[int] | None = None,
) -> dict[int, str]:
    """Route grounding snippets to explicitly referenced image tiles."""
    if visual_count <= 0 or not _has_grounding_geometry(text):
        return {}
    if visual_count == 1:
        return {0: text}

    matches = list(_VISUAL_REFERENCE_PATTERN.finditer(text))
    uses_zero_based_indices = any(int(match.group(1)) == 0 for match in matches)
    routed_parts: dict[int, list[str]] = {}
    for match_index, match in enumerate(matches):
        ordinal = int(match.group(1))
        visual_index = ordinal if uses_zero_based_indices else ordinal - 1
        if visual_index < 0 or visual_index >= visual_count:
            continue
        section_end = matches[match_index + 1].start() if match_index + 1 < len(matches) else len(text)
        section = text[match.start() : section_end]
        if _has_grounding_geometry(section):
            routed_parts.setdefault(visual_index, []).append(section)

    if routed_parts:
        return {visual_index: "\n".join(parts) for visual_index, parts in routed_parts.items()}

    explicit_visual_indices = _resolve_visual_reference_indices(text, visual_count)
    target_indices = explicit_visual_indices if len(explicit_visual_indices) == 1 else fallback_visual_indices
    if target_indices is not None and len(target_indices) == 1:
        return {target_indices[0]: text}
    return {}


def _draw_grounding_geometry_on_pil_images(
    pil_images: list[Any],
    text: str,
    *,
    color: tuple[int, int, int],
    inset_pixels: int = 0,
    fallback_visual_indices: list[int] | None = None,
) -> list[Any]:
    """Draw grounding geometry on the image tiles identified by the text."""
    routed_text = _split_grounding_text_by_visual(
        text,
        visual_count=len(pil_images),
        fallback_visual_indices=fallback_visual_indices,
    )
    drawn_images = list(pil_images)
    for visual_index, visual_text in routed_text.items():
        drawn_images[visual_index] = _draw_grounding_geometry_on_pil_image(
            drawn_images[visual_index],
            visual_text,
            color=color,
            inset_pixels=inset_pixels,
        )
    return drawn_images


def _extract_trajectory_geometry(text: str) -> list[tuple[int, list[tuple[float, float]]]]:
    """Extract frame-indexed trajectories from structured VQA answers."""
    trajectory_pattern = re.compile(
        r"<trajectory>\s*<frame\s+(\d+)>\s*:\s*(.*?)</trajectory>",
        flags=re.IGNORECASE | re.DOTALL,
    )
    point_pattern = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")

    trajectories: list[tuple[int, list[tuple[float, float]]]] = []
    for match in trajectory_pattern.finditer(text):
        frame_index = int(match.group(1))
        points = [(float(x_coord), float(y_coord)) for x_coord, y_coord in point_pattern.findall(match.group(2))]
        if points:
            trajectories.append((frame_index, points))
    return trajectories


def _has_trajectory_geometry(text: str) -> bool:
    """Return whether display text contains drawable trajectory geometry."""
    return bool(_extract_trajectory_geometry(text))


def _draw_grounding_geometry_on_pil_image(
    pil_img: Any,
    text: str,
    color: tuple[int, int, int] = (255, 0, 0),
    inset_pixels: int = 0,
) -> Any:
    """Overlay normalized or 0-1000 grounding boxes and points on a PIL image."""
    boxes = _extract_grounding_boxes(text)
    points = _extract_grounding_points(text)
    if not boxes and not points:
        return pil_img

    from PIL import ImageDraw

    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    width, height = img.size
    line_width = max(2, min(width, height) // 200)

    for x1, y1, x2, y2 in boxes:
        scale = 1.0 if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5 else 1000.0
        left = int(round(min(x1, x2) / scale * width))
        top = int(round(min(y1, y2) / scale * height))
        right = int(round(max(x1, x2) / scale * width))
        bottom = int(round(max(y1, y2) / scale * height))
        left = max(0, min(width - 1, left))
        right = max(0, min(width - 1, right))
        top = max(0, min(height - 1, top))
        bottom = max(0, min(height - 1, bottom))
        if inset_pixels > 0 and right - left > 2 * inset_pixels and bottom - top > 2 * inset_pixels:
            left += inset_pixels
            top += inset_pixels
            right -= inset_pixels
            bottom -= inset_pixels
        draw.rectangle((left, top, right, bottom), outline=color, width=line_width)

    radius = max(3, min(width, height) // 80)
    for x_coord, y_coord in points:
        scale = 1.0 if max(abs(x_coord), abs(y_coord)) <= 1.5 else 1000.0
        x_pixel = int(round(x_coord / scale * width))
        y_pixel = int(round(y_coord / scale * height))
        x_pixel = max(0, min(width - 1, x_pixel))
        y_pixel = max(0, min(height - 1, y_pixel))
        draw_radius = radius - inset_pixels if inset_pixels > 0 and radius > inset_pixels else radius
        draw.ellipse(
            (x_pixel - draw_radius, y_pixel - draw_radius, x_pixel + draw_radius, y_pixel + draw_radius),
            fill=color,
            outline=color,
        )

    return img


def _trajectory_point_to_pixel(
    point: tuple[float, float],
    width: int,
    height: int,
) -> tuple[int, int]:
    """Convert normalized or 0-1000 trajectory coordinates to image pixels."""
    x_coord, y_coord = point
    scale = 1.0 if max(abs(x_coord), abs(y_coord)) <= 1.5 else 1000.0
    x_pixel = int(round(x_coord / scale * width))
    y_pixel = int(round(y_coord / scale * height))
    x_pixel = max(0, min(width - 1, x_pixel))
    y_pixel = max(0, min(height - 1, y_pixel))
    return x_pixel, y_pixel


def _draw_trajectory_geometry_on_pil_images(
    pil_images: list[Any],
    text: str,
    color: tuple[int, int, int],
) -> list[Any]:
    """Overlay frame-indexed trajectories on a sequence of PIL images."""
    trajectories = _extract_trajectory_geometry(text)
    if not trajectories:
        return pil_images

    from PIL import ImageDraw

    drawn_images = [pil_image.copy() for pil_image in pil_images]
    for frame_index, points in trajectories:
        if frame_index < 0 or frame_index >= len(drawn_images):
            continue
        img = drawn_images[frame_index]
        draw = ImageDraw.Draw(img)
        width, height = img.size
        line_width = max(2, min(width, height) // 120)
        radius = max(3, min(width, height) // 80)
        pixel_points = [_trajectory_point_to_pixel(point, width, height) for point in points]

        if len(pixel_points) >= 2:
            draw.line(pixel_points, fill=(255, 255, 255), width=line_width + 2)
            draw.line(pixel_points, fill=color, width=line_width)

        for point_index, (x_pixel, y_pixel) in enumerate(pixel_points):
            draw.ellipse(
                (x_pixel - radius, y_pixel - radius, x_pixel + radius, y_pixel + radius),
                fill=color,
                outline=(255, 255, 255),
                width=max(1, line_width // 2),
            )
            if point_index in {0, len(pixel_points) - 1}:
                label = "S" if point_index == 0 else "E"
                draw.text((x_pixel + radius + 1, y_pixel - radius), label, fill=color)

    return drawn_images


def _reconstruct_pil_images_from_sparse_patches(
    feats: torch.Tensor,
    coords: torch.Tensor,
    patch_size: tuple[int, int, int],
) -> list[Any]:
    """Reconstruct one display image per temporal slice in a sparse sample.

    Dataset preprocessing emits coordinates as ``(T,H,W,Z)``. Packed collate
    prepends the segment id, giving ``(segment,T,H,W,Z)``. The trailing ``Z``
    coordinate is not spatial width, so column resolution must stay explicit.
    """
    if feats.numel() == 0 or coords.numel() == 0:
        return []

    from einops import rearrange as einops_rearrange
    from PIL import Image as PILImage

    feats_cpu = feats.float().cpu()  # [N,D]
    coords_cpu = coords.cpu()  # [N,C]
    if coords_cpu.shape[1] < 3:
        return []
    if coords_cpu.shape[1] >= 5:
        time_col = 1
        h_col = 2
        w_col = 3
    elif coords_cpu.shape[1] == 4:
        time_col = 0
        h_col = 1
        w_col = 2
    else:
        time_col = 0
        h_col = 1
        w_col = 2
    Pt, Ph, Pw = patch_size

    pil_images: list[Any] = []
    time_values = torch.unique(coords_cpu[:, time_col], sorted=True)  # [T]
    for time_value in time_values.tolist():
        time_mask = coords_cpu[:, time_col] == int(time_value)  # [N]
        time_feats = feats_cpu[time_mask]  # [N_i,D]
        time_coords = coords_cpu[time_mask]  # [N_i,C]
        if time_feats.numel() == 0:
            continue

        h_patches = int(time_coords[:, h_col].max().item()) + 1
        w_patches = int(time_coords[:, w_col].max().item()) + 1
        patch_count = h_patches * w_patches
        if time_feats.shape[0] < patch_count:
            continue

        sort_key = time_coords[:, h_col].long() * w_patches + time_coords[:, w_col].long()  # [N_i]
        sorted_indices = torch.argsort(sort_key)  # [N_i]
        sorted_feats = time_feats[sorted_indices[:patch_count]]  # [H_p*W_p,D]
        vis_img = einops_rearrange(
            sorted_feats,
            "(h w) (Pt Ph Pw C) -> Pt (h Ph) (w Pw) C",
            h=h_patches,
            w=w_patches,
            Pt=Pt,
            Ph=Ph,
            Pw=Pw,
            C=3,
        )[0]  # [H,W,3]
        vis_img = (vis_img.clamp(-1, 1) + 1) / 2  # [H,W,3]
        img_np = (vis_img.numpy() * 255).clip(0, 255).astype("uint8")  # [H,W,3]
        pil_images.append(PILImage.fromarray(img_np))

    return pil_images


def _build_image_contact_sheet(
    pil_images: list[Any],
    *,
    label_prefix: str = "Picture",
    max_columns: int | None = None,
    start_index: int = 1,
) -> Any | None:
    """Build a compact labeled contact sheet for one or more PIL images."""
    if not pil_images:
        return None
    if len(pil_images) == 1:
        return pil_images[0]

    from PIL import Image as PILImage
    from PIL import ImageDraw

    max_tile_height = 260
    label_height = 24
    gap = 8
    tiles = []
    for pil_image in pil_images:
        tile = pil_image.copy()
        tile.thumbnail((max_tile_height * 2, max_tile_height))
        tiles.append(tile)

    column_count = len(tiles) if max_columns is None else max(1, min(max_columns, len(tiles)))
    row_count = (len(tiles) + column_count - 1) // column_count
    column_widths = [
        max(tiles[tile_index].width for tile_index in range(column_index, len(tiles), column_count))
        for column_index in range(column_count)
    ]
    row_heights = [
        max(
            tiles[tile_index].height
            for tile_index in range(row_index * column_count, min((row_index + 1) * column_count, len(tiles)))
        )
        for row_index in range(row_count)
    ]

    sheet_width = sum(column_widths) + gap * (column_count - 1)
    sheet_height = sum(label_height + row_height for row_height in row_heights) + gap * (row_count - 1)
    sheet = PILImage.new("RGB", (sheet_width, sheet_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    for image_index, tile in enumerate(tiles):
        row_index = image_index // column_count
        column_index = image_index % column_count
        x_offset = sum(column_widths[:column_index]) + gap * column_index
        y_offset = sum(label_height + row_heights[index] for index in range(row_index)) + gap * row_index
        tile_x_offset = x_offset + (column_widths[column_index] - tile.width) // 2
        draw.text((tile_x_offset, y_offset + 2), f"{label_prefix} {image_index + start_index}", fill=(0, 0, 0))
        sheet.paste(tile, (tile_x_offset, y_offset + label_height))

    return sheet


class SampleVisualizationCallback(Callback):
    """Callback for visualizing tokenizer reconstructions.

    Uses SampleLogger to log images/videos to wandb.
    Caches the last reconstruction so visualization works even when
    current task is text-only (no reconstruction).

    Note: Uses on_training_step_batch_end to cache reconstructions from ALL
    micro-batches during gradient accumulation, ensuring we capture recon
    outputs even when the last micro-batch is a text task.

    Args:
        vis_interval: Interval (in iterations) for visualization.
        log_every_n_samples: Log every n samples per task type.
        max_samples: Maximum samples to visualize.
    """

    def __init__(
        self,
        vis_interval: int = 1000,
        log_every_n_samples: int = 10,
        max_samples: int = 2,
    ) -> None:
        super().__init__()
        self.vis_interval = vis_interval
        self.sample_logger = SampleLogger(
            log_every_n=log_every_n_samples,
            max_samples=max_samples,
        )
        # GPU tensor references per task type (no CPU transfer yet)
        # Keys: task_type (e.g., "image_rec", "video_rec")
        self._pending_by_task: dict[str, dict[str, Any]] = {}
        # CPU tensors for visualization per task type (after transfer)
        self._cached_by_task: dict[str, dict[str, Any]] = {}

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Cache GPU tensor references from micro-batches with reconstruction data.

        Stores GPU tensor references (no CPU transfer) from any micro-batch that has
        reconstruction data. The actual GPU→CPU transfer is deferred to on_training_step_end
        when visualization is needed.

        Caches separately per task type (image_rec, video_rec, etc.) so both image and
        video reconstructions can be visualized in WandB.

        Note: We cache at EVERY iteration (not just vis_interval-1) to handle grad_accum_iter=1
        where vis_interval-1 may land on a text batch. The overhead is minimal:
        - .detach() is ~microseconds (no data copy, just creates tensor view)
        - Memory: one batch per task type kept alive, overwritten every rec iteration
        """
        if not distributed.is_rank0():
            return

        task_type = output_batch.get("task_type", "image_rec")

        # Cache GPU tensor references from non-text tasks (no CPU transfer yet)
        # Cache at every rec iteration so we always have the most recent reconstruction
        # Cache per task type to support both image and video visualization
        if not task_type_is(
            task_type,
            TaskFamily.IMAGE_TEXT,
            TaskFamily.IMAGE_CAPTION,
            TaskFamily.IMAGE_VQA,
        ):
            inputs = output_batch.get("inputs")
            recons = output_batch.get("reconstructions")
            recons_discrete = output_batch.get("reconstructions_discrete")
            if inputs is not None and recons is not None:
                # Normalize task type for grouping (e.g., "video_rec_p16t4_w" -> "video_rec")
                if task_type_is(task_type, TaskFamily.VIDEO_RECONSTRUCTION):
                    task_key = "video_rec"
                else:
                    task_key = "image_rec"
                # Store GPU tensor references per task type
                self._pending_by_task[task_key] = {
                    "inputs": inputs.detach(),
                    "recons": recons.detach(),
                    "recons_discrete": recons_discrete.detach() if recons_discrete is not None else None,
                    "task_type": task_type,
                }

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Visualize reconstructions periodically after optimizer step.

        Transfers pending GPU tensors to CPU only at vis_interval iterations,
        avoiding redundant transfers during gradient accumulation.

        Logs both image and video reconstructions separately to WandB.
        """
        if not distributed.is_rank0():
            return

        # Only visualize at intervals
        if iteration % self.vis_interval != 0:
            return

        # Transfer pending GPU tensors to CPU (only at vis_interval)
        for task_key, pending in self._pending_by_task.items():
            self._cached_by_task[task_key] = {
                "inputs": pending["inputs"].cpu(),
                "recons": pending["recons"].cpu(),
                "recons_discrete": pending["recons_discrete"].cpu() if pending["recons_discrete"] is not None else None,
                "task_type": pending["task_type"],
            }
        # Clear pending references
        self._pending_by_task = {}

        # Visualize each cached task type
        if not self._cached_by_task:
            logging.info(f"[Vis] Iter {iteration}: No cached reconstruction yet")
            return

        for task_key, cached in self._cached_by_task.items():
            inputs = cached["inputs"]
            recons = cached["recons"]
            recons_discrete = cached["recons_discrete"]

            # Normalize to [0, 1] for visualization
            if isinstance(inputs, list):
                inputs_norm = [(img.clamp(-1.0, 1.0).float().detach() + 1.0) / 2.0 for img in inputs]
                recons_norm = [(rec.clamp(-1.0, 1.0).float().detach() + 1.0) / 2.0 for rec in recons]
                if recons_discrete is not None:
                    recons_discrete_norm = [
                        (rec.clamp(-1.0, 1.0).float().detach() + 1.0) / 2.0 for rec in recons_discrete
                    ]
                else:
                    recons_discrete_norm = None
            else:
                inputs_norm = (inputs.clamp(-1.0, 1.0).float().detach() + 1.0) / 2.0
                recons_norm = (recons.clamp(-1.0, 1.0).float().detach() + 1.0) / 2.0
                if recons_discrete is not None:
                    recons_discrete_norm = (recons_discrete.clamp(-1.0, 1.0).float().detach() + 1.0) / 2.0
                else:
                    recons_discrete_norm = None

            # Ensure 5D tensor (B, T, C, H, W) for log_visuals
            is_video = task_key == "video_rec"
            if inputs_norm.dim() == 4:
                if is_video:
                    # Video: (T, C, H, W) -> (1, T, C, H, W)
                    inputs_norm = inputs_norm.unsqueeze(0)
                    recons_norm = recons_norm.unsqueeze(0)
                    if recons_discrete_norm is not None:
                        recons_discrete_norm = recons_discrete_norm.unsqueeze(0)
                else:
                    # Image: (B, C, H, W) -> (B, 1, C, H, W)
                    inputs_norm = inputs_norm.unsqueeze(1)
                    recons_norm = recons_norm.unsqueeze(1)
                    if recons_discrete_norm is not None:
                        recons_discrete_norm = recons_discrete_norm.unsqueeze(1)

            # Log VAE (continuous) reconstruction with task type in tag
            self.sample_logger.log_visuals(
                original=inputs_norm,
                reconstruction=recons_norm,
                global_step=iteration,
                tag=f"vis/vae_{task_key}",
            )

            # Log discrete reconstruction if available
            if recons_discrete_norm is not None:
                self.sample_logger.log_visuals(
                    original=inputs_norm,
                    reconstruction=recons_discrete_norm,
                    global_step=iteration,
                    tag=f"vis/discrete_{task_key}",
                )


class CaptionVisualizationCallback(Callback):
    """Callback for visualizing generated captions vs ground truth on WandB.

    At vis_interval, generates a caption from a cached image using the text decoder
    and logs a WandB table with: generated caption, ground truth caption.

    Args:
        vis_interval: Interval (in iterations) for caption generation.
        system_prompt: System prompt used for VQA visualization replay.
    """

    def __init__(
        self,
        vis_interval: int = 1000,
        system_prompt: str = "You are a helpful assistant.",
    ) -> None:
        super().__init__()
        self.vis_interval = vis_interval
        self.system_prompt = str(system_prompt)
        # Separate caches for caption and VQA so they don't overwrite each other
        self._cache: dict[str, dict[str, Any]] = {}  # key: "caption" or "vqa"
        self._gt_tokenizer = None

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if not distributed.is_rank0():
            return

        task_type = output_batch.get("task_type", "")
        normalized_task_type = _normalize_callback_task_type(task_type, default="unknown")
        if not task_type_is(normalized_task_type, TaskFamily.IMAGE_CAPTION, TaskFamily.IMAGE_VQA):
            return
        runtime_task_type = _normalize_callback_task_type(
            data_batch.get("resolved_task_type"),
            default=normalized_task_type,
        )

        # Cache one image's features for caption/VQA generation
        coords = data_batch.get("coords")
        feats = data_batch.get("feats")
        text_targets = data_batch.get("text_targets")
        text_inputs = data_batch.get("text_inputs")
        if coords is None or feats is None or coords.numel() == 0:
            return

        # Determine cache key
        is_vqa = task_type_is(normalized_task_type, TaskFamily.IMAGE_VQA)
        cache_key = "vqa" if is_vqa else "caption"
        network = model.network if hasattr(model, "network") else None
        text_decoder = getattr(network, "text_decoder_wrapper", None) if network is not None else None
        text_decoder_family = getattr(getattr(text_decoder, "spec", None), "family", "qwen3")
        eos_token_ids = tuple(
            getattr(getattr(text_decoder, "spec", None), "eos_token_ids", (NEMOTRON_2B_EOS_TOKEN_ID,))
        )
        tokenizer = None
        think_token_id: int | None = None
        end_think_token_id: int | None = None
        if is_vqa and text_decoder is not None:
            try:
                tokenizer = text_decoder._ensure_caption_tokenizer()
                self._gt_tokenizer = tokenizer
                if text_decoder_family == NEMOTRON_2B_SPEC.family:
                    think_token_id = int(tokenizer.convert_tokens_to_ids(NEMOTRON_2B_THINK_START_TOKEN))
                    end_think_token_id = int(tokenizer.convert_tokens_to_ids(NEMOTRON_2B_THINK_END_TOKEN))
            except Exception:
                tokenizer = self._gt_tokenizer

        # Extract first image (first segment) from the packed batch
        first_seg_id = coords[0, 0]
        seg_mask = coords[:, 0] == first_seg_id
        first_seg_id_int = int(first_seg_id.item())

        entry: dict[str, Any] = {
            "feats": feats[seg_mask].detach(),
            "coords": coords[seg_mask].detach(),
            "task_type": str(task_type),
            "runtime_task_type": runtime_task_type,
            "gt_tokens": None,
            "question": None,
            "sample_key": _get_packed_segment_metadata(
                data_batch,
                "packed_sample_keys",
                packed_group_index=0,
                segment_id=first_seg_id_int,
            ),
            "source_url": _get_packed_segment_metadata(
                data_batch,
                "packed_source_urls",
                packed_group_index=0,
                segment_id=first_seg_id_int,
            ),
            "image_token_counts_by_visual": _get_packed_image_token_counts_by_visual(
                data_batch,
                packed_group_index=0,
                segment_id=first_seg_id_int,
            ),
            "image_token_block_counts_by_visual": _get_packed_image_token_block_counts_by_visual(
                data_batch,
                packed_group_index=0,
                segment_id=first_seg_id_int,
            ),
            "image_token_block_prefixes_by_visual": _get_packed_image_token_block_prefixes_by_visual(
                data_batch,
                packed_group_index=0,
                segment_id=first_seg_id_int,
            ),
            "visual_media_types": _get_packed_visual_media_types(
                data_batch,
                packed_group_index=0,
                segment_id=first_seg_id_int,
            ),
            "text_decoder_family": text_decoder_family,
            "eos_token_ids": eos_token_ids,
        }

        # Extract ONLY the first segment's ground truth
        segment_ids = data_batch.get("segment_ids")
        segment_text_inputs = None
        segment_text_targets = None
        if text_targets is not None and segment_ids is not None:
            first_text_seg_mask = segment_ids[0] == first_seg_id_int  # [S]
            segment_text_targets = text_targets[0][first_text_seg_mask].detach()  # [S_seg]
            if text_inputs is not None:
                segment_text_inputs = text_inputs[0][first_text_seg_mask].detach()  # [S_seg]
        elif text_targets is not None:
            segment_text_targets = text_targets[0].detach()  # [S]
            if text_inputs is not None:
                segment_text_inputs = text_inputs[0].detach()  # [S]

        # For VQA: extract the question from text_inputs
        if is_vqa and text_inputs is not None:
            try:
                if segment_ids is not None:
                    first_text_seg_mask = segment_ids[0] == first_seg_id_int
                    tids = text_inputs[0][first_text_seg_mask].tolist()
                else:
                    tids = text_inputs[0].tolist()
                if tokenizer is not None:
                    prompt_text = tokenizer.decode(tids, skip_special_tokens=False)
                    entry["question"] = _extract_vqa_question_text_from_prompt(
                        prompt_text,
                        text_decoder_family,
                        visual_media_types=entry["visual_media_types"],
                    )
                else:
                    if text_decoder_family == "nemotron_2b":
                        vision_end_token_id = NEMOTRON_2B_VISION_END_TOKEN_ID
                        end_token_ids = set(eos_token_ids) if eos_token_ids else {NEMOTRON_2B_EOS_TOKEN_ID}
                        newline_token_ids = {NEMOTRON_2B_NEWLINE_TOKEN_ID}
                    else:
                        vision_end_token_id = QWEN3_VISION_END_TOKEN_ID
                        end_token_ids = {QWEN3_IM_END_TOKEN_ID}
                        newline_token_ids = {QWEN3_NEWLINE_TOKEN_ID}

                    vision_end_positions = [
                        token_index for token_index, token_id in enumerate(tids) if token_id == vision_end_token_id
                    ]
                    expected_vision_block_count = 1
                    if entry["image_token_block_counts_by_visual"] is not None:
                        expected_vision_block_count = sum(
                            len(block_counts) for block_counts in entry["image_token_block_counts_by_visual"]
                        )
                    ve_pos = (
                        vision_end_positions[expected_vision_block_count - 1]
                        if len(vision_end_positions) >= expected_vision_block_count
                        else -1
                    )
                    if ve_pos >= 0:
                        after_ve = tids[ve_pos + 1 :]
                        im_end_offset = next(
                            (idx for idx, token_id in enumerate(after_ve) if token_id in end_token_ids),
                            len(after_ve),
                        )
                        q_start = 1 if after_ve and after_ve[0] in newline_token_ids else 0
                        entry["question"] = after_ve[q_start:im_end_offset]
            except Exception:
                pass

        if is_vqa and segment_text_targets is not None:
            entry["gt_tokens"] = _select_vqa_ground_truth_display_tokens(
                segment_text_inputs,
                segment_text_targets,
                text_decoder_family=text_decoder_family,
                eos_token_ids=eos_token_ids,
                think_token_id=think_token_id,
                end_think_token_id=end_think_token_id,
            )
        elif segment_text_targets is not None:
            entry["gt_tokens"] = segment_text_targets

        self._cache[cache_key] = entry

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if not distributed.is_rank0():
            return
        if iteration % self.vis_interval != 0:
            return
        if not self._cache:
            return
        if not HAS_WANDB or wandb.run is None:
            return

        network = model.network if hasattr(model, "network") else None
        if network is None or not hasattr(network, "text_decoder_wrapper"):
            return
        text_decoder = network.text_decoder_wrapper
        if text_decoder is None:
            return

        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        Pt, Ph, Pw = network.patch_size

        # Visualize each cached task type (caption and/or VQA)
        for cache_key, entry in self._cache.items():
            try:
                cached_feats = entry["feats"]
                cached_coords = entry["coords"]
                cached_runtime_task_type = entry.get("runtime_task_type", entry.get("task_type"))
                cached_gt_tokens = entry.get("gt_tokens")
                cached_question = entry.get("question")
                cached_sample_key = entry.get("sample_key")
                cached_source_url = entry.get("source_url")
                cached_image_token_counts_by_visual = entry.get("image_token_counts_by_visual")
                cached_image_token_block_counts_by_visual = entry.get("image_token_block_counts_by_visual")
                cached_image_token_block_prefixes_by_visual = entry.get("image_token_block_prefixes_by_visual")
                cached_visual_media_types = entry.get("visual_media_types")

                # Renumber segment_id to 0
                coords_for_vis = cached_coords.clone()
                coords_for_vis[:, 0] = 0

                # Reconstruct display images from raw patches.
                pil_images = []
                try:
                    pil_images = _reconstruct_pil_images_from_sparse_patches(
                        feats=cached_feats,
                        coords=coords_for_vis,
                        patch_size=(Pt, Ph, Pw),
                    )
                except Exception as img_e:
                    import traceback

                    logging.warning(f"[Vis] Image reconstruction failed: {img_e}\n{traceback.format_exc()}")

                # Reuse the training task's temporal window while replaying VQA
                # so every video frame remains an independent encoder segment.
                x = SparseTensor(feats=cached_feats.to(dtype=model_compute_dtype(model)), coords=coords_for_vis)
                override_temporal_batch_sizes = getattr(
                    model,
                    "_override_network_temporal_batch_sizes_for_task",
                    None,
                )
                temporal_batch_size_context = (
                    override_temporal_batch_sizes(str(cached_runtime_task_type), iteration=iteration)
                    if cache_key == "vqa"
                    and cached_runtime_task_type is not None
                    and callable(override_temporal_batch_sizes)
                    else nullcontext()
                )
                with torch.no_grad(), model_compute_autocast(model), temporal_batch_size_context:
                    _, _, x_no_proj = network.encode(x, normalize=False, compute_image_feat=False)

                # Switch text decoder to eval mode for generation.
                # Qwen3's GradientCheckpointingLayer disables KV caching when
                # self.training=True and gradient_checkpointing=True, forcing
                # full recomputation each step.  Eval mode avoids this path and
                # allows normal cached autoregressive generation.
                was_training = text_decoder.training
                text_decoder.eval()
                try:
                    is_vqa = cache_key == "vqa"
                    question_text = ""
                    with model_compute_autocast(model):
                        if is_vqa and cached_question is not None:
                            if isinstance(cached_question, str):
                                question_text = cached_question
                            else:
                                question_tokenizer = text_decoder._ensure_caption_tokenizer()
                                question_text = question_tokenizer.decode(cached_question, skip_special_tokens=True)
                            if question_text:
                                prompt_layout_kwargs: dict[str, object] = {}
                                if (
                                    cached_image_token_block_counts_by_visual is not None
                                    and cached_image_token_block_prefixes_by_visual is not None
                                ):
                                    prompt_layout_kwargs = {
                                        "image_token_block_counts_by_visual": (
                                            cached_image_token_block_counts_by_visual
                                        ),
                                        "image_token_block_prefixes_by_visual": (
                                            cached_image_token_block_prefixes_by_visual
                                        ),
                                    }
                                if cached_visual_media_types is not None:
                                    prompt_layout_kwargs["visual_media_types"] = cached_visual_media_types
                                generated = text_decoder.generate_answer(
                                    image_feats_tensor=x_no_proj.feats,
                                    image_coords=x_no_proj.coords,
                                    question=question_text,
                                    max_new_tokens=512,
                                    image_token_counts_by_visual=cached_image_token_counts_by_visual,
                                    system_prompt=self.system_prompt,
                                    **prompt_layout_kwargs,
                                )
                            else:
                                generated = text_decoder.generate_caption(
                                    image_feats_tensor=x_no_proj.feats,
                                    image_coords=x_no_proj.coords,
                                    max_new_tokens=512,
                                )
                        else:
                            generated = text_decoder.generate_caption(
                                image_feats_tensor=x_no_proj.feats,
                                image_coords=x_no_proj.coords,
                                max_new_tokens=512,
                            )
                finally:
                    text_decoder.train(was_training)

                # Decode ground truth
                gt_text = ""
                if cached_gt_tokens is not None:
                    tokenizer = getattr(text_decoder, "_caption_tokenizer", None)
                    if tokenizer is not None:
                        valid_tokens = cached_gt_tokens[cached_gt_tokens != -100]
                        gt_text = tokenizer.decode(valid_tokens, skip_special_tokens=True)

                # Build HTML
                import base64
                import html as html_lib
                import io

                img_b64 = ""
                visual_header = "Input Image"
                if pil_images:
                    try:
                        visual_text = "\n".join(
                            text for text in (question_text, generated, gt_text) if isinstance(text, str) and text
                        )
                        is_sequence_contact_sheet = len(pil_images) > 1
                        is_frame_contact_sheet = _is_frame_contact_sheet(
                            image_count=len(pil_images),
                            visual_text=visual_text,
                            image_token_counts_by_visual=cached_image_token_counts_by_visual,
                        )
                        if is_frame_contact_sheet:
                            visual_header = "Input Frames"
                            label_prefix = "Frame"
                            label_start_index = 0
                        elif is_sequence_contact_sheet:
                            visual_header = "Input Images"
                            label_prefix = "Picture"
                            label_start_index = 1
                        else:
                            visual_header = "Input Image"
                            label_prefix = "Picture"
                            label_start_index = 1
                        if is_vqa:
                            question_visual_indices = _resolve_visual_reference_indices(
                                question_text,
                                len(pil_images),
                            )
                            if question_text:
                                pil_images = _draw_grounding_geometry_on_pil_images(
                                    pil_images,
                                    question_text,
                                    color=(255, 165, 0),
                                )
                            if gt_text:
                                pil_images = _draw_grounding_geometry_on_pil_images(
                                    pil_images,
                                    gt_text,
                                    color=(255, 0, 0),
                                    fallback_visual_indices=question_visual_indices,
                                )
                            if generated:
                                pil_images = _draw_grounding_geometry_on_pil_images(
                                    pil_images,
                                    generated,
                                    color=(0, 128, 255),
                                    inset_pixels=3,
                                    fallback_visual_indices=question_visual_indices,
                                )
                        if is_vqa and gt_text:
                            pil_images = _draw_trajectory_geometry_on_pil_images(
                                pil_images,
                                gt_text,
                                color=(255, 0, 0),
                            )
                        if is_vqa and generated:
                            pil_images = _draw_trajectory_geometry_on_pil_images(
                                pil_images,
                                generated,
                                color=(0, 128, 255),
                            )
                        pil_img = _build_image_contact_sheet(
                            pil_images,
                            label_prefix=label_prefix,
                            max_columns=4 if is_frame_contact_sheet else None,
                            start_index=label_start_index,
                        )
                        if pil_img is None:
                            raise ValueError("No image could be reconstructed for visualization.")
                        buf = io.BytesIO()
                        pil_img.save(buf, format="PNG")
                        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                    except Exception:
                        pass

                img_cell = (
                    f'<img src="data:image/png;base64,{img_b64}" style="max-width:100%;height:auto;"/>'
                    if img_b64
                    else "<em>image unavailable</em>"
                )
                metadata_lines = []
                if cached_sample_key:
                    metadata_lines.append(f"<strong>key:</strong> {html_lib.escape(str(cached_sample_key))}")
                if cached_source_url:
                    metadata_lines.append(f"<strong>source:</strong> {html_lib.escape(str(cached_source_url))}")
                if metadata_lines:
                    img_cell += (
                        '<div style="font-size:11px;margin-top:6px;color:#555;word-break:break-all;">'
                        + "<br/>".join(metadata_lines)
                        + "</div>"
                    )
                if is_vqa and (
                    (question_text and _has_grounding_geometry(question_text))
                    or (gt_text and _has_grounding_geometry(gt_text))
                    or (generated and _has_grounding_geometry(generated))
                    or (gt_text and _has_trajectory_geometry(gt_text))
                    or (generated and _has_trajectory_geometry(generated))
                ):
                    img_cell += (
                        '<div style="font-size:12px;margin-top:4px;">'
                        '<span style="color:#ffa500;">orange = input region</span>, '
                        '<span style="color:#d00;">red = GT geometry/path</span>, '
                        '<span style="color:#0080ff;">blue = generated geometry/path</span>'
                        "</div>"
                    )

                if is_vqa and question_text:
                    display_question_text = _strip_visual_placeholder_for_display(question_text)
                    q_escaped = html_lib.escape(display_question_text)
                    gen_escaped = html_lib.escape(generated)
                    gt_escaped = html_lib.escape(gt_text)
                    vis_html = f"""<table style="width:100%;border-collapse:collapse;table-layout:fixed;">
<tr style="background:#f0f0f0;">
<th style="width:25%;padding:8px;border:1px solid #ddd;">{visual_header}</th>
<th style="width:20%;padding:8px;border:1px solid #ddd;">Question</th>
<th style="width:27.5%;padding:8px;border:1px solid #ddd;">Generated Answer</th>
<th style="width:27.5%;padding:8px;border:1px solid #ddd;">Ground Truth Answer</th>
</tr><tr>
<td style="padding:8px;border:1px solid #ddd;vertical-align:top;">{img_cell}</td>
<td style="padding:8px;border:1px solid #ddd;vertical-align:top;white-space:pre-wrap;word-wrap:break-word;">{q_escaped}</td>
<td style="padding:8px;border:1px solid #ddd;vertical-align:top;white-space:pre-wrap;word-wrap:break-word;">{gen_escaped}</td>
<td style="padding:8px;border:1px solid #ddd;vertical-align:top;white-space:pre-wrap;word-wrap:break-word;">{gt_escaped}</td>
</tr></table>"""
                    wandb.log({"vis/vqa": wandb.Html(vis_html)}, step=iteration)
                else:
                    gen_escaped = html_lib.escape(generated)
                    gt_escaped = html_lib.escape(gt_text)
                    vis_html = f"""<table style="width:100%;border-collapse:collapse;table-layout:fixed;">
<tr style="background:#f0f0f0;">
<th style="width:30%;padding:8px;border:1px solid #ddd;">{visual_header}</th>
<th style="width:35%;padding:8px;border:1px solid #ddd;">Generated Caption</th>
<th style="width:35%;padding:8px;border:1px solid #ddd;">Ground Truth Caption</th>
</tr><tr>
<td style="padding:8px;border:1px solid #ddd;vertical-align:top;">{img_cell}</td>
<td style="padding:8px;border:1px solid #ddd;vertical-align:top;white-space:pre-wrap;word-wrap:break-word;">{gen_escaped}</td>
<td style="padding:8px;border:1px solid #ddd;vertical-align:top;white-space:pre-wrap;word-wrap:break-word;">{gt_escaped}</td>
</tr></table>"""
                    wandb.log({"vis/caption": wandb.Html(vis_html)}, step=iteration)

            except Exception as e:
                import traceback

                logging.warning(f"[Vis] {cache_key} failed at iter {iteration}: {e}\n{traceback.format_exc()}")

        # Clear all caches after visualization
        self._cache = {}


__all__ = ["CaptionVisualizationCallback", "SampleVisualizationCallback"]

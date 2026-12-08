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

"""Sparse tensor preprocessors for image and video data.

Provides factory functions that return callable preprocessors for converting
images and videos to sparse tensor format (feats, coords).

Compatible with LazyCall configuration.
"""

import html
import io
import json
import math
import os
import random
import string
from typing import Any, Callable

import ftfy
import numpy as np
import regex as re
import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import ListConfig
from PIL import Image

from cosmos_framework.data.decoders.torchcodec_video import decode_frames_nhwc_uint8, probe_video
from cosmos_framework.data.tokenizer.visual.error_handlers import (
    skip_known_corrupt_image_payload_errors,
)
from cosmos_framework.data.tokenizer.visual.media_budget import (
    PREDECODED_VIDEO_LAYOUT_KEY,
    canonicalize_predecoded_video_layout,
)
from cosmos_framework.data.tokenizer.visual.vlm_prompt_format import densevl_add_vision_id_text
from cosmos_framework.runtime.io.tokenizer_hf import (
    load_auto_tokenizer_from_cache,
    prepare_nemotron_tokenizer_snapshot,
)

VALID_DOWNSAMPLE_STRATEGIES = {"single_pass", "multi_stage"}
VIDEO_PLACEHOLDER = "<video>"
TOKENIZER_PRESAMPLED_VIDEO_KEY = "_tokenizer_presampled_video"
TOKENIZER_VIDEO_MAX_POOLED_TOKENS_KEY = "_tokenizer_video_max_pooled_tokens"
TOKENIZER_VQA_VISUALS_KEY = "_tokenizer_vqa_visuals"
IMAGE_VQA_DEFAULT_PATCH_SIZE = (1, 16, 16)
MAX_FULL_FRAME_ASPECT_RATIO = 200.0
_TOKENIZER_EXACT_REPLAY_METADATA_KEYS = (
    "sample_rank",
    "sample_worker_id",
    "sample_epoch",
    "sample_index",
    "sample_resume_anchor_epoch",
    "sample_resume_anchor_index",
    "sample_resume_anchor_sample_offset",
    "sample_stream_name",
    "sample_topology_fingerprint",
)
SparseProcessFn = Callable[[dict[str, Any]], dict[str, Any] | None]


def _resize_spatial_tensor(
    image: torch.Tensor,
    target_size: tuple[int, int],
    downsample_strategy: str,
) -> torch.Tensor:
    """Resize ``(T, C, H, W)`` tensors with optional multi-stage downsampling."""
    target_height, target_width = target_size
    current_height, current_width = image.shape[-2:]

    if current_height == target_height and current_width == target_width:
        return image

    if downsample_strategy not in VALID_DOWNSAMPLE_STRATEGIES:
        raise ValueError(
            f"Unsupported downsample_strategy `{downsample_strategy}`. "
            f"Expected one of {sorted(VALID_DOWNSAMPLE_STRATEGIES)}."
        )

    is_downsampling = target_height < current_height or target_width < current_width
    if downsample_strategy == "single_pass" or not is_downsampling:
        return F.interpolate(
            image.float(),
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

    while image.shape[-2] >= 2 * target_height and image.shape[-1] >= 2 * target_width:
        next_height = image.shape[-2] // 2
        next_width = image.shape[-1] // 2
        image = F.interpolate(
            image.float(),
            size=(next_height, next_width),
            mode="area",
        )

    return F.interpolate(
        image.float(),
        size=(target_height, target_width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )


def _round_full_frame_resize_dimensions(
    height: int,
    width: int,
    *,
    size_factor: int,
    min_pixels: int | None,
    max_pixels: int | None,
) -> tuple[int, int]:
    """Round a full-frame resize to the token grid without introducing a crop or pad."""
    if size_factor <= 0:
        raise ValueError(f"size_factor must be positive, got {size_factor}.")
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got height={height}, width={width}.")
    if min_pixels is not None and max_pixels is not None and max_pixels < min_pixels:
        raise ValueError(f"max_pixels ({max_pixels}) must be greater than or equal to min_pixels ({min_pixels}).")
    aspect_ratio = max(height, width) / min(height, width)
    if aspect_ratio > MAX_FULL_FRAME_ASPECT_RATIO:
        raise ValueError(
            f"Absolute aspect ratio must be at most {MAX_FULL_FRAME_ASPECT_RATIO:g}, got {aspect_ratio:g}."
        )
    if max_pixels is not None and max_pixels < size_factor**2:
        raise ValueError(
            f"max_pixels ({max_pixels}) cannot fit the minimum aligned grid of "
            f"{size_factor}x{size_factor}={size_factor**2} pixels."
        )

    rounded_height = max(size_factor, int(round(height / size_factor) * size_factor))
    rounded_width = max(size_factor, int(round(width / size_factor) * size_factor))
    rounded_pixels = rounded_height * rounded_width

    if max_pixels is not None and rounded_pixels > max_pixels:
        scale = float(np.sqrt((height * width) / max_pixels))
        rounded_height = max(size_factor, int(np.floor(height / scale / size_factor) * size_factor))
        rounded_width = max(size_factor, int(np.floor(width / scale / size_factor) * size_factor))
        rounded_pixels = rounded_height * rounded_width
    if min_pixels is not None and rounded_pixels < min_pixels:
        scale = float(np.sqrt(min_pixels / (height * width)))
        rounded_height = max(size_factor, int(np.ceil(height * scale / size_factor) * size_factor))
        rounded_width = max(size_factor, int(np.ceil(width * scale / size_factor) * size_factor))

    if max_pixels is not None and rounded_height * rounded_width > max_pixels:
        raise ValueError(f"Aligned full-frame resize {rounded_height}x{rounded_width} exceeds max_pixels={max_pixels}.")
    if min_pixels is not None and rounded_height * rounded_width < min_pixels:
        raise ValueError(
            f"Aligned full-frame resize {rounded_height}x{rounded_width} is below min_pixels={min_pixels}."
        )
    return rounded_height, rounded_width


def calculate_pooled_patch_count(coords: torch.Tensor, pool_size: int) -> int:
    """Calculate the exact number of patches after spatial pooling/merging.

    This function mirrors the pooling logic in SpatialPatchMerger to ensure
    the preprocessor and the model agree on the patch count.

    Args:
        coords: Patch coordinates tensor of shape [N, 4] with format (T, H, W, Z)
        pool_size: Spatial pooling/merge size (e.g., 2 for 2x2 pooling)

    Returns:
        Number of patches after spatial pooling/merging
    """
    if pool_size <= 1:
        return coords.shape[0]

    if coords.shape[0] == 0:
        return 0

    # Coords format: T, H, W, Z - pool over H and W, segmented by T
    t_col = 0
    h_col = 1
    w_col = 2

    coords_long = coords.long()
    t_coords = coords_long[:, t_col]
    h_coords = coords_long[:, h_col]
    w_coords = coords_long[:, w_col]

    # Process each T segment separately
    unique_t = t_coords.unique(sorted=True)
    total_pooled = 0

    for t_val in unique_t:
        seg_mask = t_coords == t_val
        seg_h = h_coords[seg_mask]
        seg_w = w_coords[seg_mask]

        # Compute pooled coordinates
        pooled_h = seg_h // pool_size
        pooled_w = seg_w // pool_size

        # Create unique keys for each pooled position
        max_w = (seg_w.max().item() // pool_size) + 1
        pool_keys = pooled_h * max_w + pooled_w

        # Count unique keys for this segment
        num_pooled = pool_keys.unique().shape[0]
        total_pooled += num_pooled

    return total_pooled


def _extract_text_from_chat_content(content: Any) -> str:
    """Extract text from chat content across common string/list/dict schemas."""
    if content is None:
        return ""
    if isinstance(content, bytes):
        try:
            return content.decode("utf-8")
        except Exception:
            return ""
    if isinstance(content, str):
        return content.replace(VIDEO_PLACEHOLDER, "<image>")
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                item_type = str(item.get("type", "")).lower()
                if item_type in {"image", "image_url", "input_image", "video", "input_video"}:
                    continue
                if "text" in item:
                    text_parts.append(_extract_text_from_chat_content(item.get("text")))
                elif "value" in item:
                    text_parts.append(_extract_text_from_chat_content(item.get("value")))
                elif "content" in item:
                    text_parts.append(_extract_text_from_chat_content(item.get("content")))
            else:
                text_parts.append(_extract_text_from_chat_content(item))
        return " ".join([p.strip() for p in text_parts if p and p.strip()])
    if isinstance(content, dict):
        if "text" in content:
            return _extract_text_from_chat_content(content.get("text"))
        if "value" in content:
            return _extract_text_from_chat_content(content.get("value"))
        if "content" in content:
            return _extract_text_from_chat_content(content.get("content"))
    return str(content)


def _chat_content_image_reference_count(content: Any, image_placeholder: str = "<image>") -> int:
    """Count literal and structured visual references across common chat schemas."""
    if content is None:
        return 0
    if isinstance(content, bytes):
        try:
            content = content.decode("utf-8")
        except Exception:
            return 0
    if isinstance(content, str):
        return content.count(image_placeholder) + content.count(VIDEO_PLACEHOLDER)
    if isinstance(content, list):
        return sum(_chat_content_image_reference_count(item, image_placeholder=image_placeholder) for item in content)
    if isinstance(content, dict):
        item_type = str(content.get("type", "")).lower()
        if item_type in {"image", "image_url", "input_image", "video", "input_video"}:
            return 1
        reference_count = int("image" in content or "image_url" in content)
        for key in ("content", "value", "text"):
            if key in content and content.get(key) is not None:
                reference_count += _chat_content_image_reference_count(
                    content.get(key), image_placeholder=image_placeholder
                )
                break
        return reference_count
    return 0


def _get_chat_turn_role(turn: Any) -> str:
    """Extract a normalized role from a chat turn.

    Some llava_ov_sft_22m samples store both ``from``/``value`` and ``role``/``content``
    keys, but set the former pair to ``null``. Using ``dict.get(..., fallback)`` is not
    sufficient because the presence of a null key blocks the fallback.
    """
    if not isinstance(turn, dict):
        return ""

    for key in ("from", "role"):
        value = turn.get(key)
        if value is None:
            continue
        value_str = str(value).strip().lower()
        if value_str:
            return value_str
    return ""


def _get_chat_turn_content(turn: Any) -> Any:
    """Extract the first non-null content payload from a chat turn."""
    if not isinstance(turn, dict):
        return turn

    for key in ("value", "content", "text"):
        value = turn.get(key)
        if value is not None:
            return value
    return None


def _contains_chat_reasoning_content(value: Any) -> bool:
    """Return whether a nested chat payload still carries raw reasoning_content."""
    if isinstance(value, dict):
        return "reasoning_content" in value or any(_contains_chat_reasoning_content(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_chat_reasoning_content(item) for item in value)
    return False


def _normalize_chat_conversation(
    conversation: list[Any],
    image_placeholder: str = "<image>",
) -> list[dict[str, Any]]:
    """Normalize mixed chat schemas into role/text/image-reference triples."""
    normalized_turns: list[dict[str, Any]] = []
    for turn in conversation:
        role = _get_chat_turn_role(turn)
        if not role:
            continue

        content = _get_chat_turn_content(turn)
        text = _extract_text_from_chat_content(content).strip()
        image_reference_count = _chat_content_image_reference_count(content, image_placeholder=image_placeholder)
        has_image_reference = image_reference_count > 0

        # Some multimodal list/dict schemas carry the image reference structurally
        # rather than as a literal "<image>" token. Prepend a placeholder so we can
        # preserve the image location in the serialized chat prompt.
        literal_reference_count = text.count(image_placeholder)
        missing_placeholder_count = image_reference_count - literal_reference_count
        if missing_placeholder_count > 0 and role in {"human", "user"}:
            structured_placeholders = "\n".join(image_placeholder for _ in range(missing_placeholder_count))
            text = f"{structured_placeholders}\n{text}".strip() if text else structured_placeholders

        normalized_turns.append(
            {
                "role": role,
                "text": text,
                "has_image_reference": has_image_reference,
                "image_reference_count": image_reference_count,
            }
        )
    return normalized_turns


def _truncate_historical_nemotron_thinking(text: str) -> str:
    """Match Dense VL history truncation by dropping prior closed thinking spans."""
    if "<think>" not in text or "</think>" not in text:
        return text
    return ("<think></think>" + text.split("</think>")[-1]).strip()


def _get_vqa_image_payloads(data: dict[str, Any], image_key: str, images_key: str) -> list[Any]:
    """Return one or more raw image payloads from a VQA row."""
    if images_key in data and data[images_key] is not None:
        raw_images = data[images_key]
        if isinstance(raw_images, (list, tuple)):
            return list(raw_images)
        return [raw_images]

    if image_key in data and data[image_key] is not None:
        return [data[image_key]]

    return []


def _get_vqa_video_payloads(data: dict[str, Any], video_key: str, videos_key: str) -> list[Any]:
    """Return one or more raw video payloads from a VQA row."""
    if videos_key in data and data[videos_key] is not None:
        raw_videos = data[videos_key]
        if isinstance(raw_videos, (list, tuple)):
            return list(raw_videos)
        return [raw_videos]

    if video_key in data and data[video_key] is not None:
        return [data[video_key]]

    return []


def _normalize_vqa_visual_item(item: Any) -> dict[str, Any] | None:
    """Normalize one typed visual item from the VLM adapter."""
    if not isinstance(item, dict):
        return None
    media_type = str(item.get("type", "")).lower()
    if media_type not in {"image", "video"}:
        return None
    if "payload" in item:
        payload = item["payload"]
    elif media_type in item:
        payload = item[media_type]
    else:
        return None
    return {"type": media_type, "payload": payload}


def _get_vqa_typed_visuals(
    data: dict[str, Any],
    *,
    image_key: str,
    images_key: str,
    video_key: str,
    videos_key: str,
    visuals_key: str,
) -> list[dict[str, Any]] | None:
    """Return ordered typed VQA visuals, or ``None`` when the visual schema is unsupported."""
    if visuals_key in data and data[visuals_key] is not None:
        raw_visuals = data[visuals_key]
        if not isinstance(raw_visuals, (list, tuple)):
            return None
        typed_visuals: list[dict[str, Any]] = []
        for raw_visual in raw_visuals:
            typed_visual = _normalize_vqa_visual_item(raw_visual)
            if typed_visual is None:
                return None
            typed_visuals.append(typed_visual)
        return typed_visuals

    image_payloads = _get_vqa_image_payloads(data, image_key=image_key, images_key=images_key)
    video_payloads = _get_vqa_video_payloads(data, video_key=video_key, videos_key=videos_key)
    if image_payloads and video_payloads:
        return None
    if image_payloads:
        return [{"type": "image", "payload": image_payload} for image_payload in image_payloads]
    if video_payloads:
        return [{"type": "video", "payload": video_payload} for video_payload in video_payloads]
    return []


def _decode_image_payload_to_tensor(
    raw: Any,
    *,
    sample_url: str = "<unknown_url>",
    sample_key: str = "<unknown_key>",
    sample_field: str = "<unknown_field>",
) -> torch.Tensor | None:
    """Decode a PIL/bytes image payload to an RGB uint8 tensor."""
    try:
        if isinstance(raw, Image.Image):
            img = raw
        else:
            img = Image.open(io.BytesIO(raw))
        if img.mode == "P" and "transparency" in img.info:
            img = img.convert("RGBA").convert("RGB")
        else:
            img = img.convert("RGB")
        image = torch.from_numpy(np.array(img))  # [H,W,3]
    except (OSError, ValueError) as exn:
        skip_known_corrupt_image_payload_errors(
            exn,
            sample_url=sample_url,
            sample_key=sample_key,
            sample_field=sample_field,
        )
        return None
    return image  # [H,W,3]


def _sample_vqa_video_frame_indices(
    total_frames: int,
    *,
    num_frames: int,
    random_frame: list[int] | None,
    random_stride: list[int] | None,
    min_stride: int,
    is_training: bool,
) -> list[int]:
    """Sample video frame indices for VQA video rows."""
    if total_frames <= 0:
        return []

    if random_frame is not None and is_training:
        eligible_frames = [frame_count for frame_count in random_frame if frame_count <= total_frames]
        target_frames = random.choice(eligible_frames) if eligible_frames else min(num_frames, total_frames)
    else:
        target_frames = min(num_frames, total_frames)

    if target_frames <= 0:
        return []

    if random_stride is not None and is_training:
        stride = random.choice(random_stride)
        stride = max(stride, min_stride) if min_stride > 0 else stride
        span_needed = (target_frames - 1) * stride + 1
        if span_needed <= total_frames:
            start_idx = random.randint(0, total_frames - span_needed)
            return list(range(start_idx, start_idx + span_needed, stride))

    return np.linspace(0, total_frames - 1, target_frames, dtype=int).tolist()


def _normalize_video_tensor_layout(
    video: torch.Tensor,  # common rank-4 video layout
    *,
    layout: str | None = None,
) -> torch.Tensor | None:  # returns [T,H,W,3] or None
    """Convert an explicitly or unambiguously laid-out video to ``[T,H,W,3]``."""
    try:
        return canonicalize_predecoded_video_layout(video, layout=layout)  # [T,H,W,3]
    except (TypeError, ValueError):
        return None


def _frames_to_video_tensor(frames: list[Any] | tuple[Any, ...]) -> torch.Tensor | None:
    """Convert a sequence of frame payloads to ``[T,H,W,3]``."""
    if not frames:
        return None

    frame_tensors: list[torch.Tensor] = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            frame_tensor = torch.from_numpy(np.array(frame.convert("RGB")))  # [H,W,3]
        elif isinstance(frame, torch.Tensor):
            frame_tensor = frame  # [H,W,C] or [C,H,W]
            if (
                frame_tensor.ndim == 3
                and frame_tensor.shape[0] in {1, 3, 4}
                and frame_tensor.shape[-1] not in {1, 3, 4}
            ):
                frame_tensor = frame_tensor[:3].permute(1, 2, 0)  # [H,W,C]
            if frame_tensor.ndim == 3 and frame_tensor.shape[-1] == 4:
                frame_tensor = frame_tensor[..., :3]  # [H,W,3]
            if frame_tensor.ndim == 3 and frame_tensor.shape[-1] == 1:
                frame_tensor = frame_tensor.repeat(1, 1, 3)  # [H,W,3]
        else:
            frame_array = np.asarray(frame)
            frame_tensor = torch.from_numpy(frame_array)  # [H,W,C] or [C,H,W]
            if (
                frame_tensor.ndim == 3
                and frame_tensor.shape[0] in {1, 3, 4}
                and frame_tensor.shape[-1] not in {1, 3, 4}
            ):
                frame_tensor = frame_tensor[:3].permute(1, 2, 0)  # [H,W,C]
            if frame_tensor.ndim == 3 and frame_tensor.shape[-1] == 4:
                frame_tensor = frame_tensor[..., :3]  # [H,W,3]
            if frame_tensor.ndim == 3 and frame_tensor.shape[-1] == 1:
                frame_tensor = frame_tensor.repeat(1, 1, 3)  # [H,W,3]

        if frame_tensor.ndim != 3 or frame_tensor.shape[-1] != 3:
            return None
        frame_tensors.append(frame_tensor)

    try:
        return torch.stack(frame_tensors, dim=0).contiguous()  # [T,H,W,3]
    except RuntimeError:
        return None


def _decode_video_bytes_to_tensor_with_indices(
    raw: bytes,
    *,
    num_frames: int,
    random_frame: list[int] | None,
    random_stride: list[int] | None,
    min_stride: int,
    is_training: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Decode video bytes and return sampled frames with their source indices."""
    try:
        metadata = probe_video(raw, num_threads=4)
        total_frames = metadata.num_frames
        frame_indices = _sample_vqa_video_frame_indices(
            total_frames,
            num_frames=num_frames,
            random_frame=random_frame,
            random_stride=random_stride,
            min_stride=min_stride,
            is_training=is_training,
        )
        if not frame_indices:
            return None
        video_frames, _ = decode_frames_nhwc_uint8(raw, frame_indices, num_threads=4)  # [T,H,W,3]
        video = torch.from_numpy(video_frames)  # [T,H,W,3]
        source_frame_indices = torch.as_tensor(frame_indices, dtype=torch.long)  # [T]
        return video, source_frame_indices
    except Exception:
        return None


def _decode_video_bytes_to_tensor(
    raw: bytes,
    *,
    num_frames: int,
    random_frame: list[int] | None,
    random_stride: list[int] | None,
    min_stride: int,
    is_training: bool,
) -> torch.Tensor | None:
    """Decode video bytes to a sampled ``[T,H,W,3]`` tensor."""
    decoded = _decode_video_bytes_to_tensor_with_indices(
        raw,
        num_frames=num_frames,
        random_frame=random_frame,
        random_stride=random_stride,
        min_stride=min_stride,
        is_training=is_training,
    )
    if decoded is None:
        return None
    video, _ = decoded  # [T,H,W,3], [T]
    return video


def _decode_video_payload_to_tensor_with_indices(
    raw: Any,
    *,
    num_frames: int,
    random_frame: list[int] | None,
    random_stride: list[int] | None,
    min_stride: int,
    is_training: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Decode a VQA video payload and preserve sampled source-frame indices."""
    is_presampled = False
    video_layout: str | None = None
    if isinstance(raw, dict):
        is_presampled = bool(raw.get(TOKENIZER_PRESAMPLED_VIDEO_KEY, False))
        raw_video_layout = raw.get(PREDECODED_VIDEO_LAYOUT_KEY)
        if raw_video_layout is not None:
            if not isinstance(raw_video_layout, str):
                return None
            video_layout = raw_video_layout
        if "videos" in raw:
            raw = raw["videos"]
        elif "video" in raw:
            raw = raw["video"]
        elif "media" in raw:
            raw = raw["media"]
        else:
            return None

    if isinstance(raw, (bytes, bytearray, memoryview)):
        return _decode_video_bytes_to_tensor_with_indices(
            bytes(raw),
            num_frames=num_frames,
            random_frame=random_frame,
            random_stride=random_stride,
            min_stride=min_stride,
            is_training=is_training,
        )

    if isinstance(raw, (list, tuple)):
        video = _frames_to_video_tensor(raw)  # [T,H,W,3] or None
    elif isinstance(raw, np.ndarray):
        video = _normalize_video_tensor_layout(
            torch.from_numpy(raw),
            layout=video_layout,
        )  # [T,H,W,3] or None
    elif isinstance(raw, torch.Tensor):
        video = _normalize_video_tensor_layout(raw, layout=video_layout)  # [T,H,W,3] or None
    else:
        return None

    if video is None:
        return None
    if video.numel() == 0:
        return None
    if is_presampled:
        if video.dtype.is_floating_point and float(video.max().item()) <= 1.0:
            video = video * 255.0  # [T,H,W,3]
        source_frame_indices = torch.arange(
            int(video.shape[0]),
            dtype=torch.long,
            device=video.device,
        )  # [T]
        return video, source_frame_indices
    frame_indices = _sample_vqa_video_frame_indices(
        int(video.shape[0]),
        num_frames=num_frames,
        random_frame=random_frame,
        random_stride=random_stride,
        min_stride=min_stride,
        is_training=is_training,
    )
    if not frame_indices:
        return None
    source_frame_indices = torch.as_tensor(frame_indices, dtype=torch.long, device=video.device)  # [T_sample]
    video = video.index_select(0, source_frame_indices)  # [T_sample,H,W,3]
    if video.dtype.is_floating_point and float(video.max().item()) <= 1.0:
        video = video * 255.0  # [T,H,W,3]
    return video, source_frame_indices


def _decode_video_payload_to_tensor(
    raw: Any,
    *,
    num_frames: int,
    random_frame: list[int] | None,
    random_stride: list[int] | None,
    min_stride: int,
    is_training: bool,
) -> torch.Tensor | None:
    """Decode a VQA video payload to an RGB video tensor."""
    decoded = _decode_video_payload_to_tensor_with_indices(
        raw,
        num_frames=num_frames,
        random_frame=random_frame,
        random_stride=random_stride,
        min_stride=min_stride,
        is_training=is_training,
    )
    if decoded is None:
        return None
    video, _ = decoded  # [T,H,W,3], [T]
    return video


class TextTokenizer:
    """Text tokenizer wrapper for multimodal preprocessing.

    Wraps HuggingFace tokenizers with vision-specific special tokens.
    Named TextTokenizer to distinguish from image/video tokenizers.
    """

    VOCAB_FILES = {
        # Use the same model as sparse_autoencoder.py pretrained_model_name
        # to ensure tokenizer vocabulary matches text encoder
        "siglip2": "google/siglip2-so400m-patch16-naflex",
        "qwen3": "Qwen/Qwen3-0.6B",
        "nemotron_2b": "",
    }

    def __init__(
        self,
        tokenizer_name: str,
        context_length: int | None = 64,
        image_placeholder: str = "<image>",
        use_distinct_media_tokens: bool = False,
        revision: str | None = None,
        tokenizer_snapshot_path: str | None = None,
    ) -> None:
        from transformers import AutoTokenizer

        self.tokenizer_name = tokenizer_name
        self.revision = revision
        cache_dir = os.environ.get("HF_HOME")
        if tokenizer_name not in self.VOCAB_FILES:
            raise ValueError(f"Unsupported text tokenizer: {tokenizer_name}")
        model_name = self.VOCAB_FILES[tokenizer_name]
        if tokenizer_snapshot_path is not None:
            if tokenizer_name != "siglip2":
                raise ValueError("A private tokenizer snapshot is supported only for pinned SigLIP2 evaluation.")
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_snapshot_path,
                local_files_only=True,
            )
        elif tokenizer_name == "nemotron_2b":
            patched_snapshot = prepare_nemotron_tokenizer_snapshot(
                model_name,
                cache_dir,
                use_distinct_media_tokens=use_distinct_media_tokens,
                revision=revision,
            )
            if patched_snapshot is not None:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    patched_snapshot,
                    local_files_only=True,
                    trust_remote_code=True,
                )
            else:
                self.tokenizer = load_auto_tokenizer_from_cache(
                    model_name,
                    cache_dir,
                    revision=revision,
                    trust_remote_code=True,
                )
        else:
            self.tokenizer = load_auto_tokenizer_from_cache(model_name, cache_dir, revision=revision)

        # Add special tokens for vision/multimodal support.
        # These match the Qwen3/Qwen3-VL convention exactly:
        #   <|vision_start|> (151652) - delimiter before image tokens
        #   <|image_pad|>    (151655) - placeholder replaced with image features
        #   <|vision_end|>   (151653) - delimiter after image tokens
        # All already exist in Qwen3's vocabulary; add_special_tokens is a no-op for existing tokens.
        vision_placeholder_tokens = (
            ["<|image_pad|>", "<|video_pad|>"] if use_distinct_media_tokens else ["<|image_pad|>"]
        )
        special_tokens_dict = {
            "additional_special_tokens": [
                image_placeholder,
                "<|vision_start|>",
                *vision_placeholder_tokens,
                "<|vision_end|>",
            ]
        }
        self.tokenizer.add_special_tokens(special_tokens_dict)

        if tokenizer_name == "nemotron_2b" and use_distinct_media_tokens:
            expected_token_ids = {
                "<|video_pad|>": 18,
                "<|image_pad|>": 19,
                "<|vision_start|>": 20,
                "<|vision_end|>": 21,
            }
            actual_token_ids = {token: int(self.tokenizer.convert_tokens_to_ids(token)) for token in expected_token_ids}
            if actual_token_ids != expected_token_ids:
                raise ValueError(
                    f"Edge-compatible Nemotron vision tokens must use IDs {expected_token_ids}, got {actual_token_ids}."
                )

        # Configure tokenizer based on type
        if "siglip2" in tokenizer_name or "gemma3" in tokenizer_name:
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.bos_token_id = None
        elif "nemotron" in tokenizer_name:
            self.pad_token_id = 0
            self.eos_token_id = self.tokenizer.eos_token_id
            self.bos_token_id = self.tokenizer.bos_token_id
        elif "qwen3" in tokenizer_name:
            self.pad_token_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.pad_token)
            self.bos_token_id = None
            self.eos_token_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.eos_token)
        else:
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.bos_token_id = None

        self.tokenizer.padding_side = "right"
        self.context_length = context_length

    def save_pretrained(self, dest: str | os.PathLike[str]) -> None:
        """Save tokenizer to directory."""
        self.tokenizer.save_pretrained(dest)

    def __call__(
        self,
        texts: str | list[str],
        context_length: int | None = None,
        padding: bool = True,
    ) -> torch.Tensor:
        """Tokenize text with cleaning and EOS token insertion.

        Args:
            texts: Single text or list of texts to tokenize
            context_length: Maximum sequence length (required if padding=True)
            padding: Whether to pad sequences to context_length

        Returns:
            Tensor of shape [batch_size, context_length] if padding=True
        """
        if isinstance(texts, str):
            texts = [texts]

        effective_context_length = context_length if context_length is not None else self.context_length
        if padding:
            assert effective_context_length, "Please set a valid context length."

        if self.tokenizer_name == "siglip2":
            texts = [canonicalize_text(basic_clean(text)) for text in texts]

        tokenizer_max_length: int | None = None
        tokenizer_truncation = False
        if padding:
            tokenizer_max_length = effective_context_length
            tokenizer_truncation = True
        elif effective_context_length is not None:
            # Reserve one position for EOS that we append below.
            tokenizer_max_length = max(int(effective_context_length) - 1, 0)
            tokenizer_truncation = tokenizer_max_length > 0

        output = self.tokenizer(
            texts,
            return_tensors="pt",
            max_length=tokenizer_max_length,
            padding="max_length" if padding else False,
            truncation=tokenizer_truncation,
            add_special_tokens=False,
        )

        input_ids = output.input_ids

        if not padding and effective_context_length is not None:
            max_text_tokens = max(int(effective_context_length) - 1, 0)
            input_ids = input_ids[:, :max_text_tokens]

        if padding:
            tokenizer_pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
            for i in range(input_ids.shape[0]):
                search_pad_token_id = self.pad_token_id
                if tokenizer_pad_token_id is not None and tokenizer_pad_token_id != self.pad_token_id:
                    search_pad_token_id = tokenizer_pad_token_id

                pad_start = (input_ids[i] == search_pad_token_id).nonzero(as_tuple=True)[0]
                if len(pad_start) > 0:
                    input_ids[i, pad_start[0]] = self.eos_token_id
                    if search_pad_token_id != self.pad_token_id and len(pad_start) > 1:
                        input_ids[i, pad_start[1:]] = self.pad_token_id
                else:
                    input_ids[i, -1] = self.eos_token_id
        else:
            eos_tokens = torch.full((input_ids.shape[0], 1), self.eos_token_id, dtype=input_ids.dtype)
            input_ids = torch.cat([input_ids, eos_tokens], dim=1)

        return input_ids


def basic_clean(text: str) -> str:
    """Clean text using ftfy and html unescaping."""
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def canonicalize_text(
    text: str,
    *,
    keep_punctuation_exact_string: str | None = None,
    trans_punctuation: dict[int, int | str | None] = str.maketrans("", "", string.punctuation),
) -> str:
    """Returns canonicalized text (lowercase and punctuation removed)."""
    text = text.replace("_", " ")
    if keep_punctuation_exact_string:
        text = keep_punctuation_exact_string.join(
            part.translate(trans_punctuation) for part in text.split(keep_punctuation_exact_string)
        )
    else:
        text = text.translate(trans_punctuation)
    text = text.lower()
    text = " ".join(text.split())
    return text.strip()


def _prepare_dense_media(
    image: torch.Tensor,  # [H,W,C] or [T,H,W,C]
    patch_size: tuple[int, int, int],
    min_resolution: tuple[int, int],
    max_resolution: tuple[int, int],
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    square_image_length: int | None = None,
    size_factor: int = 16,
    random_crop: bool = True,
    padding_type: str = "zero",
    temporal_padding_to: int = 1,
    random_resolution: bool = True,
    no_255norm: bool = False,
    downsample_strategy: str = "single_pass",
    preserve_spatial_geometry: bool = False,
) -> torch.Tensor:  # returns [T,H',W',C]
    """Apply tokenizer reconstruction preprocessing and return dense `(T, H, W, C)` media."""
    if len(image.shape) == 3:
        image = image.unsqueeze(0)

    t_frames, height, width, channels = image.shape
    patch_time, patch_height, patch_width = patch_size

    if t_frames < temporal_padding_to:
        if padding_type == "zero":
            pad = (
                torch.zeros((temporal_padding_to - t_frames, height, width, channels), dtype=image.dtype) + 127.5
            ).to(image)
            image = torch.cat([image, pad], dim=0)
        else:
            image = image.repeat(temporal_padding_to, 1, 1, 1)
        t_frames = temporal_padding_to

    t_frames = t_frames // patch_time * patch_time
    image = image[:t_frames]

    current_pixels = height * width
    target_pixels = float(current_pixels)
    resize_needed = False
    if square_image_length is None:
        use_pixel_budget = min_pixels is not None and max_pixels is not None
        if use_pixel_budget:
            if random_resolution:
                if current_pixels < min_pixels:
                    target_pixels = float(min_pixels)
                else:
                    target_pixels = float(np.random.uniform(min_pixels, min(current_pixels, max_pixels)))
            else:
                if current_pixels < min_pixels:
                    target_pixels = float(min_pixels)
                elif current_pixels > max_pixels:
                    target_pixels = float(max_pixels)
                else:
                    target_pixels = float(current_pixels)

            scale_factor = float(np.sqrt(target_pixels / current_pixels))
            resize_height = round(height * scale_factor)
            resize_width = round(width * scale_factor)
            if current_pixels < min_pixels:
                resize_height = max(int(np.ceil(resize_height / size_factor) * size_factor), size_factor)
                resize_width = max(int(np.ceil(resize_width / size_factor) * size_factor), size_factor)
            resize_needed = resize_height != height or resize_width != width
        else:
            if random_resolution:
                if height < min_resolution[0] or width < min_resolution[1]:
                    height_scale = min_resolution[0] / height
                    width_scale = min_resolution[1] / width
                    scale_factor = max(height_scale, width_scale)
                else:
                    height_scale = np.random.uniform(min_resolution[0] / height, 1.0)
                    width_scale = np.random.uniform(min_resolution[1] / width, 1.0)
                    if (
                        round(height * min(height_scale, width_scale)) > min_resolution[0]
                        and round(width * min(height_scale, width_scale)) > min_resolution[1]
                    ):
                        scale_factor = min(height_scale, width_scale)
                    else:
                        scale_factor = max(height_scale, width_scale)

                resize_height = round(height * scale_factor)
                resize_width = round(width * scale_factor)
                resize_needed = True
            else:
                if height < min_resolution[0] or width < min_resolution[1]:
                    height_scale = min_resolution[0] / height
                    width_scale = min_resolution[1] / width
                    scale_factor = max(height_scale, width_scale)
                    resize_height = round(height * scale_factor)
                    resize_width = round(width * scale_factor)
                    resize_needed = True
                elif height > max_resolution[0] or width > max_resolution[1]:
                    height_scale = max_resolution[0] / height
                    width_scale = max_resolution[1] / width
                    if (
                        round(height * min(height_scale, width_scale)) > min_resolution[0]
                        and round(width * min(height_scale, width_scale)) > min_resolution[1]
                    ):
                        scale_factor = min(height_scale, width_scale)
                    else:
                        scale_factor = max(height_scale, width_scale)
                    resize_height = round(height * scale_factor)
                    resize_width = round(width * scale_factor)
                    resize_needed = True
                else:
                    resize_height = height
                    resize_width = width
    else:
        resize_width = np.sqrt(width / height) * square_image_length
        resize_height = resize_width * height / width
        resize_height = int(resize_height // size_factor * size_factor)
        resize_width = int(resize_width // size_factor * size_factor)
        resize_needed = True

    if preserve_spatial_geometry:
        resize_height, resize_width = _round_full_frame_resize_dimensions(
            int(resize_height),
            int(resize_width),
            size_factor=size_factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        resize_needed = resize_height != height or resize_width != width

    if resize_needed:
        image = image.permute(0, 3, 1, 2)  # [T,C,H,W]
        image = _resize_spatial_tensor(
            image=image,
            target_size=(resize_height, resize_width),
            downsample_strategy=downsample_strategy,
        )  # [T,C,H',W']
        image = image.permute(0, 2, 3, 1)  # [T,H',W',C]

    target_height = resize_height
    target_width = resize_width

    if preserve_spatial_geometry:
        # Grounding coordinates are serialized in normalized full-frame space.
        # Keep the rounded resize as the final geometry instead of cropping or padding it.
        target_height = resize_height
        target_width = resize_width
    elif square_image_length is None:
        if min_pixels is None or max_pixels is None:
            target_height = min(max(target_height, min_resolution[0]), max_resolution[0])
            target_width = min(max(target_width, min_resolution[1]), max_resolution[1])
            target_height = max(target_height // size_factor * size_factor, size_factor)
            target_width = max(target_width // size_factor * size_factor, size_factor)
        elif current_pixels < min_pixels:
            target_height = max(int(np.ceil(target_height / size_factor) * size_factor), size_factor)
            target_width = max(int(np.ceil(target_width / size_factor) * size_factor), size_factor)
        else:
            target_height = max(target_height // size_factor * size_factor, size_factor)
            target_width = max(target_width // size_factor * size_factor, size_factor)
            if target_height * target_width < min_pixels:
                target_height = max(int(np.ceil(resize_height / size_factor) * size_factor), size_factor)
                target_width = max(int(np.ceil(resize_width / size_factor) * size_factor), size_factor)
    else:
        target_height = max(target_height // size_factor * size_factor, size_factor)
        target_width = max(target_width // size_factor * size_factor, size_factor)

    pad_height = max(target_height - resize_height, 0)
    pad_width = max(target_width - resize_width, 0)
    if pad_height > 0 or pad_width > 0:
        image = image.permute(0, 3, 1, 2)
        if padding_type == "repeat":
            image = F.pad(image, (0, pad_width, 0, pad_height), mode="replicate")
        else:
            image = F.pad(image, (0, pad_width, 0, pad_height), mode="constant", value=0)
        image = image.permute(0, 2, 3, 1)
        resize_height += pad_height
        resize_width += pad_width

    if resize_height > target_height or resize_width > target_width:
        height_start_max = resize_height - target_height
        width_start_max = resize_width - target_width
        if random_crop:
            height_start = torch.randint(0, height_start_max + 1, (1,)).item()
            width_start = torch.randint(0, width_start_max + 1, (1,)).item()
        else:
            height_start = height_start_max // 2
            width_start = width_start_max // 2
        image = image[:, height_start : height_start + target_height, width_start : width_start + target_width, :]

    if not no_255norm:
        image = image.float() / 127.5 - 1.0

    if image.shape[0] % patch_time != 0:
        raise AssertionError(f"Time {image.shape[0]} not divisible by patch size {patch_time}")
    if image.shape[1] % patch_height != 0:
        raise AssertionError(f"Height {image.shape[1]} not divisible by patch size {patch_height}")
    if image.shape[2] % patch_width != 0:
        raise AssertionError(f"Width {image.shape[2]} not divisible by patch size {patch_width}")

    return image


def process_image(
    image: torch.Tensor,  # [H,W,C] or [T,H,W,C]
    patch_size: tuple[int, int, int],
    min_resolution: tuple[int, int],
    max_resolution: tuple[int, int],
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    square_image_length: int | None = None,
    size_factor: int = 16,
    random_crop: bool = True,
    random_time: int = 0,
    patch_sample_ratio: float | list[float] | ListConfig = [1.0, 1.0],
    padding_type: str = "zero",
    temporal_padding_to: int = 1,
    random_resolution: bool = True,
    no_255norm: bool = False,
    downsample_strategy: str = "single_pass",
    preserve_spatial_geometry: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:  # returns feats: [N,D], coords: [N,4]
    """Convert image tensor to sparse (feats, coords) format.

    Args:
        image: Input tensor of shape (H, W, C) or (T, H, W, C)
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes
        min_resolution: Minimum (H, W) resolution
        max_resolution: Maximum (H, W) resolution
        min_pixels: Optional minimum total pixel budget for any-resolution resize
        max_pixels: Optional maximum total pixel budget for any-resolution resize
        square_image_length: Target square image length (overrides min/max if set)
        size_factor: Factor to make dimensions divisible by
        random_crop: Whether to randomly crop (vs center crop)
        random_time: Random temporal offset
        patch_sample_ratio: Ratio of patches to sample [min, max]
        padding_type: "zero" or "repeat" for temporal padding
        temporal_padding_to: Minimum temporal dimension
        random_resolution: Whether to randomly sample resolution within bounds
        no_255norm: Skip normalization from [0, 255] to [-1, 1]
        downsample_strategy: Strategy for spatial downsampling.
            "single_pass" keeps the legacy one-shot bilinear resize.
            "multi_stage" applies repeated area downsamples before a final bicubic resize.
        preserve_spatial_geometry: Whether to resize the complete frame directly
            to the divisible token grid instead of applying a crop or pad.

    Returns:
        Tuple of (feats, coords) tensors
    """
    image = _prepare_dense_media(
        image=image,
        patch_size=patch_size,
        min_resolution=min_resolution,
        max_resolution=max_resolution,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        square_image_length=square_image_length,
        size_factor=size_factor,
        random_crop=random_crop,
        padding_type=padding_type,
        temporal_padding_to=temporal_padding_to,
        random_resolution=random_resolution,
        no_255norm=no_255norm,
        downsample_strategy=downsample_strategy,
        preserve_spatial_geometry=preserve_spatial_geometry,
    )
    T, H, W, _ = image.shape
    Pt, Ph, Pw = patch_size

    assert H % Ph == 0, f"Height {H} not divisible by patch size {Ph}"
    assert W % Pw == 0, f"Width {W} not divisible by patch size {Pw}"
    assert T % Pt == 0, f"Time {T} not divisible by patch size {Pt}"

    Z = 1
    Pz = 1

    feats = rearrange(
        image,
        "(nt pt) (nh ph) (nw pw) c -> nt nh nw (pt ph pw c)",
        nt=T // Pt,
        nh=H // Ph,
        nw=W // Pw,
        pt=Pt,
        ph=Ph,
        pw=Pw,
    )
    feats = rearrange(feats, "t h w c -> (t h w) c")

    if random_time > 0:
        random_time_step = random.randint(0, random_time)
        assert T // Pt == 1
    else:
        random_time_step = 0

    coords = (
        torch.stack(
            torch.meshgrid(
                torch.arange(T // Pt) + random_time_step,
                torch.arange(H // Ph),
                torch.arange(W // Pw),
                torch.arange(Z // Pz),
                indexing="ij",
            ),
            dim=-1,
        )
        .reshape(-1, 4)
        .int()
    )

    if isinstance(patch_sample_ratio, (list, ListConfig)):
        patch_sample_ratio = list(patch_sample_ratio)
        min_ratio, max_ratio = patch_sample_ratio
        patch_sample_ratio = np.random.uniform(min_ratio, max_ratio)

    if patch_sample_ratio < 1.0:
        num_patch = int(feats.shape[0] * patch_sample_ratio)
        rand_index = np.random.permutation(feats.shape[0])[:num_patch]
        # Keep sparse coords in canonical temporal order; downstream slicing uses searchsorted.
        rand_index.sort()
        feats = feats[rand_index]  # [N,D]
        coords = coords[rand_index]  # [N,4]

    return feats, coords


def expand_frame_patch_features_for_image_encoding(
    frame_features: torch.Tensor,  # [N,Ph*Pw*C]
    temporal_patch_size: int,
    padding_type: str = "zero",
    neutral_padding_value: float = 0.0,
) -> torch.Tensor:  # [N,Pt*Ph*Pw*C]
    """Expand frame patches into checkpoint-compatible UniAE image features.

    UniAE checkpoints use a four-frame patch projection for both images and
    videos. Images occupy the first frame and use neutral padding for the
    remaining temporal slots. Applying the same layout independently to every
    sampled video frame preserves the checkpoint input shape while producing
    one temporal vision position per source frame without copying full images.

    ``frame_features`` and ``neutral_padding_value`` must already use the
    normalized model-input scale.
    """
    if frame_features.ndim != 2:
        raise ValueError(f"Frame-wise patch expansion expects [N,D], got shape {tuple(frame_features.shape)}.")
    if temporal_patch_size <= 0:
        raise ValueError(f"temporal_patch_size must be positive, got {temporal_patch_size}.")
    if padding_type not in {"zero", "repeat"}:
        raise ValueError(f"Unsupported temporal padding_type {padding_type!r}; expected 'zero' or 'repeat'.")

    expanded = frame_features[:, None].expand(-1, temporal_patch_size, -1).clone()  # [N,Pt,D]
    if padding_type == "zero":
        expanded[:, 1:] = float(neutral_padding_value)  # [N,Pt-1,D]
    return expanded.reshape(
        int(frame_features.shape[0]),
        temporal_patch_size * int(frame_features.shape[1]),
    )  # [N,Pt*D]


def subsample_framewise_sparse_video_to_token_budget(
    feats: torch.Tensor,  # [N,D]
    coords: torch.Tensor,  # [N,4]
    *,
    max_pooled_tokens: int,
    spatial_pool_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:  # returns feats: [N',D], coords: [N',4]
    """Evenly subsample complete frame grids to an exact pooled-token cap."""
    capped_feats, capped_coords, _ = subsample_framewise_sparse_video_to_token_budget_with_indices(
        feats,
        coords,
        max_pooled_tokens=max_pooled_tokens,
        spatial_pool_size=spatial_pool_size,
    )  # [N',D], [N',4], [T']
    return capped_feats, capped_coords


def subsample_framewise_sparse_video_to_token_budget_with_indices(
    feats: torch.Tensor,  # [N,D]
    coords: torch.Tensor,  # [N,4]
    *,
    max_pooled_tokens: int,
    spatial_pool_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # returns feats: [N',D], coords: [N',4], indices: [T']
    """Evenly subsample complete frame grids and retain source-frame indices."""
    if max_pooled_tokens <= 0:
        raise ValueError(f"max_pooled_tokens must be positive, got {max_pooled_tokens}.")
    if feats.ndim != 2 or coords.ndim != 2 or coords.shape[1] != 4:
        raise ValueError(
            "Frame-wise video token capping expects feats [N,D] and coords [N,4], got "
            f"feats={tuple(feats.shape)}, coords={tuple(coords.shape)}."
        )
    if feats.shape[0] != coords.shape[0]:
        raise ValueError(f"Frame-wise video feats/coords row counts differ: {feats.shape[0]} != {coords.shape[0]}.")
    if coords.shape[0] == 0:
        raise ValueError("Frame-wise video token capping requires at least one patch row.")
    if coords.is_floating_point() or coords.is_complex() or coords.dtype == torch.bool:
        raise ValueError(f"Frame-wise video token capping requires an integral coordinate dtype; got {coords.dtype}.")

    temporal_positions, frame_row_counts = torch.unique_consecutive(
        coords[:, 0],
        return_counts=True,
    )  # [T], [T]
    frame_count = int(temporal_positions.numel())
    expected_temporal_positions = torch.arange(
        frame_count,
        dtype=temporal_positions.dtype,
        device=temporal_positions.device,
    )  # [T]
    if not torch.equal(temporal_positions, expected_temporal_positions):
        raise ValueError(
            "Frame-wise video token capping requires zero-based consecutive temporal coordinates; "
            f"got {temporal_positions.tolist()}."
        )
    frame_rows = int(frame_row_counts[0].item())
    if not bool(torch.all(frame_row_counts == frame_rows).item()):
        raise ValueError(
            "Frame-wise video token capping requires identical spatial grids for every frame; "
            f"got per-frame row counts {frame_row_counts.tolist()}."
        )

    spatial_grids = coords[:, 1:].long().reshape(frame_count, frame_rows, 3)  # [T,N_frame,3]
    reference_spatial_coords = spatial_grids[0]  # [N_frame,3]
    if not torch.equal(spatial_grids, reference_spatial_coords.unsqueeze(0).expand_as(spatial_grids)):
        raise ValueError("Frame-wise video token capping requires identical ordered spatial grids for every frame.")
    if not bool(torch.all(reference_spatial_coords[:, 2] == 0).item()):
        raise ValueError("Frame-wise video token capping requires the UniAE depth coordinate invariant Z == 0.")
    if bool(torch.any(reference_spatial_coords[:, :2] < 0).item()):
        raise ValueError("Frame-wise video token capping requires nonnegative zero-based spatial coordinates.")
    spatial_origins = reference_spatial_coords[:, :2].amin(dim=0)  # [2]
    if not torch.equal(spatial_origins, torch.zeros_like(spatial_origins)):
        raise ValueError("Frame-wise video token capping requires zero-based complete spatial grid coordinates.")
    height_count = int(reference_spatial_coords[:, 0].max().item()) + 1
    width_count = int(reference_spatial_coords[:, 1].max().item()) + 1
    expected_spatial_rows = height_count * width_count
    if expected_spatial_rows != frame_rows:
        raise ValueError(
            "Frame-wise video token capping requires a bounded complete H/W grid; "
            f"coordinate extents require {expected_spatial_rows} rows but the frame has {frame_rows}."
        )
    expected_height_coords = torch.arange(
        height_count,
        dtype=reference_spatial_coords.dtype,
        device=reference_spatial_coords.device,
    ).repeat_interleave(width_count)  # [H*W]
    expected_width_coords = torch.arange(
        width_count,
        dtype=reference_spatial_coords.dtype,
        device=reference_spatial_coords.device,
    ).repeat(height_count)  # [H*W]
    expected_depth_coords = torch.zeros(
        height_count * width_count,
        dtype=reference_spatial_coords.dtype,
        device=reference_spatial_coords.device,
    )  # [H*W]
    expected_spatial_coords = torch.stack(
        [expected_height_coords, expected_width_coords, expected_depth_coords],
        dim=1,
    )  # [H*W,3]
    if not torch.equal(reference_spatial_coords, expected_spatial_coords):
        raise ValueError(
            "Frame-wise video token capping requires a zero-based complete spatial grid in canonical H/W/Z row order."
        )

    pooled_tokens_per_frame = calculate_pooled_patch_count(coords[:frame_rows], spatial_pool_size)
    if pooled_tokens_per_frame <= 0:
        raise ValueError("Frame-wise video token capping could not determine a positive per-frame token count.")
    pooled_tokens = pooled_tokens_per_frame * frame_count
    if pooled_tokens <= max_pooled_tokens:
        retained_indices = torch.arange(
            frame_count,
            dtype=torch.long,
            device=temporal_positions.device,
        )  # [T]
        return feats, coords, retained_indices

    retained_frame_count = min(frame_count, max_pooled_tokens // pooled_tokens_per_frame)
    if retained_frame_count <= 0:
        raise ValueError(
            f"One video frame requires {pooled_tokens_per_frame} pooled tokens, exceeding cap {max_pooled_tokens}."
        )

    retained_indices = (
        torch.linspace(
            0,
            frame_count - 1,
            retained_frame_count,
            device=temporal_positions.device,
        )
        .round()
        .long()
    )  # [T']
    retained_positions = temporal_positions.index_select(0, retained_indices)  # [T']
    keep_mask = torch.isin(coords[:, 0], retained_positions)  # [N]
    capped_feats = feats[keep_mask]  # [N',D]
    capped_coords = coords[keep_mask].clone()  # [N',4]
    for new_position, old_position in enumerate(retained_positions.tolist()):
        frame_mask = capped_coords[:, 0] == int(old_position)  # [N']
        capped_coords[frame_mask, 0] = new_position  # [N']
    capped_pooled_tokens = calculate_pooled_patch_count(capped_coords, spatial_pool_size)
    if capped_pooled_tokens > max_pooled_tokens:
        raise RuntimeError(
            f"Frame-wise video token capping exceeded its hard limit: {capped_pooled_tokens} > {max_pooled_tokens}."
        )
    return capped_feats, capped_coords, retained_indices


def build_signemo_framewise_video_prompt_layout(
    coords: torch.Tensor,  # [N,4]
    *,
    spatial_pool_size: int,
    sampled_fps: float,
    source_frame_indices: torch.Tensor,  # [T]
) -> tuple[list[int], list[str]]:
    """Build SigNeMo-compatible per-frame token counts and timestamp prefixes."""
    if not math.isfinite(sampled_fps) or sampled_fps <= 0:
        raise ValueError(f"Frame-wise video prompt layout requires a positive finite sampled FPS, got {sampled_fps}.")
    if coords.ndim != 2 or coords.shape[1] != 4 or coords.shape[0] == 0:
        raise ValueError(f"Frame-wise video prompt layout expects nonempty coords [N,4], got {tuple(coords.shape)}.")
    if source_frame_indices.ndim != 1:
        raise ValueError(
            "Frame-wise video prompt layout expects one-dimensional source-frame indices, "
            f"got {tuple(source_frame_indices.shape)}."
        )
    if (
        source_frame_indices.dtype == torch.bool
        or source_frame_indices.is_floating_point()
        or source_frame_indices.is_complex()
    ):
        raise ValueError(
            f"Frame-wise video prompt layout requires integral source-frame indices, got {source_frame_indices.dtype}."
        )

    temporal_positions, frame_row_counts = torch.unique_consecutive(
        coords[:, 0],
        return_counts=True,
    )  # [T], [T]
    frame_count = int(temporal_positions.numel())
    expected_temporal_positions = torch.arange(
        frame_count,
        dtype=temporal_positions.dtype,
        device=temporal_positions.device,
    )  # [T]
    if not torch.equal(temporal_positions, expected_temporal_positions):
        raise ValueError(
            "Frame-wise video prompt layout requires zero-based consecutive temporal coordinates; "
            f"got {temporal_positions.tolist()}."
        )
    if source_frame_indices.numel() != frame_count:
        raise ValueError(
            "Frame-wise video prompt layout source-index count does not match retained frame count: "
            f"{source_frame_indices.numel()} != {frame_count}."
        )
    if bool(torch.any(source_frame_indices < 0).item()):
        raise ValueError("Frame-wise video prompt layout requires nonnegative source-frame indices.")
    if source_frame_indices.numel() > 1 and not bool(
        torch.all(source_frame_indices[1:] > source_frame_indices[:-1]).item()
    ):
        raise ValueError("Frame-wise video prompt layout requires strictly increasing source-frame indices.")

    frame_timestamps = [int(source_frame_index) / sampled_fps for source_frame_index in source_frame_indices.tolist()]
    return build_signemo_framewise_video_prompt_layout_from_timestamps(
        coords,
        spatial_pool_size=spatial_pool_size,
        frame_timestamps=frame_timestamps,
    )


def build_signemo_framewise_video_prompt_layout_from_timestamps(
    coords: torch.Tensor,  # [N,4]
    *,
    spatial_pool_size: int,
    frame_timestamps: list[float],
) -> tuple[list[int], list[str]]:
    """Build per-frame token counts and SigNeMo timestamp prefixes."""
    if coords.ndim != 2 or coords.shape[1] != 4 or coords.shape[0] == 0:
        raise ValueError(f"Frame-wise video prompt layout expects nonempty coords [N,4], got {tuple(coords.shape)}.")
    frame_token_counts: list[int] = []
    temporal_positions, frame_row_counts = torch.unique_consecutive(
        coords[:, 0],
        return_counts=True,
    )  # [T], [T]
    frame_count = int(temporal_positions.numel())
    expected_temporal_positions = torch.arange(
        frame_count,
        dtype=temporal_positions.dtype,
        device=temporal_positions.device,
    )  # [T]
    if not torch.equal(temporal_positions, expected_temporal_positions):
        raise ValueError(
            "Frame-wise video prompt layout requires zero-based consecutive temporal coordinates; "
            f"got {temporal_positions.tolist()}."
        )
    if len(frame_timestamps) != frame_count:
        raise ValueError(
            "Frame-wise video prompt layout timestamp count does not match retained frame count: "
            f"{len(frame_timestamps)} != {frame_count}."
        )
    if any(not math.isfinite(timestamp) or timestamp < 0 for timestamp in frame_timestamps):
        raise ValueError(
            f"Frame-wise video prompt layout requires finite nonnegative timestamps: {frame_timestamps!r}."
        )
    if any(
        current_timestamp < previous_timestamp
        for previous_timestamp, current_timestamp in zip(frame_timestamps, frame_timestamps[1:])
    ):
        raise ValueError(f"Frame-wise video prompt timestamps must be nondecreasing: {frame_timestamps!r}.")

    row_start = 0
    for frame_rows_tensor in frame_row_counts:
        frame_rows = int(frame_rows_tensor.item())
        frame_coords = coords[row_start : row_start + frame_rows]  # [N_frame,4]
        frame_token_counts.append(calculate_pooled_patch_count(frame_coords, spatial_pool_size))
        row_start += frame_rows
    if any(token_count <= 0 for token_count in frame_token_counts):
        raise ValueError(f"Frame-wise video prompt layout produced nonpositive token counts: {frame_token_counts!r}.")

    timestamp_prefixes = [f"<{timestamp:.1f} seconds>" for timestamp in frame_timestamps]
    return frame_token_counts, timestamp_prefixes


def keep_aspect_ratio_image_process_fn(
    patch_size: tuple[int, int, int] = (1, 8, 8),
    min_resolution: tuple[int, int] = (128, 128),
    max_resolution: tuple[int, int] = (384, 384),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    square_image_length: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 1,
    padding_type: str = "zero",
    random_crop: bool = True,
    random_time: int = 0,
    patch_sample_ratio: float | list[float] = 1.0,
    max_seq_len: int | None = None,
    random_resolution: bool = True,
    image_key: str = "image",
    downsample_strategy: str = "single_pass",
) -> SparseProcessFn:
    """Get preprocessor function for images with aspect ratio preservation.

    Args:
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes
        min_resolution: Minimum (H, W) resolution
        max_resolution: Maximum (H, W) resolution
        square_image_length: Target square image length
        size_factor: Factor to make dimensions divisible by
        temporal_padding_to: Minimum temporal dimension
        padding_type: "zero" or "repeat" for temporal padding
        random_crop: Whether to randomly crop (vs center crop)
        random_time: Random temporal offset
        patch_sample_ratio: Ratio of patches to sample
        max_seq_len: Maximum sequence length (raises error if exceeded)
        random_resolution: Whether to randomly sample resolution
        image_key: Key for image data in the webdataset (default: "image")
        downsample_strategy: Spatial downsampling strategy for resize operations

    Returns:
        Callable preprocessor function
    """

    def get_image(data: dict[str, Any]) -> dict[str, Any]:
        # Get image data - handle both PIL and raw bytes formats
        image_data = data[image_key]
        if isinstance(image_data, Image.Image):
            # Already decoded by pil_loader
            image = image_data.convert("RGB")
        elif isinstance(image_data, bytes):
            # Raw bytes - decode with PIL
            image = Image.open(io.BytesIO(image_data)).convert("RGB")
        elif isinstance(image_data, (np.ndarray, torch.Tensor)):
            # Already a tensor/array
            if isinstance(image_data, torch.Tensor):
                image_data = image_data.numpy()
            if image_data.dtype != np.uint8:
                image_data = (image_data * 255).astype(np.uint8)
            image = Image.fromarray(image_data).convert("RGB")
        else:
            raise ValueError(
                f"Unsupported image format: {type(image_data)}. Expected PIL.Image, bytes, np.ndarray, or torch.Tensor."
            )
        image = torch.from_numpy(np.array(image))
        feats, coords = process_image(
            image,
            patch_size,
            min_resolution,
            max_resolution,
            min_pixels,
            max_pixels,
            square_image_length,
            size_factor,
            random_crop,
            random_time,
            patch_sample_ratio,
            padding_type=padding_type,
            temporal_padding_to=temporal_padding_to,
            random_resolution=random_resolution,
            downsample_strategy=downsample_strategy,
        )

        if coords.numel() == 0 or feats.numel() == 0:
            raise ValueError("Generated empty coordinates or features tensor")

        if (max_seq_len is not None and coords.shape[0] > max_seq_len) or len(coords) == 0:
            raise ValueError(f"Token length {coords.shape[0]} exceeds maximum {max_seq_len} or empty")

        return {
            "feats": feats,
            "coords": coords,
        }

    return get_image


def keep_aspect_ratio_image_text_process_fn(
    patch_size: tuple[int, int, int] = (1, 8, 8),
    min_resolution: tuple[int, int] = (128, 128),
    max_resolution: tuple[int, int] = (384, 384),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 1,
    padding_type: str = "zero",
    text_field: list[str] | None = None,
    text_field_rate: list[float] | None = None,
    default_text_field: str = "caption",
    text_context_length: int = 64,
    random_crop: bool = True,
    patch_sample_ratio: float | list[float] = [1.0, 1.0],
    max_seq_len: int | None = None,
    square_image_length: int | None = None,
    text_decoder: bool = False,
    random_resolution: bool = True,
    tokenizer_name: str = "siglip2",
    spatial_pool_size: int = 1,
    downsample_strategy: str = "single_pass",
) -> SparseProcessFn:
    """Get preprocessor function for image-text pairs.

    Args:
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes
        min_resolution: Minimum (H, W) resolution
        max_resolution: Maximum (H, W) resolution
        size_factor: Factor to make dimensions divisible by
        temporal_padding_to: Minimum temporal dimension
        padding_type: "zero" or "repeat" for temporal padding
        text_field: List of text field names to sample from
        text_field_rate: Probability for each text field
        default_text_field: Default text field name
        text_context_length: Maximum text token length
        random_crop: Whether to randomly crop
        patch_sample_ratio: Ratio of patches to sample
        max_seq_len: Maximum sequence length
        square_image_length: Target square image length
        text_decoder: Whether to add BOS token for decoder
        random_resolution: Whether to randomly sample resolution
        tokenizer_name: Name of tokenizer to use
        spatial_pool_size: Spatial pooling size for patch count calculation
        downsample_strategy: Spatial downsampling strategy for resize operations

    Returns:
        Callable preprocessor function
    """
    tokenizer = TextTokenizer(
        tokenizer_name=tokenizer_name,
        context_length=text_context_length,
        image_placeholder="<image>",
    )

    if text_field is None:
        text_field = [default_text_field]
    if text_field_rate is None:
        text_field_rate = [1.0] * len(text_field)
    if len(text_field) != len(text_field_rate) or len(text_field) == 0:
        raise ValueError("text_field and text_field_rate must be non-empty lists with matching lengths.")
    text_field_rate = np.asarray(text_field_rate, dtype=np.float64)
    if not np.all(np.isfinite(text_field_rate)) or np.any(text_field_rate < 0) or text_field_rate.sum() <= 0:
        raise ValueError("text_field_rate values must be finite, non-negative, and have a positive total.")
    normalized_rates = text_field_rate / text_field_rate.sum()

    def get_image(data: dict[str, Any]) -> dict[str, Any]:
        valid_field_idx = [
            idx for idx, value in enumerate(text_field) if len(json.loads(data[value].decode("utf-8"))) > 0
        ]
        if len(valid_field_idx) == 0:
            raise ValueError("All text fields are empty")

        valid_text_field = [text_field[idx] for idx in valid_field_idx]
        valid_normalized_rates = normalized_rates[np.array(valid_field_idx)]
        valid_normalized_rates = valid_normalized_rates / valid_normalized_rates.sum()

        if text_field is not None:
            chosen_field = np.random.choice(valid_text_field, p=valid_normalized_rates)
        else:
            chosen_field = default_text_field

        decoded_str = data[chosen_field].decode("utf-8")
        decoded_str = json.loads(decoded_str)

        if len(decoded_str[0]) == 0:
            decoded_str = data[default_text_field].decode("utf-8")
            decoded_str = json.loads(decoded_str)

        encoded_input = tokenizer(decoded_str[0])[0]
        encoded_target = encoded_input

        if text_decoder:
            encoded_input = torch.concat(
                [torch.tensor([tokenizer.bos_token_id]), encoded_input[:-1]],
                axis=0,
            )

        if len(encoded_input) > text_context_length:
            encoded_input = encoded_input[:text_context_length]
        if len(encoded_target) > text_context_length:
            encoded_target = encoded_target[:text_context_length]

        if len(encoded_input) < text_context_length:
            encoded_input = F.pad(
                encoded_input,
                (0, text_context_length - len(encoded_input)),
                value=tokenizer.pad_token_id,
            )
            encoded_target = F.pad(
                encoded_target,
                (0, text_context_length - len(encoded_target)),
                value=-100,
            )

        img = Image.open(io.BytesIO(data["image"]))
        if img.mode == "P" and "transparency" in img.info:
            image = img.convert("RGBA").convert("RGB")
        else:
            image = img.convert("RGB")
        image = torch.from_numpy(np.array(image))

        feats, coords = process_image(
            image,
            patch_size,
            min_resolution,
            max_resolution,
            min_pixels,
            max_pixels,
            square_image_length,
            size_factor,
            random_crop,
            patch_sample_ratio=patch_sample_ratio,
            padding_type=padding_type,
            temporal_padding_to=temporal_padding_to,
            random_resolution=random_resolution,
            downsample_strategy=downsample_strategy,
        )

        if coords.numel() == 0 or feats.numel() == 0:
            raise ValueError("Generated empty coordinates or features tensor")

        if (max_seq_len is not None and coords.shape[0] > max_seq_len) or len(coords) == 0:
            raise ValueError(f"Token length {coords.shape[0]} exceeds maximum {max_seq_len} or empty")

        return {
            "feats": feats,
            "coords": coords,
            "text_inputs": encoded_input,
            "text_targets": encoded_target,
        }

    return get_image


def keep_aspect_ratio_image_caption_process_fn(
    patch_size: tuple[int, int, int] = (1, 8, 8),
    min_resolution: tuple[int, int] = (128, 128),
    max_resolution: tuple[int, int] = (384, 384),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 1,
    padding_type: str = "zero",
    text_field: list[str] | None = None,
    text_field_rate: list[float] | None = None,
    default_text_field: str = "caption",
    text_context_length: int = 64,
    random_crop: bool = True,
    patch_sample_ratio: float | list[float] = [1.0, 1.0],
    max_seq_len: int | None = None,
    square_image_length: int | None = None,
    text_decoder: bool = False,
    random_resolution: bool = True,
    tokenizer_name: str = "siglip2",
    image_placeholder: str = "<image>",
    spatial_pool_size: int = 1,
    horizontal_flip: bool = False,
    downsample_strategy: str = "single_pass",
    use_distinct_media_tokens: bool = False,
    tokenizer_revision: str | None = None,
) -> SparseProcessFn:
    """Get preprocessor for image-caption pairs with image token injection.

    This preprocessor:
    1. Processes image into patches
    2. Injects image token placeholders into text
    3. Returns sequences with metadata for injection

    Args:
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes
        min_resolution: Minimum (H, W) resolution
        max_resolution: Maximum (H, W) resolution
        min_pixels: Optional minimum total pixel budget for any-resolution resize
        max_pixels: Optional maximum total pixel budget for any-resolution resize
        size_factor: Factor to make dimensions divisible by
        temporal_padding_to: Minimum temporal dimension
        padding_type: "zero" or "repeat" for temporal padding
        text_field: List of text field names to sample from
        text_field_rate: Probability for each text field
        default_text_field: Default text field name
        text_context_length: Maximum text token length
        random_crop: Whether to randomly crop
        patch_sample_ratio: Ratio of patches to sample
        max_seq_len: Maximum sequence length
        square_image_length: Target square image length
        text_decoder: Whether to add BOS token for decoder
        random_resolution: Whether to randomly sample resolution
        tokenizer_name: Name of tokenizer to use
        tokenizer_revision: Exact HuggingFace tokenizer snapshot revision
        image_placeholder: Token used in text to represent images
        spatial_pool_size: Spatial pooling size for patch count calculation
        downsample_strategy: Spatial downsampling strategy for resize operations
        use_distinct_media_tokens: Use the Edge image placeholder ID for the
            emitted image patch block instead of the legacy generic visual ID.

    Returns:
        Callable preprocessor function
    """
    tokenizer = TextTokenizer(
        tokenizer_name=tokenizer_name,
        context_length=text_context_length,
        image_placeholder=image_placeholder,
        use_distinct_media_tokens=use_distinct_media_tokens,
        revision=tokenizer_revision,
    )

    if text_field is None:
        text_field = [default_text_field]
    if text_field_rate is None:
        text_field_rate = [1.0] * len(text_field)
    if len(text_field) != len(text_field_rate) or len(text_field) == 0:
        raise ValueError("text_field and text_field_rate must be non-empty lists with matching lengths.")
    text_field_rate = np.asarray(text_field_rate, dtype=np.float64)
    if not np.all(np.isfinite(text_field_rate)) or np.any(text_field_rate < 0) or text_field_rate.sum() <= 0:
        raise ValueError("text_field_rate values must be finite, non-negative, and have a positive total.")
    normalized_rates = text_field_rate / text_field_rate.sum()

    def get_image(data: dict[str, Any]) -> dict[str, Any] | None:
        if "image" not in data:
            return None
        raw = data["image"]
        if isinstance(raw, Image.Image):
            img = raw
        else:
            img = Image.open(io.BytesIO(raw))
        if img.mode == "P" and "transparency" in img.info:
            image = img.convert("RGBA").convert("RGB")
        else:
            image = img.convert("RGB")
        image = torch.from_numpy(np.array(image))

        feats, coords = process_image(
            image,
            patch_size,
            min_resolution,
            max_resolution,
            min_pixels,
            max_pixels,
            square_image_length,
            size_factor,
            random_crop,
            patch_sample_ratio=patch_sample_ratio,
            padding_type=padding_type,
            temporal_padding_to=temporal_padding_to,
            random_resolution=random_resolution,
            downsample_strategy=downsample_strategy,
        )

        if coords.numel() == 0 or feats.numel() == 0:
            raise ValueError("Generated empty coordinates or features tensor")

        num_image_patches = calculate_pooled_patch_count(coords, spatial_pool_size)

        if max_seq_len is not None and num_image_patches > max_seq_len:
            raise ValueError(f"Image patch count {num_image_patches} exceeds maximum {max_seq_len}")

        # Parse a text field value (handles both bytes and already-decoded data)
        def _parse_text_field(raw: Any) -> Any:
            if isinstance(raw, bytes):
                return json.loads(raw.decode("utf-8"))
            elif isinstance(raw, str):
                return json.loads(raw)
            elif isinstance(raw, list):
                return raw
            return [str(raw)]

        # Process text — skip sample if text field key is missing (e.g., GCS read error)
        valid_field_idx = [
            idx for idx, value in enumerate(text_field) if value in data and len(_parse_text_field(data[value])) > 0
        ]
        if len(valid_field_idx) == 0:
            return None

        valid_text_field = [text_field[idx] for idx in valid_field_idx]
        valid_normalized_rates = normalized_rates[np.array(valid_field_idx)]
        valid_normalized_rates = valid_normalized_rates / valid_normalized_rates.sum()

        if text_field is not None:
            chosen_field = np.random.choice(valid_text_field, p=valid_normalized_rates)
        else:
            chosen_field = default_text_field

        decoded_str = _parse_text_field(data[chosen_field])

        if len(decoded_str[0]) == 0:
            return None

        if isinstance(decoded_str, list):
            decoded_str = random.choice(decoded_str)

        # TextTokenizer.__call__ with padding=False already appends EOS.
        text_token_ids = tokenizer(decoded_str, padding=False)[0]
        if not isinstance(text_token_ids, torch.Tensor):
            text_token_ids = torch.tensor(text_token_ids)
        if text_token_ids.dim() == 0:
            text_token_ids = text_token_ids.unsqueeze(0)

        image_placeholder_token_id = tokenizer.tokenizer.convert_tokens_to_ids(image_placeholder)

        placeholder_mask = text_token_ids == image_placeholder_token_id
        placeholder_positions = placeholder_mask.nonzero(as_tuple=True)[0]

        # Direct-caption rows own exactly one image. Replacing only the first of
        # multiple markers would leave an added tokenizer-only ``<image>`` ID in
        # the model input, outside the pretrained decoder embedding vocabulary.
        if placeholder_positions.numel() > 1:
            return None

        # Build vision token sequence matching Qwen3-VL format:
        #   <|vision_start|> <|image_pad|>×N <|vision_end|> caption_text
        # Only <|image_pad|> tokens get replaced with image features in the model forward.
        # <|vision_start|> and <|vision_end|> keep their learned embeddings as delimiters.
        vision_start_id = tokenizer.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        image_pad_id = tokenizer.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        vision_end_id = tokenizer.tokenizer.convert_tokens_to_ids("<|vision_end|>")

        vision_start_ids = torch.tensor([vision_start_id], dtype=torch.int)
        image_token_ids = torch.full((num_image_patches,), image_pad_id, dtype=torch.int)
        vision_end_ids = torch.tensor([vision_end_id], dtype=torch.int)

        # Labels: input_ids and labels have the SAME length (no pre-shift).
        # labels[i] = token_id for positions where we want loss, -100 for masked positions.
        # The shift (logits[:-1] vs labels[1:]) happens in the loss function, not here.
        vision_start_targets = torch.tensor([-100], dtype=torch.int)
        image_targets = torch.full((num_image_patches,), -100, dtype=torch.int)
        vision_end_targets = torch.tensor([-100], dtype=torch.int)

        if len(placeholder_positions) == 0:
            # No placeholder in text: prepend [VS, IP×N, VE] before caption
            # Sequence: [VS, IP×N, VE, c₁, c₂, ..., cₘ, EOS]
            # Labels:   [-100, -100×N, -100, c₁, c₂, ..., cₘ, EOS]
            encoded_input = torch.cat([vision_start_ids, image_token_ids, vision_end_ids, text_token_ids])
            encoded_target = torch.cat([vision_start_targets, image_targets, vision_end_targets, text_token_ids])

            # <|image_pad|> tokens are at positions 1..N (after VS at position 0)
            image_patch_indices = torch.arange(1, 1 + num_image_patches, dtype=torch.long)
        else:
            # Placeholder found: insert [VS, IP×N, VE] at placeholder position
            placeholder_idx = placeholder_positions[0].item()
            before_placeholder = text_token_ids[:placeholder_idx]
            after_placeholder = text_token_ids[placeholder_idx + 1 :]

            # Sequence: [before, VS, IP×N, VE, after]
            # Labels:   [before, -100, -100×N, -100, after]
            encoded_input = torch.cat(
                [
                    before_placeholder,
                    vision_start_ids,
                    image_token_ids,
                    vision_end_ids,
                    after_placeholder,
                ]
            )
            encoded_target = torch.cat(
                [
                    before_placeholder,
                    vision_start_targets,
                    image_targets,
                    vision_end_targets,
                    after_placeholder,
                ]
            )

            # <|image_pad|> tokens start at len(before) + 1 (after VS)
            ip_start = len(before_placeholder) + 1
            image_patch_indices = torch.arange(ip_start, ip_start + num_image_patches, dtype=torch.long)

        if max_seq_len is not None:
            current_len = len(encoded_input)
            if current_len > max_seq_len:
                encoded_input = encoded_input[:max_seq_len]  # [S_trunc]
                encoded_target = encoded_target[:max_seq_len]  # [S_trunc]
                image_patch_indices = image_patch_indices[image_patch_indices < max_seq_len]  # [N_valid]
                if image_patch_indices.numel() != num_image_patches:
                    return None
            elif current_len < max_seq_len:
                pad_len = max_seq_len - current_len
                pad_image_len = max_seq_len - num_image_patches
                pad_token_id = tokenizer.pad_token_id
                encoded_input = F.pad(encoded_input, (0, pad_len), value=pad_token_id)  # [max_seq_len]
                encoded_target = F.pad(encoded_target, (0, pad_len), value=-100)  # [max_seq_len]
                image_patch_indices = F.pad(image_patch_indices, (0, pad_image_len), value=-1)  # [max_seq_len]

            if not torch.any(encoded_target != -100):
                return None

        result = {
            "feats": feats,
            "coords": coords,
            "text_inputs": encoded_input,
            "text_targets": encoded_target,
            "image_patch_indices": image_patch_indices,
            "image_token_counts_by_visual": [num_image_patches],
            "image_token_block_counts_by_visual": [[num_image_patches]],
            "image_token_block_prefixes_by_visual": [[""]],
            "visual_media_types": ["image"],
        }
        # Preserve imaginaire pipeline metadata keys
        # Cursor fields describe every raw row consumed by the collate call,
        # including rows later dropped by sequence packing. Preserve them so a
        # stalled multiworker Lance pool can rebuild from the exact next row.
        for k in (
            "__url__",
            "__key__",
            "dataset_name",
            "source_dataset_name",
            *_TOKENIZER_EXACT_REPLAY_METADATA_KEYS,
        ):
            if k in data:
                result[k] = data[k]
        return result

    return get_image


def image_vqa_process_fn(
    patch_size: tuple[int, int, int] = IMAGE_VQA_DEFAULT_PATCH_SIZE,
    min_resolution: tuple[int, int] = (128, 128),
    max_resolution: tuple[int, int] = (384, 384),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 1,
    padding_type: str = "zero",
    random_crop: bool = True,
    patch_sample_ratio: float | list[float] = [1.0, 1.0],
    max_seq_len: int | None = 8192,
    random_resolution: bool = True,
    tokenizer_name: str = "qwen3",
    spatial_pool_size: int = 2,
    horizontal_flip: bool = False,
    image_key: str = "image",
    images_key: str = "images",
    video_key: str = "video",
    videos_key: str = "videos",
    visuals_key: str = TOKENIZER_VQA_VISUALS_KEY,
    conversation_key: str = "conversations",
    system_prompt: str = "You are a helpful assistant.",
    strip_original_system_prompt: bool = False,
    downsample_strategy: str = "single_pass",
    num_frames: int = 17,
    random_frame: list[int] | None = None,
    random_stride: list[int] | None = None,
    min_stride: int = 0,
    video_framewise_image_encoding: bool = False,
    use_distinct_media_tokens: bool = False,
    tokenizer_revision: str | None = None,
) -> SparseProcessFn:
    """Get preprocessor for visual-grounded SFT VQA.

    Qwen3 uses its native chat template with explicit assistant turn delimiters.
    Nemotron uses its own native ``<|im_start|>`` / ``<|im_end|>`` chat
    framing with an empty ``<think></think>`` block as the no-thinking assistant prefix,
    while keeping the tokenizer-specific per-patch vision placeholder
    convention.

    All assistant responses are supervised; user/system turns and the assistant
    prefixes are masked with ``-100``. Visual token blocks are inserted at the
    user-turn placeholder positions that reference the image or video payloads.
    Text-only samples are skipped. When ``max_seq_len`` is provided, each sample
    is truncated/padded to that length. When it is ``None``, samples stay
    variable-length so the pack collate can merge multiple conversations into
    one sequence.

    Args:
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes.
        min_resolution: Minimum (H, W) resolution.
        max_resolution: Maximum (H, W) resolution.
        size_factor: Factor to make dimensions divisible by.
        temporal_padding_to: Minimum temporal dimension.
        padding_type: "zero" or "repeat" for temporal padding.
        random_crop: Whether to randomly crop.
        patch_sample_ratio: Ratio of patches to sample.
        max_seq_len: Fixed sequence length for truncation/padding. Set to None
            to keep variable-length sequences for packed collation.
        random_resolution: Whether to randomly sample resolution.
        tokenizer_name: Name of tokenizer to use.
        tokenizer_revision: Exact HuggingFace tokenizer snapshot revision.
        spatial_pool_size: Spatial pooling size for patch count calculation.
        video_framewise_image_encoding: Encode each smart-sampled video frame
            through the checkpoint-compatible image layout instead of fusing
            consecutive frames into temporal tubelets. The corresponding LLM
            prompt follows SigNeMo by emitting a timestamped vision block for
            every retained frame.
        horizontal_flip: Whether to apply random horizontal flip.
        image_key: Key for single-image data in the sample dict.
        images_key: Key for multi-image data in the sample dict.
        video_key: Key for single-video data in the sample dict.
        videos_key: Key for ordered multi-video data in the sample dict.
        visuals_key: Optional ordered typed visual list from the VLM adapter.
        conversation_key: Key for conversation JSON in the sample dict.
        system_prompt: System prompt for chat template.
        strip_original_system_prompt: Whether to replace source system turns with ``system_prompt``.
        downsample_strategy: Spatial downsampling strategy for resize operations.
        num_frames: Number of frames to sample from video byte payloads.
        random_frame: Optional random frame-count choices for video byte payloads.
        random_stride: Optional random stride choices for video byte payloads.
        min_stride: Optional minimum random stride.
        use_distinct_media_tokens: Emit Edge image/video placeholder IDs 19/18
            according to the ordered visual media types.

    Returns:
        Callable preprocessor function.
    """
    tokenizer = TextTokenizer(
        tokenizer_name=tokenizer_name,
        context_length=None,
        image_placeholder="<image>",
        use_distinct_media_tokens=use_distinct_media_tokens,
        revision=tokenizer_revision,
    )

    is_qwen_family = "qwen3" in tokenizer_name
    is_nemotron_family = "nemotron" in tokenizer_name

    vision_start_id = tokenizer.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end_id = tokenizer.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    image_pad_id = tokenizer.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    video_pad_id = (
        tokenizer.tokenizer.convert_tokens_to_ids("<|video_pad|>") if use_distinct_media_tokens else image_pad_id
    )
    pad_token_id = tokenizer.pad_token_id

    # Pre-tokenize fixed chat template parts (once per worker, not per sample)
    def _encode(s: str) -> list[int]:
        return tokenizer.tokenizer.encode(s, add_special_tokens=False)

    image_placeholder = "<image>"
    image_placeholder_pattern = re.compile(rf"{re.escape(image_placeholder)}\s*\n?\s*")
    newline_tokens = _encode("\n")

    if is_qwen_family:
        im_start_id = tokenizer.tokenizer.convert_tokens_to_ids("<|im_start|>")
        im_end_id = tokenizer.tokenizer.convert_tokens_to_ids("<|im_end|>")
        system_tokens = _encode("system\n" + system_prompt)
        user_role_tokens = _encode("user\n")
        assistant_role_tokens = _encode("assistant\n")
        # Qwen3 non-thinking mode: empty <think>\n\n</think>\n\n block after assistant prefix.
        # This signals the model to skip chain-of-thought and generate the answer directly.
        think_token_id = tokenizer.tokenizer.convert_tokens_to_ids("<think>")
        end_think_token_id = tokenizer.tokenizer.convert_tokens_to_ids("</think>")
        double_newline_tokens = _encode("\n\n")
        no_think_tokens = [think_token_id] + double_newline_tokens + [end_think_token_id] + double_newline_tokens
        # Pre-build default system turn: <|im_start|>system\n{prompt}<|im_end|>\n
        default_system_turn = [im_start_id] + system_tokens + [im_end_id] + newline_tokens
    elif is_nemotron_family:
        im_start_id = tokenizer.tokenizer.convert_tokens_to_ids("<|im_start|>")
        im_end_id = tokenizer.tokenizer.convert_tokens_to_ids("<|im_end|>")
        think_token_id = tokenizer.tokenizer.convert_tokens_to_ids("<think>")
        end_think_token_id = tokenizer.tokenizer.convert_tokens_to_ids("</think>")
        system_tokens = _encode("system\n" + system_prompt)
        user_role_tokens = _encode("user\n")
        assistant_role_tokens = _encode("assistant\n")
        # Nemotron direct-answer mode uses an empty think block after the assistant prefix.
        no_think_tokens = [think_token_id, end_think_token_id]
        default_system_turn = [im_start_id] + system_tokens + [im_end_id] + newline_tokens
    else:
        raise ValueError(f"Unsupported VQA tokenizer family for tokenizer_name={tokenizer_name!r}")

    def get_sample(data: dict) -> dict | None:
        if conversation_key not in data:
            return None

        # --- Parse conversation first to detect text-only ---
        conv_data = data[conversation_key]
        if isinstance(conv_data, bytes):
            conv_data = json.loads(conv_data.decode("utf-8"))
        elif isinstance(conv_data, str):
            conv_data = json.loads(conv_data)

        if not conv_data or len(conv_data) < 2:
            return None
        if _contains_chat_reasoning_content(conv_data):
            return None

        normalized_turns = _normalize_chat_conversation(conv_data, image_placeholder=image_placeholder)
        if not normalized_turns:
            return None

        typed_visuals = _get_vqa_typed_visuals(
            data,
            image_key=image_key,
            images_key=images_key,
            video_key=video_key,
            videos_key=videos_key,
            visuals_key=visuals_key,
        )
        if typed_visuals is None:
            return None
        if not typed_visuals:
            return None
        visual_media_types = [str(visual["type"]) for visual in typed_visuals]
        image_visual_count = visual_media_types.count("image")
        video_visual_count = visual_media_types.count("video")
        expected_visual_count = len(typed_visuals)
        image_reference_count = sum(int(turn["image_reference_count"]) for turn in normalized_turns)
        has_image_reference = any(turn["has_image_reference"] for turn in normalized_turns)
        if not has_image_reference:
            return None
        if expected_visual_count == 1:
            if image_reference_count < 1:
                return None
            # A single visual may be referenced again in a later dialog turn,
            # but duplicate placeholders within one turn are malformed.
            if any(int(turn["image_reference_count"]) > 1 for turn in normalized_turns):
                return None
        elif image_reference_count != expected_visual_count:
            return None

        system_texts = [turn["text"] for turn in normalized_turns if turn["role"] == "system" and turn["text"]]
        if system_texts and not strip_original_system_prompt:
            system_turn = [im_start_id] + _encode("system\n" + "\n".join(system_texts)) + [im_end_id] + newline_tokens
        else:
            system_turn = default_system_turn

        dialog_turns = [turn for turn in normalized_turns if turn["role"] in {"human", "user", "gpt", "assistant"}]
        turn_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        pending_user_turn: dict[str, Any] | None = None
        for turn in dialog_turns:
            if turn["role"] in {"human", "user"}:
                if turn["text"]:
                    pending_user_turn = turn
                continue

            if pending_user_turn is None or not turn["text"]:
                continue
            turn_pairs.append((pending_user_turn, turn))
            pending_user_turn = None

        if not turn_pairs:
            return None

        # --- Visual processing ---
        feats_list: list[torch.Tensor] = []
        coords_list: list[torch.Tensor] = []
        num_image_patches_by_visual: list[int] = []
        image_token_block_counts_by_visual: list[list[int]] = []
        image_token_block_prefixes_by_visual: list[list[str]] = []
        next_t_offset = 0
        for visual_index, typed_visual in enumerate(typed_visuals):
            visual_media_type = typed_visual["type"]
            raw_visual = typed_visual["payload"]
            video_max_pooled_tokens: int | None = None
            video_sampled_fps: float | None = None
            video_source_frame_indices: torch.Tensor | None = None
            if visual_media_type == "video" and isinstance(raw_visual, dict):
                configured_video_token_cap = raw_visual.get(TOKENIZER_VIDEO_MAX_POOLED_TOKENS_KEY)
                if configured_video_token_cap is not None:
                    video_max_pooled_tokens = int(configured_video_token_cap)
                configured_video_fps = raw_visual.get("fps")
                if configured_video_fps is not None:
                    try:
                        video_sampled_fps = float(configured_video_fps)
                    except (TypeError, ValueError):
                        return None
            if visual_media_type == "image":
                visual = _decode_image_payload_to_tensor(
                    raw_visual,
                    sample_url=str(data.get("__url__", "<unknown_url>")),
                    sample_key=str(data.get("__key__", "<unknown_key>")),
                    sample_field=f"{visuals_key}[{visual_index}]",
                )  # [H,W,3] or None
                if visual is None:
                    return None
            else:
                decoded_video = _decode_video_payload_to_tensor_with_indices(
                    raw_visual,
                    num_frames=num_frames,
                    random_frame=random_frame,
                    random_stride=random_stride,
                    min_stride=min_stride,
                    is_training=random_crop,
                )
                if decoded_video is None:
                    return None
                visual, video_source_frame_indices = decoded_video  # [T,H,W,3], [T]

            if horizontal_flip and np.random.random() < 0.5:
                visual = torch.flip(visual, dims=[-2])  # [H,W,3] or [T,H,W,3]

            visual_min_pixels = min_pixels
            visual_max_pixels = max_pixels
            visual_temporal_padding_to = temporal_padding_to
            visual_patch_size = patch_size
            neutral_padding_value = 0.0
            if visual_media_type == "video" and video_framewise_image_encoding:
                frame_pixels = int(visual.shape[1]) * int(visual.shape[2])
                neutral_raw_value = (torch.zeros((), dtype=visual.dtype) + 127.5).to(visual)  # []
                neutral_padding_value = float((neutral_raw_value.float() / 127.5 - 1.0).item())
                # The upstream SigNeMo/Qwen smart-video decoder already chose
                # frame count and resolution under the visual-token budget.
                # Do not apply the image min-pixel policy a second time.
                visual_min_pixels = frame_pixels
                visual_max_pixels = frame_pixels
                visual_temporal_padding_to = 1
                visual_patch_size = (1, int(patch_size[1]), int(patch_size[2]))

            image_feats, image_coords = process_image(
                visual,
                visual_patch_size,
                min_resolution,
                max_resolution,
                visual_min_pixels,
                visual_max_pixels,
                None,  # square_image_length
                size_factor,
                random_crop,
                patch_sample_ratio=patch_sample_ratio,
                padding_type=padding_type,
                temporal_padding_to=visual_temporal_padding_to,
                random_resolution=random_resolution,
                downsample_strategy=downsample_strategy,
                preserve_spatial_geometry=True,
            )  # image_feats: [N,D], image_coords: [N,4]
            if visual_media_type == "video" and video_framewise_image_encoding:
                if video_sampled_fps is None or video_source_frame_indices is None:
                    return None
                processed_frame_indices = torch.unique_consecutive(image_coords[:, 0]).long()  # [T]
                if (
                    processed_frame_indices.numel() == 0
                    or bool(torch.any(processed_frame_indices < 0).item())
                    or int(processed_frame_indices.max().item()) >= int(video_source_frame_indices.numel())
                ):
                    return None
                source_frame_indices = video_source_frame_indices.to(device=image_coords.device).index_select(
                    0,
                    processed_frame_indices,
                )  # [T]
                # Drop complete one-frame grids before expanding each retained
                # patch to the checkpoint-compatible four-slot feature width.
                if video_max_pooled_tokens is not None:
                    image_feats, image_coords, retained_frame_indices = (
                        subsample_framewise_sparse_video_to_token_budget_with_indices(
                            image_feats,
                            image_coords,
                            max_pooled_tokens=video_max_pooled_tokens,
                            spatial_pool_size=spatial_pool_size,
                        )
                    )  # image_feats: [N',D], image_coords: [N',4], retained_frame_indices: [T']
                    source_frame_indices = source_frame_indices.index_select(0, retained_frame_indices)  # [T']
                try:
                    token_block_counts, token_block_prefixes = build_signemo_framewise_video_prompt_layout(
                        image_coords,
                        spatial_pool_size=spatial_pool_size,
                        sampled_fps=video_sampled_fps,
                        source_frame_indices=source_frame_indices,
                    )
                except (TypeError, ValueError):
                    return None
                image_token_block_counts_by_visual.append(token_block_counts)
                image_token_block_prefixes_by_visual.append(token_block_prefixes)
                image_feats = expand_frame_patch_features_for_image_encoding(
                    image_feats,
                    temporal_patch_size=int(patch_size[0]),
                    padding_type=padding_type,
                    neutral_padding_value=neutral_padding_value,
                )  # [N,Pt*Ph*Pw*C]
            else:
                token_count = calculate_pooled_patch_count(image_coords, spatial_pool_size)
                image_token_block_counts_by_visual.append([token_count])
                image_token_block_prefixes_by_visual.append([""])

            if image_coords.numel() == 0 or image_feats.numel() == 0:
                return None

            image_coords = image_coords.clone()  # [N,4]
            image_coords[:, 0] += next_t_offset  # [N,4]
            next_t_offset = int(image_coords[:, 0].max().item()) + 1
            feats_list.append(image_feats)
            coords_list.append(image_coords)
            num_image_patches_by_visual.append(calculate_pooled_patch_count(image_coords, spatial_pool_size))

        feats = torch.cat(feats_list, dim=0)  # [N_total,D]
        coords = torch.cat(coords_list, dim=0)  # [N_total,4]
        num_image_patches = sum(num_image_patches_by_visual)

        input_ids_list: list[int] = list(system_turn)
        labels_list: list[int] = [-100] * len(system_turn)
        image_patch_indices_list: list[torch.Tensor] = []
        current_length = len(system_turn)
        visual_cursor = 0
        add_vision_id = image_visual_count > 1 or video_visual_count > 1
        visual_ordinal_by_type = {"image": 0, "video": 0}
        needs_separator = False

        for turn_pair_index, (user_turn_data, assistant_turn_data) in enumerate(turn_pairs):
            user_text = str(user_turn_data["text"]).strip()
            if not user_turn_data["has_image_reference"]:
                user_text = image_placeholder_pattern.sub("", user_text).strip()

            source_ids: list[int] = []
            if is_qwen_family or is_nemotron_family:
                if needs_separator:
                    source_ids.extend(newline_tokens)
                source_ids.extend([im_start_id])
                source_ids.extend(user_role_tokens)

            remaining_text = user_text
            while image_placeholder in remaining_text:
                placeholder_index = remaining_text.find(image_placeholder)
                before_text = remaining_text[:placeholder_index]
                remaining_text = remaining_text[placeholder_index + len(image_placeholder) :]
                before_ids = _encode(before_text)
                source_ids.extend(before_ids)
                if visual_cursor >= expected_visual_count:
                    # Reuse of the one visual in a later dialog turn is
                    # contextual text only; its patch block is emitted once.
                    continue
                current_visual_media_type = visual_media_types[visual_cursor]
                visual_pad_id = video_pad_id if current_visual_media_type == "video" else image_pad_id
                visual_ordinal_by_type[current_visual_media_type] += 1
                if add_vision_id:
                    source_ids.extend(
                        _encode(
                            densevl_add_vision_id_text(
                                current_visual_media_type,
                                visual_ordinal_by_type[current_visual_media_type],
                            )
                        )
                    )
                block_counts = image_token_block_counts_by_visual[visual_cursor]
                block_prefixes = image_token_block_prefixes_by_visual[visual_cursor]
                if len(block_counts) != len(block_prefixes):
                    raise RuntimeError(
                        "VQA visual token-block counts and prefixes diverged: "
                        f"{len(block_counts)} != {len(block_prefixes)}."
                    )
                for block_token_count, block_prefix in zip(block_counts, block_prefixes):
                    source_ids.extend(_encode(block_prefix))
                    source_ids.append(vision_start_id)
                    image_pad_start = current_length + len(source_ids)
                    source_ids.extend([visual_pad_id] * block_token_count)
                    source_ids.append(vision_end_id)
                    image_patch_indices_list.append(
                        torch.arange(
                            image_pad_start,
                            image_pad_start + block_token_count,
                            dtype=torch.long,
                        )
                    )  # [N_pooled_block]
                visual_cursor += 1

            source_ids.extend(_encode(remaining_text))

            source_ids.extend([im_end_id])
            source_ids.extend(newline_tokens)
            source_ids.extend([im_start_id])
            source_ids.extend(assistant_role_tokens)
            assistant_text = str(assistant_turn_data["text"]).strip()
            if is_nemotron_family and turn_pair_index < len(turn_pairs) - 1:
                assistant_text = _truncate_historical_nemotron_thinking(assistant_text)
            if is_qwen_family:
                if not assistant_text.startswith(("<think>", "<reasoning>")):
                    source_ids.extend(no_think_tokens)
            elif "<think>" not in assistant_text and "</think>" not in assistant_text:
                source_ids.extend(no_think_tokens)
            target_ids = _encode(assistant_text)
            target_ids.append(im_end_id)
            target_labels = list(target_ids)
            if is_nemotron_family and target_labels and target_labels[0] == think_token_id:
                target_labels[0] = -100
                if len(target_labels) > 1 and target_labels[1] == end_think_token_id:
                    target_labels[1] = -100

            input_ids_list.extend(source_ids)
            input_ids_list.extend(target_ids)
            labels_list.extend([-100] * len(source_ids))
            labels_list.extend(target_labels)
            current_length += len(source_ids) + len(target_ids)
            needs_separator = True

        if visual_cursor != expected_visual_count or not image_patch_indices_list:
            return None

        image_patch_indices = torch.cat(image_patch_indices_list, dim=0)  # [N_pooled_total]
        input_ids = torch.tensor(input_ids_list, dtype=torch.long)  # [S]
        labels = torch.tensor(labels_list, dtype=torch.long)  # [S]

        if max_seq_len is not None:
            if len(input_ids) > max_seq_len:
                # Truncate only if all image blocks survive; otherwise skip.
                input_ids = input_ids[:max_seq_len]  # [S_trunc]
                labels = labels[:max_seq_len]  # [S_trunc]
                image_patch_indices = image_patch_indices[image_patch_indices < max_seq_len]  # [N_valid]
                if image_patch_indices.numel() != num_image_patches:
                    return None

            if not torch.any(labels != -100):
                return None

            # --- Pad to max_seq_len (legacy single-sample-per-sequence path) ---
            current_len = len(input_ids)
            if current_len < max_seq_len:
                pad_len = max_seq_len - current_len
                input_ids = F.pad(input_ids, (0, pad_len), value=pad_token_id)  # [max_seq_len]
                labels = F.pad(labels, (0, pad_len), value=-100)  # [max_seq_len]

            # Pad image_patch_indices with -1 (model skips -1 entries)
            num_ip = len(image_patch_indices)
            if num_ip < num_image_patches:
                ip_pad_len = num_image_patches - num_ip
                image_patch_indices = F.pad(image_patch_indices, (0, ip_pad_len), value=-1)  # [N_pooled_total]

        result = {
            "feats": feats,
            "coords": coords,
            "text_inputs": input_ids,
            "text_targets": labels,
            "image_patch_indices": image_patch_indices,
            "image_token_counts_by_visual": num_image_patches_by_visual,
            "image_token_block_counts_by_visual": image_token_block_counts_by_visual,
            "image_token_block_prefixes_by_visual": image_token_block_prefixes_by_visual,
            "visual_media_types": visual_media_types,
        }
        # Preserve cursor identity for every consumed VQA row, including rows
        # that the packed collator later drops from model input.
        for k in (
            "__url__",
            "__key__",
            "dataset_name",
            "source_dataset_name",
            *_TOKENIZER_EXACT_REPLAY_METADATA_KEYS,
        ):
            if k in data:
                result[k] = data[k]
        return result

    return get_sample


def _get_image_from_sample(data: dict) -> Image.Image:
    """Extract image from webdataset sample by trying common image keys."""
    image_keys = ["jpeg", "jpg", "png", "webp", "tiff", "bmp"]
    for key in image_keys:
        if key in data:
            image_data = data[key]
            if isinstance(image_data, Image.Image):
                return image_data.convert("RGB")
            elif isinstance(image_data, bytes):
                return Image.open(io.BytesIO(image_data)).convert("RGB")
    raise KeyError(f"No image found. Available keys: {list(data.keys())}")


def imagenet_zeroshot_process_fn(
    patch_size: tuple[int, int, int] = (1, 8, 8),
    min_resolution: tuple[int, int] = (128, 128),
    max_resolution: tuple[int, int] = (384, 384),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 1,
    padding_type: str = "zero",
    random_crop: bool = False,
    square_image_length: int | None = None,
    random_resolution: bool = False,
    label_json_key: str = "simple_label",
) -> SparseProcessFn:
    """Get preprocessor for ImageNet zero-shot evaluation.

    Handles webdataset format with:
    - Images with extension keys (jpeg, png, etc.)
    - Text class labels in JSON

    Args:
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes
        min_resolution: Minimum (H, W) resolution
        max_resolution: Maximum (H, W) resolution
        size_factor: Factor to make dimensions divisible by
        temporal_padding_to: Minimum temporal dimension
        padding_type: "zero" or "repeat" for temporal padding
        random_crop: Whether to randomly crop (False for eval)
        square_image_length: Target square image length
        random_resolution: Whether to randomly sample resolution
        label_json_key: Key for text class label in JSON file (default: "simple_label")

    Returns:
        Callable preprocessor function returning text class labels
    """

    def get_image(data: dict[str, Any]) -> dict[str, Any]:
        # Get label from JSON - use text class name
        json_data = data.get("json", {})
        if isinstance(json_data, bytes):
            json_data = json.loads(json_data.decode("utf-8"))

        # Get text class label from specified key
        if label_json_key not in json_data:
            raise ValueError(
                f"Label key '{label_json_key}' not found in JSON. Available keys: {list(json_data.keys())}"
            )

        label = json_data[label_json_key]

        # Get image
        image = _get_image_from_sample(data)
        image = torch.from_numpy(np.array(image))

        feats, coords = process_image(
            image,
            patch_size,
            min_resolution,
            max_resolution,
            min_pixels,
            max_pixels,
            square_image_length,
            size_factor,
            random_crop,
            padding_type=padding_type,
            temporal_padding_to=temporal_padding_to,
            random_resolution=random_resolution,
        )

        result = {
            "feats": feats,
            "coords": coords,
            "label": label,  # Preserve class names or canonical numeric class indices.
        }
        for key in ("__url__", "__key__"):
            if key in data:
                result[key] = data[key]
        return result

    return get_image


def keep_aspect_ratio_video_process_fn(
    patch_size: tuple[int, int, int] = (4, 16, 16),
    min_resolution: tuple[int, int] = (64, 64),
    max_resolution: tuple[int, int] = (512, 512),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    num_to_select: int = 24,
    min_stride: int = 0,
    random_frame: list[int] | None = None,
    random_stride: list[int] | None = None,
    patch_sample_ratio: float | list[float] = 1.0,
    max_seq_len: int | None = None,
    is_training: bool = True,
    video_key: str = "mp4",
) -> SparseProcessFn:
    """Get preprocessor function for videos with aspect ratio preservation.

    This function handles video frame sampling with configurable random frame
    counts and strides.

    Args:
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes
        min_resolution: Minimum (H, W) resolution
        max_resolution: Maximum (H, W) resolution
        size_factor: Factor to make dimensions divisible by
        num_to_select: Maximum number of frames to select from video
        min_stride: Minimum stride between frames
        random_frame: List of possible frame counts to randomly sample from
            (e.g., [4, 8, 12, 16, 20, 24, 32]). If None, uses num_to_select.
        random_stride: List of possible strides between frames
            (e.g., [4, 5, 6, 7, 8, 9, 10, 11, 12]). If None, uses stride=1.
        patch_sample_ratio: Ratio of patches to sample
        max_seq_len: Maximum sequence length (raises error if exceeded)
        is_training: Whether this is training (enables random sampling)
        video_key: Key for video data in the webdataset (default: "mp4")

    Returns:
        Callable preprocessor function
    """
    # Default values
    if random_frame is None:
        random_frame = [num_to_select]
    if random_stride is None:
        random_stride = [1]

    def get_video(data: dict) -> dict:
        # Get video data
        video_data = data[video_key]
        if isinstance(video_data, bytes):
            metadata = probe_video(video_data)
            total_frames = metadata.num_frames
        else:
            raise ValueError(f"Unsupported video format: {type(video_data)}")

        if total_frames == 0:
            raise ValueError("Video has no frames")

        # Sample frame count and stride
        if is_training:
            target_frames = random.choice(random_frame)
            stride = random.choice(random_stride)
        else:
            target_frames = random_frame[0]
            stride = random_stride[0]

        # Ensure stride is at least min_stride
        stride = max(stride, min_stride) if min_stride > 0 else stride

        # Calculate frame indices
        # Total span needed: (target_frames - 1) * stride + 1
        span_needed = (target_frames - 1) * stride + 1

        if span_needed <= total_frames:
            # Can fit the requested span - random start position
            if is_training:
                start_idx = random.randint(0, total_frames - span_needed)
            else:
                start_idx = (total_frames - span_needed) // 2
            frame_indices = list(range(start_idx, start_idx + span_needed, stride))
        else:
            # Video too short - use linear sampling
            frame_indices = np.linspace(0, total_frames - 1, min(target_frames, total_frames), dtype=int).tolist()

        # Ensure we don't exceed num_to_select
        if len(frame_indices) > num_to_select:
            frame_indices = frame_indices[:num_to_select]

        # Read frames
        frames, _ = decode_frames_nhwc_uint8(video_data, frame_indices)  # [T,H,W,C]
        video = torch.from_numpy(frames)  # [T,H,W,C]

        # Convert to sparse format
        feats, coords = process_image(
            video,
            patch_size,
            min_resolution,
            max_resolution,
            min_pixels,
            max_pixels,
            square_image_length=None,
            size_factor=size_factor,
            random_crop=is_training,
            random_time=0,
            patch_sample_ratio=patch_sample_ratio,
            padding_type="zero",
            temporal_padding_to=patch_size[0],  # Pad to patch temporal size
            random_resolution=is_training,
        )

        if coords.numel() == 0 or feats.numel() == 0:
            raise ValueError("Generated empty coordinates or features tensor")

        if max_seq_len is not None and coords.shape[0] > max_seq_len:
            raise ValueError(f"Token length {coords.shape[0]} exceeds maximum {max_seq_len}")

        return {
            "feats": feats,
            "coords": coords,
        }

    return get_video


def imagenet_reconstruction_process_fn(
    patch_size: tuple[int, int, int] = (1, 8, 8),
    min_resolution: tuple[int, int] = (128, 128),
    max_resolution: tuple[int, int] = (384, 384),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 1,
    padding_type: str = "zero",
    random_crop: bool = False,
    square_image_length: int | None = None,
    random_resolution: bool = False,
) -> SparseProcessFn:
    """Get preprocessor for ImageNet reconstruction evaluation.

    Handles webdataset format with images using extension keys (jpeg, png, etc.).

    Args:
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes
        min_resolution: Minimum (H, W) resolution
        max_resolution: Maximum (H, W) resolution
        size_factor: Factor to make dimensions divisible by
        temporal_padding_to: Minimum temporal dimension
        padding_type: "zero" or "repeat" for temporal padding
        random_crop: Whether to randomly crop (False for eval)
        square_image_length: Target square image length
        random_resolution: Whether to randomly sample resolution

    Returns:
        Callable preprocessor function
    """

    def get_image(data: dict[str, Any]) -> dict[str, Any]:
        image = _get_image_from_sample(data)
        image = torch.from_numpy(np.array(image))

        feats, coords = process_image(
            image,
            patch_size,
            min_resolution,
            max_resolution,
            min_pixels,
            max_pixels,
            square_image_length,
            size_factor,
            random_crop,
            padding_type=padding_type,
            temporal_padding_to=temporal_padding_to,
            random_resolution=random_resolution,
        )

        result = {
            "feats": feats,
            "coords": coords,
        }
        for k in ("__url__", "__key__"):
            if k in data:
                result[k] = data[k]
        return result

    return get_image


def imagenet_dense_reconstruction_process_fn(
    patch_size: tuple[int, int, int] = (1, 16, 16),
    min_resolution: tuple[int, int] = (256, 256),
    max_resolution: tuple[int, int] = (256, 256),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 1,
    padding_type: str = "zero",
    random_crop: bool = False,
    square_image_length: int | None = None,
    random_resolution: bool = False,
) -> SparseProcessFn:
    """Get preprocessor for dense ImageNet reconstruction evaluation.

    This keeps the current ImageNet reconstruction resize/crop contract but
    returns dense media for dense-only backends such as Wan 2.2.

    Args:
        patch_size: Tuple of ``(Pt, Ph, Pw)`` for the dense backend geometry.
        min_resolution: Minimum ``(H, W)`` resolution.
        max_resolution: Maximum ``(H, W)`` resolution.
        size_factor: Factor to make dimensions divisible by.
        temporal_padding_to: Minimum temporal dimension.
        padding_type: ``"zero"`` or ``"repeat"`` temporal/spatial padding.
        random_crop: Whether to randomly crop (False for eval).
        square_image_length: Optional square resize target.
        random_resolution: Whether to randomly sample resolution.

    Returns:
        Callable preprocessor function that emits dense media ``[C,T,H,W]``.
    """

    def get_image(data: dict[str, Any]) -> dict[str, Any]:
        image = _get_image_from_sample(data)
        image_tensor = torch.from_numpy(np.array(image))  # [H,W,C]
        dense_media = _prepare_dense_media(
            image=image_tensor,
            patch_size=patch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            square_image_length=square_image_length,
            size_factor=size_factor,
            random_crop=random_crop,
            padding_type=padding_type,
            temporal_padding_to=temporal_padding_to,
            random_resolution=random_resolution,
            no_255norm=False,
        )  # [T,H,W,C]
        media = dense_media.permute(3, 0, 1, 2).contiguous()  # [C,T,H,W]

        result = {"media": media}
        for key in ("__url__", "__key__"):
            if key in data:
                result[key] = data[key]
        return result

    return get_image

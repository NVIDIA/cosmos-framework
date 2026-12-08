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

import hashlib
import json
import math
import os
import random
import re
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
import torch
import torch.distributed as dist
import torchvision.transforms.functional as torchvision_F
import wandb

from cosmos_framework.callbacks.every_n_draw_sample import (
    EveryNDrawSample,
    MultiviewTransferMetadata,
    WandbMedia,
    _add_wandb_media,
    _decode_transfer_display_row,
    _mismatched_row_shapes,
    _prepare_multiview_video_for_visualization,
    _sampling_observation_scope,
)
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.augmentors.duration_fps_text_timestamps import (
    DEFAULT_TEMPLATE as DEFAULT_DURATION_TEMPLATE,
)
from cosmos_framework.datasets.generator.augmentors.resolution_text_info import (
    DEFAULT_VIDEO_TEMPLATE as DEFAULT_RESOLUTION_TEMPLATE,
)
from cosmos_framework.datasets.generator.augmentors.text_tokenizer import (
    _SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER,
    _SYSTEM_PROMPT_TRANSFER,
)
from cosmos_framework.datasets.generator.multiview.caption_chunks import (
    MultiviewCaptionChunk,
    parse_multiview_caption_chunks,
)
from cosmos_framework.datasets.generator.multiview.caption_format import (
    DEFAULT_CAPTION_PREFIXES,
    Caption,
    add_two_pass_multiview_caption,
    format_multiview_caption,
    format_separate_view_captions,
    format_view_caption,
)
from cosmos_framework.datasets.generator.multiview.multiview_data_source import (
    MADS_CAMERA_ATTRIBUTES,
    MADS_CAMERA_VIEW_MAPPING,
    MADS_CAMERAS,
)
from cosmos_framework.datasets.generator.utils import VIDEO_RES_SIZE_INFO
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.timers import timer

DEFAULT_MULTIVIEW_VAL_PROMPTS_PATH = ""

DEFAULT_MULTIVIEW_VAL_ASPECT_RATIO = "16,9"
DEFAULT_MULTIVIEW_VAL_RESOLUTION = "480"
DEFAULT_MULTIVIEW_VAL_NUM_FRAMES_PER_VIEW = 93
DEFAULT_MULTIVIEW_VAL_FPS = 30
MultiviewValMode = Literal["t2v", "i2v", "t2v_wsm", "i2v_wsm", "view_completion_wsm"]
MultiviewArtifactSplit = Literal["train", "validation"]
MultiviewValPrompt = str | dict[str, Any]
_MULTIVIEW_VAL_MODES: tuple[MultiviewValMode, ...] = (
    "t2v",
    "i2v",
    "t2v_wsm",
    "i2v_wsm",
    "view_completion_wsm",
)
_MULTIVIEW_ARTIFACT_SPLITS: tuple[MultiviewArtifactSplit, ...] = ("train", "validation")
_VIDEO_PATH_SUFFIXES: frozenset[str] = frozenset({".mp4"})
_ARTIFACT_COMPONENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True, slots=True)
class MultiviewValView:
    camera_key: str
    vision_path: str
    gt_path: str | None = None
    control_path: str | None = None
    caption_path: str | None = None


@dataclass(frozen=True, slots=True)
class MultiviewValRecord:
    name: str
    prompt: MultiviewValPrompt
    views: list[MultiviewValView]
    negative_prompt: str | None = None
    sample_id: str | None = None
    clip_id: str | None = None

    @property
    def stable_sample_id(self) -> str:
        """Return the manifest identity used for deterministic artifact paths."""
        return self.sample_id or self.clip_id or self.name


def _safe_artifact_name(name: str, fallback: str) -> str:
    safe_name = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
    return safe_name or fallback


def _validate_artifact_component(value: str, *, field_name: str) -> str:
    """Require one reversible path component instead of silently rewriting it."""
    if _ARTIFACT_COMPONENT_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must match {_ARTIFACT_COMPONENT_PATTERN.pattern!r} for deterministic artifact paths, "
            f"got {value!r}."
        )
    return value


def _read_manifest_bytes(path: str) -> bytes:
    if not path:
        raise ValueError("Set val_prompts_path to a validation manifest.")
    if path.startswith("s3://"):
        payload = easy_io.get(path)
        if not isinstance(payload, bytes):
            raise TypeError(f"Expected manifest bytes from {path}, got {type(payload).__name__}.")
        return payload
    return Path(path).read_bytes()


def _derive_gt_path_from_condition_path(vision_path: str) -> str | None:
    marker = "/first_frame_img_rgb/"
    if marker not in vision_path:
        return None
    stem, separator, suffix = vision_path.rpartition(".")
    if not separator or suffix.lower() not in {"jpg", "jpeg", "png"}:
        return None
    return stem.replace(marker, "/rgb_video_gt/") + ".mp4"


def _normalize_gt_path(gt_path: str) -> str:
    return gt_path.replace("/gt/", "/rgb_video_gt/")


def _optional_view_path(raw_view: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = raw_view.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _monotonic_wandb_step(iteration: int) -> int:
    current_step = getattr(wandb.run, "step", None)
    if isinstance(current_step, int):
        return max(iteration, current_step)
    return iteration


def _mode_has_i2v_condition(mode: MultiviewValMode) -> bool:
    return mode in ("i2v", "i2v_wsm")


def _mode_has_wsm_control(mode: MultiviewValMode) -> bool:
    return mode in ("t2v_wsm", "i2v_wsm", "view_completion_wsm")


def _mode_has_view_completion(mode: MultiviewValMode) -> bool:
    return mode == "view_completion_wsm"


def _select_view_completion_indexes(
    *,
    record_name: str,
    num_views: int,
    seed: int,
    num_condition_views: int = 3,
) -> list[int]:
    """Select a stable proper subset of camera positions for a validation record."""
    if num_views < 2:
        raise ValueError(f"View-completion validation requires at least two views: got num_views={num_views}.")
    if num_condition_views < 1:
        raise ValueError(f"View-completion validation requires num_condition_views >= 1, got {num_condition_views}.")
    effective_num_condition_views = min(num_condition_views, num_views - 1)
    digest = hashlib.sha256(f"{seed}:{record_name}".encode("utf-8")).digest()
    record_seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return sorted(random.Random(record_seed).sample(range(num_views), effective_num_condition_views))


def _resize_and_center_crop_pixels(pixels: torch.Tensor, size_hw: tuple[int, int]) -> torch.Tensor:
    """Resize/crop image-like tensor pixels while preserving leading dimensions.

    Args:
        pixels: Tensor whose trailing dimensions are ``[H,W]``.
        size_hw: Target ``(H, W)``.
    """
    target_h, target_w = size_hw
    orig_h, orig_w = int(pixels.shape[-2]), int(pixels.shape[-1])
    scaling_ratio = max(target_h / orig_h, target_w / orig_w)
    resize_h = int(math.ceil(scaling_ratio * orig_h))
    resize_w = int(math.ceil(scaling_ratio * orig_w))
    resized = torchvision_F.resize(
        pixels,
        [resize_h, resize_w],
        antialias=True,
    )  # [...,resize_h,resize_w]
    return torchvision_F.center_crop(resized, [target_h, target_w])  # [...,target_h,target_w]


def _as_uint8_pixels(pixels: torch.Tensor) -> torch.Tensor:
    if pixels.dtype == torch.uint8:
        return pixels
    return pixels.round().clamp(0, 255).to(torch.uint8)  # [...]


def _load_image_pixels(path: str, size_hw: tuple[int, int]) -> torch.Tensor:
    image = easy_io.load(path, fmt="pil").convert("RGB")
    pixels = torchvision_F.pil_to_tensor(image)  # [3,H,W]
    pixels = _resize_and_center_crop_pixels(pixels, size_hw)  # [3,target_h,target_w]
    return _as_uint8_pixels(pixels).unsqueeze(1)  # [3,1,target_h,target_w]


def _load_video_pixels(path: str, size_hw: tuple[int, int], max_frames: int) -> torch.Tensor:
    frames_np, _ = easy_io.load(path)
    frames_np = np.asarray(frames_np)
    if frames_np.ndim != 4 or frames_np.shape[-1] < 3:
        raise ValueError(f"Expected video frames [T,H,W,C>=3], got shape {frames_np.shape} from {path}.")
    if frames_np.shape[0] < 1:
        raise ValueError(f"Decoded zero frames from multiview validation video: {path}")
    frames_np = frames_np[:max_frames, :, :, :3]
    frames = torch.from_numpy(frames_np).permute(0, 3, 1, 2).contiguous()  # [T,3,H,W]
    frames = _resize_and_center_crop_pixels(frames, size_hw)  # [T,3,target_h,target_w]
    return _as_uint8_pixels(frames).permute(1, 0, 2, 3).contiguous()  # [3,T,target_h,target_w]


def _load_condition_pixels(path: str, size_hw: tuple[int, int]) -> torch.Tensor:
    """Load an image condition or decode the first frame of a video condition."""
    suffix = PurePosixPath(urlparse(path).path).suffix.lower()
    if suffix in _VIDEO_PATH_SUFFIXES:
        return _load_video_pixels(path, size_hw, max_frames=1)  # [3,1,target_h,target_w]
    return _load_image_pixels(path, size_hw)  # [3,1,target_h,target_w]


def _pad_multiview_view_video(
    frames: torch.Tensor | None,
    *,
    num_frames: int,
    height: int,
    width: int,
) -> torch.Tensor:  # frames: [3,T,H,W] or None, returns [3,F,H,W]
    video = torch.full((3, num_frames, height, width), 128, dtype=torch.uint8)  # [3,F,H,W]
    if frames is None:
        return video
    if (
        frames.dim() != 4
        or int(frames.shape[0]) != 3
        or int(frames.shape[2]) != height
        or int(frames.shape[3]) != width
    ):
        raise ValueError(
            "Expected multiview frames shape [3,T,H,W] matching the requested output size, "
            f"got {tuple(frames.shape)} for H={height}, W={width}."
        )

    t_fill = min(int(frames.shape[1]), num_frames)
    if t_fill <= 0:
        return video
    video[:, :t_fill] = frames[:, :t_fill]  # [3,t_fill,H,W]
    if t_fill < num_frames:
        video[:, t_fill:] = video[:, t_fill - 1 : t_fill].expand(
            -1,
            num_frames - t_fill,
            -1,
            -1,
        )  # [3,F-t_fill,H,W]
    return video


def _build_camera_major_video(
    view_videos: list[torch.Tensor],
    *,
    device: torch.device | str,
) -> torch.Tensor:  # view_videos: list[[3,F,H,W]], returns [1,3,V*F,H,W]
    if not view_videos:
        raise ValueError("Multiview validation sampling requires at least one camera view.")
    return torch.cat(view_videos, dim=1).unsqueeze(0).to(device=device)  # [1,3,V*F,H,W]


def _resolve_resolution_hw(
    model: Any,
    *,
    resolution_hw: tuple[int, int] | list[int] | None,
    aspect_ratio: str,
) -> tuple[int, int]:
    if resolution_hw is not None:
        if len(resolution_hw) != 2:
            raise ValueError(f"resolution_hw must contain two values, got {resolution_hw!r}.")
        return (int(resolution_hw[0]), int(resolution_hw[1]))

    resolution = getattr(getattr(model, "config", None), "resolution", None)
    res_table = VIDEO_RES_SIZE_INFO.get(str(resolution)) if resolution is not None else None
    if res_table is None or aspect_ratio not in res_table:
        log.warning(
            f"[Multiview val] resolution {resolution!r} with aspect_ratio={aspect_ratio!r} "
            f"is not defined; falling back to {DEFAULT_MULTIVIEW_VAL_RESOLUTION}p."
        )
        res_table = VIDEO_RES_SIZE_INFO[DEFAULT_MULTIVIEW_VAL_RESOLUTION]
    width, height = res_table[aspect_ratio]
    return (height, width)


def _select_record_views(
    views: list[MultiviewValView],
    camera_keys: list[str] | None,
    *,
    record_name: str,
    require_canonical_cameras: bool,
) -> list[MultiviewValView]:
    if require_canonical_cameras:
        observed_camera_keys = [view.camera_key for view in views]
        seen_camera_keys: set[str] = set()
        duplicate_camera_keys: list[str] = []
        for camera_key in observed_camera_keys:
            if camera_key in seen_camera_keys and camera_key not in duplicate_camera_keys:
                duplicate_camera_keys.append(camera_key)
            seen_camera_keys.add(camera_key)
        missing_camera_keys = [camera_key for camera_key in MADS_CAMERAS if camera_key not in seen_camera_keys]
        extra_camera_keys = [camera_key for camera_key in observed_camera_keys if camera_key not in MADS_CAMERAS]
        if (
            len(observed_camera_keys) != len(MADS_CAMERAS)
            or duplicate_camera_keys
            or missing_camera_keys
            or extra_camera_keys
        ):
            raise ValueError(
                f"Fixed multiview record {record_name!r} must contain exactly the {len(MADS_CAMERAS)} canonical "
                f"MADS cameras; got count={len(observed_camera_keys)}, missing={missing_camera_keys}, "
                f"extra={extra_camera_keys}, duplicate={duplicate_camera_keys}."
            )
        if tuple(observed_camera_keys) != MADS_CAMERAS:
            raise ValueError(
                f"Fixed multiview record {record_name!r} must list views in canonical MADS camera order; "
                f"expected {MADS_CAMERAS!r}, got {tuple(observed_camera_keys)!r}."
            )
        return views

    if camera_keys is None:
        return views

    views_by_key = {view.camera_key: view for view in views}
    missing = [camera_key for camera_key in camera_keys if camera_key not in views_by_key]
    if missing:
        raise ValueError(f"Multiview val record {record_name!r} is missing camera keys: {missing}.")
    return [views_by_key[camera_key] for camera_key in camera_keys]


def _select_record_prompt_views(
    prompt: MultiviewValPrompt,
    views: list[MultiviewValView],
    selected_views: list[MultiviewValView],
) -> MultiviewValPrompt:
    """Keep stored per-camera captions aligned with selected camera views."""
    if selected_views == views:
        return prompt

    prompt_is_json_string = isinstance(prompt, str)
    if prompt_is_json_string:
        try:
            parsed_prompt = json.loads(prompt)
        except json.JSONDecodeError:
            return prompt
        if not isinstance(parsed_prompt, dict):
            return prompt
        prompt = parsed_prompt

    view_indices_by_key = {view.camera_key: view_index for view_index, view in enumerate(views)}
    selected_view_indices = [view_indices_by_key[view.camera_key] for view in selected_views]
    selected_prompt = dict(prompt)
    for field_name in ("views", "repeated_views"):
        prompt_views = prompt.get(field_name)
        if not isinstance(prompt_views, list) or len(prompt_views) != len(views):
            continue
        selected_prompt_views: list[Any] = []
        for selected_view_index, prompt_view_index in enumerate(selected_view_indices):
            prompt_view = prompt_views[prompt_view_index]
            if isinstance(prompt_view, dict):
                prompt_view = dict(prompt_view)
                if "view_index" in prompt_view:
                    prompt_view["view_index"] = selected_view_index
            selected_prompt_views.append(prompt_view)
        selected_prompt[field_name] = selected_prompt_views
    if "num_views" in selected_prompt:
        selected_prompt["num_views"] = len(selected_views)
    return json.dumps(selected_prompt) if prompt_is_json_string else selected_prompt


def _is_valid_prompt(prompt: Any) -> bool:
    return (isinstance(prompt, str) and bool(prompt.strip())) or (isinstance(prompt, dict) and bool(prompt))


def _validate_fixed_prompt_views(prompt: MultiviewValPrompt, *, record_index: int) -> None:
    if not isinstance(prompt, dict):
        return
    for field_name in ("views", "repeated_views"):
        if field_name == "repeated_views" and field_name not in prompt:
            continue
        prompt_views = prompt.get(field_name)
        if not isinstance(prompt_views, list) or len(prompt_views) != len(MADS_CAMERAS):
            observed_count = len(prompt_views) if isinstance(prompt_views, list) else None
            raise ValueError(
                f"Fixed multiview record {record_index} prompt {field_name!r} must contain exactly "
                f"{len(MADS_CAMERAS)} camera captions, got {observed_count}."
            )


def _get_multiview_val_view_captions(record: MultiviewValRecord) -> list[Caption]:
    """Extract raw per-camera captions from a fixed validation prompt."""
    prompt: MultiviewValPrompt = record.prompt
    if isinstance(prompt, str):
        try:
            parsed_prompt = json.loads(prompt)
        except json.JSONDecodeError:
            if len(record.views) == 1:
                return [prompt]
            raise ValueError(
                "Inference-aligned multiview validation requires a JSON prompt with one caption per view."
            ) from None
        if not isinstance(parsed_prompt, dict):
            raise ValueError("Inference-aligned multiview validation requires a JSON object prompt.")
        prompt = parsed_prompt

    prompt_views = prompt.get("views")
    if not isinstance(prompt_views, list) or len(prompt_views) != len(record.views):
        observed_count = len(prompt_views) if isinstance(prompt_views, list) else None
        raise ValueError(
            "Inference-aligned multiview validation requires one caption per selected camera view: "
            f"got {observed_count} captions for {len(record.views)} views."
        )

    captions: list[Caption] = []
    for prompt_view in prompt_views:
        caption = prompt_view.get("caption") if isinstance(prompt_view, dict) else prompt_view
        if not isinstance(caption, (str, dict)):
            raise ValueError(f"Unsupported multiview validation caption type: {type(caption).__name__}.")
        captions.append(caption)
    return captions


def _load_multiview_val_prompt_from_data(
    views: list[MultiviewValView],
    *,
    record_name: str,
) -> MultiviewValPrompt:
    """Load the first aligned caption chunk for every selected camera."""
    per_view_chunks: list[list[MultiviewCaptionChunk]] = []
    for view in views:
        if view.caption_path is None:
            raise ValueError(f"Multiview val record {record_name!r} camera {view.camera_key!r} has no caption_path.")
        payload = easy_io.load(view.caption_path)
        per_view_chunks.append(parse_multiview_caption_chunks(payload, source=view.caption_path))

    chunk_counts = {view.camera_key: len(chunks) for view, chunks in zip(views, per_view_chunks, strict=True)}
    if len(set(chunk_counts.values())) > 1:
        raise ValueError(
            f"Multiview val record {record_name!r} cameras disagree on their caption chunk count: {chunk_counts}."
        )
    for chunk_index, view_chunks in enumerate(zip(*per_view_chunks, strict=True)):
        spans = {(chunk.frame_start, chunk.frame_end) for chunk in view_chunks}
        if len(spans) > 1:
            camera_spans = {
                view.camera_key: (chunk.frame_start, chunk.frame_end)
                for view, chunk in zip(views, view_chunks, strict=True)
            }
            raise ValueError(
                f"Multiview val record {record_name!r} caption chunk {chunk_index} covers a different "
                f"frame span per camera: {camera_spans}."
            )

    return {
        "views": [
            {"view_index": view_index, "caption": chunks[0].prompt} for view_index, chunks in enumerate(per_view_chunks)
        ]
    }


def _append_inference_prompt_metadata(
    caption: Caption,
    *,
    resolution_hw: tuple[int, int],
    aspect_ratio: str,
    num_video_frames_per_view: int,
    fps: int,
) -> Caption:
    """Add the duration/FPS and resolution metadata used by multiview inference."""
    height, width = resolution_hw
    duration = num_video_frames_per_view / fps
    if isinstance(caption, dict):
        formatted_caption = dict(caption)
        formatted_caption.update(
            {
                "duration": f"{duration:g}s",
                "fps": float(fps),
                "resolution": {"H": height, "W": width},
                "aspect_ratio": aspect_ratio,
            }
        )
        return formatted_caption

    duration_text = DEFAULT_DURATION_TEMPLATE.format(
        duration=duration,
        fps=fps,
    )
    formatted_caption = caption.strip().rstrip(".") + ". " + duration_text
    resolution_text = DEFAULT_RESOLUTION_TEMPLATE.format(height=height, width=width)
    return formatted_caption.strip().rstrip(".") + ". " + resolution_text


def _format_multiview_val_prompt_for_inference(
    record: MultiviewValRecord,
    *,
    resolution_hw: tuple[int, int],
    aspect_ratio: str,
    num_video_frames_per_view: int,
    fps: int,
    separate_view_text_tokenization: bool,
    use_two_pass_caption_format: bool,
) -> str | list[str]:
    """Build the same camera-labeled caption payload used by multiview inference."""
    if separate_view_text_tokenization and use_two_pass_caption_format:
        raise ValueError("Separate-view text tokenization is incompatible with two-pass caption formatting.")

    raw_captions = _get_multiview_val_view_captions(record)
    if separate_view_text_tokenization:
        separate_view_captions = format_separate_view_captions(
            raw_captions,
            camera_names=[view.camera_key for view in record.views],
            add_camera_rig_prefix=True,
            camera_attributes=MADS_CAMERA_ATTRIBUTES,
        )
        captions_with_metadata = [
            _append_inference_prompt_metadata(
                caption,
                resolution_hw=resolution_hw,
                aspect_ratio=aspect_ratio,
                num_video_frames_per_view=num_video_frames_per_view,
                fps=fps,
            )
            for caption in separate_view_captions
        ]
        return [caption if isinstance(caption, str) else json.dumps(caption) for caption in captions_with_metadata]

    labeled_captions = [
        format_view_caption(
            caption=caption,
            camera_name=view.camera_key,
            view_index=view_index,
            add_view_prefix=True,
            camera_prefixes=DEFAULT_CAPTION_PREFIXES,
        )
        for view_index, (view, caption) in enumerate(zip(record.views, raw_captions, strict=True))
    ]
    prompt = format_multiview_caption(
        labeled_captions,
        use_explicit_view_format=False,
        use_two_pass_format=use_two_pass_caption_format,
    )
    prompt = _append_inference_prompt_metadata(
        prompt,
        resolution_hw=resolution_hw,
        aspect_ratio=aspect_ratio,
        num_video_frames_per_view=num_video_frames_per_view,
        fps=fps,
    )
    return prompt if isinstance(prompt, str) else json.dumps(prompt)


def _parse_multiview_val_record(
    raw_record: Any,
    record_index: int,
    *,
    prompts_path: str,
    camera_keys: list[str] | None,
    require_control: bool,
    require_canonical_cameras: bool,
    load_caption_from_data: bool,
) -> MultiviewValRecord:
    if not isinstance(raw_record, dict):
        raise ValueError(f"Multiview val record {record_index} must be a JSON object: {prompts_path}")

    prompt = raw_record.get("prompt")
    if not load_caption_from_data and not _is_valid_prompt(prompt):
        raise ValueError(f"Multiview val record {record_index} is missing a non-empty prompt: {prompts_path}")
    if require_canonical_cameras and not load_caption_from_data:
        _validate_fixed_prompt_views(prompt, record_index=record_index)

    raw_views = raw_record.get("views")
    if not isinstance(raw_views, list) or not raw_views:
        raise ValueError(f"Multiview val record {record_index} is missing non-empty views: {prompts_path}")

    views: list[MultiviewValView] = []
    for view_index, raw_view in enumerate(raw_views):
        if not isinstance(raw_view, dict):
            raise ValueError(f"Multiview val record {record_index} view {view_index} must be a JSON object.")
        camera_key = raw_view.get("camera_key")
        vision_path = raw_view.get("vision_path")
        gt_path = _optional_view_path(raw_view, "gt_path", "video_path", "rgb_path")
        control_path = _optional_view_path(raw_view, "control_path")
        caption_path = _optional_view_path(raw_view, "caption_path", "caption_source_path")
        if not isinstance(camera_key, str) or not camera_key.strip():
            raise ValueError(f"Multiview val record {record_index} view {view_index} is missing camera_key.")
        if not isinstance(vision_path, str) or not vision_path.strip():
            raise ValueError(f"Multiview val record {record_index} view {view_index} is missing vision_path.")
        if require_control and (not isinstance(control_path, str) or not control_path.strip()):
            raise ValueError(f"Multiview val record {record_index} view {view_index} is missing control_path.")
        views.append(
            MultiviewValView(
                camera_key=camera_key,
                vision_path=vision_path,
                gt_path=gt_path,
                control_path=control_path,
                caption_path=caption_path,
            )
        )

    name = raw_record.get("name")
    record_name = name if isinstance(name, str) and name.strip() else f"record_{record_index:02d}"
    selected_views = _select_record_views(
        views,
        camera_keys,
        record_name=record_name,
        require_canonical_cameras=require_canonical_cameras,
    )
    if load_caption_from_data:
        prompt = _load_multiview_val_prompt_from_data(selected_views, record_name=record_name)
    else:
        prompt = _select_record_prompt_views(prompt, views, selected_views)
    if not _is_valid_prompt(prompt):
        raise ValueError(f"Multiview val record {record_index} did not resolve a valid prompt: {prompts_path}")
    negative_prompt = raw_record.get("negative_prompt")
    sample_id = raw_record.get("sample_id")
    clip_id = raw_record.get("clip_id")
    if sample_id is not None and (not isinstance(sample_id, str) or not sample_id.strip()):
        raise ValueError(f"Multiview val record {record_index} has an invalid top-level sample_id.")
    if clip_id is not None and (not isinstance(clip_id, str) or not clip_id.strip()):
        raise ValueError(f"Multiview val record {record_index} has an invalid top-level clip_id.")
    return MultiviewValRecord(
        name=record_name,
        prompt=prompt,
        negative_prompt=negative_prompt if isinstance(negative_prompt, str) and negative_prompt.strip() else None,
        views=selected_views,
        sample_id=sample_id,
        clip_id=clip_id,
    )


def load_multiview_val_records(
    prompts_path: str,
    *,
    num_prompts: int,
    prompt_indices: list[int] | None = None,
    camera_keys: list[str] | None = None,
    require_control: bool = False,
    expected_record_count: int | None = None,
    require_canonical_cameras: bool = False,
    load_caption_from_data: bool = False,
) -> list[MultiviewValRecord]:
    if expected_record_count is not None and expected_record_count < 1:
        raise ValueError(f"expected_record_count must be positive, got {expected_record_count}.")
    strict_camera_contract = expected_record_count is not None or require_canonical_cameras
    if strict_camera_contract and camera_keys is not None and tuple(camera_keys) != MADS_CAMERAS:
        raise ValueError(
            "Fixed multiview camera_keys must match canonical MADS_CAMERAS in canonical order; "
            f"expected {MADS_CAMERAS!r}, got {tuple(camera_keys)!r}."
        )
    raw_records = easy_io.load(prompts_path, file_format="jsonl")
    if not isinstance(raw_records, list):
        raise ValueError(f"Multiview val prompts must be a JSONL list, got {type(raw_records).__name__}.")
    if expected_record_count is not None and len(raw_records) != expected_record_count:
        raise ValueError(
            f"Expected exactly {expected_record_count} raw multiview records in {prompts_path}, got {len(raw_records)}."
        )

    if prompt_indices is not None:
        if not prompt_indices:
            raise ValueError("Multiview val prompt_indices must be non-empty when provided.")
        selected_indices = list(prompt_indices)
    else:
        selected_indices = list(range(min(num_prompts, len(raw_records))))

    records: list[MultiviewValRecord] = []
    for record_index in selected_indices:
        if record_index < 0 or record_index >= len(raw_records):
            raise ValueError(
                f"Multiview val prompt index {record_index} is out of range for {len(raw_records)} records."
            )
        records.append(
            _parse_multiview_val_record(
                raw_records[record_index],
                record_index,
                prompts_path=prompts_path,
                camera_keys=camera_keys,
                require_control=require_control,
                require_canonical_cameras=strict_camera_contract,
                load_caption_from_data=load_caption_from_data,
            )
        )

    if not records:
        raise ValueError(f"Multiview val prompts file has no usable records: {prompts_path}")
    if expected_record_count is not None and len(records) != expected_record_count:
        raise ValueError(
            f"Expected exactly {expected_record_count} selected multiview records from {prompts_path}, "
            f"got {len(records)}."
        )
    if expected_record_count is not None:
        stable_sample_ids = [record.stable_sample_id for record in records]
        if len(set(stable_sample_ids)) != len(stable_sample_ids):
            raise ValueError(f"Fixed multiview records must have unique stable sample IDs: {stable_sample_ids}.")
    return records


def build_multiview_val_prompt_batch(
    record: MultiviewValRecord,
    model: Any,
    *,
    mode: MultiviewValMode,
    condition_frames: list[torch.Tensor | None],
    control_frames: list[torch.Tensor] | None,
    condition_view_indexes: list[int] | None = None,
    resolution_hw: tuple[int, int],
    num_video_frames_per_view: int,
    fps: int,
    device: torch.device | str,
    aspect_ratio: str = DEFAULT_MULTIVIEW_VAL_ASPECT_RATIO,
    use_inference_prompt_contract: bool = False,
    separate_view_text_tokenization: bool = False,
    use_two_pass_caption_format: bool = False,
) -> dict[str, Any]:
    sample_n_views = len(record.views)
    if sample_n_views < 1:
        raise ValueError("Multiview validation record must contain at least one view.")
    has_i2v_condition = _mode_has_i2v_condition(mode)
    has_wsm_control = _mode_has_wsm_control(mode)
    has_view_completion = _mode_has_view_completion(mode)
    if (has_i2v_condition or has_view_completion) and len(condition_frames) != sample_n_views:
        raise ValueError(f"Expected {sample_n_views} condition frames, got {len(condition_frames)}.")
    condition_view_indexes = list(condition_view_indexes or [])
    if has_view_completion:
        if len(condition_view_indexes) != len(set(condition_view_indexes)):
            raise ValueError(f"condition_view_indexes must be unique, got {condition_view_indexes}.")
        if not condition_view_indexes or len(condition_view_indexes) >= sample_n_views:
            raise ValueError(
                "View-completion validation requires a non-empty proper subset of condition views, "
                f"got {condition_view_indexes} for {sample_n_views} views."
            )
        if any(index < 0 or index >= sample_n_views for index in condition_view_indexes):
            raise ValueError(f"condition_view_indexes must be in [0, {sample_n_views}), got {condition_view_indexes}.")
    elif condition_view_indexes:
        raise ValueError(f"condition_view_indexes are supported only in view_completion_wsm mode, got {mode!r}.")

    height, width = resolution_hw
    target_source_frames = (
        condition_frames if has_i2v_condition or has_view_completion else [None for _ in record.views]
    )
    target_view_videos = [
        _pad_multiview_view_video(
            frames,
            num_frames=num_video_frames_per_view,
            height=height,
            width=width,
        )
        for frames in target_source_frames
    ]  # list[[3,F,H,W]]
    target_video = _build_camera_major_video(target_view_videos, device=device)  # [1,3,V*F,H,W]

    video_items = [target_video]
    if has_wsm_control:
        if control_frames is None or len(control_frames) != sample_n_views:
            actual_count = 0 if control_frames is None else len(control_frames)
            raise ValueError(f"Expected {sample_n_views} WSM control videos, got {actual_count}.")
        control_view_videos = [
            _pad_multiview_view_video(
                frames,
                num_frames=num_video_frames_per_view,
                height=height,
                width=width,
            )
            for frames in control_frames
        ]  # list[[3,F,H,W]]
        control_video = _build_camera_major_video(control_view_videos, device=device)  # [1,3,V*F,H,W]
        video_items = [control_video, target_video]

    sequence_plan = SequencePlan(
        has_text=True,
        has_vision=True,
        condition_frame_indexes_vision=[0] if has_i2v_condition else [],
        condition_view_indexes_vision=condition_view_indexes if has_view_completion else [],
        share_vision_temporal_positions=True,
    )
    size = torch.tensor([[height, width, height, width]], dtype=torch.float32, device=device)  # [1,4]
    flat_num_frames = sample_n_views * num_video_frames_per_view
    batch: dict[str, Any] = {
        "dataset_name": "video_transfer" if has_wsm_control else "video_data",
        getattr(model, "input_video_key", "video"): video_items,
        "image_size": [size] * len(video_items),
        "num_frames": torch.tensor([flat_num_frames], dtype=torch.int64, device=device),  # [B]
        "sample_n_views": torch.tensor([sample_n_views], dtype=torch.int64, device=device),  # [B]
        "num_video_frames_per_view": torch.tensor(
            [num_video_frames_per_view],
            dtype=torch.int64,
            device=device,
        ),  # [B]
        "enable_per_camera_vae_encoding": True,
        "sequence_plan": [sequence_plan],
        "fps": torch.tensor([float(fps)], dtype=torch.float32, device=device),  # [B]
        "conditioning_fps": torch.tensor([float(fps)], dtype=torch.float32, device=device),  # [B]
    }

    if all(view.camera_key in MADS_CAMERA_VIEW_MAPPING for view in record.views):
        batch["view_indices_selection"] = torch.tensor(
            [[MADS_CAMERA_VIEW_MAPPING[view.camera_key] for view in record.views]], dtype=torch.long, device=device
        )  # [B,V]

    caption_key = getattr(model, "input_caption_key", "caption")
    if use_inference_prompt_contract:
        prompt: MultiviewValPrompt | list[str] = _format_multiview_val_prompt_for_inference(
            record,
            resolution_hw=resolution_hw,
            aspect_ratio=aspect_ratio,
            num_video_frames_per_view=num_video_frames_per_view,
            fps=fps,
            separate_view_text_tokenization=separate_view_text_tokenization,
            use_two_pass_caption_format=use_two_pass_caption_format,
        )
    elif use_two_pass_caption_format:
        prompt = add_two_pass_multiview_caption(record.prompt)
    else:
        prompt = record.prompt
    batch[caption_key] = [prompt]
    if caption_key != "caption":
        batch["caption"] = [prompt]
    if record.negative_prompt is not None:
        batch[f"neg_{caption_key}"] = [record.negative_prompt]

    if has_wsm_control:
        batch["system_prompt"] = (
            _SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER if use_inference_prompt_contract else _SYSTEM_PROMPT_TRANSFER
        )
        batch["num_vision_items_per_sample"] = [len(video_items)]
        batch["control_weights"] = [[1.0]]
    return batch


class EveryNDrawMultiviewValSample(EveryNDrawSample):
    """Sample a fixed multiview validation set from JSONL records.

    The callback mirrors the fixed-prompt distilled sampling design, but builds
    camera-major multiview batches so the sampling path matches multiview
    inference and training-time visualization.
    """

    def draws_training_samples_between(self, start: int, stop: int) -> bool:
        """Draws a fixed JSONL validation set, not the training batch (``trainer.sample_only`` has nothing to give it)."""
        del start, stop
        return False

    def __init__(
        self,
        every_n: int,
        step_size: int = 1,
        mode: MultiviewValMode = "i2v",
        val_prompts_path: str = DEFAULT_MULTIVIEW_VAL_PROMPTS_PATH,
        num_prompts: int = 4,
        prompt_indices: list[int] | None = None,
        camera_keys: list[str] | None = None,
        resolution_hw: tuple[int, int] | list[int] | None = None,
        aspect_ratio: str = DEFAULT_MULTIVIEW_VAL_ASPECT_RATIO,
        num_video_frames_per_view: int = DEFAULT_MULTIVIEW_VAL_NUM_FRAMES_PER_VIEW,
        n_viz_sample: int = 1,
        n_sample_to_save: int = 128,
        num_sampling_step: int = 35,
        guidance: list[float] = [3.0],
        n_sigmas_for_x0_prediction: int = 4,
        save_s3: bool = True,
        save_local: bool = False,
        is_ema: bool = False,
        use_negative_prompt: bool = False,
        prompt_type: str = "t5_xxl",
        fps: int = DEFAULT_MULTIVIEW_VAL_FPS,
        run_at_start: bool = False,
        wandb_log_image_size: int = 2048,
        use_inference_prompt_contract: bool = False,
        separate_view_text_tokenization: bool = False,
        load_caption_from_data: bool = False,
        use_two_pass_caption_format: bool = False,
        expected_record_count: int | None = None,
        fixed_seed_base: int | None = None,
        artifact_program: str | None = None,
        artifact_run_name: str | None = None,
        artifact_split: MultiviewArtifactSplit | None = None,
        require_canonical_cameras: bool | None = None,
        view_completion_seed: int = 0,
        view_completion_num_condition_views: int = 3,
        optimize_raw_pixel_memory: bool = False,
    ) -> None:
        if optimize_raw_pixel_memory:
            raise RuntimeError(
                "Multiview raw-pixel memory optimization is not supported by the validation sampling callback."
            )
        super().__init__(
            every_n=every_n,
            step_size=step_size,
            n_viz_sample=n_viz_sample,
            n_sample_to_save=n_sample_to_save,
            num_sampling_step=num_sampling_step,
            guidance=guidance,
            do_x0_prediction=False,
            n_sigmas_for_x0_prediction=n_sigmas_for_x0_prediction,
            save_s3=save_s3,
            save_local=save_local,
            is_ema=is_ema,
            use_negative_prompt=use_negative_prompt,
            prompt_type=prompt_type,
            fps=fps,
            run_at_start=run_at_start,
            wandb_log_image_size=wandb_log_image_size,
        )
        if mode not in _MULTIVIEW_VAL_MODES:
            raise ValueError(f"mode must be one of {_MULTIVIEW_VAL_MODES}, got {mode!r}.")
        if num_video_frames_per_view < 1:
            raise ValueError(f"num_video_frames_per_view must be positive, got {num_video_frames_per_view}.")
        if expected_record_count is not None and expected_record_count < 1:
            raise ValueError(f"expected_record_count must be positive, got {expected_record_count}.")
        if load_caption_from_data and not use_inference_prompt_contract:
            raise ValueError("load_caption_from_data requires use_inference_prompt_contract=True.")
        if fixed_seed_base is not None and fixed_seed_base < 0:
            raise ValueError(f"fixed_seed_base must be non-negative, got {fixed_seed_base}.")
        artifact_contract_enabled = any(
            value is not None for value in (artifact_program, artifact_run_name, artifact_split)
        )
        if artifact_contract_enabled and (artifact_program is None or artifact_split is None):
            raise ValueError("artifact_program and artifact_split must be set together.")
        if artifact_split is not None and artifact_split not in _MULTIVIEW_ARTIFACT_SPLITS:
            raise ValueError(f"artifact_split must be one of {_MULTIVIEW_ARTIFACT_SPLITS}, got {artifact_split!r}.")
        if artifact_program is not None:
            _validate_artifact_component(artifact_program, field_name="artifact_program")
        if artifact_run_name is not None:
            _validate_artifact_component(artifact_run_name, field_name="artifact_run_name")
        if view_completion_num_condition_views < 1:
            raise ValueError(
                f"view_completion_num_condition_views must be positive, got {view_completion_num_condition_views}."
            )

        self.mode: MultiviewValMode = mode
        self.val_prompts_path = val_prompts_path
        self.num_prompts = num_prompts
        self.prompt_indices = list(prompt_indices) if prompt_indices is not None else None
        self.camera_keys = list(camera_keys) if camera_keys is not None else None
        self.resolution_hw = resolution_hw
        self.aspect_ratio = aspect_ratio
        self.num_video_frames_per_view = num_video_frames_per_view
        self.use_inference_prompt_contract: bool = use_inference_prompt_contract
        self.separate_view_text_tokenization: bool = separate_view_text_tokenization
        self.load_caption_from_data: bool = load_caption_from_data
        self.use_two_pass_caption_format: bool = use_two_pass_caption_format
        self.expected_record_count: int | None = expected_record_count
        self.fixed_seed_base: int | None = fixed_seed_base
        self.artifact_program: str | None = artifact_program
        self.artifact_run_name: str | None = artifact_run_name
        self.artifact_split: MultiviewArtifactSplit | None = artifact_split
        self.require_canonical_cameras: bool = (
            artifact_program is not None if require_canonical_cameras is None else require_canonical_cameras
        )
        self._resolved_artifact_run_name: str | None = artifact_run_name
        self.manifest_sha256: str | None = None
        self.view_completion_seed: int = view_completion_seed
        self.view_completion_num_condition_views: int = view_completion_num_condition_views
        self.val_records: list[MultiviewValRecord] = []
        self._condition_cache: dict[tuple[str, tuple[int, int]], torch.Tensor] = {}
        self._video_cache: dict[tuple[str, tuple[int, int], int], torch.Tensor] = {}

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        super().on_train_start(model, iteration)
        self._load_val_records()

    def _load_val_records(self) -> None:
        """Load and validate fixed records before their first sampling call."""
        if self.artifact_program is not None:
            run_name = self.artifact_run_name or str(self.config.job.name)
            self._resolved_artifact_run_name = _validate_artifact_component(
                run_name,
                field_name="artifact_run_name",
            )
            self.manifest_sha256 = hashlib.sha256(_read_manifest_bytes(self.val_prompts_path)).hexdigest()
        self.val_records = load_multiview_val_records(
            self.val_prompts_path,
            num_prompts=self.num_prompts,
            prompt_indices=self.prompt_indices,
            camera_keys=self.camera_keys,
            require_control=_mode_has_wsm_control(self.mode),
            expected_record_count=self.expected_record_count,
            require_canonical_cameras=self.require_canonical_cameras,
            load_caption_from_data=self.load_caption_from_data,
        )
        if self.artifact_program is not None:
            for record in self.val_records:
                if record.sample_id is None and record.clip_id is None:
                    raise ValueError(
                        f"Fixed multiview record {record.name!r} must preserve a top-level sample_id or clip_id."
                    )
                _validate_artifact_component(record.stable_sample_id, field_name="record stable_sample_id")
        artifact_split = self.artifact_split or "val"
        log.info(
            f"Registered {len(self.val_records)} fixed multiview {self.mode} {artifact_split} records from "
            f"{self.val_prompts_path}."
        )

    def _model_device(self, model: Any) -> torch.device | str:
        tensor_kwargs = getattr(model, "tensor_kwargs", None)
        if isinstance(tensor_kwargs, dict) and "device" in tensor_kwargs:
            return tensor_kwargs["device"]
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _get_condition_frames(
        self,
        record: MultiviewValRecord,
        size_hw: tuple[int, int],
    ) -> list[torch.Tensor]:  # returns list[[3,1,H,W]]
        condition_frames: list[torch.Tensor] = []
        for view in record.views:
            cache_key = (view.vision_path, size_hw)
            if cache_key not in self._condition_cache:
                self._condition_cache[cache_key] = _load_condition_pixels(
                    view.vision_path,
                    size_hw,
                )  # [3,1,H,W]
            condition_frames.append(self._condition_cache[cache_key].clone())  # [3,1,H,W]
        return condition_frames

    def _get_gt_frames(
        self,
        record: MultiviewValRecord,
        size_hw: tuple[int, int],
    ) -> list[torch.Tensor]:  # returns list[[3,T,H,W]]
        gt_frames: list[torch.Tensor] = []
        for view in record.views:
            gt_path = view.gt_path or _derive_gt_path_from_condition_path(view.vision_path)
            if gt_path is None:
                raise ValueError(
                    f"Multiview val record {record.name!r} view {view.camera_key!r} has no gt_path, "
                    "and one could not be derived from vision_path."
                )
            gt_path = _normalize_gt_path(gt_path)
            cache_key = (gt_path, size_hw, self.num_video_frames_per_view)
            if cache_key not in self._video_cache:
                frames = _load_video_pixels(
                    gt_path,
                    size_hw,
                    self.num_video_frames_per_view,
                )  # [3,T,H,W]
                if frames.shape[1] < self.num_video_frames_per_view:
                    raise ValueError(
                        "Multiview view-completion validation GT video is shorter than the requested clip: "
                        f"record={record.name!r}, camera={view.camera_key!r}, frames={frames.shape[1]}, "
                        f"requested={self.num_video_frames_per_view}."
                    )
                self._video_cache[cache_key] = frames
            gt_frames.append(self._video_cache[cache_key].clone())  # [3,T,H,W]
        return gt_frames

    def _get_control_frames(
        self,
        record: MultiviewValRecord,
        size_hw: tuple[int, int],
    ) -> list[torch.Tensor] | None:  # returns list[[3,T,H,W]] or None
        if not _mode_has_wsm_control(self.mode):
            return None

        control_frames: list[torch.Tensor] = []
        for view in record.views:
            if view.control_path is None:
                raise ValueError(
                    f"Multiview WSM val record {record.name!r} view {view.camera_key!r} has no control_path."
                )
            cache_key = (view.control_path, size_hw, self.num_video_frames_per_view)
            if cache_key not in self._video_cache:
                self._video_cache[cache_key] = _load_video_pixels(
                    view.control_path,
                    size_hw,
                    self.num_video_frames_per_view,
                )  # [3,T,H,W]
            control_frames.append(self._video_cache[cache_key].clone())  # [3,T,H,W]
        return control_frames

    def _make_prompt_batch(self, record: MultiviewValRecord, model: Any) -> dict[str, Any]:
        resolution_hw = _resolve_resolution_hw(model, resolution_hw=self.resolution_hw, aspect_ratio=self.aspect_ratio)
        condition_view_indexes: list[int] = []
        if _mode_has_view_completion(self.mode):
            condition_view_indexes = _select_view_completion_indexes(
                record_name=record.name,
                num_views=len(record.views),
                seed=self.view_completion_seed,
                num_condition_views=self.view_completion_num_condition_views,
            )
            gt_frames = self._get_gt_frames(record, resolution_hw)
            condition_frames = [
                frames if view_index in condition_view_indexes else None for view_index, frames in enumerate(gt_frames)
            ]  # list[[3,T,H,W] or None]
        elif _mode_has_i2v_condition(self.mode):
            condition_frames = self._get_condition_frames(record, resolution_hw)  # list[[3,1,H,W]]
        else:
            condition_frames = []
        control_frames = self._get_control_frames(record, resolution_hw)  # list[[3,T,H,W]] or None
        return build_multiview_val_prompt_batch(
            record,
            model,
            mode=self.mode,
            condition_frames=condition_frames,
            control_frames=control_frames,
            condition_view_indexes=condition_view_indexes,
            resolution_hw=resolution_hw,
            num_video_frames_per_view=self.num_video_frames_per_view,
            fps=self.fps,
            device=self._model_device(model),
            aspect_ratio=self.aspect_ratio,
            use_inference_prompt_contract=self.use_inference_prompt_contract,
            separate_view_text_tokenization=self.separate_view_text_tokenization,
            use_two_pass_caption_format=self.use_two_pass_caption_format,
        )

    def _generate_vision_sample(
        self,
        model: Any,
        prompt_batch: dict[str, Any],
        *,
        guidance: float,
        has_negative_prompt: bool,
        seed: int,
    ) -> torch.Tensor:
        """Generate one latent sample while keeping the display path overridable."""
        sample = self.trainer.executor.generate_samples_from_batch(
            prompt_batch,
            guidance=guidance,
            n_sample=1,
            num_steps=self.num_sampling_step,
            has_negative_prompt=has_negative_prompt,
            seed=[seed],
        )
        sample_vision = sample["vision"]
        if len(sample_vision) != 1:
            raise ValueError(f"Expected one generated vision tensor, got {len(sample_vision)}.")
        return sample_vision[0]  # [1,C,V*T_latent,H,W] or [C,V*T_latent,H,W]

    def _sample_seed(self, *, iteration: int, record_index: int, guidance_index: int) -> int:
        seed_base = iteration if self.fixed_seed_base is None else self.fixed_seed_base
        return seed_base + record_index * len(self.guidance) + guidance_index

    def _fixed_artifact_directory(
        self,
        *,
        record: MultiviewValRecord,
        iteration: int,
    ) -> str | None:
        if self.artifact_program is None:
            return None
        if self.artifact_split is None or self._resolved_artifact_run_name is None:
            raise RuntimeError("Fixed visualization artifact identity was not resolved in on_train_start().")
        if iteration < 0 or iteration > 99_999_999:
            raise ValueError(f"Fixed visualization iteration must fit exactly eight digits, got {iteration}.")
        sample_id = _validate_artifact_component(record.stable_sample_id, field_name="record stable_sample_id")
        return (
            f"{self.artifact_program}/{self._resolved_artifact_run_name}/{self.artifact_split}/{sample_id}/"
            f"step_{iteration:08d}"
        )

    def _save_fixed_artifact_metadata(
        self,
        *,
        record: MultiviewValRecord,
        iteration: int,
        seeds: list[int],
        artifact_directory: str | None,
        comparison_extension: str,
    ) -> None:
        if artifact_directory is None:
            return
        if self.manifest_sha256 is None:
            raise RuntimeError("Fixed visualization manifest SHA-256 was not resolved in on_train_start().")
        payload: dict[str, Any] = {
            "schema_version": 1,
            "callback": self.name,
            "program": self.artifact_program,
            "run_name": self._resolved_artifact_run_name,
            "split": self.artifact_split,
            "sample_id": record.stable_sample_id,
            "manifest_sample_id": record.sample_id,
            "clip_id": record.clip_id,
            "record_name": record.name,
            "step": iteration,
            "step_label": f"step_{iteration:08d}",
            "manifest_path": self.val_prompts_path,
            "manifest_sha256": self.manifest_sha256,
            "mode": self.mode,
            "guidance": [float(value) for value in self.guidance],
            "seeds": seeds,
            "num_sampling_step": self.num_sampling_step,
            "sampler_mode": getattr(self, "sampler_mode", None),
            "distilled_num_steps": getattr(self, "distilled_num_steps", None),
            "comparison_artifact": f"{artifact_directory}/comparison{comparison_extension}",
        }
        if self._should_save_to_s3():
            easy_io.dump(
                payload,
                f"s3://rundir/{self.name}/{artifact_directory}/metadata.json",
            )
        if self._should_save_local():
            metadata_path = f"{self.local_dir}/{artifact_directory}/metadata.json"
            os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
            easy_io.dump(payload, metadata_path)

    def _sample_one_record(
        self,
        model: Any,
        record: MultiviewValRecord,
        prompt_batch: dict[str, Any],
        *,
        iteration: int,
        record_index: int,
        tag: str,
    ) -> WandbMedia | None:
        has_i2v_condition = _mode_has_i2v_condition(self.mode)
        has_wsm_control = _mode_has_wsm_control(self.mode)
        has_view_completion = _mode_has_view_completion(self.mode)
        metadata = MultiviewTransferMetadata(
            num_vision_items=2 if has_wsm_control else 1,
            sample_n_views=len(record.views),
            num_video_frames_per_view=self.num_video_frames_per_view,
        )
        has_negative_prompt = self.use_negative_prompt and record.negative_prompt is not None
        generated_latents: list[torch.Tensor] = []
        seeds: list[int] = []
        for guidance_index, guidance in enumerate(self.guidance):
            seed = self._sample_seed(
                iteration=iteration,
                record_index=record_index,
                guidance_index=guidance_index,
            )
            seeds.append(seed)
            generated_latent = self._generate_vision_sample(
                model,
                prompt_batch,
                guidance=guidance,
                has_negative_prompt=has_negative_prompt,
                seed=seed,
            )
            if self._should_materialize_sample():
                generated_latents.append(generated_latent.clone())  # [1,C,V*T_latent,H,W] or [C,V*T_latent,H,W]

        media: WandbMedia | None = None
        if self._should_materialize_sample():
            video_key = getattr(model, "input_video_key", "video")
            video_items = prompt_batch[video_key]
            target_video = video_items[-1]  # [1,3,V*F,H,W]
            height, width = int(target_video.shape[-2]), int(target_video.shape[-1])
            rows: list[torch.Tensor] = []
            row_labels: list[str] = []
            if has_wsm_control:
                control_row = _prepare_multiview_video_for_visualization(
                    video_items[0],
                    metadata.sample_n_views,
                    metadata.num_video_frames_per_view,
                )  # [V,C,F,H,W] or None
                if control_row is None:
                    raise ValueError(f"Unable to split WSM control row for multiview val record {record.name!r}.")
                rows.append(control_row)
                row_labels.append("control")
            gt_view_videos = [
                _pad_multiview_view_video(
                    frames,
                    num_frames=self.num_video_frames_per_view,
                    height=height,
                    width=width,
                )
                for frames in self._get_gt_frames(record, (height, width))
            ]  # list[[3,F,H,W]]
            gt_video = _build_camera_major_video(gt_view_videos, device="cpu")  # [1,3,V*F,H,W]
            gt_row = _prepare_multiview_video_for_visualization(
                gt_video,
                metadata.sample_n_views,
                metadata.num_video_frames_per_view,
            )  # [V,C,F,H,W] or None
            if gt_row is None:
                raise ValueError(f"Unable to split GT row for multiview val record {record.name!r}.")
            rows.append(gt_row)
            row_labels.append("GT")
            if has_i2v_condition or has_view_completion:
                condition_row = _prepare_multiview_video_for_visualization(
                    target_video,
                    metadata.sample_n_views,
                    metadata.num_video_frames_per_view,
                )  # [V,C,F,H,W] or None
                if condition_row is None:
                    raise ValueError(f"Unable to split RGB condition row for multiview val record {record.name!r}.")
                rows.append(condition_row)
                row_labels.append("known RGB mask" if has_view_completion else "1st fr cond")

            for generated_latent in generated_latents:
                generated_row = _decode_transfer_display_row(
                    model,
                    generated_latent,
                    prompt_batch,
                    metadata,
                )  # [V,C,F,H,W] or None
                if generated_row is None:
                    raise ValueError(f"Unable to split generated row for multiview val record {record.name!r}.")
                rows.append(generated_row)
                row_labels.append("gen")

            row_shapes = _mismatched_row_shapes(rows)
            if row_shapes is not None:
                raise ValueError(f"Multiview val rows have inconsistent shapes: {row_shapes}")

            artifact_directory = self._fixed_artifact_directory(record=record, iteration=iteration)
            if artifact_directory is None:
                record_name = _safe_artifact_name(record.name, f"record_{record_index:02d}")
                base_fp_wo_ext = (
                    f"Iter{iteration:09d}/{tag}_ReplicateID{self.data_parallel_id:04d}_"
                    f"Val_{record_index:02d}_{record_name}_Iter{iteration:09d}"
                )
            else:
                base_fp_wo_ext = f"{artifact_directory}/comparison"
            media = self._run_save_labeled_multiview_rows(
                rows,
                row_labels,
                base_fp_wo_ext,
                wandb_clip_preview="frames",
            )
            self._save_fixed_artifact_metadata(
                record=record,
                iteration=iteration,
                seeds=seeds,
                artifact_directory=artifact_directory,
                comparison_extension=".jpg" if rows[0].shape[2] == 1 else ".mp4",
            )

        self._barrier_after_transfer_materialize()
        return media

    @torch.no_grad()
    @timer("EveryNDrawMultiviewValSample: sample fixed multiview val records.")
    def sample_val_prompts(
        self,
        trainer: Any,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: Any,
        loss: Any,
        iteration: int,
    ) -> dict[str, WandbMedia]:
        if not self.val_records:
            log.warning("Skipping fixed multiview val sampling because no records are registered.")
            return {}

        tag = "ema" if self.is_ema else "reg"
        artifact_split = self.artifact_split or "val"
        media_by_record: dict[str, WandbMedia] = {}
        for record_index, record in enumerate(self.val_records):
            prompt_batch = self._make_prompt_batch(record, model)
            log.info(
                f"Generating fixed multiview {self.mode} {artifact_split} record {record_index}: "
                f"{record.name} ({len(record.views)} views)."
            )
            media = self._sample_one_record(
                model,
                record,
                prompt_batch,
                iteration=iteration,
                record_index=record_index,
                tag=tag,
            )
            if media is not None:
                if self.artifact_split is None:
                    record_key = f"val_{record_index:02d}_{_safe_artifact_name(record.name, 'record')}"
                else:
                    sample_id = _safe_artifact_name(record.stable_sample_id, f"record_{record_index:02d}")
                    record_key = f"{self.artifact_split}_{record_index:02d}_{sample_id}"
                media_by_record[record_key] = media
            del prompt_batch
            torch.cuda.empty_cache()
        return media_by_record

    @torch.no_grad()
    def every_n_impl(
        self,
        trainer: Any,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: Any,
        loss: Any,
        iteration: int,
    ) -> None:
        if self.is_ema:
            if not model.config.ema.enabled:
                return
            context = partial(model.ema_scope, "every_n_multiview_val_sampling")
        else:
            context = nullcontext

        with _sampling_observation_scope(model), context():
            media_by_record = self.sample_val_prompts(trainer, model, data_batch, output_batch, loss, iteration)
            if dist.is_available() and dist.is_initialized():
                dist.barrier()

        if distributed.is_rank0() and wandb.run:
            sample_counter = getattr(trainer, "sample_counter", iteration)
            tag = "ema" if self.is_ema else "reg"
            artifact_split = self.artifact_split or "val"
            info: dict[str, Any] = {
                "trainer/global_step": iteration,
                "sample_counter": sample_counter,
            }
            for record_key, media in media_by_record.items():
                _add_wandb_media(
                    info,
                    f"{self.name}/{tag}_{record_key}",
                    media,
                    f"{sample_counter}, fixed multiview {self.mode} {artifact_split}",
                )
            wandb.log(info, step=_monotonic_wandb_step(iteration))

        torch.cuda.empty_cache()

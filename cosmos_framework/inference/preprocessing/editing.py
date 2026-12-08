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

"""Editing source loaders and system prompts for image and video editing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cosmos_framework.data.generator.processors.image_resize import (
    get_max_pixels_resized_size,
    resize_pil_image,
)
from cosmos_framework.data.reasoner.processors.qwen3_vl import _SYSTEM_PROMPT_IMAGE_EDITING
from cosmos_framework.inference.preprocessing.images import load_conditioning_image

if TYPE_CHECKING:
    from cosmos_framework.data.decoders.torchcodec_video import VideoMetadata

SYSTEM_PROMPT_IMAGE_EDITING = _SYSTEM_PROMPT_IMAGE_EDITING
# legacy: projects/cosmos3/cosmos3/datasets/augmentors/text_tokenizer.py:_SYSTEM_PROMPT_VIDEO_EDITING
SYSTEM_PROMPT_VIDEO_EDITING = "You are a helpful assistant who will edit videos based on the user's instructions."


def resolve_image_edit_system_prompt(system_prompt: str | None) -> str | None:
    """``None`` selects the image-editing default, ``""`` disables the system prompt, any other value is used as is."""
    return SYSTEM_PROMPT_IMAGE_EDITING if system_prompt is None else system_prompt or None


def pil_to_conditioning_frames(pil_img: Image.Image) -> tuple[torch.Tensor, int, int]:
    """Convert a PIL image to a conditioning tensor in [-1, 1] and return (frames, h, w)."""
    w, h = pil_img.size
    img_tensor = torch.from_numpy(np.array(pil_img)).permute(2, 0, 1).float()  # [3,H,W]
    return (img_tensor / 127.5 - 1.0).unsqueeze(1), h, w  # [3,1,H,W]


def load_image_edit_source(
    image_path: Path,
    *,
    max_pixels: int,
    padding_constant: int,
    vision_size: tuple[int, int] | None,
) -> tuple[torch.Tensor, int, int]:
    """Load an image-editing source as ``(frames, h, w)``: the ``vision_size`` bucket, else native under ``max_pixels``."""
    if vision_size is not None:
        w, h = vision_size
        return load_conditioning_image(image_path, target_h=h, target_w=w), h, w
    pil_img = Image.open(image_path).convert("RGB")
    return pil_to_conditioning_frames(
        resize_pil_image(pil_img, max_pixels=max_pixels, padding_constant=padding_constant)
    )


def valid_video_frame_count(available_frames: int, max_num_frames: int) -> int:
    """Return the largest positive Wan-compatible ``4N+1`` frame count."""
    capped = min(available_frames, max_num_frames)
    if capped < 1:
        return 0
    return 1 + 4 * ((capped - 1) // 4)


def aligned_frame_indices(metadata: VideoMetadata, target_fps: float, num_frames: int) -> list[int]:
    """Map a shared target-FPS timeline to nearest source-frame indices."""
    if target_fps <= 0 or metadata.average_fps <= 0:
        raise ValueError("FPS values must be positive")
    indices = [round(frame_index * metadata.average_fps / target_fps) for frame_index in range(num_frames)]
    return [min(max(index, 0), metadata.num_frames - 1) for index in indices]


def resolve_multiview_editing_frames(
    views: Sequence[Any], *, fps: float, max_num_frames: int
) -> tuple[int, dict[str, list[int]]]:
    """Return the common length and source indices, capped to the shortest clip (legacy ``cosmos3/editing.py``).

    Frame i in each selected source corresponds to output frame i. Sources use their nominal media clock, as in
    single-view editing; synchronized AV clips must start at the same scene timestamp. ``views`` are the request's
    ``multiview.views`` (``camera_key`` + ``vision_path``).
    """
    from cosmos_framework.data.decoders.torchcodec_video import probe_video

    if fps <= 0 or not views:
        raise ValueError("Editing requires positive FPS and at least one source camera.")
    metadata = []
    for view in views:
        if view.vision_path is None:
            raise ValueError(f"Editing requires a source video for camera {view.camera_key}.")
        info = probe_video(view.vision_path, device="cpu", include_dimensions=True)
        if info.average_fps <= 0 or info.num_frames < 1:
            raise ValueError(f"Invalid editing-source timing for camera {view.camera_key}.")
        metadata.append(info)
    available = min(math.floor(info.num_frames / info.average_fps * fps) for info in metadata)
    num_frames = valid_video_frame_count(available, max_num_frames)
    if num_frames < 5:
        raise ValueError("Multiview editing requires at least five aligned source frames per camera.")
    selections = {
        view.camera_key: aligned_frame_indices(info, target_fps=fps, num_frames=num_frames)
        for view, info in zip(views, metadata, strict=True)
    }
    return num_frames, selections


def load_multiview_editing_source(
    video_path: Path, *, frame_indices: list[int], target_h: int, target_w: int
) -> torch.Tensor:  # returns [3,T,target_h,target_w], uint8
    """Decode selected frames into the raw-pixel format used by multiview training (legacy ``vision.py``)."""
    from cosmos_framework.data.decoders.torchcodec_video import decode_frames_tchw_uint8
    from cosmos_framework.inference.preprocessing.images import _resize_and_center_crop
    from cosmos_framework.runtime.device import host_threads_per_local_rank

    frames, _ = decode_frames_tchw_uint8(
        video_path, frame_indices, num_threads=host_threads_per_local_rank(), device="cpu"
    )  # [T,3,H,W]
    resized = _resize_and_center_crop(frames.float(), target_h, target_w)  # [T,3,target_h,target_w]
    return resized.round().clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3)  # [3,T,target_h,target_w]


def load_video_editing_source(
    video_path: Path,
    *,
    target_fps: float,
    max_num_frames: int,
    max_pixels: int,
    padding_constant: int,
    num_decode_threads: int = 4,
) -> torch.Tensor:  # [C,T,H,W]
    """Decode an editing source at ``target_fps`` and return normalized BF16 frames."""
    # Keep TorchCodec lazy: importing its extension at module load would make
    # non-editing inference depend on the local FFmpeg/CUDA runtime.
    from cosmos_framework.inference.preprocessing.editing import (  # noqa: I001
        aligned_frame_indices,
        valid_video_frame_count,
    )
    from cosmos_framework.data.decoders.torchcodec_video import decode_frames_tchw_uint8, probe_video

    metadata = probe_video(video_path, device="cpu", include_dimensions=True)
    if metadata.num_frames < 1:
        raise ValueError(f"Decoded zero frames from video editing source: {video_path}")
    if metadata.average_fps <= 0:
        raise ValueError(f"Video editing source FPS must be positive, got {metadata.average_fps}: {video_path}")
    if metadata.width is None or metadata.height is None:
        raise ValueError(f"Unable to determine video dimensions for {video_path}")

    available_frames = max(1, math.floor(metadata.num_frames / metadata.average_fps * target_fps))
    num_frames = valid_video_frame_count(available_frames, max_num_frames)
    if num_frames < 1:
        raise ValueError(
            f"Video editing source has no usable frames: available={available_frames}, max_num_frames={max_num_frames}"
        )
    indices = aligned_frame_indices(metadata, target_fps=target_fps, num_frames=num_frames)
    frames_tchw, _ = decode_frames_tchw_uint8(
        video_path,
        indices,
        num_threads=num_decode_threads,
        device="cpu",
    )
    width, height = get_max_pixels_resized_size(
        metadata.width,
        metadata.height,
        max_pixels=max_pixels,
        padding_constant=padding_constant,
    )
    frames_tchw = F.interpolate(  # [T,C,H,W]
        frames_tchw.float(), size=(height, width), mode="bilinear", align_corners=False
    )
    return (frames_tchw.permute(1, 0, 2, 3).contiguous() / 127.5 - 1.0).to(torch.bfloat16)  # [C,T,H,W]

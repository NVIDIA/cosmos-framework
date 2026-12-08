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

"""The standalone reasoner's conditioning medium (``packages/cosmos3/cosmos3/inference.py:_get_reasoner_sample_data``)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torchvision.io
from PIL import Image

from cosmos_framework.inference.preprocessing.requests import VIDEO_EXTENSIONS

if TYPE_CHECKING:
    from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs


def decode_reasoner_video(vision_path: str, video_fps: float | None) -> dict[str, Any]:
    """Decode a local video into the ``{"frames": [PIL.Image, ...], "fps": float}`` payload of the Qwen3-VL processor.

    The original's ``_decode_reasoner_video``: the ``torchvision.io.read_video`` decode of the rest of the route, then
    frames sampled uniformly toward ``video_fps`` (default 2.0) with Qwen's ``smart_nframes``. The processor runs with
    ``do_sample_frames=False``, so it consumes this pre-sampled list as-is and resizes each frame itself."""
    from qwen_vl_utils.vision_process import smart_nframes

    frames, _, info = torchvision.io.read_video(str(vision_path), pts_unit="sec")  # [T,H,W,C] uint8
    total_frames = int(frames.shape[0])
    if total_frames == 0:
        raise ValueError(f"Decoded zero frames from reasoner video: {vision_path}")
    src_fps = float(info.get("video_fps") or 0.0) or 1.0
    target_fps = video_fps if video_fps is not None else 2.0
    nframes = smart_nframes({"fps": target_fps}, total_frames=total_frames, video_fps=src_fps)
    idx = torch.linspace(0, total_frames - 1, nframes).round().long().tolist()
    pil_frames = [Image.fromarray(frames[i].numpy()) for i in idx]
    sample_fps = nframes / total_frames * src_fps
    return {"frames": pil_frames, "fps": sample_fps}


def load_reasoner_media(sample: OmniSampleArgs) -> tuple[Image.Image | None, dict[str, Any] | None]:
    """The ``(image, video)`` of one reasoner request: an ``.mp4`` ``vision_path`` is a video, any other an image."""
    if sample.vision_path is None:
        return None, None
    if Path(sample.vision_path).suffix.lower() in VIDEO_EXTENSIONS:
        return None, decode_reasoner_video(str(sample.vision_path), sample.video_fps)
    return Image.open(sample.vision_path).convert("RGB"), None

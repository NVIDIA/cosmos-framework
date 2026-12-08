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

"""The per-item video rule for the Qwen reasoner data path (``media_policy="per_item"``).

Under per-item mode every image and video is shown the way a vLLM server loading the same checkpoint would show it:
by the processor's saved config, one rule for every turn and every video length. Images need nothing from the
dataloader; the HF processor applies ``preprocessor_config.json`` to them itself. Videos are decoded by the dataloader
(``BytesToMedia``) because their frames must be shrunk while decoding (an hour of 720p never sits in memory at full
size), so the video part of the config, ``video_preprocessor_config.json``, is read here into a
``MediaPresentationPolicy`` and applied with the qwen-vl-utils rules (``smart_nframes`` and the ``fetch_video`` pixel
formula).

Which pixels an item carries is decided before loading, by the data builder or by the model's own tool calls, never by
the turn the item sits in, by how long the video is, or by qwen-vl-utils keys on the item (``ITEM_VIEW_KEYS``): no
server honours those, so ``TokenizeData`` drops a row carrying them rather than show a view the served model never gets.

Video token counts are per frame pair: one token covers ``factor ** 2`` pixels of each frame of a temporal patch,
``factor = patch_size * merge_size``; only ``video_total_tokens`` counts a whole video.
"""

from collections.abc import Mapping
from typing import Any

import attrs
import torch
from qwen_vl_utils.vision_process import smart_nframes, smart_resize

MEDIA_POLICIES = ("budget", "per_item")

# qwen-vl-utils keys with which a chat item asks for its own view. Only that client-side helper reads them; the HF
# processor and vLLM apply one setting per call, so per_item drops a row whose item carries any of them.
ITEM_VIEW_KEYS = (
    "min_pixels",
    "max_pixels",
    "resized_height",
    "resized_width",
    "fps",
    "nframes",
    "min_frames",
    "max_frames",
    "total_pixels",
    "video_start",
    "video_end",
)

_positive = attrs.validators.gt(0)


@attrs.frozen
class MediaPresentationPolicy:
    """The one video rule. ``BytesToMedia`` builds it from the processor's saved config (``processor_media_defaults``)
    unless given a value; there are no defaults here, so no size can come from anywhere but that config or an explicit
    setting.

    Attributes:
        video_fps: Sampling rate.
        video_total_tokens: Tokens per video, shared by its frames; no single frame is capped, as in the HF processor.
        video_max_frames: Frame cap per video.
        video_min_frames: Frame floor (qwen-vl-utils ``FPS_MIN_FRAMES``).
        video_min_pair_tokens: Floor per frame pair.
    """

    video_fps: float = attrs.field(validator=_positive)
    video_total_tokens: int = attrs.field(validator=_positive)
    video_max_frames: int = attrs.field(validator=attrs.validators.ge(2))
    video_min_frames: int = attrs.field(validator=_positive)
    video_min_pair_tokens: int = attrs.field(validator=_positive)

    def __attrs_post_init__(self) -> None:
        if self.video_max_frames < self.video_min_frames:
            raise ValueError("video_max_frames must not be below video_min_frames")

    def video_frame_indices(self, total_frames: int, video_fps: float, temporal_patch_size: int = 2) -> list[int]:
        """Return the source frame indices a video is shown with: ``video_fps`` over the whole video, within the
        frame limits, evenly spread (qwen-vl-utils ``smart_nframes``)."""
        if total_frames <= 0 or video_fps <= 0:
            raise ValueError(f"invalid video metadata: total_frames={total_frames}, video_fps={video_fps}")
        if total_frames < temporal_patch_size:
            return list(range(total_frames))
        element = {
            "fps": self.video_fps,
            "min_frames": self.video_min_frames,
            "max_frames": min(self.video_max_frames, total_frames),
        }
        num_frames = smart_nframes(element, total_frames=total_frames, video_fps=video_fps)
        return torch.linspace(0, total_frames - 1, num_frames).round().long().tolist()  # [num_frames]

    def video_pixel_bounds(self, num_frames: int, factor: int, temporal_patch_size: int = 2) -> tuple[int, float]:
        """Return ``(min_pixels, max_pixels)`` per frame, by the qwen-vl-utils ``fetch_video`` formula: the video's
        token total is shared by its frames. No per-frame cap applies: the HF processor, which a server runs, has none.
        (qwen-vl-utils itself caps a frame at ``VIDEO_MAX_TOKEN_NUM`` tokens.)"""
        pair_pixels = factor * factor
        min_pixels = self.video_min_pair_tokens * pair_pixels
        total_pixels = self.video_total_tokens * pair_pixels
        max_pixels = max(total_pixels / num_frames * temporal_patch_size, int(min_pixels * 1.05))
        return min_pixels, max_pixels

    def video_frame_size(
        self, height: int, width: int, num_frames: int, factor: int, temporal_patch_size: int = 2
    ) -> tuple[int, int]:
        """Return the ``(height, width)`` every frame of a video is shown at.

        Raises:
            ValueError: A frame side is under ``factor`` pixels; the HF video processor rejects such frames, so a server
                would.
        """
        if height < factor or width < factor:
            raise ValueError(f"{height}x{width} frames have a side under {factor} px, which the HF processor rejects")
        min_pixels, max_pixels = self.video_pixel_bounds(num_frames, factor, temporal_patch_size)
        shown = smart_resize(height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
        # qwen-vl-utils floors a side to 0 when a frame's budget is under one cell; HF's smart_resize clamps to one cell.
        return max(factor, shown[0]), max(factor, shown[1])


def processor_media_defaults(processor: Any) -> dict[str, Any] | None:
    """Return the video rule the processor's saved config implies, keyed by ``MediaPresentationPolicy`` field.

    ``video_preprocessor_config.json`` is what the HF video processor applies. A vLLM server loading the same checkpoint
    applies its pixel bounds to every request, and the frame rule too when its video loader hands over every frame
    (``deploy_endpoint.py`` does; vLLM's own Qwen3-VL loader samples at an engine fps with a 768-frame cap instead).
    ``fps``, ``min_frames`` and ``max_frames`` pick the frames; ``size`` bounds the
    pixels of all frames together: its ``longest_edge`` becomes the tokens per video, its ``shortest_edge`` the floor
    per frame pair (exact for a video of ``min_frames`` frames, stricter for longer videos, where HF's floor is slack,
    and looser for the rare shorter ones).

    Returns ``None`` when the wrapper exposes no such config (``processor.processor.video_processor``);
    ``BytesToMedia(media_policy="per_item")`` then raises, since the rule has no other source.
    """
    video_processor = getattr(getattr(processor, "processor", None), "video_processor", None)
    video_size = getattr(video_processor, "size", None)
    frame_rules = tuple(getattr(video_processor, name, None) for name in ("fps", "min_frames", "max_frames"))
    if not isinstance(video_size, Mapping) or None in frame_rules:
        return None
    fps, min_frames, max_frames = frame_rules
    factor = int(processor.patch_size) * int(processor.merge_size)
    temporal_patch_size = int(processor.temporal_patch_size)
    pair_pixels = factor * factor  # pixels one token covers in each frame of a temporal patch
    floor_frames = max(int(min_frames), temporal_patch_size)
    return {
        "video_fps": float(fps),
        "video_total_tokens": int(video_size["longest_edge"]) // (pair_pixels * temporal_patch_size),
        "video_max_frames": int(max_frames),
        "video_min_frames": int(min_frames),
        "video_min_pair_tokens": max(1, int(video_size["shortest_edge"]) // (pair_pixels * floor_frames)),
    }

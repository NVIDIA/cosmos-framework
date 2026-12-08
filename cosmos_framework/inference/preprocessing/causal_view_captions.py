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
"""The per-view caption text of the causal (Interactive) multiview arm, as legacy ``inference_simulation.py`` builds it (RF-032-4 F14,
2026-10-30).

Legacy's causal entry never takes ``inference.py``'s per-view formatter (the bidirectional Transfer one the route's
``multiview_captions.per_view_captions`` ports: no duration sentence for an autoregressive sample, inference.py:1047-1049, and the
control-emphasis directive on every camera caption, :2134-2141). It formats each camera caption of a chunk -- and, for a rolling
student, of each prompt segment -- with ``per_view_prompt_data`` (inference_simulation.py:162-192): the JSON-object captions parsed
and their ``duration`` / ``fps`` keys dropped, then the training augmentors on the segment's frame count --
``DurationFPSTextTimeStamps`` (``num_video_frames_per_view``, whole seconds: ``int(num_frames / fps)``, the template formatted with
``duration`` and the float ``fps``, the punctuation-aware separator: one space after a caption that ends with a period, ``". "``
otherwise) when the sample has a duration template and the segment is longer than one frame, ``ResolutionTextInfo`` (the video
template on the model's ``(height, width)``; a JSON caption gets ``resolution: {H, W}`` and the sample's aspect ratio) when the sample
has a resolution template -- and finally ``view_caption_texts``: a string stays, a dict is ``json.dumps``-ed. It adds no directive
("an extra inference-only control directive would change the trained text contract") and emits no negative caption on this layout
(the model pairs the captions with one empty caption per camera). ``prepare_rolling_prompt_schedule`` (:388-447) calls the same
formatter per segment with ``stop - cursor`` frames; for the one consumed chunk of the route's single-chunk arm that is the chunk's
frame count.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from cosmos_framework.inference.preprocessing.multiview_captions import (
    _SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER,
    MultiviewCaptions,
)
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs
from cosmos_framework.inference.preprocessing.prompts import (
    CAPTION_META_SEPARATOR,
    _parse_json_object_prompt,
)

#: Legacy's system prompt of a joint camera + LiDAR sample with per-view captions (datasets/augmentors/text_tokenizer.py:149-156;
#: build_joint_cam_lidar_batch :3068-3070 packs it when the prompt is the per-view list, ``_SYSTEM_PROMPT_TRANSFER`` otherwise). The
#: WSM instruction it ends with is the one the AV multiview system prompt ends with (text_tokenizer.py:137-141).
JOINT_CAMERA_LIDAR_SYSTEM_PROMPT = (
    "You are a helpful assistant that jointly generates temporally synchronized, geometrically consistent "
    "autonomous-driving camera videos and LiDAR range-view sequences from per-camera scene descriptions and provided "
    "control signals: per-camera World Scenario Map (WSM) control videos depicting the controlled objects and road "
    "layout, and an HD-map control for LiDAR. Treat all camera views and LiDAR sweeps as synchronized observations "
    "of the same driving scene, preserving each camera's viewpoint, shared ego motion, road layout, object identity "
    "and motion, weather, lighting, cross-view consistency, and camera-LiDAR alignment.\n\n"
    + _SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER.split("\n\n", 1)[1]
)

#: Legacy's control directive on the merged-prompt layout of a joint sample (inference_simulation.py:607-611; appended to the
#: rstripped prompt when ``emphasize_control_in_prompt`` is set and the captions are not per view).
JOINT_CAMERA_LIDAR_CONTROL_EMPHASIS = (
    " Follow the wsm and lidar control videos precisely: every camera view must"
    " align with its world-scenario map, and the LiDAR rangemap must align with the"
    " HD-map rangemap, at every frame."
)

#: The augmentors' default separator between metadata sentences (``". "``; one space after a period).
_SEPARATOR = ". "


def _separated(caption: str, metadata_text: str) -> str:
    """``caption + separator + metadata_text`` as the multiview augmentors build it (multiview_dataset.make_augmentations):
    the first metadata sentence opens a ``"\n\nMeta: "`` paragraph after the untouched caption; a later one continues it
    with the punctuation-aware separator (``" "`` after a period, else ``". "``). An empty sentence adds nothing."""
    if not metadata_text:
        return caption
    if CAPTION_META_SEPARATOR not in caption:
        return caption + CAPTION_META_SEPARATOR + metadata_text
    separator = " " if caption.rstrip().endswith(".") else _SEPARATOR
    return caption + separator + metadata_text


def _with_duration(
    caption: str | dict[str, Any], *, template: str, fps: float, num_frames: int
) -> str | dict[str, Any]:
    """``DurationFPSTextTimeStamps.__call__`` for one caption: whole seconds (``fractional_duration`` off), the template's
    ``duration`` / ``fps`` fields; a JSON caption gets ``duration: "<n>s"`` and the float ``fps``; an empty caption is left alone."""
    if caption == "" or fps <= 0:
        return caption
    duration = int(num_frames / fps)
    if isinstance(caption, str):
        return _separated(caption, template.format(duration=duration, fps=fps))
    caption.update({"duration": f"{duration}s", "fps": fps})
    return caption


def _with_resolution(
    caption: str | dict[str, Any], *, template: str, height: int, width: int, aspect_ratio: Any
) -> str | dict[str, Any]:
    """``ResolutionTextInfo.__call__`` for one caption of a video sample: the video template on ``(height, width)``; a JSON caption
    gets ``resolution: {"H", "W"}`` and the sample's ``aspect_ratio`` when it has one; an empty caption is left alone."""
    if caption == "":
        return caption
    if isinstance(caption, str):
        return _separated(caption, template.format(height=height, width=width))
    caption.update({"resolution": {"H": int(height), "W": int(width)}})
    if aspect_ratio is not None:
        caption["aspect_ratio"] = aspect_ratio
    return caption


def format_view_captions(
    captions: Sequence[str],
    *,
    fps: float,
    num_frames: int,
    height: int,
    width: int,
    aspect_ratio: Any,
    duration_template: str | None,
    resolution_template: str | None,
) -> list[str]:
    """``per_view_prompt_data`` (inference_simulation.py:162-192) for the captions of one segment of ``num_frames`` frames: one text
    per camera, in the input order."""
    parsed: list[str | dict[str, Any]] = [
        obj if (obj := _parse_json_object_prompt(caption)) is not None else caption for caption in captions
    ]
    for caption in parsed:
        if isinstance(caption, dict):
            caption.pop("duration", None)
            caption.pop("fps", None)
    fps = float(fps)
    if duration_template is not None and num_frames > 1:
        parsed = [
            _with_duration(caption, template=duration_template, fps=fps, num_frames=num_frames) for caption in parsed
        ]
    if resolution_template is not None:
        parsed = [
            _with_resolution(
                caption, template=resolution_template, height=height, width=width, aspect_ratio=aspect_ratio
            )
            for caption in parsed
        ]
    # view_caption_texts (datasets/multiview/caption_chunks.py:216-222): a string passes through, a dict is JSON-serialised
    return [caption if isinstance(caption, str) else json.dumps(caption) for caption in parsed]


def per_view_captions(
    sample: OmniSampleArgs,
    view_prompts: Sequence[str],
    *,
    h: int,
    w: int,
    system_prompt: str | None = None,
    num_frames: int | None = None,
) -> MultiviewCaptions:
    """The causal arm's ``MultiviewCaptions``: the chunk's (or segment's, ``num_frames``) camera captions formatted as legacy's
    ``per_view_prompt_data`` does on ``sample`` (``fps``, ``aspect_ratio``, the templates), no emphasis, no negative caption."""
    assert sample.multiview is not None
    if not view_prompts:
        raise ValueError("Per-view captions were requested for a sample that has no camera captions.")
    sample_n_views = len(sample.multiview.views)
    if len(view_prompts) != sample_n_views:
        raise ValueError(f"Multiview inference received {len(view_prompts)} prompts for {sample_n_views} camera views.")
    captions = format_view_captions(
        list(view_prompts),
        fps=float(sample.fps),
        num_frames=int(sample.num_frames if num_frames is None else num_frames),
        height=int(h),
        width=int(w),
        aspect_ratio=sample.aspect_ratio,
        duration_template=sample.duration_template,
        resolution_template=sample.resolution_template,
    )
    return MultiviewCaptions(captions=captions, negative_caption=None, system_prompt=system_prompt)

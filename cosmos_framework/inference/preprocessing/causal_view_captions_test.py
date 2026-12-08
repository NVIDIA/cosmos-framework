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
"""RF-032-4 F14: the causal arm's per-view caption text is legacy ``inference_simulation.per_view_prompt_data``'s."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from cosmos_framework.inference.preprocessing import causal_view_captions

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

#: The training augmentors' default templates (duration_fps_text_timestamps.py:22, resolution_text_info.py:20), the ones the
#: Sim-Auto students carry.
DURATION_TEMPLATE = "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS."
RESOLUTION_TEMPLATE = "This video is of {height}x{width} resolution."

#: B's Sim-Auto RGB request (rf030_docs/t4_evidence/simauto/sim_auto_rgb_49f_480.json): the first caption chunk of
#: camera_cross_left_120fov in the released Cosmos3-Nano-Transfer-Auto sample data (daytime_scene), verbatim.
CROSS_LEFT_CAPTION = "Vehicles traveling opposite ego pass from right to left across the adjacent lane in daylight. A gray hatchback is already alongside at the start. A red hatchback, white SUV, navy MPV, silver-gray hatchback, pale mint hatchback and white hatchback follow. During the later part, a black sedan, silver-gray MPV, metallic blue hatchback, smaller bright blue hatchback, red hatchback and dark-gray boxy MPV pass in sequence. More traffic approaches from the far right near the end. Beyond the dry asphalt, a narrow paved strip and low stone retaining wall border a grassy embankment, with tall trees and vegetation filling the background."

#: The training layout for that camera (caption_chunks.json chunk 0): 49 frames at 30 fps -> whole second "1.0", the 480p
#: model canvas 480x832, both metadata sentences in a "Meta:" paragraph after the untouched caption.
CROSS_LEFT_ORACLE = (
    CROSS_LEFT_CAPTION
    + "\n\nMeta: The video is 1.0 seconds long and is of 30 FPS. This video is of 480x832 resolution."
)


def _format(captions, *, num_frames=49, fps=30, duration=DURATION_TEMPLATE, resolution=RESOLUTION_TEMPLATE, **over):
    kwargs = dict(
        fps=fps,
        num_frames=num_frames,
        height=480,
        width=832,
        aspect_ratio="16,9",
        duration_template=duration,
        resolution_template=resolution,
    )
    kwargs.update(over)
    return causal_view_captions.format_view_captions(captions, **kwargs)


def test_b_s_sim_auto_camera_caption_is_formatted_exactly_as_the_legacy_oracle() -> None:
    (text,) = _format([CROSS_LEFT_CAPTION])
    assert text == CROSS_LEFT_ORACLE
    assert "Follow the" not in text  # no control-emphasis directive on this path (SIM:162-192, :331)


def test_the_augmentors_text_rules_hold() -> None:
    # the metadata opens a "Meta:" paragraph; whole seconds truncate (19 / 30 -> 0); the caption text itself is untouched
    assert _format(["Cars pass"], num_frames=19) == [
        "Cars pass\n\nMeta: The video is 0.0 seconds long and is of 30 FPS. This video is of 480x832 resolution."
    ]
    assert _format(["Cars pass. "], num_frames=30) == [
        "Cars pass. \n\nMeta: The video is 1.0 seconds long and is of 30 FPS. This video is of 480x832 resolution."
    ]
    # a one-frame segment gets no duration sentence, so resolution opens the paragraph; no templates add nothing
    assert _format(["Cars pass."], num_frames=1) == ["Cars pass.\n\nMeta: This video is of 480x832 resolution."]
    assert _format(["Cars pass."], duration=None, resolution=None) == ["Cars pass."]
    # an empty caption is left alone (both augmentors skip it)
    assert _format([""]) == [""]
    # the camera order is the input order
    assert _format(["a.", "b."], resolution=None) == [
        "a.\n\nMeta: The video is 1.0 seconds long and is of 30 FPS.",
        "b.\n\nMeta: The video is 1.0 seconds long and is of 30 FPS.",
    ]


def test_a_json_object_caption_gets_the_structured_fields_and_is_serialised() -> None:
    raw = json.dumps({"scene": "rain", "duration": "9s", "fps": 10})
    (text,) = _format([raw], num_frames=60)
    assert (
        json.loads(text)
        == {
            "scene": "rain",
            "duration": "2s",  # the source duration / fps are dropped first, then the segment's whole seconds and the float fps
            "fps": 30.0,
            "resolution": {"H": 480, "W": 832},
            "aspect_ratio": "16,9",
        }
    )
    (text,) = _format([raw], num_frames=60, aspect_ratio=None, duration=None)
    assert json.loads(text) == {"scene": "rain", "resolution": {"H": 480, "W": 832}}


def _sample(**over):
    fields = dict(
        fps=30,
        num_frames=49,
        aspect_ratio="16,9",
        duration_template=DURATION_TEMPLATE,
        resolution_template=RESOLUTION_TEMPLATE,
        multiview=SimpleNamespace(views=[object(), object()]),
        per_view_negative_prompt="blurry",
        negative_prompt="blurry",
        transfer_hints=["wsm"],
        emphasize_control_in_prompt=True,
    )
    fields.update(over)
    return SimpleNamespace(**fields)


def test_the_causal_wrapper_adds_no_emphasis_and_no_negative_caption() -> None:
    captions = causal_view_captions.per_view_captions(_sample(), ["Front.", "Rear."], h=480, w=832, system_prompt="sys")
    assert captions.captions == [
        "Front.\n\nMeta: The video is 1.0 seconds long and is of 30 FPS. This video is of 480x832 resolution.",
        "Rear.\n\nMeta: The video is 1.0 seconds long and is of 30 FPS. This video is of 480x832 resolution.",
    ]
    assert captions.negative_caption is None and captions.system_prompt == "sys"
    # a rolling segment is formatted on its own frame count (SIM:412-417, segment_sample.num_frames = stop - cursor)
    segment = causal_view_captions.per_view_captions(_sample(), ["Front.", "Rear."], h=480, w=832, num_frames=30)
    assert all("1.0 seconds" in c for c in segment.captions)
    with pytest.raises(ValueError, match="2 camera views"):
        causal_view_captions.per_view_captions(_sample(), ["Front."], h=480, w=832)
    with pytest.raises(ValueError, match="no camera captions"):
        causal_view_captions.per_view_captions(_sample(), [], h=480, w=832)


def test_the_joint_text_constants_are_legacy_s() -> None:
    """datasets/augmentors/text_tokenizer.py:133-156 and inference_simulation.py:607-611, byte for byte."""
    categories = (
        "vehicles (including trucks), cyclists, pedestrians, traffic lights, traffic signs, road markings, "
        "lane boundaries, and road boundaries"
    )
    instruction = (
        f"Follow WSM controls for {categories}. "
        "Do not add objects or road features in these categories that are absent from WSM. "
        "Use captions for appearance and unconstrained background details; WSM takes precedence in any conflict."
    )
    assert causal_view_captions.JOINT_CAMERA_LIDAR_SYSTEM_PROMPT == (
        "You are a helpful assistant that jointly generates temporally synchronized, geometrically consistent "
        "autonomous-driving camera videos and LiDAR range-view sequences from per-camera scene descriptions and provided "
        "control signals: per-camera World Scenario Map (WSM) control videos depicting the controlled objects and road "
        "layout, and an HD-map control for LiDAR. Treat all camera views and LiDAR sweeps as synchronized observations "
        "of the same driving scene, preserving each camera's viewpoint, shared ego motion, road layout, object identity "
        f"and motion, weather, lighting, cross-view consistency, and camera-LiDAR alignment.\n\n{instruction}"
    )
    assert causal_view_captions.JOINT_CAMERA_LIDAR_CONTROL_EMPHASIS == (
        " Follow the wsm and lidar control videos precisely: every camera view must"
        " align with its world-scenario map, and the LiDAR rangemap must align with the"
        " HD-map rangemap, at every frame."
    )

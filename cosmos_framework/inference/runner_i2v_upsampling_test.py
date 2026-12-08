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

"""Image-conditioned (i2v) prompt upsampling on the standalone route, executed through the runner.

A conditioned video request that opts in is upsampled with its first frame: by the reasoner of a model loaded with its
visual tower (the original's ``_maybe_apply_prompt_upsampling`` i2v task), or by the endpoint when one is configured.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from cosmos_framework.inference import runner
from cosmos_framework.inference.runner_test import (  # noqa: F401  # fixture reuse
    RecordingPipeline,
    _receipt,
    _request,
    _text_ids,
    multimodal,
    pipeline,
)
from cosmos_framework.inference.runner_upsampling_test import (  # noqa: F401  # fixture reuse
    _reasoner_kwargs,
    native,
)
from cosmos_framework.inference.services.prompts import SYSTEM_MESSAGE, build_user_text

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_image_to_video_native_upsampling_conditions_the_reasoner_on_the_first_frame(
    tmp_path: Path, native: RecordingPipeline, multimodal: RecordingPipeline
) -> None:
    """The original's i2v upsampler (omni_mot_model.py:_maybe_apply_prompt_upsampling) on a model with its visual tower."""
    native.net.reply = '```json\n{"temporal_caption": "a cube spins", "duration": "0:07", "fps": 24}\n```'
    Image.new("RGB", (64, 64), (10, 200, 60)).save(tmp_path / "frame.png")
    request = _request(
        tmp_path,
        model_mode="image2video",
        num_frames=5,
        vision_path=str(tmp_path / "frame.png"),
        prompt_upsampling=True,
    )
    result = runner.run_inference([request], tmp_path / "out", pipeline=native)[0]
    assert result.status == "success"
    generation = native.calls[0]
    height, width = generation["height"], generation["width"]
    args = _receipt(tmp_path / "out" / "sample")["args"]
    assert args["native_prompt_upsampling"] is True and args["prompt"] == "A red cube."
    # The V4.2 i2v template under the upsampler's system message, the request's first frame ahead of its text: the
    # frame is the generation's own resized / cropped RGB pixels (vision.py:load_prompt_upsampling_image).
    user_text = build_user_text(
        "i2v",
        "A red cube.",
        aspect_ratio=args["aspect_ratio"],
        resolution_w=width,
        resolution_h=height,
        fps=args["fps"],
        duration_secs=max(1, 5 // args["fps"]),
    )
    (conversation,) = native.vlm_processor.conversations
    assert conversation[0] == {"role": "system", "content": SYSTEM_MESSAGE}
    image_item, text_item = conversation[1]["content"]
    assert conversation[1]["role"] == "user" and text_item == {"type": "text", "text": user_text}
    assert image_item["type"] == "image" and image_item["image"].size == (width, height)
    call = _reasoner_kwargs(native)
    assert native.net.calls[0]["input_ids"].tolist() == [
        [1, 10, *_text_ids(SYSTEM_MESSAGE), 11, 20, *_text_ids(user_text)]
    ]
    assert call.pop("attention_mask").tolist() == [[1] * native.net.calls[0]["input_ids"].shape[1]]
    pixel_values = call.pop("pixel_values")
    assert pixel_values.shape == (1, height, width, 3)
    assert pixel_values.reshape(-1, 3).unique(dim=0).tolist() == [[10, 200, 60]]
    assert call.pop("image_grid_thw").tolist() == [[1, height, width]]
    # The upsampler's sampling knobs, as for the text tasks.
    assert call == {
        "max_new_tokens": 20000,
        "eos_token_id": 2,
        "pad_token_id": 2,
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.8,
        "repetition_penalty": 1.0,
        "presence_penalty": 1.5,
        "seed": 3407,
        "return_only_new_tokens": True,
    }
    # The video tasks strip the fence and restamp the clip duration (5 frames -> max(1, 5 // fps) = 1 s).
    assert generation["prompts"] == [json.dumps({"temporal_caption": "a cube spins", "duration": "1s", "fps": 24})]



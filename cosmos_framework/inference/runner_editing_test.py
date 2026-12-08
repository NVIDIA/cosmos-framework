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

"""Image and video editing on the standalone runner: request -> source loader -> executor kwargs.

The image-editing loader runs for real on PIL images written into ``tmp_path`` (wrapped by a
recording proxy); the TorchCodec video-editing loader is a recording fake (the CPU test
environments have no torchcodec). The executor is the ``RecordingPipeline`` of ``runner_test.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from cosmos_framework.data.generator.processors.image_resize import get_max_pixels_resized_size
from cosmos_framework.inference import inferencer, runner
from cosmos_framework.inference.preprocessing.editing import (
    SYSTEM_PROMPT_IMAGE_EDITING,
    SYSTEM_PROMPT_VIDEO_EDITING,
)
from cosmos_framework.inference.preprocessing.images import load_conditioning_image
from cosmos_framework.inference.runner_test import (  # noqa: F401  # fixture reuse
    RecordingPipeline,
    _request,
    pipeline,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

INSTRUCTION = "Make the ball blue."


class RecordingImageEditLoader:
    """Proxy of ``inferencer.load_image_edit_source``: records the keyword arguments, runs the original."""

    def __init__(self, real: Any) -> None:
        self.real = real
        self.calls: list[tuple[Path, dict[str, Any]]] = []

    def __call__(self, image_path: Path, **kwargs: Any) -> tuple[torch.Tensor, int, int]:
        self.calls.append((Path(image_path), dict(kwargs)))
        return self.real(image_path, **kwargs)


class RecordingVideoEditingLoader:
    """Stands in for ``inferencer.load_video_editing_source``; returns a fixed BF16 ``[3,T,H,W]`` source."""

    def __init__(self, frames: int = 9, height: int = 192, width: int = 320) -> None:
        self.calls: list[tuple[Path, dict[str, Any]]] = []
        count = 3 * frames * height * width
        self.frames = torch.linspace(-1.0, 1.0, count).reshape(3, frames, height, width).to(torch.bfloat16)

    def __call__(
        self, video_path: Path, *, target_fps: float, max_num_frames: int, max_pixels: int, padding_constant: int
    ) -> torch.Tensor:
        self.calls.append(
            (
                Path(video_path),
                {
                    "target_fps": target_fps,
                    "max_num_frames": max_num_frames,
                    "max_pixels": max_pixels,
                    "padding_constant": padding_constant,
                },
            )
        )
        return self.frames


class RecordingSaver:
    """Stands in for ``inferencer._save_vision``: records the tensor shape, path and keywords."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], Path, dict[str, Any]]] = []

    def __call__(self, video: torch.Tensor, path: Path, **kwargs: Any) -> list[Path]:
        self.calls.append((tuple(video.shape), path, dict(kwargs)))
        return [path]


@pytest.fixture
def image_loader(monkeypatch: pytest.MonkeyPatch) -> RecordingImageEditLoader:
    loader = RecordingImageEditLoader(inferencer.load_image_edit_source)
    monkeypatch.setattr(inferencer, "load_image_edit_source", loader)
    return loader


@pytest.fixture
def video_loader(monkeypatch: pytest.MonkeyPatch) -> RecordingVideoEditingLoader:
    loader = RecordingVideoEditingLoader()
    monkeypatch.setattr(inferencer, "load_video_editing_source", loader)
    return loader


@pytest.fixture
def saver(monkeypatch: pytest.MonkeyPatch) -> RecordingSaver:
    recorder = RecordingSaver()
    monkeypatch.setattr(inferencer, "_save_vision", recorder)
    return recorder


def _editing_request(tmp_path: Path, **fields: Any) -> Path:
    """A request without the ``prompt``/``num_frames`` the shared ``_request`` helper fixes."""
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"name": "sample", **fields}))
    return path


def _source_image(tmp_path: Path, width: int = 640, height: int = 480) -> tuple[Path, torch.Tensor]:
    """A lossless PNG source and its ``[3,1,H,W]`` conditioning tensor as pil_to_conditioning_frames builds it."""
    pixels = (np.arange(height * width * 3, dtype=np.int64) % 251).astype(np.uint8).reshape(height, width, 3)
    path = tmp_path / "source.png"
    Image.fromarray(pixels, mode="RGB").save(path)
    expected = (torch.from_numpy(pixels).permute(2, 0, 1).float() / 127.5 - 1.0).unsqueeze(1)  # [3,1,H,W]
    return path, expected


def _clip(tmp_path: Path) -> Path:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not decoded: the loader is a recording fake")
    return clip


def test_i2i_request_without_a_resolution_keeps_the_native_source_geometry_and_writes_png(
    tmp_path: Path, pipeline: RecordingPipeline, image_loader: RecordingImageEditLoader
) -> None:
    source, expected = _source_image(tmp_path)
    request = _editing_request(tmp_path, model_mode="image2image", prompt=INSTRUCTION, vision_path="source.png", seed=7)
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success", result.model_dump_json()
    # The original loads the source with the image2image max_pixels / padding_constant defaults (no bucket).
    assert len(image_loader.calls) == 1
    path, options = image_loader.calls[0]
    assert path.resolve() == source.resolve()
    assert options == {"max_pixels": 1024 * 1024, "padding_constant": 32, "vision_size": None}
    assert len(pipeline.calls) == 1
    call = pipeline.calls[0]
    # 640x480 is under one megapixel and a multiple of 32 on both sides: the native geometry is kept.
    assert (call["width"], call["height"], call["num_frames"], call["fps"], call["seed"]) == (640, 480, 1, 24, [7])
    assert call["prompts"] == [INSTRUCTION]  # image2image: no resolution template, no duration for one frame
    assert call["system_prompt"] == SYSTEM_PROMPT_IMAGE_EDITING
    assert (call["num_steps"], call["guidance"], call["shift"]) == (50, 4.0, 3.0)  # image2image defaults
    assert call["conditioning_images"] == [None] and "condition_frame_indexes_vision" not in call
    assert call["share_vision_temporal_positions"] is False
    assert len(call["editing_sources"]) == 1
    assert tuple(call["editing_sources"][0].shape) == (3, 1, 480, 640)
    assert torch.equal(call["editing_sources"][0], expected)
    # Image-edit outputs are saved losslessly as PNG (the original _save_vision rule).
    files = [Path(file) for out in result.outputs for file in out.files]
    assert files == [tmp_path / "out" / "sample" / "vision.png"]
    assert Image.open(files[0]).size == (640, 480)
    saved = json.loads((tmp_path / "out" / "sample" / "sample_args.json").read_text())
    assert saved["model_mode"] == "image2image" and saved["num_frames"] == 1
    assert saved["resolution"] is None and saved["aspect_ratio"] is None
    assert saved["condition_frame_indexes_vision"] == [0]  # resolved by the request layer, unused by the edit path


def test_i2i_request_with_resolution_and_aspect_ratio_uses_the_bucket_crop(
    tmp_path: Path, pipeline: RecordingPipeline, image_loader: RecordingImageEditLoader
) -> None:
    source, _ = _source_image(tmp_path)
    request = _editing_request(
        tmp_path,
        model_mode="image2image",
        prompt=INSTRUCTION,
        vision_path="source.png",
        resolution="256",
        aspect_ratio="16,9",
    )
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success", result.model_dump_json()
    _, options = image_loader.calls[0]
    assert options == {"max_pixels": 1024 * 1024, "padding_constant": 32, "vision_size": (320, 192)}
    call = pipeline.calls[0]
    assert (call["width"], call["height"], call["num_frames"]) == (320, 192, 1)
    assert tuple(call["editing_sources"][0].shape) == (3, 1, 192, 320)
    assert torch.equal(call["editing_sources"][0], load_conditioning_image(source, 192, 320))


@pytest.mark.parametrize(
    "requested,expected", [(None, SYSTEM_PROMPT_IMAGE_EDITING), ("", None), ("Edit precisely.", "Edit precisely.")]
)
def test_i2i_system_prompt_follows_the_original_three_state_rule(
    tmp_path: Path,
    pipeline: RecordingPipeline,
    image_loader: RecordingImageEditLoader,
    requested: str | None,
    expected: str | None,
) -> None:
    _source_image(tmp_path, 64, 32)
    fields: dict[str, Any] = {"model_mode": "image2image", "prompt": INSTRUCTION, "vision_path": "source.png"}
    if requested is not None:
        fields["system_prompt"] = requested
    runner.run_inference([_editing_request(tmp_path, **fields)], tmp_path / "out", pipeline=pipeline)
    assert pipeline.calls[0]["system_prompt"] == expected


def test_i2i_editing_instruction_is_the_caption(
    tmp_path: Path, pipeline: RecordingPipeline, image_loader: RecordingImageEditLoader
) -> None:
    _source_image(tmp_path, 64, 32)
    request = _editing_request(
        tmp_path, model_mode="image2image", editing_instruction=INSTRUCTION, vision_path="source.png"
    )
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success" and result.args["editing_instruction"] == INSTRUCTION
    assert result.args["prompt"] == INSTRUCTION
    assert pipeline.calls[0]["prompts"] == [INSTRUCTION]


@pytest.mark.parametrize("system_prompt", [None, "Ignored by the video-editing route."])
def test_video_editing_request_loads_the_aligned_source_and_shares_the_temporal_grid(
    tmp_path: Path,
    pipeline: RecordingPipeline,
    video_loader: RecordingVideoEditingLoader,
    saver: RecordingSaver,
    system_prompt: str | None,
) -> None:
    clip = _clip(tmp_path)
    fields: dict[str, Any] = {
        "model_mode": "video2video",
        "editing_instruction": INSTRUCTION,
        "vision_path": "clip.mp4",
        "seed": 11,
    }
    if system_prompt is not None:
        fields["system_prompt"] = system_prompt
    result = runner.run_inference([_editing_request(tmp_path, **fields)], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success", result.model_dump_json()
    # The original's call: target_fps / max_num_frames / max_pixels / padding_constant from the video_editing defaults.
    assert len(video_loader.calls) == 1
    path, options = video_loader.calls[0]
    assert path.resolve() == clip.resolve()
    assert options == {"target_fps": 16, "max_num_frames": 81, "max_pixels": 262144, "padding_constant": 16}
    assert len(pipeline.calls) == 1
    call = pipeline.calls[0]
    # Geometry and frame count come from the decoded source, not from the request's 81-frame cap.
    assert (call["width"], call["height"], call["num_frames"], call["fps"], call["seed"]) == (320, 192, 9, 16, [11])
    assert call["prompts"] == [INSTRUCTION]  # video_editing defaults carry no duration/resolution template
    assert call["negative_prompts"] is None  # video_editing defaults carry no negative prompt
    assert call["system_prompt"] == SYSTEM_PROMPT_VIDEO_EDITING  # applied unconditionally, as the original did
    assert (call["num_steps"], call["guidance"], call["shift"]) == (35, 7.0, 5.0)  # video_editing, not video2video
    assert call["conditioning_images"] == [None] and "condition_frame_indexes_vision" not in call
    assert call["share_vision_temporal_positions"] is True
    assert len(call["editing_sources"]) == 1
    assert call["editing_sources"][0].dtype == torch.bfloat16
    assert torch.equal(call["editing_sources"][0], video_loader.frames)
    # The decoded frame count and the request fps reach the writer.
    assert saver.calls == [
        (
            (3, 9, 192, 320),
            tmp_path / "out" / "sample" / "vision.mp4",
            {"fps": 16, "sample_args": saver.calls[0][2]["sample_args"]},
        )
    ]
    saved = json.loads((tmp_path / "out" / "sample" / "sample_args.json").read_text())
    assert saved["model_mode"] == "video2video" and saved["editing_instruction"] == INSTRUCTION
    assert saved["num_frames"] == 81 and saved["fps"] == 16 and saved["condition_frame_indexes_vision"] == []
    assert saved["system_prompt"] == system_prompt


def test_request_validation_loads_the_video_editing_defaults_for_the_editing_route_only(
    tmp_path: Path,
    pipeline: RecordingPipeline,
    video_loader: RecordingVideoEditingLoader,
    saver: RecordingSaver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mirrors omni_requests.build_sample: video2video + editing_instruction reads defaults/video_editing.
    real = inferencer._load_modality_defaults
    keys: list[str] = []

    def record(model_mode: str) -> dict[str, Any]:
        keys.append(model_mode)
        return real(model_mode)

    monkeypatch.setattr(inferencer, "_load_modality_defaults", record)
    monkeypatch.setattr(
        inferencer, "load_conditioning_video", lambda path, h, w, max_frames, **kw: torch.zeros(3, max_frames, h, w)
    )
    _clip(tmp_path)
    editing = _editing_request(
        tmp_path, model_mode="video2video", editing_instruction=INSTRUCTION, vision_path="clip.mp4"
    )
    runner.run_inference([editing], tmp_path / "out_edit", pipeline=pipeline)
    assert keys == ["video_editing"]
    continuation = _request(tmp_path, model_mode="video2video", vision_path="clip.mp4", num_frames=17)
    runner.run_inference([continuation], tmp_path / "out_v2v", pipeline=pipeline)
    assert keys == ["video_editing", "video2video"]


@pytest.mark.parametrize(
    "fields,message",
    [
        (
            {
                "model_mode": "video2video",
                "editing_instruction": INSTRUCTION,
                "vision_path": "clip.mp4",
                "condition_frame_indexes_vision": [0, 1],
            },
            r"video editing supports only its default conditioning \(\[\]\)",
        ),
        (
            {"model_mode": "video2video", "editing_instruction": INSTRUCTION, "vision_path": "source.png"},
            r"Video editing requires a video 'vision_path'",
        ),
        (
            {
                "model_mode": "video2video",
                "editing_instruction": INSTRUCTION,
                "vision_path": "clip.mp4",
                "enable_sound": True,
            },
            # RF-032-7 (VTC): the allowlist admits enable_sound on video2video since S2; video editing refuses it with the
            # original's message (omni_requests.py:_validate_video_editing_options, legacy args.py:2282).
            r"Video editing does not support: enable_sound",
        ),
        (
            {"model_mode": "image2image", "prompt": INSTRUCTION},
            r"image2image requires an image vision_path",
        ),
        (
            {"model_mode": "image2image", "prompt": INSTRUCTION, "vision_path": "clip.mp4"},
            r"image2image requires an image vision_path",
        ),
        (
            {
                "model_mode": "image2image",
                "prompt": INSTRUCTION,
                "vision_path": "source.png",
                "condition_frame_indexes_vision": [0, 1],
            },
            r"image2image supports only its default conditioning \(\[0\]\)",
        ),
        (
            {"model_mode": "text2video", "editing_instruction": INSTRUCTION, "num_frames": 17},
            r"editing_instruction requires model_mode='image2image' or model_mode='video2video'",
        ),
    ],
)
def test_editing_requests_are_rejected_before_any_source_is_loaded_or_generated(
    tmp_path: Path,
    pipeline: RecordingPipeline,
    image_loader: RecordingImageEditLoader,
    video_loader: RecordingVideoEditingLoader,
    fields: dict[str, Any],
    message: str,
) -> None:
    _clip(tmp_path)
    _source_image(tmp_path, 64, 32)
    with pytest.raises(ValueError, match=message):
        runner.run_inference([_editing_request(tmp_path, **fields)], tmp_path / "out", pipeline=pipeline)
    assert image_loader.calls == [] and video_loader.calls == [] and pipeline.calls == []


def test_non_editing_calls_carry_no_editing_keywords(
    tmp_path: Path,
    pipeline: RecordingPipeline,
    image_loader: RecordingImageEditLoader,
    video_loader: RecordingVideoEditingLoader,
    saver: RecordingSaver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        inferencer, "load_conditioning_video", lambda path, h, w, max_frames, **kw: torch.zeros(3, max_frames, h, w)
    )
    _clip(tmp_path)
    Image.new("RGB", (64, 36), color=(0, 255, 0)).save(tmp_path / "condition.png")
    requests = [
        ("t2i", _request(tmp_path)),
        ("t2v", _request(tmp_path, num_frames=17)),
        ("i2v", _request(tmp_path, vision_path="condition.png", num_frames=17)),
        ("v2v", _request(tmp_path, model_mode="video2video", vision_path="clip.mp4", num_frames=17)),
    ]
    for name, request in requests:
        runner.run_inference([request], tmp_path / f"out_{name}", pipeline=pipeline)
    assert len(pipeline.calls) == 4
    for (name, _), call in zip(requests, pipeline.calls, strict=True):
        assert "editing_sources" not in call and "share_vision_temporal_positions" not in call, name
        assert call["system_prompt"] is None, name
    assert pipeline.calls[3]["condition_frame_indexes_vision"] == [[0, 1]]
    assert image_loader.calls == [] and video_loader.calls == []


def test_video_editing_loader_failure_is_recorded_as_a_sample_error(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clip(tmp_path)

    def failing_loader(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("Could not load libtorchcodec.")

    monkeypatch.setattr(inferencer, "load_video_editing_source", failing_loader)
    request = _editing_request(
        tmp_path, model_mode="video2video", editing_instruction=INSTRUCTION, vision_path="clip.mp4"
    )
    with pytest.raises(ValueError, match="Error generating sample 'sample': Could not load libtorchcodec") as aborted:
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline)
    assert isinstance(aborted.value.__cause__, RuntimeError)
    receipt = json.loads((tmp_path / "out" / "sample" / "sample_outputs.json").read_text())
    assert receipt["status"] == "error" and "libtorchcodec" in receipt["message"]
    assert pipeline.calls == []


def test_training_batch_adapter_still_rejects_image2image(pipeline: RecordingPipeline) -> None:
    adapter = inferencer.Inferencer.from_executor(pipeline)
    with pytest.raises(ValueError, match="text2image, text2video and image2video only"):
        adapter.generate_batch(
            {"ai_caption": ["A cube."], "video": torch.zeros(1, 3, 1, 8, 8)},
            mode="image2image",
            seed=[9],
            height=8,
            width=8,
            num_frames=1,
            fps=24,
            conditioning_key="video",
        )
    assert pipeline.calls == []


def test_i2i_request_budgets_reach_the_loader_and_set_the_executor_geometry(
    tmp_path: Path, pipeline: RecordingPipeline, image_loader: RecordingImageEditLoader
) -> None:
    # max_pixels / padding_constant are request JSON fields on this route (omni_requests.py Training
    # fields, inferencer._SUPPORTED_FIELDS) and the original read them from the sample (inference.py:909).
    # 640x480 is identity under the image2image defaults (the first test); under 65536 / 16 the loader
    # resizes it to 288x208, so the executor geometry tells the request budget from the hard-coded one.
    _source_image(tmp_path)
    assert get_max_pixels_resized_size(640, 480, 65536, 16) == (288, 208)
    request = _editing_request(
        tmp_path,
        model_mode="image2image",
        prompt=INSTRUCTION,
        vision_path="source.png",
        max_pixels=65536,
        padding_constant=16,
    )
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success", result.model_dump_json()
    assert len(image_loader.calls) == 1
    assert image_loader.calls[0][1] == {"max_pixels": 65536, "padding_constant": 16, "vision_size": None}
    assert len(pipeline.calls) == 1
    call = pipeline.calls[0]
    assert (call["width"], call["height"], call["num_frames"]) == (288, 208, 1)
    assert tuple(call["editing_sources"][0].shape) == (3, 1, 208, 288)
    files = [Path(file) for out in result.outputs for file in out.files]
    assert files == [tmp_path / "out" / "sample" / "vision.png"]
    assert Image.open(files[0]).size == (288, 208)
    saved = json.loads((tmp_path / "out" / "sample" / "sample_args.json").read_text())
    assert (saved["max_pixels"], saved["padding_constant"]) == (65536, 16)
    assert saved["resolution"] is None and saved["aspect_ratio"] is None


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, {"target_fps": 16, "max_num_frames": 81, "max_pixels": 4096, "padding_constant": 8}),
        (
            {"fps": 8, "num_frames": 33},
            {"target_fps": 8, "max_num_frames": 33, "max_pixels": 4096, "padding_constant": 8},
        ),
    ],
    ids=["budgets", "budgets+fps+num_frames"],
)
def test_video_editing_request_budgets_fps_and_frame_cap_reach_the_loader(
    tmp_path: Path,
    pipeline: RecordingPipeline,
    video_loader: RecordingVideoEditingLoader,
    saver: RecordingSaver,
    overrides: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    # The original handed all four loader arguments from the sample (inference.py:935): the budgets are
    # request fields, fps / num_frames keep the video_editing defaults unless the request overrides them.
    # The fake loader's geometry is fixed, so the recorded loader kwargs are the pin here.
    clip = _clip(tmp_path)
    fields: dict[str, Any] = {
        "model_mode": "video2video",
        "editing_instruction": INSTRUCTION,
        "vision_path": "clip.mp4",
        "max_pixels": 4096,
        "padding_constant": 8,
        **overrides,
    }
    result = runner.run_inference([_editing_request(tmp_path, **fields)], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success", result.model_dump_json()
    assert len(video_loader.calls) == 1
    path, options = video_loader.calls[0]
    assert path.resolve() == clip.resolve()
    assert options == expected
    assert len(pipeline.calls) == 1
    call = pipeline.calls[0]
    # Geometry and frame count still come from the decoded source; the request fps reaches the executor and the writer.
    assert (call["width"], call["height"], call["num_frames"], call["fps"]) == (320, 192, 9, expected["target_fps"])
    assert saver.calls[0][2]["fps"] == expected["target_fps"]
    saved = json.loads((tmp_path / "out" / "sample" / "sample_args.json").read_text())
    assert (saved["max_pixels"], saved["padding_constant"]) == (4096, 8)
    assert (saved["fps"], saved["num_frames"]) == (expected["target_fps"], expected["max_num_frames"])


def test_single_frame_video_editing_source_is_rejected_before_generation(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # valid_video_frame_count(available, cap) is 1 when the clip yields 1-4 frames at the target fps
    # (a 5-7 frame 24 fps clip at 16 fps, or num_frames 2-4). The original aborted such a sample only
    # after generation (inference.py:3014: _save_vision writes vision.jpg for a one-frame non-i2i tensor
    # while vision_extension says .mp4, so its written-file assertion failed). The shadow rejects the
    # source before generation: error receipt, nothing generated, nothing written.
    _clip(tmp_path)
    loader = RecordingVideoEditingLoader(frames=1)
    monkeypatch.setattr(inferencer, "load_video_editing_source", loader)
    request = _editing_request(
        tmp_path, model_mode="video2video", editing_instruction=INSTRUCTION, vision_path="clip.mp4"
    )
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline, keep_going=True)[0]
    assert result.status == "error", result.model_dump_json()
    assert result.message is not None and "at least two aligned source frames" in result.message
    assert len(loader.calls) == 1 and pipeline.calls == []
    sample_dir = tmp_path / "out" / "sample"
    assert sorted(path.name for path in sample_dir.glob("vision.*")) == []
    receipt = json.loads((sample_dir / "sample_outputs.json").read_text())
    assert receipt["status"] == "error" and "at least two aligned source frames" in receipt["message"]

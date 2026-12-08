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

"""video2video continuation on the standalone runner: request -> prefix loader call -> executor kwargs.

The TorchCodec loader is replaced by a recording fake (the CPU test environments have no
torchcodec); the executor is the ``RecordingPipeline`` of ``runner_test.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from cosmos_framework.inference import inferencer, runner
from cosmos_framework.inference.runner_test import (  # noqa: F401  # fixture reuse
    RecordingPipeline,
    _request,
    pipeline,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class RecordingVideoLoader:
    """Stands in for ``inferencer.load_conditioning_video``; returns a deterministic ``[3,T,H,W]`` prefix."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, video_path: Path, target_h: int, target_w: int, max_frames: int, *, keep: str = "first"):
        self.calls.append(((video_path, target_h, target_w, max_frames), {"keep": keep}))
        count = 3 * max_frames * target_h * target_w
        return torch.linspace(-1.0, 1.0, count).reshape(3, max_frames, target_h, target_w)  # [3,T,H,W]


@pytest.fixture
def video_loader(monkeypatch: pytest.MonkeyPatch) -> RecordingVideoLoader:
    loader = RecordingVideoLoader()
    monkeypatch.setattr(inferencer, "load_conditioning_video", loader)
    monkeypatch.setattr(inferencer, "_save_vision", lambda video, path, **kwargs: [path])
    return loader


def _clip(tmp_path: Path) -> Path:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not decoded: the loader is a recording fake")
    return clip


@pytest.mark.parametrize("keep", [None, "first", "last"])
def test_v2v_request_loads_the_pixel_prefix_and_conditions_two_latent_frames(
    tmp_path: Path, pipeline: RecordingPipeline, video_loader: RecordingVideoLoader, keep: str | None
) -> None:
    clip = _clip(tmp_path)
    fields: dict[str, Any] = {"model_mode": "video2video", "vision_path": "clip.mp4", "num_frames": 17, "seed": 7}
    if keep is not None:
        fields["condition_video_keep"] = keep
    result = runner.run_inference([_request(tmp_path, **fields)], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success", result.model_dump_json()
    # Exactly the pixel frames of latent prefix [0, 1]: max(indexes) * temporal_compression_factor(4) + 1.
    assert len(video_loader.calls) == 1
    (video_path, target_h, target_w, max_frames), options = video_loader.calls[0]
    assert isinstance(video_path, Path) and video_path.resolve() == clip.resolve()
    assert (target_h, target_w, max_frames) == (192, 320, 5)
    assert options == {"keep": keep or "first"}
    assert len(pipeline.calls) == 1
    call = pipeline.calls[0]
    assert (call["width"], call["height"], call["num_frames"], call["seed"]) == (320, 192, 17, [7])
    assert call["condition_frame_indexes_vision"] == [[0, 1]]
    conditioned = call["conditioning_images"][0]
    assert tuple(conditioned.shape) == (3, 5, 192, 320)
    assert torch.equal(conditioned, torch.linspace(-1.0, 1.0, 3 * 5 * 192 * 320).reshape(3, 5, 192, 320))
    saved = json.loads((tmp_path / "out" / "sample" / "sample_args.json").read_text())
    assert saved["model_mode"] == "video2video"
    assert saved["condition_frame_indexes_vision"] == [0, 1]
    assert saved["condition_video_keep"] == (keep or "first")


@pytest.mark.parametrize(("temporal_compression_factor", "expected_max_frames"), [(4, 5), (8, 9)])
def test_v2v_prefix_length_follows_the_published_temporal_compression_factor(
    tmp_path: Path,
    pipeline: RecordingPipeline,
    video_loader: RecordingVideoLoader,
    temporal_compression_factor: int,
    expected_max_frames: int,
) -> None:
    # The original decodes tokenizer.get_pixel_num_frames(max(indexes) + 1) pixel frames, which the
    # causal Wan codec defines as (n - 1) * temporal_compression_factor + 1 (codecs/wan.py). The
    # inferencer re-derives it from the published model.config.tokenizer scalar, so this pins the
    # derivation against the tokenizer geometry: 5 frames at factor 4, 9 at factor 8, conditioning
    # [0, 1] unchanged. The function-scoped fixture's published view is edited like
    # runner_test.py's temporal_compression_factor = 8 topology probes.
    pipeline.snapshot.config["model"]["config"]["tokenizer"]["temporal_compression_factor"] = (
        temporal_compression_factor
    )
    clip = _clip(tmp_path)
    request = _request(tmp_path, model_mode="video2video", vision_path="clip.mp4", num_frames=17)
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success", result.model_dump_json()
    assert len(video_loader.calls) == 1
    (video_path, target_h, target_w, max_frames), options = video_loader.calls[0]
    assert video_path.resolve() == clip.resolve()
    assert (target_h, target_w, max_frames) == (192, 320, expected_max_frames)
    assert options == {"keep": "first"}
    assert len(pipeline.calls) == 1
    call = pipeline.calls[0]
    assert call["condition_frame_indexes_vision"] == [[0, 1]]
    assert tuple(call["conditioning_images"][0].shape) == (3, expected_max_frames, 192, 320)


def test_mp4_request_without_model_mode_resolves_to_video2video(
    tmp_path: Path, pipeline: RecordingPipeline, video_loader: RecordingVideoLoader
) -> None:
    _clip(tmp_path)
    request = _request(tmp_path, vision_path="clip.mp4", num_frames=17)
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success" and result.args["model_mode"] == "video2video"
    assert [call[0][3] for call in video_loader.calls] == [5]
    assert pipeline.calls[0]["condition_frame_indexes_vision"] == [[0, 1]]


@pytest.mark.parametrize("indexes", [[0]])
def test_v2v_rejects_non_default_conditioning_before_download_or_generation(
    tmp_path: Path, pipeline: RecordingPipeline, video_loader: RecordingVideoLoader, indexes: list[int]
) -> None:
    _clip(tmp_path)
    request = _request(
        tmp_path,
        model_mode="video2video",
        vision_path="clip.mp4",
        num_frames=17,
        condition_frame_indexes_vision=indexes,
    )
    with pytest.raises(ValueError, match=r"video2video supports only its default conditioning \(\[0, 1\]\)"):
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline)
    assert video_loader.calls == [] and pipeline.calls == []


def test_i2v_and_t2v_calls_carry_no_explicit_conditioning_indexes(
    tmp_path: Path, pipeline: RecordingPipeline, video_loader: RecordingVideoLoader
) -> None:
    Image.new("RGB", (64, 36), color=(0, 255, 0)).save(tmp_path / "condition.png")
    i2v = _request(tmp_path, vision_path="condition.png", num_frames=17)
    runner.run_inference([i2v], tmp_path / "out_i2v", pipeline=pipeline)
    t2v = _request(tmp_path, num_frames=17)
    runner.run_inference([t2v], tmp_path / "out_t2v", pipeline=pipeline)
    assert len(pipeline.calls) == 2
    i2v_call, t2v_call = pipeline.calls
    assert "condition_frame_indexes_vision" not in i2v_call and "condition_frame_indexes_vision" not in t2v_call
    assert tuple(i2v_call["conditioning_images"][0].shape) == (3, 192, 320)
    assert t2v_call["conditioning_images"] == [None]
    assert video_loader.calls == []


def test_i2v_still_rejects_two_frame_conditioning(
    tmp_path: Path, pipeline: RecordingPipeline, video_loader: RecordingVideoLoader
) -> None:
    Image.new("RGB", (64, 36)).save(tmp_path / "condition.png")
    request = _request(
        tmp_path,
        model_mode="image2video",
        vision_path="condition.png",
        num_frames=17,
        condition_frame_indexes_vision=[0, 1],
    )
    with pytest.raises(ValueError, match=r"I2V supports only first-frame image conditioning \(\[0\]\)"):
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline)
    assert pipeline.calls == []


def test_v2v_with_an_image_vision_path_conditions_both_latent_frames_from_the_image(
    tmp_path: Path, pipeline: RecordingPipeline, video_loader: RecordingVideoLoader
) -> None:
    # The original repeats the image into the conditioned pixel prefix (build_conditioned_video_batch)
    # and conditions latent frames [0, 1]; the executor pads a [3,H,W] image the same way once it
    # receives the sample's indexes (video_prefix_conditioning_regression_test.py), so the keyword
    # is keyed on the sample's mode, not on the loader branch.
    Image.new("RGB", (64, 36), color=(0, 0, 255)).save(tmp_path / "condition.png")
    request = _request(
        tmp_path,
        model_mode="video2video",
        vision_path="condition.png",
        num_frames=17,
        condition_frame_indexes_vision=[0, 1],
    )
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success", result.model_dump_json()
    assert video_loader.calls == []  # the image loader serves an image vision_path
    assert len(pipeline.calls) == 1
    call = pipeline.calls[0]
    assert call["condition_frame_indexes_vision"] == [[0, 1]]
    assert tuple(call["conditioning_images"][0].shape) == (3, 192, 320)
    saved = json.loads((tmp_path / "out" / "sample" / "sample_args.json").read_text())
    assert saved["model_mode"] == "video2video" and saved["condition_frame_indexes_vision"] == [0, 1]


def test_v2v_with_an_image_vision_path_and_default_conditioning_is_rejected_explicitly(
    tmp_path: Path, pipeline: RecordingPipeline, video_loader: RecordingVideoLoader
) -> None:
    # Without explicit indexes an image vision_path resolves to [0], which is not the video2video
    # conditioning of this route: rejected before any download or generation, never run as I2V.
    Image.new("RGB", (64, 36)).save(tmp_path / "condition.png")
    request = _request(tmp_path, model_mode="video2video", vision_path="condition.png", num_frames=17)
    with pytest.raises(ValueError, match=r"Resolved conditioning must be .*\[0, 1\] for V2V"):
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline)
    assert video_loader.calls == [] and pipeline.calls == []


def test_v2v_without_a_vision_path_hands_the_executor_its_indexes_and_no_tensor(
    tmp_path: Path, pipeline: RecordingPipeline, video_loader: RecordingVideoLoader
) -> None:
    # The executor call carries the sample's two conditioned frames with no conditioning tensor, so
    # MoTPipelineExecutor.generate_latents rejects it ("Conditioned latent frames need a conditioning
    # tensor.", video_prefix_conditioning_regression_test.py) instead of generating plain T2V under a
    # video2video receipt. The recording executor here has no such guard.
    request = _request(tmp_path, model_mode="video2video", num_frames=17, condition_frame_indexes_vision=[0, 1])
    result = runner.run_inference([request], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success" and result.args["condition_frame_indexes_vision"] == [0, 1]
    assert video_loader.calls == [] and len(pipeline.calls) == 1
    call = pipeline.calls[0]
    assert call["conditioning_images"] == [None]
    assert call["condition_frame_indexes_vision"] == [[0, 1]]


def test_video_loader_failure_is_recorded_as_a_sample_error(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clip(tmp_path)

    def failing_loader(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("Video conditioning requires torchcodec (torchcodec.decoders.VideoDecoder).")

    monkeypatch.setattr(inferencer, "load_conditioning_video", failing_loader)
    request = _request(tmp_path, model_mode="video2video", vision_path="clip.mp4", num_frames=17)
    with pytest.raises(
        ValueError, match="Error generating sample 'sample': Video conditioning requires torchcodec"
    ) as aborted:
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline)
    assert isinstance(aborted.value.__cause__, RuntimeError)
    receipt = json.loads((tmp_path / "out" / "sample" / "sample_outputs.json").read_text())
    assert receipt["status"] == "error" and "requires torchcodec" in receipt["message"]
    assert pipeline.calls == []


def test_training_batch_adapter_still_rejects_video2video(pipeline: RecordingPipeline) -> None:
    adapter = inferencer.Inferencer.from_executor(pipeline)
    with pytest.raises(ValueError, match="text2image, text2video and image2video only"):
        adapter.generate_batch(
            {"ai_caption": ["A cube."], "video": torch.zeros(1, 3, 5, 8, 8)},
            mode="video2video",
            seed=[9],
            height=8,
            width=8,
            num_frames=5,
            fps=24,
            conditioning_key="video",
        )
    assert pipeline.calls == []

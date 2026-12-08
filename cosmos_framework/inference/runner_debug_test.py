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

"""``--debug`` on the standalone route (RF-030-outputs): the original ``sample_data.*`` dump before generation and
the ``output.*`` dump after the guardrail, listed in the receipt, with the recorded legacy key sets."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from cosmos_framework.inference import runner
from cosmos_framework.inference.runner_test import (  # noqa: F401  # fixture reuse
    RecordingPipeline,
    _request,
    pipeline,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _dumps(sample_dir: Path) -> tuple[dict[str, torch.Tensor], dict]:
    tensors = load_file(str(sample_dir / "sample_data.safetensors"))
    with (sample_dir / "sample_data.pickle").open("rb") as handle:
        return tensors, pickle.load(handle)


def test_debug_t2i_dumps_the_original_batch_and_output(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    results = runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, debug=True)
    assert results[0].status == "success"
    sample_dir = tmp_path / "out" / "sample"
    assert sorted(path.name for path in sample_dir.iterdir()) == [
        "output.safetensors",
        "sample_args.json",
        "sample_data.pickle",
        "sample_data.safetensors",
        "sample_outputs.json",
        "vision.jpg",
    ]
    tensors, pickled = _dumps(sample_dir)
    # The recorded legacy t2i dump (rf030_outputs/legacy_layout.md).
    # legacy T' f7c4262841e (inference.py:2314-2315): the plain batch carries the non-rig singleton -1 (VTC-231)
    assert set(tensors) == {
        "num_frames",
        "conditioning_fps",
        "fps",
        "image_size[0]",
        "images[0]",
        "t5_text_embeddings",
        "view_indices_selection",
    }
    assert (
        tensors["view_indices_selection"].tolist() == [[-1]] and tensors["view_indices_selection"].dtype == torch.int64
    )
    assert tensors["num_frames"].tolist() == [1] and tensors["num_frames"].dtype == torch.int64
    assert tensors["fps"].tolist() == [24.0] and tensors["conditioning_fps"].tolist() == [24.0]
    assert tensors["image_size[0]"].tolist() == [[256.0, 256.0, 256.0, 256.0]]
    assert tensors["images[0]"].shape == (1, 3, 1, 256, 256) and tensors["images[0]"].dtype == torch.float32
    assert not tensors["images[0]"].any()
    assert (
        tensors["t5_text_embeddings"].shape == (1, 512, 1024) and tensors["t5_text_embeddings"].dtype == torch.bfloat16
    )
    assert pickled == {
        "is_preprocessed": True,
        "ai_caption": ["A red cube. This image is of 256x256 resolution."],
        "neg_ai_caption": [""],
    } or set(pickled) == {"is_preprocessed", "ai_caption", "neg_ai_caption"}
    # The decoded output after the guardrail: the stub returns zeros in its own dtype (the real decoder
    # returns float32, as the recording shows), mapped to 0.5 in [0, 1].
    output = load_file(str(sample_dir / "output.safetensors"))
    assert set(output) == {"vision"} and output["vision"].shape == (3, 1, 256, 256)
    assert output["vision"].dtype == pipeline.dtype and torch.all(output["vision"] == 0.5)
    receipt = json.loads((sample_dir / "sample_outputs.json").read_text())
    assert [Path(path).name for path in receipt["outputs"][0]["files"]] == ["output.safetensors", "vision.jpg"]


def test_debug_dumps_happen_once_on_the_save_pass(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    runner.run_inference(
        [_request(tmp_path)],
        tmp_path / "out",
        pipeline=pipeline,
        debug=True,
        benchmark=True,
        warmup=1,
        num_iterations=2,
    )
    assert len(pipeline.calls) == 3
    sample_dir = tmp_path / "out" / "sample"
    assert (sample_dir / "sample_data.safetensors").exists() and (sample_dir / "output.safetensors").exists()
    document = json.loads((tmp_path / "out" / "benchmark.json").read_text())
    assert len(document["all"]["[warmup] OmniInference.save_outputs"]) == 1


def test_debug_i2v_dump_repeats_the_conditioning_image_like_the_original(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    pixels = np.zeros((64, 64, 3), dtype=np.uint8)
    pixels[..., 0] = 200
    Image.fromarray(pixels, mode="RGB").save(tmp_path / "frame.png")
    request = _request(tmp_path, model_mode="image2video", num_frames=5, vision_path=str(tmp_path / "frame.png"))
    assert runner.run_inference([request], tmp_path / "out", pipeline=pipeline, debug=True)[0].status == "success"
    tensors, pickled = _dumps(tmp_path / "out" / "sample")
    assert set(tensors) == {
        "num_frames",
        "conditioning_fps",
        "fps",
        "image_size[0]",
        "video[0]",
        "t5_text_embeddings",
        "view_indices_selection",  # legacy T' f7c4262841e (VTC-231)
    }
    assert tensors["view_indices_selection"].tolist() == [[-1]]
    video = tensors["video[0]"]
    assert video.dtype == torch.bfloat16 and video.shape[2] == 5
    # build_conditioned_video_batch repeated the conditioning frame over the clip (recording: all frames nonzero).
    assert all(torch.equal(video[:, :, t], video[:, :, 0]) for t in range(5)) and video.any()
    assert set(pickled) == {
        "is_preprocessed",
        "sequence_plan",
        "ai_caption",
        "neg_ai_caption",
        "_prompt_upsampling_images",
    }
    assert isinstance(pickled["_prompt_upsampling_images"][0], Image.Image)
    assert pickled["_prompt_upsampling_images"][0].size == (320, 192)  # the i2v default 16:9 bucket at "256"


def test_debug_reasoner_dump_is_the_original_text_only_batch(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    request = _request(tmp_path, model_mode="reasoner", prompt="Describe.")
    assert runner.run_inference([request], tmp_path / "out", pipeline=pipeline, debug=True)[0].status == "success"
    sample_dir = tmp_path / "out" / "sample"
    assert not (sample_dir / "sample_data.safetensors").exists()
    with (sample_dir / "sample_data.pickle").open("rb") as handle:
        pickled = pickle.load(handle)
    # inference.py:876-892: the prompt and the two media slots (None on the text-only route).
    assert pickled == {"ai_caption": ["Describe."], "reasoner_images": [None], "reasoner_videos": [None]}


def test_without_debug_no_dump_is_written(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline)
    names = {path.name for path in (tmp_path / "out" / "sample").iterdir()}
    assert not any(name.startswith(("sample_data", "output.")) for name in names)

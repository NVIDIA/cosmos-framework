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

"""LR-to-HR output-boundary adaptation, ported from the legacy ``inference_test.py`` (a51298a600c)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import av
import pytest
import torch

from cosmos_framework.data.generator.conditioning.high_resolution_adapter import (
    build_resolution_adapter_plan,
)
from cosmos_framework.inference.postprocessing.media import _save_vision
from cosmos_framework.inference.postprocessing.super_resolution import (
    apply_resolution_adapter_output,
    crop_super_resolution_output_to_content,
)
from cosmos_framework.inference.preprocessing import super_resolution
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode
from cosmos_framework.inference.preprocessing.resolution_presets import IMAGE_RES_SIZE_INFO

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_resolution_adapter_output_is_validated_resized_and_saved_exactly(tmp_path: Path) -> None:
    capability = SimpleNamespace(
        modality="video2video",
        lr_resolution="lr",
        hr_resolution="hr",
        num_frames=2,
    )
    plan = build_resolution_adapter_plan(
        policy="quality_first",
        capabilities=[capability],
        resolution_sizes={"lr": {"16,9": (16, 8)}, "hr": {"16,9": (32, 16)}},
        modality="video2video",
        num_frames=2,
        aspect_ratio="16,9",
        requested_input_size=(16, 8),
        requested_output_size=(16, 8),
    )

    invalid_output = torch.zeros(3, 2, 14, 32)  # [C,T,H_invalid,W_model]
    with pytest.raises(ValueError, match="expected model output"):
        apply_resolution_adapter_output(invalid_output, plan)

    model_output = torch.zeros(3, 2, 16, 32)  # [C,T,H_model,W_model]
    adapted = apply_resolution_adapter_output(model_output, plan)  # [C,T,H_requested,W_requested]
    assert tuple(adapted.shape) == (3, 2, 8, 16)

    output_path = tmp_path / "vision.mp4"
    sample_args = SimpleNamespace(
        model_mode=ModelMode.VIDEO2VIDEO,
        video_save_quality=10,
        image_save_quality=95,
        save_preview=False,
    )
    assert _save_vision(adapted, output_path, fps=12, sample_args=cast(Any, sample_args)) == [output_path]
    with av.open(str(output_path)) as container:
        stream = container.streams.video[0]
        assert (stream.width, stream.height) == plan.requested_output_size


def test_resolution_adapter_output_drops_the_padding_rows_of_the_hr_bucket() -> None:
    capability = SimpleNamespace(modality="image2image", lr_resolution="544", hr_resolution="1080", num_frames=1)
    plan = build_resolution_adapter_plan(
        policy="cost_first",
        capabilities=[capability],
        resolution_sizes=IMAGE_RES_SIZE_INFO,
        modality="image2image",
        num_frames=1,
        aspect_ratio="16,9",
        requested_input_size=(1280, 720),
        requested_output_size=(1920, 1080),
    )
    model_output = torch.zeros(3, 1, 1088, 1920)  # [C,T,H_model,W_model]
    model_output[..., 1080:, :] = 1.0  # [C,T,8,W_model]: the bucket's padding rows

    adapted = apply_resolution_adapter_output(model_output, plan)  # [C,T,H_requested,W_requested]

    assert tuple(adapted.shape) == (3, 1, 1080, 1920)
    assert torch.all(adapted == 0)


@pytest.mark.parametrize(
    ("lr_source_size", "lr_bucket_size", "adapter_plan", "expected_hw"),
    [
        ((960, 540), (960, 544), None, (1080, 1920)),
        ((480, 270), (480, 272), None, (1080, 1920)),
        ((960, 544), (960, 544), None, (1088, 1920)),
        ((960, 540), (960, 544), object(), (1088, 1920)),
    ],
)
def test_super_resolution_output_is_cropped_to_padded_lr_content(
    monkeypatch: pytest.MonkeyPatch,
    lr_source_size: tuple[int, int],
    lr_bucket_size: tuple[int, int],
    adapter_plan: object | None,
    expected_hw: tuple[int, int],
) -> None:
    monkeypatch.setattr(super_resolution, "probe_super_resolution_source_size", lambda _path: lr_source_size)
    sample_args = SimpleNamespace(
        lr_vision_path="lr.mp4",
        lr_vision_size=lr_bucket_size,
        resolution_adapter_plan=adapter_plan,
        vision_size=(1920, 1088),
    )
    vision_cthw = torch.zeros(3, 2, 1088, 1920)  # [C,T,H,W]

    cropped = crop_super_resolution_output_to_content(vision_cthw, cast(Any, sample_args))

    assert tuple(cropped.shape[-2:]) == expected_hw

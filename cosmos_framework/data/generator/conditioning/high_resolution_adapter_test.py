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

from types import SimpleNamespace
from typing import cast

import pytest

from cosmos_framework.data.generator.conditioning.high_resolution_adapter import (
    ResolutionAdapterPolicy,
    build_resolution_adapter_plan,
)
from cosmos_framework.datasets.generator.utils import IMAGE_RES_SIZE_INFO, VIDEO_RES_SIZE_INFO

_RESOLUTION_SIZES = {
    "540": {"16,9": (960, 540), "9,16": (540, 960)},
    "720": {"16,9": (1280, 720), "9,16": (720, 1280)},
    "1080": {"16,9": (1920, 1080), "9,16": (1080, 1920)},
    "2560x1440": {"16,9": (2560, 1440), "9,16": (1440, 2560)},
}


def _capability(modality: str, *, lr_resolution: str, hr_resolution: str, num_frames: int) -> SimpleNamespace:
    return SimpleNamespace(
        modality=modality,
        lr_resolution=lr_resolution,
        hr_resolution=hr_resolution,
        num_frames=num_frames,
    )


def _capabilities(modality: str, num_frames: int) -> list[SimpleNamespace]:
    return [
        _capability(modality, lr_resolution="540", hr_resolution="1080", num_frames=num_frames),
        _capability(modality, lr_resolution="720", hr_resolution="2560x1440", num_frames=num_frames),
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_exact_pair_is_passthrough() -> None:
    plan = build_resolution_adapter_plan(
        policy="cost_first",
        capabilities=_capabilities("image2image", 1),
        resolution_sizes=_RESOLUTION_SIZES,
        modality="image2image",
        num_frames=1,
        aspect_ratio="16,9",
        requested_input_size=(960, 540),
        requested_output_size=(1920, 1080),
    )

    assert plan.route == "exact"
    assert (plan.capability_lr_resolution, plan.capability_hr_resolution) == ("540", "1080")
    assert plan.input_operation.method == "none"
    assert plan.output_operation.method == "none"


@pytest.mark.L0
@pytest.mark.CPU
def test_quality_and_cost_policies_record_distinct_conversions() -> None:
    common = {
        "capabilities": _capabilities("video2video", 17),
        "resolution_sizes": _RESOLUTION_SIZES,
        "modality": "video2video",
        "num_frames": 17,
        "aspect_ratio": "16,9",
        "requested_input_size": (1280, 720),
        "requested_output_size": (1920, 1080),
    }
    quality_plan = build_resolution_adapter_plan(policy="quality_first", **common)
    cost_plan = build_resolution_adapter_plan(policy="cost_first", **common)

    assert quality_plan.route == "quality_first"
    assert (quality_plan.capability_lr_resolution, quality_plan.capability_hr_resolution) == (
        "720",
        "2560x1440",
    )
    assert quality_plan.input_operation.method == "none"
    assert quality_plan.output_operation.method == "resize"
    assert quality_plan.output_operation.source_size == (2560, 1440)
    assert quality_plan.output_operation.target_size == (1920, 1080)

    assert cost_plan.route == "cost_first"
    assert (cost_plan.capability_lr_resolution, cost_plan.capability_hr_resolution) == ("540", "1080")
    assert cost_plan.input_operation.method == "resize"
    assert cost_plan.input_operation.source_size == (1280, 720)
    assert cost_plan.input_operation.target_size == (960, 540)
    assert cost_plan.output_operation.method == "none"


@pytest.mark.L0
@pytest.mark.CPU
def test_aspect_change_is_rejected() -> None:
    with pytest.raises(ValueError, match="matching input and output aspect ratios"):
        build_resolution_adapter_plan(
            policy="cost_first",
            capabilities=_capabilities("image2image", 1),
            resolution_sizes=_RESOLUTION_SIZES,
            modality="image2image",
            num_frames=1,
            aspect_ratio="16,9",
            requested_input_size=(1024, 768),
            requested_output_size=(1920, 1080),
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_orientation_change_is_rejected() -> None:
    with pytest.raises(ValueError, match="does not rotate or transpose"):
        build_resolution_adapter_plan(
            policy="cost_first",
            capabilities=_capabilities("image2image", 1),
            resolution_sizes=_RESOLUTION_SIZES,
            modality="image2image",
            num_frames=1,
            aspect_ratio="16,9",
            requested_input_size=(720, 1280),
            requested_output_size=(1920, 1080),
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("modality", "num_frames"), (("image2image", 1), ("video2video", 17)))
@pytest.mark.parametrize(
    ("aspect_ratio", "requested_input_size", "requested_output_size", "model_input_size", "model_output_size"),
    (
        ("16,9", (1280, 720), (1920, 1080), (1280, 720), (2560, 1440)),
        ("9,16", (720, 1280), (1080, 1920), (720, 1280), (1440, 2560)),
    ),
)
def test_image_and_video_use_the_same_pair_selection(
    modality: str,
    num_frames: int,
    aspect_ratio: str,
    requested_input_size: tuple[int, int],
    requested_output_size: tuple[int, int],
    model_input_size: tuple[int, int],
    model_output_size: tuple[int, int],
) -> None:
    plan = build_resolution_adapter_plan(
        policy="quality_first",
        capabilities=_capabilities(modality, num_frames),
        resolution_sizes=_RESOLUTION_SIZES,
        modality=modality,
        num_frames=num_frames,
        aspect_ratio=aspect_ratio,
        requested_input_size=requested_input_size,
        requested_output_size=requested_output_size,
    )

    assert plan.model_input_size == model_input_size
    assert plan.model_output_size == model_output_size


@pytest.mark.L0
@pytest.mark.CPU
def test_quality_first_rejects_source_resampling() -> None:
    with pytest.raises(ValueError, match="No 'quality_first'.*route"):
        build_resolution_adapter_plan(
            policy="quality_first",
            capabilities=[_capability("image2image", lr_resolution="540", hr_resolution="1080", num_frames=1)],
            resolution_sizes=_RESOLUTION_SIZES,
            modality="image2image",
            num_frames=1,
            aspect_ratio="16,9",
            requested_input_size=(1280, 720),
            requested_output_size=(1920, 1080),
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_unsafe_unmatched_pair_is_rejected_instead_of_upscaling() -> None:
    with pytest.raises(ValueError, match="No 'cost_first'.*route"):
        build_resolution_adapter_plan(
            policy="cost_first",
            capabilities=[_capability("video2video", lr_resolution="720", hr_resolution="2560x1440", num_frames=17)],
            resolution_sizes=_RESOLUTION_SIZES,
            modality="video2video",
            num_frames=17,
            aspect_ratio="16,9",
            requested_input_size=(960, 540),
            requested_output_size=(1920, 1080),
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_unknown_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported resolution-adapter policy"):
        build_resolution_adapter_plan(
            policy=cast(ResolutionAdapterPolicy, "unknown"),
            capabilities=_capabilities("image2image", 1),
            resolution_sizes=_RESOLUTION_SIZES,
            modality="image2image",
            num_frames=1,
            aspect_ratio="16,9",
            requested_input_size=(1280, 720),
            requested_output_size=(1920, 1080),
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_video_output_with_odd_dimension_is_rejected() -> None:
    with pytest.raises(ValueError, match="must both be even"):
        build_resolution_adapter_plan(
            policy="quality_first",
            capabilities=_capabilities("video2video", 17),
            resolution_sizes=_RESOLUTION_SIZES,
            modality="video2video",
            num_frames=17,
            aspect_ratio="16,9",
            requested_input_size=(1280, 720),
            requested_output_size=(1872, 1053),
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_cost_first_can_downsize_both_boundaries() -> None:
    plan = build_resolution_adapter_plan(
        policy="cost_first",
        capabilities=_capabilities("image2image", 1),
        resolution_sizes=_RESOLUTION_SIZES,
        modality="image2image",
        num_frames=1,
        aspect_ratio="16,9",
        requested_input_size=(1280, 720),
        requested_output_size=(1600, 900),
    )

    assert plan.route == "cost_first"
    assert plan.input_operation.source_size == (1280, 720)
    assert plan.input_operation.target_size == (960, 540)
    assert plan.output_operation.source_size == (1920, 1080)
    assert plan.output_operation.target_size == (1600, 900)


@pytest.mark.L0
@pytest.mark.CPU
def test_output_boundary_upscale_is_rejected() -> None:
    with pytest.raises(ValueError, match="No 'cost_first'.*route"):
        build_resolution_adapter_plan(
            policy="cost_first",
            capabilities=[_capability("image2image", lr_resolution="540", hr_resolution="1080", num_frames=1)],
            resolution_sizes=_RESOLUTION_SIZES,
            modality="image2image",
            num_frames=1,
            aspect_ratio="16,9",
            requested_input_size=(1280, 720),
            requested_output_size=(2560, 1440),
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("modality", "num_frames", "resolution_sizes"),
    (("image2image", 1, IMAGE_RES_SIZE_INFO), ("video2video", 17, VIDEO_RES_SIZE_INFO)),
)
def test_16_9_request_uses_the_content_of_the_padded_1080p_buckets(
    modality: str,
    num_frames: int,
    resolution_sizes: dict[str, dict[str, tuple[int, int]]],
) -> None:
    # 960x544 and 1920x1088 hold 960x540 and 1920x1080 of 16:9 content above their padding rows. The
    # 720 -> 1080 route maps the unpadded 1280x720 LR onto all 1088 HR rows, so it cannot output exact 16:9.
    plan = build_resolution_adapter_plan(
        policy="cost_first",
        capabilities=[
            _capability(modality, lr_resolution="544", hr_resolution="1080", num_frames=num_frames),
            _capability(modality, lr_resolution="720", hr_resolution="1080", num_frames=num_frames),
        ],
        resolution_sizes=resolution_sizes,
        modality=modality,
        num_frames=num_frames,
        aspect_ratio="16,9",
        requested_input_size=(1280, 720),
        requested_output_size=(1920, 1080),
    )

    assert plan.route == "cost_first"
    assert (plan.capability_lr_resolution, plan.capability_hr_resolution) == ("544", "1080")
    assert (plan.model_input_size, plan.model_output_size) == ((960, 544), (1920, 1088))
    assert (plan.model_input_content_size, plan.model_output_content_size) == ((960, 540), (1920, 1080))
    assert (plan.input_operation.method, plan.input_operation.target_size) == ("resize", (960, 540))
    assert (plan.output_operation.method, plan.output_operation.source_size) == ("none", (1920, 1080))


@pytest.mark.L0
@pytest.mark.CPU
def test_qhd_request_on_the_unpadded_720_to_1440_route_is_exact() -> None:
    plan = build_resolution_adapter_plan(
        policy="quality_first",
        capabilities=[_capability("video2video", lr_resolution="720", hr_resolution="1440", num_frames=17)],
        resolution_sizes=VIDEO_RES_SIZE_INFO,
        modality="video2video",
        num_frames=17,
        aspect_ratio="16,9",
        requested_input_size=(1280, 720),
        requested_output_size=(2560, 1440),
    )

    assert plan.route == "exact"
    assert plan.model_input_content_size == plan.model_input_size == (1280, 720)
    assert plan.model_output_content_size == plan.model_output_size == (2560, 1440)

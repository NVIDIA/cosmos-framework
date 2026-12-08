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

"""Joint camera + radar inference noise: legacy shared seed vs radar_independent_inference_noise."""

from __future__ import annotations

from types import MethodType, SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import torch

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.runtime.device import arch_invariant_rand
from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

_VISION = (4, 12, 8, 8)
_RADAR = (8, 9, 4, 8)
_NV = 4 * 12 * 8 * 8
_NR = 8 * 9 * 4 * 8


def _noise(
    seeds: list[int], vision_counts: list[int], radar_counts: list[int], independent: bool, prefix: int = 0
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Run the real inference noising; mock only encoding, text and packing (as the LiDAR tests do)."""
    items: dict[str, list[torch.Tensor]] = {"vision": [], "radar": []}
    masks: dict[str, list[torch.Tensor]] = {"vision": [], "radar": []}
    for modality, shape, counts in (("vision", _VISION, vision_counts), ("radar", _RADAR, radar_counts)):
        for count in counts:
            for item_idx in range(count):
                items[modality].append(torch.full(shape, 2.5 + item_idx))  # [C,T,H,W]
                mask = torch.zeros(shape[1], 1, 1)  # [T,1,1]
                # Every item but the last is a control (fully conditioned); the last keeps a clean prefix.
                mask[: prefix if item_idx == count - 1 else mask.shape[0]] = 1.0
                masks[modality].append(mask)
    clean = GenerationDataClean(
        batch_size=len(seeds),
        is_image_batch=False,
        x0_tokens_vision=items["vision"],
        x0_tokens_radar=items["radar"] or None,
        num_vision_items_per_sample=vision_counts,
        num_radar_items_per_sample=radar_counts,
        num_views_per_vision_item=[1] * sum(vision_counts),
    )
    plans = [
        SequencePlan(has_text=True, has_vision=nv > 0, has_radar=nr > 0)
        for nv, nr in zip(vision_counts, radar_counts, strict=True)
    ]
    packed = SimpleNamespace(
        vision=SimpleNamespace(condition_mask=masks["vision"]) if items["vision"] else None,
        lidar=None,
        radar=SimpleNamespace(condition_mask=masks["radar"]) if items["radar"] else None,
    )
    model = cast(
        Any,
        SimpleNamespace(
            input_video_key="video",
            input_image_key="images",
            input_caption_key="ai_caption",
            config=SimpleNamespace(action_gen=False, sound_gen=False, radar_independent_inference_noise=independent),
            tensor_kwargs_fp32={"dtype": torch.float32, "device": "cpu"},
            get_data_and_condition=MagicMock(return_value=clean),
            _release_inference_raw_vision=MagicMock(),
            _apply_inference_caption_plan=MagicMock(),
            _get_inference_text_tokens=MagicMock(return_value=([[1]] * len(seeds), [[2]] * len(seeds))),
            pack_input_sequence=MagicMock(return_value=packed),
            _derive_include_end_of_generation_token=MagicMock(return_value=False),
        ),
    )
    model.pipeline = model
    model.prepare_sampling_batch = MethodType(MoTPipeline.prepare_sampling_batch, model)
    out = MoTPipelineExecutor._prepare_inference_data(
        model, {"sequence_plan": plans, "ai_caption": ["street"] * len(seeds)}, seeds, has_negative_prompt=False
    )
    return out[4], out[5], out[6]


def test_flag_defaults_off() -> None:
    assert MoTPipelineConfig().radar_independent_inference_noise is False


def test_legacy_radar_noise_repeats_the_camera_noise() -> None:
    """The bug the flag fixes: generated radar noise starts with the camera target's noise."""
    noise, _, masks = _noise([7], [2], [2], independent=False)
    camera_target = noise[0][_NV : 2 * _NV]  # [N_vision]
    radar_target = noise[0][2 * _NV + _NR :]  # [N_radar]
    assert torch.equal(radar_target, camera_target[:_NR])


@pytest.mark.parametrize("prefix", [0, 3])
def test_independent_radar_noise_is_uncorrelated_and_keeps_camera_and_conditions(prefix: int) -> None:
    noise, references, masks = _noise([0, 42], [2, 2], [2, 2], independent=True, prefix=prefix)
    legacy, _, _ = _noise([0, 42], [2, 2], [2, 2], independent=False, prefix=prefix)
    assert not torch.equal(noise[0][-_NR:], noise[1][-_NR:])
    for seed, state, old, reference, mask in zip([0, 42], noise, legacy, references, masks, strict=True):
        # Camera noise is untouched by the flag.
        torch.testing.assert_close(state[: 2 * _NV], old[: 2 * _NV], rtol=0, atol=0)
        expected_rgb = arch_invariant_rand(_VISION, torch.float32, "cpu", seed).flatten()  # [N_vision]
        rgb_mask = mask[_NV : 2 * _NV]  # [N_vision]
        assert torch.equal(state[_NV : 2 * _NV][rgb_mask == 0], expected_rgb[rgb_mask == 0])
        radar = state[2 * _NV + _NR :]  # [N_radar]
        generated = (rgb_mask[:_NR] == 0) & (mask[2 * _NV + _NR :] == 0)  # [N_radar]
        paired = torch.stack((state[_NV : _NV + _NR][generated], radar[generated]))  # [2,N_generated]
        assert abs(torch.corrcoef(paired)[0, 1].item()) < 0.1
        # Conditioned entries still hold the clean reference.
        assert torch.equal(state[mask == 1], reference[mask == 1])


def test_independent_radar_noise_is_repeatable_across_batching() -> None:
    noise, _, _ = _noise([17, 42], [2, 1], [2, 2], independent=True, prefix=1)
    for idx, (seed, nv) in enumerate(zip([17, 42], [2, 1], strict=True)):
        alone, _, _ = _noise([seed], [nv], [2], independent=True, prefix=1)
        assert torch.equal(noise[idx], alone[0])


def test_radar_only_samples_keep_the_legacy_seed() -> None:
    noise, _, _ = _noise([2**32 - 1], [0], [1], independent=True)
    expected = arch_invariant_rand(_RADAR, torch.float32, "cpu", 2**32 - 1).flatten()  # [N_radar]
    assert torch.equal(noise[0][-_NR:], expected)

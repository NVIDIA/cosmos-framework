# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared fixtures for owner packing, coalesced transport and CP noise replay."""

from dataclasses import fields, is_dataclass
from functools import partial
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing.common.sequence import SequencePlan
from cosmos_framework.data.sequence_packing.generator.packers import pack_input_sequence


def assert_packing_equal(actual: Any, expected: Any) -> None:
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif is_dataclass(expected):
        for field in fields(expected):
            assert_packing_equal(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected, strict=True):
            assert_packing_equal(a, e)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_packing_equal(actual[key], expected[key])
    else:
        assert actual == expected


def make_packer(kind: str) -> tuple[Any, GenerationDataClean]:
    views = 2 if kind == "multiview" else 1
    data = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=[torch.randn(1, 2, 3 * views, 4, 4), torch.randn(1, 2, 3 * views, 2, 4)],  # list[[1,C,T,H,W]]
        fps_vision=torch.tensor([24.0, 30.0]),  # [B]
        num_views_per_vision_item=[views, views] if views > 1 else None,
    )
    plans = [SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0]) for _ in range(2)]
    if kind == "mixed":
        plans[1].has_action = plans[1].has_sound = plans[1].has_lidar = plans[1].has_radar = True
        data.x0_tokens_action = [torch.randn(3, 4)]  # list[[T,D]]
        data.x0_tokens_sound = [torch.randn(2, 3)]  # list[[C,T]]
        data.x0_tokens_lidar = [torch.randn(1, 2, 3, 2, 2)]  # list[[1,C,T,H,W]]
        data.x0_tokens_radar = [torch.randn(1, 2, 3, 2, 2)]  # list[[1,C,T,H,W]]
        data.fps_action = data.fps_sound = data.fps_lidar = data.fps_radar = torch.tensor([24.0])  # [1]
        data.fps_lidar = data.fps_radar = torch.tensor([24.0, 24.0])  # [B]
        data.num_lidar_items_per_sample = data.num_radar_items_per_sample = [0, 1]
        plans[1].condition_frame_indexes_action = [0]
    pack = partial(
        pack_input_sequence,
        plans,
        [[10, 11], [12]],
        data,
        special_tokens={"eos_token_id": 1, "start_of_generation": 2, "end_of_generation": 3},
        latent_patch_size=2,
        action_dim=4,
        sound_base_temporal_compression_factor=1,
        lidar_temporal_compression_factor=1,
        radar_temporal_compression_factor=1,
        video_temporal_causal=kind == "causal",
    )
    return pack, data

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

"""Unit tests for dense sound schedule indexing."""

import types

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import (
    build_dense_sound_schedule,
    sample_sensor_layout_flags,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _make_sequence_plans() -> list[types.SimpleNamespace]:
    return [
        types.SimpleNamespace(has_sound=False),
        types.SimpleNamespace(has_sound=True),
        types.SimpleNamespace(has_sound=False),
        types.SimpleNamespace(has_sound=True),
    ]


@pytest.mark.parametrize(
    ("has_sound", "expected_rows"),
    [
        ([False, False, False], []),
        ([True, True, True], [0, 1, 2]),
        ([False, True, False, True], [1, 3]),
    ],
)
@pytest.mark.parametrize(
    ("schedule_base", "schedule_name"),
    [
        (10.0, "vision shared schedule"),
        (100.0, "independent sound schedule"),
    ],
)
def test_build_dense_sound_schedule_data_batch_matrix(
    has_sound: list[bool],
    expected_rows: list[int],
    schedule_base: float,
    schedule_name: str,
) -> None:
    """Covers no-sound, all-sound, and mixed batches for legacy and independent schedules."""
    del schedule_name
    sequence_plans = [types.SimpleNamespace(has_sound=value) for value in has_sound]
    x0_tokens_sound = [torch.zeros(3, 4 + i) for i in expected_rows] or None  # list of [C,T_sound] or None
    timesteps = torch.arange(len(has_sound), dtype=torch.float32).unsqueeze(1) + schedule_base  # [B,1]
    sigmas = timesteps / 1000.0  # [B,1]

    timesteps_sound, sigmas_sound = build_dense_sound_schedule(
        sequence_plans,
        x0_tokens_sound,
        timesteps,
        sigmas,
    )

    if not expected_rows:
        assert timesteps_sound is None
        assert sigmas_sound is None
    else:
        assert torch.equal(timesteps_sound, timesteps[expected_rows])
        assert torch.equal(sigmas_sound, sigmas[expected_rows])


def test_build_dense_sound_schedule_reindexes_mixed_batch() -> None:
    """Dense sound entries should use their original batch sample's schedule row."""
    sequence_plans = _make_sequence_plans()
    x0_tokens_sound = [torch.zeros(3, 5), torch.zeros(3, 7)]  # list of [C,T_sound]
    timesteps_vision = torch.tensor([[10.0], [20.0], [30.0], [40.0]])  # [B,1]
    sigmas_vision = torch.tensor([[0.10], [0.20], [0.30], [0.40]])  # [B,1]

    timesteps_sound, sigmas_sound = build_dense_sound_schedule(
        sequence_plans,
        x0_tokens_sound,
        timesteps_vision,
        sigmas_vision,
    )  # [n_sound,1], [n_sound,1]

    assert torch.equal(timesteps_sound, torch.tensor([[20.0], [40.0]]))
    assert torch.equal(sigmas_sound, torch.tensor([[0.20], [0.40]]))


def test_build_dense_sound_schedule_reindexes_independent_sound_schedule() -> None:
    """Independent sound schedules should also be selected by original batch position."""
    sequence_plans = _make_sequence_plans()
    x0_tokens_sound = [torch.zeros(3, 5), torch.zeros(3, 7)]  # list of [C,T_sound]
    timesteps_sound_full = torch.tensor([[101.0], [102.0], [103.0], [104.0]])  # [B,1]
    sigmas_sound_full = torch.tensor([[0.51], [0.52], [0.53], [0.54]])  # [B,1]

    timesteps_sound, sigmas_sound = build_dense_sound_schedule(
        sequence_plans,
        x0_tokens_sound,
        timesteps_sound_full,
        sigmas_sound_full,
    )  # [n_sound,1], [n_sound,1]

    assert torch.equal(timesteps_sound, torch.tensor([[102.0], [104.0]]))
    assert torch.equal(sigmas_sound, torch.tensor([[0.52], [0.54]]))


def test_build_dense_sound_schedule_supports_vector_schedules() -> None:
    """Diffusion-forcing schedules preserve all per-frame columns after reindexing."""
    sequence_plans = _make_sequence_plans()
    x0_tokens_sound = [torch.zeros(3, 5), torch.zeros(3, 7)]  # list of [C,T_sound]
    timesteps_vision = torch.arange(16, dtype=torch.float32).reshape(4, 4)  # [B,T_vis]
    sigmas_vision = timesteps_vision / 100.0  # [B,T_vis]

    timesteps_sound, sigmas_sound = build_dense_sound_schedule(
        sequence_plans,
        x0_tokens_sound,
        timesteps_vision,
        sigmas_vision,
    )  # [n_sound,T_vis], [n_sound,T_vis]

    assert torch.equal(timesteps_sound, timesteps_vision[[1, 3]])
    assert torch.equal(sigmas_sound, sigmas_vision[[1, 3]])


def test_build_dense_sound_schedule_returns_none_without_sound() -> None:
    """No audio-bearing samples should produce no dense sound schedule."""
    sequence_plans = [types.SimpleNamespace(has_sound=False), types.SimpleNamespace(has_sound=False)]
    timesteps_vision = torch.tensor([[10.0], [20.0]])  # [B,1]
    sigmas_vision = torch.tensor([[0.10], [0.20]])  # [B,1]

    timesteps_sound, sigmas_sound = build_dense_sound_schedule(
        sequence_plans,
        None,
        timesteps_vision,
        sigmas_vision,
    )

    assert timesteps_sound is None
    assert sigmas_sound is None


def test_build_dense_sound_schedule_raises_on_plan_tensor_mismatch() -> None:
    """Sound plan/tensor cardinality mismatch should fail before packing can misindex."""
    sequence_plans = _make_sequence_plans()
    x0_tokens_sound = [torch.zeros(3, 5)]  # [C,T_sound]
    timesteps_vision = torch.tensor([[10.0], [20.0], [30.0], [40.0]])  # [B,1]
    sigmas_vision = torch.tensor([[0.10], [0.20], [0.30], [0.40]])  # [B,1]

    with pytest.raises(AssertionError, match="Sound tensor count must match sequence plans"):
        build_dense_sound_schedule(
            sequence_plans,
            x0_tokens_sound,
            timesteps_vision,
            sigmas_vision,
        )


@pytest.mark.parametrize(
    ("camera_flags", "views", "lidar", "expected"),
    [
        # A mixed batch: the rig sample's cameras, an ordinary sample, a LiDAR-only sample.
        ([True, None, False], [3, 1, 1], [0, 0, 1], [True, False, True]),
        # A batch-wide flag, or view counts without one, describes every sample's cameras.
        (True, [3, 3], None, None),
        (None, [1, 1], None, None),
        # Without view counts only LiDAR brings layout.
        (None, None, [1, 0], [True, False]),
    ],
    ids=["mixed", "batch_flag", "explicit_views", "lidar_only"],
)
def test_sample_sensor_layout_flags(
    camera_flags: object, views: list[int] | None, lidar: list[int] | None, expected: list[bool] | None
) -> None:
    batch_size = len(views) if views is not None else len(lidar or [])
    assert (
        sample_sensor_layout_flags(
            camera_flags,
            batch_size=batch_size,
            num_views_per_vision_item=views,
            num_lidar_items_per_sample=lidar,
            num_radar_items_per_sample=None,
        )
        == expected
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Surround radar packing: [map, radar] per sensor, per-sensor slots, corner scans at their measured times."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.data.sequence_packing.generator.packers import (
    is_item_generated,
    pack_input_sequence,
    resolve_item_condition_frames,
)
from cosmos_framework.data.sequence_packing.generator.sequence_packing_test import (
    SPECIAL_TOKENS,
    _joint_cam_lidar_radar_data,
)

SCANS = 5


def _pack(
    *,
    surround: bool,
    corner_seconds: torch.Tensor | None = None,
    sensor_slots: list[int] | None = None,
    front_seconds: torch.Tensor | None = None,
) -> PackedSequence:
    if front_seconds is not None and corner_seconds is None:
        raise ValueError("front_seconds needs corner_seconds: the fixture only times the front alongside the corners")
    gen_data_clean, plans = _joint_cam_lidar_radar_data()
    if surround:
        # Front [map, radar] + two corners [map, radar].
        gen_data_clean.raw_state_radar = [torch.randn(1, 1, SCANS, 2, 2) for _ in range(6)]
        gen_data_clean.x0_tokens_radar = [torch.randn(1, 128, SCANS, 2, 2) for _ in range(6)]
        gen_data_clean.num_radar_items_per_sample = [6]
        if corner_seconds is not None:
            # The front is untimed (grid) unless front_seconds gives its measured times (radar_scan_time_positions).
            front_rows = [None, None] if front_seconds is None else [front_seconds.clone() for _ in range(2)]
            gen_data_clean.temporal_seconds_radar = front_rows + [corner_seconds.clone() for _ in range(4)]
        plans[0].radar_items_per_sensor = 2
        plans[0].radar_sensor_slots = sensor_slots
        if sensor_slots is not None:
            plans[0].radar_attends_captions = False
        plans[0].radar_sensor_names = ["radar_front_center", "radar_corner_front_left", "radar_corner_rear_right"]
        plans[0].condition_frame_indexes_radar = [0]
    return pack_input_sequence(
        sequence_plans=plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.randn(1),
        special_tokens=SPECIAL_TOKENS,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
        lidar_temporal_compression_factor=1,
        radar_temporal_compression_factor=1,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_condition_rule_applies_per_sensor_group() -> None:
    # [map, radar, map, radar]: every map clean, every radar carries the plan's prefix.
    assert [
        resolve_item_condition_frames([0], item_idx=i, num_items=4, latent_t=3, group_size=2) for i in range(4)
    ] == [[0, 1, 2], [0], [0, 1, 2], [0]]
    assert [is_item_generated([0], item_idx=i, num_items=4, latent_t=3, group_size=2) for i in range(4)] == [
        False,
        True,
        False,
        True,
    ]
    # No group: the old rule, one control run then one target.
    assert [is_item_generated([0], item_idx=i, num_items=4, latent_t=3) for i in range(4)] == [False] * 3 + [True]
    with pytest.raises(ValueError, match="groups of 2"):
        resolve_item_condition_frames([], item_idx=0, num_items=3, latent_t=3, group_size=2)


@pytest.mark.L0
@pytest.mark.CPU
def test_pack_marks_each_sensor_slot_and_supervises_every_sensor_target() -> None:
    packed = _pack(surround=True)
    assert packed.num_radar_items_per_sample == [6]
    assert packed.radar_item_sensor_slots == [0, 0, 1, 1, 2, 2]
    # Maps are clean; each radar target is generated after its one clean scan.
    assert [bool(mask.all()) for mask in packed.radar.condition_mask] == [True, False] * 3
    assert packed.radar.mse_loss_indexes.numel() == 3 * (SCANS - 1) * 2 * 2
    # A front-only pack keeps no slots.
    assert _pack(surround=False).radar_item_sensor_slots is None


@pytest.mark.L0
@pytest.mark.CPU
def test_corner_scans_sit_at_their_measured_times_and_the_front_on_its_grid() -> None:
    # Measured corner times (s): a 20 Hz sensor 20 ms behind the first camera frame and slightly jittered.
    seconds = torch.tensor([-0.02, 0.031, 0.079, 0.131, 0.18])
    grid = _pack(surround=True)
    measured = _pack(surround=True, corner_seconds=seconds)
    pos_grid: torch.Tensor = grid.position_ids  # type: ignore[assignment]
    pos: torch.Tensor = measured.position_ids  # type: ignore[assignment]
    radar_indexes = measured.radar.sequence_indexes
    per_item = SCANS * 2 * 2
    t_grid = pos_grid[0, grid.radar.sequence_indexes].reshape(6, SCANS, 4)[:, :, 0]  # [items,T]
    t = pos[0, radar_indexes].reshape(6, SCANS, 4)[:, :, 0]  # [items,T]
    assert radar_indexes.numel() == 6 * per_item
    # The front (items 0, 1) is unchanged by its corners' placement.
    torch.testing.assert_close(t[:2], t_grid[:2])
    # A corner starts where the front does, offset by its measured time: 6 mRoPE units per second here.
    origin = t_grid[0, 0]
    for item in range(2, 6):
        torch.testing.assert_close(t[item], origin + 6.0 * seconds, atol=1e-5, rtol=0)


@pytest.mark.L0
@pytest.mark.CPU
def test_selected_radars_keep_stable_slots_in_different_sample_orders() -> None:
    packed = _pack(surround=True, sensor_slots=[6, 0, 3])
    assert packed.radar_item_sensor_slots == [6, 6, 0, 0, 3, 3]
    assert packed.radar.attends_captions == [False] * 6
    assert [bool(mask.all()) for mask in packed.radar.condition_mask] == [True, False] * 3


@pytest.mark.L0
@pytest.mark.CPU
def test_front_scans_sit_at_their_measured_times_under_scan_time_positions() -> None:
    # The front's measured times (s) on a real ARS 620 clip (video_frame / 30 from camera frame 0), not k / 20.
    front_seconds = torch.tensor([2.3043980, 3.8573336, 5.2687577, 6.8171332, 8.3628662], dtype=torch.float64) / 30.0
    front_seconds = front_seconds.float()
    corner_seconds = torch.tensor([-0.02, 0.031, 0.079, 0.131, 0.18])
    grid = _pack(surround=True)
    measured = _pack(surround=True, corner_seconds=corner_seconds, front_seconds=front_seconds)
    pos_grid: torch.Tensor = grid.position_ids  # type: ignore[assignment]
    pos: torch.Tensor = measured.position_ids  # type: ignore[assignment]
    t_grid = pos_grid[0, grid.radar.sequence_indexes].reshape(6, SCANS, 4)[:, :, 0]  # [items,T]
    t = pos[0, measured.radar.sequence_indexes].reshape(6, SCANS, 4)[:, :, 0]  # [items,T]
    origin = t_grid[0, 0]
    # Every sensor, the front included, sits at its own measured time: 6 mRoPE units per second here.
    for item in range(2):
        torch.testing.assert_close(t[item], origin + 6.0 * front_seconds, atol=1e-5, rtol=0)
        # ... and no longer at index / radar_fps.
        assert float((t[item] - t_grid[item]).abs().max()) > 0.1
    for item in range(2, 6):
        torch.testing.assert_close(t[item], origin + 6.0 * corner_seconds, atol=1e-5, rtol=0)

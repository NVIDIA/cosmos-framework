# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Mount detection from the rig, and the raster correction it triggers."""

from __future__ import annotations  # noqa: I001

import json

import numpy as np
import pytest
import torch
from cosmos_framework.data.tokenizer.radar.grid import (
    COS_PHASE,
    ELEVATION,
    MASK,
    NUM_CHANNELS,
    RADIOMETRIC_A,
    RADIOMETRIC_B,
    SIN_PHASE,
)
from cosmos_framework.data.tokenizer.radar.mount import (
    SENSOR_RIG_NAME,
    MissingRadarSensor,
    is_radar_upside_down,
    is_upside_down,
    sensor_to_rig_from_rig_json,
    undo_upside_down_mount,
)


def _rig_json(
    roll_pitch_yaw: list[float],
    *,
    correction: list[float] | None = None,
    sensor_name: str = SENSOR_RIG_NAME,
) -> dict:
    """A rig carrying one radar at the nominal orientation given."""
    sensor: dict = {
        "name": sensor_name,
        "nominalSensor2Rig_FLU": {"roll-pitch-yaw": roll_pitch_yaw, "t": [3.7, 0.0, 0.55]},
    }
    if correction is not None:
        sensor["correction_sensor_R_FLU"] = {"roll-pitch-yaw": correction}
    return {"rig": {"sensors": [{"name": "camera:front:wide:120fov"}, sensor]}}


# The two orientations MADS actually ships: level, or rolled a half turn. Real rigs carry a
# degree or two of mount correction on top, which must not change the verdict.
_UPRIGHT = _rig_json([0.0, 0.0, 0.0], correction=[0.8, -1.4, 0.3])
_INVERTED = _rig_json([180.0, 0.0, 0.0], correction=[1.1, 0.6, -1.9])


@pytest.mark.L0
def test_upright_and_inverted_rigs_split_on_the_up_axis() -> None:
    assert not is_radar_upside_down(_UPRIGHT)
    assert is_radar_upside_down(_INVERTED)


@pytest.mark.L0
def test_a_half_turn_of_roll_puts_the_sensor_up_axis_against_rig_up() -> None:
    """``[2, 2]`` is the rig-up component of the sensor's up axis, so it changes sign."""
    upright = sensor_to_rig_from_rig_json(_UPRIGHT)
    inverted = sensor_to_rig_from_rig_json(_INVERTED)

    assert upright[2, 2] > 0.99
    assert inverted[2, 2] < -0.99
    # Neither rig is yawed backwards, which the up-axis test would not see.
    assert upright[0, 0] > 0.99 and inverted[0, 0] > 0.99


@pytest.mark.L0
@pytest.mark.parametrize("roll", [-180.0, -179.2, 179.2, 180.0])
def test_roll_past_horizontal_reads_inverted_either_way_round(roll: float) -> None:
    assert is_radar_upside_down(_rig_json([roll, 0.0, 0.0]))


@pytest.mark.L0
def test_mount_correction_alone_never_flips_the_verdict() -> None:
    """The 1-2 deg of ``correction_sensor_R_FLU`` a real rig carries is not a mount."""
    assert not is_radar_upside_down(_rig_json([0.0, 0.0, 0.0], correction=[2.0, 2.0, 2.0]))
    assert is_radar_upside_down(_rig_json([180.0, 0.0, 0.0], correction=[2.0, 2.0, 2.0]))


@pytest.mark.L0
def test_a_rig_without_the_front_radar_cannot_be_judged() -> None:
    with pytest.raises(MissingRadarSensor):
        is_radar_upside_down(_rig_json([0.0, 0.0, 0.0], sensor_name="radar:rear:center"))


@pytest.mark.L0
def test_the_transform_accepts_a_serialized_rig() -> None:
    np.testing.assert_allclose(
        sensor_to_rig_from_rig_json(json.dumps(_INVERTED)),
        sensor_to_rig_from_rig_json(_INVERTED),
    )


@pytest.mark.L0
def test_is_upside_down_reads_only_the_up_axis() -> None:
    assert is_upside_down(np.diag([1.0, -1.0, -1.0, 1.0]))
    assert not is_upside_down(np.eye(4))


def _raster(range_bins: int = 4, azimuth_cols: int = 8) -> torch.Tensor:
    """A scan with one occupied cell per channel value, off-centre in azimuth."""
    grid = torch.zeros((NUM_CHANNELS, range_bins, azimuth_cols))
    grid[ELEVATION, 1, 2] = 0.35
    grid[RADIOMETRIC_A, 1, 2] = 0.6
    grid[RADIOMETRIC_B, 1, 2] = 0.7
    grid[SIN_PHASE, 1, 2] = 0.8
    grid[COS_PHASE, 1, 2] = 0.9
    grid[MASK, 1, 2] = 1.0
    return grid


@pytest.mark.L0
def test_the_correction_mirrors_azimuth_and_negates_elevation() -> None:
    grid = _raster()

    corrected = undo_upside_down_mount(grid)

    # col -> azimuth_cols - 1 - col, at the same range bin.
    assert corrected[MASK, 1, 5] == 1.0
    assert corrected[MASK, 1, 2] == 0.0
    assert corrected[ELEVATION, 1, 5] == pytest.approx(-0.35)


@pytest.mark.L0
def test_radiometry_occupancy_and_doppler_survive_the_correction() -> None:
    """A rotation cannot change range, RCS, SNR, or the radial projection of a velocity."""
    corrected = undo_upside_down_mount(_raster())

    assert corrected[RADIOMETRIC_A, 1, 5] == pytest.approx(0.6)
    assert corrected[RADIOMETRIC_B, 1, 5] == pytest.approx(0.7)
    assert corrected[SIN_PHASE, 1, 5] == pytest.approx(0.8)
    assert corrected[COS_PHASE, 1, 5] == pytest.approx(0.9)


@pytest.mark.L0
def test_the_correction_is_its_own_inverse() -> None:
    grid = _raster()

    torch.testing.assert_close(undo_upside_down_mount(undo_upside_down_mount(grid)), grid)


@pytest.mark.L0
def test_the_correction_leaves_its_input_alone() -> None:
    grid = _raster()
    before = grid.clone()

    undo_upside_down_mount(grid)

    torch.testing.assert_close(grid, before)


@pytest.mark.L0
def test_the_correction_handles_a_clip_as_well_as_a_scan() -> None:
    clip = torch.stack([_raster(), _raster()], dim=1)  # [6,T,H,W]

    corrected = undo_upside_down_mount(clip)

    assert corrected.shape == clip.shape
    assert torch.all(corrected[MASK, :, 1, 5] == 1.0)
    torch.testing.assert_close(corrected[ELEVATION, :, 1, 5], torch.full((2,), -0.35))


@pytest.mark.L0
def test_the_correction_rejects_a_raster_that_is_not_six_channels() -> None:
    with pytest.raises(ValueError, match="Expected a raster"):
        undo_upside_down_mount(torch.zeros((3, 4, 8)))

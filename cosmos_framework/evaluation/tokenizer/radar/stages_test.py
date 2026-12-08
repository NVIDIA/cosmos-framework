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

from __future__ import annotations

import numpy as np
import pytest

from cosmos_framework.evaluation.tokenizer.radar.stages import (
    accounting_rates,
    collision_winners,
    polar_to_xyz,
    raster_accounting,
    traced_errors,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_collision_winner_is_strongest_and_last_on_ties() -> None:
    cell = np.array([7, 7, 7, 3, 3])
    rcs = np.array([1.0, 5.0, 5.0, -2.0, 4.0])
    assert sorted(collision_winners(cell, rcs).tolist()) == [2, 4]


@pytest.mark.L0
@pytest.mark.CPU
def test_raster_accounting_conserves_detections() -> None:
    cell = np.array([0, 0, 1, 2, 2, 99])
    in_grid = np.array([True, True, True, True, True, False])
    rcs = np.array([1.0, 2.0, 0.0, 3.0, 0.0, 9.0])
    # Cell 0 detections agree modulo A=20 (9.95 vs -9.95); cell 2 disagrees by 1 m/s.
    velocity = np.array([9.95, -9.95, 0.0, 1.0, 2.0, 0.0])
    counts, winners = raster_accounting(cell, in_grid, rcs, velocity, 20.0, {"outside": ~in_grid}, 0.3)
    assert counts == {
        "raw": 6,
        "in_bounds": 5,
        "cropped": 1,
        "outside": 1,
        "collision_lost": 2,
        "collision_cells": 2,
        "doppler_conflict_collision_cells": 1,
        "grid": 3,
    }
    assert sorted(winners.tolist()) == [1, 2, 3]
    assert counts["raw"] == counts["cropped"] + counts["collision_lost"] + counts["grid"]
    assert accounting_rates(counts)["collision_fraction_of_in_bounds"] == pytest.approx(0.4)


@pytest.mark.L0
@pytest.mark.CPU
def test_raster_accounting_empty_scan() -> None:
    counts, winners = raster_accounting(np.empty(0, int), np.empty(0, bool), np.empty(0), np.empty(0), 20.0)
    assert counts["raw"] == counts["grid"] == 0 and len(winners) == 0
    assert accounting_rates(counts)["crop_fraction_of_raw"] is None


@pytest.mark.L0
@pytest.mark.CPU
def test_traced_errors_wrap_azimuth_and_doppler() -> None:
    reference = {
        "xyz_m": polar_to_xyz([10.0], [0.0], [0.0]),
        "range_m": [10.0],
        "azimuth_deg": [179.9],
        "elevation_deg": [1.0],
        "velocity_mps": [9.95],
        "snr_db": [20.0],
        "rcs_dbsm": [5.0],
    }
    prediction = reference | {
        "xyz_m": polar_to_xyz([10.0], [np.pi / 2], [0.0]),
        "azimuth_deg": [-179.9],
        "velocity_mps": [-9.95],
        "snr_db": [19.0],
    }
    errors = traced_errors(reference, prediction, 20.0)
    np.testing.assert_allclose(errors["azimuth_deg"], [0.2], atol=1e-9)
    np.testing.assert_allclose(errors["doppler_mps"], [0.1], atol=1e-9)
    np.testing.assert_allclose(errors["position_m"], [np.sqrt(200.0)])
    np.testing.assert_allclose(errors["snr_db"], [-1.0])
    np.testing.assert_allclose(polar_to_xyz([2.0], [np.pi / 2], [np.pi / 6]), [[0.0, np.sqrt(3.0), 1.0]], atol=1e-12)

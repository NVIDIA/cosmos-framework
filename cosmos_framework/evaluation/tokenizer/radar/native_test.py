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

from cosmos_framework.evaluation.tokenizer.radar.native import (
    NativeGates,
    count_one_to_one,
    detection_rates,
    match_native,
    native_delta,
    native_profile,
    summarize_errors,
)

BROAD = NativeGates(0.5, 1.0)


@pytest.mark.L0
@pytest.mark.CPU
def test_azimuth_wrap_and_ungated_elevation() -> None:
    reference = np.array([[10.0, 179.9, 0.0]])
    prediction = np.array([[10.1, -179.9, 15.0]])
    rows, cols = match_native(reference, prediction, BROAD)
    errors = native_delta(prediction[cols], reference[rows])
    np.testing.assert_allclose(errors, [[0.1, 0.2, 15.0]])
    summary = summarize_errors(errors)
    assert summary["elevation_deg"]["mae"] == pytest.approx(15)
    assert summary["elevation_deg"]["median"] == pytest.approx(15)


@pytest.mark.L0
@pytest.mark.CPU
def test_optional_elevation_gate_and_range_azimuth_count() -> None:
    reference = np.array([[10.0, 0.0, 0.0]])
    prediction = np.array([[10.0, 0.0, 0.6]])
    gated = native_profile(reference, prediction, NativeGates(0.25, 0.1171875, 0.5))
    assert gated["matched"] == 0
    assert gated["range_azimuth_matched"] == 1
    assert native_profile(reference, prediction, NativeGates(0.25, 0.1171875))["matched"] == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_one_to_one_differs_from_nearest_neighbour() -> None:
    # Two references share one nearby prediction: nearest-neighbour recall would
    # count both, one-to-one matching only one.
    reference = np.array([[10.0, 0.0, 0.0], [10.2, 0.0, 0.0]])
    prediction = np.array([[10.1, 0.0, 0.0]])
    result = native_profile(reference, prediction, BROAD)
    assert result["matched"] == 1
    assert result["nearest_neighbour"] == {"recalled": 2, "precise": 1}
    assert detection_rates(2, 1, result["matched"]) == {"recall": 0.5, "precision": 1.0}


@pytest.mark.L0
@pytest.mark.CPU
def test_cardinality_before_distance() -> None:
    reference = np.array([[1.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    prediction = np.array([[1.2, 0.0, 0.0], [0.7, 0.0, 0.0]])
    rows, cols = match_native(reference, prediction, NativeGates(0.4, 1.0))
    # Greedy nearest would pair (0,0) at 0.2 m and leave reference 1 unmatched.
    assert set(zip(rows.tolist(), cols.tolist(), strict=True)) == {(0, 1), (1, 0)}
    assert count_one_to_one(np.array([[True, True], [True, False]])) == 2
    assert count_one_to_one(np.array([[True], [True]])) == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_gate_boundary_survives_float_rounding() -> None:
    cell = 120 / 1024
    # Adjacent column centres decoded through radians, as grids are, sit a hair
    # more than one cell apart; a strict gate would reject them.
    first, second = np.degrees(np.radians(60.0 - np.array([0.5, 1.5]) * cell))
    assert abs(first - second) > cell
    reference = np.array([[50.0, first, 0.0]])
    prediction = np.array([[50.25, second, 0.0]])
    assert len(match_native(reference, prediction, NativeGates(0.25, cell))[0]) == 1
    assert len(match_native(reference, prediction, NativeGates(0.25, cell * 0.999))[0]) == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_joint_doppler_counts_wrap_at_ambiguity() -> None:
    reference = np.array([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    prediction = reference.copy()
    # 9.95 and -9.95 are 0.1 m/s apart modulo A = 20; 0.2 m/s apart otherwise.
    result = native_profile(
        reference, prediction, BROAD, [9.95, 0.0], [-9.95, 0.2], 20.0, doppler_tolerances_mps=(0.1, 0.3)
    )
    assert result["joint_matched"] == {0.1: 1, 0.3: 2}
    with pytest.raises(ValueError):
        native_profile(reference, prediction, BROAD, doppler_tolerances_mps=(0.1,))


@pytest.mark.L0
@pytest.mark.CPU
def test_empty_and_invalid_inputs() -> None:
    empty = np.empty((0, 3))
    point = np.array([[1.0, 0.0, 0.0]])
    assert len(match_native(empty, point, BROAD)[0]) == 0
    result = native_profile(point, empty, BROAD, [0.0], [], 20.0, (0.1,))
    assert result["matched"] == 0 and result["joint_matched"] == {0.1: 0}
    assert detection_rates(1, 0, 0) == {"recall": 0.0, "precision": None}
    assert summarize_errors(empty)["range_m"]["mae"] is None
    with pytest.raises(ValueError):
        match_native(np.array([[np.nan, 0.0, 0.0]]), empty, BROAD)
    with pytest.raises(ValueError):
        NativeGates(0.0, 1.0)


@pytest.mark.L0
@pytest.mark.CPU
def test_invalid_elevation_excluded_from_elevation_only() -> None:
    errors = np.array([[0.1, 0.0, 100.0], [0.3, 0.0, 2.0]])
    summary = summarize_errors(errors, np.array([False, True]))
    assert summary["elevation_deg"]["mae"] == 2
    assert summary["elevation_deg"]["excluded_invalid_elevation"] == 1
    assert summary["range_m"]["count"] == 2
    assert summary["range_m"]["bias"] == pytest.approx(0.2)

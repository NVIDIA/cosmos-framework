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

from cosmos_framework.evaluation.tokenizer.radar.attributes import (
    cell_errors,
    decode_doppler,
    doppler_errors,
    joint_doppler_rates,
    paired_comparison,
    phase_norm_stats,
    summarize_cell_errors,
)


def phase(velocity: np.ndarray, ambiguity: float) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * np.asarray(velocity, dtype=np.float64) / ambiguity
    return np.sin(angle), np.cos(angle)


def cells(velocity: list[float], snr: list[float], ambiguity: float = 20.0) -> dict[str, np.ndarray]:
    sin, cos = phase(np.array(velocity), ambiguity)
    count = len(velocity)
    return {
        "doppler_sin": sin,
        "doppler_cos": cos,
        "snr_db": np.array(snr),
        "rcs_dbsm": np.zeros(count),
        "elevation_deg": np.zeros(count),
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_decode_round_trip_within_ambiguity() -> None:
    velocity = np.array([-9.9, -3.0, 0.0, 4.5, 9.9])
    np.testing.assert_allclose(decode_doppler(*phase(velocity, 20.0), 20.0), velocity, atol=1e-12)
    # Velocities outside the interval alias back into it.
    np.testing.assert_allclose(decode_doppler(*phase(np.array([12.0]), 20.0), 20.0), [-8.0], atol=1e-12)


@pytest.mark.L0
@pytest.mark.CPU
def test_wrapped_and_ordinary_errors_at_wrap_boundary() -> None:
    reference = phase(np.array([9.95, 1.0]), 20.0)
    prediction = phase(np.array([-9.95, 1.2]), 20.0)
    wrapped, ordinary, valid = doppler_errors(*reference, *prediction, np.array([20.0, 20.0]))
    np.testing.assert_allclose(wrapped, [0.1, 0.2], atol=1e-9)
    np.testing.assert_allclose(ordinary, [-19.9, 0.2], atol=1e-9)
    assert valid.all()


@pytest.mark.L0
@pytest.mark.CPU
def test_undefined_phase_fails_every_tolerance() -> None:
    wrapped, _, valid = doppler_errors([0.0], [1.0], [0.0], [0.0], [20.0])
    assert not valid[0]
    rows = joint_doppler_rates(wrapped, valid, reference_total=4, predicted_total=2, tolerances_mps=(0.1, 100.0))
    assert [row["joint_true_positives"] for row in rows] == [0, 0]
    assert phase_norm_stats([0.0, 0.6], [0.0, 0.8])["undefined"] == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_joint_rates_denominators_and_tolerance_boundary() -> None:
    errors = np.array([0.1, 0.30000000000000004, -0.5])
    rows = joint_doppler_rates(errors, np.ones(3, bool), 10, 5, (0.1, 0.3, 0.5))
    assert [row["joint_true_positives"] for row in rows] == [1, 2, 3]
    assert rows[1]["joint_recall"] == 0.2 and rows[1]["joint_precision"] == 0.4
    assert rows[1]["within_tolerance_fraction_of_spatial_matches"] == pytest.approx(2 / 3)
    empty = joint_doppler_rates(np.empty(0), np.empty(0, bool), 3, 0, (0.1,))
    assert empty[0]["joint_recall"] == 0 and empty[0]["joint_precision"] is None


@pytest.mark.L0
@pytest.mark.CPU
def test_cell_error_summary_excludes_undefined_velocity_only() -> None:
    reference = cells([1.0, 2.0], [10.0, 20.0])
    prediction = cells([1.5, 2.0], [11.0, 18.0])
    prediction["doppler_sin"][1] = prediction["doppler_cos"][1] = 0.0
    errors = cell_errors(reference, prediction, np.full(2, 20.0))
    summary = summarize_cell_errors(errors, (0.5,))
    assert summary["undefined_phase"] == 1
    assert summary["errors"]["wrapped_mps"]["count"] == 1
    assert summary["errors"]["wrapped_mps"]["mae"] == pytest.approx(0.5)
    assert summary["errors"]["snr_db"]["count"] == 2
    assert summary["errors"]["snr_db"]["bias"] == pytest.approx(-0.5)
    assert summary["wrapped_mps_within_tolerance_fraction"][0.5] == 0.5


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_comparison_uses_common_cells() -> None:
    reference = cells([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])
    errors_a = cell_errors(reference, cells([0.0, 0.0, 0.0], [11.0, 12.0, 30.0]), np.full(3, 20.0))
    errors_b = cell_errors(reference, cells([0.0, 0.0, 0.0], [10.0, 13.0, 10.0]), np.full(3, 20.0))
    # Model a alone keeps a bad third cell; b alone keeps nothing extra.
    result = paired_comparison(errors_a, errors_b, [True, True, True], [True, True, False])
    assert result["common_retained"] == 2
    assert result["a"]["errors"]["snr_db"]["mae"] == pytest.approx(1.5)
    assert result["b"]["errors"]["snr_db"]["mae"] == pytest.approx(1.5)
    assert result["b_minus_a_mae"]["snr_db"] == pytest.approx(0.0)
    assert result["common_fraction_of_a_retained"] == pytest.approx(2 / 3)
    none = paired_comparison(errors_a, errors_b, [False] * 3, [True] * 3)
    assert none["common_retained"] == 0 and none["b_minus_a_mae"]["snr_db"] is None


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_comparison_with_one_model_without_defined_phases() -> None:
    """Model b keeps the cells but predicts no Doppler phase on them: its velocity MAE and the delta are undefined."""
    reference = cells([1.0, 2.0], [10.0, 10.0])
    errors_a = cell_errors(reference, cells([1.5, 2.5], [10.0, 10.0]), np.full(2, 20.0))
    no_phase = cells([0.0, 0.0], [10.0, 10.0])
    no_phase["doppler_sin"] = np.zeros(2)
    no_phase["doppler_cos"] = np.zeros(2)
    errors_b = cell_errors(reference, no_phase, np.full(2, 20.0))
    result = paired_comparison(errors_a, errors_b, [True, True], [True, True])
    assert result["a"]["errors"]["wrapped_mps"]["mae"] == pytest.approx(0.5)
    assert result["b"]["errors"]["wrapped_mps"]["mae"] is None
    assert result["b_minus_a_mae"]["wrapped_mps"] is None
    assert result["b_minus_a_mae"]["snr_db"] == pytest.approx(0.0)

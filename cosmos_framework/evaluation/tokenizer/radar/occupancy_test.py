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

from cosmos_framework.evaluation.tokenizer.radar.occupancy import (
    occupancy_counts,
    occupancy_rates,
    threshold_counts,
    threshold_grid,
    threshold_sweep,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_exact_cell_counts_and_rates() -> None:
    reference = np.array([[True, True, False, False]])
    prediction = np.array([[True, False, True, False]])
    counts = occupancy_counts(reference, prediction)
    assert counts == {"tp": 1, "fp": 1, "fn": 1}
    rates = occupancy_rates(**counts)
    assert rates["precision"] == rates["recall"] == rates["f1"] == 0.5
    assert rates["iou"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        occupancy_counts(reference, prediction[:, :2])


@pytest.mark.L0
@pytest.mark.CPU
def test_empty_prediction_rates_are_undefined_not_zero() -> None:
    rates = occupancy_rates(0, 0, 3)
    assert rates["precision"] is None
    assert rates["recall"] == 0 and rates["f1"] == 0
    assert occupancy_rates(0, 0, 0)["f1"] is None


@pytest.mark.L0
@pytest.mark.CPU
def test_threshold_counts_match_direct_comparison() -> None:
    scores = np.array([0.0, 0.1, 0.5, 0.5, 0.75, 1.0, np.nextafter(np.float32(0.5), 0)], dtype=np.float32)
    reference = np.array([False, True, True, False, False, True, True])
    thresholds = threshold_grid(4096)
    predicted, tp = threshold_counts(scores, reference, thresholds)
    for index in (0, 1, 2047, 2048, 3072, 4096):
        keep = scores >= thresholds[index]
        assert predicted[index] == keep.sum()
        assert tp[index] == (keep & reference).sum()
    with pytest.raises(ValueError):
        threshold_counts(scores, reference, thresholds[::-1])


@pytest.mark.L0
@pytest.mark.CPU
def test_threshold_sweep_reports_fixed_and_best() -> None:
    scores = np.array([0.9, 0.4, 0.3, 0.2])
    reference = np.array([True, True, False, False])
    thresholds = threshold_grid(10)
    predicted, tp = threshold_counts(scores, reference, thresholds)
    sweep = threshold_sweep(thresholds, predicted, tp, int(reference.sum()))
    assert sweep["reference_threshold"]["threshold"] == 0.5
    assert sweep["reference_threshold"]["recall"] == 0.5
    # 0.4 is the lowest tested threshold keeping both positives and no negatives.
    assert sweep["best_f1_threshold"]["threshold"] == pytest.approx(0.4)
    assert sweep["best_f1_threshold"]["f1"] == 1.0
    assert sweep["best_f1_gain"] == pytest.approx(1.0 - 2 / 3)
    assert len(sweep["curve"]) == 11
    with pytest.raises(ValueError):
        threshold_sweep(threshold_grid(3), *threshold_counts(scores, reference, threshold_grid(3)), 2)

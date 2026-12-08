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

"""Exact-cell occupancy P/R/F1/IoU and occupancy-threshold sweeps.

A reference cell is occupied when its mask is ``>= 0.5``; a predicted cell is
occupied when its occupancy probability is ``>= threshold``. Counts are pooled
(micro-averaged) over every cell of every scan before forming ratios.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmos_framework.evaluation.tokenizer.radar.stats import ratio

REFERENCE_THRESHOLD = 0.5


def occupancy_counts(reference: ArrayLike, prediction: ArrayLike) -> dict[str, int]:
    """Exact-cell TP/FP/FN between two boolean occupancy masks of equal shape."""
    reference = np.asarray(reference, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    if reference.shape != prediction.shape:
        raise ValueError(f"Mask shapes differ: {reference.shape} vs {prediction.shape}")
    return {
        "tp": int((reference & prediction).sum()),
        "fp": int((~reference & prediction).sum()),
        "fn": int((reference & ~prediction).sum()),
    }


def occupancy_rates(tp: int, fp: int, fn: int) -> dict[str, float | int | None]:
    """Precision, recall, F1 and IoU; ``None`` where the denominator is zero."""
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "iou": ratio(tp, tp + fp + fn),
    }


def threshold_grid(steps: int) -> NDArray[np.float64]:
    """Thresholds ``k / steps`` for ``k = 0..steps``; includes 0.5 when ``steps`` is even."""
    if steps < 1:
        raise ValueError("Threshold grid needs at least one step")
    return np.arange(steps + 1, dtype=np.float64) / steps


def threshold_counts(
    scores: ArrayLike, reference: ArrayLike, thresholds: ArrayLike
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Predicted and true-positive cell counts at each threshold (``score >= t``).

    ``thresholds`` must be strictly increasing. Each score is assigned to the
    largest threshold not exceeding it, so the counts are exact for any grid.
    """
    scores = np.asarray(scores).reshape(-1)
    reference = np.asarray(reference, dtype=bool).reshape(-1)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if scores.shape != reference.shape:
        raise ValueError("Scores and reference mask must align")
    if thresholds.ndim != 1 or not len(thresholds) or np.any(np.diff(thresholds) <= 0):
        raise ValueError("Thresholds must be a nonempty strictly increasing 1-D array")
    if not np.isfinite(scores).all():
        raise ValueError("Occupancy scores must be finite")
    # Comparing in float64 keeps ``score >= t`` exact for float32 scores.
    index = np.searchsorted(thresholds, scores.astype(np.float64), side="right") - 1
    above = index >= 0
    size = len(thresholds)
    predicted = np.bincount(index[above], minlength=size)[::-1].cumsum()[::-1]
    tp = np.bincount(index[above & reference], minlength=size)[::-1].cumsum()[::-1]
    return predicted.astype(np.int64), tp.astype(np.int64)


def threshold_sweep(
    thresholds: ArrayLike,
    predicted: ArrayLike,
    tp: ArrayLike,
    reference_total: int,
    reference_threshold: float = REFERENCE_THRESHOLD,
) -> dict[str, Any]:
    """Curve, best-F1 threshold (lowest on ties) and the fixed reference threshold.

    The best threshold is selected on the evaluated data, so it is an optimistic
    diagnostic; the fixed-threshold row remains the reference KPI.
    """
    thresholds = np.asarray(thresholds, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.int64)
    tp = np.asarray(tp, dtype=np.int64)
    matches = np.flatnonzero(thresholds == reference_threshold)
    if len(matches) != 1:
        raise ValueError(f"Threshold grid must contain the reference threshold {reference_threshold}")

    def row(index: int) -> dict[str, Any]:
        count, true = int(predicted[index]), int(tp[index])
        return {"threshold": float(thresholds[index]), **occupancy_rates(true, count - true, reference_total - true)}

    curve = [row(index) for index in range(len(thresholds))]
    f1 = np.array([-1.0 if item["f1"] is None else item["f1"] for item in curve])
    best = int(np.argmax(f1))
    fixed = curve[int(matches[0])]
    gain = None if fixed["f1"] is None or curve[best]["f1"] is None else curve[best]["f1"] - fixed["f1"]
    return {"reference_threshold": fixed, "best_f1_threshold": curve[best], "best_f1_gain": gain, "curve": curve}

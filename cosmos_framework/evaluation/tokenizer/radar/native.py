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

"""One-to-one detection matching in native sensor coordinates.

Points are ``[N, 3]`` float arrays of (range m, azimuth deg, elevation deg).
Unlike RadarBench's nearest-neighbour detection KPI, where one prediction may
recall several references, every reference and prediction is used at most once:
the assignment maximises the number of matched pairs and then minimises the
summed normalised squared error over the gated dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from cosmos_framework.evaluation.tokenizer.radar.stats import (
    GATE_RELATIVE_SLACK,
    error_distribution,
    ratio,
    within,
    wrap_signed,
)

AXES = ("range_m", "azimuth_deg", "elevation_deg")


@dataclass(frozen=True)
class NativeGates:
    """Inclusive per-dimension matching tolerances; ``elevation_deg=None`` leaves elevation ungated."""

    range_m: float
    azimuth_deg: float
    elevation_deg: float | None = None

    def __post_init__(self) -> None:
        values = [self.range_m, self.azimuth_deg] + ([] if self.elevation_deg is None else [self.elevation_deg])
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Matching gates must be positive and finite")

    def scales(self) -> NDArray[np.float64]:
        gated = (self.range_m, self.azimuth_deg) + (() if self.elevation_deg is None else (self.elevation_deg,))
        return np.asarray(gated, dtype=np.float64)

    def as_dict(self) -> dict[str, float | None]:
        return {"range_m": self.range_m, "azimuth_deg": self.azimuth_deg, "elevation_deg": self.elevation_deg}


def validate_points(points: NDArray[np.floating]) -> None:
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite [N,3] range-m/azimuth-deg/elevation-deg points")
    if np.any(points[:, 0] < 0):
        raise ValueError("Range must be nonnegative")


def native_delta(prediction: ArrayLike, reference: ArrayLike) -> NDArray[np.float64]:
    """Signed prediction-minus-reference error; azimuth uses the shortest circular arc."""
    delta = np.asarray(prediction, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    delta[..., 1] = wrap_signed(delta[..., 1], 360.0)
    return delta


def pairwise_delta(reference: NDArray[np.floating], prediction: NDArray[np.floating]) -> NDArray[np.float64]:
    """``[R, P, 3]`` signed errors of every prediction against every reference."""
    validate_points(reference)
    validate_points(prediction)
    return native_delta(prediction[None, :, :], reference[:, None, :])


def gate_matrix(delta: NDArray[np.float64], gates: NDArray[np.float64]) -> NDArray[np.float64]:
    """Absolute errors over the gated dimensions divided by their gates, ``[R, P, D]``."""
    return np.abs(delta[..., : len(gates)]) / gates


def assign(normalized: NDArray[np.float64], feasible: NDArray[np.bool_]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Maximum-cardinality, then minimum-cost assignment over a feasible-pair matrix."""
    if min(feasible.shape) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    # Every feasible edge costs <= 1, so one infeasible edge costs more than any
    # complete feasible assignment and cardinality is maximised first.
    cost = np.where(feasible, np.square(np.minimum(normalized, 1)).mean(axis=-1), min(feasible.shape) + 1.0)
    rows, columns = linear_sum_assignment(cost)
    keep = feasible[rows, columns]
    return rows[keep].astype(np.int64), columns[keep].astype(np.int64)


def match_native(
    reference: NDArray[np.floating], prediction: NDArray[np.floating], gates: NativeGates
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """One-to-one matched (reference rows, prediction rows) under ``gates``.

    Without an elevation gate, elevation neither restricts nor costs a match, so
    elevation error statistics include large elevation errors.
    """
    delta = pairwise_delta(reference, prediction)
    normalized = gate_matrix(delta, gates.scales())
    feasible = (normalized <= 1 + GATE_RELATIVE_SLACK).all(axis=-1)
    return assign(normalized, feasible)


def count_one_to_one(feasible: NDArray[np.bool_]) -> int:
    """Maximum number of one-to-one pairs in a ``[R, P]`` feasibility matrix."""
    if min(feasible.shape, default=0) == 0 or not feasible.any():
        return 0
    match = maximum_bipartite_matching(csr_matrix(feasible), perm_type="column")
    return int((match >= 0).sum())


def count_nearest_neighbour(feasible: NDArray[np.bool_]) -> dict[str, int]:
    """Many-to-one counts, for contrast: references with any feasible prediction and vice versa."""
    return {"recalled": int(feasible.any(axis=1).sum()), "precise": int(feasible.any(axis=0).sum())}


def native_profile(
    reference: NDArray[np.floating],
    prediction: NDArray[np.floating],
    gates: NativeGates,
    reference_velocity: ArrayLike | None = None,
    prediction_velocity: ArrayLike | None = None,
    ambiguity_mps: float | None = None,
    doppler_tolerances_mps: tuple[float, ...] = (),
) -> dict[str, Any]:
    """Matches, signed errors and joint position+Doppler counts for one scan.

    Joint counts are the maximum one-to-one matching that satisfies the position
    gates and ``|wrapped Doppler error| <= tolerance``, with wrapping modulo the
    scan's Doppler ambiguity interval.
    """
    delta = pairwise_delta(reference, prediction)
    normalized = gate_matrix(delta, gates.scales())
    feasible = (normalized <= 1 + GATE_RELATIVE_SLACK).all(axis=-1)
    rows, columns = assign(normalized, feasible)
    result: dict[str, Any] = {
        "reference": len(reference),
        "prediction": len(prediction),
        "matched": len(rows),
        "errors": delta[rows, columns],
        "reference_rows": rows,
        "nearest_neighbour": count_nearest_neighbour(feasible),
    }
    if gates.elevation_deg is not None:
        range_azimuth = (normalized[..., :2] <= 1 + GATE_RELATIVE_SLACK).all(axis=-1)
        result["range_azimuth_matched"] = count_one_to_one(range_azimuth)
    if doppler_tolerances_mps:
        if reference_velocity is None or prediction_velocity is None or ambiguity_mps is None:
            raise ValueError("Joint Doppler counts need both velocities and the ambiguity interval")
        reference_velocity = np.asarray(reference_velocity, dtype=np.float64)
        prediction_velocity = np.asarray(prediction_velocity, dtype=np.float64)
        error = np.abs(wrap_signed(prediction_velocity[None, :] - reference_velocity[:, None], ambiguity_mps))
        result["joint_matched"] = {
            tolerance: count_one_to_one(feasible & within(error, tolerance)) for tolerance in doppler_tolerances_mps
        }
    return result


def summarize_errors(
    errors: NDArray[np.float64], elevation_valid: NDArray[np.bool_] | None = None
) -> dict[str, dict[str, Any]]:
    """Per-axis error distributions; invalid-elevation rows are excluded from elevation only."""
    if errors.ndim != 2 or errors.shape[1] != 3 or not np.isfinite(errors).all():
        raise ValueError("Expected finite signed [N,3] errors")
    result: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(AXES):
        values = errors[:, index]
        if index == 2 and elevation_valid is not None:
            if elevation_valid.shape != (len(errors),):
                raise ValueError("Elevation validity must align with error rows")
            values = values[elevation_valid]
        result[name] = {
            **error_distribution(values),
            "excluded_invalid_elevation": len(errors) - len(values) if index == 2 else 0,
        }
    return result


def detection_rates(reference: int, prediction: int, matched: int) -> dict[str, float | None]:
    """One-to-one recall (of references) and precision (of predictions)."""
    return {"recall": ratio(matched, reference), "precision": ratio(matched, prediction)}

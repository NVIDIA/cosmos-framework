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

"""Doppler and physical-attribute errors on cells or traced detections.

Doppler is carried as ``s = sin(2*pi*V/A)``, ``c = cos(2*pi*V/A)`` with ``A`` the
scan's Doppler ambiguity interval, and decodes to ``V = A/(2*pi) * atan2(s, c)``
in ``[-A/2, A/2]``. The *wrapped* error is the shortest phase difference
converted to m/s; the *ordinary* error is the plain difference of the decoded
velocities, so a pair straddling the wrap boundary has a large ordinary error.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmos_framework.evaluation.tokenizer.radar.stats import error_distribution, ratio, within

DEFAULT_DOPPLER_TOLERANCES_MPS = (0.1, 0.2, 0.3, 0.5)
# A sin/cos pair at or below this norm has no defined phase.
PHASE_NORM_EPS = 1e-6
VELOCITY_ERRORS = ("wrapped_mps", "ordinary_mps")


def decode_doppler(sin_phase: ArrayLike, cos_phase: ArrayLike, ambiguity_mps: ArrayLike) -> NDArray[np.float64]:
    """Measured (wrapped) radial velocity in m/s."""
    sin_phase = np.asarray(sin_phase, dtype=np.float64)
    cos_phase = np.asarray(cos_phase, dtype=np.float64)
    return np.arctan2(sin_phase, cos_phase) * np.asarray(ambiguity_mps, dtype=np.float64) / (2 * np.pi)


def doppler_errors(
    reference_sin: ArrayLike,
    reference_cos: ArrayLike,
    prediction_sin: ArrayLike,
    prediction_cos: ArrayLike,
    ambiguity_mps: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Signed wrapped and ordinary velocity errors (m/s), and phase validity."""
    rs, rc, ps, pc = (
        np.asarray(value, dtype=np.float64) for value in (reference_sin, reference_cos, prediction_sin, prediction_cos)
    )
    ambiguity = np.asarray(ambiguity_mps, dtype=np.float64)
    valid = (np.hypot(ps, pc) > PHASE_NORM_EPS) & (np.hypot(rs, rc) > PHASE_NORM_EPS)
    wrapped = np.arctan2(ps * rc - pc * rs, pc * rc + ps * rs) * ambiguity / (2 * np.pi)
    ordinary = (np.arctan2(ps, pc) - np.arctan2(rs, rc)) * ambiguity / (2 * np.pi)
    return wrapped, ordinary, valid


def phase_norm_stats(sin_phase: ArrayLike, cos_phase: ArrayLike) -> dict[str, float | int | None]:
    """Distribution of ``hypot(sin, cos)``; a faithful decoder keeps it near 1."""
    norm = np.hypot(np.asarray(sin_phase, dtype=np.float64), np.asarray(cos_phase, dtype=np.float64)).reshape(-1)
    if not len(norm):
        return dict.fromkeys(("mean", "std", "min", "p05", "p50", "p95", "max"), None) | {"count": 0, "undefined": 0}
    return {
        "count": len(norm),
        "undefined": int((norm <= PHASE_NORM_EPS).sum()),
        "mean": float(norm.mean()),
        "std": float(norm.std()),
        "min": float(norm.min()),
        "p05": float(np.quantile(norm, 0.05)),
        "p50": float(np.quantile(norm, 0.5)),
        "p95": float(np.quantile(norm, 0.95)),
        "max": float(norm.max()),
    }


def joint_doppler_rates(
    errors_mps: ArrayLike,
    valid: ArrayLike,
    reference_total: int,
    predicted_total: int,
    tolerances_mps: tuple[float, ...] = DEFAULT_DOPPLER_TOLERANCES_MPS,
) -> list[dict[str, Any]]:
    """Joint position+Doppler recall/precision at each tolerance.

    ``errors_mps`` holds one Doppler error per spatial match; undefined phases
    fail every tolerance. Recall divides by all reference returns and precision
    by all predicted returns, so missed and spurious returns are penalised.
    """
    errors = np.abs(np.asarray(errors_mps, dtype=np.float64))
    valid = np.asarray(valid, dtype=bool)
    if errors.shape != valid.shape:
        raise ValueError("Doppler errors and validity must align")
    rows = []
    for tolerance in tolerances_mps:
        count = int((within(errors, tolerance) & valid).sum())
        rows.append(
            {
                "tolerance_mps": tolerance,
                "joint_true_positives": count,
                "joint_recall": ratio(count, reference_total),
                "joint_precision": ratio(count, predicted_total),
                "within_tolerance_fraction_of_spatial_matches": ratio(count, len(errors)),
            }
        )
    return rows


def cell_errors(reference: dict[str, ArrayLike], prediction: dict[str, ArrayLike], ambiguity_mps: ArrayLike) -> dict:
    """Signed per-cell attribute errors between two aligned cell sets.

    Both dicts hold physical values for the same cells: ``elevation_deg``,
    ``snr_db``, ``rcs_dbsm``, ``doppler_sin`` and ``doppler_cos``. Returns
    ``wrapped_mps``, ``ordinary_mps``, ``snr_db``, ``rcs_dbsm``,
    ``elevation_deg`` and the boolean ``phase_valid``.
    """
    wrapped, ordinary, valid = doppler_errors(
        reference["doppler_sin"],
        reference["doppler_cos"],
        prediction["doppler_sin"],
        prediction["doppler_cos"],
        ambiguity_mps,
    )
    errors = {"wrapped_mps": wrapped, "ordinary_mps": ordinary, "phase_valid": valid}
    for name in ("snr_db", "rcs_dbsm", "elevation_deg"):
        errors[name] = np.asarray(prediction[name], dtype=np.float64) - np.asarray(reference[name], dtype=np.float64)
    return errors


def select(errors: dict[str, NDArray], mask: ArrayLike) -> dict[str, NDArray]:
    """Rows of every error array selected by a boolean mask."""
    mask = np.asarray(mask, dtype=bool)
    return {name: values[mask] for name, values in errors.items()}


def concatenate(parts: list[dict[str, NDArray]]) -> dict[str, NDArray]:
    """Concatenate per-scan error dicts with identical keys."""
    if not parts:
        return {}
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def summarize_cell_errors(errors: dict[str, NDArray], tolerances_mps: tuple[float, ...] = ()) -> dict[str, Any]:
    """Error distributions; velocity errors exclude undefined phases, which are counted."""
    valid = errors["phase_valid"]
    summary: dict[str, Any] = {
        "cells": len(valid),
        "phase_valid": int(valid.sum()),
        "undefined_phase": int((~valid).sum()),
        "errors": {
            name: error_distribution(values[valid] if name in VELOCITY_ERRORS else values)
            for name, values in errors.items()
            if name != "phase_valid"
        },
    }
    for name in VELOCITY_ERRORS:
        summary[f"{name}_within_tolerance_fraction"] = {
            tolerance: ratio(int((within(np.abs(errors[name]), tolerance) & valid).sum()), len(valid))
            for tolerance in tolerances_mps
        }
    return summary


def paired_comparison(
    errors_a: dict[str, NDArray],
    errors_b: dict[str, NDArray],
    retained_a: ArrayLike,
    retained_b: ArrayLike,
    tolerances_mps: tuple[float, ...] = (),
) -> dict[str, Any]:
    """Compare two models on the reference cells both retained.

    ``errors_*`` are per-reference-cell errors over the same reference cells;
    ``retained_*`` say which of those cells each model predicted occupied.
    Restricting both models to one cell population removes the bias from
    differing match sets when comparing attribute errors.
    """
    retained_a = np.asarray(retained_a, dtype=bool)
    retained_b = np.asarray(retained_b, dtype=bool)
    common = retained_a & retained_b
    summaries = [summarize_cell_errors(select(errors, common), tolerances_mps) for errors in (errors_a, errors_b)]
    delta = {}
    for name, first in summaries[0]["errors"].items():
        second = summaries[1]["errors"][name]["mae"]
        # Undefined when either model has no defined value on the common cells (e.g. no valid phase).
        delta[name] = None if first["mae"] is None or second is None else second - first["mae"]
    return {
        "reference_cells": len(common),
        "common_retained": int(common.sum()),
        "common_fraction_of_reference": ratio(int(common.sum()), len(common)),
        "common_fraction_of_a_retained": ratio(int(common.sum()), int(retained_a.sum())),
        "common_fraction_of_b_retained": ratio(int(common.sum()), int(retained_b.sum())),
        "a": summaries[0],
        "b": summaries[1],
        "b_minus_a_mae": delta,
    }

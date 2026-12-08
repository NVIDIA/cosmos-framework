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

"""Shared ratio, tolerance and error-distribution conventions."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Gates are inclusive, with a relative slack so values that equal a gate in exact
# arithmetic (e.g. one grid cell computed through radians/degrees) still pass.
GATE_RELATIVE_SLACK = 1e-10


def within(abs_error: ArrayLike, tolerance: float) -> NDArray[np.bool_]:
    """Inclusive tolerance test shared by every gate in this package."""
    return np.asarray(abs_error) <= tolerance * (1.0 + GATE_RELATIVE_SLACK)


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    """``numerator / denominator``, or ``None`` when the denominator is zero."""
    return numerator / denominator if denominator else None


def wrap_signed(delta: ArrayLike, period: ArrayLike) -> NDArray[np.float64]:
    """Shortest signed circular difference in ``[-period/2, period/2)``."""
    delta = np.asarray(delta, dtype=np.float64)
    period = np.asarray(period, dtype=np.float64)
    return (delta + period / 2.0) % period - period / 2.0


def error_distribution(values: ArrayLike) -> dict[str, float | int | None]:
    """Summary of signed errors: bias, MAE, RMSE, signed median, |error| quantiles.

    Empty input yields ``count`` 0 and ``None`` statistics rather than NaN.
    """
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Error values must be finite")
    if not len(values):
        return dict.fromkeys(("bias", "mae", "rmse", "median", "p50_abs", "p95_abs", "max_abs"), None) | {"count": 0}
    absolute = np.abs(values)
    return {
        "count": len(values),
        "bias": float(values.mean()),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.square(values).mean())),
        "median": float(np.median(values)),
        "p50_abs": float(np.quantile(absolute, 0.5)),
        "p95_abs": float(np.quantile(absolute, 0.95)),
        "max_abs": float(absolute.max()),
    }

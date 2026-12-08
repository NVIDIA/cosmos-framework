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

"""Decoded-space KPIs of generated radar scans against the real future scans.

Inputs are native 6-channel clips ``[6, T, H, W]`` (rows = range bins, columns = azimuth over
+-AZIMUTH_MAX_DEG), as returned by ``RadarTokenizerInterface.decode`` and by the prepared-clip loader,
plus the per-scan Doppler ambiguity ``A`` (m/s) and manifest ego speed (m/s).

Radial velocity from the phase channels: ``u = atan2(sin, cos) / pi`` and ``v = u * A / 2`` in
``[-A/2, A/2)``. A cell whose ``(sin, cos)`` norm is at most ``PHASE_NORM_EPS`` has no defined phase: its
velocity is NaN, so it never matches on Doppler and is never static, but it still counts as a point. A point is *static* when ``wrap_A(v - s * v_ego * cos(az))`` is within ``tol``; the
sign ``s`` is a sensor convention calibrated once on real scans (``static_sign``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter

from cosmos_framework.data.tokenizer.radar.grid import AZIMUTH_MAX_DEG, COS_PHASE, MASK, SIN_PHASE
from cosmos_framework.evaluation.tokenizer.radar.attributes import PHASE_NORM_EPS

STOPPED_MPS = 0.5
STATIC_TOL_MPS = 0.5
VELOCITY_SAMPLE_CAP = 200_000


def occupancy(clip: np.ndarray) -> np.ndarray:
    """``[T, H, W]`` bool occupancy of a native clip ``[6, T, H, W]``."""
    return np.asarray(clip[MASK]) >= 0.5


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Square dilation of ``[T, H, W]`` per scan (no wrap: the azimuth axis is a +-60 deg sector)."""
    if radius == 0:
        return mask
    return maximum_filter(mask.astype(np.uint8), size=(1, 2 * radius + 1, 2 * radius + 1), mode="constant") > 0


def tolerant_counts(pred: np.ndarray, ref: np.ndarray, radius: int) -> dict[str, np.ndarray]:
    """Per-scan counts for tolerance-``radius`` F1: predicted points near a reference point and vice versa."""
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {ref.shape}")
    axes = (1, 2)
    return {
        "n_pred": pred.sum(axis=axes),
        "n_ref": ref.sum(axis=axes),
        "pred_hit": (pred & dilate(ref, radius)).sum(axis=axes),
        "ref_hit": (ref & dilate(pred, radius)).sum(axis=axes),
    }


def f1_from_counts(n_pred: float, n_ref: float, pred_hit: float, ref_hit: float) -> dict[str, float | None]:
    precision = pred_hit / n_pred if n_pred else None
    recall = ref_hit / n_ref if n_ref else None
    if precision is None or recall is None or precision + recall == 0:
        f1 = 0.0 if (n_pred or n_ref) else None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def radial_velocity(clip: np.ndarray, ambiguity: np.ndarray) -> np.ndarray:
    """``[T, H, W]`` radial velocity (m/s) from the phase channels and per-scan ``A`` ``[T]``; NaN where the
    phase is undefined (``(sin, cos)`` norm at most ``PHASE_NORM_EPS``)."""
    sin, cos = np.asarray(clip[SIN_PHASE], dtype=np.float64), np.asarray(clip[COS_PHASE], dtype=np.float64)
    u = np.arctan2(sin, cos) / np.pi
    velocity = u * np.asarray(ambiguity, dtype=np.float64)[:, None, None] / 2.0
    return np.where(np.hypot(sin, cos) > PHASE_NORM_EPS, velocity, np.nan)


def azimuth_cos(cols: int) -> np.ndarray:
    centers = -AZIMUTH_MAX_DEG + (np.arange(cols) + 0.5) * (2 * AZIMUTH_MAX_DEG / cols)
    return np.cos(np.deg2rad(centers))


def wrap(value: np.ndarray, ambiguity: np.ndarray) -> np.ndarray:
    return (value + ambiguity / 2.0) % ambiguity - ambiguity / 2.0


def static_residual(velocity: np.ndarray, ambiguity: np.ndarray, ego_speed: np.ndarray, sign: float) -> np.ndarray:
    """Wrapped residual ``[T, H, W]`` to the static-world Doppler ``s * v_ego * cos(az)``."""
    t, _, w = velocity.shape
    a = np.asarray(ambiguity, dtype=np.float64)[:, None, None]
    expected = sign * np.asarray(ego_speed, dtype=np.float64)[:, None, None] * azimuth_cos(w)[None, None, :]
    return wrap(velocity - expected, a)


def static_inliers(
    velocity: np.ndarray,
    occupancy: np.ndarray,
    ambiguity: np.ndarray,
    ego_speed: np.ndarray,
    tol: float = STATIC_TOL_MPS,
) -> dict[str, tuple[int, int]]:
    """``{"+1"|"-1": (inliers, points)}`` over the moving scans of one real clip, for both sign conventions.

    ``velocity`` [T,H,W], ``occupancy`` [T,H,W], ``ambiguity`` [T], ``ego_speed`` [T]. Only occupied cells with a
    defined velocity count: a cell whose Doppler phase is undefined (NaN velocity) is evidence for neither sign.
    """
    moving = np.asarray(ego_speed) >= STOPPED_MPS  # [T]
    counts = {}
    for sign in (1.0, -1.0):
        if not moving.any():
            counts[f"{sign:+.0f}"] = (0, 0)
            continue
        residual = static_residual(
            velocity[moving], np.asarray(ambiguity)[moving], np.asarray(ego_speed)[moving], sign
        )  # [T_moving,H,W]
        points = occupancy[moving] & np.isfinite(velocity[moving])  # [T_moving,H,W]
        counts[f"{sign:+.0f}"] = (int((np.abs(residual[points]) <= tol).sum()), int(points.sum()))
    return counts


def static_sign_from_counts(counts: Iterable[dict[str, tuple[int, int]]]) -> tuple[float, dict[str, float]]:
    """Sign convention with the larger static-inlier fraction, from per-clip ``static_inliers`` counts.

    Takes any iterable, so a caller can stream clips one at a time; the integer sums make the result
    independent of how the clips are grouped.
    """
    totals = {key: [0, 0] for key in ("+1", "-1")}
    for clip in counts:
        for key, (inliers, points) in clip.items():
            totals[key][0] += inliers
            totals[key][1] += points
    fractions = {key: inliers / total if total else 0.0 for key, (inliers, total) in totals.items()}
    best = max((1.0, -1.0), key=lambda s: fractions[f"{s:+.0f}"])
    return best, fractions


def static_sign(
    velocities: Sequence[np.ndarray],
    occupancies: Sequence[np.ndarray],
    ambiguities: Sequence[np.ndarray],
    ego_speeds: Sequence[np.ndarray],
    tol: float = STATIC_TOL_MPS,
) -> tuple[float, dict[str, float]]:
    """Sign convention with the larger static-inlier fraction over moving scans of real clips."""
    return static_sign_from_counts(
        static_inliers(v, occ, a, ego, tol)
        for v, occ, a, ego in zip(velocities, occupancies, ambiguities, ego_speeds, strict=True)
    )


def wasserstein_1d(a: np.ndarray, b: np.ndarray, quantiles: int = 1000) -> float | None:
    """W1 between two 1-D empirical distributions (quantile-function L1 on a uniform grid)."""
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        return None
    q = (np.arange(quantiles) + 0.5) / quantiles
    return float(np.abs(np.quantile(a, q) - np.quantile(b, q)).mean())


def ambiguity_phases(true_window: np.ndarray, period: int = 3) -> tuple[np.ndarray, bool]:
    """Per-phase mean of the real A over a window (phase = scan index mod ``period``) and whether the
    window's A is cleanly ``period``-cyclic (every phase's spread smaller than half the closest gap)."""
    a = np.asarray(true_window, dtype=np.float64)
    phase = np.arange(a.size) % period
    means = np.array([a[phase == p].mean() for p in range(period)])
    spread = max(np.abs(a[phase == p] - means[p]).max() for p in range(period))
    gaps = np.abs(means[:, None] - means[None, :])[~np.eye(period, dtype=bool)]
    return means, bool(spread < gaps.min() / 2)


def ambiguity_cycle_metrics(a_hat: np.ndarray, true_window: np.ndarray, first_index: int) -> dict[str, Any] | None:
    """A toggling realism of generated scans ``a_hat`` that sit at window indices ``first_index..``.

    Returns per-scan absolute errors, band hits (nearest real phase mean = the scan's true phase) and
    valid 3-cycles (each consecutive triple of predicted phases is a permutation), or None when the
    real window is not cleanly 3-cyclic. A non-finite ``A_hat`` (a decoded scan with no occupied cell)
    is a miss: no band hit, no valid cycle through it, NaN error, and ``finite`` False.
    """
    means, cyclic = ambiguity_phases(true_window)
    if not cyclic:
        return None
    a_hat = np.asarray(a_hat, dtype=np.float64)
    finite = np.isfinite(a_hat)
    index = first_index + np.arange(a_hat.size)
    true = np.asarray(true_window, dtype=np.float64)[index]
    distance = np.abs(np.where(finite, a_hat, 0.0)[:, None] - means[None, :])
    predicted_phase = np.where(finite, distance.argmin(axis=1), -1)
    triples = [
        bool(finite[i : i + 3].all()) and len(set(predicted_phase[i : i + 3].tolist())) == 3
        for i in range(a_hat.size - 2)
    ]
    return {
        "abs_error": np.where(finite, np.abs(a_hat - true), np.nan),
        "band_hit": finite & (predicted_phase == index % 3),
        "valid_cycle": np.asarray(triples, dtype=bool),
        "finite": finite,
    }


def _static_zeros() -> np.ndarray:
    """Default static counter ``[pred_static, pred_n, ref_static, ref_n]`` (a module function, so scorers pickle)."""
    return np.zeros(4, np.int64)


class ConditionScorer:
    """Accumulates the KPIs of one condition (recon / copy / dit ...) over windows.

    ``add`` takes the decoded future scans ``pred`` and the real future scans ``ref`` (native clips
    ``[6, K, H, W]``), the real A and ego speed of those scans, and optionally the decoded ``A_hat``
    ``[K]`` (plus_a tokenizers) together with the real A of the whole window for the cycle metrics.
    """

    def __init__(
        self, radii: Sequence[int] = (0, 2), sign: float = 1.0, seed: int = 0, defer_sampling: bool = False
    ) -> None:
        """``defer_sampling=True`` makes a partial scorer for one worker: it keeps every velocity array unsampled, in draw
        order, so that ``merge`` can apply the receiving scorer's seeded subsampling exactly as ``add`` would have."""
        self.radii = tuple(radii)
        self.sign = float(sign)
        self.rng = np.random.default_rng(seed)
        self.defer_sampling = defer_sampling
        self.deferred: list[tuple[str, np.ndarray]] = []  # (velocity list name, unsampled values), in draw order
        self.counts: dict[int, dict[str, np.ndarray]] = {}
        self.point_ratio: list[float] = []
        self.vel = {"pred": [], "ref": [], "pred_ahat": []}
        self.static = defaultdict(_static_zeros)  # key -> [pred_static, pred_n, ref_static, ref_n]
        self.ambiguity: dict[str, list[np.ndarray]] = defaultdict(list)
        self.windows = 0
        self.phase_undefined_pred = 0
        self.cycle_skipped = 0
        self.per_window: list[dict[str, Any]] = []

    def _sample(self, values: np.ndarray) -> np.ndarray:
        cap = VELOCITY_SAMPLE_CAP // 64
        if values.size > cap:
            values = self.rng.choice(values, cap, replace=False)
        return values

    def _add_velocity(self, name: str, values: np.ndarray) -> None:
        """Append ``values`` (subsampled with this scorer's RNG) to the ``name`` velocity distribution."""
        if self.defer_sampling:
            self.deferred.append((name, values))
        else:
            self.vel[name].append(self._sample(values))

    def merge(self, part: ConditionScorer) -> None:
        """Fold in ``part``, a ``defer_sampling`` scorer that saw the windows following the ones already added.

        Merging the parts of consecutive windows in window order gives exactly the state of one scorer that ``add``-ed
        every window itself: counts are sums, lists are concatenated in order, and the deferred velocity arrays are
        subsampled here, in their original draw order, with this scorer's RNG.
        """
        if not part.defer_sampling or part.radii != self.radii or part.sign != self.sign:
            raise ValueError("merge takes a defer_sampling scorer with the same radii and sign")
        for radius, counts in part.counts.items():
            if radius not in self.counts:
                self.counts[radius] = {key: np.zeros_like(value) for key, value in counts.items()}
            for key, value in counts.items():
                self.counts[radius][key] += value
        self.per_window.extend(part.per_window)
        self.point_ratio.extend(part.point_ratio)
        self.phase_undefined_pred += part.phase_undefined_pred
        for name, values in part.deferred:
            self._add_velocity(name, values)
        for key, value in part.static.items():
            self.static[key] += value
        for key, value in part.ambiguity.items():
            self.ambiguity[key].extend(value)
        self.cycle_skipped += part.cycle_skipped
        self.windows += part.windows

    def add(
        self,
        pred: np.ndarray,
        ref: np.ndarray,
        ambiguity: np.ndarray,
        ego_speed: np.ndarray,
        a_hat: np.ndarray | None = None,
        window_ambiguity: np.ndarray | None = None,
        first_index: int = 0,
        group: str | None = None,
        pred_ambiguity: np.ndarray | None = None,
    ) -> None:
        """``group`` (e.g. the drive id) labels this window's per-window counts for paired bootstraps.
        ``pred_ambiguity`` is the A that ``pred``'s phases were measured with when it differs from the
        reference scans' (the copy baseline repeats an earlier scan, whose phase belongs to its own A)."""
        pred_occ, ref_occ = occupancy(pred), occupancy(ref)
        k = pred_occ.shape[0]
        window_counts: dict[str, Any] = {"group": group}
        for radius in self.radii:
            counts = tolerant_counts(pred_occ, ref_occ, radius)
            if radius not in self.counts:
                self.counts[radius] = {key: np.zeros(k, np.int64) for key in counts}
            for key, value in counts.items():
                self.counts[radius][key] += value
            window_counts[f"r{radius}"] = [int(counts[key].sum()) for key in ("n_pred", "n_ref", "pred_hit", "ref_hit")]
        self.per_window.append(window_counts)
        n_pred, n_ref = pred_occ.sum(axis=(1, 2)), ref_occ.sum(axis=(1, 2))
        self.point_ratio.extend((n_pred[n_ref > 0] / n_ref[n_ref > 0]).tolist())
        pred_a = ambiguity if pred_ambiguity is None else pred_ambiguity
        v_pred, v_ref = radial_velocity(pred, pred_a), radial_velocity(ref, ambiguity)
        # Undefined phases (NaN velocity) stay in the point counts but not in the velocity distributions.
        self.phase_undefined_pred += int(np.isnan(v_pred[pred_occ]).sum())
        self._add_velocity("pred", v_pred[pred_occ][np.isfinite(v_pred[pred_occ])])
        self._add_velocity("ref", v_ref[ref_occ][np.isfinite(v_ref[ref_occ])])
        if a_hat is not None:
            v_hat = radial_velocity(pred, a_hat)[pred_occ]
            self._add_velocity("pred_ahat", v_hat[np.isfinite(v_hat)])
        r_pred = np.abs(static_residual(v_pred, pred_a, ego_speed, self.sign)) <= STATIC_TOL_MPS
        r_ref = np.abs(static_residual(v_ref, ambiguity, ego_speed, self.sign)) <= STATIC_TOL_MPS
        for scan in range(k):
            key = "stopped" if ego_speed[scan] < STOPPED_MPS else "moving"
            self.static[key] += np.array(
                [
                    (r_pred[scan] & pred_occ[scan]).sum(),
                    pred_occ[scan].sum(),
                    (r_ref[scan] & ref_occ[scan]).sum(),
                    ref_occ[scan].sum(),
                ]
            )
        if a_hat is not None and window_ambiguity is not None:
            cycle = ambiguity_cycle_metrics(a_hat, window_ambiguity, first_index)
            if cycle is None:
                self.cycle_skipped += 1
            else:
                for key, value in cycle.items():
                    self.ambiguity[key].append(value)
        self.windows += 1

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"windows": self.windows}
        for radius, counts in self.counts.items():
            per_step = [
                f1_from_counts(*(float(counts[key][step]) for key in ("n_pred", "n_ref", "pred_hit", "ref_hit")))["f1"]
                for step in range(len(counts["n_pred"]))
            ]
            total = f1_from_counts(*(float(counts[key].sum()) for key in ("n_pred", "n_ref", "pred_hit", "ref_hit")))
            out[f"occ_r{radius}"] = total | {"f1_per_step": per_step}
        ratio = np.asarray(self.point_ratio)
        out["point_ratio_median"] = float(np.median(ratio)) if ratio.size else None
        out["point_ratio_in_band_0.5_2"] = float(((ratio >= 0.5) & (ratio <= 2.0)).mean()) if ratio.size else None
        ref_v = np.concatenate(self.vel["ref"]) if self.vel["ref"] else np.zeros(0)
        out["doppler_w1_true_a"] = wasserstein_1d(np.concatenate(self.vel["pred"]), ref_v) if self.vel["pred"] else None
        out["doppler_phase_undefined_pred"] = self.phase_undefined_pred
        out["doppler_w1_a_hat"] = (
            wasserstein_1d(np.concatenate(self.vel["pred_ahat"]), ref_v) if self.vel["pred_ahat"] else None
        )
        for key, (ps, pn, rs, rn) in self.static.items():
            out[f"static_fraction_{key}"] = {
                "pred": ps / pn if pn else None,
                "ref": rs / rn if rn else None,
                "pred_points": int(pn),
                "ref_points": int(rn),
            }
        if self.ambiguity:
            errors = np.concatenate(self.ambiguity["abs_error"])
            out["a_hat_mae_mps"] = float(np.nanmean(errors)) if np.isfinite(errors).any() else None
            out["a_hat_nonfinite_fraction"] = float(1.0 - np.concatenate(self.ambiguity["finite"]).mean())
            out["a_band_accuracy"] = float(np.concatenate(self.ambiguity["band_hit"]).mean())
            cycles = np.concatenate(self.ambiguity["valid_cycle"])
            out["a_valid_cycle_fraction"] = float(cycles.mean()) if cycles.size else None
        out["a_cycle_windows_skipped"] = self.cycle_skipped
        out["per_window"] = self.per_window
        return out


def dit_skill(f1_dit: float | None, f1_copy: float | None, f1_recon: float | None) -> float | None:
    """``(F1_dit - F1_copy) / (F1_recon - F1_copy)``: 0 = copies the last prefix scan, 1 = tokenizer ceiling."""
    if None in (f1_dit, f1_copy, f1_recon) or f1_recon == f1_copy:
        return None
    return (f1_dit - f1_copy) / (f1_recon - f1_copy)


def _f1_of(rows: np.ndarray) -> float:
    """F1 of summed per-window counts ``[n_pred, n_ref, pred_hit, ref_hit]``."""
    f1 = f1_from_counts(*(float(v) for v in rows.sum(axis=0)))["f1"]
    return 0.0 if f1 is None else f1


def paired_skill_bootstrap(
    candidate: dict[str, list[dict[str, Any]]],
    baseline: dict[str, list[dict[str, Any]]],
    radius: int,
    reps: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Drive-level paired bootstrap of the candidate - baseline difference in ``dit_skill`` and in raw
    ``F1_dit - F1_copy``. Each argument maps condition (``recon``/``copy``/``dit``) to its scorer's
    ``per_window`` list; both candidates must have been scored on the same windows (same groups, same
    order). The ``dit`` list may hold several samples per window (consecutive entries)."""
    key = f"r{radius}"

    def table(per_condition: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, np.ndarray], list[str]]:
        groups = [w["group"] for w in per_condition["recon"]]
        per_group: dict[str, np.ndarray] = {}
        for condition, windows in per_condition.items():
            rows = np.array([w[key] for w in windows], dtype=np.float64)
            labels = [w["group"] for w in windows]
            per_group[condition] = np.stack(
                [rows[[i for i, g in enumerate(labels) if g == u]].sum(0) for u in dict.fromkeys(groups)]
            )
        return per_group, list(dict.fromkeys(groups))

    cand, cand_groups = table(candidate)
    base, base_groups = table(baseline)
    if cand_groups != base_groups:
        raise ValueError("candidate and baseline were not scored on the same windows")

    def stats(t: dict[str, np.ndarray], idx: np.ndarray) -> tuple[float, float]:
        f1 = {c: _f1_of(t[c][idx]) for c in ("recon", "copy", "dit")}
        skill = dit_skill(f1["dit"], f1["copy"], f1["recon"])
        return (np.nan if skill is None else skill), f1["dit"] - f1["copy"]

    everything = np.arange(len(cand_groups))
    point = np.subtract(stats(cand, everything), stats(base, everything))
    rng = np.random.default_rng(seed)
    draws = np.array(
        [
            np.subtract(stats(cand, i), stats(base, i))
            for i in (rng.integers(0, len(cand_groups), len(cand_groups)) for _ in range(reps))
        ]
    )
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return {
        "groups": len(cand_groups),
        "delta_skill": float(point[0]),
        "delta_skill_ci95": [float(lo[0]), float(hi[0])],
        "delta_raw_f1_gain": float(point[1]),
        "delta_raw_f1_gain_ci95": [float(lo[1]), float(hi[1])],
    }

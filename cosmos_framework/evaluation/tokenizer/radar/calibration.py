# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Cut-off calibration, operating points, average precision and the corrected real-vs-real ceiling.

One implementation for every consumer: the DiT headline scorer, the cut-off sweep diagnostic and RadarBench.

**Cut-off.** A model outputs a per-cell point probability; a cut-off on it gives the point cloud. The calibrated
cut-off ``tau*`` (:func:`density_cutoff`) is where the model generates as many points as the real radar, read off a
sweep of pooled counts on calibration clips: the first grid interval where ``generated / real`` drops below the target,
linearly interpolated. A target above 1 gives the recall-leaning operating points (:func:`operating_points`). Outside
the reachable range the cut-off is clamped to the grid edge and flagged.

**Average precision** (:func:`average_precision`): precision at each grid cut-off, taken in order of recall and made
non-increasing in recall (running max from the highest-recall end), integrated over recall from 0 up to the highest
recall on the grid. It is a partial area, not normalised by that last recall.

**F1-optimal points** (:func:`operating_point_diagnostic`): per point set (moving / stationary / overall), the best F1
over the sweep, its cut-off and point ratio, next to AP and the density-matched point.

**Corrected ceiling.** The previous real scan, corrected into the current scan's frame, matched to the current real
scan with the same gate as the model. Two definitions are kept; both are selectable by name
(:data:`CEILING_DEFINITIONS`) so that every published number stays reproducible:

* ``ceiling_v2`` (the default from 2026-11-05; :func:`ceiling_counts_v2`). The radar's planar motion between the two
  scans: sensor-frame velocity (vx, vy) fitted per scan to the map control raster's predicted static-world Doppler
  (it carries the yaw rate x lever arm and the mount yaw), heading change per scan step from registering the map
  raster of the earlier scan onto the later one, and the step time from the per-scan sensor timestamps (else
  50 ms per radar cycle). Static points (static-world value ``-(vx cos az + vy sin az) cos el``) are moved through
  that rotation and translation, and their Doppler is unfolded around the earlier static-world value, moved to the
  later one at the new line of sight, and re-wrapped with the current scan's ambiguity. Moving points keep their
  measured position, but their Doppler is unfolded the same way and re-wrapped with the current scan's ambiguity.
  The official gate's Doppler half-width reads the scored scan's fitted sensor velocity (``gt["ego_vxy"]`` via
  :func:`gate_gt` / :func:`gate_velocity`), on the model's side and the ceiling's alike (the default,
  :data:`SENSOR_VELOCITY_GATE`). With ``sensor_velocity_gate=False`` it reads the scan's ego speed as motion along the
  boresight, the definition of every number published up to 2026-11-23.
* ``ceiling_v1`` (published numbers up to 2026-11-05; :func:`ceiling_counts_v1`). Static points are translated along
  the boresight by the ego speed only (no yaw, no lever arm), over the clip's mean scan period from its rounded camera
  frame ids; moving points are kept as measured, Doppler included, i.e. still wrapped with the previous scan's
  ambiguity. The ambiguity changes from scan to scan, so movers faster than half the ambiguity often miss their match.

Pure numpy / scipy over point dicts (:func:`sensor_noise.points_from_cells` layout) and count arrays.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

EPS = 1e-12
OPERATING_RATIOS = (1.0, 1.1, 1.2)
POINT_SETS = ("moving", "stationary", "overall")
SWEEP_FIELDS = ("tp", "npred", "tp_real_moving", "tp_gen_moving", "npred_moving")

STATIC_SIGN = -1.0  # static-world radial velocity = STATIC_SIGN * v_ego * cos(azimuth)
STATIC_TOL_MPS = 0.5
STOPPED_MPS = 0.5
CAMERA_FPS = 30.0
# The official Strict F1 gate, gate v2 (= sensor_noise.OFFICIAL_METRIC, checked in the tests; a literal here so the
# count-only functions need numpy alone). Gate v1, "sn_osnr_sd", is still selected by passing metric="sn_osnr_sd".
OFFICIAL_METRIC = "sn_snrrange_sd"


def _sensor_noise() -> Any:
    """The matcher module, imported on first use: the count-only functions above need numpy alone (no scipy)."""
    from cosmos_framework.evaluation.tokenizer.radar import sensor_noise

    return sensor_noise


# ----------------------------------------------------------------------------------------------------------- F1 basics
def f1(tp: Any, n_pred: Any, n_real: Any) -> Any:
    """``2 TP / (generated + real)`` on pooled counts (scalars or arrays)."""
    return 2 * tp / np.maximum(n_pred + n_real, EPS)


def set_f1(tp_real: Any, tp_gen: Any, n_real: Any, n_gen: Any) -> Any:
    """F1 of one point set: (matched real + matched generated points of the set) / (real + generated points of it)."""
    return (tp_real + tp_gen) / np.maximum(n_real + n_gen, EPS)


def precision_recall(tp_real: Any, tp_gen: Any, n_real: Any, n_gen: Any) -> tuple[Any, Any]:
    """Precision (1 where nothing is generated) and recall."""
    precision = np.where(n_gen > 0, tp_gen / np.maximum(n_gen, 1), 1.0)
    return precision, tp_real / np.maximum(n_real, EPS)


# ------------------------------------------------------------------------------------------------------ calibration
@dataclass(frozen=True)
class Cutoff:
    """A calibrated cut-off; ``edge`` says why it was clamped to the grid edge (None when interpolated)."""

    value: float
    edge: str | None = None


def density_cutoff(
    cutoffs: Sequence[float], n_pred: Sequence[float], n_real: Sequence[float], target: float = 1.0
) -> Cutoff:
    """Cut-off where ``n_pred / n_real`` (pooled over the calibration clips, per grid cut-off) crosses ``target``.

    ``cutoffs`` ascending; the generated count falls as the cut-off rises. Linear interpolation inside the first grid
    interval whose upper end is below the target.
    """
    c = np.asarray(cutoffs, np.float64)
    ratio = np.asarray(n_pred, np.float64) / np.asarray(n_real, np.float64)
    if c.ndim != 1 or ratio.shape != c.shape or len(c) < 2 or not np.all(np.diff(c) > 0):
        raise ValueError("cutoffs must be strictly increasing, with one count per cut-off")
    if ratio[0] < target:
        return Cutoff(float(c[0]), "below_target_at_lowest_cutoff")
    if ratio[-1] >= target:
        return Cutoff(float(c[-1]), "above_target_at_highest_cutoff")
    j = int(np.argmax(ratio < target))
    r0, r1 = ratio[j - 1], ratio[j]
    return Cutoff(float(c[j - 1] + (r0 - target) / (r0 - r1) * (c[j] - c[j - 1])))


def operating_points(
    cutoffs: Sequence[float],
    n_pred: Sequence[float],
    n_real: Sequence[float],
    ratios: Sequence[float] = OPERATING_RATIOS,
) -> dict[float, Cutoff]:
    """Density operating points: the cut-off at each target ``generated / real`` ratio (1.0 is ``tau*``)."""
    return {float(r): density_cutoff(cutoffs, n_pred, n_real, r) for r in ratios}


def average_precision(precision: np.ndarray, recall: np.ndarray) -> np.ndarray:
    """Partial AP over a cut-off sweep: arrays ``(..., cut-offs)`` with the cut-offs ascending.

    The points are taken in order of recall, not of cut-off. For all points recall only falls as the cut-off rises,
    so the two orders agree; for the moving or stationary subset a match can move between the subsets as the cut-off
    changes, so the subset's recall need not be monotonic in the cut-off.
    """
    p = np.asarray(precision, np.float64)
    r = np.asarray(recall, np.float64)
    order = np.argsort(r[..., ::-1], axis=-1, kind="stable")  # ascending recall; ties keep the high-cut-off first
    p = np.take_along_axis(p[..., ::-1], order, -1)
    r = np.take_along_axis(r[..., ::-1], order, -1)
    p_max = np.flip(np.maximum.accumulate(np.flip(p, -1), -1), -1)
    return r[..., 0] * p_max[..., 0] + np.sum(np.diff(r, axis=-1) * p_max[..., 1:], -1)


def f1_optimal(cutoffs: Sequence[float], f1_curve: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(index, cut-off, max F1)`` of the best cut-off along the last axis; the lowest cut-off wins a tie."""
    best = np.argmax(f1_curve, -1)
    return best, np.asarray(cutoffs, np.float64)[best], np.take_along_axis(f1_curve, best[..., None], -1)[..., 0]


def validate_sweep_counts(c: Mapping[str, Any], name: str = "counts") -> None:
    """Raise ``ValueError`` unless the counts of :func:`operating_point_diagnostic` are consistent.

    Matched pairs cannot exceed the generated or real points; moving counts cannot exceed the totals; the ceiling counts
    the same real points as the model; every counter is a finite, non-negative whole count.
    """
    counters = ["real_points", "real_points_moving", "ceiling_tp", "ceiling_npred", "ceiling_ngt"]
    if "scans" in c:  # the sweep loader passes the scan count too: it is the scan floor's input
        counters.append("scans")
    for prefix in ("sweep_", "density_"):
        counters += [f"{prefix}{n}" for n in ("tp", "npred", "tp_real_moving", "tp_gen_moving", "npred_moving")]
    negative = [n for n in counters if not np.all(np.isfinite(np.asarray(c[n], np.float64)) & (np.asarray(c[n]) >= 0))]
    if negative:
        raise ValueError(f"{name}: counters that are negative or not finite: {negative}")
    # counts are whole numbers (a fractional scan count would count as a scored clip)
    fractional = [n for n in counters if not np.all(np.mod(np.asarray(c[n], np.float64), 1.0) == 0)]
    if fractional:
        raise ValueError(f"{name}: counters that are not whole counts: {fractional}")
    if "scans" in c:
        # no scored scan means no points or matches: such counters would add points while counting as no clip
        empty = np.asarray(c["scans"]) == 0
        nonzero = []
        for n in counters:
            if n == "scans":
                continue
            v = np.asarray(c[n]) != 0
            if v.ndim > empty.ndim:  # a per-cut-off counter: nonzero at any cut-off
                v = v.reshape(*empty.shape, -1).any(axis=-1)
            if np.any(empty & v):
                nonzero.append(n)
        if nonzero:
            raise ValueError(f"{name}: no scored scan, but nonzero counters: {nonzero}")
    real, real_m = np.asarray(c["real_points"]), np.asarray(c["real_points_moving"])
    checks = [("real_points_moving <= real_points", real_m <= real)]
    for prefix in ("sweep_", "density_"):
        tp, npred = np.asarray(c[f"{prefix}tp"]), np.asarray(c[f"{prefix}npred"])
        tp_rm, tp_gm = np.asarray(c[f"{prefix}tp_real_moving"]), np.asarray(c[f"{prefix}tp_gen_moving"])
        npred_m = np.asarray(c[f"{prefix}npred_moving"])
        r, rm = (real[..., None], real_m[..., None]) if prefix == "sweep_" else (real, real_m)
        checks += [
            (f"{prefix}tp <= {prefix}npred and real_points", (tp <= npred) & (tp <= r)),
            (f"{prefix}npred_moving <= {prefix}npred", npred_m <= npred),
            (f"{prefix}tp_real_moving <= {prefix}tp and real_points_moving", (tp_rm <= tp) & (tp_rm <= rm)),
            (f"{prefix}tp_gen_moving <= {prefix}tp and {prefix}npred_moving", (tp_gm <= tp) & (tp_gm <= npred_m)),
            (
                f"{prefix} stationary matches <= stationary points",
                (tp - tp_rm <= r - rm) & (tp - tp_gm <= npred - npred_m),
            ),
        ]
    tp_c = np.asarray(c["ceiling_tp"])
    checks.append(
        (
            "ceiling_tp <= ceiling_npred and ceiling_ngt",
            (tp_c <= np.asarray(c["ceiling_npred"])) & (tp_c <= np.asarray(c["ceiling_ngt"])),
        )
    )
    # the ceiling is scored on the same real scans as the model, so it counts the same real points
    checks.append(("ceiling_ngt == real_points", np.asarray(c["ceiling_ngt"]) == real))
    bad = [rule for rule, ok in checks if not np.all(ok)]
    if bad:
        raise ValueError(f"{name}: inconsistent counts: {bad}")


def point_set_counts(c: Mapping[str, Any], point_set: str, prefix: str) -> tuple[Any, Any, Any, Any]:
    """(matched real, matched generated, real, generated) points of one set; ``prefix`` = ``sweep_`` or ``density_``."""
    tp, npred = c[f"{prefix}tp"], c[f"{prefix}npred"]
    tp_rm, tp_gm, npred_m = c[f"{prefix}tp_real_moving"], c[f"{prefix}tp_gen_moving"], c[f"{prefix}npred_moving"]
    real, real_m = c["real_points"], c["real_points_moving"]
    if prefix == "sweep_":
        real, real_m = real[..., None], real_m[..., None]
    if point_set == "overall":
        return tp, tp, real, npred
    if point_set == "moving":
        return tp_rm, tp_gm, real_m, npred_m
    if point_set == "stationary":
        return tp - tp_rm, tp - tp_gm, real - real_m, npred - npred_m
    raise KeyError(point_set)


def operating_point_diagnostic(c: Mapping[str, Any], cutoffs: Sequence[float]) -> dict[str, dict[str, Any]]:
    """Per point set: F1 and ratio curves, the F1-optimal point, AP and the density-matched point.

    ``c`` holds pooled counts (see ``tools/README.md``, cut-off sweep count files): scalars, or arrays with a leading
    bootstrap axis. ``max_minus_density_f1`` is signed: the density cut-off lies between grid points, so its F1 can
    exceed every grid value.
    """
    out: dict[str, dict[str, Any]] = {}
    for point_set in POINT_SETS:
        tp_real, tp_gen, real, gen = point_set_counts(c, point_set, "sweep_")
        curve = set_f1(tp_real, tp_gen, real, gen)
        precision, recall = precision_recall(tp_real, tp_gen, real, gen)
        ratio = gen / np.maximum(real, EPS)
        best, cutoff, best_f1 = f1_optimal(cutoffs, curve)
        pick = lambda x, best=best: np.take_along_axis(x, best[..., None], -1)[..., 0]  # noqa: E731
        d_real, d_gen, d_n_real, d_n_gen = point_set_counts(c, point_set, "density_")
        d_precision, d_recall = precision_recall(d_real, d_gen, d_n_real, d_n_gen)
        density_f1 = set_f1(d_real, d_gen, d_n_real, d_n_gen)
        out[point_set] = {
            "f1_curve": curve,
            "ratio_curve": ratio,
            "max_f1": best_f1,
            "cutoff_at_max": cutoff,
            "ratio_at_max": pick(ratio),
            "precision_at_max": pick(precision),
            "recall_at_max": pick(recall),
            "ap": average_precision(precision, recall),
            "max_recall": np.max(recall, -1),  # the end of the AP area (for all points: the lowest cut-off's recall)
            "density_f1": density_f1,
            "density_ratio": d_n_gen / np.maximum(d_n_real, EPS),
            "density_precision": d_precision,
            "density_recall": d_recall,
            "max_minus_density_f1": best_f1 - density_f1,
        }
    ceiling = f1(c["ceiling_tp"], c["ceiling_npred"], c["ceiling_ngt"])
    with np.errstate(divide="ignore", invalid="ignore"):
        out["overall"]["density_headline"] = out["overall"]["density_f1"] / ceiling
    out["overall"]["ceiling"] = ceiling
    return out


# ------------------------------------------------------------------------------------------------- corrected ceiling
def scan_period_s(frame_indices: Sequence[float], fps: float = CAMERA_FPS) -> float:
    """``ceiling_v1``'s mean scan period of a clip from its scans' rounded camera-frame indices (off by up to 4%)."""
    fi = np.asarray(frame_indices, np.float64)
    return float((fi[-1] - fi[0]) / (len(fi) - 1) / fps)


def travel_m(ego_mps: Sequence[float], t_from: int, t_to: int, period_s: float) -> float:
    """Distance driven between scans ``t_from`` and ``t_to`` (trapezoid rule on the per-scan speeds)."""
    v = np.asarray(ego_mps, np.float64)
    return float(sum(0.5 * (v[k] + v[k + 1]) * period_s for k in range(t_from, t_to)))


def _take(p: dict, mask: np.ndarray) -> dict:
    n = len(p["range_m"])
    return {k: (v[mask] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in p.items()}


def compensate(
    p: dict,
    d_m: float,
    v_from: float,
    v_to: float,
    a_from: float,
    a_to: float,
    *,
    geometry: bool = True,
    doppler: bool = True,
    sign: float = STATIC_SIGN,
) -> dict:
    """Points of an earlier scan as the later scan would report them, the sensor having moved ``d_m`` forward.

    ``geometry`` shifts the points by the ego translation (new range / azimuth / elevation / cell) and drops those that
    leave the grid or fall behind the sensor. ``doppler`` unfolds each radial velocity around the static-world value at
    the earlier ego speed (wrapped with ``a_from``), moves the ego-induced part to the later ego speed and new azimuth,
    and re-wraps it with ``a_to``.
    """
    sn = _sensor_noise()
    r = np.asarray(p["range_m"], np.float64)
    az = np.deg2rad(np.asarray(p["azimuth_deg"], np.float64))
    el = np.deg2rad(np.asarray(p["elevation_deg"], np.float64))
    n = len(r)
    if geometry:
        x, y, z = r * np.cos(el) * np.cos(az) - d_m, r * np.cos(el) * np.sin(az), r * np.sin(el)
        r2 = np.sqrt(x * x + y * y + z * z)
        az2 = np.arctan2(y, x)
        el2 = np.arcsin(np.divide(z, r2, out=np.zeros_like(z), where=r2 > 0))
        keep = (x > 0) & (r2 < sn.RANGE_BINS * sn.RANGE_CELL_M) & (np.abs(np.rad2deg(az2)) < sn.AZIMUTH_MAX_DEG)
    else:
        r2, az2, el2, keep = r, az, el, np.ones(n, bool)
    v = np.asarray(p["doppler_mps"], np.float64)
    if doppler:
        e_from = sign * v_from * np.cos(az)
        v_unfolded = e_from + sn.wrap(v - e_from, a_from)
        v = sn.wrap(v_unfolded - e_from + sign * v_to * np.cos(az2), a_to)
    out = _take(p, keep)
    out["range_m"], out["azimuth_deg"] = r2[keep], np.rad2deg(az2[keep])
    out["elevation_deg"], out["doppler_mps"] = np.rad2deg(el2[keep]), v[keep]
    out["row"] = np.minimum((r2[keep] / sn.RANGE_CELL_M).astype(np.int64), sn.RANGE_BINS - 1)
    out["col"] = np.clip(
        ((sn.AZIMUTH_MAX_DEG - np.rad2deg(az2[keep])) / sn.AZIMUTH_CELL_DEG).astype(np.int64), 0, sn.AZIMUTH_COLS - 1
    )
    return out


def static_mask(p: dict, ego_mps: float, ambiguity: float, sign: float = STATIC_SIGN) -> np.ndarray:
    """True for points whose radial velocity fits the static world at this ego speed (undefined Doppler: False)."""
    sn = _sensor_noise()
    expected = sign * ego_mps * np.cos(np.deg2rad(np.asarray(p["azimuth_deg"], np.float64)))
    res = sn.wrap(np.asarray(p["doppler_mps"], np.float64) - expected, ambiguity)
    with np.errstate(invalid="ignore"):
        return np.abs(res) <= STATIC_TOL_MPS


def compensate_static(
    p: dict,
    d_m: float,
    v_from: float,
    v_to: float,
    a_from: float,
    a_to: float,
    static: np.ndarray,
    sign: float = STATIC_SIGN,
) -> dict:
    """:func:`compensate` the ``static`` points only; every other point is kept as measured (static points first)."""
    static = np.asarray(static, bool)
    comp = compensate(_take(p, static), d_m, v_from, v_to, a_from, a_to, sign=sign)
    rest = _take(p, ~static)
    return {
        k: (np.concatenate([comp[k], rest[k]]) if isinstance(comp.get(k), np.ndarray) and k in rest else comp[k])
        for k in comp
    }


def ceiling_cloud_v1(
    previous: dict, ego_previous: float, ego_current: float, a_previous: float, a_current: float, distance_m: float
) -> dict:
    """``ceiling_v1``'s prediction for the current scan: the previous real scan, static points compensated.

    Static points are those of :func:`static_mask` at the previous scan's own ego speed and ambiguity.
    """
    static = static_mask(previous, ego_previous, a_previous)
    return compensate_static(previous, distance_m, ego_previous, ego_current, a_previous, a_current, static)


def match(pred: dict, gt: dict, ambiguity: float, metric: str = OFFICIAL_METRIC) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matched ``(gt, pred)`` indices with a gate of :data:`sensor_noise.PRIMARY_METRICS`.

    The default, :data:`OFFICIAL_METRIC` (``sn_snrrange_sd``, gate v2), and gate v1 (``sn_osnr_sd``) need
    ``gt["snr_db"]`` and the scan's ego speed ``gt["ego_mps"]``; optional ``gt["ego_vxy"]`` (the sensor's own velocity,
    :func:`gate_gt`) sets the Doppler half-width.
    """
    sn = _sensor_noise()
    if len(pred["range_m"]) == 0 or len(gt["range_m"]) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    gates = sn.PRIMARY_METRICS[metric]
    half = gates.per_gt(gt)
    cand = sn._candidates(pred, gt, float(half["range_m"].max()), float(half["azimuth_deg"].max()))
    return sn.sensor_match(pred, gt, ambiguity, gates, cand)


def match_counts(pred: dict, gt: dict, ambiguity: float, metric: str = OFFICIAL_METRIC) -> tuple[int, int, int]:
    """``(matched pairs, predicted points, real points)`` of one scan."""
    gi, _ = match(pred, gt, ambiguity, metric)
    return int(gi.size), len(pred["range_m"]), len(gt["range_m"])


# Which sensor motion the official gate's Doppler half-width reads under ceiling_v2 (a KPI definition switch, one
# setting for the model's side, the ceiling's side and RadarBench, which reads it too; a count file records it as
# DOPPLER_GATE_VELOCITY_FIELD). On by default since 2026-11-23 (KPI definition change, see below); opt out with this
# line set to False, ``sensor_velocity_gate=False`` or ``dit_headline_counts --no-sensor-velocity-gate``:
#   False  "ego_speed": the scan's ego speed as motion along the radar's boresight (every number published up to 2026-11-23);
#   True   "sensor":    the scan's fitted sensor velocity (vx, vy) at the radar's mount (ClipMotion.velocity: rig velocity,
#                       yaw rate x lever arm and the mount yaw), the motion ceiling_v2 already moves the previous scan by.
# Preliminary check: the same dumps of three trained models scored both ways,
# about 255 clips each, move Strict F1 / ceiling_v2 by +0.0000 to +0.0002 per model, arm-to-arm differences unchanged
# (the turning scans carry it: about 0.6 m/s of sideways sensor speed, up to 3 m/s).
SENSOR_VELOCITY_GATE = True
DOPPLER_GATE_VELOCITY_FIELD = "doppler_gate_velocity"
# The count file's record of which per-clip motion cache entry its ceiling_v2 and sensor-velocity gate used:
# ``{"id": <entry file stem>, "sha256": <hash of the entry's bytes>}``. ``dit_headline_kpi`` warns when arms compared
# on a clip recorded different entries.
MOTION_ENTRY_FIELD = "motion_entry"
DOPPLER_GATE_VELOCITY = {False: "ego_speed", True: "sensor"}


def sensor_velocity_gate_on(sensor_velocity_gate: bool | None = None) -> bool:
    """The explicit choice, else :data:`SENSOR_VELOCITY_GATE`."""
    return SENSOR_VELOCITY_GATE if sensor_velocity_gate is None else bool(sensor_velocity_gate)


def gate_velocity(motion: ClipMotion, t: int, sensor_velocity_gate: bool | None = None) -> np.ndarray | None:
    """Scan ``t``'s fitted sensor velocity for the gate when the sensor-velocity gate is on, else ``None``."""
    if not sensor_velocity_gate_on(sensor_velocity_gate):
        return None
    if t not in motion.velocity:
        raise ValueError(f"the sensor-velocity gate of scan {t} needs its motion")
    return np.asarray(motion.velocity[t], np.float64)


def gate_gt(real_t: dict, ego_mps: float, sensor_velocity: Sequence[float] | np.ndarray | None = None) -> dict:
    """The real scan as the official gate reads it: ``ego_mps`` (scalar, required) and, when given, the sensor's own
    velocity ``(vx, vy)`` in its frame as ``ego_vxy`` (the Doppler half-width then follows the actual sensor motion at
    its mount, :func:`sensor_noise.sigma_doppler_fit_vec`). Build both sides of a comparison with it, from the same
    :func:`gate_velocity`. When ``sensor_velocity`` is ``None`` (the gate off), any ``ego_vxy`` already on ``real_t``
    is dropped so a caller's opt-out cannot be overridden by a stale field on the input dict. A non-finite ego speed or
    sensor velocity is a ``ValueError``: a NaN tolerance would make every comparison against it false and silently
    drop the scan's matches instead of failing the score."""
    if not np.isfinite(float(ego_mps)):
        raise ValueError(f"the gate's ego speed must be finite, got {ego_mps!r}")
    gt = {**real_t, "ego_mps": float(ego_mps)}
    if sensor_velocity is not None:
        v = np.asarray(sensor_velocity, np.float64).reshape(-1)
        if v.size < 2:
            raise ValueError(f"sensor velocity needs (vx, vy), got {v.size} value(s)")
        if not np.isfinite(v[:2]).all():
            raise ValueError(f"the gate's sensor velocity (vx, vy) must be finite, got {v[:2].tolist()}")
        gt["ego_vxy"] = v[:2].copy()
    else:
        gt.pop("ego_vxy", None)
    return gt


def ceiling_counts_v1(
    real: Sequence[dict],
    ego_mps: Sequence[float],
    ambiguity: Sequence[float],
    period_s: float,
    scans: Sequence[int],
    metric: str = OFFICIAL_METRIC,
) -> dict[str, int]:
    """``ceiling_v1`` counts of a clip, summed over the scored ``scans`` (each scan ``t >= 1`` uses ``t - 1``).

    ``real[t]`` is the real point dict of scan ``t`` (with ``snr_db``; ``ego_mps`` is set here for the gate).
    """
    out = {"ceiling_tp": 0, "ceiling_npred": 0, "ceiling_ngt": 0}
    for t in scans:
        if t < 1:
            raise ValueError("the ceiling of scan t needs scan t - 1")
        gt = {**real[t], "ego_mps": float(ego_mps[t])}
        pred = ceiling_cloud_v1(
            real[t - 1],
            float(ego_mps[t - 1]),
            float(ego_mps[t]),
            float(ambiguity[t - 1]),
            float(ambiguity[t]),
            travel_m(ego_mps, t - 1, t, period_s),
        )
        tp, n_pred, n_gt = match_counts(pred, gt, float(ambiguity[t]), metric)
        out["ceiling_tp"] += tp
        out["ceiling_npred"] += n_pred
        out["ceiling_ngt"] += n_gt
    return out


# ---------------------------------------------------------------------------------------------- ceiling definitions
CEILING_V1 = "ceiling_v1"
CEILING_V2 = "ceiling_v2"
CEILING_DEFINITIONS = (CEILING_V1, CEILING_V2)
DEFAULT_CEILING = CEILING_V2
RADAR_PERIOD_S = 0.05  # the ARS 620 cycle: exactly 20 Hz
CONTROL_ELEVATION, CONTROL_SIN, CONTROL_COS = 0, 3, 4  # control raster channels: elevation, predicted Doppler phase
VELOCITY_FIT_TOLS_MPS = (2.0, 1.0, 0.4, 0.4)  # inlier band of the velocity fit, tightened per pass
MIN_MAP_CELLS = 20
MIN_VELOCITY_CONDITIONING = (
    0.05  # smallest / largest singular value of the velocity fit's design (cells spread over about +-5 deg)
)
HEADING_COARSE_DEG = (4.0, 0.1)  # search half-width, step
HEADING_FINE_DEG = (0.15, 0.01)
HEADING_MAX_CELLS = 20_000
HEADING_MIN_GAIN = 1e-3  # overlap gain over no heading change below which a step carries no heading information


def scan_intervals_s(
    n_scans: int,
    sensor_timestamp_us: Sequence[float | None] | None = None,
    scan_index: Sequence[int | None] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Time from scan ``k - 1`` to scan ``k`` for ``k = 1 .. n_scans - 1``, and where each value came from.

    ``sensor_time``: the two scans' sensor (PTP) timestamps. Else ``scan_index``: the radar cycle gap x 50 ms. Else
    ``nominal``: 50 ms. A non-increasing timestamp or cycle pair is not used.
    """
    dt, source = np.full(max(n_scans - 1, 0), RADAR_PERIOD_S), ["nominal"] * max(n_scans - 1, 0)
    for k in range(1, n_scans):
        ts = sensor_timestamp_us
        if ts is not None and ts[k] is not None and ts[k - 1] is not None and ts[k] > ts[k - 1]:
            dt[k - 1], source[k - 1] = (float(ts[k]) - float(ts[k - 1])) * 1e-6, "sensor_time"
        elif scan_index is not None and scan_index[k] is not None and scan_index[k - 1] is not None:
            gap = int(scan_index[k]) - int(scan_index[k - 1])
            if gap >= 1:
                dt[k - 1], source[k - 1] = gap * RADAR_PERIOD_S, "scan_index"
    return dt, source


def cell_azimuth_rad(col: np.ndarray) -> np.ndarray:
    """Azimuth of a grid column's centre (column 0 is the left edge, +60 deg)."""
    sn = _sensor_noise()
    return np.deg2rad(sn.AZIMUTH_MAX_DEG - (np.asarray(col, np.float64) + 0.5) * sn.AZIMUTH_CELL_DEG)


def static_value(azimuth_deg: Any, elevation_deg: Any, velocity: Sequence[float]) -> np.ndarray:
    """Radial velocity of a static world point at (azimuth, elevation) for sensor-frame velocity ``(vx, vy)``."""
    az, el = np.deg2rad(np.asarray(azimuth_deg, np.float64)), np.deg2rad(np.asarray(elevation_deg, np.float64))
    return -(velocity[0] * np.cos(az) + velocity[1] * np.sin(az)) * np.cos(el)


def fit_sensor_velocity(
    azimuth_rad: np.ndarray,
    phase_sin: np.ndarray,
    phase_cos: np.ndarray,
    ambiguity: float,
    ego_mps: float,
    elevation_rad: np.ndarray | None = None,
) -> np.ndarray | None:
    """Sensor-frame ``(vx, vy)`` of one scan from its map control cells, or None with too few consistent cells.

    Each map cell carries the predicted static-world Doppler as a phase wrapped with the scan's ambiguity. The fit
    unfolds it around the forward-only model ``-ego cos(az) cos(el)`` and solves
    ``v = -(vx cos az + vy sin az) cos el`` (the model of :func:`static_value`; ``elevation_rad`` of the cells, 0 when
    not given) by least squares, starting from ``(ego, 0)`` and tightening the inlier band (mover cells drawn with their
    own velocity drop out).
    """
    sn = _sensor_noise()
    phase_sin, phase_cos = np.asarray(phase_sin, np.float64), np.asarray(phase_cos, np.float64)
    ok = np.hypot(phase_sin, phase_cos) > 1e-3
    if ok.sum() < MIN_MAP_CELLS:
        return None
    az = np.asarray(azimuth_rad, np.float64)[ok]
    cos_el = np.ones_like(az) if elevation_rad is None else np.cos(np.asarray(elevation_rad, np.float64)[ok])
    doppler = np.arctan2(phase_sin[ok], phase_cos[ok]) / np.pi * (ambiguity / 2)
    prior = -ego_mps * np.cos(az) * cos_el
    unfolded = prior + sn.wrap(doppler - prior, ambiguity)
    design = -np.c_[np.cos(az), np.sin(az)] * cos_el[:, None]
    solution = np.array([ego_mps, 0.0])
    for tol in VELOCITY_FIT_TOLS_MPS:
        inlier = np.abs(unfolded - design @ solution) < tol
        if inlier.sum() < MIN_MAP_CELLS:
            return None
        singular = np.linalg.svd(design[inlier], compute_uv=False)
        if singular[-1] < MIN_VELOCITY_CONDITIONING * singular[0]:
            return None  # the cells span too narrow a fan of azimuths: the lateral speed is not observable
        solution = np.linalg.lstsq(design[inlier], unfolded[inlier], rcond=None)[0]
    return solution


def rotation(psi: float) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s], [s, c]])


def to_later_frame(xy: np.ndarray, heading_change: float, displacement: np.ndarray) -> np.ndarray:
    """Points in the earlier sensor frame -> the later one, whose origin sits at ``displacement`` (earlier frame) with
    heading ``heading_change`` (rad, counter-clockwise = towards +azimuth): ``R(psi)^T (q - d)``."""
    return (np.asarray(xy, np.float64) - np.asarray(displacement, np.float64)) @ rotation(heading_change)


def step_displacement(v_from: Sequence[float], v_to: Sequence[float], heading_change: float, dt: float) -> np.ndarray:
    """Sensor displacement over one step in the earlier frame: trapezoid of the two sensor-frame velocities."""
    return 0.5 * (np.asarray(v_from, np.float64) + rotation(heading_change) @ np.asarray(v_to, np.float64)) * dt


def register_heading(
    cells_from: np.ndarray, cells_to: np.ndarray, v_from: Sequence[float], v_to: Sequence[float], dt: float
) -> tuple[float, float, bool]:
    """Heading change from one scan to the next by overlapping their map rasters: ``(psi, overlap gain, informative)``.

    ``cells_*`` are the occupied map cells ``(row, col)``. The earlier cells, moved by a candidate heading change (and
    the matching translation), overlap the later raster best at the true change: a coarse search (0.1 deg over +-4 deg),
    a fine one (0.01 deg) and a parabolic peak. A step with no gain over zero is not informative (straight driving or
    no map) and returns zero.
    """
    sn = _sensor_noise()
    cells_from, cells_to = np.asarray(cells_from, np.int64), np.asarray(cells_to, np.int64)
    if len(cells_from) < MIN_MAP_CELLS or len(cells_to) < MIN_MAP_CELLS:
        return 0.0, 0.0, False
    if len(cells_from) > HEADING_MAX_CELLS:
        cells_from = cells_from[np.linspace(0, len(cells_from) - 1, HEADING_MAX_CELLS).astype(np.int64)]
    r = (cells_from[:, 0] + 0.5) * sn.RANGE_CELL_M
    az = cell_azimuth_rad(cells_from[:, 1])
    source = np.c_[r * np.cos(az), r * np.sin(az)]
    grid = np.zeros((sn.RANGE_BINS, sn.AZIMUTH_COLS), bool)
    grid[cells_to[:, 0], cells_to[:, 1]] = True

    def overlap(psi: float) -> float:
        q = to_later_frame(source, psi, step_displacement(v_from, v_to, psi, dt))
        row = np.floor(np.hypot(q[:, 0], q[:, 1]) / sn.RANGE_CELL_M).astype(np.int64)
        col = np.floor((sn.AZIMUTH_MAX_DEG - np.rad2deg(np.arctan2(q[:, 1], q[:, 0]))) / sn.AZIMUTH_CELL_DEG)
        col = col.astype(np.int64)
        ok = (q[:, 0] > 0) & (row < sn.RANGE_BINS) & (col >= 0) & (col < sn.AZIMUTH_COLS)
        return float(grid[row[ok], col[ok]].sum()) / max(int(ok.sum()), 1)

    def search(center: float, half_deg: float, step_deg: float) -> tuple[np.ndarray, np.ndarray]:
        psis = center + np.deg2rad(np.arange(-half_deg, half_deg + step_deg / 2, step_deg))
        return psis, np.array([overlap(p) for p in psis])

    psis, scores = search(0.0, *HEADING_COARSE_DEG)
    psis, scores = search(float(psis[scores.argmax()]), *HEADING_FINE_DEG)
    k = int(scores.argmax())
    psi = float(psis[k])
    if 0 < k < len(scores) - 1:
        den = scores[k - 1] - 2 * scores[k] + scores[k + 1]
        if den < 0:
            psi += float(0.5 * (scores[k - 1] - scores[k + 1]) / den * (psis[1] - psis[0]))
    gain = float(scores.max() - overlap(0.0))
    return (psi, gain, True) if gain >= HEADING_MIN_GAIN else (0.0, gain, False)


@dataclass
class ClipMotion:
    """The radar's planar motion over scans ``first .. last`` of a clip.

    Per scan ``k``: sensor-frame velocity ``velocity[k]`` (m/s), heading ``heading[k]`` (rad) and position
    ``position[k]`` (m), both in the sensor frame of scan ``first``. ``velocity_fallback`` lists the scans whose
    velocity could not be fitted (``(ego, 0)`` used), ``heading_flat`` the steps with no heading information (zero
    used), ``interval_source`` how each step's time was obtained (:func:`scan_intervals_s`).
    """

    first: int
    velocity: dict[int, np.ndarray]
    heading: dict[int, float]
    position: dict[int, np.ndarray]
    velocity_fallback: list[int]
    heading_flat: list[int]
    interval_source: dict[int, str]

    def relative(self, t_from: int, t_to: int) -> tuple[float, np.ndarray]:
        """``(heading change, displacement in scan t_from's frame)`` of scan ``t_to``'s sensor."""
        psi = self.heading[t_to] - self.heading[t_from]
        d = rotation(self.heading[t_from]).T @ (self.position[t_to] - self.position[t_from])
        return psi, d


def clip_motion(
    control_index: np.ndarray,
    control_values: np.ndarray,
    ambiguity: Sequence[float],
    ego_mps: Sequence[float],
    first: int,
    last: int,
    intervals_s: Sequence[float],
    interval_source: Sequence[str] | None = None,
) -> ClipMotion:
    """Planar motion of scans ``first .. last`` (inclusive) from a clip's map control raster.

    ``control_index`` ``(N, 3)`` = (scan, row, col) of the occupied control cells and ``control_values`` ``(N, >= 5)``
    their channels (``CONTROL_SIN`` / ``CONTROL_COS`` = predicted static-world Doppler phase); ``intervals_s[k - 1]``
    = time from scan ``k - 1`` to ``k`` (:func:`scan_intervals_s`).
    """
    control_index = np.asarray(control_index, np.int64).reshape(-1, 3)
    control_values = np.asarray(control_values, np.float64)
    if control_values.shape[0] != control_index.shape[0]:
        raise ValueError("control_index and control_values must have one row per occupied control cell")
    cells, velocity, fallback = {}, {}, []
    for k in range(first, last + 1):
        m = control_index[:, 0] == k
        cells[k] = control_index[m, 1:]
        fit = None
        if m.any():
            fit = fit_sensor_velocity(
                cell_azimuth_rad(cells[k][:, 1]),
                control_values[m, CONTROL_SIN],
                control_values[m, CONTROL_COS],
                float(ambiguity[k]),
                float(ego_mps[k]),
                np.deg2rad(_sensor_noise().denorm(control_values[m, CONTROL_ELEVATION], "elevation")),
            )
        if fit is None:
            fallback.append(k)
            fit = np.array([float(ego_mps[k]), 0.0])
        velocity[k] = fit
    heading, position, flat, sources = {first: 0.0}, {first: np.zeros(2)}, [], {}
    for k in range(first + 1, last + 1):
        dt = float(intervals_s[k - 1])
        sources[k] = interval_source[k - 1] if interval_source is not None else "given"
        dpsi, _, informative = register_heading(cells[k - 1], cells[k], velocity[k - 1], velocity[k], dt)
        if not informative:
            flat.append(k)
        position[k] = position[k - 1] + rotation(heading[k - 1]) @ step_displacement(
            velocity[k - 1], velocity[k], dpsi, dt
        )
        heading[k] = heading[k - 1] + dpsi
    return ClipMotion(first, velocity, heading, position, fallback, flat, sources)


def static_mask_v2(p: dict, velocity: Sequence[float], ambiguity: float) -> np.ndarray:
    """True for points whose radial velocity fits the static world for sensor velocity ``(vx, vy)``."""
    sn = _sensor_noise()
    expected = static_value(p["azimuth_deg"], p["elevation_deg"], velocity)
    res = sn.wrap(np.asarray(p["doppler_mps"], np.float64) - expected, ambiguity)
    with np.errstate(invalid="ignore"):
        return np.abs(res) <= STATIC_TOL_MPS


def rewrap_doppler(doppler: Any, expected_from: Any, a_from: float, a_to: float) -> np.ndarray:
    """A wrapped radial velocity re-expressed in another ambiguity window.

    The value is unfolded to the alias (modulo ``a_from``) nearest ``expected_from`` (the static-world value of the
    scan it was measured in) and wrapped with ``a_to``. It is the same physical velocity as long as it lies within
    ``+-a_from / 2`` of ``expected_from``.
    """
    sn = _sensor_noise()
    unfolded = expected_from + sn.wrap(np.asarray(doppler, np.float64) - expected_from, a_from)
    return sn.wrap(unfolded, a_to)


def compensate_rigid(
    p: dict,
    heading_change: float,
    displacement: Sequence[float],
    v_from: Sequence[float],
    v_to: Sequence[float],
    a_from: float,
    a_to: float,
) -> dict:
    """Static points of an earlier scan as the later scan would report them (planar rigid motion, height kept).

    Position: through the heading change and displacement (points leaving the grid or falling behind are dropped).
    Doppler: unfolded around the earlier static-world value, moved to the later one at the new line of sight, and
    wrapped with ``a_to``.
    """
    sn = _sensor_noise()
    r = np.asarray(p["range_m"], np.float64)
    az = np.deg2rad(np.asarray(p["azimuth_deg"], np.float64))
    el = np.deg2rad(np.asarray(p["elevation_deg"], np.float64))
    q = to_later_frame(np.c_[r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az)], heading_change, displacement)
    x, y, z = q[:, 0], q[:, 1], r * np.sin(el)
    r2 = np.sqrt(x * x + y * y + z * z)
    az2 = np.arctan2(y, x)
    el2 = np.arcsin(np.divide(z, r2, out=np.zeros_like(z), where=r2 > 0))
    keep = (x > 0) & (r2 < sn.RANGE_BINS * sn.RANGE_CELL_M) & (np.abs(np.rad2deg(az2)) < sn.AZIMUTH_MAX_DEG)
    e_from = static_value(np.rad2deg(az), np.rad2deg(el), v_from)
    e_to = static_value(np.rad2deg(az2), np.rad2deg(el2), v_to)
    v = sn.wrap(sn.wrap(np.asarray(p["doppler_mps"], np.float64) - e_from, a_from) + e_to, a_to)
    out = _take(p, keep)
    out["range_m"], out["azimuth_deg"] = r2[keep], np.rad2deg(az2[keep])
    out["elevation_deg"], out["doppler_mps"] = np.rad2deg(el2[keep]), v[keep]
    out["row"] = np.minimum((r2[keep] / sn.RANGE_CELL_M).astype(np.int64), sn.RANGE_BINS - 1)
    out["col"] = np.clip(
        ((sn.AZIMUTH_MAX_DEG - np.rad2deg(az2[keep])) / sn.AZIMUTH_CELL_DEG).astype(np.int64), 0, sn.AZIMUTH_COLS - 1
    )
    return out


def ceiling_cloud_v2(
    previous: dict,
    motion: ClipMotion,
    t_from: int,
    t_to: int,
    a_from: float,
    a_to: float,
) -> dict:
    """``ceiling_v2``'s prediction for scan ``t_to``: scan ``t_from``'s static points through the planar motion, the
    other points at their measured position with their Doppler re-wrapped into ``a_to`` (static points first).

    The movers' Doppler is unfolded to the alias nearest the static-world value before re-wrapping.
    """
    v_from, v_to = motion.velocity[t_from], motion.velocity[t_to]
    static = static_mask_v2(previous, v_from, a_from)
    psi, d = motion.relative(t_from, t_to)
    moved = compensate_rigid(_take(previous, static), psi, d, v_from, v_to, a_from, a_to)
    rest = _take(previous, ~static)
    center = static_value(rest["azimuth_deg"], rest["elevation_deg"], v_from)
    rest["doppler_mps"] = rewrap_doppler(rest["doppler_mps"], center, a_from, a_to)
    return {
        k: (np.concatenate([moved[k], rest[k]]) if isinstance(moved.get(k), np.ndarray) and k in rest else moved[k])
        for k in moved
    }


def ceiling_counts_v2(
    real: Sequence[dict],
    ego_mps: Sequence[float],
    ambiguity: Sequence[float],
    motion: ClipMotion,
    scans: Sequence[int],
    metric: str = OFFICIAL_METRIC,
    sensor_velocity_gate: bool | None = None,
) -> dict[str, int]:
    """``ceiling_v2`` counts of a clip, summed over the scored ``scans`` (each scan ``t`` uses ``t - 1``).

    ``motion`` (:func:`clip_motion`) must cover ``min(scans) - 1 .. max(scans)``; ``ego_mps`` is the gate's ego speed.
    ``sensor_velocity_gate`` (default :data:`SENSOR_VELOCITY_GATE`): the gate's Doppler half-width uses scan ``t``'s
    fitted sensor velocity ``motion.velocity[t]`` instead of ``ego_mps`` along the boresight. Score the model's side
    with the same choice: ``gate_gt(real[t], ego_mps[t], gate_velocity(motion, t, sensor_velocity_gate))``.
    """
    out = {"ceiling_tp": 0, "ceiling_npred": 0, "ceiling_ngt": 0}
    for t in scans:
        if t < 1 or t - 1 not in motion.velocity or t not in motion.velocity:
            raise ValueError(f"the ceiling of scan {t} needs scan {t - 1} and the motion of both")
        gt = gate_gt(real[t], ego_mps[t], gate_velocity(motion, t, sensor_velocity_gate))
        pred = ceiling_cloud_v2(real[t - 1], motion, t - 1, t, float(ambiguity[t - 1]), float(ambiguity[t]))
        tp, n_pred, n_gt = match_counts(pred, gt, float(ambiguity[t]), metric)
        out["ceiling_tp"] += tp
        out["ceiling_npred"] += n_pred
        out["ceiling_ngt"] += n_gt
    return out


# ----------------------------------------------------------------------------------------------- persistent points
# Optional secondary read (research/RSS-AND-NOISE-ROBUST-KPI.md §3): the radar itself does not repeat about 40% of its
# points from one scan to the next. A real point is *persistent* when the next real scan sees it again: the scan pushed
# forward with ceiling_v2's motion model has a one-to-one gated match in the next scan. Persistence uses the NEXT scan,
# never the previous one, so the ceiling (which predicts scan t from t - 1) is not scored on a set it defined itself.
# Generated points matched to a non-persistent real point are "don't care": neither true nor false positives.
PERSISTENT_FIELDS = ("pers_scans", "pers_ngt", "pers_ngt_p", "pers_npred", "pers_tp_p", "pers_tp_np")


def persistent_mask(
    real_t: dict,
    real_next: dict,
    motion: ClipMotion,
    t: int,
    a_t: float,
    a_next: float,
    ego_mps_next: float,
    metric: str = OFFICIAL_METRIC,
    sensor_velocity_gate: bool | None = None,
) -> np.ndarray:
    """Boolean mask over ``real_t``'s points: True where scan ``t + 1`` sees the point again.

    ``real_t`` moved to ``t + 1`` by :func:`ceiling_cloud_v2` (the ceiling's motion model) and matched one-to-one to
    ``real_next`` with ``metric``. Points that leave the field of view are not persistent. ``sensor_velocity_gate``:
    as :func:`ceiling_counts_v2` (the gate reads scan ``t + 1``'s fitted sensor velocity).
    """
    n = len(real_t["range_m"])
    if t not in motion.velocity or t + 1 not in motion.velocity:
        raise ValueError(f"persistence of scan {t} needs the motion of scans {t} and {t + 1}")
    tagged = {**real_t, "_source_index": np.arange(n)}
    forward = ceiling_cloud_v2(tagged, motion, t, t + 1, a_t, a_next)
    gt_next = gate_gt(real_next, ego_mps_next, gate_velocity(motion, t + 1, sensor_velocity_gate))
    _, matched = match(forward, gt_next, a_next, metric)
    mask = np.zeros(n, bool)
    mask[forward["_source_index"][matched]] = True
    return mask


def persistent_match_counts(
    pred: dict, gt: dict, persistent: np.ndarray, ambiguity: float, metric: str = OFFICIAL_METRIC
) -> dict[str, int]:
    """One scan's persistent-point counters: the headline's one-to-one match of ``pred`` to ALL of ``gt``, split by
    whether the matched real point is persistent. ``gt`` must carry ``ego_mps`` for the official gate."""
    gi, _ = match(pred, gt, ambiguity, metric)
    persistent = np.asarray(persistent, bool)
    if persistent.shape != (len(gt["range_m"]),):
        raise ValueError(f"persistent mask has shape {persistent.shape}, the real scan {len(gt['range_m'])} points")
    return {
        "pers_ngt": len(gt["range_m"]),
        "pers_ngt_p": int(persistent.sum()),
        "pers_npred": len(pred["range_m"]),
        "pers_tp_p": int(persistent[gi].sum()),
        "pers_tp_np": int((~persistent[gi]).sum()),
    }


def persistent_counts_v2(
    real: Sequence[dict],
    generated: Sequence[dict],
    ego_mps: Sequence[float],
    ambiguity: Sequence[float],
    motion: ClipMotion,
    scans: Sequence[int],
    metric: str = OFFICIAL_METRIC,
    sensor_velocity_gate: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Persistent-point counters of a clip for the model (``"dit"``) and ``ceiling_v2`` (``"ceiling"``).

    Summed over the scored ``scans`` that have a next real scan (a clip's last scan may not; it is left out of these
    counters only, the headline still counts it). Each side's dict has :data:`PERSISTENT_FIELDS`.
    ``sensor_velocity_gate``: as :func:`ceiling_counts_v2`, for both sides and the persistence match.
    """
    out = {side: dict.fromkeys(PERSISTENT_FIELDS, 0) for side in ("dit", "ceiling")}
    for t in scans:
        if t + 1 >= len(real):
            continue
        gt = gate_gt(real[t], ego_mps[t], gate_velocity(motion, t, sensor_velocity_gate))
        mask = persistent_mask(real[t], real[t + 1], motion, t, float(ambiguity[t]), float(ambiguity[t + 1]),
                               float(ego_mps[t + 1]), metric, sensor_velocity_gate)  # fmt: skip
        ceiling = ceiling_cloud_v2(real[t - 1], motion, t - 1, t, float(ambiguity[t - 1]), float(ambiguity[t]))
        for side, pred in (("dit", generated[t]), ("ceiling", ceiling)):
            out[side]["pers_scans"] += 1
            for name, value in persistent_match_counts(pred, gt, mask, float(ambiguity[t]), metric).items():
                out[side][name] += value
    return out


def persistent_scores(n_real_p: Any, n_pred: Any, tp_p: Any, tp_np: Any) -> dict[str, Any]:
    """Recall on persistent real points, "don't care" precision and their F1 (arrays broadcast).

    precision_dc = matched persistent / (generated - matched non-persistent): a generated point that lands on a real
    point the radar itself does not repeat is neither rewarded nor punished.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.asarray(tp_p, np.float64) / np.maximum(n_real_p, EPS)
        precision = np.asarray(tp_p, np.float64) / np.maximum(np.asarray(n_pred, np.float64) - tp_np, EPS)
        f1_dc = np.where(recall + precision > 0, 2 * recall * precision / np.maximum(recall + precision, EPS), 0.0)
    return {"recall": recall, "precision_dc": precision, "f1_dc": f1_dc}

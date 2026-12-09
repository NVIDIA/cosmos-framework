# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Single-pass rectified dual-F Sampson error scoring and NumPy Hartley 8-point RANSAC."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from cosmos_framework.data.generator.conditioning.camera_rays import unproject_calibration


@dataclass(frozen=True)
class IdealPinholeTarget:
    """Shared virtual pinhole canvas used to rectify all lens models before scoring."""

    fov_x_deg: float = 120.0
    width: int = 960
    height: int = 540

    def __post_init__(self) -> None:
        if not (0.0 < self.fov_x_deg < 180.0):
            raise ValueError(f"rectified fov_x_deg must lie in (0, 180), got {self.fov_x_deg}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"rectified width/height must be positive, got ({self.width}, {self.height})")

    @property
    def fx(self) -> float:
        return self.width / (2.0 * math.tan(math.radians(self.fov_x_deg) * 0.5))

    @property
    def fy(self) -> float:
        return self.fx

    @property
    def fov_y_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.height / (2.0 * self.fy)))

    @property
    def cx(self) -> float:
        return self.width * 0.5

    @property
    def cy(self) -> float:
        return self.height * 0.5

    @property
    def intrinsic_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "fov_x_deg": float(self.fov_x_deg),
            "fov_y_deg": float(self.fov_y_deg),
            "fx": float(self.fx),
            "fy": float(self.fy),
            "fx_px": float(self.fx),
            "fy_px": float(self.fy),
            "cx_px": float(self.cx),
            "cy_px": float(self.cy),
        }


@dataclass(frozen=True)
class FrameMatchSlice:
    """Single-frame correspondence slice in observed pixel coordinates."""

    frame_index: int
    kp0: np.ndarray  # [N, 2]
    kp1: np.ndarray  # [N, 2]
    pre_dropped_nonfinite_matches: int = 0
    pts_sec_0: float | None = None
    pts_sec_1: float | None = None
    frame_id: str | None = None
    confidence: np.ndarray | None = None  # [N]


@dataclass(frozen=True)
class RectifiedPairCorrespondences:
    """Pooled and per-frame rectified correspondences shared identically by F_req and F_fit."""

    rect0: np.ndarray  # [M, 2]
    rect1: np.ndarray  # [M, 2]
    frame_indices_per_match: np.ndarray  # [M] int64
    evaluated_frame_indices: tuple[int, ...]
    raw_matches: int
    dropped_nonfinite_matches: int
    dropped_out_of_domain_matches: int
    dropped_grazing_matches: int
    unique_indices: np.ndarray  # [U] sorted indices into rect0/rect1
    per_frame_counts: tuple[dict[str, int], ...] = field(default_factory=tuple)
    finite_slices: tuple[FrameMatchSlice, ...] = field(default_factory=tuple)

    @property
    def eligible_matches(self) -> int:
        return int(len(self.rect0))

    @property
    def unique_matches(self) -> int:
        return int(len(self.unique_indices))


@dataclass(frozen=True)
class FundamentalFitResult:
    """Outcome of fitting F_fit on rectified correspondences via NumPy Hartley 8-point RANSAC."""

    status: str  # "ok" or unscorable reason code
    fundamental: np.ndarray | None = None
    ransac_iterations: int = 0
    num_rank_deficient_draws: int = 0
    winning_hypothesis_unique_inliers: int = 0
    inlier_matches: int = 0
    inlier_ratio: float | None = None
    inlier_mean_px: float | None = None
    unique_inlier_matches: int = 0
    unique_inlier_ratio: float | None = None
    design_sigma8_over_sigma1: float | None = None


def normalize_fundamental_matrix(F: Any) -> np.ndarray | None:
    """Scale-normalize a 3x3 matrix to unit Frobenius norm without overflow/underflow."""
    try:
        arr = np.asarray(F, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (3, 3) or not np.isfinite(arr).all():
        return None
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs) or max_abs == 0.0:
        return None
    scaled = arr / max_abs
    norm = float(np.linalg.norm(scaled))
    if not math.isfinite(norm) or norm == 0.0:
        return None
    out = scaled / norm
    if not np.isfinite(out).all():
        return None
    return out


def _skew_symmetric(vec: np.ndarray) -> np.ndarray:
    tx, ty, tz = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array(
        [
            [0.0, -tz, ty],
            [tz, 0.0, -tx],
            [-ty, tx, 0.0],
        ],
        dtype=np.float64,
    )


def fundamental_from_calibration(
    K0: np.ndarray,
    K1: np.ndarray,
    T_0_from_1: np.ndarray,
    *,
    min_baseline_m: float = 1e-4,
) -> tuple[np.ndarray | None, float, str | None]:
    """Build normalized ``F_req`` satisfying ``u1^T @ F_req @ u0 = 0`` from calibrated pose."""
    if min_baseline_m <= 0.0:
        raise ValueError(f"min_baseline_m must be positive, got {min_baseline_m}")
    r01 = np.asarray(T_0_from_1[:3, :3], dtype=np.float64)
    t01 = np.asarray(T_0_from_1[:3, 3], dtype=np.float64)
    baseline_m = float(np.linalg.norm(t01))
    if not math.isfinite(baseline_m) or baseline_m < min_baseline_m:
        return None, baseline_m, "near_zero_baseline"

    essential = r01.T @ _skew_symmetric(t01)
    k0_inv = np.linalg.inv(np.asarray(K0, dtype=np.float64))
    k1_inv = np.linalg.inv(np.asarray(K1, dtype=np.float64))
    f_raw = k1_inv.T @ essential @ k0_inv
    f_hat = normalize_fundamental_matrix(f_raw)
    if f_hat is None:
        return None, baseline_m, "degenerate_epipolar_geometry"
    return f_hat, baseline_m, None


def _unproject_with_row_fallback(
    points_cal: np.ndarray, calibration: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject calibration coordinates to 3D unit rays, isolating per-row solver failures."""
    n = len(points_cal)
    if n == 0:
        return np.empty((0, 3), dtype=np.float64), np.zeros(0, dtype=bool)
    pts_t = torch.from_numpy(np.ascontiguousarray(points_cal, dtype=np.float64))
    try:
        rays = unproject_calibration(pts_t, calibration).numpy()
        valid = np.isfinite(rays).all(axis=1)
        return rays, valid
    except ValueError:
        rays = np.zeros((n, 3), dtype=np.float64)
        valid = np.zeros(n, dtype=bool)
        for idx in range(n):
            try:
                ray_i = unproject_calibration(pts_t[idx : idx + 1], calibration).numpy()[0]
            except ValueError:
                continue
            if np.isfinite(ray_i).all():
                rays[idx] = ray_i
                valid[idx] = True
        return rays, valid


def _deduplicate_correspondences(rect0: np.ndarray, rect1: np.ndarray, *, tol_px: float = 1e-3) -> np.ndarray:
    """Greedy input-order deduplication under ``max(||d0||_2, ||d1||_2) <= tol_px``.

    Uses a 2D spatial hash over ``rect0`` with 9-neighbor cell lookup so boundary-straddling
    pairs (e.g. ``0.00002 px`` apart across an integer bin edge) are always merged accurately
    in expected ``O(N)`` time.
    """
    n = len(rect0)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if tol_px <= 0.0:
        return np.arange(n, dtype=np.int64)

    tol_sq = tol_px * tol_px
    inv_tol = 1.0 / tol_px
    cells_x = np.floor(rect0[:, 0] * inv_tol).astype(np.int64)
    cells_y = np.floor(rect0[:, 1] * inv_tol).astype(np.int64)

    buckets: dict[tuple[int, int], list[int]] = {}
    accepted: list[int] = []

    for idx in range(n):
        cx = int(cells_x[idx])
        cy = int(cells_y[idx])
        x0, y0 = float(rect0[idx, 0]), float(rect0[idx, 1])
        x1, y1 = float(rect1[idx, 0]), float(rect1[idx, 1])
        is_dup = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cand_list = buckets.get((cx + dx, cy + dy))
                if not cand_list:
                    continue
                for rep_idx in cand_list:
                    d0_sq = (x0 - float(rect0[rep_idx, 0])) ** 2 + (y0 - float(rect0[rep_idx, 1])) ** 2
                    if d0_sq <= tol_sq:
                        d1_sq = (x1 - float(rect1[rep_idx, 0])) ** 2 + (y1 - float(rect1[rep_idx, 1])) ** 2
                        if d1_sq <= tol_sq:
                            is_dup = True
                            break
                if is_dup:
                    break
            if is_dup:
                break
        if not is_dup:
            accepted.append(idx)
            buckets.setdefault((cx, cy), []).append(idx)

    return np.asarray(accepted, dtype=np.int64)


def rectify_pair_correspondences(
    slices: Sequence[FrameMatchSlice],
    *,
    calibration_0: Mapping[str, Any],
    calibration_1: Mapping[str, Any],
    output_from_calibration_0: np.ndarray,
    output_from_calibration_1: np.ndarray,
    target: IdealPinholeTarget,
    min_ray_z: float = 0.1,
) -> RectifiedPairCorrespondences:
    """Single-pass rectification of observed correspondences into the shared ideal pinhole canvas."""
    if not (0.0 < min_ray_z < 1.0):
        raise ValueError(f"min_ray_z must lie in (0, 1), got {min_ray_z}")

    inv_aff_0 = np.linalg.inv(output_from_calibration_0)
    inv_aff_1 = np.linalg.inv(output_from_calibration_1)
    fx, fy, cx, cy = target.fx, target.fy, target.cx, target.cy

    rect0_parts: list[np.ndarray] = []
    rect1_parts: list[np.ndarray] = []
    frame_idx_parts: list[np.ndarray] = []
    finite_slices: list[FrameMatchSlice] = []
    per_frame_counts: list[dict[str, int]] = []
    eval_frames: list[int] = []

    raw_total = 0
    dropped_nonfinite_total = 0
    dropped_domain_total = 0
    dropped_grazing_total = 0

    for sl in slices:
        f_idx = int(sl.frame_index)
        eval_frames.append(f_idx)
        kp0_arr = (
            np.asarray(sl.kp0, dtype=np.float64).reshape(-1, 2) if len(sl.kp0) else np.empty((0, 2), dtype=np.float64)
        )
        kp1_arr = (
            np.asarray(sl.kp1, dtype=np.float64).reshape(-1, 2) if len(sl.kp1) else np.empty((0, 2), dtype=np.float64)
        )
        if kp0_arr.shape != kp1_arr.shape:
            raise ValueError(f"Mismatched kp0/kp1 shapes at frame {f_idx}: {kp0_arr.shape} vs {kp1_arr.shape}")

        conf_arr: np.ndarray | None = None
        if sl.confidence is not None:
            conf_arr = np.asarray(sl.confidence, dtype=np.float64).reshape(-1)
            if len(conf_arr) != len(kp0_arr):
                raise ValueError(f"Mismatched confidence length at frame {f_idx}: {len(conf_arr)} vs {len(kp0_arr)}")

        n_ser = len(kp0_arr)
        finite_mask = np.isfinite(kp0_arr).all(axis=1) & np.isfinite(kp1_arr).all(axis=1)
        n_fin = int(np.sum(finite_mask))
        newly_dropped = n_ser - n_fin
        frame_dropped_nonfinite = int(sl.pre_dropped_nonfinite_matches) + newly_dropped
        frame_raw = n_fin + frame_dropped_nonfinite
        dropped_nonfinite_total += frame_dropped_nonfinite
        raw_total += frame_raw

        kp0_fin = kp0_arr[finite_mask]
        kp1_fin = kp1_arr[finite_mask]
        conf_fin = conf_arr[finite_mask] if conf_arr is not None else None
        finite_slices.append(
            FrameMatchSlice(
                frame_index=f_idx,
                kp0=kp0_fin,
                kp1=kp1_fin,
                pre_dropped_nonfinite_matches=frame_dropped_nonfinite,
                pts_sec_0=sl.pts_sec_0,
                pts_sec_1=sl.pts_sec_1,
                frame_id=sl.frame_id,
                confidence=conf_fin,
            )
        )
        if n_fin == 0:
            per_frame_counts.append(
                {
                    "frame_index": f_idx,
                    "raw_matches": frame_raw,
                    "dropped_nonfinite_matches": frame_dropped_nonfinite,
                    "dropped_out_of_domain_matches": 0,
                    "dropped_grazing_matches": 0,
                    "eligible_matches": 0,
                }
            )
            continue

        ones = np.ones((n_fin, 1), dtype=np.float64)
        cal0 = (np.hstack([kp0_fin, ones]) @ inv_aff_0.T)[:, :2]
        cal1 = (np.hstack([kp1_fin, ones]) @ inv_aff_1.T)[:, :2]
        rays0, ok0 = _unproject_with_row_fallback(cal0, calibration_0)
        rays1, ok1 = _unproject_with_row_fallback(cal1, calibration_1)

        in_domain = ok0 & ok1
        n_domain = int(np.sum(in_domain))
        frame_dropped_domain = n_fin - n_domain
        dropped_domain_total += frame_dropped_domain

        keep = in_domain & (rays0[:, 2] > min_ray_z) & (rays1[:, 2] > min_ray_z)
        n_keep = int(np.sum(keep))
        frame_dropped_grazing = n_domain - n_keep
        dropped_grazing_total += frame_dropped_grazing

        per_frame_counts.append(
            {
                "frame_index": f_idx,
                "raw_matches": frame_raw,
                "dropped_nonfinite_matches": frame_dropped_nonfinite,
                "dropped_out_of_domain_matches": frame_dropped_domain,
                "dropped_grazing_matches": frame_dropped_grazing,
                "eligible_matches": n_keep,
            }
        )
        if n_keep == 0:
            continue

        r0 = rays0[keep]
        r1 = rays1[keep]
        u0 = np.column_stack([fx * (r0[:, 0] / r0[:, 2]) + cx, fy * (r0[:, 1] / r0[:, 2]) + cy])
        u1 = np.column_stack([fx * (r1[:, 0] / r1[:, 2]) + cx, fy * (r1[:, 1] / r1[:, 2]) + cy])
        rect0_parts.append(u0)
        rect1_parts.append(u1)
        frame_idx_parts.append(np.full(n_keep, f_idx, dtype=np.int64))

    if rect0_parts:
        rect0_all = np.vstack(rect0_parts)
        rect1_all = np.vstack(rect1_parts)
        frame_ids_all = np.concatenate(frame_idx_parts)
    else:
        rect0_all = np.empty((0, 2), dtype=np.float64)
        rect1_all = np.empty((0, 2), dtype=np.float64)
        frame_ids_all = np.empty(0, dtype=np.int64)

    uniq_idx = _deduplicate_correspondences(rect0_all, rect1_all)
    return RectifiedPairCorrespondences(
        rect0=rect0_all,
        rect1=rect1_all,
        frame_indices_per_match=frame_ids_all,
        evaluated_frame_indices=tuple(eval_frames),
        raw_matches=raw_total,
        dropped_nonfinite_matches=dropped_nonfinite_total,
        dropped_out_of_domain_matches=dropped_domain_total,
        dropped_grazing_matches=dropped_grazing_total,
        unique_indices=uniq_idx,
        per_frame_counts=tuple(per_frame_counts),
        finite_slices=tuple(finite_slices),
    )


def compute_sampson_pixel_errors(
    F: Any,
    rect0: np.ndarray,
    rect1: np.ndarray,
    K_pinhole: np.ndarray,
    *,
    epipole_grad_tol_sq: float = 1e-24,
) -> tuple[np.ndarray | None, str | None]:
    """Compute first-order Sampson distances (px) across ALL eligible rows ``u1^T @ F @ u0 = 0``.

    If ANY eligible row falls inside the dimensionless epipole zero-gradient neighborhood
    ``||(E y0)_{0:2}||^2 + ||(E^T y1)_{0:2}||^2 <= epipole_grad_tol_sq * (||y0||^2 + ||y1||^2)``
    or produces a non-positive denominator, returns ``(None, "epipole_zero_gradient")`` so
    published ``requested_rig`` and ``fitted`` summaries never silently score different match subsets.
    Exact ``0.0 px`` residuals (``num == 0.0``) are valid and preserved.
    """
    f_hat = normalize_fundamental_matrix(F)
    n = len(rect0)
    if f_hat is None:
        return None, "degenerate_epipolar_geometry"
    if n == 0:
        return np.empty(0, dtype=np.float64), None

    e_hat = normalize_fundamental_matrix(K_pinhole.T @ f_hat @ K_pinhole)
    if e_hat is None:
        return None, "degenerate_epipolar_geometry"

    ones = np.ones((n, 1), dtype=np.float64)
    u0_h = np.hstack([rect0, ones])
    u1_h = np.hstack([rect1, ones])

    k_inv = np.linalg.inv(K_pinhole)
    y0 = u0_h @ k_inv.T
    y1 = u1_h @ k_inv.T
    ey0 = (e_hat @ y0.T).T[:, :2]
    ety1 = (e_hat.T @ y1.T).T[:, :2]
    grad_norm_sq = ey0[:, 0] ** 2 + ey0[:, 1] ** 2 + ety1[:, 0] ** 2 + ety1[:, 1] ** 2
    ray_norm_sq = np.sum(y0 * y0, axis=1) + np.sum(y1 * y1, axis=1)
    if not (np.all(np.isfinite(grad_norm_sq)) and np.all(np.isfinite(ray_norm_sq))):
        return None, "degenerate_epipolar_geometry"
    if np.any(grad_norm_sq <= epipole_grad_tol_sq * ray_norm_sq):
        return None, "epipole_zero_gradient"

    fx0 = (f_hat @ u0_h.T).T
    ftx1 = (f_hat.T @ u1_h.T).T
    algebraic = np.sum(u1_h * fx0, axis=1)
    num = algebraic * algebraic
    den = fx0[:, 0] ** 2 + fx0[:, 1] ** 2 + ftx1[:, 0] ** 2 + ftx1[:, 1] ** 2
    if not (np.all(np.isfinite(num)) and np.all(np.isfinite(den))):
        return None, "degenerate_epipolar_geometry"
    if np.any(den <= 0.0):
        return None, "epipole_zero_gradient"

    d_sampson = num / den
    if not np.all(np.isfinite(d_sampson) & (d_sampson >= 0.0)):
        return None, "degenerate_epipolar_geometry"
    errors = np.sqrt(d_sampson)
    if not np.all(np.isfinite(errors)):
        return None, "degenerate_epipolar_geometry"
    return errors, None


def _hartley_normalize_2d(pts: np.ndarray, *, min_minor_sigma: float = 0.0) -> tuple[np.ndarray, np.ndarray] | None:
    centroid = np.mean(pts, axis=0)
    shifted = pts - centroid
    if min_minor_sigma > 0.0:
        sigmas = np.linalg.svd(shifted / math.sqrt(len(pts)), full_matrices=False, compute_uv=False)
        if len(sigmas) < 2 or not np.isfinite(sigmas).all() or float(sigmas[1]) < min_minor_sigma:
            return None
    mean_dist = float(np.mean(np.hypot(shifted[:, 0], shifted[:, 1])))
    if not math.isfinite(mean_dist) or mean_dist < 1e-12:
        return None
    scale = math.sqrt(2.0) / mean_dist
    t_mat = np.array(
        [
            [scale, 0.0, -scale * float(centroid[0])],
            [0.0, scale, -scale * float(centroid[1])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_norm = shifted * scale
    return pts_norm, t_mat


def _build_eight_point_design(p0_norm: np.ndarray, p1_norm: np.ndarray) -> np.ndarray:
    x0, y0 = p0_norm[:, 0], p0_norm[:, 1]
    x1, y1 = p1_norm[:, 0], p1_norm[:, 1]
    return np.column_stack([x1 * x0, x1 * y0, x1, y1 * x0, y1 * y0, y1, x0, y0, np.ones(len(x0), dtype=np.float64)])


def _check_2d_point_spread(pts: np.ndarray, *, min_minor_std_px: float = 1e-3, min_aspect_ratio: float = 1e-3) -> bool:
    if len(pts) < 3:
        return False
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    singular_vals = np.linalg.svd(centered / math.sqrt(len(pts)), full_matrices=False, compute_uv=False)
    if len(singular_vals) < 2 or not np.isfinite(singular_vals).all():
        return False
    if float(singular_vals[0]) <= 0.0 or float(singular_vals[1]) < min_minor_std_px:
        return False
    return float(singular_vals[1] / singular_vals[0]) >= min_aspect_ratio


def _compute_ransac_needed_iters(
    num_unique: int,
    num_inliers_unique: int,
    *,
    ransac_confidence: float,
    max_iters_cap: int,
) -> int:
    if num_inliers_unique < 8 or num_unique < 8:
        return max_iters_cap
    if num_inliers_unique >= num_unique:
        return 1
    p_good = 1.0
    for k in range(8):
        p_good *= (num_inliers_unique - k) / (num_unique - k)
    if p_good >= 1.0:
        return 1
    if p_good <= 0.0:
        return max_iters_cap
    log_fail = math.log1p(-p_good)
    log_target = math.log1p(-ransac_confidence)
    if log_fail == 0.0:
        return max_iters_cap
    ratio = log_target / log_fail
    if not math.isfinite(ratio) or ratio >= max_iters_cap:
        return max_iters_cap
    return max(1, int(math.ceil(ratio)))


def fit_fundamental_ransac(
    rect0: np.ndarray,
    rect1: np.ndarray,
    K_pinhole: np.ndarray,
    *,
    unique_indices: np.ndarray | None = None,
    min_matches: int = 8,
    ransac_threshold_px: float = 3.0,
    ransac_confidence: float = 0.99,
    ransac_max_iters: int = 1000,
    ransac_seed: int = 0,
    min_inliers: int = 8,
    min_inlier_ratio: float = 0.25,
    min_design_conditioning: float = 1e-5,
    epipole_grad_tol_sq: float = 1e-24,
) -> FundamentalFitResult:
    """Fit ``F_fit`` on rectified correspondences via bounded-SVD NumPy Hartley 8-point RANSAC."""
    effective_min_matches = max(8, int(min_matches))
    effective_min_inliers = max(8, int(min_inliers))
    if ransac_threshold_px <= 0.0 or not (0.0 < ransac_confidence < 1.0) or ransac_max_iters < 1:
        raise ValueError("Invalid RANSAC threshold, confidence, or max_iters")
    if not (0.0 <= min_inlier_ratio <= 1.0) or min_design_conditioning <= 0.0:
        raise ValueError("Invalid min_inlier_ratio or min_design_conditioning")

    n_all = len(rect0)
    if n_all == 0:
        return FundamentalFitResult(status="no_eligible_matches")
    if n_all < effective_min_matches:
        return FundamentalFitResult(status="insufficient_matches")

    uniq_idx = _deduplicate_correspondences(rect0, rect1) if unique_indices is None else unique_indices
    u_count = len(uniq_idx)
    if u_count < effective_min_matches:
        return FundamentalFitResult(status="insufficient_unique_matches")

    kp0_u = rect0[uniq_idx]
    kp1_u = rect1[uniq_idx]
    if not (_check_2d_point_spread(kp0_u) and _check_2d_point_spread(kp1_u)):
        return FundamentalFitResult(status="degenerate_collinear_matches")

    norm0_g = _hartley_normalize_2d(kp0_u)
    norm1_g = _hartley_normalize_2d(kp1_u)
    if norm0_g is None or norm1_g is None:
        return FundamentalFitResult(status="degenerate_collinear_matches")
    a_global = _build_eight_point_design(norm0_g[0], norm1_g[0])
    s_global = np.linalg.svd(a_global, full_matrices=(u_count < 9), compute_uv=False)
    global_cond = float(s_global[7] / s_global[0]) if s_global[0] > 0.0 else 0.0

    rng = np.random.Generator(np.random.PCG64(int(ransac_seed)))
    max_iters_cap = 1 if u_count == 8 else int(ransac_max_iters)
    target_iters = max_iters_cap
    iters_run = 0
    num_rank_deficient_draws = 0
    best_f_hat: np.ndarray | None = None
    best_inliers_u = -1
    best_mean_sq_err = math.inf

    while iters_run < target_iters:
        sub = np.arange(8, dtype=np.int64) if u_count == 8 else rng.choice(u_count, size=8, replace=False)
        iters_run += 1

        n0 = _hartley_normalize_2d(kp0_u[sub], min_minor_sigma=1e-6)
        n1 = _hartley_normalize_2d(kp1_u[sub], min_minor_sigma=1e-6)
        if n0 is None or n1 is None:
            continue
        p0_s, t0_s = n0
        p1_s, t1_s = n1
        a_sub = _build_eight_point_design(p0_s, p1_s)
        _, s_sub, vt_sub = np.linalg.svd(a_sub, full_matrices=True)
        if s_sub[0] <= 0.0 or float(s_sub[7] / s_sub[0]) < min_design_conditioning:
            num_rank_deficient_draws += 1
            continue

        f_tilde = vt_sub[8].reshape(3, 3)
        u_f, s_f, vt_f = np.linalg.svd(f_tilde)
        if s_f[0] <= 0.0 or float(s_f[1] / s_f[0]) < 1e-6:
            continue
        s_f[2] = 0.0
        f_cand = t1_s.T @ (u_f @ np.diag(s_f) @ vt_f) @ t0_s
        f_hat = normalize_fundamental_matrix(f_cand)
        if f_hat is None:
            continue

        errs_u, err_code = compute_sampson_pixel_errors(
            f_hat, kp0_u, kp1_u, K_pinhole, epipole_grad_tol_sq=epipole_grad_tol_sq
        )
        if err_code is not None or errs_u is None or len(errs_u) == 0:
            continue

        inliers_u = errs_u <= ransac_threshold_px
        k_u = int(np.sum(inliers_u))
        if k_u == 0:
            continue
        mean_sq_err = float(np.mean(errs_u[inliers_u] ** 2))
        if k_u > best_inliers_u or (k_u == best_inliers_u and mean_sq_err < best_mean_sq_err):
            best_inliers_u = k_u
            best_mean_sq_err = mean_sq_err
            best_f_hat = f_hat
            needed = _compute_ransac_needed_iters(
                u_count,
                k_u,
                ransac_confidence=ransac_confidence,
                max_iters_cap=max_iters_cap,
            )
            if needed < target_iters:
                target_iters = needed

    if best_f_hat is None:
        if s_global[0] <= 0.0 or global_cond < min_design_conditioning or num_rank_deficient_draws > 0:
            return FundamentalFitResult(
                status="underdetermined_planar_or_collinear_fit",
                ransac_iterations=iters_run,
                num_rank_deficient_draws=num_rank_deficient_draws,
                design_sigma8_over_sigma1=global_cond,
            )
        return FundamentalFitResult(
            status="fundamental_estimation_failed",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            design_sigma8_over_sigma1=global_cond,
        )

    errs_u_pre, err_pre = compute_sampson_pixel_errors(
        best_f_hat, kp0_u, kp1_u, K_pinhole, epipole_grad_tol_sq=epipole_grad_tol_sq
    )
    if err_pre is not None or errs_u_pre is None:
        return FundamentalFitResult(
            status=err_pre or "fundamental_estimation_failed",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            design_sigma8_over_sigma1=global_cond,
        )

    inlier_u_mask = errs_u_pre <= ransac_threshold_px
    k_u_pre = int(np.sum(inlier_u_mask))
    if k_u_pre < effective_min_inliers or (k_u_pre / u_count) < min_inlier_ratio:
        return FundamentalFitResult(
            status="insufficient_ransac_consensus",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            winning_hypothesis_unique_inliers=k_u_pre,
            unique_inlier_matches=k_u_pre,
            unique_inlier_ratio=float(k_u_pre / u_count),
            design_sigma8_over_sigma1=global_cond,
        )

    if not (_check_2d_point_spread(kp0_u[inlier_u_mask]) and _check_2d_point_spread(kp1_u[inlier_u_mask])):
        return FundamentalFitResult(
            status="degenerate_collinear_matches",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            winning_hypothesis_unique_inliers=k_u_pre,
            unique_inlier_matches=k_u_pre,
            unique_inlier_ratio=float(k_u_pre / u_count),
            design_sigma8_over_sigma1=global_cond,
        )

    # Bounded-memory consensus refit without allocating K_u x K_u U when K_u >= 9.
    n0_in = _hartley_normalize_2d(kp0_u[inlier_u_mask])
    n1_in = _hartley_normalize_2d(kp1_u[inlier_u_mask])
    if n0_in is None or n1_in is None:
        return FundamentalFitResult(
            status="degenerate_collinear_matches",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            winning_hypothesis_unique_inliers=k_u_pre,
            design_sigma8_over_sigma1=global_cond,
        )
    p0_in, t0_in = n0_in
    p1_in, t1_in = n1_in
    a_in = _build_eight_point_design(p0_in, p1_in)
    _, s_in, vt_in = np.linalg.svd(a_in, full_matrices=(k_u_pre < 9))
    cond_in = float(s_in[7] / s_in[0]) if s_in[0] > 0.0 else 0.0
    if cond_in < min_design_conditioning:
        return FundamentalFitResult(
            status="underdetermined_planar_or_collinear_fit",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            winning_hypothesis_unique_inliers=k_u_pre,
            unique_inlier_matches=k_u_pre,
            unique_inlier_ratio=float(k_u_pre / u_count),
            design_sigma8_over_sigma1=cond_in,
        )

    f_tilde_in = vt_in[8].reshape(3, 3)
    u_fin, s_fin, vt_fin = np.linalg.svd(f_tilde_in)
    if s_fin[0] <= 0.0 or float(s_fin[1] / s_fin[0]) < 1e-6:
        return FundamentalFitResult(
            status="degenerate_fundamental_rank",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            winning_hypothesis_unique_inliers=k_u_pre,
            design_sigma8_over_sigma1=cond_in,
        )
    s_fin[2] = 0.0
    f_refit = normalize_fundamental_matrix(t1_in.T @ (u_fin @ np.diag(s_fin) @ vt_fin) @ t0_in)
    if f_refit is None:
        return FundamentalFitResult(
            status="degenerate_epipolar_geometry",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            winning_hypothesis_unique_inliers=k_u_pre,
            design_sigma8_over_sigma1=cond_in,
        )

    e_fit = normalize_fundamental_matrix(K_pinhole.T @ f_refit @ K_pinhole)
    if e_fit is None:
        return FundamentalFitResult(
            status="degenerate_epipolar_geometry",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            winning_hypothesis_unique_inliers=k_u_pre,
            design_sigma8_over_sigma1=cond_in,
        )
    s_ess = np.linalg.svd(e_fit, compute_uv=False)
    if s_ess[0] <= 0.0 or float(s_ess[1] / s_ess[0]) < 1e-5:
        return FundamentalFitResult(
            status="degenerate_fundamental_rank",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            winning_hypothesis_unique_inliers=k_u_pre,
            design_sigma8_over_sigma1=cond_in,
        )

    errs_u_post, err_u_code = compute_sampson_pixel_errors(
        f_refit, kp0_u, kp1_u, K_pinhole, epipole_grad_tol_sq=epipole_grad_tol_sq
    )
    errs_all_post, err_all_code = compute_sampson_pixel_errors(
        f_refit, rect0, rect1, K_pinhole, epipole_grad_tol_sq=epipole_grad_tol_sq
    )
    if err_u_code is not None or err_all_code is not None or errs_u_post is None or errs_all_post is None:
        return FundamentalFitResult(
            status=err_all_code or err_u_code or "degenerate_epipolar_geometry",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            winning_hypothesis_unique_inliers=k_u_pre,
            design_sigma8_over_sigma1=cond_in,
        )

    inlier_u_post = errs_u_post <= ransac_threshold_px
    k_u_post = int(np.sum(inlier_u_post))
    unique_ratio_post = float(k_u_post / u_count)

    inlier_all_post = errs_all_post <= ransac_threshold_px
    inlier_all_count = int(np.sum(inlier_all_post))
    all_ratio_post = float(inlier_all_count / n_all)
    inlier_mean = float(np.mean(errs_all_post[inlier_all_post])) if inlier_all_count > 0 else None

    if k_u_post < effective_min_inliers or unique_ratio_post < min_inlier_ratio:
        return FundamentalFitResult(
            status="insufficient_ransac_consensus",
            ransac_iterations=iters_run,
            num_rank_deficient_draws=num_rank_deficient_draws,
            winning_hypothesis_unique_inliers=k_u_pre,
            inlier_matches=inlier_all_count,
            inlier_ratio=all_ratio_post,
            inlier_mean_px=inlier_mean,
            unique_inlier_matches=k_u_post,
            unique_inlier_ratio=unique_ratio_post,
            design_sigma8_over_sigma1=cond_in,
        )

    return FundamentalFitResult(
        status="ok",
        fundamental=f_refit,
        ransac_iterations=iters_run,
        num_rank_deficient_draws=num_rank_deficient_draws,
        winning_hypothesis_unique_inliers=k_u_pre,
        inlier_matches=inlier_all_count,
        inlier_ratio=all_ratio_post,
        inlier_mean_px=inlier_mean,
        unique_inlier_matches=k_u_post,
        unique_inlier_ratio=unique_ratio_post,
        design_sigma8_over_sigma1=cond_in,
    )


def _summarize_sampson_errors(
    errors: np.ndarray,
    frame_indices_per_match: np.ndarray,
    *,
    include_per_frame_errors: bool = False,
) -> dict[str, Any]:
    unique_frames = np.unique(frame_indices_per_match)
    frame_means: list[float] = []
    frame_medians: list[float] = []
    per_frame: list[dict[str, Any]] = []
    for f_id in unique_frames:
        f_errs = errors[frame_indices_per_match == f_id]
        f_mean = float(np.mean(f_errs))
        f_med = float(np.median(f_errs))
        frame_means.append(f_mean)
        frame_medians.append(f_med)
        if include_per_frame_errors:
            per_frame.append(
                {
                    "frame_index": int(f_id),
                    "scored_matches": int(len(f_errs)),
                    "mean_px": f_mean,
                    "median_px": f_med,
                }
            )

    summary: dict[str, Any] = {
        "mean_px": float(np.mean(errors)),
        "frame_mean_px": float(np.mean(frame_means)),
        "frame_median_px": float(np.mean(frame_medians)),
        "median_px": float(np.median(errors)),
        "p90_px": float(np.percentile(errors, 90)),
        "p95_px": float(np.percentile(errors, 95)),
        "max_px": float(np.max(errors)),
        "inlier_rate_at_1px": float(np.mean(errors < 1.0)),
        "inlier_rate_at_2px": float(np.mean(errors < 2.0)),
        "inlier_rate_at_5px": float(np.mean(errors < 5.0)),
        "scored_matches": int(len(errors)),
        "scored_frames": int(len(unique_frames)),
    }
    if include_per_frame_errors:
        summary["per_frame_errors"] = per_frame
    return summary


def evaluate_pair_correspondences(
    *,
    camera_0: str,
    camera_1: str,
    rectified: RectifiedPairCorrespondences | None,
    target: IdealPinholeTarget,
    T_0_from_1: np.ndarray | None,
    pre_unscorable_reasons: Sequence[str] = (),
    min_baseline_m: float = 1e-4,
    min_matches: int = 8,
    ransac_threshold_px: float = 3.0,
    ransac_confidence: float = 0.99,
    ransac_max_iters: int = 1000,
    ransac_seed: int = 0,
    min_inliers: int = 8,
    min_inlier_ratio: float = 0.25,
    min_design_conditioning: float = 1e-5,
    epipole_grad_tol_sq: float = 1e-24,
    include_per_frame_errors: bool = False,
) -> dict[str, Any]:
    """Compute dual-F Sampson metrics on the identical eligible match set for one camera pair."""
    pair_id = f"{camera_0}__{camera_1}"
    reasons = list(dict.fromkeys(pre_unscorable_reasons))
    k_mat = target.intrinsic_matrix
    effective_min_matches = max(8, int(min_matches))

    if reasons or rectified is None or T_0_from_1 is None:
        return {
            "pair_id": pair_id,
            "camera_0": camera_0,
            "camera_1": camera_1,
            "status": "unscorable",
            "unscorable_reasons": reasons or ["invalid_camera_calibration"],
            "requested_rig_status": "unscorable",
            "fitted_status": "unscorable",
            "baseline_m": None,
            "evaluated_frames": len(rectified.evaluated_frame_indices) if rectified is not None else 0,
            "raw_matches": rectified.raw_matches if rectified is not None else 0,
            "dropped_nonfinite_matches": rectified.dropped_nonfinite_matches if rectified is not None else 0,
            "dropped_out_of_domain_matches": rectified.dropped_out_of_domain_matches if rectified is not None else 0,
            "dropped_grazing_matches": rectified.dropped_grazing_matches if rectified is not None else 0,
            "eligible_matches": rectified.eligible_matches if rectified is not None else 0,
            "unique_matches": rectified.unique_matches if rectified is not None else 0,
            "per_frame_counts": list(rectified.per_frame_counts) if rectified is not None else [],
            "ransac_iterations": 0,
            "num_rank_deficient_draws": 0,
            "winning_hypothesis_unique_inliers": 0,
            "ransac_inlier_count": 0,
            "ransac_inlier_ratio": None,
            "ransac_inlier_mean_px": None,
            "ransac_unique_inlier_count": 0,
            "ransac_unique_inlier_ratio": None,
            "design_sigma8_over_sigma1": None,
            "requested_rig_sampson": None,
            "fitted_sampson": None,
            "adherence_gap_mean_px": None,
            "adherence_ratio_mean": None,
            "adherence_gap_median_px": None,
            "adherence_ratio_median": None,
        }

    f_req, baseline_m, req_err = fundamental_from_calibration(
        k_mat,
        k_mat,
        T_0_from_1,
        min_baseline_m=min_baseline_m,
    )
    if req_err is not None:
        reasons.append(req_err)

    req_summary: dict[str, Any] | None = None
    req_status = "scored"
    if rectified.eligible_matches == 0:
        req_status = "no_eligible_matches"
        if "no_eligible_matches" not in reasons:
            reasons.append("no_eligible_matches")
    elif rectified.eligible_matches < effective_min_matches:
        req_status = "insufficient_matches"
        if "insufficient_matches" not in reasons:
            reasons.append("insufficient_matches")
    elif f_req is not None:
        req_errors, req_eval_err = compute_sampson_pixel_errors(
            f_req,
            rectified.rect0,
            rectified.rect1,
            k_mat,
            epipole_grad_tol_sq=epipole_grad_tol_sq,
        )
        if req_eval_err is not None or req_errors is None:
            req_status = req_eval_err or "degenerate_epipolar_geometry"
            if req_status not in reasons:
                reasons.append(req_status)
        else:
            req_summary = _summarize_sampson_errors(
                req_errors,
                rectified.frame_indices_per_match,
                include_per_frame_errors=include_per_frame_errors,
            )
    else:
        req_status = req_err or "near_zero_baseline"

    fit_res = fit_fundamental_ransac(
        rectified.rect0,
        rectified.rect1,
        k_mat,
        unique_indices=rectified.unique_indices,
        min_matches=effective_min_matches,
        ransac_threshold_px=ransac_threshold_px,
        ransac_confidence=ransac_confidence,
        ransac_max_iters=ransac_max_iters,
        ransac_seed=ransac_seed,
        min_inliers=min_inliers,
        min_inlier_ratio=min_inlier_ratio,
        min_design_conditioning=min_design_conditioning,
        epipole_grad_tol_sq=epipole_grad_tol_sq,
    )
    fit_summary: dict[str, Any] | None = None
    fit_status = "scored"
    if fit_res.status != "ok" or fit_res.fundamental is None:
        fit_status = fit_res.status
        if fit_res.status not in reasons:
            reasons.append(fit_res.status)
    else:
        fit_errors, fit_eval_err = compute_sampson_pixel_errors(
            fit_res.fundamental,
            rectified.rect0,
            rectified.rect1,
            k_mat,
            epipole_grad_tol_sq=epipole_grad_tol_sq,
        )
        if fit_eval_err is not None or fit_errors is None:
            fit_status = fit_eval_err or "degenerate_epipolar_geometry"
            if fit_status not in reasons:
                reasons.append(fit_status)
        else:
            fit_summary = _summarize_sampson_errors(
                fit_errors,
                rectified.frame_indices_per_match,
                include_per_frame_errors=include_per_frame_errors,
            )

    scored = not reasons and req_summary is not None and fit_summary is not None
    if scored:
        assert req_summary is not None and fit_summary is not None
        assert req_summary["scored_matches"] == fit_summary["scored_matches"] == rectified.eligible_matches
        gap_mean = float(req_summary["mean_px"] - fit_summary["mean_px"])
        ratio_mean = float(req_summary["mean_px"] / fit_summary["mean_px"]) if fit_summary["mean_px"] > 1e-6 else None
        gap_median = float(req_summary["median_px"] - fit_summary["median_px"])
        ratio_median = (
            float(req_summary["median_px"] / fit_summary["median_px"]) if fit_summary["median_px"] > 1e-6 else None
        )
    else:
        gap_mean = None
        ratio_mean = None
        gap_median = None
        ratio_median = None

    return {
        "pair_id": pair_id,
        "camera_0": camera_0,
        "camera_1": camera_1,
        "status": "scored" if scored else "unscorable",
        "unscorable_reasons": [] if scored else reasons,
        "requested_rig_status": "scored" if req_summary is not None else req_status,
        "fitted_status": "scored" if fit_summary is not None else fit_status,
        "baseline_m": float(baseline_m) if math.isfinite(baseline_m) else None,
        "evaluated_frames": len(rectified.evaluated_frame_indices),
        "raw_matches": rectified.raw_matches,
        "dropped_nonfinite_matches": rectified.dropped_nonfinite_matches,
        "dropped_out_of_domain_matches": rectified.dropped_out_of_domain_matches,
        "dropped_grazing_matches": rectified.dropped_grazing_matches,
        "eligible_matches": rectified.eligible_matches,
        "unique_matches": rectified.unique_matches,
        "per_frame_counts": list(rectified.per_frame_counts),
        "ransac_iterations": int(fit_res.ransac_iterations),
        "num_rank_deficient_draws": int(fit_res.num_rank_deficient_draws),
        "winning_hypothesis_unique_inliers": int(fit_res.winning_hypothesis_unique_inliers),
        "ransac_inlier_count": int(fit_res.inlier_matches),
        "ransac_inlier_ratio": fit_res.inlier_ratio,
        "ransac_inlier_mean_px": fit_res.inlier_mean_px,
        "ransac_unique_inlier_count": int(fit_res.unique_inlier_matches),
        "ransac_unique_inlier_ratio": fit_res.unique_inlier_ratio,
        "design_sigma8_over_sigma1": fit_res.design_sigma8_over_sigma1,
        "requested_rig_sampson": req_summary,
        "fitted_sampson": fit_summary,
        "adherence_gap_mean_px": gap_mean,
        "adherence_ratio_mean": ratio_mean,
        "adherence_gap_median_px": gap_median,
        "adherence_ratio_median": ratio_median,
    }

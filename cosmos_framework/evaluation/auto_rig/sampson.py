# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Single-pass rectified dual-F Sampson error scoring and NumPy Hartley 8-point RANSAC."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch

from cosmos_framework.model.generator.utils.camera_rays import unproject_calibration

FIT_BACKENDS: tuple[str, ...] = ("numpy_8point_ransac", "cv2_ransac")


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
            "fov_x_deg": float(self.fov_x_deg),
            "width": int(self.width),
            "height": int(self.height),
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


@dataclass(frozen=True)
class RectifiedPairCorrespondences:
    """Pooled and per-frame rectified correspondences shared by F_req and F_fit."""

    rect0: np.ndarray  # [M, 2]
    rect1: np.ndarray  # [M, 2]
    frame_indices_per_match: np.ndarray  # [M] int64
    evaluated_frame_indices: tuple[int, ...]
    raw_matches: int
    dropped_nonfinite_matches: int
    dropped_behind_camera_matches: int
    unique_indices: np.ndarray  # [U] sorted indices into rect0/rect1
    finite_slices: tuple[FrameMatchSlice, ...] = field(default_factory=tuple)

    @property
    def eligible_matches(self) -> int:
        return int(len(self.rect0))

    @property
    def unique_matches(self) -> int:
        return int(len(self.unique_indices))


@dataclass(frozen=True)
class FundamentalFitResult:
    """Outcome of fitting F_fit on rectified correspondences."""

    status: str  # "ok" or unscorable reason code
    fundamental: np.ndarray | None = None
    ransac_iterations: int = 0
    inlier_matches: int = 0
    inlier_ratio: float | None = None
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
        return None, baseline_m, "numerical_instability"
    return f_hat, baseline_m, None


def _unproject_with_row_fallback(points_cal: np.ndarray, calibration: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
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
    """Return sorted first-occurrence indices of unique 4D correspondences quantized to ``tol_px``."""
    if len(rect0) == 0:
        return np.empty(0, dtype=np.int64)
    quant = np.round(np.hstack([rect0, rect1]) / tol_px).astype(np.int64)
    _, first_idx = np.unique(quant, axis=0, return_index=True)
    return np.sort(first_idx.astype(np.int64))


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
    eval_frames: list[int] = []

    raw_total = 0
    dropped_nonfinite_total = 0
    dropped_behind_total = 0

    for sl in slices:
        eval_frames.append(int(sl.frame_index))
        kp0_arr = np.asarray(sl.kp0, dtype=np.float64).reshape(-1, 2) if len(sl.kp0) else np.empty((0, 2), dtype=np.float64)
        kp1_arr = np.asarray(sl.kp1, dtype=np.float64).reshape(-1, 2) if len(sl.kp1) else np.empty((0, 2), dtype=np.float64)
        if kp0_arr.shape != kp1_arr.shape:
            raise ValueError(
                f"Mismatched kp0/kp1 shapes at frame {sl.frame_index}: {kp0_arr.shape} vs {kp1_arr.shape}"
            )
        n_ser = len(kp0_arr)
        finite_mask = np.isfinite(kp0_arr).all(axis=1) & np.isfinite(kp1_arr).all(axis=1)
        n_fin = int(np.sum(finite_mask))
        newly_dropped = n_ser - n_fin
        frame_dropped_nonfinite = int(sl.pre_dropped_nonfinite_matches) + newly_dropped
        dropped_nonfinite_total += frame_dropped_nonfinite
        raw_total += n_fin + frame_dropped_nonfinite

        kp0_fin = kp0_arr[finite_mask]
        kp1_fin = kp1_arr[finite_mask]
        finite_slices.append(
            FrameMatchSlice(
                frame_index=int(sl.frame_index),
                kp0=kp0_fin,
                kp1=kp1_fin,
                pre_dropped_nonfinite_matches=frame_dropped_nonfinite,
                pts_sec_0=sl.pts_sec_0,
                pts_sec_1=sl.pts_sec_1,
                frame_id=sl.frame_id,
            )
        )
        if n_fin == 0:
            continue

        ones = np.ones((n_fin, 1), dtype=np.float64)
        cal0 = (np.hstack([kp0_fin, ones]) @ inv_aff_0.T)[:, :2]
        cal1 = (np.hstack([kp1_fin, ones]) @ inv_aff_1.T)[:, :2]
        rays0, ok0 = _unproject_with_row_fallback(cal0, calibration_0)
        rays1, ok1 = _unproject_with_row_fallback(cal1, calibration_1)

        keep = ok0 & ok1 & (rays0[:, 2] > min_ray_z) & (rays1[:, 2] > min_ray_z)
        n_keep = int(np.sum(keep))
        dropped_behind_total += n_fin - n_keep
        if n_keep == 0:
            continue

        r0 = rays0[keep]
        r1 = rays1[keep]
        u0 = np.column_stack([fx * (r0[:, 0] / r0[:, 2]) + cx, fy * (r0[:, 1] / r0[:, 2]) + cy])
        u1 = np.column_stack([fx * (r1[:, 0] / r1[:, 2]) + cx, fy * (r1[:, 1] / r1[:, 2]) + cy])
        rect0_parts.append(u0)
        rect1_parts.append(u1)
        frame_idx_parts.append(np.full(n_keep, int(sl.frame_index), dtype=np.int64))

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
        dropped_behind_camera_matches=dropped_behind_total,
        unique_indices=uniq_idx,
        finite_slices=tuple(finite_slices),
    )


def compute_sampson_pixel_errors(
    F: Any,
    rect0: np.ndarray,
    rect1: np.ndarray,
    K_pinhole: np.ndarray,
    *,
    epipole_grad_tol: float = 1e-6,
) -> tuple[np.ndarray | None, np.ndarray, str | None]:
    """Compute first-order Sampson distances (px) for ``u1^T @ F @ u0 = 0``.

    Returns ``(errors_px_for_valid_rows, valid_non_epipole_mask, error_reason_or_none)``.
    Exact ``0.0 px`` residuals are preserved; points within ``epipole_grad_tol`` of an
    epipole in dimensionless normalized-camera coordinates are masked out.
    """
    f_hat = normalize_fundamental_matrix(F)
    n = len(rect0)
    if f_hat is None:
        return None, np.zeros(n, dtype=bool), "numerical_instability"
    if n == 0:
        return np.empty(0, dtype=np.float64), np.zeros(0, dtype=bool), None

    e_hat = normalize_fundamental_matrix(K_pinhole.T @ f_hat @ K_pinhole)
    if e_hat is None:
        return None, np.zeros(n, dtype=bool), "numerical_instability"

    ones = np.ones((n, 1), dtype=np.float64)
    u0_h = np.hstack([rect0, ones])
    u1_h = np.hstack([rect1, ones])

    k_inv = np.linalg.inv(K_pinhole)
    x0_cam = u0_h @ k_inv.T
    x1_cam = u1_h @ k_inv.T
    ex0 = (e_hat @ x0_cam.T).T[:, :2]
    etx1 = (e_hat.T @ x1_cam.T).T[:, :2]
    dimless_grad = np.hypot(np.linalg.norm(ex0, axis=1), np.linalg.norm(etx1, axis=1))
    valid_mask = np.isfinite(dimless_grad) & (dimless_grad > epipole_grad_tol)

    if not np.any(valid_mask):
        return np.empty(0, dtype=np.float64), valid_mask, "epipole_zero_gradient"

    u0_v = u0_h[valid_mask]
    u1_v = u1_h[valid_mask]
    fx0 = (f_hat @ u0_v.T).T
    ftx1 = (f_hat.T @ u1_v.T).T
    algebraic = np.sum(u1_v * fx0, axis=1)
    num_sq = algebraic * algebraic
    den = fx0[:, 0] ** 2 + fx0[:, 1] ** 2 + ftx1[:, 0] ** 2 + ftx1[:, 1] ** 2
    if not (np.all(np.isfinite(num_sq) & (num_sq >= 0.0)) and np.all(np.isfinite(den) & (den > 0.0))):
        return None, valid_mask, "numerical_instability"

    errors = np.abs(algebraic) / np.sqrt(den)
    if not np.all(np.isfinite(errors)):
        return None, valid_mask, "numerical_instability"
    return errors, valid_mask, None


def _hartley_normalize_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    centroid = np.mean(pts, axis=0)
    shifted = pts - centroid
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


def _check_2d_point_spread(pts: np.ndarray, *, min_major_std_px: float = 1.0, min_aspect_ratio: float = 1e-2) -> bool:
    if len(pts) < 3:
        return False
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    singular_vals = np.linalg.svd(centered / math.sqrt(len(pts)), full_matrices=False, compute_uv=False)
    if len(singular_vals) < 2 or not np.isfinite(singular_vals).all():
        return False
    if float(singular_vals[0]) < min_major_std_px:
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
    p_good = math.comb(num_inliers_unique, 8) / math.comb(num_unique, 8)
    if p_good >= 1.0:
        return 1
    if p_good <= 0.0:
        return max_iters_cap
    denom = math.log1p(-p_good)
    if denom == 0.0:
        return max_iters_cap
    raw_needed = math.log1p(-ransac_confidence) / denom
    if not math.isfinite(raw_needed):
        return max_iters_cap
    return max(1, min(max_iters_cap, int(math.ceil(raw_needed))))


def _fit_fundamental_cv2_ransac(
    kp0_u: np.ndarray,
    kp1_u: np.ndarray,
    *,
    ransac_thresh_px: float,
    ransac_confidence: float,
    ransac_max_iters: int,
) -> tuple[np.ndarray | None, int]:
    import cv2  # Imported lazily only when --fit-backend cv2_ransac is requested.

    f_mat, _ = cv2.findFundamentalMat(
        kp0_u.astype(np.float64),
        kp1_u.astype(np.float64),
        method=cv2.FM_RANSAC,
        ransacReprojThreshold=float(ransac_thresh_px),
        confidence=float(ransac_confidence),
        maxIters=int(ransac_max_iters),
    )
    if f_mat is None or f_mat.shape != (3, 3):
        return None, int(ransac_max_iters)
    return normalize_fundamental_matrix(f_mat), int(ransac_max_iters)


def fit_fundamental_ransac(
    rect0: np.ndarray,
    rect1: np.ndarray,
    K_pinhole: np.ndarray,
    *,
    unique_indices: np.ndarray | None = None,
    min_matches: int = 30,
    ransac_thresh_px: float = 1.5,
    ransac_confidence: float = 0.999,
    ransac_max_iters: int = 2000,
    ransac_seed: int = 0,
    min_inliers: int = 16,
    min_inlier_ratio: float = 0.2,
    min_design_conditioning: float = 1e-5,
    epipole_grad_tol: float = 1e-6,
    fit_backend: Literal["numpy_8point_ransac", "cv2_ransac"] = "numpy_8point_ransac",
) -> FundamentalFitResult:
    """Fit ``F_fit`` on rectified correspondences via deterministic Hartley 8-point RANSAC."""
    if fit_backend not in FIT_BACKENDS:
        raise ValueError(f"Unsupported fit_backend {fit_backend!r}; expected one of {FIT_BACKENDS}")
    if min_matches < 8 or min_inliers < 8:
        raise ValueError("min_matches and min_inliers must each be >= 8")
    if ransac_thresh_px <= 0.0 or not (0.0 < ransac_confidence < 1.0) or ransac_max_iters < 1:
        raise ValueError("Invalid RANSAC threshold, confidence, or max_iters")
    if not (0.0 <= min_inlier_ratio <= 1.0) or min_design_conditioning <= 0.0:
        raise ValueError("Invalid min_inlier_ratio or min_design_conditioning")

    n_all = len(rect0)
    uniq_idx = _deduplicate_correspondences(rect0, rect1) if unique_indices is None else unique_indices
    u_count = len(uniq_idx)
    if n_all < min_matches or u_count < max(8, min_inliers):
        return FundamentalFitResult(status="insufficient_matches")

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

    if fit_backend == "cv2_ransac":
        best_f_hat, iters_run = _fit_fundamental_cv2_ransac(
            kp0_u,
            kp1_u,
            ransac_thresh_px=ransac_thresh_px,
            ransac_confidence=ransac_confidence,
            ransac_max_iters=ransac_max_iters,
        )
        max_subset_cond = global_cond
    else:
        rng = np.random.Generator(np.random.PCG64(int(ransac_seed)))
        max_iters_cap = int(ransac_max_iters)
        if u_count <= 14:
            max_iters_cap = min(max_iters_cap, math.comb(u_count, 8))
        target_iters = max_iters_cap
        iters_run = 0
        best_f_hat = None
        best_inliers_u = -1
        best_median_err = math.inf
        max_subset_cond = 0.0

        while iters_run < target_iters:
            sub = np.arange(8, dtype=np.int64) if u_count == 8 else rng.choice(u_count, size=8, replace=False)
            iters_run += 1

            n0 = _hartley_normalize_2d(kp0_u[sub])
            n1 = _hartley_normalize_2d(kp1_u[sub])
            if n0 is None or n1 is None:
                continue
            p0_s, t0_s = n0
            p1_s, t1_s = n1
            a_sub = _build_eight_point_design(p0_s, p1_s)
            _, s_sub, vt_sub = np.linalg.svd(a_sub, full_matrices=True)
            if s_sub[0] <= 0.0:
                continue
            cond_sub = float(s_sub[7] / s_sub[0])
            if cond_sub > max_subset_cond:
                max_subset_cond = cond_sub
            if cond_sub < min_design_conditioning:
                continue

            f_tilde = vt_sub[-1].reshape(3, 3)
            u_f, s_f, vt_f = np.linalg.svd(f_tilde)
            s_f[2] = 0.0
            f_cand = t1_s.T @ (u_f @ np.diag(s_f) @ vt_f) @ t0_s
            f_hat = normalize_fundamental_matrix(f_cand)
            if f_hat is None:
                continue

            errs_u, valid_u, err_code = compute_sampson_pixel_errors(
                f_hat, kp0_u, kp1_u, K_pinhole, epipole_grad_tol=epipole_grad_tol
            )
            if err_code is not None and errs_u is None:
                continue
            if errs_u is None or len(errs_u) == 0:
                continue

            inliers_valid = errs_u <= ransac_thresh_px
            k_u = int(np.sum(inliers_valid))
            if k_u == 0:
                continue
            med_err = float(np.median(errs_u[inliers_valid]))
            if k_u > best_inliers_u or (k_u == best_inliers_u and med_err < best_median_err):
                best_inliers_u = k_u
                best_median_err = med_err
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
        if global_cond < min_design_conditioning or max_subset_cond < min_design_conditioning:
            return FundamentalFitResult(
                status="underdetermined_planar_or_collinear_fit",
                ransac_iterations=iters_run,
                design_sigma8_over_sigma1=global_cond,
            )
        return FundamentalFitResult(
            status="ransac_fit_failed",
            ransac_iterations=iters_run,
            design_sigma8_over_sigma1=global_cond,
        )

    errs_u_pre, valid_u_pre, _ = compute_sampson_pixel_errors(
        best_f_hat, kp0_u, kp1_u, K_pinhole, epipole_grad_tol=epipole_grad_tol
    )
    if errs_u_pre is None or len(errs_u_pre) == 0:
        return FundamentalFitResult(
            status="ransac_fit_failed",
            ransac_iterations=iters_run,
            design_sigma8_over_sigma1=global_cond,
        )

    inlier_u_mask = np.zeros(u_count, dtype=bool)
    inlier_u_mask[valid_u_pre] = errs_u_pre <= ransac_thresh_px
    k_u_pre = int(np.sum(inlier_u_mask))
    if k_u_pre < max(8, min_inliers) or (k_u_pre / u_count) < min_inlier_ratio:
        return FundamentalFitResult(
            status="insufficient_ransac_inliers",
            ransac_iterations=iters_run,
            unique_inlier_matches=k_u_pre,
            unique_inlier_ratio=float(k_u_pre / u_count),
            design_sigma8_over_sigma1=global_cond,
        )

    # Consensus refit on all K_u_pre unique inliers without allocating K_u x K_u U.
    n0_in = _hartley_normalize_2d(kp0_u[inlier_u_mask])
    n1_in = _hartley_normalize_2d(kp1_u[inlier_u_mask])
    if n0_in is None or n1_in is None:
        return FundamentalFitResult(
            status="degenerate_collinear_matches",
            ransac_iterations=iters_run,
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
            unique_inlier_matches=k_u_pre,
            unique_inlier_ratio=float(k_u_pre / u_count),
            design_sigma8_over_sigma1=cond_in,
        )

    f_tilde_in = vt_in[8].reshape(3, 3)
    u_fin, s_fin, vt_fin = np.linalg.svd(f_tilde_in)
    s_fin[2] = 0.0
    f_refit = normalize_fundamental_matrix(t1_in.T @ (u_fin @ np.diag(s_fin) @ vt_fin) @ t0_in)
    if f_refit is None:
        return FundamentalFitResult(
            status="numerical_instability",
            ransac_iterations=iters_run,
            design_sigma8_over_sigma1=cond_in,
        )

    e_fit = normalize_fundamental_matrix(K_pinhole.T @ f_refit @ K_pinhole)
    if e_fit is None:
        return FundamentalFitResult(
            status="numerical_instability",
            ransac_iterations=iters_run,
            design_sigma8_over_sigma1=cond_in,
        )
    s_ess = np.linalg.svd(e_fit, compute_uv=False)
    if s_ess[0] <= 0.0 or float(s_ess[1] / s_ess[0]) < 1e-5:
        return FundamentalFitResult(
            status="degenerate_fundamental_spectrum",
            ransac_iterations=iters_run,
            design_sigma8_over_sigma1=cond_in,
        )

    errs_u_post, valid_u_post, _ = compute_sampson_pixel_errors(
        f_refit, kp0_u, kp1_u, K_pinhole, epipole_grad_tol=epipole_grad_tol
    )
    errs_all_post, valid_all_post, _ = compute_sampson_pixel_errors(
        f_refit, rect0, rect1, K_pinhole, epipole_grad_tol=epipole_grad_tol
    )
    if errs_u_post is None or errs_all_post is None or len(errs_u_post) == 0 or len(errs_all_post) == 0:
        return FundamentalFitResult(
            status="numerical_instability",
            ransac_iterations=iters_run,
            design_sigma8_over_sigma1=cond_in,
        )

    inlier_u_post = np.zeros(u_count, dtype=bool)
    inlier_u_post[valid_u_post] = errs_u_post <= ransac_thresh_px
    k_u_post = int(np.sum(inlier_u_post))
    unique_ratio_post = float(k_u_post / u_count)

    inlier_all_post = np.zeros(n_all, dtype=bool)
    inlier_all_post[valid_all_post] = errs_all_post <= ransac_thresh_px
    inlier_all_count = int(np.sum(inlier_all_post))
    all_ratio_post = float(inlier_all_count / n_all)

    if k_u_post < min_inliers or unique_ratio_post < min_inlier_ratio:
        return FundamentalFitResult(
            status="insufficient_ransac_inliers",
            ransac_iterations=iters_run,
            inlier_matches=inlier_all_count,
            inlier_ratio=all_ratio_post,
            unique_inlier_matches=k_u_post,
            unique_inlier_ratio=unique_ratio_post,
            design_sigma8_over_sigma1=cond_in,
        )

    return FundamentalFitResult(
        status="ok",
        fundamental=f_refit,
        ransac_iterations=iters_run,
        inlier_matches=inlier_all_count,
        inlier_ratio=all_ratio_post,
        unique_inlier_matches=k_u_post,
        unique_inlier_ratio=unique_ratio_post,
        design_sigma8_over_sigma1=cond_in,
    )


def _summarize_sampson_errors(
    errors: np.ndarray,
    valid_mask: np.ndarray,
    frame_indices_per_match: np.ndarray,
) -> dict[str, Any]:
    valid_frames = frame_indices_per_match[valid_mask]
    unique_frames = np.unique(valid_frames)
    frame_means = [float(np.mean(errors[valid_frames == f_id])) for f_id in unique_frames]
    return {
        "mean_px": float(np.mean(errors)),
        "frame_mean_px": float(np.mean(frame_means)),
        "median_px": float(np.median(errors)),
        "p90_px": float(np.percentile(errors, 90)),
        "p95_px": float(np.percentile(errors, 95)),
        "max_px": float(np.max(errors)),
        "inlier_rate_at_1px": float(np.mean(errors < 1.0)),
        "inlier_rate_at_2px": float(np.mean(errors < 2.0)),
        "inlier_rate_at_5px": float(np.mean(errors < 5.0)),
        "scored_matches": int(len(errors)),
        "scored_frames": int(len(unique_frames)),
        "dropped_epipole_matches": int(len(valid_mask) - int(np.sum(valid_mask))),
    }


def evaluate_pair_correspondences(
    *,
    camera_0: str,
    camera_1: str,
    rectified: RectifiedPairCorrespondences | None,
    target: IdealPinholeTarget,
    T_0_from_1: np.ndarray | None,
    pre_unscorable_reasons: Sequence[str] = (),
    min_baseline_m: float = 1e-4,
    min_matches: int = 30,
    ransac_thresh_px: float = 1.5,
    ransac_confidence: float = 0.999,
    ransac_max_iters: int = 2000,
    ransac_seed: int = 0,
    min_inliers: int = 16,
    min_inlier_ratio: float = 0.2,
    min_design_conditioning: float = 1e-5,
    epipole_grad_tol: float = 1e-6,
    fit_backend: Literal["numpy_8point_ransac", "cv2_ransac"] = "numpy_8point_ransac",
) -> dict[str, Any]:
    """Compute dual-F Sampson metrics and explicit diagnostic status for one camera pair."""
    pair_id = f"{camera_0}__{camera_1}"
    reasons = list(dict.fromkeys(pre_unscorable_reasons))
    k_mat = target.intrinsic_matrix

    if reasons or rectified is None or T_0_from_1 is None:
        return {
            "pair_id": pair_id,
            "camera_0": camera_0,
            "camera_1": camera_1,
            "status": "unscorable",
            "unscorable_reasons": reasons or ["invalid_camera_calibration"],
            "baseline_m": None,
            "evaluated_frames": len(rectified.evaluated_frame_indices) if rectified is not None else 0,
            "raw_matches": rectified.raw_matches if rectified is not None else 0,
            "dropped_nonfinite_matches": rectified.dropped_nonfinite_matches if rectified is not None else 0,
            "dropped_behind_camera_matches": rectified.dropped_behind_camera_matches if rectified is not None else 0,
            "eligible_matches": rectified.eligible_matches if rectified is not None else 0,
            "unique_matches": rectified.unique_matches if rectified is not None else 0,
            "ransac_iterations": 0,
            "inlier_matches": 0,
            "inlier_ratio": None,
            "unique_inlier_matches": 0,
            "unique_inlier_ratio": None,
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
    if rectified.eligible_matches < min_matches:
        if "insufficient_matches" not in reasons:
            reasons.append("insufficient_matches")
    elif f_req is not None:
        req_errors, req_valid, req_eval_err = compute_sampson_pixel_errors(
            f_req,
            rectified.rect0,
            rectified.rect1,
            k_mat,
            epipole_grad_tol=epipole_grad_tol,
        )
        if req_eval_err is not None:
            if req_eval_err not in reasons:
                reasons.append(req_eval_err)
        elif req_errors is not None and len(req_errors) > 0:
            req_summary = _summarize_sampson_errors(req_errors, req_valid, rectified.frame_indices_per_match)

    fit_res = fit_fundamental_ransac(
        rectified.rect0,
        rectified.rect1,
        k_mat,
        unique_indices=rectified.unique_indices,
        min_matches=min_matches,
        ransac_thresh_px=ransac_thresh_px,
        ransac_confidence=ransac_confidence,
        ransac_max_iters=ransac_max_iters,
        ransac_seed=ransac_seed,
        min_inliers=min_inliers,
        min_inlier_ratio=min_inlier_ratio,
        min_design_conditioning=min_design_conditioning,
        epipole_grad_tol=epipole_grad_tol,
        fit_backend=fit_backend,
    )
    fit_summary: dict[str, Any] | None = None
    if fit_res.status != "ok" or fit_res.fundamental is None:
        if fit_res.status not in reasons:
            reasons.append(fit_res.status)
    else:
        fit_errors, fit_valid, fit_eval_err = compute_sampson_pixel_errors(
            fit_res.fundamental,
            rectified.rect0,
            rectified.rect1,
            k_mat,
            epipole_grad_tol=epipole_grad_tol,
        )
        if fit_eval_err is not None:
            if fit_eval_err not in reasons:
                reasons.append(fit_eval_err)
        elif fit_errors is not None and len(fit_errors) > 0:
            fit_summary = _summarize_sampson_errors(fit_errors, fit_valid, rectified.frame_indices_per_match)

    scored = not reasons and req_summary is not None and fit_summary is not None
    if scored:
        assert req_summary is not None and fit_summary is not None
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
        "baseline_m": float(baseline_m) if math.isfinite(baseline_m) else None,
        "evaluated_frames": len(rectified.evaluated_frame_indices),
        "raw_matches": rectified.raw_matches,
        "dropped_nonfinite_matches": rectified.dropped_nonfinite_matches,
        "dropped_behind_camera_matches": rectified.dropped_behind_camera_matches,
        "eligible_matches": rectified.eligible_matches,
        "unique_matches": rectified.unique_matches,
        "ransac_iterations": int(fit_res.ransac_iterations),
        "inlier_matches": int(fit_res.inlier_matches),
        "inlier_ratio": fit_res.inlier_ratio,
        "unique_inlier_matches": int(fit_res.unique_inlier_matches),
        "unique_inlier_ratio": fit_res.unique_inlier_ratio,
        "design_sigma8_over_sigma1": fit_res.design_sigma8_over_sigma1,
        "requested_rig_sampson": req_summary,
        "fitted_sampson": fit_summary,
        "adherence_gap_mean_px": gap_mean,
        "adherence_ratio_mean": ratio_mean,
        "adherence_gap_median_px": gap_median,
        "adherence_ratio_median": ratio_median,
    }

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""L0 CPU unit tests for single-pass rectification, dual-F Sampson error, and NumPy Hartley RANSAC."""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import pytest

from cosmos_framework.evaluation.auto_rig.rig import resize_and_center_crop_affine_np
from cosmos_framework.evaluation.auto_rig.sampson import (
    FrameMatchSlice,
    IdealPinholeTarget,
    _compute_ransac_needed_iters,
    _deduplicate_correspondences,
    compute_sampson_pixel_errors,
    evaluate_pair_correspondences,
    fit_fundamental_ransac,
    fundamental_from_calibration,
    rectify_pair_correspondences,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _project_rays_to_calibration(rays: np.ndarray, cal: dict[str, Any]) -> np.ndarray:
    rx, ry, rz = rays[:, 0], rays[:, 1], rays[:, 2]
    model = cal["camera_model"]
    if model == "ftheta":
        coeffs = cal["distortion_coefficients"]
        cx, cy = coeffs[0], coeffs[1]
        poly = coeffs[4:10]
        is_bw = coeffs[10] > 0.0
        c, d, e = coeffs[11:14] if len(coeffs) == 14 else (1.0, 0.0, 0.0)
        r_xy = np.hypot(rx, ry)
        theta = np.arctan2(r_xy, rz)
        if is_bw:
            r_pix = theta / max(poly[1], 1e-6)
            for _ in range(20):
                val = np.zeros_like(r_pix)
                deriv = np.zeros_like(r_pix)
                for p_idx, k_val in enumerate(poly):
                    val += k_val * (r_pix**p_idx)
                    if p_idx >= 1:
                        deriv += p_idx * k_val * (r_pix ** (p_idx - 1))
                r_pix = r_pix - (val - theta) / deriv
        else:
            r_pix = np.zeros_like(theta)
            for p_idx, k_val in enumerate(poly):
                r_pix += k_val * (theta**p_idx)
        scale = np.where(r_xy > 1e-12, r_pix / r_xy, 0.0)
        xd = rx * scale
        yd = ry * scale
        a_cde = np.array([[c, d], [e, 1.0]], dtype=np.float64)
        uv_off = (a_cde @ np.vstack([xd, yd])).T
        return np.column_stack([uv_off[:, 0] + cx, uv_off[:, 1] + cy])

    if model == "fisheye":
        k1, k2, k3, k4 = cal["distortion_coefficients"]
        r_xy = np.hypot(rx, ry)
        theta = np.arctan2(r_xy, rz)
        theta_d = theta * (1.0 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
        scale = np.where(r_xy > 1e-12, theta_d / r_xy, 1.0)
        xd, yd = rx * scale, ry * scale
        return np.column_stack([cal["fx_px"] * xd + cal["cx_px"], cal["fy_px"] * yd + cal["cy_px"]])

    xn, yn = rx / rz, ry / rz
    coeffs = cal["distortion_coefficients"]
    if coeffs:
        k1, k2, p1, p2, k3 = coeffs[:5]
        r2 = xn * xn + yn * yn
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * (r2**3)
        xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    else:
        xd, yd = xn, yn
    return np.column_stack([cal["fx_px"] * xd + cal["cx_px"], cal["fy_px"] * yd + cal["cy_px"]])


def _make_3d_scene_points(seed: int = 7, n: int = 80) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    xs = rng.uniform(-3.5, 3.5, size=n)
    ys = rng.uniform(-2.0, 2.0, size=n)
    zs = rng.uniform(4.0, 18.0, size=n)
    return np.column_stack([xs, ys, zs])


def _rotation_y(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


@pytest.mark.parametrize("lens_kind", ["ftheta_bw_14", "ftheta_fw_11", "pinhole_opencv5", "fisheye_eq4"])
def test_benchmark1_noiseless_true_rig_all_lens_models(lens_kind: str) -> None:
    pts_w = _make_3d_scene_points(seed=11, n=90)
    t_01 = np.eye(4, dtype=np.float64)
    t_01[:3, :3] = _rotation_y(-8.0)
    t_01[:3, 3] = [0.75, 0.05, -0.10]

    pts_c0 = pts_w
    pts_c1 = (np.linalg.inv(t_01)[:3, :3] @ (pts_w - t_01[:3, 3]).T).T
    rays0 = pts_c0 / np.linalg.norm(pts_c0, axis=1, keepdims=True)
    rays1 = pts_c1 / np.linalg.norm(pts_c1, axis=1, keepdims=True)

    if lens_kind == "ftheta_bw_14":
        cal = {
            "camera_model": "ftheta",
            "distortion_model": "ftheta",
            "distortion_coefficients": [
                962.0,
                542.0,
                1924.0,
                1084.0,
                0.0,
                1.0 / 620.0,
                -2e-8,
                0.0,
                0.0,
                0.0,
                1.0,
                1.002,
                0.001,
                -0.001,
            ],
            "fx_px": 620.0,
            "fy_px": 620.0,
            "cx_px": 962.0,
            "cy_px": 542.0,
            "width_px": 1924,
            "height_px": 1084,
        }
        aff = resize_and_center_crop_affine_np((1080, 1920), (540, 960)) @ np.array(
            [[1.0, 0.0, -0.25], [0.0, 1.0, -0.25], [0.0, 0.0, 1.0]], dtype=np.float64
        )
    elif lens_kind == "ftheta_fw_11":
        cal = {
            "camera_model": "ftheta",
            "distortion_model": "ftheta",
            "distortion_coefficients": [960.0, 540.0, 1920.0, 1080.0, 0.0, 600.0, -8.0, 0.0, 0.0, 0.0, 0.0],
            "fx_px": 600.0,
            "fy_px": 600.0,
            "cx_px": 960.0,
            "cy_px": 540.0,
            "width_px": 1920,
            "height_px": 1080,
        }
        aff = resize_and_center_crop_affine_np((1080, 1920), (540, 960))
    elif lens_kind == "pinhole_opencv5":
        cal = {
            "camera_model": "pinhole",
            "distortion_model": "opencv",
            "distortion_coefficients": [-0.08, 0.015, 0.0005, -0.0004, 0.0],
            "fx_px": 700.0,
            "fy_px": 710.0,
            "cx_px": 640.0,
            "cy_px": 360.0,
            "width_px": 1280,
            "height_px": 720,
        }
        aff = resize_and_center_crop_affine_np((720, 1280), (540, 960))
    else:
        cal = {
            "camera_model": "fisheye",
            "distortion_model": "equidistant",
            "distortion_coefficients": [0.02, -0.003, 0.0001, 0.0],
            "fx_px": 520.0,
            "fy_px": 520.0,
            "cx_px": 640.0,
            "cy_px": 360.0,
            "width_px": 1280,
            "height_px": 720,
        }
        aff = resize_and_center_crop_affine_np((720, 1280), (540, 960))

    cal_pts0 = _project_rays_to_calibration(rays0, cal)
    cal_pts1 = _project_rays_to_calibration(rays1, cal)
    ones = np.ones((len(pts_w), 1), dtype=np.float64)
    obs0 = (np.hstack([cal_pts0, ones]) @ aff.T)[:, :2]
    obs1 = (np.hstack([cal_pts1, ones]) @ aff.T)[:, :2]

    target = IdealPinholeTarget(fov_x_deg=120.0, width=960, height=540)
    rect = rectify_pair_correspondences(
        [
            FrameMatchSlice(frame_index=0, kp0=obs0[:45], kp1=obs1[:45]),
            FrameMatchSlice(frame_index=1, kp0=obs0[45:], kp1=obs1[45:]),
        ],
        calibration_0=cal,
        calibration_1=cal,
        output_from_calibration_0=aff,
        output_from_calibration_1=aff,
        target=target,
    )
    report = evaluate_pair_correspondences(
        camera_0="cam0",
        camera_1="cam1",
        rectified=rect,
        target=target,
        T_0_from_1=t_01,
        include_per_frame_errors=True,
    )
    assert report["status"] == "scored"
    assert report["requested_rig_sampson"]["scored_matches"] == report["fitted_sampson"]["scored_matches"] == 90
    assert len(report["per_frame_counts"]) == 2
    assert len(report["requested_rig_sampson"]["per_frame_errors"]) == 2
    assert report["requested_rig_sampson"]["mean_px"] < 1e-4
    assert report["fitted_sampson"]["mean_px"] < 1e-4
    assert abs(report["adherence_gap_mean_px"]) < 1e-4


def test_benchmark2_rig_drift_vs_benchmark3_correspondence_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.setitem(sys.modules, "av", None)

    target = IdealPinholeTarget(fov_x_deg=120.0, width=960, height=540)
    cal = {
        "camera_model": "pinhole",
        "distortion_model": "none",
        "distortion_coefficients": [],
        "fx_px": target.fx,
        "fy_px": target.fy,
        "cx_px": target.cx,
        "cy_px": target.cy,
        "width_px": target.width,
        "height_px": target.height,
    }
    pts_w = _make_3d_scene_points(seed=23, n=120)

    t_gen = np.eye(4, dtype=np.float64)
    t_gen[:3, :3] = _rotation_y(-20.0)
    t_gen[:3, 3] = [0.85, 0.65, 0.0]

    t_req = np.eye(4, dtype=np.float64)
    t_req[:3, 3] = [0.50, 0.0, 0.0]

    pts_c0 = pts_w
    pts_c1 = (np.linalg.inv(t_gen)[:3, :3] @ (pts_w - t_gen[:3, 3]).T).T
    obs0 = _project_rays_to_calibration(pts_c0 / np.linalg.norm(pts_c0, axis=1, keepdims=True), cal)
    obs1 = _project_rays_to_calibration(pts_c1 / np.linalg.norm(pts_c1, axis=1, keepdims=True), cal)

    rect_drift = rectify_pair_correspondences(
        [FrameMatchSlice(frame_index=0, kp0=obs0, kp1=obs1)],
        calibration_0=cal,
        calibration_1=cal,
        output_from_calibration_0=np.eye(3),
        output_from_calibration_1=np.eye(3),
        target=target,
    )
    rep_drift = evaluate_pair_correspondences(
        camera_0="cam0",
        camera_1="cam1",
        rectified=rect_drift,
        target=target,
        T_0_from_1=t_req,
    )
    assert rep_drift["status"] == "scored"
    assert rep_drift["fitted_sampson"]["mean_px"] < 1e-4
    assert rep_drift["requested_rig_sampson"]["mean_px"] > 10.0
    assert rep_drift["adherence_gap_mean_px"] > 10.0

    rng = np.random.Generator(np.random.PCG64(99))
    obs1_noisy = obs1 + rng.normal(0.0, 12.0, size=obs1.shape)
    rect_noisy = rectify_pair_correspondences(
        [FrameMatchSlice(frame_index=0, kp0=obs0, kp1=obs1_noisy)],
        calibration_0=cal,
        calibration_1=cal,
        output_from_calibration_0=np.eye(3),
        output_from_calibration_1=np.eye(3),
        target=target,
    )
    rep_noisy = evaluate_pair_correspondences(
        camera_0="cam0",
        camera_1="cam1",
        rectified=rect_noisy,
        target=target,
        T_0_from_1=t_gen,
        ransac_threshold_px=25.0,
    )
    assert rep_noisy["status"] == "scored"
    assert rep_noisy["requested_rig_sampson"]["mean_px"] > 5.0
    assert rep_noisy["fitted_sampson"]["mean_px"] > 5.0
    assert 0.5 < rep_noisy["adherence_ratio_mean"] < 2.0


def test_rev5_64point_benchmark_and_single_epipole_mixed_row_regression() -> None:
    target = IdealPinholeTarget(fov_x_deg=120.0, width=960, height=540)
    k_mat = target.intrinsic_matrix
    cal = {
        "camera_model": "pinhole",
        "distortion_model": "none",
        "distortion_coefficients": [],
        "fx_px": target.fx,
        "fy_px": target.fy,
        "cx_px": target.cx,
        "cy_px": target.cy,
        "width_px": target.width,
        "height_px": target.height,
    }

    # Deterministic 4x4x4 3D lattice (64 noncoplanar points, matching Rev 5 synthetic check).
    xs = np.linspace(-1.0, 1.0, 4)
    ys = np.linspace(-0.7, 0.7, 4)
    zs = np.linspace(2.0, 6.0, 4)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts_64 = np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)])

    t_half = np.eye(4, dtype=np.float64)
    t_half[0, 3] = 0.5
    t_double = np.eye(4, dtype=np.float64)
    t_double[0, 3] = 1.0
    t_shifted = np.eye(4, dtype=np.float64)
    t_shifted[:3, 3] = [0.5, 0.1, 0.0]

    u0 = (k_mat @ (pts_64 / pts_64[:, 2:3]).T).T[:, :2]
    u1_half = (k_mat @ ((pts_64 - t_half[:3, 3]) / pts_64[:, 2:3]).T).T[:, :2]
    u1_shifted = (k_mat @ ((pts_64 - t_shifted[:3, 3]) / pts_64[:, 2:3]).T).T[:, :2]

    rect_exact = rectify_pair_correspondences(
        [FrameMatchSlice(frame_index=0, kp0=u0, kp1=u1_half)],
        calibration_0=cal,
        calibration_1=cal,
        output_from_calibration_0=np.eye(3),
        output_from_calibration_1=np.eye(3),
        target=target,
    )
    # 0.5 m exact match AND 1.0 m (2x overall scale invariance) both yield exact 0.0 px requested error!
    rep_half = evaluate_pair_correspondences(
        camera_0="c0", camera_1="c1", rectified=rect_exact, target=target, T_0_from_1=t_half
    )
    rep_double = evaluate_pair_correspondences(
        camera_0="c0", camera_1="c1", rectified=rect_exact, target=target, T_0_from_1=t_double
    )
    assert rep_half["status"] == "scored" and rep_double["status"] == "scored"
    assert rep_half["requested_rig_sampson"]["mean_px"] < 1e-12
    assert rep_double["requested_rig_sampson"]["mean_px"] < 1e-12

    # +0.1 m vertical shift: fitted error < 1e-6 px while requested error detects multi-pixel shift!
    rect_shift = rectify_pair_correspondences(
        [FrameMatchSlice(frame_index=0, kp0=u0, kp1=u1_shifted)],
        calibration_0=cal,
        calibration_1=cal,
        output_from_calibration_0=np.eye(3),
        output_from_calibration_1=np.eye(3),
        target=target,
    )
    rep_shift = evaluate_pair_correspondences(
        camera_0="c0", camera_1="c1", rectified=rect_shift, target=target, T_0_from_1=t_half
    )
    assert rep_shift["status"] == "scored"
    assert rep_shift["fitted_sampson"]["mean_px"] < 1e-6
    assert rep_shift["requested_rig_sampson"]["mean_px"] > 5.0

    # Mixed-row epipole regression (Codex Finding 2):
    # Forward Z-baseline requested rig + 64 horizontal-rig matches + 1 center match at (cx, cy) (the requested epipole).
    # Must mark requested_rig and the pair unscorable with epipole_zero_gradient, NEVER scoring 64 vs 65 matches!
    t_forward_z = np.eye(4, dtype=np.float64)
    t_forward_z[2, 3] = 0.5
    u0_65 = np.vstack([u0, [[target.cx, target.cy]]])
    u1_65 = np.vstack([u1_half, [[target.cx, target.cy]]])
    rect_65 = rectify_pair_correspondences(
        [FrameMatchSlice(frame_index=0, kp0=u0_65, kp1=u1_65)],
        calibration_0=cal,
        calibration_1=cal,
        output_from_calibration_0=np.eye(3),
        output_from_calibration_1=np.eye(3),
        target=target,
    )
    rep_mixed_ep = evaluate_pair_correspondences(
        camera_0="c0",
        camera_1="c1",
        rectified=rect_65,
        target=target,
        T_0_from_1=t_forward_z,
    )
    assert rep_mixed_ep["status"] == "unscorable"
    assert rep_mixed_ep["requested_rig_status"] == "epipole_zero_gradient"
    assert "epipole_zero_gradient" in rep_mixed_ep["unscorable_reasons"]
    assert rep_mixed_ep["requested_rig_sampson"] is None


def test_ransac_8_14_15_boundaries_dedup_planar_and_tall_2500() -> None:
    target = IdealPinholeTarget(fov_x_deg=120.0, width=960, height=540)
    k_mat = target.intrinsic_matrix
    cal = {
        "camera_model": "pinhole",
        "distortion_model": "none",
        "distortion_coefficients": [],
        "fx_px": target.fx,
        "fy_px": target.fy,
        "cx_px": target.cx,
        "cy_px": target.cy,
        "width_px": target.width,
        "height_px": target.height,
    }
    t_01 = np.eye(4, dtype=np.float64)
    t_01[0, 3] = 0.8

    # 1. Valid 8-, 14-, and 15-match fixtures all score cleanly under default min_matches=8, min_inliers=8!
    for n_pts in (8, 14, 15):
        pts = _make_3d_scene_points(seed=100 + n_pts, n=n_pts)
        pts1 = pts - t_01[:3, 3]
        u0 = (k_mat @ (pts / pts[:, 2:3]).T).T[:, :2]
        u1 = (k_mat @ (pts1 / pts1[:, 2:3]).T).T[:, :2]
        rect_n = rectify_pair_correspondences(
            [FrameMatchSlice(frame_index=0, kp0=u0, kp1=u1)],
            calibration_0=cal,
            calibration_1=cal,
            output_from_calibration_0=np.eye(3),
            output_from_calibration_1=np.eye(3),
            target=target,
        )
        rep_n = evaluate_pair_correspondences(
            camera_0="c0",
            camera_1="c1",
            rectified=rect_n,
            target=target,
            T_0_from_1=t_01,
        )
        assert rep_n["status"] == "scored", f"Expected n={n_pts} to score, got {rep_n}"
        assert rep_n["eligible_matches"] == n_pts
        assert rep_n["requested_rig_sampson"]["mean_px"] < 1e-6
        assert rep_n["fitted_sampson"]["mean_px"] < 1e-6

    # 2. Distance-based deduplication across a 1e-3 bin boundary (0.00002 px apart straddling x = 100.00100)!
    p0_boundary = np.array(
        [
            [100.00099, 200.00099],
            [100.00101, 200.00101],  # Euclidean distance sqrt(2)*2e-5 ~= 2.83e-5 <= 1e-3 -> merged!
            [100.00220, 200.00099],  # Distance 1.21e-3 > 1e-3 -> kept!
        ],
        dtype=np.float64,
    )
    uniq = _deduplicate_correspondences(p0_boundary, p0_boundary, tol_px=1e-3)
    assert uniq.tolist() == [0, 2]

    # 3. Duplicate-heavy population (6 unique points repeated 5x -> 30 raw, U=6 < 8 -> insufficient_unique_matches).
    pts_6 = _make_3d_scene_points(seed=55, n=6)
    pts_6_1 = pts_6 - t_01[:3, 3]
    u0_6 = np.repeat((k_mat @ (pts_6 / pts_6[:, 2:3]).T).T[:, :2], 5, axis=0)
    u1_6 = np.repeat((k_mat @ (pts_6_1 / pts_6_1[:, 2:3]).T).T[:, :2], 5, axis=0)
    fit_dup = fit_fundamental_ransac(u0_6, u1_6, k_mat, ransac_seed=0)
    assert fit_dup.status == "insufficient_unique_matches"

    # 4. Exact planar z = 3.0 scene -> underdetermined_planar_or_collinear_fit with sigma8/sigma1 < 1e-15.
    rng = np.random.Generator(np.random.PCG64(123))
    xy = rng.uniform(-2.5, 2.5, size=(60, 2))
    pts_plane = np.column_stack([xy[:, 0], xy[:, 1], np.full(60, 3.0)])
    pts_plane_1 = pts_plane - t_01[:3, 3]
    u0_pl = (k_mat @ (pts_plane / pts_plane[:, 2:3]).T).T[:, :2]
    u1_pl = (k_mat @ (pts_plane_1 / pts_plane_1[:, 2:3]).T).T[:, :2]
    fit_plane = fit_fundamental_ransac(u0_pl, u1_pl, k_mat, ransac_seed=0)
    assert fit_plane.status == "underdetermined_planar_or_collinear_fit"
    assert fit_plane.design_sigma8_over_sigma1 is not None and fit_plane.design_sigma8_over_sigma1 < 1e-15

    # 5. Tiny-probability log1p stopping (U=2500, K_u=8 -> p_good ~ 2.67e-23 clamps cleanly to 1000).
    assert _compute_ransac_needed_iters(2500, 8, ransac_confidence=0.99, max_iters_cap=1000) == 1000

    # 6. Tall consensus (U=2500 unique inliers) + extreme F scale invariance (1e250 / 1e-250).
    pts_2500 = _make_3d_scene_points(seed=77, n=2500)
    pts_2500_1 = pts_2500 - t_01[:3, 3]
    u0_tall = (k_mat @ (pts_2500 / pts_2500[:, 2:3]).T).T[:, :2]
    u1_tall = (k_mat @ (pts_2500_1 / pts_2500_1[:, 2:3]).T).T[:, :2]
    fit_a = fit_fundamental_ransac(u0_tall, u1_tall, k_mat, ransac_seed=42)
    fit_b = fit_fundamental_ransac(u0_tall, u1_tall, k_mat, ransac_seed=42)
    assert fit_a.status == "ok" and fit_a.fundamental is not None and fit_b.fundamental is not None
    assert fit_a.unique_inlier_matches == 2500
    assert np.allclose(fit_a.fundamental, fit_b.fundamental, atol=0.0, rtol=0.0)

    f_true, _, err_f = fundamental_from_calibration(k_mat, k_mat, t_01)
    assert err_f is None and f_true is not None
    errs_base, code_base = compute_sampson_pixel_errors(f_true, u0_tall[:10], u1_tall[:10], k_mat)
    errs_huge, code_huge = compute_sampson_pixel_errors(f_true * 1e250, u0_tall[:10], u1_tall[:10], k_mat)
    errs_tiny, code_tiny = compute_sampson_pixel_errors(f_true * 1e-250, u0_tall[:10], u1_tall[:10], k_mat)
    assert code_base is None and code_huge is None and code_tiny is None
    assert errs_base is not None and errs_huge is not None and errs_tiny is not None
    assert np.all(errs_base < 1e-11)
    assert np.allclose(errs_base, errs_huge, atol=1e-13)
    assert np.allclose(errs_base, errs_tiny, atol=1e-13)

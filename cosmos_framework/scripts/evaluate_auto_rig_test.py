# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""L0 CPU end-to-end tests for CLI, native SampleOutputs, replay fidelity, sync, grid video, and doctor."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.evaluation.auto_rig.correspondences import (
    CORRESPONDENCE_SCHEMA_VERSION,
    _DecodedFrame,
    _DecodedViewStream,
    _synchronize_decoded_streams,
)
from cosmos_framework.evaluation.auto_rig.rig import resize_and_center_crop_affine_np
from cosmos_framework.evaluation.auto_rig.sampson import IdealPinholeTarget
from cosmos_framework.scripts.evaluate_auto_rig import run_cli

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _write_pinhole_rig(path: Path, *, width: int = 960, height: int = 540, in_media: bool = True) -> IdealPinholeTarget:
    target = IdealPinholeTarget(fov_x_deg=120.0, width=width, height=height)
    t0 = np.eye(4, dtype=np.float64)
    t1 = np.eye(4, dtype=np.float64)
    t1[0, 3] = 0.65
    payload = {
        "calibration_in_media_domain": in_media,
        "cameras": {
            "cam0": {
                "camera_model": "pinhole",
                "distortion_model": "none",
                "fx": target.fx,
                "fy": target.fy,
                "cx": target.cx,
                "cy": target.cy,
                "width": width,
                "height": height,
                "camera_to_rig": t0.tolist(),
            },
            "cam1": {
                "camera_model": "pinhole",
                "distortion_model": "none",
                "fx": target.fx,
                "fy": target.fy,
                "cx": target.cx,
                "cy": target.cy,
                "width": width,
                "height": height,
                "camera_to_rig": t1.tolist(),
            },
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return target


def _make_synthetic_matches(
    target: IdealPinholeTarget, baseline_x: float = 0.65, n: int = 50, seed: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(seed))
    pts = np.column_stack(
        [
            rng.uniform(-2.5, 2.5, size=n),
            rng.uniform(-1.5, 1.5, size=n),
            rng.uniform(4.0, 14.0, size=n),
        ]
    )
    k_mat = target.intrinsic_matrix
    pts1 = pts - np.array([baseline_x, 0.0, 0.0])
    kp0 = (k_mat @ (pts / pts[:, 2:3]).T).T[:, :2]
    kp1 = (k_mat @ (pts1 / pts1[:, 2:3]).T).T[:, :2]
    return kp0, kp1


def _tar_bytes(members: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, arr in members.items():
            abuf = io.BytesIO()
            np.save(abuf, arr)
            raw = abuf.getvalue()
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


def test_saved_config_thresholds_snapshot_subset_pairs_and_npz_json_npz_replay(tmp_path: Path) -> None:
    # 3-camera 1-frame RDS-HQ tar rig: cam_a & cam_b have media_size + 12 matches; cam_c has unresolved mapping!
    coeffs = np.array(
        [480.0, 270.0, 960.0, 540.0, 0.0, 1.0 / 277.1281292110204, 0.0, 0.0, 0.0, 0.0, 1.0],
        dtype=np.float64,
    )
    coeffs_unres = np.array(
        [1924.0, 1084.0, 3848.0, 2168.0, 0.0, 1.0 / 1800.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        dtype=np.float64,
    )
    ftheta_p = tmp_path / "rig.ftheta.tar"
    ftheta_p.write_bytes(
        _tar_bytes(
            {
                "clip.ftheta_intrinsic.camera_a.npy": coeffs,
                "clip.ftheta_intrinsic.camera_b.npy": coeffs,
                "clip.ftheta_intrinsic.camera_c.npy": coeffs_unres,
            }
        )
    )
    p_a = np.eye(4, dtype=np.float64)
    p_b = np.eye(4, dtype=np.float64)
    p_b[0, 3] = 0.65
    p_c = np.eye(4, dtype=np.float64)
    p_c[0, 3] = -0.65
    pose_p = tmp_path / "rig.pose.tar"
    pose_p.write_bytes(
        _tar_bytes(
            {
                "clip.000000.pose.camera_a.npy": p_a,
                "clip.000000.pose.camera_b.npy": p_b,
                "clip.000000.pose.camera_c.npy": p_c,
            }
        )
    )

    # Generate 12 noiseless matches in 960x540 ftheta pixels + 1 NaN row (raw=13, dropped_nonfinite=1, eligible=12).
    rng = np.random.Generator(np.random.PCG64(19))
    pts = np.column_stack([rng.uniform(-1.8, 1.8, 12), rng.uniform(-1.0, 1.0, 12), rng.uniform(4.5, 12.0, 12)])
    focal = 277.1281292110204

    def _proj_ft(p3d: np.ndarray) -> np.ndarray:
        rays = p3d / np.linalg.norm(p3d, axis=1, keepdims=True)
        r_xy = np.hypot(rays[:, 0], rays[:, 1])
        theta = np.arctan2(r_xy, rays[:, 2])
        r_px = theta * focal
        s = np.where(r_xy > 1e-12, r_px / r_xy, 0.0)
        return np.column_stack([rays[:, 0] * s + 480.0, rays[:, 1] * s + 270.0])

    kp0_12 = _proj_ft(pts)
    kp1_12 = _proj_ft(pts - np.array([0.65, 0.0, 0.0]))
    kp0_init = np.vstack([kp0_12, [[float("nan"), 1.0]]])
    kp1_init = np.vstack([kp1_12, [[2.0, 3.0]]])

    # Initial NPZ with 2 explicit subset pairs: (camera_a, camera_b) scored + (camera_a, camera_c) unresolved affine!
    # Notice camera_b:camera_c is deliberately omitted to verify replay preserves saved subset pairs.
    init_npz = tmp_path / "init.npz"
    init_meta = {
        "schema_version": CORRESPONDENCE_SCHEMA_VERSION,
        "sample_id": "snap_12",
        "matcher": "external",
        "frame_sync_used": "pts_strict",
        "evaluation_config": {},
        "views": {
            "camera_a": {
                "camera_id": "camera_a",
                "image_size": [960, 540],
                "output_from_calibration": np.eye(3).tolist(),
            },
            "camera_b": {
                "camera_id": "camera_b",
                "image_size": [960, 540],
                "output_from_calibration": np.eye(3).tolist(),
            },
            "camera_c": {
                "camera_id": "camera_c",
                "image_size": [960, 540],
                "output_from_calibration": None,
                "affine_unscorable_reason": "unresolved_calibration_to_output_mapping",
            },
        },
        "pairs": [
            {
                "camera_0": "camera_a",
                "camera_1": "camera_b",
                "frames": [{"frame_index": 0, "array_prefix": "p0_f0", "pre_dropped_nonfinite_matches": 0}],
            },
            {
                "camera_0": "camera_a",
                "camera_1": "camera_c",
                "frames": [{"frame_index": 0, "array_prefix": "p1_f0", "pre_dropped_nonfinite_matches": 0}],
            },
        ],
    }
    np.savez_compressed(
        init_npz,
        metadata_json=np.array(json.dumps(init_meta)),
        p0_f0_kp0=kp0_init,
        p0_f0_kp1=kp1_init,
        p1_f0_kp0=np.empty((0, 2), dtype=np.float64),
        p1_f0_kp1=np.empty((0, 2), dtype=np.float64),
    )

    gen1_json = tmp_path / "gen1.json"
    gen2_npz = tmp_path / "gen2.npz"
    rep1_p = tmp_path / "rep1.json"
    rep2_p = tmp_path / "rep2.json"
    rep3_p = tmp_path / "rep3.json"

    # Run 1 sets --min-matches 10 --min-inliers 10 --pose-rig-mode single_frame_snapshot and exports gen1.json.
    assert (
        run_cli(
            [
                "--correspondences",
                str(init_npz),
                "--ftheta-tar",
                str(ftheta_p),
                "--pose-tar",
                str(pose_p),
                "--min-matches",
                "10",
                "--min-inliers",
                "10",
                "--pose-rig-mode",
                "single_frame_snapshot",
                "--save-correspondences",
                str(gen1_json),
                "--output-json",
                str(rep1_p),
                "--quiet",
            ]
        )
        == 0
    )

    # Plain replay (Run 2 -> gen2.npz, and Run 3 on gen2.npz) passes ZERO threshold / pose-mode / pair flags!
    assert (
        run_cli(
            [
                "--correspondences",
                str(gen1_json),
                "--ftheta-tar",
                str(ftheta_p),
                "--pose-tar",
                str(pose_p),
                "--save-correspondences",
                str(gen2_npz),
                "--output-json",
                str(rep2_p),
                "--quiet",
            ]
        )
        == 0
    )
    assert (
        run_cli(
            [
                "--correspondences",
                str(gen2_npz),
                "--ftheta-tar",
                str(ftheta_p),
                "--pose-tar",
                str(pose_p),
                "--output-json",
                str(rep3_p),
                "--quiet",
            ]
        )
        == 0
    )

    r1 = json.loads(rep1_p.read_text(encoding="utf-8"))
    r2 = json.loads(rep2_p.read_text(encoding="utf-8"))
    r3 = json.loads(rep3_p.read_text(encoding="utf-8"))
    for rep in (r1, r2, r3):
        assert rep["evaluation_config"]["min_matches"] == 10
        assert rep["evaluation_config"]["pose_rig_mode"] == "single_frame_snapshot"
        assert [p["pair_id"] for p in rep["pairs"]] == ["camera_a__camera_b", "camera_a__camera_c"]
        p_ab, p_ac = rep["pairs"]
        assert p_ab["status"] == "scored"
        assert p_ab["raw_matches"] == 13
        assert p_ab["dropped_nonfinite_matches"] == 1
        assert p_ab["eligible_matches"] == 12
        assert p_ac["status"] == "unscorable"
        assert p_ac["unscorable_reasons"] == ["unresolved_calibration_to_output_mapping"]
        assert rep["views"]["camera_c"]["output_from_calibration"] is None
    assert r1["pairs"][0]["requested_rig_sampson"] == r3["pairs"][0]["requested_rig_sampson"]
    assert r1["pairs"][0]["fitted_sampson"] == r3["pairs"][0]["fitted_sampson"]

    # Double-stride guard still rejects --frame-stride != 1 without --reslice-correspondences.
    assert (
        run_cli(
            [
                "--correspondences",
                str(gen2_npz),
                "--ftheta-tar",
                str(ftheta_p),
                "--pose-tar",
                str(pose_p),
                "--frame-stride",
                "2",
                "--quiet",
            ]
        )
        == 1
    )


def test_strict_pts_pairwise_tolerance_2view_and_3view() -> None:
    dummy = np.zeros((16, 16), dtype=np.uint8)

    def _stream(cid: str, pts_list: list[float | None], fps: float = 25.0) -> _DecodedViewStream:
        return _DecodedViewStream(
            camera_id=cid,
            width=16,
            height=16,
            source_kind="mp4",
            source_path=f"{cid}.mp4",
            nominal_fps=fps,
            frames=tuple(_DecodedFrame(gray=dummy, pts_sec=t, frame_id=str(i)) for i, t in enumerate(pts_list)),
        )

    # 1. Explicit 10 ms tolerance: 9.5 ms passes, 10.5 ms and 15 ms (which has 7.5 ms mean deviation!) BOTH fail!
    mode_ok, _ = _synchronize_decoded_streams(
        {"c0": _stream("c0", [0.0, 0.04]), "c1": _stream("c1", [0.0095, 0.0495])},
        frame_sync="pts_strict",
        pts_tolerance_sec=0.010,
        start_offsets_sec={},
        frame_stride=1,
        max_frames=None,
    )
    assert mode_ok == "pts_strict"

    for bad_dt in (0.0105, 0.015):
        with pytest.raises(ValueError, match="PTS synchronization mismatch"):
            _synchronize_decoded_streams(
                {"c0": _stream("c0", [0.0, 0.04]), "c1": _stream("c1", [bad_dt, 0.04 + bad_dt])},
                frame_sync="pts_strict",
                pts_tolerance_sec=0.010,
                start_offsets_sec={},
                frame_stride=1,
                max_frames=None,
            )

    # 2. Three-view case: [0.0, 0.006, 0.012] has max deviation from mean = 6 ms <= 10 ms,
    #    but pairwise spread = 12 ms > 10 ms -> MUST fail!
    with pytest.raises(ValueError, match="PTS synchronization mismatch"):
        _synchronize_decoded_streams(
            {
                "c0": _stream("c0", [0.0, 0.04]),
                "c1": _stream("c1", [0.006, 0.046]),
                "c2": _stream("c2", [0.012, 0.052]),
            },
            frame_sync="pts_strict",
            pts_tolerance_sec=0.010,
            start_offsets_sec={},
            frame_stride=1,
            max_frames=None,
        )

    # 3. Default half-frame rule at 25 FPS (0.5 / 25 = 0.020 s): 19 ms passes, 21 ms fails!
    _synchronize_decoded_streams(
        {"c0": _stream("c0", [0.0, 0.04], fps=25.0), "c1": _stream("c1", [0.019, 0.059], fps=25.0)},
        frame_sync="auto_strict",
        pts_tolerance_sec=None,
        start_offsets_sec={},
        frame_stride=1,
        max_frames=None,
    )
    with pytest.raises(ValueError, match="PTS synchronization mismatch"):
        _synchronize_decoded_streams(
            {"c0": _stream("c0", [0.0, 0.04], fps=25.0), "c1": _stream("c1", [0.021, 0.061], fps=25.0)},
            frame_sync="auto_strict",
            pts_tolerance_sec=None,
            start_offsets_sec={},
            frame_stride=1,
            max_frames=None,
        )

    # 4. Missing PTS rejected under pts_strict, accepted under index.
    with pytest.raises(ValueError, match="Missing or non-finite PTS"):
        _synchronize_decoded_streams(
            {"c0": _stream("c0", [0.0, 0.04]), "c1": _stream("c1", [None, None])},
            frame_sync="pts_strict",
            pts_tolerance_sec=None,
            start_offsets_sec={},
            frame_stride=1,
            max_frames=None,
        )


def _render_stereo_textured_pair(
    w: int, h: int, k_mat: np.ndarray, *, baseline_x: float = 0.65
) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    rng = np.random.Generator(np.random.PCG64(314))
    img0 = np.full((h, w), 128, dtype=np.uint8)
    img1 = np.full((h, w), 128, dtype=np.uint8)
    for _ in range(95):
        z = float(rng.uniform(3.5, 11.0))
        x = float(rng.uniform(-1.6, 2.2))
        y = float(rng.uniform(-1.0, 1.0))
        u0 = k_mat @ np.array([x / z, y / z, 1.0])
        u1 = k_mat @ np.array([(x - baseline_x) / z, y / z, 1.0])
        rad = int(rng.integers(6, 13))
        val = int(rng.integers(20, 240))
        c0_xy = (int(round(u0[0])), int(round(u0[1])))
        c1_xy = (int(round(u1[0])), int(round(u1[1])))
        if rad + 2 <= c0_xy[0] < w - rad - 2 and rad + 2 <= c0_xy[1] < h - rad - 2:
            if rad + 2 <= c1_xy[0] < w - rad - 2 and rad + 2 <= c1_xy[1] < h - rad - 2:
                cv2.circle(img0, c0_xy, rad, val, -1, lineType=cv2.LINE_AA)
                cv2.circle(img1, c1_xy, rad, val, -1, lineType=cv2.LINE_AA)
                cv2.rectangle(
                    img0,
                    (c0_xy[0] - rad // 2, c0_xy[1] - rad // 2),
                    (c0_xy[0] + 1, c0_xy[1] + 1),
                    255 - val,
                    -1,
                )
                cv2.rectangle(
                    img1,
                    (c1_xy[0] - rad // 2, c1_xy[1] - rad // 2),
                    (c1_xy[0] + 1, c1_xy[1] + 1),
                    255 - val,
                    -1,
                )
    return img0, img1


def _write_mp4(path: Path, frames_gray: list[np.ndarray], *, fps: float = 10.0) -> None:
    import cv2

    h, w = frames_gray[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h), True)
    for fr in frames_gray:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR))
    writer.release()


def test_native_sample_outputs_and_equal_size_mads_header_and_cli_modes(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")

    # 1. Native producer SampleOutputs schema (outputs[0].content.vision_files_by_camera + args.multiview.views[*].control_path)
    #    exercising equal-size 1924x1084 MADS declared mapping through the WSM control_path header route!
    out_w, out_h = 640, 360
    cal_w, cal_h = 1924, 1084
    focal = 960.0
    mads_aff = resize_and_center_crop_affine_np((cal_h, cal_w), (out_h, out_w)) @ np.array(
        [[1.0, 0.0, -0.25], [0.0, 1.0, -0.25], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    # Use small-angle linear ftheta (sin(theta)/theta -> 1 as coeff -> 0, or render in output crop space via mads_aff @ K_cal).
    # Render textured patches projected with exact ftheta 1924x1084 + mads_aff into 640x360 output videos!
    rng = np.random.Generator(np.random.PCG64(2026))
    vis0 = np.full((out_h, out_w), 128, dtype=np.uint8)
    vis1 = np.full((out_h, out_w), 128, dtype=np.uint8)
    for _ in range(110):
        p0 = np.array([rng.uniform(-2.0, 2.6), rng.uniform(-1.1, 1.1), rng.uniform(4.0, 11.0)])
        p1 = p0 - np.array([0.65, 0.0, 0.0])
        pts_obs = []
        for p in (p0, p1):
            ray = p / np.linalg.norm(p)
            r_xy = float(np.hypot(ray[0], ray[1]))
            theta = float(np.arctan2(r_xy, ray[2]))
            r_px = theta * focal
            s = r_px / r_xy if r_xy > 1e-12 else 0.0
            cal_uv = np.array([ray[0] * s + cal_w * 0.5, ray[1] * s + cal_h * 0.5, 1.0])
            obs_uv = mads_aff @ cal_uv
            pts_obs.append((int(round(obs_uv[0])), int(round(obs_uv[1]))))
        rad = int(rng.integers(6, 12))
        val = int(rng.integers(25, 235))
        (x0, y0), (x1, y1) = pts_obs
        if rad + 2 <= x0 < out_w - rad - 2 and rad + 2 <= y0 < out_h - rad - 2:
            if rad + 2 <= x1 < out_w - rad - 2 and rad + 2 <= y1 < out_h - rad - 2:
                for img, cx, cy in ((vis0, x0, y0), (vis1, x1, y1)):
                    cv2.circle(img, (cx, cy), rad, val, -1, lineType=cv2.LINE_AA)
                    cv2.rectangle(img, (cx - rad // 2, cy - rad // 2), (cx + 1, cy + 1), 255 - val, -1)

    sample_dir = tmp_path / "daytime_scene"
    wsm_dir = tmp_path / "wsm_sources"
    sample_dir.mkdir()
    wsm_dir.mkdir()

    v0_mp4 = sample_dir / "vision_view00_camera_front_wide_120fov.mp4"
    v1_mp4 = sample_dir / "vision_view01_camera_cross_left_120fov.mp4"
    _write_mp4(v0_mp4, [vis0, vis0])
    _write_mp4(v1_mp4, [vis1, vis1])

    # Saved output controls inside sample_dir have OUTPUT dimensions (640x360), while WSM source controls have 1924x1084!
    saved_ctrl0 = sample_dir / "control_view00_camera_front_wide_120fov.mp4"
    saved_ctrl1 = sample_dir / "control_view01_camera_cross_left_120fov.mp4"
    _write_mp4(saved_ctrl0, [np.zeros((out_h, out_w), dtype=np.uint8)])
    _write_mp4(saved_ctrl1, [np.zeros((out_h, out_w), dtype=np.uint8)])

    src_ctrl0 = wsm_dir / "wsm_front.mp4"
    src_ctrl1 = wsm_dir / "wsm_left.mp4"
    _write_mp4(src_ctrl0, [np.zeros((cal_h, cal_w), dtype=np.uint8)])
    _write_mp4(src_ctrl1, [np.zeros((cal_h, cal_w), dtype=np.uint8)])

    ft_coeffs = [cal_w * 0.5, cal_h * 0.5, float(cal_w), float(cal_h), 0.0, 1.0 / focal, 0.0, 0.0, 0.0, 0.0, 1.0]
    t0 = np.eye(4, dtype=np.float64)
    t1 = np.eye(4, dtype=np.float64)
    t1[0, 3] = 0.65
    rig_mads_p = tmp_path / "rig_mads.json"
    rig_mads_p.write_text(
        json.dumps(
            {
                "camera_front_wide_120fov": {"ftheta_intrinsics": ft_coeffs, "camera_to_vehicle": t0.tolist()},
                "camera_cross_left_120fov": {"ftheta_intrinsics": ft_coeffs, "camera_to_vehicle": t1.tolist()},
            }
        ),
        encoding="utf-8",
    )

    native_so_p = sample_dir / "sample_outputs.json"
    native_so_p.write_text(
        json.dumps(
            {
                "args": {
                    "name": "daytime_scene",
                    "multiview": {
                        "camera_keys": ["camera_front_wide_120fov", "camera_cross_left_120fov"],
                        "views": [
                            {"camera_key": "camera_front_wide_120fov", "control_path": str(src_ctrl0)},
                            {"camera_key": "camera_cross_left_120fov", "control_path": str(src_ctrl1)},
                        ],
                    },
                },
                "outputs": [
                    {
                        "content": {
                            "multiview_cameras": ["camera_front_wide_120fov", "camera_cross_left_120fov"],
                            "vision_files_by_camera": {
                                "camera_front_wide_120fov": [str(v0_mp4)],
                                "camera_cross_left_120fov": [str(v1_mp4)],
                            },
                            "control_files_by_camera": {
                                "camera_front_wide_120fov": [str(saved_ctrl0)],
                                "camera_cross_left_120fov": [str(saved_ctrl1)],
                            },
                        },
                        "files": [str(v0_mp4), str(v1_mp4), str(saved_ctrl0), str(saved_ctrl1)],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Doctor subcommand validates native SampleOutputs + WSM source control headers without matching!
    doc_rep_p = tmp_path / "doctor_report.json"
    assert (
        run_cli(
            [
                "doctor",
                "--sample-dir",
                str(sample_dir),
                "--rig",
                str(rig_mads_p),
                "--media-mapping",
                "mads_rdshq_full_frame_v1",
                "--frame-sync",
                "index",
                "--output-json",
                str(doc_rep_p),
                "--quiet",
            ]
        )
        == 0
    )
    doc_rep = json.loads(doc_rep_p.read_text(encoding="utf-8"))
    assert doc_rep["doctor_status"] == "ready"
    assert doc_rep["views"]["camera_front_wide_120fov"]["control_header_size"] == [1924, 1084]
    assert np.allclose(doc_rep["views"]["camera_front_wide_120fov"]["output_from_calibration"], mads_aff, atol=1e-12)

    # Score native SampleOutputs end-to-end via --sample-dir!
    native_rep_p = tmp_path / "native_score.json"
    assert (
        run_cli(
            [
                "--sample-dir",
                str(sample_dir),
                "--rig",
                str(rig_mads_p),
                "--media-mapping",
                "mads_rdshq_full_frame_v1",
                "--frame-sync",
                "index",
                "--output-json",
                str(native_rep_p),
                "--quiet",
            ]
        )
        == 0
    )
    native_rep = json.loads(native_rep_p.read_text(encoding="utf-8"))
    assert native_rep["sample_status"] == "scored"
    assert native_rep["matcher"] == "sift"
    assert np.allclose(native_rep["views"]["camera_front_wide_120fov"]["output_from_calibration"], mads_aff, atol=1e-12)
    assert native_rep["pairs"][0]["requested_rig_sampson"]["median_px"] < 1.0
    assert native_rep["pairs"][0]["fitted_sampson"]["median_px"] < 1.0
    assert abs(native_rep["pairs"][0]["adherence_gap_mean_px"]) < 1.5

    # Conflicting vision_path + saved control_files_by_camera when args.multiview.views[*].control_path is None:
    # MUST mark unresolved_calibration_to_output_mapping (exit 2), NEVER substituting vision_path or saved controls!
    no_src_dir = tmp_path / "no_src_ctrl"
    no_src_dir.mkdir()
    (no_src_dir / "sample_outputs.json").write_text(
        json.dumps(
            {
                "args": {
                    "name": "no_src_ctrl",
                    "multiview": {
                        "camera_keys": ["camera_front_wide_120fov", "camera_cross_left_120fov"],
                        "views": [
                            {
                                "camera_key": "camera_front_wide_120fov",
                                "vision_path": str(v0_mp4),
                                "control_path": None,
                            },
                            {
                                "camera_key": "camera_cross_left_120fov",
                                "vision_path": str(v1_mp4),
                                "control_path": None,
                            },
                        ],
                    },
                },
                "outputs": [
                    {
                        "content": {
                            "multiview_cameras": ["camera_front_wide_120fov", "camera_cross_left_120fov"],
                            "vision_files_by_camera": {
                                "camera_front_wide_120fov": [str(v0_mp4)],
                                "camera_cross_left_120fov": [str(v1_mp4)],
                            },
                            "control_files_by_camera": {
                                "camera_front_wide_120fov": [str(saved_ctrl0)],
                                "camera_cross_left_120fov": [str(saved_ctrl1)],
                            },
                        }
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    no_src_rep_p = tmp_path / "no_src_rep.json"
    assert (
        run_cli(
            [
                "--sample-dir",
                str(no_src_dir),
                "--rig",
                str(rig_mads_p),
                "--frame-sync",
                "index",
                "--output-json",
                str(no_src_rep_p),
                "--quiet",
            ]
        )
        == 2
    )
    no_src_rep = json.loads(no_src_rep_p.read_text(encoding="utf-8"))
    assert no_src_rep["pairs"][0]["unscorable_reasons"] == ["unresolved_calibration_to_output_mapping"]

    # 2. --views-map + ORB matcher AND equal-tile --grid-video!
    pin_w, pin_h = 480, 320
    pin_rig_p = tmp_path / "pin_rig.json"
    pin_target = _write_pinhole_rig(pin_rig_p, width=pin_w, height=pin_h, in_media=True)
    img0, img1 = _render_stereo_textured_pair(pin_w, pin_h, pin_target.intrinsic_matrix)
    dir0 = tmp_path / "orb_v0"
    dir1 = tmp_path / "orb_v1"
    dir0.mkdir()
    dir1.mkdir()
    cv2.imwrite(str(dir0 / "0000.png"), img0)
    cv2.imwrite(str(dir1 / "0000.png"), img1)
    vmap_p = tmp_path / "views_map.json"
    vmap_p.write_text(json.dumps({"cam0": str(dir0), "cam1": str(dir1)}), encoding="utf-8")

    orb_rep_p = tmp_path / "orb_rep.json"
    assert (
        run_cli(
            [
                "--views-map",
                str(vmap_p),
                "--rig",
                str(pin_rig_p),
                "--matcher",
                "orb",
                "--output-json",
                str(orb_rep_p),
                "--quiet",
            ]
        )
        == 0
    )
    assert json.loads(orb_rep_p.read_text(encoding="utf-8"))["sample_status"] == "scored"

    grid_mp4 = tmp_path / "grid_1x2.mp4"
    _write_mp4(grid_mp4, [np.hstack([img0, img1])])
    grid_rep_p = tmp_path / "grid_rep.json"
    assert (
        run_cli(
            [
                "--grid-video",
                str(grid_mp4),
                "--grid-layout",
                "1x2",
                "--grid-cameras",
                "cam0,cam1",
                "--rig",
                str(pin_rig_p),
                "--frame-sync",
                "index",
                "--output-json",
                str(grid_rep_p),
                "--quiet",
            ]
        )
        == 0
    )
    assert json.loads(grid_rep_p.read_text(encoding="utf-8"))["sample_status"] == "scored"


def test_manifest_aggregation_and_exit_codes(tmp_path: Path) -> None:
    rig_scored_p = tmp_path / "rig_scored.json"
    target = _write_pinhole_rig(rig_scored_p, width=960, height=540, in_media=True)
    rig_unresolved_p = tmp_path / "rig_unresolved.json"
    _write_pinhole_rig(rig_unresolved_p, width=3848, height=2168, in_media=False)

    rig_nonoverlap_p = tmp_path / "rig_nonoverlap.json"
    t_back = np.diag([-1.0, 1.0, -1.0, 1.0])
    rig_nonoverlap_p.write_text(
        json.dumps(
            {
                "calibration_in_media_domain": True,
                "cameras": {
                    "cam0": {
                        "camera_model": "pinhole",
                        "fx": 800.0,
                        "fy": 800.0,
                        "width": 640,
                        "height": 480,
                        "camera_to_rig": np.eye(4).tolist(),
                    },
                    "cam1": {
                        "camera_model": "pinhole",
                        "fx": 800.0,
                        "fy": 800.0,
                        "width": 640,
                        "height": 480,
                        "camera_to_rig": t_back.tolist(),
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    kp0, kp1 = _make_synthetic_matches(target, n=45, seed=9)
    corr_ok = tmp_path / "corr_ok.json"
    corr_ok.write_text(
        json.dumps(
            {
                "schema_version": CORRESPONDENCE_SCHEMA_VERSION,
                "sample_id": "s_ok",
                "views": {
                    "cam0": {"camera_id": "cam0", "image_size": [960, 540]},
                    "cam1": {"camera_id": "cam1", "image_size": [960, 540]},
                },
                "pairs": [
                    {
                        "camera_0": "cam0",
                        "camera_1": "cam1",
                        "frames": [{"frame_index": 0, "kp0": kp0.tolist(), "kp1": kp1.tolist()}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    corr_640 = tmp_path / "corr_640.json"
    corr_640.write_text(
        json.dumps(
            {
                "schema_version": CORRESPONDENCE_SCHEMA_VERSION,
                "sample_id": "s_no_overlap",
                "views": {
                    "cam0": {"camera_id": "cam0", "image_size": [640, 480]},
                    "cam1": {"camera_id": "cam1", "image_size": [640, 480]},
                },
                "pairs": [],
            }
        ),
        encoding="utf-8",
    )

    assert run_cli(["--correspondences", str(corr_ok), "--rig", str(rig_unresolved_p), "--quiet"]) == 2
    assert (
        run_cli(["--correspondences", str(corr_ok), "--rig", str(rig_unresolved_p), "--allow-unscorable", "--quiet"])
        == 0
    )

    manifest_p = tmp_path / "eval_manifest.jsonl"
    manifest_lines = [
        {"sample_id": "s1_scored", "correspondences": "corr_ok.json", "rig": "rig_scored.json"},
        {"sample_id": "s2_unscorable", "correspondences": "corr_ok.json", "rig": "rig_unresolved.json"},
        {"sample_id": "s3_nonoverlap", "correspondences": "corr_640.json", "rig": "rig_nonoverlap.json"},
    ]
    manifest_p.write_text("\n".join(json.dumps(x) for x in manifest_lines) + "\n", encoding="utf-8")

    manifest_out = tmp_path / "manifest_report.json"
    assert run_cli(["--manifest", str(manifest_p), "--output-json", str(manifest_out), "--quiet"]) == 0
    m_rep = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert m_rep["manifest_status"] == "scored"
    assert m_rep["sample_status_counts"] == {"scored": 1, "unscorable": 1, "no_overlapping_pairs": 1}
    assert m_rep["unscorable_pair_reason_counts"] == {"unresolved_calibration_to_output_mapping": 1}
    assert m_rep["sample_macro"]["scored_samples"] == 1
    assert m_rep["pair_macro"]["scored_pairs"] == 1
    assert m_rep["match_micro"]["total_scored_matches"] == 45
    assert m_rep["sample_macro"]["requested_rig_mean_px"] < 1e-4

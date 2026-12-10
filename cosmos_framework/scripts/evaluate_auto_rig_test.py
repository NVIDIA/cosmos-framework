# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""L0 CPU end-to-end tests for CLI, native SampleOutputs, replay fidelity, sync, grid video, and doctor."""

from __future__ import annotations

import io
import json
import shlex
import tarfile
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.evaluation.auto_rig.correspondences import (
    CORRESPONDENCE_SCHEMA_VERSION,
    CorrespondenceDataset,
    EvaluationConfig,
    FrameCorrespondences,
    PairCorrespondences,
    ViewMetadata,
    _DecodedFrame,
    _DecodedViewStream,
    _synchronize_decoded_streams,
    doctor_sample,
    evaluate_manifest,
    evaluate_sample,
    load_correspondences,
    save_correspondences,
)
from cosmos_framework.evaluation.auto_rig.rig import (
    load_rig_json,
    resize_and_center_crop_affine_np,
    resolve_pair_relative_pose,
)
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


def test_replay_preserves_duplicate_affine_reason_and_unrectified_match_counts(tmp_path: Path) -> None:
    # Two 960x540 calibrations (calibration_in_media_domain=False) scored with --media-size 1280x720 and no mapping:
    # both cameras share the specific failure 'unresolved_calibration_to_media_mapping', and input has 12 finite + 2 NaN rows.
    rig_p = tmp_path / "rig_960.json"
    target = _write_pinhole_rig(rig_p, width=960, height=540, in_media=False)
    kp0_12, kp1_12 = _make_synthetic_matches(target, n=12, seed=42)
    kp0_in = np.vstack([kp0_12, [[float("nan"), 1.0], [2.0, float("inf")]]])
    kp1_in = np.vstack([kp1_12, [[3.0, 4.0], [5.0, 6.0]]])

    in_npz = tmp_path / "in_unres.npz"
    in_meta = {
        "schema_version": CORRESPONDENCE_SCHEMA_VERSION,
        "sample_id": "dup_aff_err",
        "views": {
            "cam0": {"camera_id": "cam0", "image_size": [640, 360]},
            "cam1": {"camera_id": "cam1", "image_size": [640, 360]},
        },
        "pairs": [
            {
                "camera_0": "cam0",
                "camera_1": "cam1",
                "frames": [{"frame_index": 0, "array_prefix": "p0_f0", "pre_dropped_nonfinite_matches": 0}],
            }
        ],
    }
    np.savez_compressed(
        in_npz,
        metadata_json=np.array(json.dumps(in_meta)),
        p0_f0_kp0=kp0_in,
        p0_f0_kp1=kp1_in,
    )

    exp_npz = tmp_path / "exp_unres.npz"
    exp_json = tmp_path / "exp_unres.json"
    rep0_p = tmp_path / "rep0.json"
    rep1_p = tmp_path / "rep1.json"
    rep2_p = tmp_path / "rep2.json"

    assert (
        run_cli(
            [
                "--correspondences",
                str(in_npz),
                "--rig",
                str(rig_p),
                "--media-size",
                "1280x720",
                "--save-correspondences",
                str(exp_npz),
                "--output-json",
                str(rep0_p),
                "--quiet",
            ]
        )
        == 2
    )
    assert (
        run_cli(
            [
                "--correspondences",
                str(exp_npz),
                "--rig",
                str(rig_p),
                "--save-correspondences",
                str(exp_json),
                "--output-json",
                str(rep1_p),
                "--quiet",
            ]
        )
        == 2
    )
    assert (
        run_cli(
            [
                "--correspondences",
                str(exp_json),
                "--rig",
                str(rig_p),
                "--output-json",
                str(rep2_p),
                "--quiet",
            ]
        )
        == 2
    )

    expected_frame_counts = [
        {
            "frame_index": 0,
            "raw_matches": 14,
            "dropped_nonfinite_matches": 2,
            "dropped_out_of_domain_matches": 0,
            "dropped_grazing_matches": 0,
            "eligible_matches": 0,
        }
    ]
    for rp in (rep0_p, rep1_p, rep2_p):
        rep = json.loads(rp.read_text(encoding="utf-8"))
        pair = rep["pairs"][0]
        assert pair["status"] == "unscorable"
        assert pair["unscorable_reasons"] == ["unresolved_calibration_to_media_mapping"]
        assert pair["evaluated_frames"] == 1
        assert pair["raw_matches"] == 14
        assert pair["dropped_nonfinite_matches"] == 2
        assert pair["eligible_matches"] == 0
        assert pair["per_frame_counts"] == expected_frame_counts


def test_correspondences_reject_duplicate_reversed_and_self_pairs(tmp_path: Path) -> None:
    rig_p = tmp_path / "rig.json"
    target = _write_pinhole_rig(rig_p, width=960, height=540, in_media=True)
    kp0, kp1 = _make_synthetic_matches(target, n=12, seed=7)

    invalid_pair_lists = [
        # Direct duplicate
        [
            {
                "camera_0": "cam0",
                "camera_1": "cam1",
                "frames": [{"frame_index": 0, "kp0": kp0.tolist(), "kp1": kp1.tolist()}],
            },
            {
                "camera_0": "cam0",
                "camera_1": "cam1",
                "frames": [{"frame_index": 0, "kp0": kp0.tolist(), "kp1": kp1.tolist()}],
            },
        ],
        # Reversed duplicate (would double-weight the physical pair if accepted!)
        [
            {
                "camera_0": "cam0",
                "camera_1": "cam1",
                "frames": [{"frame_index": 0, "kp0": kp0.tolist(), "kp1": kp1.tolist()}],
            },
            {
                "camera_0": "cam1",
                "camera_1": "cam0",
                "frames": [{"frame_index": 0, "kp0": kp1.tolist(), "kp1": kp0.tolist()}],
            },
        ],
        # Self-pair
        [
            {
                "camera_0": "cam0",
                "camera_1": "cam0",
                "frames": [{"frame_index": 0, "kp0": kp0.tolist(), "kp1": kp0.tolist()}],
            },
        ],
    ]
    for idx, pairs_payload in enumerate(invalid_pair_lists):
        bad_json = tmp_path / f"bad_pairs_{idx}.json"
        bad_json.write_text(
            json.dumps(
                {
                    "schema_version": CORRESPONDENCE_SCHEMA_VERSION,
                    "sample_id": f"bad_{idx}",
                    "views": {
                        "cam0": {"camera_id": "cam0", "image_size": [960, 540]},
                        "cam1": {"camera_id": "cam1", "image_size": [960, 540]},
                    },
                    "pairs": pairs_payload,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            load_correspondences(bad_json)
        assert run_cli(["--correspondences", str(bad_json), "--rig", str(rig_p), "--quiet"]) == 1

    # Also verify in-memory CorrespondenceDataset constructor rejects reversed and self pairs.
    views_mem = {"cam0": ViewMetadata("cam0", 960, 540), "cam1": ViewMetadata("cam1", 960, 540)}
    with pytest.raises(ValueError, match="Duplicate or reversed"):
        CorrespondenceDataset(
            sample_id="rev_mem",
            views=views_mem,
            pairs={
                ("cam0", "cam1"): PairCorrespondences("cam0", "cam1", ()),
                ("cam1", "cam0"): PairCorrespondences("cam1", "cam0", ()),
            },
        )
    with pytest.raises(ValueError, match="self-pair"):
        CorrespondenceDataset(
            sample_id="self_mem",
            views=views_mem,
            pairs={("cam0", "cam0"): PairCorrespondences("cam0", "cam0", ())},
        )


def test_docs_quickstart_commands_and_rig_execute_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cv2 = pytest.importorskip("cv2")
    monkeypatch.chdir(tmp_path)

    doc_path = Path(__file__).resolve().parents[2] / "docs" / "auto_rig_adherence_evaluation.md"
    doc_text = doc_path.read_text(encoding="utf-8")

    # 1. Materialize exact configs/custom_rig.json from the documentation.
    json_fence = doc_text.split("```json\n", 1)[1].split("\n```", 1)[0]
    cfg_rig_p = tmp_path / "configs" / "custom_rig.json"
    cfg_rig_p.parent.mkdir(parents=True, exist_ok=True)
    cfg_rig_p.write_text(json_fence, encoding="utf-8")
    doc_rig = load_rig_json(cfg_rig_p)
    cams = list(doc_rig.cameras.keys())
    assert cams == ["camera_front_wide_120fov", "camera_cross_left_120fov"]
    t_01, err_pose = resolve_pair_relative_pose(doc_rig, cams[0], cams[1])
    assert err_pose is None and t_01 is not None

    # 2. Render a matching 2-camera native SampleOutputs directory at outputs/transfer_auto/custom_rig_2cam.
    out_w, out_h = 640, 360
    aff0 = resize_and_center_crop_affine_np((1080, 1920), (out_h, out_w))
    rng = np.random.Generator(np.random.PCG64(777))
    vis0 = np.full((out_h, out_w), 128, dtype=np.uint8)
    vis1 = np.full((out_h, out_w), 128, dtype=np.uint8)
    r_10 = np.linalg.inv(t_01)[:3, :3]
    t_01_vec = t_01[:3, 3]
    bw1 = 0.0010416667
    bw2 = -1e-8

    def _proj_doc_ftheta(ray: np.ndarray) -> tuple[int, int]:
        r_xy = float(np.hypot(ray[0], ray[1]))
        theta = float(np.arctan2(r_xy, ray[2]))
        r_pix = theta / bw1
        for _ in range(12):
            f_val = bw1 * r_pix + bw2 * (r_pix**2) - theta
            df_val = bw1 + 2.0 * bw2 * r_pix
            r_pix -= f_val / df_val
        s = r_pix / r_xy if r_xy > 1e-12 else 0.0
        cal_uv = np.array([ray[0] * s + 960.0, ray[1] * s + 540.0, 1.0])
        obs_uv = aff0 @ cal_uv
        return int(round(obs_uv[0])), int(round(obs_uv[1]))

    for _ in range(130):
        p_c0 = np.array([rng.uniform(-2.2, 1.2), rng.uniform(-1.0, 1.0), rng.uniform(3.5, 10.0)])
        p_c1 = r_10 @ (p_c0 - t_01_vec)
        if p_c1[2] <= 0.5:
            continue
        x0, y0 = _proj_doc_ftheta(p_c0 / np.linalg.norm(p_c0))
        x1, y1 = _proj_doc_ftheta(p_c1 / np.linalg.norm(p_c1))
        rad = int(rng.integers(6, 12))
        val = int(rng.integers(25, 235))
        if rad + 2 <= x0 < out_w - rad - 2 and rad + 2 <= y0 < out_h - rad - 2:
            if rad + 2 <= x1 < out_w - rad - 2 and rad + 2 <= y1 < out_h - rad - 2:
                for img, cx, cy in ((vis0, x0, y0), (vis1, x1, y1)):
                    cv2.circle(img, (cx, cy), rad, val, -1, lineType=cv2.LINE_AA)
                    cv2.rectangle(img, (cx - rad // 2, cy - rad // 2), (cx + 1, cy + 1), 255 - val, -1)

    sdir = tmp_path / "outputs" / "transfer_auto" / "custom_rig_2cam"
    sdir.mkdir(parents=True, exist_ok=True)
    mp4_0 = sdir / "vision_0.mp4"
    mp4_1 = sdir / "vision_1.mp4"
    _write_mp4(mp4_0, [vis0, vis0])
    _write_mp4(mp4_1, [vis1, vis1])
    (sdir / "sample_outputs.json").write_text(
        json.dumps(
            {
                "args": {"name": "custom_rig_2cam", "multiview": {"camera_keys": cams, "views": []}},
                "outputs": [
                    {
                        "content": {
                            "multiview_cameras": cams,
                            "vision_files_by_camera": {cams[0]: [str(mp4_0)], cams[1]: [str(mp4_1)]},
                        }
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # 3. Extract and execute the exact shell commands from Quick Start Step 2 (doctor + score) and Step 4 (replay)!
    shell_blocks = [blk.split("\n```", 1)[0] for blk in doc_text.split("```shell\n")[1:]]
    step2_cmds = [
        shlex.split(cmd.replace("\\\n", " "))[3:] for cmd in shell_blocks[0].strip().split("\n\n") if cmd.strip()
    ]
    step4_argv = shlex.split(shell_blocks[2].strip().replace("\\\n", " "))[3:]

    # Append --frame-sync index --quiet only if OpenCV VideoWriter lacks container PTS in this environment.
    assert run_cli([*step2_cmds[0], "--frame-sync", "index", "--quiet"]) == 0
    assert run_cli([*step2_cmds[1], "--frame-sync", "index", "--quiet"]) == 0
    assert run_cli([*step4_argv, "--quiet"]) == 0

    score_rep = json.loads((sdir / "rig_sampson_report.json").read_text(encoding="utf-8"))
    replay_rep = json.loads((sdir / "replay_report.json").read_text(encoding="utf-8"))
    assert score_rep["sample_status"] == "scored"
    assert replay_rep["sample_status"] == "scored"
    assert score_rep["pairs"][0]["requested_rig_sampson"] == replay_rep["pairs"][0]["requested_rig_sampson"]
    assert score_rep["pairs"][0]["fitted_sampson"] == replay_rep["pairs"][0]["fitted_sampson"]


def test_replay_preserves_resolved_resize_policy_for_saved_unscorable_view(tmp_path: Path) -> None:
    rig_path = tmp_path / "rig.json"
    _write_pinhole_rig(rig_path, width=1920, height=1080, in_media=False)
    rig = load_rig_json(rig_path)

    ds = CorrespondenceDataset(
        sample_id="saved_unscorable_sample",
        views={
            "cam0": ViewMetadata(
                camera_id="cam0",
                width=640,
                height=360,
                output_from_calibration=None,
                affine_unscorable_reason="unresolved_calibration_to_output_mapping",
                resolved_resize_policy="auto_center_crop",
            ),
            "cam1": ViewMetadata(
                camera_id="cam1",
                width=640,
                height=360,
                output_from_calibration=np.eye(3, dtype=np.float64),
                resolved_resize_policy="exact",
            ),
        },
        pairs={
            ("cam0", "cam1"): PairCorrespondences(
                camera_0="cam0",
                camera_1="cam1",
                frames=(
                    FrameCorrespondences(
                        frame_index=0,
                        kp0=np.array([[100.0, 100.0]], dtype=np.float64),
                        kp1=np.array([[101.0, 100.0]], dtype=np.float64),
                    ),
                ),
            )
        },
        evaluation_config=EvaluationConfig().to_dict(),
    )
    corr_path = tmp_path / "unscorable.json"
    save_correspondences(ds, corr_path)

    eval_rep = evaluate_sample(rig=rig, correspondences_path=corr_path)
    doc_rep = doctor_sample(rig=rig, config=EvaluationConfig(), correspondences_path=corr_path)

    assert eval_rep["views"]["cam0"]["resolved_resize_policy"] == "auto_center_crop"
    assert eval_rep["views"]["cam0"]["affine_unscorable_reason"] == "unresolved_calibration_to_output_mapping"
    assert doc_rep["views"]["cam0"]["resolved_resize_policy"] == "auto_center_crop"
    assert doc_rep["views"]["cam0"]["affine_unscorable_reason"] == "unresolved_calibration_to_output_mapping"


def test_save_correspondences_preserves_confidence_on_rectified_and_unrectified_paths(tmp_path: Path) -> None:
    rig_path = tmp_path / "rig.json"
    target = _write_pinhole_rig(rig_path, width=960, height=540, in_media=True)
    rig = load_rig_json(rig_path)

    kp0, kp1 = _make_synthetic_matches(target, n=40, seed=11)
    conf_clean = np.linspace(0.2, 0.99, len(kp0), dtype=np.float64)
    # Inject one non-finite match at index 3 to verify confidence is filtered alongside kp0/kp1.
    kp0_dirty = np.insert(kp0, 3, [np.nan, 100.0], axis=0)
    kp1_dirty = np.insert(kp1, 3, [120.0, 100.0], axis=0)
    conf_dirty = np.insert(conf_clean, 3, 0.01, axis=0)

    # 1. Rectified path preserves filtered confidence through .npz export & reload.
    ds_rect = CorrespondenceDataset(
        sample_id="rect_conf",
        views={
            "cam0": ViewMetadata("cam0", 960, 540, output_from_calibration=np.eye(3, dtype=np.float64)),
            "cam1": ViewMetadata("cam1", 960, 540, output_from_calibration=np.eye(3, dtype=np.float64)),
        },
        pairs={
            ("cam0", "cam1"): PairCorrespondences(
                camera_0="cam0",
                camera_1="cam1",
                frames=(FrameCorrespondences(frame_index=0, kp0=kp0_dirty, kp1=kp1_dirty, confidence=conf_dirty),),
            )
        },
        evaluation_config=EvaluationConfig().to_dict(),
    )
    out_npz = tmp_path / "rect_out.npz"
    rep_rect = evaluate_sample(rig=rig, correspondence_dataset=ds_rect, save_correspondences_path=out_npz)
    assert rep_rect["sample_status"] == "scored"
    reloaded_rect = load_correspondences(out_npz)
    fr_rect = reloaded_rect.pairs[("cam0", "cam1")].frames[0]
    assert fr_rect.confidence is not None
    assert np.allclose(fr_rect.confidence, conf_clean, atol=1e-12)
    assert fr_rect.pre_dropped_nonfinite_matches == 1

    # 2. Unrectified path (unscorable view affine) also preserves filtered confidence.
    ds_unrect = CorrespondenceDataset(
        sample_id="unrect_conf",
        views={
            "cam0": ViewMetadata(
                "cam0",
                640,
                360,
                output_from_calibration=None,
                affine_unscorable_reason="unresolved_calibration_to_output_mapping",
                resolved_resize_policy="auto_center_crop",
            ),
            "cam1": ViewMetadata("cam1", 960, 540, output_from_calibration=np.eye(3, dtype=np.float64)),
        },
        pairs=ds_rect.pairs,
        evaluation_config=EvaluationConfig().to_dict(),
    )
    out_json = tmp_path / "unrect_out.json"
    rep_unrect = evaluate_sample(rig=rig, correspondence_dataset=ds_unrect, save_correspondences_path=out_json)
    assert rep_unrect["sample_status"] == "unscorable"
    reloaded_unrect = load_correspondences(out_json)
    fr_unrect = reloaded_unrect.pairs[("cam0", "cam1")].frames[0]
    assert fr_unrect.confidence is not None
    assert np.allclose(fr_unrect.confidence, conf_clean, atol=1e-12)
    assert fr_unrect.pre_dropped_nonfinite_matches == 1

    # 3. Mismatched confidence length raises ValueError.
    ds_bad = CorrespondenceDataset(
        sample_id="bad_conf",
        views=ds_rect.views,
        pairs={
            ("cam0", "cam1"): PairCorrespondences(
                camera_0="cam0",
                camera_1="cam1",
                frames=(FrameCorrespondences(frame_index=0, kp0=kp0, kp1=kp1, confidence=conf_clean[:-1]),),
            )
        },
        evaluation_config=EvaluationConfig().to_dict(),
    )
    with pytest.raises(ValueError, match="Mismatched confidence length"):
        evaluate_sample(rig=rig, correspondence_dataset=ds_bad)


def test_evaluate_sample_merges_explicit_config_and_config_overrides(tmp_path: Path) -> None:
    rig_path = tmp_path / "rig.json"
    target = _write_pinhole_rig(rig_path, width=960, height=540, in_media=True)
    rig = load_rig_json(rig_path)
    kp0, kp1 = _make_synthetic_matches(target, n=30, seed=17)

    ds = CorrespondenceDataset(
        sample_id="config_merge",
        views={
            "cam0": ViewMetadata("cam0", 960, 540, output_from_calibration=np.eye(3, dtype=np.float64)),
            "cam1": ViewMetadata("cam1", 960, 540, output_from_calibration=np.eye(3, dtype=np.float64)),
        },
        pairs={
            ("cam0", "cam1"): PairCorrespondences(
                camera_0="cam0",
                camera_1="cam1",
                frames=(FrameCorrespondences(frame_index=0, kp0=kp0, kp1=kp1),),
            )
        },
        evaluation_config=EvaluationConfig(ransac_seed=0, min_matches=20).to_dict(),
    )

    rep = evaluate_sample(
        rig=rig,
        correspondence_dataset=ds,
        config=EvaluationConfig(ransac_seed=999, min_matches=25),
        config_overrides={"min_matches": 12},
    )
    assert rep["evaluation_config"]["ransac_seed"] == 999
    assert rep["evaluation_config"]["min_matches"] == 12

    # Verify doctor_sample and evaluate_manifest honor explicit config + config_overrides identically.
    corr_path = tmp_path / "config_merge.json"
    save_correspondences(ds, corr_path)
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps({"sample_id": "m0", "correspondences": str(corr_path)}) + "\n", encoding="utf-8"
    )

    strict_cfg = EvaluationConfig(min_baseline_m=1.0)
    eval_strict = evaluate_sample(
        rig=rig, correspondences_path=corr_path, config=strict_cfg, config_overrides={"ransac_seed": 7}
    )
    doc_strict = doctor_sample(
        rig=rig, correspondences_path=corr_path, config=strict_cfg, config_overrides={"ransac_seed": 7}
    )
    man_strict = evaluate_manifest(
        manifest_path, default_rig=rig, config=strict_cfg, config_overrides={"ransac_seed": 7}
    )
    assert eval_strict["sample_status"] == "unscorable"
    assert doc_strict["doctor_status"] == "unscorable"
    assert man_strict["manifest_status"] == "unscorable"


def test_recompute_calibration_affine_honors_replacement_rig_explicit_affine(tmp_path: Path) -> None:
    orig_rig_path = tmp_path / "orig_rig.json"
    target = _write_pinhole_rig(orig_rig_path, width=960, height=540, in_media=True)
    orig_rig = load_rig_json(orig_rig_path)
    kp0, kp1 = _make_synthetic_matches(target, n=35, seed=23)

    ds = CorrespondenceDataset(
        sample_id="swap_rig",
        views={
            "cam0": ViewMetadata("cam0", 960, 540, output_from_calibration=np.eye(3, dtype=np.float64)),
            "cam1": ViewMetadata("cam1", 960, 540, output_from_calibration=np.eye(3, dtype=np.float64)),
        },
        pairs={
            ("cam0", "cam1"): PairCorrespondences(
                camera_0="cam0",
                camera_1="cam1",
                frames=(FrameCorrespondences(frame_index=0, kp0=kp0, kp1=kp1),),
            )
        },
        evaluation_config=EvaluationConfig(resize_policy="wsm_scale", override_camera_resize_policy=True).to_dict(),
    )
    corr_path = tmp_path / "swap_rig.json"
    save_correspondences(ds, corr_path)

    # Replacement rig declares an explicit pixel-offset affine on cam0.
    offset_aff = np.array([[1.0, 0.0, 12.5], [0.0, 1.0, -4.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    repl_payload = json.loads(orig_rig_path.read_text(encoding="utf-8"))
    repl_payload["cameras"]["cam0"]["output_from_calibration"] = offset_aff.tolist()
    repl_rig_path = tmp_path / "repl_rig.json"
    repl_rig_path.write_text(json.dumps(repl_payload), encoding="utf-8")
    repl_rig = load_rig_json(repl_rig_path)

    rep = evaluate_sample(
        rig=repl_rig,
        correspondences_path=corr_path,
        config_overrides={"recompute_calibration_affine": True},
    )
    assert rep["views"]["cam0"]["resolved_resize_policy"] == "explicit_camera"
    assert np.allclose(rep["views"]["cam0"]["output_from_calibration"], offset_aff, atol=1e-12)

    # Passing --resize-policy together with --recompute-calibration-affine overrides explicit_camera.
    rep_override = evaluate_sample(
        rig=repl_rig,
        correspondences_path=corr_path,
        config_overrides={
            "recompute_calibration_affine": True,
            "resize_policy": "exact",
            "override_camera_resize_policy": True,
        },
    )
    assert rep_override["views"]["cam0"]["resolved_resize_policy"] == "exact"
    assert np.allclose(rep_override["views"]["cam0"]["output_from_calibration"], np.eye(3), atol=1e-12)

    # Ordinary replay (without --recompute-calibration-affine) of a bundle without saved view affines
    # still preserves a saved override_camera_resize_policy=True over a camera's exact policy.
    ds_no_aff = CorrespondenceDataset(
        sample_id="ordinary_replay_saved_override",
        views={
            "cam0": ViewMetadata("cam0", 640, 360),
            "cam1": ViewMetadata("cam1", 640, 360),
        },
        pairs=ds.pairs,
        evaluation_config=EvaluationConfig(resize_policy="wsm_scale", override_camera_resize_policy=True).to_dict(),
    )
    exact_payload = json.loads(orig_rig_path.read_text(encoding="utf-8"))
    exact_payload["cameras"]["cam0"]["resize_policy"] = "exact"
    exact_payload["cameras"]["cam1"]["resize_policy"] = "exact"
    exact_rig_path = tmp_path / "exact_rig.json"
    exact_rig_path.write_text(json.dumps(exact_payload), encoding="utf-8")
    exact_rig = load_rig_json(exact_rig_path)
    rep_ordinary = evaluate_sample(rig=exact_rig, correspondence_dataset=ds_no_aff)
    assert rep_ordinary["views"]["cam0"]["resolved_resize_policy"] == "wsm_scale"
    assert rep_ordinary["views"]["cam0"]["output_from_calibration"] is not None


def test_save_correspondences_rejects_mismatched_confidence_and_export_handles_nan_confidence(tmp_path: Path) -> None:
    rig_path = tmp_path / "rig.json"
    target = _write_pinhole_rig(rig_path, width=960, height=540, in_media=True)
    rig = load_rig_json(rig_path)
    kp0, kp1 = _make_synthetic_matches(target, n=30, seed=31)

    ds_mismatch = CorrespondenceDataset(
        sample_id="bad_write",
        views={
            "cam0": ViewMetadata("cam0", 960, 540, output_from_calibration=np.eye(3, dtype=np.float64)),
            "cam1": ViewMetadata("cam1", 960, 540, output_from_calibration=np.eye(3, dtype=np.float64)),
        },
        pairs={
            ("cam0", "cam1"): PairCorrespondences(
                camera_0="cam0",
                camera_1="cam1",
                frames=(FrameCorrespondences(frame_index=0, kp0=kp0, kp1=kp1, confidence=np.empty(0)),),
            )
        },
        evaluation_config=EvaluationConfig().to_dict(),
    )
    with pytest.raises(ValueError, match="Mismatched confidence length"):
        save_correspondences(ds_mismatch, tmp_path / "bad.json")
    with pytest.raises(ValueError, match="Mismatched confidence length"):
        save_correspondences(ds_mismatch, tmp_path / "bad.npz")

    # Non-finite optional confidence on finite keypoints must not drop matches or break export.
    conf_nan = np.ones(len(kp0), dtype=np.float64)
    conf_nan[0] = np.nan
    ds_nan_conf = CorrespondenceDataset(
        sample_id="nan_conf",
        views=ds_mismatch.views,
        pairs={
            ("cam0", "cam1"): PairCorrespondences(
                camera_0="cam0",
                camera_1="cam1",
                frames=(FrameCorrespondences(frame_index=0, kp0=kp0, kp1=kp1, confidence=conf_nan),),
            )
        },
        evaluation_config=EvaluationConfig().to_dict(),
    )
    out_npz = tmp_path / "nan_conf_export.npz"
    rep = evaluate_sample(rig=rig, correspondence_dataset=ds_nan_conf, save_correspondences_path=out_npz)
    assert rep["sample_status"] == "scored"
    assert rep["pairs"][0]["eligible_matches"] == len(kp0)
    reloaded = load_correspondences(out_npz)
    assert len(reloaded.pairs[("cam0", "cam1")].frames[0].kp0) == len(kp0)
    assert reloaded.pairs[("cam0", "cam1")].frames[0].confidence is None

    # Legacy JSON bundles written with empty confidence=[] alongside non-empty matches still load cleanly.
    legacy_json = tmp_path / "legacy_empty_conf.json"
    legacy_json.write_text(
        json.dumps(
            {
                "schema_version": CORRESPONDENCE_SCHEMA_VERSION,
                "sample_id": "legacy_empty_conf",
                "views": {
                    "cam0": {"camera_id": "cam0", "image_size": [960, 540]},
                    "cam1": {"camera_id": "cam1", "image_size": [960, 540]},
                },
                "pairs": [
                    {
                        "camera_0": "cam0",
                        "camera_1": "cam1",
                        "frames": [
                            {"frame_index": 0, "kp0": kp0.tolist(), "kp1": kp1.tolist(), "confidence": []},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded_legacy = load_correspondences(legacy_json)
    assert loaded_legacy.pairs[("cam0", "cam1")].frames[0].confidence is None
    assert len(loaded_legacy.pairs[("cam0", "cam1")].frames[0].kp0) == len(kp0)


def test_manifest_derives_effective_rectified_target_and_declines_mixed_scale_aggregates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Manifest reports effective sample rectification target and never averages incompatible pixel scales."""
    rig_p = tmp_path / "rig.json"
    target_960 = _write_pinhole_rig(rig_p, width=960, height=540, in_media=True)
    rig = load_rig_json(rig_p)

    # Create 50 noisy correspondences (same normalized rays, evaluated under two different pixel scales).
    kp0, kp1 = _make_synthetic_matches(target_960, n=50, seed=11)
    rng = np.random.default_rng(123)
    kp0_noisy = kp0 + rng.normal(0.0, 0.35, size=kp0.shape)
    kp1_noisy = kp1 + rng.normal(0.0, 0.35, size=kp1.shape)

    def _save_bundle(path: Path, sample_id: str, rect_w: int, rect_h: int, *, fov_x_deg: float = 90.0) -> None:
        cfg = EvaluationConfig(rectified_width=rect_w, rectified_height=rect_h, rectified_fov_x_deg=fov_x_deg)
        ds = CorrespondenceDataset(
            sample_id=sample_id,
            views={
                "cam0": ViewMetadata("cam0", 960, 540),
                "cam1": ViewMetadata("cam1", 960, 540),
            },
            pairs={
                ("cam0", "cam1"): PairCorrespondences(
                    camera_0="cam0",
                    camera_1="cam1",
                    frames=(FrameCorrespondences(frame_index=0, kp0=kp0_noisy, kp1=kp1_noisy),),
                )
            },
            evaluation_config=cfg.to_dict(),
        )
        save_correspondences(ds, path)

    corr_480 = tmp_path / "corr_480.json"
    corr_960 = tmp_path / "corr_960.json"
    _save_bundle(corr_480, "sample_480", 480, 270)
    _save_bundle(corr_960, "sample_960", 960, 540)

    # 1. Single 480x270 sample with unset manifest config must report 480x270 (not default 960x540).
    man_single_480 = tmp_path / "man_480.jsonl"
    man_single_480.write_text(
        json.dumps({"sample_id": "s480", "correspondences": str(corr_480), "rig": str(rig_p)}) + "\n",
        encoding="utf-8",
    )
    rep_480 = evaluate_manifest(man_single_480, default_rig=None)
    assert rep_480["manifest_status"] == "scored"
    assert rep_480["rectified_target"]["width"] == 480
    assert rep_480["rectified_target"]["height"] == 270
    assert rep_480["evaluation_config"]["rectified_width"] == 480
    assert rep_480["cross_target_aggregate_reason"] is None
    assert len(rep_480["aggregates_by_rectified_target"]) == 1
    mean_480 = rep_480["sample_macro"]["requested_rig_mean_px"]
    assert rep_480["pair_macro"]["requested_rig_mean_px"] == pytest.approx(mean_480)
    assert rep_480["match_micro"]["requested_rig_mean_px"] == pytest.approx(mean_480)

    # 2. Mixed 480x270 + 960x540 manifest must decline cross-target pixel aggregates across sample_macro,
    #    pair_macro, and match_micro while preserving individual scores and per-target aggregates.
    man_mixed = tmp_path / "man_mixed.jsonl"
    man_mixed.write_text(
        "\n".join(
            [
                json.dumps({"sample_id": "s480", "correspondences": str(corr_480), "rig": str(rig_p)}),
                json.dumps({"sample_id": "s960", "correspondences": str(corr_960), "rig": str(rig_p)}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rep_mixed = evaluate_manifest(man_mixed, default_rig=None)
    assert rep_mixed["manifest_status"] == "scored"
    assert rep_mixed["rectified_target"] is None
    assert rep_mixed["evaluation_config"] is None
    assert rep_mixed["sample_macro"] is None
    assert rep_mixed["pair_macro"] is None
    assert rep_mixed["match_micro"] is None
    assert rep_mixed["cross_target_aggregate_reason"] is not None
    assert rep_mixed["cross_target_aggregate_reason"].startswith("mixed_rectified_targets:")
    assert len(rep_mixed["samples"]) == 2
    assert len(rep_mixed["aggregates_by_rectified_target"]) == 2

    grp_480, grp_960 = rep_mixed["aggregates_by_rectified_target"]
    assert (grp_480["rectified_target"]["width"], grp_480["rectified_target"]["height"]) == (480, 270)
    assert (grp_960["rectified_target"]["width"], grp_960["rectified_target"]["height"]) == (960, 540)
    assert grp_480["scored_sample_ids"] == ["s480"]
    assert grp_960["scored_sample_ids"] == ["s960"]
    # Pixel error scales by exactly 2x between 480x270 and 960x540 at identical FoV.
    assert grp_960["sample_macro"]["requested_rig_mean_px"] == pytest.approx(
        2.0 * grp_480["sample_macro"]["requested_rig_mean_px"], rel=1e-5
    )
    assert grp_960["pair_macro"]["requested_rig_mean_px"] == pytest.approx(
        2.0 * grp_480["pair_macro"]["requested_rig_mean_px"], rel=1e-5
    )
    assert grp_960["match_micro"]["requested_rig_mean_px"] == pytest.approx(
        2.0 * grp_480["match_micro"]["requested_rig_mean_px"], rel=1e-5
    )

    # CLI exit code stays 0 for scored mixed-target manifest and prints per-target summary cleanly.
    mixed_out = tmp_path / "mixed_out.json"
    assert run_cli(["--manifest", str(man_mixed), "--output-json", str(mixed_out)]) == 0
    cli_rep = json.loads(mixed_out.read_text(encoding="utf-8"))
    assert cli_rep["sample_macro"] is None
    assert len(cli_rep["aggregates_by_rectified_target"]) == 2

    # 3. Unscorable single-target 480x270 manifest still derives 480x270 target (not default 960x540).
    rig_unres_p = tmp_path / "rig_unres.json"
    _write_pinhole_rig(rig_unres_p, width=640, height=360, in_media=False)
    man_unscorable = tmp_path / "man_unscorable_480.jsonl"
    man_unscorable.write_text(
        json.dumps({"sample_id": "s480_bad", "correspondences": str(corr_480), "rig": str(rig_unres_p)}) + "\n",
        encoding="utf-8",
    )
    rep_unsc = evaluate_manifest(man_unscorable, default_rig=None)
    assert rep_unsc["manifest_status"] == "unscorable"
    assert rep_unsc["rectified_target"]["width"] == 480
    assert rep_unsc["rectified_target"]["height"] == 270
    assert rep_unsc["aggregates_by_rectified_target"] == []

    # 4. Mixed manifest where only the 480x270 sample is scored reports 480x270 across top-level aggregates.
    man_mixed_one_scored = tmp_path / "man_mixed_one_scored.jsonl"
    man_mixed_one_scored.write_text(
        "\n".join(
            [
                json.dumps({"sample_id": "s480", "correspondences": str(corr_480), "rig": str(rig_p)}),
                json.dumps({"sample_id": "s960_bad", "correspondences": str(corr_960), "rig": str(rig_unres_p)}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rep_one = evaluate_manifest(man_mixed_one_scored, default_rig=None)
    assert rep_one["manifest_status"] == "scored"
    assert rep_one["rectified_target"]["width"] == 480
    assert rep_one["rectified_target"]["height"] == 270
    assert rep_one["sample_macro"]["scored_samples"] == 1
    assert rep_one["cross_target_aggregate_reason"] is None

    # Sanity-check explicit manifest-level override still unifies both samples onto the overridden target.
    rep_unified = evaluate_manifest(
        man_mixed, default_rig=rig, config_overrides={"rectified_width": 640, "rectified_height": 360}
    )
    assert rep_unified["rectified_target"]["width"] == 640
    assert rep_unified["rectified_target"]["height"] == 360
    assert rep_unified["sample_macro"]["scored_samples"] == 2
    assert rep_unified["cross_target_aggregate_reason"] is None

    # 5. Targets with bit-for-bit identical pinhole intrinsics (120.0 vs 119.99999999999999 deg) group together.
    corr_fov_a = tmp_path / "corr_fov_a.json"
    corr_fov_b = tmp_path / "corr_fov_b.json"
    _save_bundle(corr_fov_a, "fov_a", 960, 540, fov_x_deg=120.0)
    _save_bundle(corr_fov_b, "fov_b", 960, 540, fov_x_deg=119.99999999999999)
    man_same_k = tmp_path / "man_same_k.jsonl"
    man_same_k.write_text(
        "\n".join(
            [
                json.dumps({"sample_id": "fov_a", "correspondences": str(corr_fov_a), "rig": str(rig_p)}),
                json.dumps({"sample_id": "fov_b", "correspondences": str(corr_fov_b), "rig": str(rig_p)}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rep_same_k = evaluate_manifest(man_same_k, default_rig=None)
    assert rep_same_k["sample_macro"]["scored_samples"] == 2
    assert rep_same_k["cross_target_aggregate_reason"] is None
    assert len(rep_same_k["aggregates_by_rectified_target"]) == 1

    # 6. Distinct close FoVs (120.00001 vs 120.00002 deg) produce distinct labels in both JSON reason and CLI stdout.
    corr_fov_1 = tmp_path / "corr_fov_1.json"
    corr_fov_2 = tmp_path / "corr_fov_2.json"
    _save_bundle(corr_fov_1, "fov_1", 960, 540, fov_x_deg=120.00001)
    _save_bundle(corr_fov_2, "fov_2", 960, 540, fov_x_deg=120.00002)
    man_close_fov = tmp_path / "man_close_fov.jsonl"
    man_close_fov.write_text(
        "\n".join(
            [
                json.dumps({"sample_id": "fov_1", "correspondences": str(corr_fov_1), "rig": str(rig_p)}),
                json.dumps({"sample_id": "fov_2", "correspondences": str(corr_fov_2), "rig": str(rig_p)}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    close_out = tmp_path / "close_out.json"
    assert run_cli(["--manifest", str(man_close_fov), "--output-json", str(close_out)]) == 0
    cli_stdout = capsys.readouterr().out
    close_rep = json.loads(close_out.read_text(encoding="utf-8"))
    assert "120.00001" in close_rep["cross_target_aggregate_reason"]
    assert "120.00002" in close_rep["cross_target_aggregate_reason"]
    assert "fov=120.00001deg" in cli_stdout
    assert "fov=120.00002deg" in cli_stdout

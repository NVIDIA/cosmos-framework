# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""L0 CPU end-to-end tests for CLI, inductive correspondence replay, synchronization, and manifests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.evaluation.auto_rig.correspondences import (
    CORRESPONDENCE_SCHEMA_VERSION,
    _DecodedFrame,
    _DecodedViewStream,
    _synchronize_decoded_streams,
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


def _make_synthetic_matches(target: IdealPinholeTarget, baseline_x: float = 0.65, n: int = 50, seed: int = 5) -> tuple[np.ndarray, np.ndarray]:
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


def test_inductive_save_correspondences_replay_and_reslice_guard(tmp_path: Path) -> None:
    rig_p = tmp_path / "rig.json"
    target = _write_pinhole_rig(rig_p)
    kp0_f0, kp1_f0 = _make_synthetic_matches(target, n=30, seed=1)
    kp0_f1, kp1_f1 = _make_synthetic_matches(target, n=30, seed=2)

    # Inject 2 pre-dropped rows + 1 newly non-finite row in frame 0 (raw_matches should stay 30+30+3 = 63 across replays!).
    kp0_with_nan = np.vstack([kp0_f0, [[float("nan"), 10.0]]])
    kp1_with_nan = np.vstack([kp1_f0, [[20.0, 30.0]]])
    corr_init = tmp_path / "init.npz"
    meta = {
        "schema_version": CORRESPONDENCE_SCHEMA_VERSION,
        "sample_id": "clip_01",
        "matcher": "external",
        "frame_sync_used": "pts_strict",
        "evaluation_config": {},
        "views": {
            "cam0": {"camera_id": "cam0", "width": 960, "height": 540},
            "cam1": {"camera_id": "cam1", "width": 960, "height": 540},
        },
        "pairs": [
            {
                "camera_0": "cam0",
                "camera_1": "cam1",
                "frames": [
                    {"frame_index": 0, "array_prefix": "p0_f0", "pre_dropped_nonfinite_matches": 2},
                    {"frame_index": 1, "array_prefix": "p0_f1", "pre_dropped_nonfinite_matches": 0},
                ],
            }
        ],
    }
    np.savez_compressed(
        corr_init,
        metadata_json=np.array(json.dumps(meta)),
        p0_f0_kp0=kp0_with_nan,
        p0_f0_kp1=kp1_with_nan,
        p0_f1_kp0=kp0_f1,
        p0_f1_kp1=kp1_f1,
    )

    gen1_npz = tmp_path / "gen1.npz"
    gen2_json = tmp_path / "gen2.json"
    rep1_p = tmp_path / "rep1.json"
    rep2_p = tmp_path / "rep2.json"
    rep3_p = tmp_path / "rep3.json"

    assert (
        run_cli(
            [
                "--correspondences",
                str(corr_init),
                "--rig",
                str(rig_p),
                "--save-correspondences",
                str(gen1_npz),
                "--output-json",
                str(rep1_p),
                "--quiet",
            ]
        )
        == 0
    )
    assert (
        run_cli(
            [
                "--correspondences",
                str(gen1_npz),
                "--rig",
                str(rig_p),
                "--save-correspondences",
                str(gen2_json),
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
                str(gen2_json),
                "--rig",
                str(rig_p),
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
        p = rep["pairs"][0]
        assert p["raw_matches"] == 63
        assert p["dropped_nonfinite_matches"] == 3
        assert p["eligible_matches"] == 60
        assert p["evaluated_frames"] == 2
        assert rep["views"]["cam0"]["output_from_calibration"] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert r1["pairs"][0]["requested_rig_sampson"] == r3["pairs"][0]["requested_rig_sampson"]
    assert r1["pairs"][0]["fitted_sampson"] == r3["pairs"][0]["fitted_sampson"]

    # Guard: --frame-stride != 1 on --correspondences fails without --reslice-correspondences, succeeds with it.
    assert run_cli(["--correspondences", str(gen2_json), "--rig", str(rig_p), "--frame-stride", "2", "--quiet"]) == 1
    rep_sliced_p = tmp_path / "rep_sliced.json"
    assert (
        run_cli(
            [
                "--correspondences",
                str(gen2_json),
                "--rig",
                str(rig_p),
                "--frame-stride",
                "2",
                "--reslice-correspondences",
                "--output-json",
                str(rep_sliced_p),
                "--quiet",
            ]
        )
        == 0
    )
    r_sliced = json.loads(rep_sliced_p.read_text(encoding="utf-8"))
    assert r_sliced["pairs"][0]["evaluated_frames"] == 1
    assert r_sliced["pairs"][0]["eligible_matches"] == 30


def test_strict_pts_and_stem_synchronization() -> None:
    dummy_gray = np.zeros((16, 16), dtype=np.uint8)
    s0 = _DecodedViewStream(
        camera_id="cam0",
        width=16,
        height=16,
        source_kind="mp4",
        source_path="cam0.mp4",
        nominal_fps=30.0,
        frames=(
            _DecodedFrame(gray=dummy_gray, pts_sec=0.0, frame_id="0"),
            _DecodedFrame(gray=dummy_gray, pts_sec=0.1, frame_id="1"),
        ),
    )
    # Constant +0.5s start offset on cam1 MUST NOT be hidden by subtracting t[0]!
    s1_shifted = _DecodedViewStream(
        camera_id="cam1",
        width=16,
        height=16,
        source_kind="mp4",
        source_path="cam1.mp4",
        nominal_fps=30.0,
        frames=(
            _DecodedFrame(gray=dummy_gray, pts_sec=0.5, frame_id="0"),
            _DecodedFrame(gray=dummy_gray, pts_sec=0.6, frame_id="1"),
        ),
    )
    with pytest.raises(ValueError, match="PTS synchronization mismatch"):
        _synchronize_decoded_streams(
            {"cam0": s0, "cam1": s1_shifted},
            frame_sync="auto_strict",
            pts_tolerance_sec=None,
            start_offsets_sec={},
            frame_stride=1,
            max_frames=None,
        )
    # Explicit --start-offset-sec cam1=0.5 aligns cleanly.
    mode, aligned = _synchronize_decoded_streams(
        {"cam0": s0, "cam1": s1_shifted},
        frame_sync="auto_strict",
        pts_tolerance_sec=None,
        start_offsets_sec={"cam1": 0.5},
        frame_stride=1,
        max_frames=None,
    )
    assert mode == "pts_strict" and len(aligned) == 2

    # Missing PTS is rejected under pts_strict and accepted under explicit index.
    s1_null_pts = _DecodedViewStream(
        camera_id="cam1",
        width=16,
        height=16,
        source_kind="mp4",
        source_path="cam1.mp4",
        nominal_fps=30.0,
        frames=(
            _DecodedFrame(gray=dummy_gray, pts_sec=None, frame_id="0"),
            _DecodedFrame(gray=dummy_gray, pts_sec=None, frame_id="1"),
        ),
    )
    with pytest.raises(ValueError, match="Missing or non-finite PTS"):
        _synchronize_decoded_streams(
            {"cam0": s0, "cam1": s1_null_pts},
            frame_sync="pts_strict",
            pts_tolerance_sec=None,
            start_offsets_sec={},
            frame_stride=1,
            max_frames=None,
        )
    mode_idx, aligned_idx = _synchronize_decoded_streams(
        {"cam0": s0, "cam1": s1_null_pts},
        frame_sync="index",
        pts_tolerance_sec=None,
        start_offsets_sec={},
        frame_stride=1,
        max_frames=None,
    )
    assert mode_idx == "index" and len(aligned_idx) == 2

    # Image directory stem mismatch rejected under stem_strict, intersected under intersect_ids.
    d0 = _DecodedViewStream(
        camera_id="cam0",
        width=16,
        height=16,
        source_kind="image_dir",
        source_path="d0",
        nominal_fps=None,
        frames=(
            _DecodedFrame(gray=dummy_gray, pts_sec=None, frame_id="0001"),
            _DecodedFrame(gray=dummy_gray, pts_sec=None, frame_id="0002"),
        ),
    )
    d1 = _DecodedViewStream(
        camera_id="cam1",
        width=16,
        height=16,
        source_kind="image_dir",
        source_path="d1",
        nominal_fps=None,
        frames=(
            _DecodedFrame(gray=dummy_gray, pts_sec=None, frame_id="0002"),
            _DecodedFrame(gray=dummy_gray, pts_sec=None, frame_id="0003"),
        ),
    )
    with pytest.raises(ValueError, match="Frame stem mismatch"):
        _synchronize_decoded_streams(
            {"cam0": d0, "cam1": d1},
            frame_sync="auto_strict",
            pts_tolerance_sec=None,
            start_offsets_sec={},
            frame_stride=1,
            max_frames=None,
        )
    mode_int, aligned_int = _synchronize_decoded_streams(
        {"cam0": d0, "cam1": d1},
        frame_sync="intersect_ids",
        pts_tolerance_sec=None,
        start_offsets_sec={},
        frame_stride=1,
        max_frames=None,
    )
    assert mode_int == "intersect_ids" and len(aligned_int) == 1 and aligned_int[0][1]["cam0"].frame_id == "0002"


def test_manifest_aggregation_and_exit_codes(tmp_path: Path) -> None:
    rig_scored_p = tmp_path / "rig_scored.json"
    target = _write_pinhole_rig(rig_scored_p, width=960, height=540, in_media=True)
    rig_unresolved_p = tmp_path / "rig_unresolved.json"
    _write_pinhole_rig(rig_unresolved_p, width=3848, height=2168, in_media=False)

    # Non-overlapping rig (cam1 rotated 180 deg facing backward).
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
                    "cam0": {"camera_id": "cam0", "width": 960, "height": 540},
                    "cam1": {"camera_id": "cam1", "width": 960, "height": 540},
                },
                "pairs": [{"camera_0": "cam0", "camera_1": "cam1", "frames": [{"frame_index": 0, "kp0": kp0.tolist(), "kp1": kp1.tolist()}]}],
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
                    "cam0": {"camera_id": "cam0", "width": 640, "height": 480},
                    "cam1": {"camera_id": "cam1", "width": 640, "height": 480},
                },
                "pairs": [],
            }
        ),
        encoding="utf-8",
    )

    # Unscorable standalone exits 2 without --allow-unscorable, 0 with --allow-unscorable.
    assert run_cli(["--correspondences", str(corr_ok), "--rig", str(rig_unresolved_p), "--quiet"]) == 2
    assert (
        run_cli(
            ["--correspondences", str(corr_ok), "--rig", str(rig_unresolved_p), "--allow-unscorable", "--quiet"]
        )
        == 0
    )

    # Manifest mixing scored + unscorable + no_overlapping_pairs aggregates ONLY scored sample/pairs.
    manifest_p = tmp_path / "eval_manifest.jsonl"
    manifest_lines = [
        {"sample_id": "s1_scored", "correspondences": "corr_ok.json", "rig": "rig_scored.json"},
        {"sample_id": "s2_unscorable", "correspondences": "corr_ok.json", "rig": "rig_unresolved.json"},
        {"sample_id": "s3_nonoverlap", "correspondences": "corr_640.json", "rig": "rig_nonoverlap.json"},
    ]
    manifest_p.write_text("\n".join(json.dumps(x) for x in manifest_lines) + "\n", encoding="utf-8")

    manifest_out = tmp_path / "manifest_report.json"
    assert (
        run_cli(["--manifest", str(manifest_p), "--output-json", str(manifest_out), "--quiet"]) == 0
    )
    m_rep = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert m_rep["manifest_status"] == "scored"
    assert m_rep["sample_status_counts"] == {"scored": 1, "unscorable": 1, "no_overlapping_pairs": 1}
    assert m_rep["unscorable_pair_reason_counts"] == {"unresolved_calibration_to_output_mapping": 1}
    assert m_rep["sample_macro"]["scored_samples"] == 1
    assert m_rep["pair_macro"]["scored_pairs"] == 1
    assert m_rep["sample_macro"]["requested_rig_mean_px"] < 1e-4


def test_sift_image_dirs_and_sample_outputs_control_path_separation(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")

    # Render a multi-depth textured 3D planar-facet scene into two calibrated stereo pinhole image dirs.
    w, h = 480, 320
    rig_p = tmp_path / "stereo_rig.json"
    target = _write_pinhole_rig(rig_p, width=w, height=h, in_media=True)
    k_mat = target.intrinsic_matrix

    dir0 = tmp_path / "view0"
    dir1 = tmp_path / "view1"
    dir0.mkdir()
    dir1.mkdir()

    rng = np.random.Generator(np.random.PCG64(314))
    img0 = np.full((h, w), 128, dtype=np.uint8)
    img1 = np.full((h, w), 128, dtype=np.uint8)

    # Stamp 90 distinct multi-scale textured patches at varying 3D depths Z in [3.5, 11.0] m.
    for _ in range(90):
        z = float(rng.uniform(3.5, 11.0))
        x = float(rng.uniform(-1.6, 2.2))
        y = float(rng.uniform(-1.0, 1.0))
        u0 = k_mat @ np.array([x / z, y / z, 1.0])
        u1 = k_mat @ np.array([(x - 0.65) / z, y / z, 1.0])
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

    cv2.imwrite(str(dir0 / "000000.png"), img0)
    cv2.imwrite(str(dir1 / "000000.png"), img1)

    sift_rep_p = tmp_path / "sift_report.json"
    rc = run_cli(
        [
            "--view",
            f"cam0={dir0}",
            "--view",
            f"cam1={dir1}",
            "--rig",
            str(rig_p),
            "--min-matches",
            "20",
            "--min-inliers",
            "12",
            "--output-json",
            str(sift_rep_p),
            "--quiet",
        ]
    )
    assert rc == 0
    sift_rep = json.loads(sift_rep_p.read_text(encoding="utf-8"))
    assert sift_rep["sample_status"] == "scored"
    assert sift_rep["pairs"][0]["requested_rig_sampson"]["mean_px"] < 1.5
    assert sift_rep["pairs"][0]["fitted_sampson"]["mean_px"] < 1.5

    # Verify sample_outputs.json never substitutes vision_path when control_path is absent.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for v_idx, cname, frame_img in ((0, "cam0", img0), (1, "cam1", img1)):
        vp = tmp_path / f"vision_view{v_idx:02d}_{cname}.mp4"
        writer = cv2.VideoWriter(str(vp), fourcc, 10.0, (w, h), True)
        writer.write(cv2.cvtColor(frame_img, cv2.COLOR_GRAY2BGR))
        writer.release()

    rig_3848_p = tmp_path / "rig_3848.json"
    _write_pinhole_rig(rig_3848_p, width=3848, height=2168, in_media=False)
    so_no_ctrl_p = tmp_path / "sample_outputs_no_ctrl.json"
    so_no_ctrl_p.write_text(
        json.dumps({"sample_name": "no_ctrl", "sample_camera_keys": ["cam0", "cam1"], "vision_path": "vision.mp4"}),
        encoding="utf-8",
    )
    rep_no_ctrl_p = tmp_path / "rep_no_ctrl.json"
    assert (
        run_cli(
            [
                "--sample-outputs",
                str(so_no_ctrl_p),
                "--rig",
                str(rig_3848_p),
                "--frame-sync",
                "index",
                "--output-json",
                str(rep_no_ctrl_p),
                "--quiet",
            ]
        )
        == 2
    )
    rep_no_ctrl = json.loads(rep_no_ctrl_p.read_text(encoding="utf-8"))
    assert rep_no_ctrl["pairs"][0]["unscorable_reasons"] == ["unresolved_calibration_to_output_mapping"]


# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""L0 CPU unit tests for fixed-rig loading, pose/clock validation, media mapping, and pair discovery."""

from __future__ import annotations

import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cosmos_framework.datasets.generator.multiview.camera_geometry_contract import (
    CAMERA_CALIBRATION_SCHEMA,
    CAMERA_CALIBRATION_SCHEMA_V1_1,
    POSE_SCHEMA,
    TIMESTAMPS_SCHEMA,
)
from cosmos_framework.evaluation.auto_rig.rig import (
    discover_candidate_pairs,
    load_rig_json,
    load_rig_parquet_sidecars,
    load_rig_rdshq_tars,
    resize_and_center_crop_affine_np,
    resolve_pair_relative_pose,
    resolve_view_affine,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _make_ftheta_coeffs(width: int = 1924, height: int = 1084, focal: float = 960.0) -> list[float]:
    return [
        width * 0.5,
        height * 0.5,
        float(width),
        float(height),
        0.0,
        1.0 / focal,
        -1e-8,
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
    ]


def _tar_from_members(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def _write_parquet_table(path: Path, schema: pa.Schema, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path)


def test_load_wsm_and_structured_rig_json(tmp_path: Path) -> None:
    wsm_path = tmp_path / "wsm_rig.json"
    t0 = np.eye(4, dtype=np.float64)
    t1 = np.eye(4, dtype=np.float64)
    t1[0, 3] = 0.5
    wsm_payload = {
        "camera_front_wide_120fov": {
            "ftheta_intrinsics": _make_ftheta_coeffs(3848, 2168, 1800.0),
            "camera_to_vehicle": t0.tolist(),
        },
        "camera_front_tele_30fov": {
            "ftheta_intrinsics": _make_ftheta_coeffs(3848, 2168, 3600.0),
            "camera_to_vehicle": t1.tolist(),
        },
    }
    wsm_path.write_text(json.dumps(wsm_payload), encoding="utf-8")
    rig_wsm = load_rig_json(wsm_path)
    assert list(rig_wsm.cameras) == ["camera_front_wide_120fov", "camera_front_tele_30fov"]
    assert not rig_wsm.cameras["camera_front_wide_120fov"].calibration_in_media_domain

    struct_path = tmp_path / "custom_rig.json"
    struct_payload = {
        "calibration_in_media_domain": True,
        "geometry_units": "centimeters",
        "pairs": [["cam_left", "cam_right"]],
        "cameras": {
            "cam_left": {
                "camera_model": "pinhole",
                "distortion_model": "opencv",
                "distortion_coefficients": [-0.1, 0.02, 0.0, 0.0, 0.0],
                "fov_x_deg": 90.0,
                "width": 640,
                "height": 480,
                "extrinsic": {
                    "translation": [0.0, 25.0, 150.0],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                    "quaternion_order": "wxyz",
                    "direction": "sensor_FLU_to_vehicle_FLU",
                },
            },
            "cam_right": {
                "camera_model": "fisheye",
                "distortion_model": "equidistant",
                "distortion_coefficients": [0.01, -0.002, 0.0, 0.0],
                "fx": 320.0,
                "fy": 320.0,
                "cx": 320.0,
                "cy": 240.0,
                "width": 640,
                "height": 480,
                "extrinsic": {
                    "translation": [0.0, -25.0, 150.0],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                    "quaternion_order": "wxyz",
                    "direction": "sensor_FLU_to_vehicle_FLU",
                },
            },
        },
    }
    struct_path.write_text(json.dumps(struct_payload), encoding="utf-8")
    rig_custom = load_rig_json(struct_path)
    assert rig_custom.explicit_pairs == (("cam_left", "cam_right"),)
    t_lr, err = resolve_pair_relative_pose(rig_custom, "cam_left", "cam_right")
    assert err is None and t_lr is not None
    assert np.allclose(t_lr[:3, 3], [0.5, 0.0, 0.0], atol=1e-9)

    # Also verify the Quick Start JSON snippet in docs/auto_rig_adherence_evaluation.md loads cleanly.
    doc_path = Path(__file__).resolve().parents[3] / "docs" / "auto_rig_adherence_evaluation.md"
    doc_text = doc_path.read_text(encoding="utf-8")
    json_fence = doc_text.split("```json\n", 1)[1].split("\n```", 1)[0]
    doc_rig_path = tmp_path / "doc_custom_rig.json"
    doc_rig_path.write_text(json_fence, encoding="utf-8")
    doc_rig = load_rig_json(doc_rig_path)
    t_doc, err_doc = resolve_pair_relative_pose(
        doc_rig,
        "camera_front_wide_120fov",
        "camera_cross_left_120fov",
    )
    assert err_doc is None and t_doc is not None


def test_rdshq_tar_pose_validation_modes(tmp_path: Path) -> None:
    coeffs = np.asarray(_make_ftheta_coeffs(1924, 1084, 960.0), dtype=np.float64)
    ftheta_bytes = _tar_from_members(
        {
            "clip.ftheta_intrinsic.camera_front_wide_120fov.npy": _npy_bytes(coeffs),
            "clip.ftheta_intrinsic.camera_cross_left_120fov.npy": _npy_bytes(coeffs),
            "clip.ftheta_intrinsic.camera_orphan.npy": _npy_bytes(coeffs),
        }
    )
    ftheta_p = tmp_path / "clip.ftheta.tar"
    ftheta_p.write_bytes(ftheta_bytes)

    pose_a0 = np.eye(4, dtype=np.float64)
    pose_b0 = np.eye(4, dtype=np.float64)
    pose_b0[0, 3] = 0.6

    pose_single_p = tmp_path / "pose_single.tar"
    pose_single_p.write_bytes(
        _tar_from_members(
            {
                "clip.000000.pose.camera_front_wide_120fov.npy": _npy_bytes(pose_a0),
                "clip.000000.pose.camera_cross_left_120fov.npy": _npy_bytes(pose_b0),
            }
        )
    )
    rig_single = load_rig_rdshq_tars(ftheta_p, pose_single_p)
    _, err_fixed = resolve_pair_relative_pose(
        rig_single,
        "camera_front_wide_120fov",
        "camera_cross_left_120fov",
        pose_rig_mode="verify_fixed",
    )
    assert err_fixed == "insufficient_shared_pose_frames"

    t_snap, err_snap = resolve_pair_relative_pose(
        rig_single,
        "camera_front_wide_120fov",
        "camera_cross_left_120fov",
        pose_rig_mode="single_frame_snapshot",
    )
    assert err_snap is None and t_snap is not None and math.isclose(float(t_snap[0, 3]), 0.6)

    _, err_missing = resolve_pair_relative_pose(
        rig_single,
        "camera_front_wide_120fov",
        "camera_orphan",
        pose_rig_mode="single_frame_snapshot",
    )
    assert err_missing == "missing_camera_pose"

    pose_b1_drifted = pose_b0.copy()
    pose_b1_drifted[0, 3] = 0.65
    pose_drift_p = tmp_path / "pose_drift.tar"
    pose_drift_p.write_bytes(
        _tar_from_members(
            {
                "clip.000000.pose.camera_front_wide_120fov.npy": _npy_bytes(pose_a0),
                "clip.000001.pose.camera_front_wide_120fov.npy": _npy_bytes(pose_a0),
                "clip.000000.pose.camera_cross_left_120fov.npy": _npy_bytes(pose_b0),
                "clip.000001.pose.camera_cross_left_120fov.npy": _npy_bytes(pose_b1_drifted),
            }
        )
    )
    rig_drift = load_rig_rdshq_tars(ftheta_p, pose_drift_p)
    _, err_drift = resolve_pair_relative_pose(
        rig_drift,
        "camera_front_wide_120fov",
        "camera_cross_left_120fov",
    )
    assert err_drift == "non_rigid_relative_pose"


def test_parquet_sidecars_distinct_clocks_and_v1_1_domain(tmp_path: Path) -> None:
    cam_a_dir = tmp_path / "cam_a"
    cam_b_dir = tmp_path / "cam_b"

    _write_parquet_table(
        cam_a_dir / "calibration.parquet",
        CAMERA_CALIBRATION_SCHEMA_V1_1,
        [
            {
                "stream_id": "cam_a",
                "camera_model": "ftheta",
                "distortion_model": "nvidia_ftheta_polynomial",
                "distortion_coefficients": [0.0, 1.0 / 960.0, 0.0, 0.0],
                "fx_px": 960.0,
                "fy_px": 960.0,
                "cx_px": 960.0,
                "cy_px": 540.0,
                "width_px": 1920,
                "height_px": 1080,
                "pixel_to_native_scale_x": 1.0,
                "pixel_to_native_scale_y": 1.0,
            }
        ],
    )
    _write_parquet_table(
        cam_b_dir / "calibration.parquet",
        CAMERA_CALIBRATION_SCHEMA,
        [
            {
                "stream_id": "cam_b",
                "camera_model": "pinhole",
                "distortion_model": "none",
                "distortion_coefficients": [],
                "fx_px": 960.0,
                "fy_px": 960.0,
                "cx_px": 960.0,
                "cy_px": 540.0,
                "width_px": 1920,
                "height_px": 1080,
            }
        ],
    )

    for sid, sdir, x_pos in (("cam_a", cam_a_dir, 0.0), ("cam_b", cam_b_dir, 0.4)):
        _write_parquet_table(
            sdir / "pose.parquet",
            POSE_SCHEMA,
            [
                {
                    "stream_id": sid,
                    "sample_index": 0,
                    "episode_time_ns": 1_000_000,
                    "position_x_m": x_pos,
                    "position_y_m": 0.0,
                    "position_z_m": 0.0,
                    "orientation_qx": 0.0,
                    "orientation_qy": 0.0,
                    "orientation_qz": 0.0,
                    "orientation_qw": 1.0,
                },
                {
                    "stream_id": sid,
                    "sample_index": 1,
                    "episode_time_ns": 1_000_000,
                    "position_x_m": x_pos,
                    "position_y_m": 0.0,
                    "position_z_m": 0.0,
                    "orientation_qx": 0.0,
                    "orientation_qy": 0.0,
                    "orientation_qz": 0.0,
                    "orientation_qw": 1.0,
                },
            ],
        )

    rig_rep = load_rig_parquet_sidecars(tmp_path)
    assert rig_rep.cameras["cam_a"].calibration_in_media_domain is True
    assert rig_rep.cameras["cam_b"].calibration_in_media_domain is False
    _, err_rep = resolve_pair_relative_pose(rig_rep, "cam_a", "cam_b", pose_rig_mode="verify_fixed")
    assert err_rep == "insufficient_shared_pose_frames"
    t_snap, err_snap = resolve_pair_relative_pose(rig_rep, "cam_a", "cam_b", pose_rig_mode="single_frame_snapshot")
    assert err_snap is None and t_snap is not None

    _write_parquet_table(
        cam_b_dir / "pose.parquet",
        POSE_SCHEMA,
        [
            {
                "stream_id": "cam_b",
                "sample_index": 0,
                "episode_time_ns": 1_000_000,
                "position_x_m": 0.4,
                "position_y_m": 0.0,
                "position_z_m": 0.0,
                "orientation_qx": 0.0,
                "orientation_qy": 0.0,
                "orientation_qz": 0.0,
                "orientation_qw": 1.0,
            },
            {
                "stream_id": "cam_b",
                "sample_index": 1,
                "episode_time_ns": 2_999_999,
                "position_x_m": 0.4,
                "position_y_m": 0.0,
                "position_z_m": 0.0,
                "orientation_qx": 0.0,
                "orientation_qy": 0.0,
                "orientation_qz": 0.0,
                "orientation_qw": 1.0,
            },
        ],
    )
    rig_mis = load_rig_parquet_sidecars(tmp_path)
    _, err_mis = resolve_pair_relative_pose(rig_mis, "cam_a", "cam_b")
    assert err_mis == "pose_timestamp_mismatch"

    for sid, sdir, x_pos in (("cam_a", cam_a_dir, 0.0), ("cam_b", cam_b_dir, 0.4)):
        _write_parquet_table(
            sdir / "pose.parquet",
            POSE_SCHEMA,
            [
                {
                    "stream_id": sid,
                    "sample_index": idx,
                    "episode_time_ns": (idx + 1) * 33_333_333,
                    "position_x_m": x_pos,
                    "position_y_m": 0.0,
                    "position_z_m": 0.0,
                    "orientation_qx": 0.0,
                    "orientation_qy": 0.0,
                    "orientation_qz": 0.0,
                    "orientation_qw": 1.0,
                }
                for idx in (0, 1)
            ],
        )
    rig_ok = load_rig_parquet_sidecars(tmp_path)
    t_ab, err_ok = resolve_pair_relative_pose(rig_ok, "cam_a", "cam_b")
    assert err_ok is None and t_ab is not None and math.isclose(float(t_ab[0, 3]), 0.4)

    _write_parquet_table(
        cam_a_dir / "timestamps.parquet",
        TIMESTAMPS_SCHEMA,
        [
            {
                "stream_id": "cam_a",
                "sample_index": 0,
                "native_timestamp_ns": 100_000_000,
                "episode_time_ns": 33_333_333,
            },
            {
                "stream_id": "cam_a",
                "sample_index": 1,
                "native_timestamp_ns": 200_000_000,
                "episode_time_ns": 99_999_999,
            },
        ],
    )
    rig_ts_bad = load_rig_parquet_sidecars(tmp_path)
    _, err_ts_bad = resolve_pair_relative_pose(rig_ts_bad, "cam_a", "cam_b")
    assert err_ts_bad == "pose_timestamp_mismatch"


def test_camera_local_invalid_pose_isolated_in_parquet_and_rdshq_tars(tmp_path: Path) -> None:
    # 1. Three-camera Parquet rig where cam_bad has a zero quaternion [0, 0, 0, 0]:
    # healthy pair (cam_0, cam_1) still resolves cleanly while cam_bad pairs report invalid_camera_extrinsic.
    pq_root = tmp_path / "pq3"
    for sid, x_pos, qw in (("cam_0", 0.0, 1.0), ("cam_1", 0.5, 1.0), ("cam_bad", 1.0, 0.0)):
        sdir = pq_root / sid
        _write_parquet_table(
            sdir / "calibration.parquet",
            CAMERA_CALIBRATION_SCHEMA,
            [
                {
                    "stream_id": sid,
                    "camera_model": "pinhole",
                    "distortion_model": "none",
                    "distortion_coefficients": [],
                    "fx_px": 500.0,
                    "fy_px": 500.0,
                    "cx_px": 320.0,
                    "cy_px": 240.0,
                    "width_px": 640,
                    "height_px": 480,
                }
            ],
        )
        _write_parquet_table(
            sdir / "pose.parquet",
            POSE_SCHEMA,
            [
                {
                    "stream_id": sid,
                    "sample_index": idx,
                    "episode_time_ns": (idx + 1) * 10_000_000,
                    "position_x_m": x_pos,
                    "position_y_m": 0.0,
                    "position_z_m": 0.0,
                    "orientation_qx": 0.0,
                    "orientation_qy": 0.0,
                    "orientation_qz": 0.0,
                    "orientation_qw": qw,
                }
                for idx in (0, 1)
            ],
        )

    rig_pq = load_rig_parquet_sidecars(pq_root)
    assert rig_pq.cameras["cam_bad"].extrinsic_error == "invalid_camera_extrinsic"
    obs = {"cam_0": (640, 480), "cam_1": (640, 480), "cam_bad": (640, 480)}
    affs = {cid: resolve_view_affine(rig_pq.cameras[cid], obs[cid], assume_calibration_is_media=True) for cid in obs}
    selected, geom = discover_candidate_pairs(rig_pq, list(obs.keys()), obs, affs, pair_mode="auto_overlap")
    assert ("cam_0", "cam_1") in selected
    assert geom[("cam_0", "cam_1")][1] == []
    assert geom[("cam_0", "cam_bad")][1] == ["invalid_camera_extrinsic"]
    assert geom[("cam_1", "cam_bad")][1] == ["invalid_camera_extrinsic"]

    # 2. Three-camera RDS-HQ tar rig where camera_bad has a singular 4x4 pose matrix:
    coeffs = np.asarray(_make_ftheta_coeffs(1924, 1084, 960.0), dtype=np.float64)
    ft_p = tmp_path / "three.ftheta.tar"
    ft_p.write_bytes(
        _tar_from_members(
            {
                "clip.ftheta_intrinsic.camera_a.npy": _npy_bytes(coeffs),
                "clip.ftheta_intrinsic.camera_b.npy": _npy_bytes(coeffs),
                "clip.ftheta_intrinsic.camera_bad.npy": _npy_bytes(coeffs),
            }
        )
    )
    p_a = np.eye(4, dtype=np.float64)
    p_b = np.eye(4, dtype=np.float64)
    p_b[0, 3] = 0.5
    p_singular = np.zeros((4, 4), dtype=np.float64)
    p_singular[3, 3] = 1.0
    pose_p = tmp_path / "three.pose.tar"
    pose_p.write_bytes(
        _tar_from_members(
            {
                "clip.000000.pose.camera_a.npy": _npy_bytes(p_a),
                "clip.000001.pose.camera_a.npy": _npy_bytes(p_a),
                "clip.000000.pose.camera_b.npy": _npy_bytes(p_b),
                "clip.000001.pose.camera_b.npy": _npy_bytes(p_b),
                "clip.000000.pose.camera_bad.npy": _npy_bytes(p_singular),
                "clip.000001.pose.camera_bad.npy": _npy_bytes(p_singular),
            }
        )
    )
    rig_tar = load_rig_rdshq_tars(ft_p, pose_p)
    t_ab_tar, err_ab_tar = resolve_pair_relative_pose(rig_tar, "camera_a", "camera_b")
    assert err_ab_tar is None and t_ab_tar is not None
    _, err_bad_tar = resolve_pair_relative_pose(rig_tar, "camera_a", "camera_bad")
    assert err_bad_tar == "invalid_camera_extrinsic"


def test_evidence_backed_affine_and_equal_size_mads_and_1719_parity(tmp_path: Path) -> None:
    rig_path = tmp_path / "rig.json"
    rig_payload = {
        "cam_mads": {
            "ftheta_intrinsics": _make_ftheta_coeffs(1924, 1084, 960.0),
            "camera_to_vehicle": np.eye(4).tolist(),
        },
        "cam_1719": {
            "ftheta_intrinsics": _make_ftheta_coeffs(1719, 1080, 900.0),
            "camera_to_vehicle": np.eye(4).tolist(),
        },
        "cam_square": {
            "ftheta_intrinsics": _make_ftheta_coeffs(320, 320, 160.0),
            "camera_to_vehicle": np.eye(4).tolist(),
        },
    }
    rig_path.write_text(json.dumps(rig_payload), encoding="utf-8")
    rig = load_rig_json(rig_path)

    # 1. Equal-endpoint 320x320 -> 640x480 -> 320x320: omitted evidence is unresolved, explicit resolves non-identity.
    aff_no_ev, err_no_ev, _ = resolve_view_affine(rig.cameras["cam_square"], (320, 320))
    assert aff_no_ev is None and err_no_ev == "unresolved_calibration_to_output_mapping"

    aff_cropped, err_cropped, _ = resolve_view_affine(
        rig.cameras["cam_square"],
        (320, 320),
        cli_media_size=(640, 480),
        cli_media_mapping="wsm_scale",
    )
    assert err_cropped is None and aff_cropped is not None
    assert not np.allclose(aff_cropped, np.eye(3))
    expected_cropped = resize_and_center_crop_affine_np((480, 640), (320, 320)) @ np.diag([2.0, 1.5, 1.0])
    assert np.allclose(aff_cropped, expected_cropped, atol=1e-12)

    # 2. Equal-size 1924x1084 MADS declared-mapping parity between explicit media_size and WSM control_path header.
    aff_explicit, err_exp, _ = resolve_view_affine(
        rig.cameras["cam_mads"],
        (640, 360),
        cli_media_size=(1924, 1084),
        cli_media_mapping="mads_rdshq_full_frame_v1",
    )
    aff_header, err_hdr, _ = resolve_view_affine(
        rig.cameras["cam_mads"],
        (640, 360),
        wsm_control_header_wh=(1924, 1084),
        cli_media_mapping="mads_rdshq_full_frame_v1",
    )
    assert err_exp is None and err_hdr is None and aff_explicit is not None and aff_header is not None
    assert np.allclose(aff_explicit, aff_header, atol=1e-15)
    expected_mads = resize_and_center_crop_affine_np((1084, 1924), (360, 640)) @ np.array(
        [[1.0, 0.0, -0.25], [0.0, 1.0, -0.25], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    assert np.allclose(aff_explicit, expected_mads, atol=1e-12)

    # 3. MADS 1719x1080 -> 1720x1080 full-frame export before Auto center-crop to 960x540.
    aff_1719, err_1719, _ = resolve_view_affine(
        rig.cameras["cam_1719"],
        (960, 540),
        resize_policy="mads_center_crop",
        override_camera_resize_policy=True,
    )
    assert err_1719 is None and aff_1719 is not None
    assert math.isfinite(float(np.linalg.det(aff_1719[:2, :2])))


def test_auto_overlap_preserves_unscorable_and_zero_baseline_pairs(tmp_path: Path) -> None:
    rig_path = tmp_path / "rig3.json"
    t_id = np.eye(4, dtype=np.float64)
    rig_payload = {
        "cameras": {
            "cam0": {
                "ftheta_intrinsics": _make_ftheta_coeffs(640, 360, 320.0),
                "calibration_in_media_domain": True,
                "camera_to_vehicle": t_id.tolist(),
            },
            "cam1": {
                "ftheta_intrinsics": _make_ftheta_coeffs(640, 360, 320.0),
                "calibration_in_media_domain": True,
                "camera_to_vehicle": t_id.tolist(),
            },
            "cam2_unresolved": {
                "ftheta_intrinsics": _make_ftheta_coeffs(3848, 2168, 1800.0),
                "calibration_in_media_domain": False,
                "camera_to_vehicle": t_id.tolist(),
            },
        }
    }
    rig_path.write_text(json.dumps(rig_payload), encoding="utf-8")
    rig = load_rig_json(rig_path)
    obs = {"cam0": (640, 360), "cam1": (640, 360), "cam2_unresolved": (640, 360)}
    affs = {cid: resolve_view_affine(rig.cameras[cid], obs[cid]) for cid in obs}

    selected, geom = discover_candidate_pairs(rig, list(obs.keys()), obs, affs, pair_mode="auto_overlap")
    assert ("cam0", "cam1") in selected
    assert geom[("cam0", "cam1")][1] == []
    assert ("cam0", "cam2_unresolved") in selected
    assert geom[("cam0", "cam2_unresolved")][1] == ["unresolved_calibration_to_output_mapping"]


def test_rdshq_tars_skip_non_matching_members_and_reject_empty(tmp_path: Path) -> None:
    coeffs = np.asarray(_make_ftheta_coeffs(1924, 1084, 960.0), dtype=np.float64)
    pose_a0 = np.eye(4, dtype=np.float64)
    pose_b0 = np.eye(4, dtype=np.float64)
    pose_b0[0, 3] = 0.6

    ftheta_p = tmp_path / "clip.ftheta.tar"
    ftheta_p.write_bytes(
        _tar_from_members(
            {
                "metadata.json": b'{"version": 1}',
                "nested/clip.extra_info.npy": _npy_bytes(np.zeros((2, 2), dtype=np.float64)),
                "clip.ftheta_intrinsic.camera_front_wide_120fov.npy": _npy_bytes(coeffs),
                "clip.ftheta_intrinsic.camera_cross_left_120fov.npy": _npy_bytes(coeffs),
            }
        )
    )
    pose_p = tmp_path / "clip.pose.tar"
    pose_p.write_bytes(
        _tar_from_members(
            {
                "README.txt": b"ego pose included alongside cameras",
                "clip.000000.ego_pose.npy": _npy_bytes(np.eye(4, dtype=np.float64)),
                "clip.000000.pose.camera_front_wide_120fov.npy": _npy_bytes(pose_a0),
                "clip.000000.pose.camera_cross_left_120fov.npy": _npy_bytes(pose_b0),
            }
        )
    )

    rig = load_rig_rdshq_tars(ftheta_p, pose_p)
    assert set(rig.cameras.keys()) == {"camera_front_wide_120fov", "camera_cross_left_120fov"}

    empty_pose_p = tmp_path / "clip.empty_pose.tar"
    empty_pose_p.write_bytes(
        _tar_from_members(
            {
                "README.txt": b"no camera pose members",
                "clip.000000.ego_pose.npy": _npy_bytes(np.eye(4, dtype=np.float64)),
            }
        )
    )
    with pytest.raises(ValueError, match="no camera pose .npy members found"):
        load_rig_rdshq_tars(ftheta_p, empty_pose_p)

    empty_ftheta_p = tmp_path / "clip.empty_ftheta.tar"
    empty_ftheta_p.write_bytes(_tar_from_members({"metadata.json": b"{}"}))
    with pytest.raises(ValueError, match="no camera ftheta_intrinsic .npy members found"):
        load_rig_rdshq_tars(empty_ftheta_p, pose_p)

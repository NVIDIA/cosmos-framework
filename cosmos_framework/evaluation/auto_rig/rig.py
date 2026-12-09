# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Fixed-rig camera calibration, pose clock validation, media-to-output mapping, and pair discovery."""

from __future__ import annotations

import io
import json
import math
import re
import tarfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from cosmos_framework.data.generator.conditioning.camera_rays import (
    SUPPORTED_RAY_CAMERA_MODELS,
    unproject_calibration,
)
from cosmos_framework.datasets.generator.multiview.camera_geometry_contract import (
    CAMERA_CALIBRATION_SCHEMA,
    CAMERA_CALIBRATION_SCHEMA_V1_1,
    POSE_SCHEMA,
    TIMESTAMPS_SCHEMA,
    TIMESTAMPS_SCHEMA_V1_1,
    Matrix4,
    QuaternionXyzw,
    normalize_quaternion_xyzw,
    quaternion_xyzw_to_rotation_matrix,
    validate_camera_to_world_matrix,
)
from cosmos_framework.datasets.generator.multiview.camera_geometry_native import (
    MADS_FULL_FRAME_EXPORT,
    mads_media_from_calibration,
    parse_ftheta_intrinsic,
)

RESIZE_POLICIES: tuple[str, ...] = (
    "auto_center_crop",
    "mads_center_crop",
    "wsm_scale",
    "pixel_center",
    "exact",
)
MEDIA_MAPPINGS: tuple[str, ...] = (
    MADS_FULL_FRAME_EXPORT,
    "wsm_scale",
    "pixel_center",
    "identity",
)
POSE_RIG_MODES: tuple[str, ...] = ("verify_fixed", "single_frame_snapshot")
PAIR_MODES: tuple[str, ...] = ("auto_overlap", "all", "explicit")

# Right-multiplying a sensor_FLU_to_vehicle_FLU rotation by _FLU_FROM_OPENCV maps
# OpenCV camera axes (+x right, +y down, +z forward) into FLU (+X forward, +Y left, +Z up).
_FLU_FROM_OPENCV = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# Default MADS RDS-HQ full-frame exported media resolutions keyed by (cal_w, cal_h).
_MADS_DEFAULT_MEDIA_WH_BY_CALIBRATION_WH: dict[tuple[int, int], tuple[int, int]] = {
    (1924, 1084): (1920, 1080),
    (1920, 1080): (1920, 1080),
    (1719, 1080): (1720, 1080),
    (1350, 1080): (1920, 1536),
}

_TOP_LEVEL_RIG_KEYS = frozenset(
    {
        "cameras",
        "pairs",
        "calibration_in_media_domain",
        "resize_policy",
        "media_size",
        "media_mapping",
        "geometry_units",
    }
)


@dataclass(frozen=True)
class RigCamera:
    """Single camera calibration and static or multi-frame extrinsic representation."""

    camera_id: str
    calibration: dict[str, Any] | None
    calibration_error: str | None = None
    calibration_error_detail: str | None = None
    calibration_in_media_domain: bool = False
    explicit_output_from_calibration: np.ndarray | None = None
    resize_policy: str | None = None
    media_size: tuple[int, int] | None = None  # (W_media, H_media)
    media_mapping: str | None = None
    static_camera_to_rig: np.ndarray | None = None  # [4, 4] OpenCV camera -> rig
    extrinsic_error: str | None = None
    extrinsic_error_detail: str | None = None
    poses_by_key: dict[int, np.ndarray] | None = None
    pose_episode_time_ns: dict[int, int] | None = None
    timestamps_episode_time_ns: dict[int, int] | None = None

    @property
    def calibration_size_wh(self) -> tuple[int, int] | None:
        if self.calibration is None:
            return None
        w = self.calibration.get("width_px")
        h = self.calibration.get("height_px")
        if w is None or h is None:
            return None
        return int(w), int(h)


@dataclass(frozen=True)
class RigSpec:
    """Complete fixed-rig specification across cameras and optional declared pairs."""

    cameras: dict[str, RigCamera]
    explicit_pairs: tuple[tuple[str, str], ...] | None = None
    pose_source_kind: Literal["static", "rdshq_tar", "parquet"] = "static"
    provenance: dict[str, Any] = field(default_factory=dict)


def resize_and_center_crop_affine_np(source_hw: tuple[int, int], target_hw: tuple[int, int]) -> np.ndarray:
    """NumPy equivalent of ``video_preprocess.resize_and_center_crop_affine`` without torchvision."""
    (orig_h, orig_w), (target_h, target_w) = source_hw, target_hw
    if min(orig_h, orig_w, target_h, target_w) <= 0:
        raise ValueError(f"Image sizes must be positive, got source={source_hw}, target={target_hw}.")
    scaling_ratio = max(target_w / orig_w, target_h / orig_h)
    resize_h = int(math.ceil(scaling_ratio * orig_h))
    resize_w = int(math.ceil(scaling_ratio * orig_w))
    top = int(round((resize_h - target_h) / 2.0))
    left = int(round((resize_w - target_w) / 2.0))
    sx = resize_w / orig_w
    sy = resize_h / orig_h
    return np.array(
        [
            [sx, 0.0, (sx - 1.0) / 2.0 - left],
            [0.0, sy, (sy - 1.0) / 2.0 - top],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def validate_invertible_affine(matrix: Any) -> tuple[np.ndarray | None, str | None]:
    """Validate that a 3x3 calibration-to-image transform is a finite invertible 2D affine."""
    try:
        arr = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        return None, f"non-numeric 3x3 affine: {exc}"
    if arr.shape != (3, 3) or not np.isfinite(arr).all():
        return None, f"expected finite (3, 3) affine, got shape {arr.shape}"
    if not np.allclose(arr[2], np.array([0.0, 0.0, 1.0]), atol=1e-9, rtol=0.0):
        return None, "3x3 calibration transform must be affine with bottom row [0, 0, 1]"
    det = float(np.linalg.det(arr[:2, :2]))
    if not math.isfinite(det) or abs(det) < 1e-12:
        return None, f"3x3 affine linear block is singular (det={det})"
    normalized = arr.copy()
    normalized[2] = [0.0, 0.0, 1.0]
    return normalized, None


def validate_camera_calibration(calibration: Mapping[str, Any] | None) -> tuple[dict[str, Any] | None, str | None]:
    """Globally validate lens parameters and probe optical-axis unprojection."""
    if calibration is None or not isinstance(calibration, Mapping):
        return None, "missing camera calibration mapping"
    required = (
        "camera_model",
        "distortion_model",
        "distortion_coefficients",
        "fx_px",
        "fy_px",
        "cx_px",
        "cy_px",
        "width_px",
        "height_px",
    )
    for key in required:
        if key not in calibration:
            return None, f"missing calibration field {key!r}"
    try:
        model = str(calibration["camera_model"])
        distortion = str(calibration["distortion_model"])
        coeffs = [float(v) for v in calibration["distortion_coefficients"]]
        fx = float(calibration["fx_px"])
        fy = float(calibration["fy_px"])
        cx = float(calibration["cx_px"])
        cy = float(calibration["cy_px"])
        width = float(calibration["width_px"])
        height = float(calibration["height_px"])
    except (TypeError, ValueError) as exc:
        return None, f"invalid numeric calibration field: {exc}"

    if model not in SUPPORTED_RAY_CAMERA_MODELS:
        return None, f"unsupported camera_model {model!r}"
    if width <= 0 or height <= 0 or not all(math.isfinite(v) for v in (fx, fy, cx, cy, width, height, *coeffs)):
        return None, "non-positive image size or non-finite calibration scalar"
    if min(fx, fy) <= 0:
        return None, f"non-positive focal length fx={fx}, fy={fy}"
    if not (0.0 <= cx <= width and 0.0 <= cy <= height):
        return None, f"principal point ({cx}, {cy}) outside calibration domain ({width}, {height})"

    if model == "ftheta":
        if distortion != "ftheta" or len(coeffs) not in (11, 14):
            return None, "ftheta requires distortion_model='ftheta' and 11 or 14 coefficients"
        if min(coeffs[2], coeffs[3]) <= 0:
            return None, "ftheta calibration width/height must be positive"
        if coeffs[5] <= 0:
            return None, "ftheta linear polynomial slope must be positive at optical axis"
        c, d, e = coeffs[11:] if len(coeffs) == 14 else (1.0, 0.0, 0.0)
        if abs(c - d * e) < 1e-12:
            return None, "ftheta affine lens matrix is singular"
        probe_xy = torch.tensor([[coeffs[0], coeffs[1]]], dtype=torch.float64)
    elif model == "pinhole":
        if distortion == "none":
            if len(coeffs) != 0:
                return None, "pinhole distortion_model='none' must have empty distortion_coefficients"
        elif distortion == "opencv":
            if len(coeffs) not in (4, 5, 8, 12, 14):
                return None, f"pinhole opencv distortion requires 4, 5, 8, 12, or 14 coefficients, got {len(coeffs)}"
        else:
            return None, f"unsupported pinhole distortion_model {distortion!r}"
        probe_xy = torch.tensor([[cx, cy]], dtype=torch.float64)
    elif model == "fisheye":
        if distortion != "equidistant" or len(coeffs) != 4:
            return None, "fisheye calibration requires distortion_model='equidistant' and 4 coefficients"
        probe_xy = torch.tensor([[cx, cy]], dtype=torch.float64)
    else:
        return None, f"unsupported camera_model {model!r}"

    normalized = {
        "camera_model": model,
        "distortion_model": distortion,
        "distortion_coefficients": coeffs,
        "fx_px": fx,
        "fy_px": fy,
        "cx_px": cx,
        "cy_px": cy,
        "width_px": int(round(width)) if float(width).is_integer() else width,
        "height_px": int(round(height)) if float(height).is_integer() else height,
    }
    try:
        ray = unproject_calibration(probe_xy, normalized)
    except ValueError as exc:
        return None, f"optical-axis probe failed: {exc}"
    if ray.shape != (1, 3) or not torch.isfinite(ray).all() or float(ray[0, 2]) <= 0.0:
        return None, "optical-axis probe produced invalid ray"
    return normalized, None


def _parse_size_wh(raw: Any, *, field_name: str) -> tuple[int, int]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 2:
        raise ValueError(f"{field_name} must be a 2-element [width, height] sequence, got {raw!r}")
    w, h = int(raw[0]), int(raw[1])
    if float(raw[0]) != w or float(raw[1]) != h or w <= 0 or h <= 0:
        raise ValueError(f"{field_name} requires positive integer [width, height], got {raw!r}")
    return w, h


def _parse_pair_list(raw_pairs: Sequence[Any]) -> tuple[tuple[str, str], ...]:
    parsed: list[tuple[str, str]] = []
    seen_undirected: set[frozenset[str]] = set()
    for item in raw_pairs:
        if isinstance(item, str):
            sep = ":" if ":" in item else ","
            parts = [p.strip() for p in item.split(sep)]
        elif isinstance(item, Sequence) and len(item) == 2:
            parts = [str(item[0]).strip(), str(item[1]).strip()]
        elif isinstance(item, Mapping) and "camera_0" in item and "camera_1" in item:
            parts = [str(item["camera_0"]).strip(), str(item["camera_1"]).strip()]
        else:
            raise ValueError(f"Invalid camera pair specification: {item!r}")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid camera pair specification: {item!r}")
        cam0, cam1 = parts[0], parts[1]
        if cam0 == cam1:
            raise ValueError(f"Self-pair ({cam0!r}, {cam1!r}) is not allowed")
        undirected = frozenset((cam0, cam1))
        if undirected in seen_undirected:
            raise ValueError(f"Duplicate or reversed camera pair ({cam0!r}, {cam1!r}) is not allowed")
        seen_undirected.add(undirected)
        parsed.append((cam0, cam1))
    return tuple(parsed)


def _parse_camera_calibration_from_json(
    camera_id: str, spec: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    if "ftheta_intrinsics" in spec:
        raw_ftheta = spec["ftheta_intrinsics"]
        if not isinstance(raw_ftheta, Sequence) or isinstance(raw_ftheta, (str, bytes)):
            return None, f"{camera_id}: ftheta_intrinsics must be a numeric sequence"
        try:
            values = [float(v) for v in raw_ftheta]
        except (TypeError, ValueError) as exc:
            return None, f"{camera_id}: invalid ftheta_intrinsics: {exc}"
        if len(values) not in (11, 14) or values[5] == 0.0:
            return None, f"{camera_id}: ftheta_intrinsics requires 11 or 14 coefficients with non-zero linear term"
        focal = abs(1.0 / values[5])
        candidate = {
            "camera_model": "ftheta",
            "distortion_model": "ftheta",
            "distortion_coefficients": values,
            "fx_px": focal,
            "fy_px": focal,
            "cx_px": values[0],
            "cy_px": values[1],
            "width_px": values[2],
            "height_px": values[3],
        }
        return validate_camera_calibration(candidate)

    model = str(spec.get("camera_model") or spec.get("model") or "pinhole")
    if "width" not in spec and "width_px" not in spec:
        return None, f"{camera_id}: missing camera width/width_px"
    if "height" not in spec and "height_px" not in spec:
        return None, f"{camera_id}: missing camera height/height_px"
    try:
        width = float(spec.get("width_px", spec.get("width")))
        height = float(spec.get("height_px", spec.get("height")))
    except (TypeError, ValueError) as exc:
        return None, f"{camera_id}: invalid width/height: {exc}"

    if model == "ftheta":
        coeffs_raw = spec.get("distortion_coefficients")
        if coeffs_raw is None and ("bw_poly" in spec or "fw_poly" in spec):
            if "bw_poly" in spec and "fw_poly" in spec:
                return None, f"{camera_id}: specify either bw_poly or fw_poly, not both"
            is_bw = 1.0 if "bw_poly" in spec else 0.0
            poly_raw = spec["bw_poly"] if is_bw > 0 else spec["fw_poly"]
            if not isinstance(poly_raw, Sequence) or isinstance(poly_raw, (str, bytes)) or not 2 <= len(poly_raw) <= 6:
                return None, f"{camera_id}: ftheta polynomial requires 2..6 coefficients"
            poly = [float(v) for v in poly_raw] + [0.0] * (6 - len(poly_raw))
            cx = float(spec.get("cx_px", spec.get("cx", width / 2.0)))
            cy = float(spec.get("cy_px", spec.get("cy", height / 2.0)))
            cde = [float(v) for v in spec["linear_cde"]] if "linear_cde" in spec else []
            if cde and len(cde) != 3:
                return None, f"{camera_id}: linear_cde must have 3 elements"
            coeffs_raw = [cx, cy, width, height, *poly, is_bw, *cde]
        if not isinstance(coeffs_raw, Sequence) or isinstance(coeffs_raw, (str, bytes)):
            return None, f"{camera_id}: missing ftheta distortion_coefficients"
        try:
            values = [float(v) for v in coeffs_raw]
        except (TypeError, ValueError) as exc:
            return None, f"{camera_id}: invalid ftheta coefficients: {exc}"
        if len(values) not in (11, 14) or values[5] == 0.0:
            return None, f"{camera_id}: ftheta requires 11 or 14 coefficients with non-zero linear term"
        focal = abs(1.0 / values[5])
        candidate = {
            "camera_model": "ftheta",
            "distortion_model": str(spec.get("distortion_model", "ftheta")),
            "distortion_coefficients": values,
            "fx_px": float(spec.get("fx_px", spec.get("fx", focal))),
            "fy_px": float(spec.get("fy_px", spec.get("fy", focal))),
            "cx_px": float(spec.get("cx_px", spec.get("cx", values[0]))),
            "cy_px": float(spec.get("cy_px", spec.get("cy", values[1]))),
            "width_px": width,
            "height_px": height,
        }
        return validate_camera_calibration(candidate)

    has_fov = "fov_x_deg" in spec or "fov_y_deg" in spec
    has_focal = any(k in spec for k in ("fx", "fy", "fx_px", "fy_px"))
    if has_fov and has_focal:
        return None, f"{camera_id}: specify either fov_x_deg/fov_y_deg or fx/fy, not both"
    try:
        if has_fov:
            if "fov_x_deg" not in spec:
                return None, f"{camera_id}: fov_x_deg is required when using FOV pinhole specification"
            fov_x_deg = float(spec["fov_x_deg"])
            if not (0.0 < fov_x_deg < 180.0):
                return None, f"{camera_id}: fov_x_deg must lie in (0, 180), got {fov_x_deg}"
            fx = width / (2.0 * math.tan(math.radians(fov_x_deg) * 0.5))
            if spec.get("fov_y_deg") is not None:
                fov_y_deg = float(spec["fov_y_deg"])
                if not (0.0 < fov_y_deg < 180.0):
                    return None, f"{camera_id}: fov_y_deg must lie in (0, 180), got {fov_y_deg}"
                fy = height / (2.0 * math.tan(math.radians(fov_y_deg) * 0.5))
            else:
                fy = fx
        else:
            if not (("fx" in spec or "fx_px" in spec) and ("fy" in spec or "fy_px" in spec)):
                return None, f"{camera_id}: missing fx/fy or fov_x_deg"
            fx = float(spec.get("fx_px", spec.get("fx")))
            fy = float(spec.get("fy_px", spec.get("fy")))
        cx = float(spec.get("cx_px", spec.get("cx", width / 2.0)))
        cy = float(spec.get("cy_px", spec.get("cy", height / 2.0)))
        default_distortion = (
            "equidistant"
            if model == "fisheye"
            else ("opencv" if "distortion_coefficients" in spec and spec["distortion_coefficients"] else "none")
        )
        distortion = str(spec.get("distortion_model", default_distortion))
        raw_coeffs = spec.get("distortion_coefficients", [])
        if not isinstance(raw_coeffs, Sequence) or isinstance(raw_coeffs, (str, bytes)):
            return None, f"{camera_id}: distortion_coefficients must be a sequence"
        coeffs = [float(v) for v in raw_coeffs]
    except (TypeError, ValueError) as exc:
        return None, f"{camera_id}: invalid scalar in calibration: {exc}"

    candidate = {
        "camera_model": model,
        "distortion_model": distortion,
        "distortion_coefficients": coeffs,
        "fx_px": fx,
        "fy_px": fy,
        "cx_px": cx,
        "cy_px": cy,
        "width_px": width,
        "height_px": height,
    }
    return validate_camera_calibration(candidate)


def _parse_extrinsic_from_json(
    camera_id: str,
    spec: Mapping[str, Any],
    *,
    default_units: str = "meters",
) -> tuple[np.ndarray | None, str | None]:
    matrix_keys = [k for k in ("camera_to_rig", "camera_to_vehicle", "camera_to_world") if k in spec]
    has_pose_dict = "extrinsic" in spec
    if len(matrix_keys) + (1 if has_pose_dict else 0) != 1:
        return (
            None,
            f"{camera_id}: expected exactly one of camera_to_rig, camera_to_vehicle, camera_to_world, or extrinsic",
        )

    if matrix_keys:
        raw_mat = spec[matrix_keys[0]]
        try:
            arr = np.asarray(raw_mat, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            return None, f"{camera_id}: non-numeric extrinsic matrix: {exc}"
        if arr.shape != (4, 4):
            return None, f"{camera_id}: extrinsic matrix must have shape (4, 4), got {arr.shape}"
        mat_tuple = cast(Matrix4, tuple(tuple(float(v) for v in row) for row in arr))
        try:
            validate_camera_to_world_matrix(mat_tuple, label=camera_id)
        except ValueError as exc:
            return None, str(exc)
        return arr, None

    ext = spec["extrinsic"]
    if not isinstance(ext, Mapping):
        return None, f"{camera_id}: extrinsic must be a JSON object"
    units = str(ext.get("geometry_units", spec.get("geometry_units", default_units)))
    if units == "meters":
        unit_scale = 1.0
    elif units == "centimeters":
        unit_scale = 0.01
    else:
        return None, f"{camera_id}: unsupported geometry_units {units!r}"

    trans_raw = ext.get("position_m", ext.get("translation"))
    quat_raw = ext.get("quaternion")
    if (
        not isinstance(trans_raw, Sequence)
        or isinstance(trans_raw, (str, bytes))
        or len(trans_raw) != 3
        or not isinstance(quat_raw, Sequence)
        or isinstance(quat_raw, (str, bytes))
        or len(quat_raw) != 4
    ):
        return None, f"{camera_id}: extrinsic requires 3-element translation/position_m and 4-element quaternion"
    try:
        tx, ty, tz = (float(v) * unit_scale for v in trans_raw)
        q_vals = [float(v) for v in quat_raw]
    except (TypeError, ValueError) as exc:
        return None, f"{camera_id}: non-numeric translation/quaternion: {exc}"

    order = str(ext.get("quaternion_order", "wxyz"))
    if order == "wxyz":
        quat_xyzw: QuaternionXyzw = (q_vals[1], q_vals[2], q_vals[3], q_vals[0])
    elif order == "xyzw":
        quat_xyzw = (q_vals[0], q_vals[1], q_vals[2], q_vals[3])
    else:
        return None, f"{camera_id}: unsupported quaternion_order {order!r}"

    try:
        rot = np.asarray(
            quaternion_xyzw_to_rotation_matrix(normalize_quaternion_xyzw(quat_xyzw, label=camera_id)),
            dtype=np.float64,
        )
    except ValueError as exc:
        return None, str(exc)

    direction = str(ext.get("direction", "camera_OpenCV_to_rig"))
    if direction == "sensor_FLU_to_vehicle_FLU":
        rot = rot @ _FLU_FROM_OPENCV
    elif direction != "camera_OpenCV_to_rig":
        return None, f"{camera_id}: unsupported extrinsic direction {direction!r}"

    arr = np.eye(4, dtype=np.float64)
    arr[:3, :3] = rot
    arr[:3, 3] = [tx, ty, tz]
    mat_tuple = cast(Matrix4, tuple(tuple(float(v) for v in row) for row in arr))
    try:
        validate_camera_to_world_matrix(mat_tuple, label=camera_id)
    except ValueError as exc:
        return None, str(exc)
    return arr, None


def load_rig_json(path: Path | str) -> RigSpec:
    """Load a WSM/Hyperion rig JSON or structured custom-rig JSON."""
    rig_path = Path(path)
    payload = json.loads(rig_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError(f"Rig JSON at {rig_path} must be a non-empty object")

    if "cameras" in payload:
        unknown_top = set(payload.keys()) - _TOP_LEVEL_RIG_KEYS
        if unknown_top:
            raise ValueError(f"Unsupported top-level rig JSON keys in {rig_path}: {sorted(unknown_top)}")
        cameras_obj = payload["cameras"]
        if not isinstance(cameras_obj, Mapping) or not cameras_obj:
            raise ValueError(f"'cameras' in {rig_path} must be a non-empty object")
        default_in_media = bool(payload.get("calibration_in_media_domain", False))
        default_policy = str(payload["resize_policy"]) if "resize_policy" in payload else None
        if default_policy is not None and default_policy not in RESIZE_POLICIES:
            raise ValueError(f"Unsupported resize_policy {default_policy!r} in {rig_path}")
        default_media_size = (
            _parse_size_wh(payload["media_size"], field_name="media_size")
            if payload.get("media_size") is not None
            else None
        )
        default_media_mapping = str(payload["media_mapping"]) if payload.get("media_mapping") is not None else None
        if default_media_mapping is not None and default_media_mapping not in MEDIA_MAPPINGS:
            raise ValueError(f"Unsupported media_mapping {default_media_mapping!r} in {rig_path}")
        default_units = str(payload.get("geometry_units", "meters"))
        explicit_pairs = (
            _parse_pair_list(payload["pairs"]) if "pairs" in payload and payload["pairs"] is not None else None
        )
    else:
        cameras_obj = payload
        default_in_media = False
        default_policy = None
        default_media_size = None
        default_media_mapping = None
        default_units = "meters"
        explicit_pairs = None

    cameras: dict[str, RigCamera] = {}
    for raw_cam_id, cam_spec in cameras_obj.items():
        camera_id = str(raw_cam_id)
        if not isinstance(cam_spec, Mapping):
            raise ValueError(f"Camera entry {camera_id!r} in {rig_path} must be an object")

        cal, cal_err = _parse_camera_calibration_from_json(camera_id, cam_spec)
        cal_error_code = "invalid_camera_calibration" if cal_err is not None else None

        explicit_affine: np.ndarray | None = None
        if "output_from_calibration" in cam_spec or "image_from_calibration" in cam_spec:
            if "output_from_calibration" in cam_spec and "image_from_calibration" in cam_spec:
                cal_error_code = "invalid_camera_calibration"
                cal_err = f"{camera_id}: specify either output_from_calibration or image_from_calibration, not both"
            else:
                raw_aff = cam_spec.get("output_from_calibration", cam_spec.get("image_from_calibration"))
                explicit_affine, aff_err = validate_invertible_affine(raw_aff)
                if aff_err is not None:
                    cal_error_code = "invalid_camera_calibration"
                    cal_err = f"{camera_id}: {aff_err}"

        cam_policy = str(cam_spec["resize_policy"]) if cam_spec.get("resize_policy") is not None else default_policy
        if cam_policy is not None and cam_policy not in RESIZE_POLICIES:
            raise ValueError(f"{camera_id}: unsupported resize_policy {cam_policy!r}")

        cam_media_size = (
            _parse_size_wh(cam_spec["media_size"], field_name=f"{camera_id}.media_size")
            if cam_spec.get("media_size") is not None
            else default_media_size
        )
        cam_media_mapping = (
            str(cam_spec["media_mapping"]) if cam_spec.get("media_mapping") is not None else default_media_mapping
        )
        if cam_media_mapping is not None and cam_media_mapping not in MEDIA_MAPPINGS:
            raise ValueError(f"{camera_id}: unsupported media_mapping {cam_media_mapping!r}")

        in_media = bool(cam_spec.get("calibration_in_media_domain", default_in_media))
        ext_mat, ext_err = _parse_extrinsic_from_json(camera_id, cam_spec, default_units=default_units)
        ext_error_code = "invalid_camera_extrinsic" if ext_err is not None else None

        cameras[camera_id] = RigCamera(
            camera_id=camera_id,
            calibration=cal if cal_error_code is None else None,
            calibration_error=cal_error_code,
            calibration_error_detail=cal_err,
            calibration_in_media_domain=in_media,
            explicit_output_from_calibration=explicit_affine if cal_error_code is None else None,
            resize_policy=cam_policy,
            media_size=cam_media_size,
            media_mapping=cam_media_mapping,
            static_camera_to_rig=ext_mat,
            extrinsic_error=ext_error_code,
            extrinsic_error_detail=ext_err,
        )

    if explicit_pairs is not None:
        unknown = [c for pair in explicit_pairs for c in pair if c not in cameras]
        if unknown:
            raise ValueError(
                f"Rig pairs reference unknown camera(s) {sorted(set(unknown))}; available: {sorted(cameras)}"
            )

    return RigSpec(
        cameras=cameras,
        explicit_pairs=explicit_pairs,
        pose_source_kind="static",
        provenance={"format": "rig_json", "path": str(rig_path)},
    )


_RDSHQ_POSE_MEMBER = re.compile(r"\.(?P<frame>\d+)\.pose\.camera_(?P<camera>.+)\.npy$")
_RDSHQ_FTHETA_MEMBER = re.compile(r"\.ftheta_intrinsic\.camera_(?P<camera>.+)\.npy$")


def _load_rdshq_npy_tar_members(
    payload: bytes,
    *,
    pattern: re.Pattern[str],
    modality: str,
) -> list[tuple[str, re.Match[str], np.ndarray]]:
    members: list[tuple[str, re.Match[str], np.ndarray]] = []
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:*") as archive:
            for info in archive.getmembers():
                if not info.isfile():
                    continue
                basename = PurePosixPath(info.name).name
                if not basename.endswith(".npy"):
                    continue
                match = pattern.search(basename)
                if match is None:
                    continue
                extracted = archive.extractfile(info)
                if extracted is None:
                    raise ValueError(f"Unreadable {modality} tar member {info.name!r}")
                arr = np.load(io.BytesIO(extracted.read()), allow_pickle=False)
                members.append((info.name, match, arr))
    except (tarfile.TarError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid {modality} tar archive: {exc}") from exc
    if not members:
        raise ValueError(f"Invalid {modality} tar archive: no camera {modality} .npy members found")
    return members


def load_rig_rdshq_tars(
    ftheta_tar_path: Path | str,
    pose_tar_path: Path | str,
    *,
    prefix_camera_names: bool = True,
) -> RigSpec:
    """Load native F-theta calibrations and sparse/multi-frame poses from RDS-HQ tar archives.

    Structural archive errors raise ``ValueError``, whereas camera-local numeric
    calibration or pose matrix validation failures are isolated on the offending
    ``RigCamera`` so healthy pairs in 3+ camera rigs can still be scored.
    """
    ftheta_path = Path(ftheta_tar_path)
    pose_path = Path(pose_tar_path)

    ftheta_raw_by_cam: dict[str, tuple[str, np.ndarray]] = {}
    for member_name, match, arr in _load_rdshq_npy_tar_members(
        ftheta_path.read_bytes(), pattern=_RDSHQ_FTHETA_MEMBER, modality="ftheta_intrinsic"
    ):
        cam = match.group("camera")
        if cam in ftheta_raw_by_cam:
            raise ValueError(f"Duplicate ftheta intrinsic for camera {cam!r}")
        ftheta_raw_by_cam[cam] = (member_name, arr)

    pose_raw_by_cam: dict[str, dict[int, tuple[str, np.ndarray]]] = {}
    for member_name, match, arr in _load_rdshq_npy_tar_members(
        pose_path.read_bytes(), pattern=_RDSHQ_POSE_MEMBER, modality="pose"
    ):
        cam = match.group("camera")
        frame_idx = int(match.group("frame"))
        cam_frames = pose_raw_by_cam.setdefault(cam, {})
        if frame_idx in cam_frames:
            raise ValueError(f"Duplicate pose frame {frame_idx} for camera {cam!r}")
        cam_frames[frame_idx] = (member_name, arr)

    def _norm_name(short_name: str) -> str:
        if prefix_camera_names and not short_name.startswith("camera_"):
            return f"camera_{short_name}"
        return short_name

    all_short_names = list(dict.fromkeys([*ftheta_raw_by_cam.keys(), *pose_raw_by_cam.keys()]))
    if not all_short_names:
        raise ValueError("RDS-HQ tar archives contained no cameras")

    cameras: dict[str, RigCamera] = {}
    for short_name in all_short_names:
        camera_id = _norm_name(short_name)
        cal_entry = ftheta_raw_by_cam.get(short_name)
        if cal_entry is None:
            cal_dict, cal_err_code, cal_detail = (
                None,
                "invalid_camera_calibration",
                f"{camera_id}: missing ftheta_intrinsic tar member",
            )
        else:
            member_name, cal_arr = cal_entry
            try:
                cal_obj = parse_ftheta_intrinsic(cal_arr, label=member_name)
                coeffs = list(cal_obj.distortion_coefficients)
                fx, fy, cx, cy = cal_obj.intrinsics
                candidate = {
                    "camera_model": cal_obj.camera_model,
                    "distortion_model": cal_obj.distortion_model,
                    "distortion_coefficients": coeffs,
                    "fx_px": fx,
                    "fy_px": fy,
                    "cx_px": cx,
                    "cy_px": cy,
                    "width_px": coeffs[2],
                    "height_px": coeffs[3],
                }
                cal_dict, cal_detail = validate_camera_calibration(candidate)
                cal_err_code = "invalid_camera_calibration" if cal_detail is not None else None
            except ValueError as exc:
                cal_dict, cal_err_code, cal_detail = None, "invalid_camera_calibration", str(exc)

        cam_poses_raw = pose_raw_by_cam.get(short_name, {})
        cam_poses: dict[int, np.ndarray] = {}
        ext_err_code: str | None = None
        ext_detail: str | None = None
        for frame_idx, (pose_member, pose_arr) in sorted(cam_poses_raw.items()):
            try:
                arr64 = np.asarray(pose_arr, dtype=np.float64)
                if arr64.shape != (4, 4):
                    raise ValueError(f"pose {pose_member} expected (4, 4) matrix, got {arr64.shape}")
                mat_tuple = cast(Matrix4, tuple(tuple(float(v) for v in row) for row in arr64))
                validate_camera_to_world_matrix(mat_tuple, label=f"pose {pose_member}")
                cam_poses[int(frame_idx)] = arr64
            except (TypeError, ValueError) as exc:
                ext_err_code = "invalid_camera_extrinsic"
                ext_detail = str(exc)
                cam_poses = {}
                break

        cameras[camera_id] = RigCamera(
            camera_id=camera_id,
            calibration=cal_dict,
            calibration_error=cal_err_code,
            calibration_error_detail=cal_detail,
            calibration_in_media_domain=False,
            extrinsic_error=ext_err_code,
            extrinsic_error_detail=ext_detail,
            poses_by_key=cam_poses,
        )

    return RigSpec(
        cameras=cameras,
        pose_source_kind="rdshq_tar",
        provenance={
            "format": "rdshq_tar",
            "ftheta_tar": str(ftheta_path),
            "pose_tar": str(pose_path),
        },
    )


def _without_list_item_names(schema: pa.Schema) -> pa.Schema:
    return pa.schema(
        [
            pa.field(item.name, pa.list_(item.type.value_type), nullable=item.nullable)
            if pa.types.is_list(item.type)
            else item
            for item in schema
        ]
    )


def _match_parquet_sidecar_schema(role: str, table_schema: pa.Schema) -> pa.Schema | None:
    schemas = {
        "calibration": (CAMERA_CALIBRATION_SCHEMA, CAMERA_CALIBRATION_SCHEMA_V1_1),
        "pose": (POSE_SCHEMA,),
        "timestamps": (TIMESTAMPS_SCHEMA, TIMESTAMPS_SCHEMA_V1_1),
    }[role]
    metadata = table_schema.metadata or {}
    fields = _without_list_item_names(table_schema)
    for expected_schema in schemas:
        if not fields.equals(_without_list_item_names(expected_schema), check_metadata=False):
            continue
        expected_meta = (expected_schema.metadata or {}).items()
        if expected_schema is CAMERA_CALIBRATION_SCHEMA:
            matches = all(metadata.get(k, v) == v for k, v in expected_meta)
        else:
            matches = all(metadata.get(k) == v for k, v in expected_meta)
        if matches:
            return expected_schema
    return None


def _convert_parquet_v1_1_calibration(row: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Convert a v1.1 Parquet calibration row; returns (calibration_dict, in_media_domain)."""
    cal = dict(row)
    scale_x = float(cal.pop("pixel_to_native_scale_x"))
    scale_y = float(cal.pop("pixel_to_native_scale_y"))
    if not (math.isfinite(scale_x) and math.isfinite(scale_y) and scale_x > 0 and scale_y > 0):
        raise ValueError(f"Invalid pixel_to_native_scale: ({scale_x}, {scale_y})")
    if cal["distortion_model"] != "nvidia_ftheta_polynomial":
        if (scale_x, scale_y) != (1.0, 1.0):
            raise ValueError(f"Unsupported pixel-to-native scale for {cal['distortion_model']}")
        return cal, False
    poly = [float(v) for v in cal["distortion_coefficients"]]
    if cal["camera_model"] != "ftheta" or not 2 <= len(poly) <= 6:
        raise ValueError(f"Unsupported nvidia_ftheta_polynomial with {len(poly)} terms")
    poly += [0.0] * (6 - len(poly))
    lens = [] if scale_x == scale_y else [scale_y / scale_x, 0.0, 0.0]
    cal.update(
        distortion_model="ftheta",
        distortion_coefficients=[
            float(cal["cx_px"]),
            float(cal["cy_px"]),
            float(cal["width_px"]),
            float(cal["height_px"]),
            *(val * (scale_y**power) for power, val in enumerate(poly)),
            1.0,
            *lens,
        ],
    )
    return cal, True


def _decode_parquet_camera(
    stream_id: str,
    *,
    calibration_bytes: bytes | None,
    pose_bytes: bytes | None,
    timestamps_bytes: bytes | None,
    explicit_in_media_domain: bool = False,
    media_size: tuple[int, int] | None = None,
    media_mapping: str | None = None,
    resize_policy: str | None = None,
) -> RigCamera:
    cal_dict: dict[str, Any] | None = None
    cal_err_code: str | None = None
    cal_detail: str | None = None
    in_media = explicit_in_media_domain

    if calibration_bytes is None:
        cal_err_code = "invalid_camera_calibration"
        cal_detail = f"{stream_id}: missing calibration parquet"
    else:
        table = pq.read_table(pa.BufferReader(calibration_bytes))
        matched_schema = _match_parquet_sidecar_schema("calibration", table.schema)
        if matched_schema is None:
            raise ValueError(f"Unsupported calibration parquet schema for {stream_id}")
        rows = table.to_pylist()
        if (
            len(rows) != 1
            or rows[0]["stream_id"] != stream_id
            or any(v is None for v in rows[0].values())
            or None in rows[0].get("distortion_coefficients", ())
        ):
            raise ValueError(f"Invalid calibration stream identity or null values for {stream_id}")
        try:
            if matched_schema is CAMERA_CALIBRATION_SCHEMA_V1_1:
                raw_cal, v1_1_in_media = _convert_parquet_v1_1_calibration(rows[0])
                in_media = in_media or v1_1_in_media
            else:
                raw_cal = dict(rows[0])
            cal_dict, cal_detail = validate_camera_calibration(raw_cal)
            if cal_detail is not None:
                cal_err_code = "invalid_camera_calibration"
        except ValueError as exc:
            cal_dict = None
            cal_err_code = "invalid_camera_calibration"
            cal_detail = str(exc)

    poses: dict[int, np.ndarray] = {}
    pose_times_ns: dict[int, int] = {}
    ext_err_code: str | None = None
    ext_detail: str | None = None
    if pose_bytes is not None:
        pose_table = pq.read_table(pa.BufferReader(pose_bytes))
        if _match_parquet_sidecar_schema("pose", pose_table.schema) is None:
            raise ValueError(f"Unsupported pose parquet schema for {stream_id}")
        pose_rows = pose_table.to_pylist()
        if any(row["stream_id"] != stream_id or any(v is None for v in row.values()) for row in pose_rows):
            raise ValueError(f"Invalid pose stream identity or null values for {stream_id}")
        seen_indices: set[int] = set()
        ordered_times: list[tuple[int, int]] = []
        for row in pose_rows:
            idx = int(row["sample_index"])
            if idx < 0 or idx in seen_indices:
                raise ValueError(f"Duplicate or negative pose sample_index {idx} for {stream_id}")
            seen_indices.add(idx)
            ep_ns = int(row["episode_time_ns"])
            ordered_times.append((idx, ep_ns))
            if ext_err_code is not None:
                continue
            quat: QuaternionXyzw = (
                float(row["orientation_qx"]),
                float(row["orientation_qy"]),
                float(row["orientation_qz"]),
                float(row["orientation_qw"]),
            )
            try:
                rot = quaternion_xyzw_to_rotation_matrix(normalize_quaternion_xyzw(quat, label=stream_id))
                mat_tuple = cast(
                    Matrix4,
                    tuple((*rot[i], float(row[f"position_{axis}_m"])) for i, axis in enumerate("xyz"))
                    + ((0.0, 0.0, 0.0, 1.0),),
                )
                validate_camera_to_world_matrix(mat_tuple, label=f"{stream_id} sample {idx}")
                poses[idx] = np.asarray(mat_tuple, dtype=np.float64)
                pose_times_ns[idx] = ep_ns
            except ValueError as exc:
                ext_err_code = "invalid_camera_extrinsic"
                ext_detail = str(exc)
                poses = {}
                pose_times_ns = {}
        ordered_times.sort(key=lambda pair: pair[0])
        if any(b < a for (_, a), (_, b) in zip(ordered_times, ordered_times[1:])):
            raise ValueError(f"Decreasing pose episode_time_ns for {stream_id}")

    ts_times_ns: dict[int, int] | None = None
    if timestamps_bytes is not None:
        ts_table = pq.read_table(pa.BufferReader(timestamps_bytes))
        if _match_parquet_sidecar_schema("timestamps", ts_table.schema) is None:
            raise ValueError(f"Unsupported timestamps parquet schema for {stream_id}")
        ts_rows = ts_table.to_pylist()
        if any(row["stream_id"] != stream_id or any(v is None for v in row.values()) for row in ts_rows):
            raise ValueError(f"Invalid timestamps stream identity or null values for {stream_id}")
        ts_times_ns = {}
        for row in ts_rows:
            idx = int(row["sample_index"])
            if idx < 0 or idx in ts_times_ns:
                raise ValueError(f"Duplicate or negative timestamps sample_index {idx} for {stream_id}")
            ts_times_ns[idx] = int(row["episode_time_ns"])
        ordered_ts = [ts_times_ns[i] for i in sorted(ts_times_ns)]
        if any(b < a for a, b in zip(ordered_ts, ordered_ts[1:])):
            raise ValueError(f"Decreasing timestamps for {stream_id}")

    return RigCamera(
        camera_id=stream_id,
        calibration=cal_dict,
        calibration_error=cal_err_code,
        calibration_error_detail=cal_detail,
        calibration_in_media_domain=in_media,
        resize_policy=resize_policy,
        media_size=media_size,
        media_mapping=media_mapping,
        extrinsic_error=ext_err_code,
        extrinsic_error_detail=ext_detail,
        poses_by_key=poses,
        pose_episode_time_ns=pose_times_ns,
        timestamps_episode_time_ns=ts_times_ns,
    )


def load_rig_parquet_sidecars(path: Path | str) -> RigSpec:
    """Load canonical v1.0/v1.1 Parquet calibration and pose sidecars from a manifest JSON or directory."""
    target = Path(path)
    cameras: dict[str, RigCamera] = {}
    explicit_pairs: tuple[tuple[str, str], ...] | None = None

    if target.is_file():
        manifest = json.loads(target.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, Mapping)
            or "cameras" not in manifest
            or not isinstance(manifest["cameras"], Mapping)
        ):
            raise ValueError(f"Parquet sidecar manifest at {target} must contain a 'cameras' object")
        base_dir = target.parent
        default_in_media = bool(manifest.get("calibration_in_media_domain", False))
        default_policy = str(manifest["resize_policy"]) if manifest.get("resize_policy") is not None else None
        default_media_size = (
            _parse_size_wh(manifest["media_size"], field_name="media_size")
            if manifest.get("media_size") is not None
            else None
        )
        default_media_mapping = str(manifest["media_mapping"]) if manifest.get("media_mapping") is not None else None
        if manifest.get("pairs") is not None:
            explicit_pairs = _parse_pair_list(manifest["pairs"])

        def _read_opt(rel: str | None) -> bytes | None:
            if rel is None:
                return None
            p = Path(rel)
            resolved = p if p.is_absolute() else (base_dir / p)
            return resolved.read_bytes()

        for stream_id, entry in manifest["cameras"].items():
            if not isinstance(entry, Mapping):
                raise ValueError(f"Parquet camera entry {stream_id!r} must be an object")
            cam_media_size = (
                _parse_size_wh(entry["media_size"], field_name=f"{stream_id}.media_size")
                if entry.get("media_size") is not None
                else default_media_size
            )
            cameras[str(stream_id)] = _decode_parquet_camera(
                str(stream_id),
                calibration_bytes=_read_opt(entry.get("calibration")),
                pose_bytes=_read_opt(entry.get("pose")),
                timestamps_bytes=_read_opt(entry.get("timestamps")),
                explicit_in_media_domain=bool(entry.get("calibration_in_media_domain", default_in_media)),
                media_size=cam_media_size,
                media_mapping=str(entry["media_mapping"])
                if entry.get("media_mapping") is not None
                else default_media_mapping,
                resize_policy=str(entry["resize_policy"]) if entry.get("resize_policy") is not None else default_policy,
            )
    elif target.is_dir():
        subdirs = sorted(p for p in target.iterdir() if p.is_dir())
        for subdir in subdirs:
            cal_p = subdir / "calibration.parquet"
            pose_p = subdir / "pose.parquet"
            ts_p = subdir / "timestamps.parquet"
            if not cal_p.is_file() and not pose_p.is_file():
                continue
            stream_id = subdir.name
            cameras[stream_id] = _decode_parquet_camera(
                stream_id,
                calibration_bytes=cal_p.read_bytes() if cal_p.is_file() else None,
                pose_bytes=pose_p.read_bytes() if pose_p.is_file() else None,
                timestamps_bytes=ts_p.read_bytes() if ts_p.is_file() else None,
            )
    else:
        raise FileNotFoundError(f"Parquet sidecar path not found: {target}")

    if not cameras:
        raise ValueError(f"No Parquet camera sidecars found at {target}")
    if explicit_pairs is not None:
        unknown = [c for pair in explicit_pairs for c in pair if c not in cameras]
        if unknown:
            raise ValueError(f"Parquet sidecar pairs reference unknown camera(s): {sorted(set(unknown))}")
    return RigSpec(
        cameras=cameras,
        explicit_pairs=explicit_pairs,
        pose_source_kind="parquet",
        provenance={"format": "parquet_sidecars", "path": str(target)},
    )


def load_rig(
    *,
    rig_json: Path | str | None = None,
    ftheta_tar: Path | str | None = None,
    pose_tar: Path | str | None = None,
    parquet_sidecars: Path | str | None = None,
) -> RigSpec:
    """Unified rig loader enforcing mutually exclusive calibration sources."""
    has_json = rig_json is not None
    has_tars = ftheta_tar is not None or pose_tar is not None
    has_parquet = parquet_sidecars is not None
    if sum((has_json, has_tars, has_parquet)) != 1:
        raise ValueError("Specify exactly one rig source: --rig, (--ftheta-tar and --pose-tar), or --parquet-sidecars")
    if has_tars and (ftheta_tar is None or pose_tar is None):
        raise ValueError("Both --ftheta-tar and --pose-tar are required together")
    if has_json:
        assert rig_json is not None
        return load_rig_json(rig_json)
    if has_tars:
        assert ftheta_tar is not None and pose_tar is not None
        return load_rig_rdshq_tars(ftheta_tar, pose_tar)
    assert parquet_sidecars is not None
    return load_rig_parquet_sidecars(parquet_sidecars)


def _resolve_media_from_calibration(
    camera: RigCamera,
    media_wh: tuple[int, int],
    media_mapping: str | None,
    *,
    in_media_domain: bool,
) -> tuple[np.ndarray | None, str | None]:
    """Shared Step-2 calibration-to-media rule applied identically to explicit and header media sizes."""
    assert camera.calibration is not None
    cal_w, cal_h = float(camera.calibration["width_px"]), float(camera.calibration["height_px"])
    media_w, media_h = media_wh
    equal_wh = math.isclose(cal_w, media_w, rel_tol=0.0, abs_tol=1e-6) and math.isclose(
        cal_h, media_h, rel_tol=0.0, abs_tol=1e-6
    )

    if in_media_domain:
        if media_mapping not in (None, "identity") or not equal_wh:
            return None, "unresolved_calibration_to_media_mapping"
        return np.eye(3, dtype=np.float64), None

    if media_mapping is not None:
        if media_mapping not in MEDIA_MAPPINGS:
            return None, "unresolved_calibration_to_media_mapping"
        if media_mapping == "identity":
            if not equal_wh:
                return None, "unresolved_calibration_to_media_mapping"
            return np.eye(3, dtype=np.float64), None
        if media_mapping == MADS_FULL_FRAME_EXPORT:
            if camera.calibration["camera_model"] != "ftheta":
                return None, "unresolved_calibration_to_media_mapping"
            coeffs = camera.calibration["distortion_coefficients"]
            try:
                mads_mat = mads_media_from_calibration(coeffs, media_hw=(media_h, media_w))
            except ValueError:
                return None, "unresolved_calibration_to_media_mapping"
            return np.asarray(mads_mat, dtype=np.float64), None
        if media_mapping == "wsm_scale":
            return np.array(
                [[media_w / cal_w, 0.0, 0.0], [0.0, media_h / cal_h, 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            ), None
        if media_mapping == "pixel_center":
            sx, sy = media_w / cal_w, media_h / cal_h
            return np.array(
                [[sx, 0.0, (sx - 1.0) / 2.0], [0.0, sy, (sy - 1.0) / 2.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            ), None

    if equal_wh:
        return np.eye(3, dtype=np.float64), None
    return None, "unresolved_calibration_to_media_mapping"


def resolve_view_affine(
    camera: RigCamera,
    observed_wh: tuple[int, int],
    *,
    resize_policy: str = "auto_center_crop",
    override_camera_resize_policy: bool = False,
    assume_calibration_is_media: bool = False,
    cli_media_size: tuple[int, int] | None = None,
    cli_media_mapping: str | None = None,
    wsm_control_header_wh: tuple[int, int] | None = None,
    saved_output_from_calibration: np.ndarray | None = None,
    saved_affine_unscorable_reason: str | None = None,
    recompute_calibration_affine: bool = False,
) -> tuple[np.ndarray | None, str | None, str]:
    """Resolve ``output_from_calibration`` (3x3) for one camera view.

    Returns ``(affine_or_none, error_reason_or_none, resolved_policy_label)``.
    """
    if camera.calibration_error is not None or camera.calibration is None:
        return None, camera.calibration_error or "invalid_camera_calibration", "invalid"

    obs_w, obs_h = observed_wh
    if obs_w <= 0 or obs_h <= 0:
        return None, "invalid_camera_calibration", "invalid"

    if not recompute_calibration_affine:
        if saved_output_from_calibration is not None:
            aff, err = validate_invertible_affine(saved_output_from_calibration)
            if err is not None:
                return None, "invalid_camera_calibration", "explicit_saved"
            return aff, None, "explicit_saved"
        if saved_affine_unscorable_reason is not None:
            return None, saved_affine_unscorable_reason, "explicit_saved_unscorable"
    if camera.explicit_output_from_calibration is not None and not (
        recompute_calibration_affine and override_camera_resize_policy
    ):
        aff, err = validate_invertible_affine(camera.explicit_output_from_calibration)
        if err is not None:
            return None, "invalid_camera_calibration", "explicit_camera"
        return aff, None, "explicit_camera"

    policy = resize_policy if (override_camera_resize_policy or camera.resize_policy is None) else camera.resize_policy
    if policy not in RESIZE_POLICIES:
        raise ValueError(f"Unsupported resize_policy: {policy!r}")

    cal_w = float(camera.calibration["width_px"])
    cal_h = float(camera.calibration["height_px"])
    effective_media_size = cli_media_size if cli_media_size is not None else camera.media_size
    effective_media_mapping = cli_media_mapping if cli_media_mapping is not None else camera.media_mapping
    effective_in_media = bool(camera.calibration_in_media_domain or assume_calibration_is_media)

    if policy == "exact":
        if effective_media_size is not None and (
            not math.isclose(effective_media_size[0], cal_w, abs_tol=1e-6)
            or not math.isclose(effective_media_size[1], cal_h, abs_tol=1e-6)
        ):
            return None, "unresolved_calibration_to_output_mapping", policy
        if math.isclose(obs_w, cal_w, abs_tol=1e-6) and math.isclose(obs_h, cal_h, abs_tol=1e-6):
            return np.eye(3, dtype=np.float64), None, policy
        return None, "unresolved_calibration_to_output_mapping", policy

    if policy == "wsm_scale":
        aff = np.array(
            [[obs_w / cal_w, 0.0, 0.0], [0.0, obs_h / cal_h, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        valid_aff, err = validate_invertible_affine(aff)
        return (valid_aff, None, policy) if err is None else (None, "invalid_camera_calibration", policy)

    if policy == "pixel_center":
        sx, sy = obs_w / cal_w, obs_h / cal_h
        aff = np.array(
            [[sx, 0.0, (sx - 1.0) / 2.0], [0.0, sy, (sy - 1.0) / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        valid_aff, err = validate_invertible_affine(aff)
        return (valid_aff, None, policy) if err is None else (None, "invalid_camera_calibration", policy)

    if policy == "mads_center_crop":
        if effective_in_media:
            return None, "unresolved_calibration_to_media_mapping", policy
        if camera.calibration["camera_model"] != "ftheta":
            return None, "unresolved_calibration_to_media_mapping", policy
        if effective_media_size is not None:
            media_wh = effective_media_size
        elif wsm_control_header_wh is not None:
            media_wh = wsm_control_header_wh
        else:
            cal_key = (int(round(cal_w)), int(round(cal_h)))
            inferred = _MADS_DEFAULT_MEDIA_WH_BY_CALIBRATION_WH.get(cal_key)
            if inferred is None:
                return None, "unresolved_calibration_to_media_mapping", policy
            media_wh = inferred
        media_from_cal, err_reason = _resolve_media_from_calibration(
            camera,
            media_wh,
            MADS_FULL_FRAME_EXPORT,
            in_media_domain=False,
        )
        if err_reason is not None or media_from_cal is None:
            return None, err_reason or "unresolved_calibration_to_media_mapping", policy
        output_from_media = resize_and_center_crop_affine_np((media_wh[1], media_wh[0]), (obs_h, obs_w))
        composed, aff_err = validate_invertible_affine(output_from_media @ media_from_cal)
        return (composed, None, policy) if aff_err is None else (None, "invalid_camera_calibration", policy)

    # Default policy: auto_center_crop
    # Step 1: Resolve (W_media, H_media) strictly from positive evidence.
    if effective_media_size is not None:
        media_wh = effective_media_size
    elif wsm_control_header_wh is not None:
        media_wh = wsm_control_header_wh
    elif effective_in_media:
        if not float(cal_w).is_integer() or not float(cal_h).is_integer():
            return None, "unresolved_calibration_to_media_mapping", policy
        media_wh = (int(cal_w), int(cal_h))
    else:
        return None, "unresolved_calibration_to_output_mapping", policy

    # Step 2: Shared declared-mapping precedence rule for both explicit and header-derived sizes.
    media_from_cal, err_reason = _resolve_media_from_calibration(
        camera,
        media_wh,
        effective_media_mapping,
        in_media_domain=effective_in_media,
    )
    if err_reason is not None or media_from_cal is None:
        return None, err_reason or "unresolved_calibration_to_media_mapping", policy

    # Step 3: Compose native Auto output_from_media @ media_from_calibration.
    output_from_media = resize_and_center_crop_affine_np((media_wh[1], media_wh[0]), (obs_h, obs_w))
    composed, aff_err = validate_invertible_affine(output_from_media @ media_from_cal)
    if aff_err is not None or composed is None:
        return None, "invalid_camera_calibration", policy
    return composed, None, policy


def resolve_pair_relative_pose(
    rig: RigSpec,
    camera_0: str,
    camera_1: str,
    *,
    pose_rig_mode: str = "verify_fixed",
    min_shared_pose_frames: int = 2,
    max_translation_drift_m: float = 1e-3,
    max_rotation_drift_rad: float = 1e-3,
) -> tuple[np.ndarray | None, str | None]:
    """Resolve fixed relative transform ``T_01 = inv(T_0) @ T_1`` at a shared validated instant."""
    if pose_rig_mode not in POSE_RIG_MODES:
        raise ValueError(f"Unsupported pose_rig_mode: {pose_rig_mode!r}")
    if max_translation_drift_m < 0 or max_rotation_drift_rad < 0:
        raise ValueError("Pose drift tolerances must be non-negative")

    cam0 = rig.cameras[camera_0]
    cam1 = rig.cameras[camera_1]

    if cam0.extrinsic_error is not None:
        return None, cam0.extrinsic_error
    if cam1.extrinsic_error is not None:
        return None, cam1.extrinsic_error

    if rig.pose_source_kind == "static":
        if cam0.static_camera_to_rig is None or cam1.static_camera_to_rig is None:
            return None, "invalid_camera_extrinsic"
        t01 = np.linalg.inv(cam0.static_camera_to_rig) @ cam1.static_camera_to_rig
        return t01, None

    poses0 = cam0.poses_by_key or {}
    poses1 = cam1.poses_by_key or {}
    if not poses0 or not poses1:
        return None, "missing_camera_pose"

    shared_keys = sorted(set(poses0.keys()) & set(poses1.keys()))
    if not shared_keys:
        return None, "no_shared_pose_frames"

    if rig.pose_source_kind == "parquet":
        times0 = cam0.pose_episode_time_ns or {}
        times1 = cam1.pose_episode_time_ns or {}
        for cam_obj, pose_times in ((cam0, times0), (cam1, times1)):
            if cam_obj.timestamps_episode_time_ns is not None:
                for k in shared_keys:
                    if k not in cam_obj.timestamps_episode_time_ns or cam_obj.timestamps_episode_time_ns[
                        k
                    ] != pose_times.get(k):
                        return None, "pose_timestamp_mismatch"
        for k in shared_keys:
            if times0.get(k) != times1.get(k):
                return None, "pose_timestamp_mismatch"
        distinct_instants = len({times0[k] for k in shared_keys})
    else:
        distinct_instants = len(shared_keys)

    required_instants = max(2, int(min_shared_pose_frames)) if pose_rig_mode == "verify_fixed" else 1
    if distinct_instants < required_instants:
        return None, "insufficient_shared_pose_frames"

    k0 = shared_keys[0]
    t01_ref = np.linalg.inv(poses0[k0]) @ poses1[k0]
    r_ref = t01_ref[:3, :3]
    p_ref = t01_ref[:3, 3]

    for k in shared_keys[1:]:
        t01_k = np.linalg.inv(poses0[k]) @ poses1[k]
        trans_drift = float(np.linalg.norm(t01_k[:3, 3] - p_ref))
        cos_angle = float(np.clip((np.trace(r_ref.T @ t01_k[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
        rot_drift = math.acos(cos_angle)
        if trans_drift > max_translation_drift_m or rot_drift > max_rotation_drift_rad:
            return None, "non_rigid_relative_pose"

    return t01_ref, None


def _sample_eligible_camera_grid_rays(
    calibration: Mapping[str, Any],
    output_from_calibration: np.ndarray,
    observed_wh: tuple[int, int],
    *,
    min_ray_z: float,
    grid_steps: int = 17,
) -> np.ndarray:
    """Sample camera-local unit rays on a regular observed-image pixel-center grid."""
    obs_w, obs_h = observed_wh
    xs = (np.arange(grid_steps, dtype=np.float64) + 0.5) * (obs_w / grid_steps)
    ys = (np.arange(grid_steps, dtype=np.float64) + 0.5) * (obs_h / grid_steps)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    pts_obs_h = np.column_stack([xx.reshape(-1), yy.reshape(-1), np.ones(grid_steps * grid_steps, dtype=np.float64)])
    inv_aff = np.linalg.inv(output_from_calibration)
    pts_cal = (pts_obs_h @ inv_aff.T)[:, :2]

    pts_t = torch.from_numpy(pts_cal)
    try:
        rays = unproject_calibration(pts_t, calibration).numpy()
    except ValueError:
        valid_rays: list[np.ndarray] = []
        for idx in range(len(pts_cal)):
            try:
                ray_single = unproject_calibration(pts_t[idx : idx + 1], calibration).numpy()[0]
            except ValueError:
                continue
            if np.isfinite(ray_single).all():
                valid_rays.append(ray_single)
        rays = np.asarray(valid_rays, dtype=np.float64) if valid_rays else np.empty((0, 3), dtype=np.float64)

    if len(rays) == 0:
        return np.empty((0, 3), dtype=np.float64)
    keep = np.isfinite(rays).all(axis=1) & (rays[:, 2] > min_ray_z)
    return rays[keep]


def discover_candidate_pairs(
    rig: RigSpec,
    available_cameras: Sequence[str],
    observed_sizes_wh: Mapping[str, tuple[int, int]],
    resolved_affines: Mapping[str, tuple[np.ndarray | None, str | None, str]],
    *,
    explicit_pairs: Sequence[tuple[str, str]] | None = None,
    pair_mode: str = "auto_overlap",
    min_ray_z: float = 0.1,
    overlap_angle_threshold_deg: float = 10.0,
    min_mutual_grid_rays: int = 4,
    pose_rig_mode: str = "verify_fixed",
    min_shared_pose_frames: int = 2,
    max_translation_drift_m: float = 1e-3,
    max_rotation_drift_rad: float = 1e-3,
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], tuple[np.ndarray | None, list[str]]]]:
    """Select ordered camera pairs and pre-resolve pair-local geometry/pose statuses.

    Under ``auto_overlap``, any candidate pair with a camera-local calibration/affine
    failure or pair-local pose failure is retained so scoring emits an explicit
    ``unscorable`` pair record rather than silently dropping the broken pair.
    """
    if pair_mode not in PAIR_MODES:
        raise ValueError(f"Unsupported pair_mode: {pair_mode!r}")
    if not (0.0 < min_ray_z < 1.0):
        raise ValueError(f"min_ray_z must lie in (0, 1), got {min_ray_z}")
    if overlap_angle_threshold_deg <= 0.0 or min_mutual_grid_rays < 1:
        raise ValueError("overlap_angle_threshold_deg must be positive and min_mutual_grid_rays >= 1")

    avail_set = set(available_cameras)
    ordered_avail = [cam_id for cam_id in rig.cameras if cam_id in avail_set]
    for extra in available_cameras:
        if extra not in rig.cameras:
            raise ValueError(f"View camera {extra!r} is not present in rig {sorted(rig.cameras)}")

    chosen_explicit = explicit_pairs if explicit_pairs is not None else rig.explicit_pairs
    if chosen_explicit is not None or pair_mode == "explicit":
        if chosen_explicit is None:
            raise ValueError("pair_mode='explicit' requires --pairs or rig 'pairs'")
        validated = _parse_pair_list(chosen_explicit)
        for c0, c1 in validated:
            if c0 not in rig.cameras or c1 not in rig.cameras:
                raise ValueError(
                    f"Explicit pair ({c0!r}, {c1!r}) references camera absent from rig {sorted(rig.cameras)}"
                )
            if c0 not in avail_set or c1 not in avail_set:
                raise ValueError(
                    f"Explicit pair ({c0!r}, {c1!r}) is missing view media/correspondences; available: {sorted(avail_set)}"
                )
        candidates = list(validated)
        filter_by_overlap = False
    else:
        candidates = [
            (ordered_avail[i], ordered_avail[j])
            for i in range(len(ordered_avail))
            for j in range(i + 1, len(ordered_avail))
        ]
        filter_by_overlap = pair_mode == "auto_overlap"

    local_rays: dict[str, np.ndarray] = {}
    local_errors: dict[str, str] = {}
    for cam_id in ordered_avail:
        cam = rig.cameras[cam_id]
        aff, aff_err, _ = resolved_affines[cam_id]
        if cam.calibration_error is not None or cam.calibration is None:
            local_errors[cam_id] = cam.calibration_error or "invalid_camera_calibration"
        elif aff_err is not None or aff is None:
            local_errors[cam_id] = aff_err or "unresolved_calibration_to_output_mapping"
        elif filter_by_overlap:
            local_rays[cam_id] = _sample_eligible_camera_grid_rays(
                cam.calibration,
                aff,
                observed_sizes_wh[cam_id],
                min_ray_z=min_ray_z,
            )

    cos_thresh = math.cos(math.radians(overlap_angle_threshold_deg))
    selected_pairs: list[tuple[str, str]] = []
    pair_geometry: dict[tuple[str, str], tuple[np.ndarray | None, list[str]]] = {}

    for c0, c1 in candidates:
        reasons: list[str] = []
        if c0 in local_errors:
            reasons.append(local_errors[c0])
        if c1 in local_errors and local_errors[c1] not in reasons:
            reasons.append(local_errors[c1])

        t01, pose_err = resolve_pair_relative_pose(
            rig,
            c0,
            c1,
            pose_rig_mode=pose_rig_mode,
            min_shared_pose_frames=min_shared_pose_frames,
            max_translation_drift_m=max_translation_drift_m,
            max_rotation_drift_rad=max_rotation_drift_rad,
        )
        if pose_err is not None and pose_err not in reasons:
            reasons.append(pose_err)

        if reasons:
            # Propagate unresolved/invalid candidate pairs so they report pair-local unscorable status.
            selected_pairs.append((c0, c1))
            pair_geometry[(c0, c1)] = (None, reasons)
            continue

        assert t01 is not None
        if filter_by_overlap:
            rays0 = local_rays[c0]
            rays1 = local_rays[c1]
            if len(rays0) < min_mutual_grid_rays or len(rays1) < min_mutual_grid_rays:
                continue
            rays1_in_0 = (t01[:3, :3] @ rays1.T).T
            dots = np.clip(rays0 @ rays1_in_0.T, -1.0, 1.0)
            mutual_0 = int(np.sum(dots.max(axis=1) >= cos_thresh))
            mutual_1 = int(np.sum(dots.max(axis=0) >= cos_thresh))
            if mutual_0 < min_mutual_grid_rays or mutual_1 < min_mutual_grid_rays:
                continue

        selected_pairs.append((c0, c1))
        pair_geometry[(c0, c1)] = (t01, [])

    return selected_pairs, pair_geometry

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Camera-only and joint LiDAR smoke requests using shared sample controls."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from examples.common import ExampleRequestError, media_to_data_url
from examples.multiview_daytime import daytime_manifest


INPUT_ROOT_ENV = "COSMOS3_MULTIVIEW_INPUT_ROOT"
LIDAR_CONTROL_ENV = "COSMOS3_MULTIVIEW_LIDAR_CONTROL"
CASE_ID = "multiview"
LIDAR_CASE_ID = "multiview-lidar"
# A multiview request can exceed the default Generator timeout on 80 GB GPUs.
TIMEOUT_SECONDS = 60 * 60
DAYTIME_CAMERAS = (
    "camera_front_wide_120fov", "camera_cross_right_120fov",
    "camera_rear_right_70fov", "camera_rear_tele_30fov",
    "camera_rear_left_70fov", "camera_cross_left_120fov",
    "camera_front_tele_30fov",
)
CAMERA_KEYS = DAYTIME_CAMERAS + (
    "camera_front_fisheye_200fov",
    "camera_left_fisheye_200fov", "camera_right_fisheye_200fov",
    "camera_rear_fisheye_200fov",
)


def _resolve_media_path(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    candidates = (root / path, root.parent / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ExampleRequestError(
        f"Multiview media path {value!r} was not found under {root}."
    )


def _lidar_data_url(path: Path) -> str:
    """Encode a numeric LiDAR control; it is safetensors, not a media file."""
    if path.suffix.lower() != ".safetensors":
        raise ExampleRequestError(
            f"LiDAR control must be a .safetensors file, got {path.suffix or '<none>'}"
        )
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:application/octet-stream;base64,{encoded}"


def build_request(
    input_root: Path | None = None,
    *,
    joint_lidar: bool = False,
    lidar_control: Path | None = None,
) -> dict[str, Any]:
    if lidar_control is not None and not joint_lidar:
        raise ExampleRequestError("A LiDAR control override requires the joint LiDAR case")
    local_root = input_root or os.environ.get(INPUT_ROOT_ENV)
    if local_root:
        root = Path(local_root).resolve()
        manifest_path = root / "inputs.json"
        if not manifest_path.is_file():
            raise ExampleRequestError(f"Multiview input manifest does not exist: {manifest_path}")
        request = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        root, request = daytime_manifest(include_lidar=joint_lidar and lidar_control is None)
    multiview = request.get("multiview")
    if not isinstance(multiview, dict):
        raise ExampleRequestError("Multiview input manifest has no multiview object")
    views = multiview.get("views")
    if not isinstance(views, list) or not views:
        raise ExampleRequestError("Multiview input manifest has no views")
    if any(not isinstance(view, dict) for view in views):
        raise ExampleRequestError("Multiview view entries must be objects")
    if joint_lidar:
        keys = [view.get("camera_key") for view in views]
        cameras = set(keys)
        rigs = (set(DAYTIME_CAMERAS), set(CAMERA_KEYS))
        if len(cameras) != len(keys) or cameras not in rigs:
            raise ExampleRequestError("Joint smoke requires the seven daytime cameras or all eleven cameras")
        if any(not view.get("control_path") for view in views):
            raise ExampleRequestError("Joint smoke requires a WSM control for every camera")
        request["model_mode"] = "text2video"
        request.pop("aspect_ratio", None)

    public_views = []
    for view in views:
        public_view: dict[str, Any] = {"camera_key": view["camera_key"]}
        if not isinstance(view.get("prompt"), str) or not view["prompt"].strip():
            raise ExampleRequestError("Every multiview camera requires an explicit prompt")
        public_view["prompt"] = view["prompt"]
        for private_key, public_key in (
            ("control_path", "control"),
            ("vision_path", "vision"),
        ):
            if joint_lidar and private_key == "vision_path":
                continue
            media_path = view.get(private_key)
            if media_path is not None:
                public_view[public_key] = media_to_data_url(
                    _resolve_media_path(root, str(media_path))
                )
        public_views.append(public_view)

    public_multiview: dict[str, Any] = {**multiview, "views": public_views}
    # An offline manifest carries the joint LiDAR control at the top level and
    # names it by path; the public contract nests it and sends the bytes.
    lidar = request.pop("lidar", None) or multiview.get("lidar")
    if lidar_control is not None:
        lidar = {"control_path": str(lidar_control.resolve())}
    if not joint_lidar:
        lidar = None
        public_multiview["output_modality"] = "camera"
    if joint_lidar and not (isinstance(lidar, dict) and lidar.get("control_path")):
        raise ExampleRequestError("Joint smoke requires an HD-map LiDAR control safetensors file")
    public_multiview.pop("lidar", None)
    if isinstance(lidar, dict) and lidar.get("control_path"):
        public_multiview["output_modality"] = "camera_lidar"
        public_multiview["lidar"] = {
            "control": _lidar_data_url(
                _resolve_media_path(root, str(lidar["control_path"]))
            )
        }
        if lidar.get("condition_path") is not None:
            public_multiview["lidar"]["condition"] = _lidar_data_url(
                _resolve_media_path(root, str(lidar["condition_path"]))
            )
        if "num_conditional_sweeps" in lidar:
            public_multiview["lidar"]["num_conditional_sweeps"] = lidar["num_conditional_sweeps"]
    request["multiview"] = public_multiview
    request.pop("name", None)
    request.pop("wsm", None)
    # Offline manifests carry a shared prompt; the server takes only per-view captions.
    request.pop("prompt", None)
    # The server fixes multiview at 30 FPS and rejects an fps field.
    request.pop("fps", None)
    request["num_frames"] = 200
    request.setdefault("num_inference_steps", 35)
    request.setdefault("guidance_scale", 6.0)
    request.setdefault("flow_shift", 10.0)
    return request


def _lidar_control_override() -> Path | None:
    value = os.environ.get(LIDAR_CONTROL_ENV, "").strip()
    return Path(value) if value else None


def camera_request() -> dict[str, Any]:
    """The camera-only fixture case; it ignores the LiDAR control override."""
    return build_request()


def lidar_request() -> dict[str, Any]:
    """The joint camera and HD-map LiDAR fixture case."""
    return build_request(joint_lidar=True, lidar_control=_lidar_control_override())


def check_response(request: dict[str, Any], response: dict[str, Any]) -> None:
    """Require every requested camera once, in order, and LiDAR when requested."""
    multiview = response.get("multiview") or {}
    expected = {view["camera_key"] for view in request["multiview"]["views"]}
    returned = [view["camera_key"] for view in multiview.get("videos", [])]
    if len(returned) != len(expected) or set(returned) != expected:
        raise ValueError("Multiview response must return every requested camera exactly once")
    if multiview.get("camera_order") != returned:
        raise ValueError("Multiview camera_order does not match returned videos")
    joint = request["multiview"].get("output_modality") == "camera_lidar"
    if joint and not isinstance(multiview.get("lidar"), dict):
        raise ValueError("Joint multiview response is missing LiDAR output")

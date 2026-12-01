# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Artifact handling shared by live-server and direct Generator runners."""

from __future__ import annotations

import base64
import binascii
import json
from pathlib import Path
import re
from typing import Any

from examples.common import json_bytes, summarize_data_urls, write_json


_ARTIFACT_NAMES = (
    "request.json",
    "vision.jpg",
    "vision.mp4",
    "action.json",
    "multiview.json",
    "lidar.safetensors",
    "result.json",
)


def begin_case(
    case_id: str,
    request: dict[str, Any],
    *,
    output_root: Path,
) -> tuple[Path, bytes]:
    """Clear stale files and save the exact request for one case."""

    output_dir = output_root / case_id
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in _ARTIFACT_NAMES:
        (output_dir / name).unlink(missing_ok=True)
    for path in output_dir.glob("vision_view*.mp4"):
        path.unlink()

    payload = json_bytes(request)
    (output_dir / "request.json").write_bytes(payload)
    print("Request:")
    print(json.dumps(summarize_data_urls(request), indent=2, sort_keys=True))
    print(f"Saved exact request body to {output_dir / 'request.json'}")
    return output_dir, payload


def _decode_media(encoded_media: object, *, field: str, kind: str) -> bytes:
    """Decode one base64 image or video response field."""

    if not isinstance(encoded_media, str):
        raise ValueError(f"Generator response has no string {field!r} field")
    if encoded_media.startswith("data:"):
        try:
            header, encoded_media = encoded_media.split(",", 1)
        except ValueError as exc:
            raise ValueError(
                f"Malformed {kind} data URL in Generator response"
            ) from exc
        if ";base64" not in header:
            raise ValueError(
                f"Generator response {kind} data URL is not base64 encoded"
            )
    try:
        media = base64.b64decode(encoded_media, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(
            f"Generator response {kind} is not valid base64"
        ) from exc
    if not media:
        raise ValueError(f"Generator response decoded to an empty {kind}")
    return media


def _video_frame_count(path: Path) -> int:
    """Decode a saved video and return its exact frame count."""
    import av

    with av.open(str(path), mode="r") as container:
        if not container.streams.video:
            raise ValueError("Generator response video has no video stream")
        return sum(1 for _ in container.decode(container.streams.video[0]))


def _safe_camera_name(camera: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", camera).strip("_") or "camera"


def _write_lidar_output(output_dir: Path, lidar: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    from safetensors.numpy import load

    blob = _decode_media(lidar.get("b64_frames"), field="multiview.lidar.b64_frames", kind="LiDAR")
    tensors = load(blob)
    if set(tensors) != {"frames"}:
        raise ValueError("LiDAR safetensors must contain only the frames tensor")
    frames = tensors["frames"]
    if list(frames.shape) != lidar.get("shape"):
        raise ValueError("LiDAR tensor shape does not match response metadata")
    if frames.ndim == 5 and frames.shape[0] == 1:
        frames = frames[0]
    if (frames.ndim != 4 or frames.shape[0] != 3 or frames.shape[1] < 1
            or frames.shape[2:] != (128, 1800) or frames.dtype != np.float32):
        raise ValueError("LiDAR frames must be float32 [3,T,128,1800]")
    if frames.shape[1] != lidar.get("num_frames"):
        raise ValueError("LiDAR sweep count does not match response metadata")
    fps = lidar.get("fps")
    if not isinstance(fps, (int, float)) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("LiDAR FPS must be finite and positive")
    if (not np.isfinite(frames).all() or (frames[0] < 0).any()
            or (frames[1:] < 0).any() or (frames[1:] > 1).any()):
        raise ValueError("LiDAR requires finite nonnegative ranges and unit intensity/validity")
    if lidar.get("apply_validity_mask") and not np.isin(frames[2], [0, 1]).all():
        raise ValueError("Masked LiDAR validity must be binary")
    (output_dir / "lidar.safetensors").write_bytes(blob)
    return {**{key: value for key, value in lidar.items() if key != "b64_frames"},
            "path": "lidar.safetensors", "bytes": len(blob)}


def _write_multiview_outputs(
    output_dir: Path,
    multiview: dict[str, Any],
    *,
    expected_video_frames: int | None,
) -> dict[str, Any]:
    videos = multiview.get("videos")
    if not isinstance(videos, list) or not videos:
        raise ValueError("Generator multiview response must contain non-empty videos")

    camera_outputs = []
    for index, item in enumerate(videos):
        if not isinstance(item, dict):
            raise ValueError("Generator multiview videos must be JSON objects")
        camera_key = item.get("camera_key")
        if not isinstance(camera_key, str) or not camera_key:
            raise ValueError("Generator multiview video has no camera_key")
        media = _decode_media(
            item.get("b64_video"),
            field=f"multiview.videos[{index}].b64_video",
            kind="video",
        )
        media_name = f"vision_view{index:02d}_{_safe_camera_name(camera_key)}.mp4"
        media_path = output_dir / media_name
        media_path.write_bytes(media)
        camera_result: dict[str, Any] = {
            "camera_key": camera_key,
            "path": media_path.name,
            "bytes": len(media),
        }
        if expected_video_frames is not None:
            actual_frames = _video_frame_count(media_path)
            if actual_frames != expected_video_frames:
                raise ValueError(
                    "Generator multiview response frame count does not match "
                    f"the request for {camera_key}: requested "
                    f"{expected_video_frames}, got {actual_frames}."
                )
            camera_result["frames"] = actual_frames
        camera_outputs.append(camera_result)

    metadata = {
        key: multiview[key]
        for key in ("camera_order", "frames_per_view", "fps", "width", "height")
        if key in multiview
    }
    result = {"videos": camera_outputs, **metadata}
    if multiview.get("lidar") is not None:
        result["lidar"] = _write_lidar_output(output_dir, multiview["lidar"])
    write_json(output_dir / "multiview.json", result)
    return result


def complete_case(
    output_dir: Path,
    response: dict[str, Any],
    *,
    backend: str,
    elapsed: float,
    http_status: int | None = None,
    expected_video_frames: int | None = None,
) -> dict[str, Any]:
    """Write one visual output or one action-only output plus metadata."""

    output_fields = [
        (field, kind, filename)
        for field, kind, filename in (
            ("b64_image", "image", "vision.jpg"),
            ("b64_video", "video", "vision.mp4"),
        )
        if response.get(field) is not None
    ]
    if len(output_fields) > 1:
        raise ValueError(
            "Generator response must contain at most one non-null output field: "
            "'b64_image' or 'b64_video'"
        )

    action = response.get("action")
    action_result: dict[str, Any] | None = None
    if action is not None:
        if output_fields and output_fields[0][1] != "video":
            raise ValueError(
                "Generator response 'action' is only valid with 'b64_video'"
            )
        if not isinstance(action, dict):
            raise ValueError("Generator response 'action' must be a JSON object")
        action_path = output_dir / "action.json"
        write_json(action_path, action)
        action_result = {"path": action_path.name}
        for key in ("shape", "dtype", "raw_action_dim", "action_mode", "domain_id"):
            if key in action:
                action_result[key] = action[key]

    multiview = response.get("multiview")
    multiview_result: dict[str, Any] | None = None
    if multiview is not None:
        if output_fields or action_result is not None:
            raise ValueError(
                "Generator response 'multiview' cannot be combined with "
                "'b64_image', 'b64_video', or 'action'"
            )
        if not isinstance(multiview, dict):
            raise ValueError("Generator response 'multiview' must be a JSON object")
        multiview_result = _write_multiview_outputs(
            output_dir,
            multiview,
            expected_video_frames=expected_video_frames,
        )

    if not output_fields and action_result is None and multiview_result is None:
        raise ValueError(
            "Generator response must contain image, video, multiview, or action output"
        )

    result: dict[str, Any] = {
        "backend": backend,
        "elapsed_seconds": round(elapsed, 3),
        "action": action_result,
    }
    if multiview_result is not None:
        result["multiview"] = multiview_result
    if output_fields:
        output_field, output_kind, output_name = output_fields[0]
        media = _decode_media(
            response[output_field],
            field=output_field,
            kind=output_kind,
        )
        media_path = output_dir / output_name
        media_path.write_bytes(media)
        result[output_kind] = {"path": media_path.name, "bytes": len(media)}
        if output_kind == "video" and expected_video_frames is not None:
            actual_frames = _video_frame_count(media_path)
            if actual_frames != expected_video_frames:
                raise ValueError(
                    "Generator response frame count does not match the request: "
                    f"requested {expected_video_frames}, got {actual_frames}."
                )
            result[output_kind]["frames"] = actual_frames
    if http_status is not None:
        result["http_status"] = http_status
    write_json(output_dir / "result.json", result)
    return result


def fail_case(
    output_dir: Path,
    exc: BaseException,
    *,
    backend: str,
    elapsed: float,
    http_status: int | None = None,
) -> None:
    """Record a failed case without hiding its original exception."""

    (output_dir / "vision.jpg").unlink(missing_ok=True)
    (output_dir / "vision.mp4").unlink(missing_ok=True)
    (output_dir / "action.json").unlink(missing_ok=True)
    (output_dir / "multiview.json").unlink(missing_ok=True)
    (output_dir / "lidar.safetensors").unlink(missing_ok=True)
    for path in output_dir.glob("vision_view*.mp4"):
        path.unlink()
    result: dict[str, Any] = {
        "backend": backend,
        "elapsed_seconds": round(elapsed, 3),
        "error": f"{type(exc).__name__}: {exc}",
    }
    if http_status is not None:
        result["http_status"] = http_status
    write_json(output_dir / "result.json", result)

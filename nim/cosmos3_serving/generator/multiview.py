# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Multiview-AV request staging, vLLM-Omni argument mapping and camera-major output.

Imports stay light: numpy and the video codec load inside the functions that use them.
"""

from __future__ import annotations

import json
import logging
import math
import os
import struct
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from .media import (
    IMAGE_OR_VIDEO,
    MediaValidationError,
    decode_media_input,
    decode_video_frames,
    encode_video_frames,
    probe_video,
    read_media_bytes,
    stage_media_bytes,
    write_media_file,
)
from .schemas import (
    MULTIVIEW_CAMERA_KEYS,
    MULTIVIEW_CONTROL_MODALITY,
    model_frame_count,
)
from .schemas.shapes import tier_and_aspect

logger = logging.getLogger(__name__)

# Numeric LiDAR contract of the multiview checkpoint and vLLM-Omni's cosmos3_lidar
# admission: FP32 frames[range, intensity, validity][sweeps][128][1800] at 10 Hz.
MULTIVIEW_LIDAR_FPS = 10.0
MULTIVIEW_LIDAR_TENSOR = "frames"
MULTIVIEW_LIDAR_CHANNELS = ("range", "intensity", "validity")
MULTIVIEW_LIDAR_GRID = (128, 1800)
# Default prefix length vLLM-Omni conditions on when only lidar.condition is given.
MULTIVIEW_LIDAR_DEFAULT_CONDITION_SWEEPS = 1
_SAFETENSORS_MAX_HEADER_BYTES = 100_000_000


def is_multiview_request(request: Any) -> bool:
    """True for a public request carrying a ``multiview`` block."""
    return getattr(request, "multiview", None) is not None


def is_multiview_video_args(video_args: Any) -> bool:
    """True for the normalized ``video_args`` this module builds for multiview."""
    return bool(video_args) and isinstance(video_args.get("multiview"), dict)


def is_multiview_variant(engine_cfg: Any) -> bool:
    """True when the engine config selects the multiview model variant."""
    return getattr(engine_cfg, "model_variant", None) == "multiview"


def _ordered_multiview_views(request: Any) -> list[Any]:
    by_camera = {view.camera_key: view for view in request.multiview.views}
    return [
        by_camera[camera]
        for camera in MULTIVIEW_CAMERA_KEYS
        if camera in by_camera
    ]


def _require_multiview_control_video(
    video_info: Any,
    *,
    num_output_frames: int,
    label: str,
) -> None:
    # The model generates a 4k+1 count per camera. One missing final frame is
    # tolerated, as for transfer WSM controls; vLLM-Omni repeats the last frame.
    required_frames = model_frame_count(num_output_frames) - 1
    if video_info.frame_count < required_frames:
        raise ValueError(
            f"{label} has insufficient frames: requires at least "
            f"{required_frames}, got {video_info.frame_count}."
        )


def multiview_lidar_sweeps(num_frames: int, fps: float) -> int:
    """LiDAR sweeps vLLM-Omni reads for the generated camera clip."""
    # Imported lazily: vLLM-Omni is only installed in the engine image.
    from vllm_omni.model_extras.cosmos3_lidar import required_lidar_sweeps

    return required_lidar_sweeps(model_frame_count(num_frames), fps, MULTIVIEW_LIDAR_FPS)


def _read_safetensors_header(path: str, label: str) -> tuple[dict[str, Any], int, int]:
    try:
        with open(path, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise MediaValidationError(f"{label} is not a safetensors file.")
            header_bytes = struct.unpack("<Q", prefix)[0]
            if header_bytes > min(size - 8, _SAFETENSORS_MAX_HEADER_BYTES):
                raise MediaValidationError(f"{label} has an invalid safetensors header length.")
            header = json.loads(handle.read(header_bytes))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MediaValidationError(f"{label} has an invalid safetensors header: {exc}") from None
    if not isinstance(header, dict):
        raise MediaValidationError(f"{label} has an invalid safetensors header.")
    return header, header_bytes, size


def validate_multiview_lidar(path: str, *, label: str, min_sweeps: int) -> None:
    """Reject LiDAR uploads that vLLM-Omni would fail on, before inference."""
    import numpy as np

    header, header_bytes, size = _read_safetensors_header(path, label)
    names = sorted(key for key in header if key != "__metadata__")
    if names != [MULTIVIEW_LIDAR_TENSOR]:
        raise MediaValidationError(
            f"{label} must contain exactly one tensor named "
            f"{MULTIVIEW_LIDAR_TENSOR!r}; got {names}."
        )
    info = header[MULTIVIEW_LIDAR_TENSOR]
    if not isinstance(info, dict):
        raise MediaValidationError(f"{label} has an invalid {MULTIVIEW_LIDAR_TENSOR!r} entry.")
    if info.get("dtype") != "F32":
        raise MediaValidationError(
            f"{label} tensor {MULTIVIEW_LIDAR_TENSOR!r} must be F32; got {info.get('dtype')!r}."
        )
    shape = info.get("shape")
    expected = f"[{len(MULTIVIEW_LIDAR_CHANNELS)}, sweeps, {MULTIVIEW_LIDAR_GRID[0]}, {MULTIVIEW_LIDAR_GRID[1]}]"
    if (
        not isinstance(shape, list)
        or len(shape) != 4
        or any(type(dim) is not int for dim in shape)
        or shape[0] != len(MULTIVIEW_LIDAR_CHANNELS)
        or tuple(shape[2:]) != MULTIVIEW_LIDAR_GRID
    ):
        raise MediaValidationError(
            f"{label} tensor {MULTIVIEW_LIDAR_TENSOR!r} must have shape {expected} "
            f"with channels {list(MULTIVIEW_LIDAR_CHANNELS)}; got {shape}."
        )
    if shape[1] < min_sweeps:
        raise MediaValidationError(
            f"{label} has {shape[1]} LiDAR sweeps; this request requires at least {min_sweeps}."
        )
    data_bytes = math.prod(shape) * 4
    if info.get("data_offsets") != [0, data_bytes] or size != 8 + header_bytes + data_bytes:
        raise MediaValidationError(
            f"{label} tensor data does not match its declared F32 shape {shape}."
        )
    # Check values only in the sweeps vLLM-Omni reads; later sweeps are ignored.
    frames = np.memmap(path, dtype="<f4", mode="r", offset=8 + header_bytes, shape=tuple(shape))
    frames = frames[:, :min_sweeps]
    for name, channel in zip(MULTIVIEW_LIDAR_CHANNELS, frames):
        if not np.isfinite(channel).all():
            raise MediaValidationError(f"{label} {name} values must be finite.")
    if (frames[0] < 0).any():
        raise MediaValidationError(f"{label} range values must be non-negative.")
    if ((frames[1] < 0) | (frames[1] > 1)).any():
        raise MediaValidationError(f"{label} intensity values must be in [0, 1].")
    if ((frames[2] < 0) | (frames[2] > 1)).any():
        raise MediaValidationError(f"{label} validity values must be in [0, 1].")


def _is_recognized_image(media: bytes) -> bool:
    from PIL import Image

    try:
        with Image.open(BytesIO(media)):
            return True
    except (OSError, ValueError):
        return False


def _is_video_container(path: str) -> bool:
    import av

    try:
        with av.open(path, mode="r") as container:
            return container.streams.best("video") is not None
    except Exception:
        return False


def _decode_first_frame_vision(
    reference: str,
    *,
    request_dir: str,
    index: int,
    allow_url_input: bool,
    max_image_input_bytes: int,
    max_video_input_bytes: int,
) -> str:
    """Stage an image2video vision input; an RGB video contributes its first frame."""
    png_name = f"multiview_vision_{index:02d}.png"
    # Read once: a URL is fetched a single time and both interpretations use the bytes.
    media = read_media_bytes(
        reference,
        media_type=IMAGE_OR_VIDEO,
        allow_url=allow_url_input,
        max_bytes=max(max_image_input_bytes, max_video_input_bytes),
    )
    try:
        return stage_media_bytes(
            media,
            media_type="image",
            temp_dir=request_dir,
            filename=png_name,
            max_bytes=max_image_input_bytes,
        ).path
    except ValueError as exc:
        # Report the image error only for content that is an image.
        if _is_recognized_image(media):
            raise
        image_exc = exc
    video = stage_media_bytes(
        media,
        media_type="video",
        temp_dir=request_dir,
        filename=f"multiview_vision_{index:02d}_source.mp4",
        max_bytes=max_video_input_bytes,
    )
    try:
        frames = decode_video_frames(video.path, max_frames=1, keep="first")
    except ValueError:
        # Bytes that are not a video container are reported as the failed image.
        if not _is_video_container(video.path):
            raise image_exc from None
        raise
    if not frames:
        raise ValueError("Multiview vision video contains no decodable frames.")
    path = str(Path(request_dir) / png_name)
    frames[0].save(path)
    return path


def build_multiview_extra_args(
    request: Any,
    *,
    request_dir: str,
    allow_url_input: bool,
    max_image_input_bytes: int,
    max_video_input_bytes: int,
    max_lidar_input_bytes: int,
) -> dict[str, Any]:
    """Stage per-view media and build vLLM-Omni multiview extra args."""
    def stage_view(index: int, view: Any) -> dict[str, Any]:
        staged = {
            "camera_key": view.camera_key,
            "prompt": view.prompt,
        }
        control = decode_media_input(
            view.control,
            media_type="video",
            temp_dir=request_dir,
            filename=f"multiview_control_{index:02d}.mp4",
            allow_url=allow_url_input,
            max_bytes=max_video_input_bytes,
        )
        info = probe_video(control.path)
        _require_multiview_control_video(
            info,
            num_output_frames=request.num_frames,
            label=f"Multiview {view.camera_key} control",
        )
        staged["control_path"] = control.path

        # The request model guarantees vision for every view of image2video
        # and for none of text2video (schemas.multiview).
        if request.model_mode == "image2video":
            staged["vision_path"] = _decode_first_frame_vision(
                view.vision,
                request_dir=request_dir,
                index=index,
                allow_url_input=allow_url_input,
                max_image_input_bytes=max_image_input_bytes,
                max_video_input_bytes=max_video_input_bytes,
            )
        return staged

    # Views decode and validate independently. Results and the first error
    # keep camera order.
    ordered = list(_ordered_multiview_views(request))
    with ThreadPoolExecutor(max_workers=max(len(ordered), 1), thread_name_prefix="multiview-stage") as pool:
        views: list[dict[str, Any]] = list(pool.map(stage_view, range(len(ordered)), ordered))

    tier = request.resolution.split("_", 1)[0]
    # A bare tier selects upstream's automatic sizing from the first WSM input.
    aspect_ratio = (
        "auto" if request.resolution == tier else tier_and_aspect(request.resolution)[1]
    )
    multiview: dict[str, Any] = {
        "views": views,
        "num_frames": request.num_frames,
        "resolution": tier,
        "aspect_ratio": aspect_ratio,
    }
    if request.model_mode == "image2video":
        multiview["condition_video_as_image"] = True
        multiview["condition_frame_indexes_vision"] = [0]

    # Per-camera conditioning is world scenario maps only; the data model
    # admits no other control modality.
    extra_args: dict[str, Any] = {
        "multiview": multiview,
        MULTIVIEW_CONTROL_MODALITY: {},
    }
    extra_args["per_view_negative_prompt"] = request.multiview.per_view_negative_prompt

    if request.multiview.output_modality == "camera_lidar":
        sweeps = multiview_lidar_sweeps(request.num_frames, request.fps)
        condition_sweeps = request.multiview.lidar.num_conditional_sweeps
        if condition_sweeps is None:
            condition_sweeps = MULTIVIEW_LIDAR_DEFAULT_CONDITION_SWEEPS
        # Joint generation conditions on a measured prefix; it cannot reconstruct every sweep.
        if request.multiview.lidar.condition is not None and condition_sweeps >= sweeps:
            raise ValueError(
                f"multiview.lidar.num_conditional_sweeps={condition_sweeps} must leave at "
                f"least one of this request's {sweeps} LiDAR sweeps to generate; "
                f"use at most {sweeps - 1}."
            )
        lidar = decode_media_input(
            request.multiview.lidar.control,
            media_type="lidar",
            temp_dir=request_dir,
            filename="multiview_lidar_control.safetensors",
            allow_url=allow_url_input,
            max_bytes=max_lidar_input_bytes,
        )
        validate_multiview_lidar(lidar.path, label="multiview.lidar.control", min_sweeps=sweeps)
        extra_args["lidar"] = {
            "control_path": lidar.path,
            "return_output": True,
        }
        if request.multiview.lidar.condition is not None:
            condition = decode_media_input(
                request.multiview.lidar.condition,
                media_type="lidar",
                temp_dir=request_dir,
                filename="multiview_lidar_condition.safetensors",
                allow_url=allow_url_input,
                max_bytes=max_lidar_input_bytes,
            )
            validate_multiview_lidar(
                condition.path, label="multiview.lidar.condition", min_sweeps=condition_sweeps
            )
            extra_args["lidar"]["condition_path"] = condition.path
            if request.multiview.lidar.num_conditional_sweeps is not None:
                extra_args["lidar"]["num_conditional_sweeps"] = request.multiview.lidar.num_conditional_sweeps
    return extra_args


# Camera-major output: frame bookkeeping, per-camera encode, staged files.
# Every camera is its own VP9 process and they all run at once, so a loaded
# host needs far longer than a single-view encode.
MULTIVIEW_ENCODE_TIMEOUT_SECONDS = 15 * 60


def null_multiview_output() -> np.ndarray:
    import numpy as np

    return np.array([b"null"], dtype=np.bytes_)


@dataclass(frozen=True)
class MultiviewLayout:
    """Cameras, per-camera frame count and rate of one multiview output."""

    cameras: list[str]
    frames_per_view: int
    fps: float

    @property
    def total_frames(self) -> int:
        return len(self.cameras) * self.frames_per_view


def resolve_multiview_layout(
    *,
    video_extra_args: dict,
    diffusion_metadata: dict | None,
    fallback_frames_per_view: int,
    fallback_fps: float,
) -> MultiviewLayout:
    metadata = (diffusion_metadata or {}).get("multiview", {})
    views = video_extra_args["multiview"]["views"]
    return MultiviewLayout(
        cameras=list(metadata.get("cameras") or [view["camera_key"] for view in views]),
        frames_per_view=int(metadata.get("frames_per_view", fallback_frames_per_view)),
        fps=float(metadata.get("fps", fallback_fps)),
    )


def split_camera_major_frames(
    frames: np.ndarray,
    *,
    cameras: list[str],
    frames_per_view: int,
) -> dict[str, np.ndarray]:
    expected = len(cameras) * frames_per_view
    if int(frames.shape[0]) != expected:
        raise RuntimeError(
            "Multiview output frame count does not match camera metadata: "
            f"expected {expected}, got {int(frames.shape[0])}."
        )
    return {
        camera: frames[index * frames_per_view : (index + 1) * frames_per_view]
        for index, camera in enumerate(cameras)
    }


def trim_camera_major_frames(
    frames: np.ndarray,
    *,
    num_views: int,
    generated_frames_per_view: int,
    requested_frames_per_view: int,
) -> np.ndarray:
    """Trim VAE cadence padding from each camera without shifting boundaries."""
    if num_views < 1 or not 0 < requested_frames_per_view <= generated_frames_per_view:
        raise RuntimeError("Invalid multiview generated/requested frame counts.")
    expected = num_views * generated_frames_per_view
    if frames.shape[0] != expected:
        raise RuntimeError(
            "Multiview output frame count does not match camera metadata: "
            f"expected {expected}, got {frames.shape[0]}."
        )
    if requested_frames_per_view == generated_frames_per_view:
        return frames
    camera_frames = frames.reshape(num_views, generated_frames_per_view, *frames.shape[1:])
    return camera_frames[:, :requested_frames_per_view].reshape(
        num_views * requested_frames_per_view, *frames.shape[1:]
    )


def unlink_staged_files(paths: Iterable[str]) -> None:
    """Remove staged output files that were never handed to the HTTP process."""
    for path in paths:
        if not path:
            continue
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not remove staged output %s.", path, exc_info=True)


def staged_paths_in_output(raw: object) -> list[str]:
    """Every staged file path referenced by a (possibly malformed) multiview output."""
    if not isinstance(raw, dict):
        return []
    items = [item for item in raw.get("videos") or [] if isinstance(item, dict)]
    lidar = raw.get("lidar")
    if isinstance(lidar, dict):
        items.append(lidar)
    return [item["path"] for item in items if isinstance(item.get("path"), str) and item["path"]]


def staged_paths_in_json(multiview_json: np.ndarray) -> list[str]:
    try:
        return staged_paths_in_output(json.loads(multiview_json.item()))
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError):
        return []


def staged_lidar_path(diffusion_metadata: dict | None) -> str:
    lidar = (diffusion_metadata or {}).get("lidar")
    path = lidar.get("path") if isinstance(lidar, dict) else None
    return path if isinstance(path, str) else ""


def build_multiview_json(
    frames: np.ndarray,
    *,
    layout: MultiviewLayout,
    diffusion_metadata: dict | None,
    crf: int,
) -> np.ndarray:
    """Encode each camera to a staged MP4 and describe the files as JSON.

    On failure the camera files written so far are removed; a staged LiDAR file
    is owned by the caller until this returns.
    """
    import numpy as np

    per_camera = split_camera_major_frames(
        frames,
        cameras=layout.cameras,
        frames_per_view=layout.frames_per_view,
    )
    def encode_camera(camera: str) -> bytes:
        clip = per_camera[camera]
        return encode_video_frames(
            (np.ascontiguousarray(frame) for frame in clip),
            width=clip.shape[2],
            height=clip.shape[1],
            fps=layout.fps,
            crf=crf,
            timeout=MULTIVIEW_ENCODE_TIMEOUT_SECONDS,
            # VP9 cannot exceed its raw input, so this bounds everything staged at once.
            max_encoded_bytes=frames.nbytes,
        )

    # Each camera is an independent ffmpeg process; encode them concurrently.
    with ThreadPoolExecutor(
        max_workers=len(layout.cameras), thread_name_prefix="multiview-encode"
    ) as pool:
        encoded = list(pool.map(encode_camera, layout.cameras))
    written: list[str] = []
    try:
        videos = []
        for camera, video in zip(layout.cameras, encoded, strict=True):
            path = write_media_file(video)
            written.append(path)
            videos.append({"camera_key": camera, "path": path})
        response = {
            "videos": videos,
            "camera_order": layout.cameras,
            "frames_per_view": layout.frames_per_view,
            "fps": layout.fps,
            "width": int(frames.shape[2]),
            "height": int(frames.shape[1]),
        }
        lidar = (diffusion_metadata or {}).get("lidar")
        if isinstance(lidar, dict) and lidar.get("path"):
            response["lidar"] = _lidar_descriptor(lidar)
        return np.array(
            [json.dumps(response, allow_nan=False).encode("utf-8")],
            dtype=np.bytes_,
        )
    except BaseException:
        unlink_staged_files(written)
        raise


def _lidar_descriptor(lidar: dict) -> dict:
    return {
        "path": lidar["path"],
        "fps": float(lidar["fps"]),
        "num_frames": int(lidar["num_frames"]),
        "shape": [int(value) for value in lidar["shape"]],
        "channels": list(lidar["channels"]),
        "units": list(lidar["units"]),
        "apply_validity_mask": bool(lidar["apply_validity_mask"]),
        "validity_threshold": float(lidar["validity_threshold"]),
    }

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The bidirectional joint camera + range-sensor transfer requests (retirement map item 3a, row 14): camera + LiDAR,
camera + radar and camera + LiDAR + radar on a NON-causal student.

Legacy (T''' b1aaf43d432) runs these three routes through ``packages/cosmos3/cosmos3/transfer.py``: the shared camera side
(``_prepare_joint_camera_side`` :3268 -- captions read from data, one chunk only, the VAE-padded frame count, the per-camera
controls and optional condition clips loaded once across the replica -- and ``_build_joint_camera_items`` :2943, the
camera-major ``[control, target]`` pair every joint batch repeats), the sensor controls (``_load_lidar_control`` :540 /
``_load_joint_lidar_condition`` :557 / ``load_lidar_condition`` :586, ``load_radar_transfer_control`` :730 /
``_load_radar_control`` :791) and the three training-shaped batch builders (``build_joint_cam_lidar_batch`` :3030,
``build_joint_cam_radar_batch`` :3628, ``build_joint_cam_lidar_radar_batch`` :3873). This module is that request side on the
route's own readers: the multiview processors (``data/generator/processors/multiview``), the LiDAR request helpers of the
causal arm (``lidar_ar_requests``: the rangemap reader, the width conformance, the sweep clock) and the radar rangemap
readers (``data/tokenizer/radar/preprocessing``). The texts are legacy's. The causal camera + LiDAR arm
(``lidar_ar_requests`` / ``ar_multiview_joint``) is untouched: it reads nothing from here.

Admission: ``snapshot_joint_sensor_codecs`` tells the inferencer which sensors the published checkpoint can decode, so the
D6 refusal of ``multiview_requests`` narrows to the sensors the snapshot has no tokenizer for.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import (
    INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY,
)
from cosmos_framework.data.generator.conditioning.replica_partition import WorkUnit
from cosmos_framework.data.generator.processors.multiview import (
    build_camera_major_video,
    load_multiview_media_pixels,
    load_multiview_media_units,
    pad_multiview_view_video,
)
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    list_rangemap_sweep_ids,
    load_prepared_lidar_video_3ch,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.data.tokenizer.radar.grid import NUM_CHANNELS as RADAR_NUM_CHANNELS
from cosmos_framework.datasets.generator.augmentors.text_tokenizer import (
    _SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER,
    _SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER,
    _SYSTEM_PROMPT_TRANSFER,
)
from cosmos_framework.datasets.generator.multiview.camera_attributes import MADS_CAMERA_VIEW_MAPPING
from cosmos_framework.datasets.generator.multiview.sample_cape import resolve_sample_start_poses
from cosmos_framework.inference.preprocessing import lidar_ar_requests, multiview_captions
from cosmos_framework.inference.preprocessing.control_media import pad_temporal_frames
from cosmos_framework.inference.preprocessing.multiview_captions import with_camera_pose_info
from cosmos_framework.inference.preprocessing.omni_requests import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    ConditionVisionMode,
    OmniSampleArgs,
)
from cosmos_framework.inference.preprocessing.prompts import get_prompt_sample_data
from cosmos_framework.runtime.io.tokenizer.lidar_paths import is_remote_uri
from cosmos_framework.runtime.logging import log

# transfer.py:427-441 -- the dataset names the training-format augmentors stamp on the batch, so a checkpoint sees the name it
# was trained under; the sensor clocks the samplers fall back to when the model config records none
JOINT_CAM_LIDAR_DATASET_NAME = "joint_cam_lidar_transfer"
JOINT_CAM_RADAR_DATASET_NAME = "joint_cam_radar_transfer"
JOINT_CAM_LIDAR_RADAR_DATASET_NAME = "joint_cam_lidar_radar_transfer"
JOINT_DEFAULT_LIDAR_FPS = 10.0
JOINT_DEFAULT_RADAR_FPS = 20.0
_RADAR_TENSOR_SUFFIXES = {".pt", ".pth"}
_LIDAR_TENSOR_SUFFIXES = {".pt", ".pth"}

# transfer.py:3460-3464 / :3774-3778 / :4037-4041 -- the control-emphasis sentence of each joint mode
JOINT_CAM_LIDAR_CONTROL_EMPHASIS = (
    " Follow the wsm and lidar control videos precisely: every camera view must"
    " align with its world-scenario map, and the LiDAR rangemap must align with the"
    " HD-map rangemap, at every frame."
)
JOINT_CAM_RADAR_CONTROL_EMPHASIS = (
    " Follow the wsm and radar control videos precisely: every camera view must"
    " align with its world-scenario map, and the radar BEV must align with the"
    " HD-map BEV, at every scan."
)
JOINT_CAM_LIDAR_RADAR_CONTROL_EMPHASIS = (
    " Follow the wsm, lidar, and radar control videos precisely: every camera"
    " view must align with its world-scenario map, the LiDAR rangemap must align"
    " with the HD-map rangemap, and the radar BEV must align with the HD-map BEV."
)

MediaLoader = Callable[..., torch.Tensor]


# --- admission facts -------------------------------------------------------------------------------------------------------


def _read(config: Any, name: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    try:
        value = getattr(config, name)
    except Exception:
        return default
    return default if value is None else value


def snapshot_joint_sensor_codecs(model_config: Any) -> tuple[bool, bool]:
    """``(lidar, radar)``: which range sensors the published checkpoint can decode -- a declared tokenizer AND its latent
    channel count (``loading/pipeline.py`` binds the bundled codec from these two facts). The D6 refusal of
    ``multiview_requests`` keeps only the sensors that are missing here."""
    lidar = _read(model_config, "lidar_tokenizer") is not None and _read(model_config, "lidar_state_ch") is not None
    radar = _read(model_config, "radar_tokenizer") is not None and _read(model_config, "radar_state_ch") is not None
    return bool(lidar), bool(radar)


def joint_mode_name(sample: Any) -> str | None:
    """Legacy's mode label of a joint sensor sample (the order of ``inference.py:3999-4024``), ``None`` for any other."""
    if getattr(sample, "is_joint_cam_lidar_radar_transfer", False):
        return "camera+LiDAR+radar"
    if getattr(sample, "is_joint_cam_lidar_transfer", False):
        return "camera+LiDAR"
    if getattr(sample, "is_joint_cam_radar_transfer", False):
        return "camera+radar"
    return None


# --- the camera side (transfer.py:2934-3022, :3137-3177, :3248-3388) ----------------------------------------------------------


@dataclass
class JointCameraSide:
    """Camera-side inputs shared by the joint cam+LiDAR and cam+radar paths (``_JointCameraSide`` :3248).

    ``sample`` is returned because reading captions from data can rewrite the prompt and the frame count, and the caller
    must go on using the rewritten copy.
    """

    sample: OmniSampleArgs
    num_camera_frames: int
    # The frames the caller actually keeps. ``num_camera_frames`` is rounded up to the VAE's temporal grid, and those
    # padded frames are not sensor targets.
    output_camera_frames: int
    camera_height: int
    camera_width: int
    camera_fps: float
    view_prompts: list[str] | None
    camera_controls: list[torch.Tensor]
    camera_conditions: list[torch.Tensor] | None
    camera_geometry: dict[str, Any] | None = None
    # Source-clock (30 fps) id of every kept camera frame ``[F_output]``: the window the sensors are read on; None for a
    # legacy request (each sensor read from the start of its file).
    source_frame_ids: torch.Tensor | None = None
    # RGB-to-sensor (``multiview.camera_given``): every camera given whole, as training's ``rgb_to_sensor_probability``
    # marks it (``condition_view_indexes_vision`` = every view); empty otherwise.
    condition_view_indexes_vision: list[int] = field(default_factory=list)


def _loaders(video_loader: MediaLoader | None, image_loader: MediaLoader | None) -> tuple[MediaLoader, MediaLoader]:
    if video_loader is not None and image_loader is not None:
        return video_loader, image_loader
    from cosmos_framework.inference.preprocessing.images import (
        load_conditioning_image_pixels,
        load_conditioning_video,
    )

    return video_loader or load_conditioning_video, image_loader or load_conditioning_image_pixels


def load_joint_camera_media(
    requests: Sequence[tuple[Path, int, str]],
    *,
    target_h: int,
    target_w: int,
    keep_on_host: bool,
    partitioner: Any = None,
    video_loader: MediaLoader | None = None,
    image_loader: MediaLoader | None = None,
) -> list[torch.Tensor]:
    """``_load_joint_camera_media`` (:3137): one camera clip per ``(path, max_frames, keep)`` request, each loaded by one
    rank of the replica and broadcast, round-robin in request order (controls first, then condition clips)."""
    loaders = _loaders(video_loader, image_loader)

    def loader(path: Path, max_frames: int, keep: str) -> Callable[[], torch.Tensor]:
        return lambda: load_multiview_media_pixels(
            path,
            target_h=target_h,
            target_w=target_w,
            max_frames=max_frames,
            keep=keep,
            video_loader=loaders[0],
            image_loader=loaders[1],
            video_extensions=VIDEO_EXTENSIONS,
            image_extensions=IMAGE_EXTENSIONS,
        )  # [3,T,H,W]

    units = [WorkUnit(run=loader(path, max_frames, keep)) for path, max_frames, keep in requests]
    return load_multiview_media_units(
        units, partitioner=partitioner, keep_on_host=keep_on_host, label="joint camera media load"
    )  # list[[3,T,H,W]]


def prepare_joint_camera_side(
    sample: OmniSampleArgs,
    pipeline: Any,
    *,
    per_view_captions: bool,
    mode_name: str,
    partitioner: Any = None,
    video_loader: MediaLoader | None = None,
    image_loader: MediaLoader | None = None,
    sync_before_media: Callable[[], Any] = contextlib.nullcontext,
) -> JointCameraSide:
    """``_prepare_joint_camera_side`` (:3268): captions, frame count and per-view control / condition pixels.

    Both joint modes present the cameras identically -- the second sensor is what differs -- so this runs once here rather
    than once per sensor, which is what keeps the modes from drifting apart. ``mode_name`` only names the mode in errors.
    """
    with sync_before_media():
        multiview = sample.multiview
        assert multiview is not None
        if sample.resolution is None:
            raise ValueError(f"resolution is required for joint {mode_name} inference")
        tokenizer_vision_gen = getattr(pipeline, "tokenizer_vision_gen", None)
        if tokenizer_vision_gen is None:
            raise ValueError(f"joint {mode_name} inference requires a vision tokenizer")

        views = multiview.views
        if not views:
            raise ValueError(f"joint {mode_name} transfer requires at least one multiview view")

        camera_width, camera_height = sample.vision_size
        num_camera_frames = sample.num_frames
        view_prompts: list[str] | None = None
        if multiview.load_caption_from_data:
            caption_chunks = _window_caption_chunks(sample) or multiview_captions.load_caption_chunks(sample)
            if not multiview.use_first_chunk_only and len(caption_chunks) > 1:
                raise ValueError(
                    f"Joint {mode_name} inference currently generates one caption chunk; "
                    "set multiview.use_first_chunk_only=True."
                )
            caption_chunk = caption_chunks[0]
            num_camera_frames = multiview_captions.chunk_frame_count(sample, [caption_chunk])
            sample = sample.model_copy(update={"prompt": caption_chunk.prompt, "num_frames": num_camera_frames})
            if per_view_captions:
                if caption_chunk.view_prompts is None:
                    raise ValueError("Joint per-view caption inference requires one caption for every camera")
                view_prompts = list(caption_chunk.view_prompts)
        elif per_view_captions:
            raise ValueError(
                "This checkpoint tokenizes one caption per camera (separate_view_text_tokenization). "
                f"Run with --load-caption-from-data so joint {mode_name} inference can read the "
                "per-camera caption files."
            )

        # Keep an explicit output limit on the camera clock. The VAE may need padded frames (e.g. 65 for a 63-frame clip);
        # those are not sensor targets.
        output_camera_frames = min(num_camera_frames, sample.max_frames or num_camera_frames)
        temporal_compression_factor = int(
            _read(_read(getattr(pipeline, "config", None), "tokenizer"), "temporal_compression_factor")
            or tokenizer_vision_gen.temporal_compression_factor
        )
        num_camera_frames = (
            math.ceil((output_camera_frames - 1) / temporal_compression_factor) * temporal_compression_factor + 1
        )
        if sample.max_frames is None:
            output_camera_frames = num_camera_frames
        if getattr(multiview, "camera_given", False) and output_camera_frames != num_camera_frames:
            # The VAE pads an off-grid count with repeated pixels, which a given camera would mark clean: refuse it (training
            # snaps the kept count down to the tokenizer grid).
            raise ValueError(
                f"camera_given keeps {output_camera_frames} frames, off the tokenizer's {temporal_compression_factor}k+1 grid; "
                f"use {num_camera_frames - temporal_compression_factor} or {num_camera_frames}"
            )
        camera_fps = float(sample.fps)
        # The window on the clip's 30 fps source clock: every camera, sweep and scan is read from ``start``, the cameras every
        # ``stride`` source frames. None keeps the legacy read (the first frames of each file) for every other request.
        window = joint_source_window(sample)
        start, stride = window if window is not None else (0, 1)
        if window is not None and output_camera_frames != window_kept_frames(sample):
            # The opening was chosen for window_kept_frames; a different camera count would read past what was checked.
            raise ValueError(
                f"a source-clock request keeps {output_camera_frames} camera frames but its window was placed for "
                f"{window_kept_frames(sample)}; give num_frames on the tokenizer's {temporal_compression_factor}k+1 grid"
            )
        if window is not None and multiview.load_caption_from_data:
            # The kept source frames must sit inside the caption chunk the prompt is read from.
            from cosmos_framework.datasets.generator.multiview.caption_chunks import (
                validate_caption_coverage,
            )

            assert caption_chunk.frame_ranges_by_camera is not None
            for camera_key, frame_range in caption_chunk.frame_ranges_by_camera.items():
                validate_caption_coverage(
                    camera_key, frame_range, (start, start + stride * (output_camera_frames - 1) + 1)
                )

        def source_span(count: int) -> int:  # source frames that hold ``count`` kept frames
            return start + stride * (count - 1) + 1

        media_requests: list[tuple[Path, int, str]] = []
        for view_index, view in enumerate(views):
            if view.control_path is None:
                raise ValueError(
                    f"joint {mode_name} transfer requires control_path for every view (missing at views[{view_index}])"
                )
            media_requests.append((Path(view.control_path), source_span(output_camera_frames), "first"))
        camera_given = bool(getattr(multiview, "camera_given", False))
        if multiview.has_condition_vision:
            if not sample.condition_frame_indexes_vision and not camera_given:
                raise ValueError("Joint camera conditioning requires at least one condition frame index")
            if camera_given:
                # RGB-to-sensor: the whole real clip of every camera, on the frames the caller keeps (padding is not real).
                num_condition_pixel_frames = output_camera_frames
            elif multiview.condition_vision_mode == ConditionVisionMode.VIDEO:
                num_condition_latent_frames = max(sample.condition_frame_indexes_vision) + 1
                num_condition_pixel_frames = int(
                    tokenizer_vision_gen.get_pixel_num_frames(
                        num_condition_latent_frames, resolution=_read(getattr(pipeline, "config", None), "resolution")
                    )
                )
            else:
                num_condition_pixel_frames = 1
            for view in views:
                assert view.vision_path is not None
                media_requests.append(
                    (
                        Path(view.vision_path),
                        source_span(num_condition_pixel_frames) if window is not None else num_condition_pixel_frames,
                        sample.condition_video_keep or "first",
                    )
                )
    # Controls and condition clips are loaded as one round-robin plan in that order.
    camera_media = load_joint_camera_media(
        media_requests,
        target_h=camera_height,
        target_w=camera_width,
        keep_on_host=multiview.optimize_raw_pixel_memory,
        partitioner=partitioner,
        video_loader=video_loader,
        image_loader=image_loader,
    )
    if window is not None:
        # Indices into each file are source frames only if the file runs on the 30 fps source clock.
        for path, count, _ in media_requests:
            _check_source_clock_video(path, range(start, count, stride))  # the kept frames of this file
        # A video loads as its first ``count`` source frames, so the window is cut out of it; a still image loads as one
        # [3,1,H,W] frame with no source clock, so it is kept whole (cutting it at ``start`` > 0 would leave no frames).
        camera_media = [
            clip if Path(path).suffix.lower() in IMAGE_EXTENSIONS else clip[:, start::stride]
            for (path, _, _), clip in zip(media_requests, camera_media, strict=True)
        ]  # list[[3,T_kept,H,W]] on the window (a still image: [3,1,H,W])
    if window is not None:
        # Every kept frame must have been decoded: a short clip would otherwise be padded (last frame repeated, or gray)
        # and, for a given camera, marked clean for frames that were never read, while the sensors cover the full window.
        wanted = [output_camera_frames] * len(views)
        if multiview.has_condition_vision:
            # A temporal prefix needs every pixel frame its clean latents are encoded from.
            wanted += [output_camera_frames if camera_given else num_condition_pixel_frames] * len(views)
        for index, (clip, frames) in enumerate(zip(camera_media, wanted, strict=True)):
            if int(clip.shape[1]) < frames:
                kind = "control" if index < len(views) else "vision"
                view = views[index % len(views)]
                raise ValueError(
                    f"{view.camera_key} {kind} clip covers {int(clip.shape[1])} of the {frames} frames of the window "
                    f"(source frames {start}..{start + stride * (frames - 1)}); give a longer clip or an earlier window"
                )
    camera_controls = camera_media[: len(views)]  # list[[3,T,H,W]]
    camera_conditions = camera_media[len(views) :] if multiview.has_condition_vision else None  # list[[3,T_cond,H,W]]
    camera_keys = multiview.camera_keys
    surround = getattr(sample.radar, "surround", None) if sample.radar is not None else None
    # Surround radar: one CaPE pose per generated radar, in packing order (sensor_rig.radar_to_rig_by_sensor), as training.
    radar_sensor_names = generated_radar_sensors(sample.radar) if surround is not None else None
    rig_geometry = multiview.sensor_rig
    if rig_geometry is None:
        rig_geometry = rig_geometry_from_rig_file(sample, camera_keys, radar_sensor_names)
    poses = resolve_sample_start_poses(
        {"camera_keys": camera_keys, "rig_geometry": rig_geometry},
        num_views=len(views),
        has_lidar=sample.lidar is not None,
        has_radar=sample.radar is not None,
        radar_sensor_names=radar_sensor_names,
    ).poses  # [V+has_lidar+radar sensors,4,4] or None
    if radar_sensor_names is not None and len(radar_sensor_names) > 1 and poses is None:
        # Without a complete pose set the CaPE fallback holds a single radar pose, which a multi-radar pack cannot use.
        raise ValueError(
            "surround radar needs a complete calibrated rig (multiview.sensor_rig with camera_to_rig, lidar_to_rig and "
            f"radar_to_rig_by_sensor for {radar_sensor_names})"
        )
    return JointCameraSide(
        sample=sample,
        num_camera_frames=num_camera_frames,
        output_camera_frames=output_camera_frames,
        camera_height=camera_height,
        camera_width=camera_width,
        camera_fps=camera_fps,
        view_prompts=view_prompts,
        camera_controls=camera_controls,
        camera_conditions=camera_conditions,
        camera_geometry={"camera_keys": camera_keys, "sample_cape_poses": poses} if poses is not None else None,
        source_frame_ids=(
            start + stride * torch.arange(output_camera_frames, dtype=torch.int64) if window is not None else None
        ),
        condition_view_indexes_vision=list(range(len(views))) if camera_given else [],
    )


def joint_camera_view_ids(sample: OmniSampleArgs, pipeline: Any, *, mode_name: str) -> list[int] | None:
    """Preserve physical camera IDs and request order for view embeddings and radar visibility."""
    config = getattr(pipeline, "config", None)
    expert = _read(config, "diffusion_expert_config")
    mask = _read(_read(config, "multiview_attention"), "mask")
    radar_camera_rule = sample.radar is not None and _read(mask, "radar_visible_cameras") is not None
    if not (_read(expert, "num_view_embeddings", 0) or radar_camera_rule):
        return None
    assert sample.multiview is not None
    identity_keys = sample.multiview.identity_keys
    unknown_keys = [key for key in identity_keys if key not in MADS_CAMERA_VIEW_MAPPING]
    if unknown_keys:
        raise ValueError(f"Joint {mode_name} physical view IDs require known MADS camera keys: {unknown_keys}")
    return [MADS_CAMERA_VIEW_MAPPING[key] for key in identity_keys]


@dataclass
class JointCameraItems:
    """Camera-major ``[control, target]`` pair plus the shapes every joint batch repeats (``_JointCameraItems`` :2934)."""

    items: list[torch.Tensor]  # list[[1,3,V*F,H,W]]
    sample_n_views: int
    size: torch.Tensor  # [1,4]
    condition_frame_indexes_vision: list[int]
    condition_view_indexes_vision: list[int] = field(default_factory=list)


def build_joint_camera_items(
    camera_control: torch.Tensor | list[torch.Tensor],
    camera_conditions: list[torch.Tensor] | None,
    *,
    num_camera_frames: int,
    camera_height: int,
    camera_width: int,
    condition_frame_indexes_vision: list[int] | None,
    device: str | torch.device,
    optimize_raw_pixel_memory: bool,
    mode_name: str,
    condition_view_indexes_vision: list[int] | None = None,
) -> JointCameraItems:
    """``_build_joint_camera_items`` (:2943): pad and pack the vision stream the joint batches all share.

    Every joint recipe packs ``video`` as ``[control, target]`` camera-major, the same way WSM transfer packs views; only
    the second and third streams differ. ``mode_name`` only names the mode in errors. ``condition_view_indexes_vision``
    lists cameras given whole (RGB-to-sensor: every view, with ``camera_conditions`` the real clips and no condition
    frame indexes), as training's ``rgb_to_sensor_probability`` sample carries them.
    """
    camera_controls = [camera_control] if isinstance(camera_control, torch.Tensor) else list(camera_control)
    if not camera_controls:
        raise ValueError(f"joint {mode_name} transfer requires at least one camera control")
    padded_controls: list[torch.Tensor] = []
    for clip in camera_controls:
        if clip.ndim != 4 or int(clip.shape[0]) != 3:
            raise ValueError(f"Expected camera control [3,T,H,W], got {tuple(clip.shape)}")
        padded_controls.append(
            pad_multiview_view_video(clip, num_frames=num_camera_frames, height=camera_height, width=camera_width)
        )

    sample_n_views = len(padded_controls)
    condition_frame_indexes_vision = list(condition_frame_indexes_vision or [])
    condition_view_indexes_vision = list(condition_view_indexes_vision or [])
    if camera_conditions is None:
        if condition_frame_indexes_vision or condition_view_indexes_vision:
            raise ValueError("Camera condition indexes require one camera condition per view")
        target_views = [
            pad_multiview_view_video(None, num_frames=num_camera_frames, height=camera_height, width=camera_width)
            for _ in range(sample_n_views)
        ]  # list[[3,F,H,W]]
    else:
        if len(camera_conditions) != sample_n_views:
            raise ValueError(f"Expected {sample_n_views} joint camera condition tensors, got {len(camera_conditions)}.")
        if not condition_frame_indexes_vision and not condition_view_indexes_vision:
            raise ValueError(
                "Joint camera conditions require non-empty condition frame indexes (or every camera given whole)"
            )
        if condition_view_indexes_vision and sorted(condition_view_indexes_vision) != list(range(sample_n_views)):
            raise ValueError(
                f"Joint camera view conditioning gives every camera (RGB-to-sensor), got {condition_view_indexes_vision}"
            )
        target_views = [
            pad_multiview_view_video(frames, num_frames=num_camera_frames, height=camera_height, width=camera_width)
            for frames in camera_conditions
        ]  # list[[3,F,H,W]]

    raw_pixel_device = "cpu" if optimize_raw_pixel_memory else device
    return JointCameraItems(
        items=[
            build_camera_major_video(padded_controls, device=raw_pixel_device),
            build_camera_major_video(target_views, device=raw_pixel_device),
        ],
        sample_n_views=sample_n_views,
        size=torch.tensor(
            [[camera_height, camera_width, camera_height, camera_width]], dtype=torch.float32, device=device
        ),
        condition_frame_indexes_vision=condition_frame_indexes_vision,
        condition_view_indexes_vision=condition_view_indexes_vision,
    )


def _joint_sensor_frame_indices(frame_ids: torch.Tensor, expected: int, *, name: str, unit: str) -> torch.Tensor:
    """Flatten per-scan source IDs to ``[T]`` int64 and check they cover the stream (:3022)."""
    ids = frame_ids.reshape(-1).to(dtype=torch.int64)
    if int(ids.numel()) != expected:
        raise ValueError(f"{name} has {int(ids.numel())} entries but the batch carries {expected} {unit}")
    return ids


# --- the prompt (transfer.py:3444-3466 and the two radar twins) ---------------------------------------------------------------


def joint_prompt(
    sample: OmniSampleArgs,
    pipeline: Any,
    camera: JointCameraSide,
    *,
    control_emphasis: str,
    device: Any = "cuda",
) -> tuple[str | list[str], str | None]:
    """The formatted prompt (per-view list when the checkpoint tokenizes one caption per camera) and the formatted
    negative of a joint sample, with the mode's control-emphasis sentence when the request asks for it."""
    prompt_sample = camera.sample.model_copy(
        update={"num_frames": camera.output_camera_frames, "fps": int(round(camera.camera_fps))}
    )
    prompt_data = get_prompt_sample_data(
        prompt_sample,
        pipeline,
        h=camera.camera_height,
        w=camera.camera_width,
        device=device,
        view_prompts=camera.view_prompts,
    )
    key = pipeline.input_caption_key
    prompt = prompt_data[key][0]
    negative_prompt = prompt_data.get("neg_" + key, [None])[0]
    if camera.sample.emphasize_control_in_prompt:
        if isinstance(prompt, list):
            prompt = [caption.rstrip() + control_emphasis for caption in prompt]
        else:
            prompt = prompt.rstrip() + control_emphasis
    if isinstance(prompt, list):
        prompt = with_camera_pose_info(camera.sample, prompt, available=camera.camera_geometry is not None)
    else:
        prompt = with_camera_pose_info(camera.sample, [prompt], available=camera.camera_geometry is not None)[0]
    del sample  # the caller's original; the camera side carries the caption-rewritten copy
    return prompt, negative_prompt


# --- the LiDAR control and prefix (transfer.py:469-637) -------------------------------------------------------------------------


def joint_lidar_range_projection(pipeline: Any) -> LidarRangeProjectionConfig:
    """``_lidar_range_projection`` (:488): the physical range-view contract from the active LiDAR tokenizer; the published
    config's own record when the codec is not bound (``lidar_ar_requests.lidar_range_projection``)."""
    tokenizer = getattr(pipeline, "tokenizer_lidar_gen", None) or getattr(pipeline, "tokenizer_vision_gen", None)
    projection = getattr(tokenizer, "range_projection", None)
    if isinstance(projection, LidarRangeProjectionConfig):
        return projection
    config = getattr(pipeline, "config", None)
    if _read(config, "lidar_tokenizer") is not None:
        return lidar_ar_requests.lidar_range_projection(config)
    raise TypeError(
        "LiDAR inference requires a tokenizer with an explicit "
        f"LidarRangeProjectionConfig, got {type(tokenizer).__name__}"
    )


def joint_lidar_temporal_compression_factor(pipeline: Any) -> int:
    """``_lidar_temporal_compression_factor`` (:524): the LiDAR VAE's temporal compression, which sets the sweep chunk."""
    tokenizer = getattr(pipeline, "tokenizer_lidar_gen", None)
    if tokenizer is None:
        raise ValueError(
            "LiDAR transfer inference needs a LiDAR tokenizer: set lidar_tokenizer and lidar_state_ch on the model config."
        )
    return int(tokenizer.temporal_compression_factor)


def load_joint_lidar_control(
    pipeline: Any,
    transfer: Any,
    *,
    max_frames: int | None,
    min_source_frame_id: int = 0,
    max_source_frame_id: int | None = None,
) -> tuple[str, torch.Tensor, torch.Tensor | None]:
    """``_load_lidar_control`` (:540): resolve, read and conform the LiDAR control to the tokenizer's model width."""
    if transfer.control_path is None:
        raise ValueError("lidar transfer requires lidar.control_path")
    control_path = lidar_ar_requests._as_lidar_control_uri(transfer.control_path)
    projection = joint_lidar_range_projection(pipeline)
    clip, frame_ids = lidar_ar_requests.load_lidar_transfer_control(
        control_path,
        max_frames=max_frames,
        range_projection=projection,
        min_source_frame_id=min_source_frame_id,
        max_source_frame_id=max_source_frame_id,
    )
    clip = lidar_ar_requests.conform_lidar_control_width(clip, range_projection=projection, control_path=control_path)
    return control_path, clip, frame_ids


def load_lidar_condition(
    condition_path: str | Path,
    *,
    count: int,
    range_projection: LidarRangeProjectionConfig,
    control_frame_ids: torch.Tensor | None,
) -> torch.Tensor:
    """``load_lidar_condition`` (:586): measured prefix sweeps, preserving intensity and checking control alignment.

    A tensor clip has no source IDs and can only be paired with a control that also has no IDs.
    """
    if count < 1:
        raise ValueError("LiDAR condition count must be positive")
    path = lidar_ar_requests._as_lidar_control_uri(condition_path)
    suffix = lidar_ar_requests._lidar_control_suffix(path)
    if suffix == ".tar":
        if control_frame_ids is None:
            selected_ids = list_rangemap_sweep_ids(path)[:count]
        else:
            selected_ids = control_frame_ids[:count].tolist()
        if len(selected_ids) != count:
            raise ValueError(f"LiDAR condition {path} needs {count} sweeps, got {len(selected_ids)}")
        clip, frame_ids = load_prepared_lidar_video_3ch(
            path,
            min_source_frame_id=selected_ids[0],
            max_source_frame_id=selected_ids[-1],
            prepend_first_frame=False,
            range_projection=range_projection,
            with_intensity=True,
        )  # clip: [3,T_prefix,H,W]
        if list(frame_ids) != selected_ids:
            raise ValueError(f"LiDAR condition source IDs {frame_ids} do not match control prefix {selected_ids}")
    elif suffix in _LIDAR_TENSOR_SUFFIXES:
        # A tensor clip records no source IDs, so nothing ties it to the window the control covers. Where the control
        # does carry IDs the mismatch is unprovable rather than absent.
        if control_frame_ids is not None:
            raise ValueError(
                f"LiDAR condition {path} is a tensor clip, which records no source frame IDs, but the "
                "control was read from a .tar that does. Supply the condition as a .tar so its sweeps "
                "can be matched to the control prefix."
            )
        clip, _ = lidar_ar_requests.load_lidar_transfer_control(
            path, max_frames=count, range_projection=range_projection
        )  # [3,T_prefix,H,W]
    else:
        raise ValueError("lidar.condition_path must be a metric 3-channel .pt clip or a MADS lidar_rangemap .tar")
    if clip.shape[0] != 3 or clip.shape[1] != count:
        raise ValueError(f"LiDAR condition must contain [3,{count},H,W], got {tuple(clip.shape)}")
    return clip  # [3,T_prefix,H,W]; callers conform/undo model width as needed


def load_joint_lidar_condition(
    pipeline: Any, lidar: Any, *, num_lidar_sweeps: int, control_frame_ids: torch.Tensor | None
) -> torch.Tensor | None:  # [3,T_prefix,H,W]
    """``_load_joint_lidar_condition`` (:557): measured target sweeps with training's metric projection."""
    if lidar.condition_path is None:
        return None
    count = lidar.num_conditional_sweeps
    if not 0 < count < num_lidar_sweeps:
        raise ValueError("lidar.num_conditional_sweeps must leave at least one sweep to generate")
    # The zero-filled future must not change the measured prefix latents relative to encoding a full measured training
    # clip. This requires causal temporal attention (including the 3D bottleneck), independently of the compression.
    tokenizer = getattr(pipeline, "tokenizer_lidar_gen", None)
    if tokenizer is None or not getattr(tokenizer, "is_causal", False):
        raise ValueError("Joint LiDAR prefix conditioning requires a temporally causal LiDAR tokenizer")
    if joint_lidar_temporal_compression_factor(pipeline) != 1:
        raise ValueError("Joint LiDAR prefix conditioning requires temporal compression factor 1")
    projection = joint_lidar_range_projection(pipeline)
    clip = load_lidar_condition(
        lidar.condition_path, count=count, range_projection=projection, control_frame_ids=control_frame_ids
    )
    return lidar_ar_requests.conform_lidar_control_width(
        clip, range_projection=projection, control_path=lidar_ar_requests._as_lidar_control_uri(lidar.condition_path)
    )  # [3,T_prefix,H,W_model]


# --- the radar control (transfer.py:717-830) ------------------------------------------------------------------------------------


def coerce_radar_clip(tensor: torch.Tensor) -> torch.Tensor:
    """Accept ``[6,T,H,W]`` or batched ``[1,6,T,H,W]`` radar grids (:717)."""
    if tensor.ndim == 5:
        if tensor.shape[0] != 1:
            raise ValueError(f"Expected one radar clip, got shape {tuple(tensor.shape)}")
        tensor = tensor[0]
    if tensor.ndim != 4:
        raise ValueError(f"Expected radar clip [6,T,H,W], got {tuple(tensor.shape)}")
    if tensor.shape[0] != RADAR_NUM_CHANNELS:
        raise ValueError(f"Expected a {RADAR_NUM_CHANNELS}-channel radar clip, got {tuple(tensor.shape)}")
    return tensor.float()


def load_radar_transfer_control(
    control_path: str | Path, *, num_camera_frames: int, first_camera_frame_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``load_radar_transfer_control`` (:730): the HD-map BEV control for one camera window on the native polar grid.

    Accepts a MADS ``radar_bev`` ``.tar`` (read at ``modality="map"``, the same rasterization training conditions on) or a
    prepared ``.pt`` holding a ``[6,T,1024,1024]`` clip. The scan count is whatever the archive placed inside the window:
    the ARS 620 cycles at 20 Hz against a 30 fps camera, so its camera ids advance by 1 or 2 alternately and no fixed
    stride reproduces them. Returns the clip ``[6,T,H,W]``, each scan's camera-clock id ``[T]`` and the per-scan Doppler
    folding velocity ``[T]`` when the archive has one.
    """
    if num_camera_frames < 1:
        raise ValueError(f"num_camera_frames must be positive, got {num_camera_frames}")
    path_str = control_path if isinstance(control_path, str) else str(control_path)
    suffix = Path(path_str.rsplit("/", 1)[-1]).suffix.lower()
    last_camera_frame_id = first_camera_frame_id + num_camera_frames - 1

    if suffix in _RADAR_TENSOR_SUFFIXES:
        if is_remote_uri(path_str):
            raise ValueError(
                f"Remote radar tensor controls are unsupported ({path_str}). "
                "Download the .pt locally or use a MADS radar_bev .tar URI."
            )
        tensor = torch.load(path_str, map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Radar control {path_str} must contain a tensor, got {type(tensor).__name__}")
        clip = coerce_radar_clip(tensor)
        # A bare tensor carries no camera-clock ids, so spread its scans evenly across the window: the true cadence only
        # on average, enough to place the clip in time. A .tar carries the real ids and is preferred when timing matters.
        frame_ids = (
            torch.linspace(first_camera_frame_id, last_camera_frame_id, clip.shape[1]).round().to(dtype=torch.int64)
        )
        log.warning(
            f"Radar control {path_str} is a bare tensor with no camera_frame_id; "
            f"approximating {clip.shape[1]} scan ids evenly over camera frames "
            f"[{first_camera_frame_id}, {last_camera_frame_id}]."
        )
        return clip, frame_ids, None

    if suffix != ".tar":
        raise ValueError(f"Unsupported radar control {path_str}. Use a MADS radar_bev .tar or a prepared .pt clip.")

    from cosmos_framework.data.tokenizer.radar.preprocessing import (
        load_radar_bev_bytes,
        load_radar_video_for_camera_window,
    )
    from cosmos_framework.runtime.io.tokenizer.radar_paths import s3_backend_args

    tar_bytes = load_radar_bev_bytes(path_str, backend_args=s3_backend_args())
    clip, camera_frame_ids, ambiguity = load_radar_video_for_camera_window(
        tar_bytes, modality="map", min_camera_frame_id=first_camera_frame_id, max_camera_frame_id=last_camera_frame_id
    )
    return clip, torch.tensor(camera_frame_ids, dtype=torch.int64), ambiguity


def load_joint_radar_control(
    pipeline: Any, transfer: Any, *, num_camera_frames: int, first_camera_frame_id: int = 0
) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``_load_radar_control`` (:791): resolve and load the radar control, failing early if the VAE is absent."""
    if transfer.control_path is None:
        raise ValueError("radar transfer requires radar.control_path")
    if getattr(pipeline, "tokenizer_radar_gen", None) is None:
        raise ValueError(
            "Joint camera+radar inference needs a radar tokenizer: set radar_tokenizer and "
            "radar_state_ch on the model config."
        )
    control_path = transfer.control_path if isinstance(transfer.control_path, str) else str(transfer.control_path)
    clip, frame_ids, ambiguity = load_radar_transfer_control(
        control_path, num_camera_frames=num_camera_frames, first_camera_frame_id=first_camera_frame_id
    )
    if front_radar_upside_down(transfer):
        # Training rolls an upside-down front mount upright before encoding (RadarDecodePlan.decode); so does inference.
        from cosmos_framework.data.tokenizer.radar.mount import undo_upside_down_mount

        clip = undo_upside_down_mount(clip)
    return control_path, clip, frame_ids, ambiguity


def radar_ambiguity_rows(
    radar_doppler_ambiguity: torch.Tensor | None, num_radar_scans: int, device: str | torch.device
) -> list[torch.Tensor] | None:
    """``_radar_ambiguity_rows`` (:3608): the per-scan Doppler ambiguity ``[T]`` (m/s) as one row per radar item
    ``[ctrl, target]``; ``None`` keeps the batch exactly as before for tokenizers that do not use it."""
    if radar_doppler_ambiguity is None:
        return None
    row = torch.as_tensor(radar_doppler_ambiguity, dtype=torch.float32).reshape(-1)  # [T]
    if int(row.shape[0]) != num_radar_scans:
        raise ValueError(
            f"radar_doppler_ambiguity has {int(row.shape[0])} values but the radar control has {num_radar_scans} scans"
        )
    row = row.to(device=device)
    return [row, row.clone()]


SOURCE_CAMERA_FPS = 30.0
# The top LiDAR sweeps at 10 Hz on the 30 fps source clock: one sweep every 3 source frames.
SOURCE_FRAMES_PER_LIDAR_SWEEP = 3


def window_kept_frames(sample: Any) -> int:
    """The camera frames a source-clock request keeps, as ``prepare_joint_camera_side`` resolves them.

    With captions from data it is the caption chunk length (``num_video_frames_per_chunk``, required), else ``num_frames``;
    either is capped by ``max_frames``. Request building refuses a source-clock length off the tokenizer grid, so the
    vision build's grid rounding leaves it unchanged.
    """
    if getattr(sample.multiview, "load_caption_from_data", False):
        if not sample.num_video_frames_per_chunk:
            raise ValueError("A source-clock joint request with captions from data needs an explicit num_frames")
        kept = int(sample.num_video_frames_per_chunk)
    else:
        if not sample.num_frames:
            raise ValueError("A source-clock joint request needs num_frames")
        kept = int(sample.num_frames)
    if getattr(sample, "max_frames", None):
        kept = min(kept, int(sample.max_frames))
    return kept


def _window_caption_chunks(sample: Any) -> list[Any] | None:
    """A source-clock request's caption: the chunk whose source frames cover the kept window (None for other requests).

    The window is ``[start, start + stride * (num_frames - 1)]``; ``num_frames`` (kept frames) is required, since a caption
    span counts source frames, not kept frames at the window's stride. A caption file whose first chunk starts after frame 0
    is read as it is: the window is compared with the chunks' own source frames (no caption exists before the first chunk,
    so only a window reaching there is refused).
    """
    window = joint_source_window(sample)
    multiview = sample.multiview
    if window is None or not multiview.load_caption_from_data:
        return None
    from cosmos_framework.datasets.generator.multiview.caption_chunks import (
        load_multiview_caption_chunks_per_view,
    )

    start, stride = window
    kept = window_kept_frames(sample)
    last = start + stride * (kept - 1)
    chunks = load_multiview_caption_chunks_per_view(
        multiview.views,
        first_only=False,
        generated_frame_count=None,
        first_chunk_may_start_late=True,
        caption_style=multiview.caption_style,
        first_caption_paragraph_only=multiview.first_caption_paragraph_only,
    )
    for chunk in chunks:
        ranges = list((chunk.frame_ranges_by_camera or {}).values()) or [(chunk.frame_start, chunk.frame_end)]
        if all(begin <= start and last < end for begin, end in ranges):
            return [chunk]
    raise ValueError(f"no caption chunk covers source frames {start}..{last} for every camera")


def rangemap_clip_key(path: str) -> str | None:
    """The MADS clip key of a local rangemap ``.tar`` (its members are ``<clip key>.<sweep id>.lidar_*.npz``), else None."""
    if Path(path).suffix.lower() != ".tar" or not Path(path).is_file():
        return None
    import tarfile

    with tarfile.open(path) as tar:
        keys = {Path(name).name.split(".", 1)[0] for name in tar.getnames() if ".lidar_" in name}
    return keys.pop() if len(keys) == 1 else None


def check_joint_clip_identity(lidar_path: Any, radar: Any, *, field: str = "lidar.control_path") -> None:
    """On a source-clock request a LiDAR rangemap (the generated LiDAR's control or the timing-only sweep grid) and the
    front radar archive must be the same MADS clip: their sweep / scan ids are clip-relative, so archives of two drives
    would otherwise pair silently."""
    lidar_key = rangemap_clip_key(str(lidar_path))
    if lidar_key is None or Path(str(radar.control_path)).suffix.lower() != ".tar":
        return
    from cosmos_framework.data.tokenizer.radar.preprocessing import (
        load_radar_bev_bytes,
        load_radar_bev_manifest,
    )
    from cosmos_framework.runtime.io.tokenizer.radar_paths import s3_backend_args

    radar_key = load_radar_bev_manifest(
        load_radar_bev_bytes(str(radar.control_path), backend_args=s3_backend_args())
    ).get("clip_key")
    if radar_key is not None and radar_key != lidar_key:
        raise ValueError(f"{field} holds clip {lidar_key}, radar.control_path {radar_key}")


def _window_video_frames(sample: Any) -> int | None:
    """The fewest frames among the camera files a source-clock window reads (every view's control video, and its real
    video when the cameras are given), from each file's metadata; None when no file is a readable-on-disk video."""
    multiview = sample.multiview
    paths = []
    for view in getattr(multiview, "views", None) or []:
        paths.append(view.control_path)
        if getattr(multiview, "camera_given", False):
            paths.append(view.vision_path)
    counts = []
    for path in paths:
        if path is None or Path(str(path)).suffix.lower() not in VIDEO_EXTENSIONS or not Path(str(path)).is_file():
            continue
        try:
            from torchcodec.decoders import VideoDecoder

            count = VideoDecoder(str(path)).metadata.num_frames
        except Exception as error:  # noqa: BLE001 - any probe failure leaves the file's length unknown
            raise ValueError(f"{path}: cannot read its frame count to place the source window ({error})") from error
        if count:
            counts.append(int(count))
    return min(counts) if counts else None


def _check_source_clock_video(path: Path, frame_ids: Sequence[int] = ()) -> None:
    """Refuse a camera video of a source-clock request whose frames are not on the 30 fps source clock (its frame
    indices would not be source frames). Besides the average rate, the presentation time of every kept frame
    (``frame_ids``, indices into the file) must sit within half a frame of ``index / 30`` s from the stream start, so a
    variable-frame-rate file that only averages 30 fps is refused too. Images pass; a video whose metadata or timestamps
    cannot be read is refused, since its clock cannot be established."""
    if Path(path).suffix.lower() not in VIDEO_EXTENSIONS or not Path(path).is_file():
        return
    try:
        from torchcodec.decoders import VideoDecoder

        decoder = VideoDecoder(str(path), seek_mode="exact")
        metadata = decoder.metadata
        fps = metadata.average_fps
        num_frames = int(metadata.num_frames or 0)
        indices = [int(i) for i in frame_ids if 0 <= int(i) < num_frames]
        pts = [float(t) for t in decoder.get_frames_at(indices).pts_seconds] if indices else []
        begin = float(metadata.begin_stream_seconds or 0.0)
    except Exception as error:  # noqa: BLE001 - any probe failure leaves the clock unknown
        raise ValueError(f"{path}: cannot read its frame clock to place it on the source clock ({error})") from error
    if not fps or abs(float(fps) - SOURCE_CAMERA_FPS) > 0.5:
        raise ValueError(
            f"{path} runs at {float(fps or 0):.2f} fps; a source-clock request reads camera files on the "
            f"{SOURCE_CAMERA_FPS:g} fps source clock"
        )
    tolerance = 0.5 / SOURCE_CAMERA_FPS
    for index, seconds in zip(indices, pts, strict=True):
        if abs(seconds - begin - index / SOURCE_CAMERA_FPS) > tolerance:
            raise ValueError(
                f"{path}: frame {index} plays at {seconds - begin:.4f} s, not on the {SOURCE_CAMERA_FPS:g} fps source "
                f"clock ({index / SOURCE_CAMERA_FPS:.4f} s); give a constant-rate 30 fps file"
            )


def joint_source_window(sample: Any) -> tuple[int, int] | None:
    """``(start, stride)`` of a joint request's window on the 30 fps source clock, or None for the legacy read.

    Camera-given and surround requests, and any request with ``multiview.source_frame_start``, read every sensor on that
    clock: from ``source_frame_start``, the cameras every ``30 / fps`` frames (training's window and frame stride), the
    LiDAR sweeps and radar scans inside the kept source frames. Every other joint request keeps the legacy read (None):
    the first frames of each file.
    """
    multiview = sample.multiview
    explicit_start = getattr(multiview, "source_frame_start", None)
    radar = getattr(sample, "radar", None)
    surround = getattr(radar, "surround", None) if radar is not None else None
    # An explicit start (even 0) asks for the source clock; an omitted one keeps the legacy read.
    if explicit_start is None and not getattr(multiview, "camera_given", False) and surround is None:
        return None
    ratio = SOURCE_CAMERA_FPS / float(sample.fps)
    stride = int(round(ratio))
    if stride < 1 or abs(ratio - stride) > 1e-6:
        raise ValueError(f"fps {sample.fps} is not a divisor of the {SOURCE_CAMERA_FPS:g} fps source clock")
    clip_frames = _check_source_clock_radar(radar)
    start = int(explicit_start) if explicit_start is not None else training_window_start(sample)
    if clip_frames is not None and explicit_start is not None:
        # A named window must lie inside the clip the front archive declares, as unnamed placement requires: the scan
        # reader would otherwise return the scans that exist and leave the window's tail without radar.
        last = start + stride * (window_kept_frames(sample) - 1)
        if last > clip_frames - 1:
            raise ValueError(
                f"the window ends at source frame {last}, past the {clip_frames}-frame clip of radar.control_path; "
                "move multiview.source_frame_start earlier or keep fewer frames"
            )
    return start, stride


def _check_source_clock_radar(radar: Any) -> int | None:
    """The front radar archive anchors every source-clock window (its scan ids are compared with camera source frames),
    so its ``camera_frame_id`` clock must be the 30 fps source clock; an archive written on another clock is refused.
    Returns the clip length (source frames) the archive declares, when it declares one."""
    if radar is None or Path(str(radar.control_path or "")).suffix.lower() != ".tar":
        return None
    from cosmos_framework.data.tokenizer.radar.preprocessing import (
        load_radar_bev_bytes,
        load_radar_bev_manifest,
    )
    from cosmos_framework.runtime.io.tokenizer.radar_paths import s3_backend_args

    manifest = load_radar_bev_manifest(load_radar_bev_bytes(str(radar.control_path), backend_args=s3_backend_args()))
    framerate = manifest.get("framerate")
    if framerate is None or abs(float(framerate) - SOURCE_CAMERA_FPS) > 0.5:
        raise ValueError(
            f"radar.control_path's scan ids run on a {framerate} fps camera clock; a source-clock request needs the "
            f"{SOURCE_CAMERA_FPS:g} fps source clock"
        )
    return int(manifest["num_frames"]) if manifest.get("num_frames") else None


def _caption_covered_openings(sample: Any, span: int) -> Callable[[int], bool] | None:
    """For a request reading captions from data: whether a window ``[f, f + span]`` sits inside one caption chunk of every
    camera (None when captions are not read from data)."""
    multiview = sample.multiview
    if not getattr(multiview, "load_caption_from_data", False):
        return None
    from cosmos_framework.datasets.generator.multiview.caption_chunks import (
        load_multiview_caption_chunks_per_view,
    )

    chunks = load_multiview_caption_chunks_per_view(
        multiview.views,
        first_only=False,
        generated_frame_count=None,
        first_chunk_may_start_late=True,
        caption_style=multiview.caption_style,
        first_caption_paragraph_only=multiview.first_caption_paragraph_only,
    )

    def covered(start: int) -> bool:
        for chunk in chunks:
            ranges = list((chunk.frame_ranges_by_camera or {}).values()) or [(chunk.frame_start, chunk.frame_end)]
            if all(begin <= start and start + span < end for begin, end in ranges):
                return True
        return False

    return covered


def training_window_start(sample: Any) -> int:
    """The window opening Auto V2 training picks when the request names none (``_rgb_anchored_radar_start``).

    Candidates are the LiDAR sweep frames (from ``lidar.control_path``, or ``multiview.window_sweep_path`` when LiDAR is not
    generated; camera and LiDAR item 0 are the same instant) whose kept window fits inside the clip, every camera and
    control file and the captions; each is ranked as training ranks them: first front-radar scan trailing it by at most one radar period on the
    30 fps clock (``30 // 20`` = 1 frame for the ARS 620), then the smallest lag, then the earliest frame. The front
    archive's scans rank the openings even when the request leaves the front out, as training aligns on the front before
    it selects a radar subset. Without a sweep grid the candidates are every source frame; without front scans, the first.
    A front + corner request (:func:`measured_front_scan_times`) times its scans by their measured positions, so it
    skips the lag rule: the window opens on the earliest fitting sweep whose kept window (opening through its last
    source frame, camera stride included) holds a front scan.
    """
    lidar = getattr(sample, "lidar", None)
    radar = getattr(sample, "radar", None)
    sweep_ids: list[int] | None = None
    # The sweep grid comes from the generated LiDAR's control, else from a timing-only rangemap (camera + radar requests).
    sweep_source, sweep_field = (lidar.control_path if lidar is not None else None), "lidar.control_path"
    if Path(str(sweep_source or "")).suffix.lower() != ".tar":
        sweep_source, sweep_field = getattr(sample.multiview, "window_sweep_path", None), "multiview.window_sweep_path"
    if Path(str(sweep_source or "")).suffix.lower() == ".tar":
        sweep_ids = list_rangemap_sweep_ids(lidar_ar_requests._as_lidar_control_uri(sweep_source))
        if radar is not None:
            check_joint_clip_identity(sweep_source, radar, field=sweep_field)
    scan_ids: list[int] | None = None
    clip_frames: int | None = None
    if radar is not None and Path(str(radar.control_path or "")).suffix.lower() == ".tar":
        from cosmos_framework.data.tokenizer.radar.preprocessing import (
            list_scans,
            load_radar_bev_bytes,
            load_radar_bev_manifest,
        )
        from cosmos_framework.runtime.io.tokenizer.radar_paths import s3_backend_args

        manifest = load_radar_bev_manifest(
            load_radar_bev_bytes(str(radar.control_path), backend_args=s3_backend_args())
        )
        scan_ids = sorted(
            int(scan["camera_frame_id"]) for scan in list_scans(manifest) if scan.get("camera_frame_id") is not None
        )
        clip_frames = int(manifest["num_frames"]) if manifest.get("num_frames") else None
    ratio = SOURCE_CAMERA_FPS / float(sample.fps)
    if not sweep_ids:
        # Training aligns camera, LiDAR and front radar on a sweep frame before it picks the sensors to keep: without the
        # clip's sweep grid the opening is not the one training would draw.
        raise ValueError(
            "an unnamed source window opens on a LiDAR sweep frame as in training; give lidar.control_path or "
            "multiview.window_sweep_path (a rangemap .tar), or set multiview.source_frame_start"
        )
    kept = window_kept_frames(sample)
    span = int(round(ratio)) * (kept - 1)
    covered = _caption_covered_openings(sample, span)
    # Training ranks openings inside every camera's and control's common coverage, so a short file narrows the candidates.
    video_frames = _window_video_frames(sample)
    # A generated LiDAR needs exactly the sweeps of the grid from the opening through the last kept frame (what generation
    # checks): an opening whose window misses a grid sweep or holds an extra, off-grid one is not a candidate; a
    # timing-only sweep grid places the window only.
    lidar_generated = sweep_field == "lidar.control_path"

    def sweeps_are_the_grid(opening: int) -> bool:
        grid = list(range(opening, opening + span + 1, SOURCE_FRAMES_PER_LIDAR_SWEEP))
        return [g for g in sorted_sweep_ids if opening <= g <= opening + span] == grid

    sorted_sweep_ids = sorted(set(sweep_ids))
    fitting = [
        f
        for f in sweep_ids
        if (clip_frames is None or f + span <= clip_frames - 1)
        and (video_frames is None or f + span <= video_frames - 1)
        and (covered is None or covered(f))
        and (not lidar_generated or sweeps_are_the_grid(f))
    ]
    if not fitting:
        raise ValueError(
            "no LiDAR sweep frame opens a window that fits inside the clip, its camera files, its captions and (for a "
            "generated LiDAR) exactly its sweep grid"
        )
    if not scan_ids:
        return int(fitting[0])
    measured_times = measured_front_scan_times(sample)
    best: tuple[int, int] | None = None  # (lag, frame)
    for frame_id in sorted(fitting) if measured_times else fitting:
        first_scan = next((scan for scan in scan_ids if scan >= frame_id), None)
        if first_scan is None:
            continue
        if measured_times:
            # Each scan carries its own time, so the window opens on the camera / LiDAR clock (the earliest fitting
            # sweep whose kept window holds a front scan), with no one-frame lag limit. A first scan past the window's
            # last source frame leaves the window without a front scan: try the next fitting opening.
            if first_scan > frame_id + span:
                continue
            return int(frame_id)
        lag = first_scan - frame_id
        if lag <= MAX_FRONT_RADAR_OPENING_LAG and (best is None or (lag, frame_id) < best):
            best = (lag, frame_id)
    if best is None:
        raise ValueError(
            "no fitting LiDAR sweep frame opens a window that holds a front radar scan; set multiview.source_frame_start"
            if measured_times
            else "no LiDAR sweep frame has a front radar scan within one source frame; set multiview.source_frame_start"
        )
    return int(best[1])


# Auto V2 training lets the front radar's first scan trail the window opening by at most one source frame (the ARS 620
# cycles at 20 Hz on the 30 fps clock: 30 // 20 = 1); the packer places that scan at camera time zero.
MAX_FRONT_RADAR_OPENING_LAG = 1
FRONT_RADAR_NAME = "radar_front_center"


def generated_radar_sensors(radar: Any) -> list[str]:
    """The radars a request generates, in packing order: ``radar.sensors``, else the front (+ the four Hella corners with
    ``radar.surround``)."""
    from cosmos_framework.datasets.generator.multiview.surround_radar import (
        DEFAULT_SURROUND_SENSORS,
        FRONT_SENSOR_NAME,
    )

    names = getattr(radar, "sensors", None)
    if names:
        return list(names)
    return [FRONT_SENSOR_NAME, *(DEFAULT_SURROUND_SENSORS if getattr(radar, "surround", None) is not None else ())]


def measured_front_scan_times(sample: Any) -> bool:
    """Whether the request generates the front and at least one corner, as Auto V2 training does by default.

    Such a request places the front's scans by their measured times (like the corners') and opens its window on the
    camera / LiDAR clock; front-only and corner-only requests keep the radar-grid placement and the one-frame
    front-lag limit.
    """
    radar = getattr(sample, "radar", None)
    if radar is None or getattr(radar, "surround", None) is None:
        return False
    names = generated_radar_sensors(radar)
    return FRONT_RADAR_NAME in names and len(names) > 1


def load_front_scan_seconds(
    control_path: str | Path, *, num_camera_frames: int, first_camera_frame_id: int
) -> torch.Tensor:
    """The front scans' measured times ``[T]`` (seconds from ``first_camera_frame_id`` on the source clock).

    The scans are those :func:`load_radar_transfer_control` reads for the same window, in the same order, timed by the
    one formula the corners and training use (``scan_seconds_from_camera_frames``).
    """
    from cosmos_framework.data.tokenizer.radar.preprocessing import (
        load_radar_bev_bytes,
        load_radar_bev_manifest,
        scan_video_frames_for_camera_window,
    )
    from cosmos_framework.datasets.generator.multiview.surround_radar import (
        scan_seconds_from_camera_frames,
    )
    from cosmos_framework.runtime.io.tokenizer.radar_paths import s3_backend_args

    manifest = load_radar_bev_manifest(load_radar_bev_bytes(str(control_path), backend_args=s3_backend_args()))
    video_frames = scan_video_frames_for_camera_window(
        manifest,
        min_camera_frame_id=first_camera_frame_id,
        max_camera_frame_id=first_camera_frame_id + num_camera_frames - 1,
    )
    return scan_seconds_from_camera_frames(video_frames, float(first_camera_frame_id))


def rig_geometry_from_rig_file(
    sample: Any, camera_keys: Sequence[str], radar_sensor_names: Sequence[str] | None
) -> dict[str, Any] | None:
    """CaPE calibration from the clip's rig (``radar.rig_path``) when the request gives no ``multiview.sensor_rig``,
    parsed as Auto V2 training parses it (``parse_sensor_rig``: mount-corrected radar poses, the selected radars' poses
    by sensor for surround, the top LiDAR when LiDAR is generated). None without a rig file (mRoPE fallback, as before)."""
    radar = getattr(sample, "radar", None)
    rig_path = getattr(radar, "rig_path", None) if radar is not None else None
    if rig_path is None:
        return None
    from cosmos_framework.datasets.generator.multiview.sensor_rig import parse_sensor_rig

    return parse_sensor_rig(
        json.loads(Path(rig_path).read_text()),
        camera_keys=list(camera_keys),
        include_lidar=getattr(sample, "lidar", None) is not None,
        include_radar=radar_sensor_names is None,
        radar_sensor_names=radar_sensor_names,
    )


def front_radar_upside_down(radar: Any) -> bool:
    """Whether the request's rig mounts the front ARS 620 upside down (False without a rig, as before)."""
    rig_path = getattr(radar, "rig_path", None)
    if rig_path is None:
        return False
    from cosmos_framework.data.tokenizer.radar.mount import is_radar_upside_down

    return bool(is_radar_upside_down(json.loads(Path(rig_path).read_text())))


def load_surround_radar_clips(
    surround: Any,
    *,
    sensors: Sequence[str],
    rig_path: Any,
    kept_camera_frame_ids: torch.Tensor,
    camera_fps: float,
    front_control_path: str | None = None,
) -> list[Any]:
    """The corner radars of a surround request (``radar.surround``) over the window's kept camera frames.

    ``kept_camera_frame_ids`` are the window's camera frames on the 30 fps source clock (evenly spaced, ``camera_fps`` x
    stride = 30). ``sensors`` are the corners, in packing order. Built with the training
    formatter's own source (``surround_radar.SurroundRadarSource``): each corner's scans and SD
    map rasterized in its own polar frame, its scan times on the camera clock, its true and model Doppler ambiguity and
    its own mount velocity. Returns ``list[SurroundSensorClip]`` in ``surround.sensors`` order.
    """
    from cosmos_framework.datasets.generator.multiview.surround_radar import (
        SurroundRadarSource,
        SurroundRasterConstants,
        raw_tar_clip_key,
        resolve_surround_sensors,
    )

    raw_tar = Path(surround.raw_path).read_bytes()
    if front_control_path is not None:
        # The corners and the front must be the same clip: the KPI dumps key every radar by the front archive's clip.
        from cosmos_framework.data.tokenizer.radar.preprocessing import (
            load_radar_bev_bytes,
            load_radar_bev_manifest,
        )
        from cosmos_framework.runtime.io.tokenizer.radar_paths import s3_backend_args

        front_key = load_radar_bev_manifest(
            load_radar_bev_bytes(front_control_path, backend_args=s3_backend_args())
        ).get("clip_key")
        if front_key is not None and raw_tar_clip_key(raw_tar) != front_key:
            raise ValueError(
                f"radar.surround.raw_path holds clip {raw_tar_clip_key(raw_tar)}, the front archive {front_key}"
            )
    payloads = {path.name: path.read_bytes() for path in sorted(Path(surround.map_dir).iterdir()) if path.is_file()}
    source = SurroundRadarSource(
        raw_tar=raw_tar,
        map_payloads=payloads,
        rig_json=json.loads(Path(rig_path).read_text()),
        clip_key=raw_tar_clip_key(raw_tar),
        sensors=resolve_surround_sensors(tuple(sensors)),
        constants=SurroundRasterConstants.load(),
        build_threads=8,
    )
    return source.build(kept_camera_frame_ids, camera_fps)


def _radar_stream(
    radar_control: torch.Tensor,  # [6,T,H,W]
    radar_ambiguity: list[torch.Tensor] | None,
    scan_ids: torch.Tensor,  # [T]
    surround_clips: list[Any] | None,
    device: str | torch.device,
    sensors: Sequence[str] | None = None,
    front_scan_seconds: torch.Tensor | None = None,  # [T]
    first_camera_frame_id: float | None = None,
) -> tuple[list[torch.Tensor], dict[str, object], dict[str, Any]]:
    """The radar items, their per-item batch rows and the plan fields of a joint batch.

    Front only: ``[map, target]`` and the front's ``A`` rows, as before. Surround: one ``[map, target]`` group per sensor
    (``surround_radar.surround_radar_items``, the training formatter's layout), every target zeros (it is generated), the
    model's ``A'`` and measured scan times per item, then the generated ``sensors`` selected in their order with their rig
    sensor ids as slots, exactly as training's ``SelectRadarSensors`` does (a selection may leave the front out).
    ``front_scan_seconds`` (with ``first_camera_frame_id``) are the front's measured scan times, as for
    ``surround_radar_items``; None keeps the front on the radar grid.
    """
    items = [radar_control.to(device=device), torch.zeros_like(radar_control).to(device=device)]
    rows: dict[str, object] = {}
    if not surround_clips:
        if radar_ambiguity is not None:
            rows["radar_doppler_ambiguity"] = radar_ambiguity
        return items, rows, {}
    from cosmos_framework.datasets.generator.multiview.surround_radar import (
        FRONT_SENSOR_NAME,
        RADAR_ITEM_SCAN_SECONDS_KEY,
        RADAR_ITEMS_PER_SENSOR,
        surround_radar_items,
    )

    if radar_ambiguity is None:
        raise ValueError("Surround radar needs the front radar's per-scan Doppler ambiguity (a radar_bev .tar control)")
    grouped = surround_radar_items(
        [items[0].cpu(), items[1].cpu()],
        radar_ambiguity[0].cpu(),
        scan_ids.cpu(),
        surround_clips,
        front_scan_seconds=front_scan_seconds,
        first_camera_frame_id=first_camera_frame_id,
    )
    stream = [
        item.float().to(device=device) if index % RADAR_ITEMS_PER_SENSOR == 0 else torch.zeros_like(item, device=device)
        for index, item in enumerate(grouped["radar"])
    ]  # [map, generated target] per sensor
    built = [FRONT_SENSOR_NAME, *(clip.name for clip in surround_clips)]
    names = list(sensors) if sensors else built
    missing = [name for name in names if name not in built]
    if missing:
        raise ValueError(f"radar sensors {missing} were not built (built: {built})")
    indices = [
        index
        for name in names
        for index in range(built.index(name) * RADAR_ITEMS_PER_SENSOR, (built.index(name) + 1) * RADAR_ITEMS_PER_SENSOR)
    ]
    stream = [stream[index] for index in indices]
    seconds = grouped[RADAR_ITEM_SCAN_SECONDS_KEY]
    rows["radar_doppler_ambiguity"] = [grouped["radar_doppler_ambiguity"][index].to(device=device) for index in indices]
    rows[RADAR_ITEM_SCAN_SECONDS_KEY] = [
        None if seconds[index] is None else seconds[index].to(device=device) for index in indices
    ]
    from cosmos_framework.data.tokenizer.radar.multi_radar import SENSORS_BY_NAME

    plan = {
        "radar_items_per_sensor": RADAR_ITEMS_PER_SENSOR,
        "radar_sensor_names": names,
        # The rig sensor id of each group (front 0, Hella corners 3..6): it picks each radar's attention view and its
        # visible cameras, as training's SelectRadarSensors sets it.
        "radar_sensor_slots": [SENSORS_BY_NAME[name].sensor_id for name in names],
    }
    return stream, rows, plan


# --- the training-shaped batches (transfer.py:3030-3105, :3628-3714, :3873-3973) -----------------------------------------------


def _common_batch(
    camera: JointCameraItems,
    *,
    camera_geometry: dict[str, Any] | None,
    dataset_name: str,
    system_prompt: str,
    num_camera_frames: int,
    camera_fps: float,
    control_weight: float,
    device: str | torch.device,
) -> dict[str, object]:
    sample_n_views = camera.sample_n_views
    return {
        "dataset_name": dataset_name,
        "camera_geometry": [camera_geometry],
        "system_prompt": system_prompt,
        "video": camera.items,
        "image_size": [camera.size, camera.size],
        "num_frames": torch.tensor([sample_n_views * num_camera_frames], device=device),
        "sample_n_views": torch.tensor([sample_n_views], dtype=torch.int64, device=device),
        "num_video_frames_per_view": torch.tensor([num_camera_frames], dtype=torch.int64, device=device),
        "enable_per_camera_vae_encoding": True,
        "num_vision_items_per_sample": [2],
        "control_weights": [[float(control_weight)]],
        "fps": torch.tensor([float(camera_fps)], device=device),
        "conditioning_fps": torch.tensor([float(camera_fps)], device=device),
    }


def _finish_batch(
    batch: dict[str, object],
    camera: JointCameraItems,
    *,
    prompt_key: str,
    prompt: str | list[str],
    negative_prompt: str | None,
    optimize_raw_pixel_memory: bool,
) -> dict[str, object]:
    batch[prompt_key] = [prompt]
    if negative_prompt:
        batch[f"neg_{prompt_key}"] = [negative_prompt]
    if optimize_raw_pixel_memory:
        batch[INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY] = [camera.items[0]]
    return batch


def _set_camera_view_ids(
    batch: dict[str, object], camera: JointCameraItems, camera_view_ids: list[int] | None, device: str | torch.device
) -> None:
    """``view_indices_selection`` ``[1,V]``: the cameras' physical rig IDs, when the checkpoint learned view embeddings."""
    if camera_view_ids is None:
        return
    if len(camera_view_ids) != camera.sample_n_views:
        raise ValueError(f"Expected {camera.sample_n_views} camera view IDs, got {len(camera_view_ids)}")
    batch["view_indices_selection"] = torch.tensor([camera_view_ids], dtype=torch.int64, device=device)  # [1,V]


def _lidar_control_and_target(
    lidar_control: torch.Tensor, lidar_condition: torch.Tensor | None, num_lidar_sweeps: int
) -> tuple[torch.Tensor, torch.Tensor, int]:  # control [C,T,H,W], target [C,T,H,W], measured prefix sweeps
    """Pad the LiDAR control and build its ``[control, target]`` pair; the target starts with the measured prefix, if any.

    Shared by the camera + LiDAR and the camera + LiDAR + radar batches so a measured prefix (a joint I2V request's
    ``lidar.condition_path``) is placed the same way in both.
    """
    lidar_control = pad_temporal_frames(lidar_control.float(), num_lidar_sweeps)  # [C,T,H,W]
    lidar_target = torch.zeros_like(lidar_control)  # [C,T,H,W]
    num_lidar_condition_sweeps = 0
    if lidar_condition is not None:
        if (
            lidar_condition.ndim != 4
            or lidar_condition.shape[0] != lidar_control.shape[0]
            or lidar_condition.shape[2:] != lidar_control.shape[2:]
            or not 0 < lidar_condition.shape[1] < num_lidar_sweeps
        ):
            raise ValueError("LiDAR condition must match control channels/grid and be a nonempty, proper prefix")
        num_lidar_condition_sweeps = lidar_condition.shape[1]
        lidar_target[:, :num_lidar_condition_sweeps] = lidar_condition.to(lidar_target)  # [C,T_prefix,H,W]
    return lidar_control, lidar_target, num_lidar_condition_sweeps


def build_joint_cam_lidar_batch(
    *,
    camera_control: torch.Tensor | list[torch.Tensor],
    camera_conditions: list[torch.Tensor] | None = None,
    camera_view_ids: list[int] | None = None,
    camera_geometry: dict[str, Any] | None = None,
    lidar_control: torch.Tensor,  # [C,T,H,W]
    lidar_condition: torch.Tensor | None = None,  # [C,T_prefix,H,W]
    lidar_frame_ids: torch.Tensor,  # [T_lidar]
    num_camera_frames: int,
    num_lidar_sweeps: int,
    camera_height: int,
    camera_width: int,
    camera_fps: float,
    prompt_key: str,
    prompt: str | list[str],
    negative_prompt: str | None,
    condition_frame_indexes_vision: list[int] | None = None,
    condition_view_indexes_vision: list[int] | None = None,
    control_weight: float = 1.0,
    device: str | torch.device = "cuda",
    optimize_raw_pixel_memory: bool = False,
) -> dict[str, object]:
    """``build_joint_cam_lidar_batch`` (:3030): ``video=[ctrl,target]``, ``lidar=[ctrl,target]`` on the camera clock.

    ``lidar_frame_ids`` is required because the packer reads it to place each sweep on the camera clock. ``camera_view_ids``
    carries the training rig IDs in camera-control order for checkpoints with learned view embeddings.
    """
    if lidar_control.ndim != 4:
        raise ValueError(f"Expected LiDAR control [C,T,H,W], got {tuple(lidar_control.shape)}")
    camera = build_joint_camera_items(
        camera_control,
        camera_conditions,
        num_camera_frames=num_camera_frames,
        camera_height=camera_height,
        camera_width=camera_width,
        condition_frame_indexes_vision=condition_frame_indexes_vision,
        device=device,
        optimize_raw_pixel_memory=optimize_raw_pixel_memory,
        mode_name="camera+LiDAR",
        condition_view_indexes_vision=condition_view_indexes_vision,
    )
    sweep_ids = _joint_sensor_frame_indices(lidar_frame_ids, num_lidar_sweeps, name="lidar_frame_ids", unit="sweeps")
    lidar_control, lidar_target, num_lidar_condition_sweeps = _lidar_control_and_target(
        lidar_control, lidar_condition, num_lidar_sweeps
    )  # [C,T,H,W] x2
    batch = _common_batch(
        camera,
        camera_geometry=camera_geometry,
        dataset_name=JOINT_CAM_LIDAR_DATASET_NAME,
        system_prompt=(
            _SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER if isinstance(prompt, list) else _SYSTEM_PROMPT_TRANSFER
        ),
        num_camera_frames=num_camera_frames,
        camera_fps=camera_fps,
        control_weight=control_weight,
        device=device,
    )
    batch["lidar"] = [lidar_control.to(device=device), lidar_target.to(device=device)]
    # The packer places each sweep in time from this. [1,T] is the per-sample shape the training collation produces.
    batch["lidar_frame_indices"] = sweep_ids.unsqueeze(0).to(device=device)
    batch["num_lidar_items_per_sample"] = [2]
    batch["sequence_plan"] = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            has_lidar=True,
            condition_frame_indexes_vision=camera.condition_frame_indexes_vision,
            condition_view_indexes_vision=camera.condition_view_indexes_vision,
            condition_frame_indexes_lidar=list(range(num_lidar_condition_sweeps)),
            vision_temporal_position_groups=[0, 0],
        )
    ]
    _set_camera_view_ids(batch, camera, camera_view_ids, device)
    return _finish_batch(
        batch,
        camera,
        prompt_key=prompt_key,
        prompt=prompt,
        negative_prompt=negative_prompt,
        optimize_raw_pixel_memory=optimize_raw_pixel_memory,
    )


def build_joint_cam_radar_batch(
    *,
    camera_control: torch.Tensor | list[torch.Tensor],
    camera_conditions: list[torch.Tensor] | None = None,
    camera_view_ids: list[int] | None = None,
    camera_geometry: dict[str, Any] | None = None,
    radar_control: torch.Tensor,  # [6,T,H,W]
    radar_frame_ids: torch.Tensor,  # [T]
    num_camera_frames: int,
    camera_height: int,
    camera_width: int,
    camera_fps: float,
    prompt_key: str,
    prompt: str | list[str],
    negative_prompt: str | None,
    condition_frame_indexes_vision: list[int] | None = None,
    condition_view_indexes_vision: list[int] | None = None,
    control_weight: float = 1.0,
    device: str | torch.device = "cuda",
    optimize_raw_pixel_memory: bool = False,
    radar_doppler_ambiguity: torch.Tensor | None = None,  # [T]
    radar_attends_captions: bool | None = None,
    surround_clips: list[Any] | None = None,
    radar_sensors: Sequence[str] | None = None,
    front_scan_seconds: torch.Tensor | None = None,  # [T_radar]
    first_camera_frame_id: float | None = None,
) -> dict[str, object]:
    """``build_joint_cam_radar_batch`` (:3628): ``video=[ctrl,target]``, ``radar=[ctrl,target]``.

    The radar target is as long as its control: the radar VAE does not compress time, so one scan is one latent frame.
    Radar has no system prompt of its own: training routes the cam+radar recipe through the multiview transfer task
    whenever it has more than one camera, and through the plain transfer task otherwise -- keyed off the view count.
    ``camera_view_ids`` are the cameras' physical rig IDs, required by a checkpoint with learned view embeddings, as for
    camera + LiDAR (training carries them on every radar sample as ``view_indices_selection``).
    ``radar_attends_captions`` is the request's radar caption rule (``radar.attends_captions``), written to the plan; None
    keeps the model's rule. ``front_scan_seconds`` ``[T]`` with ``first_camera_frame_id`` are the front's measured scan
    times for a surround request that keeps the front and a corner (:func:`measured_front_scan_times`); None keeps the
    front on the radar grid.
    """
    camera = build_joint_camera_items(
        camera_control,
        camera_conditions,
        num_camera_frames=num_camera_frames,
        camera_height=camera_height,
        camera_width=camera_width,
        condition_frame_indexes_vision=condition_frame_indexes_vision,
        device=device,
        optimize_raw_pixel_memory=optimize_raw_pixel_memory,
        mode_name="camera+radar",
        condition_view_indexes_vision=condition_view_indexes_vision,
    )
    radar_control = coerce_radar_clip(radar_control)
    num_radar_scans = int(radar_control.shape[1])
    scan_ids = _joint_sensor_frame_indices(radar_frame_ids, num_radar_scans, name="radar_frame_ids", unit="scans")
    radar_ambiguity = radar_ambiguity_rows(radar_doppler_ambiguity, num_radar_scans, device)
    batch = _common_batch(
        camera,
        camera_geometry=camera_geometry,
        dataset_name=JOINT_CAM_RADAR_DATASET_NAME,
        system_prompt=(_SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER if camera.sample_n_views > 1 else _SYSTEM_PROMPT_TRANSFER),
        num_camera_frames=num_camera_frames,
        camera_fps=camera_fps,
        control_weight=control_weight,
        device=device,
    )
    radar_items, radar_rows, radar_plan = _radar_stream(
        radar_control,
        radar_ambiguity,
        scan_ids,
        surround_clips,
        device,
        sensors=radar_sensors,
        front_scan_seconds=front_scan_seconds,
        first_camera_frame_id=first_camera_frame_id,
    )
    batch["radar"] = radar_items
    batch["radar_frame_indices"] = scan_ids.unsqueeze(0).to(device=device)
    batch["num_radar_items_per_sample"] = [len(radar_items)]
    batch.update(radar_rows)
    batch["sequence_plan"] = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            has_radar=True,
            condition_frame_indexes_vision=camera.condition_frame_indexes_vision,
            condition_view_indexes_vision=camera.condition_view_indexes_vision,
            condition_frame_indexes_radar=[],
            radar_attends_captions=radar_attends_captions,
            vision_temporal_position_groups=[0, 0],
            **radar_plan,
        )
    ]
    _set_camera_view_ids(batch, camera, camera_view_ids, device)
    return _finish_batch(
        batch,
        camera,
        prompt_key=prompt_key,
        prompt=prompt,
        negative_prompt=negative_prompt,
        optimize_raw_pixel_memory=optimize_raw_pixel_memory,
    )


def build_joint_cam_lidar_radar_batch(
    *,
    camera_control: torch.Tensor | list[torch.Tensor],
    camera_conditions: list[torch.Tensor] | None = None,
    camera_view_ids: list[int] | None = None,
    camera_geometry: dict[str, Any] | None = None,
    lidar_control: torch.Tensor,
    lidar_condition: torch.Tensor | None = None,  # [C,T_prefix,H,W]
    lidar_frame_ids: torch.Tensor,  # [T_lidar]
    radar_control: torch.Tensor,  # [6,T_radar,H,W]
    radar_frame_ids: torch.Tensor,  # [T_radar]
    num_camera_frames: int,
    num_lidar_sweeps: int,
    camera_height: int,
    camera_width: int,
    camera_fps: float,
    prompt_key: str,
    prompt: str | list[str],
    negative_prompt: str | None,
    condition_frame_indexes_vision: list[int] | None = None,
    condition_view_indexes_vision: list[int] | None = None,
    control_weight: float = 1.0,
    device: str | torch.device = "cuda",
    optimize_raw_pixel_memory: bool = False,
    radar_doppler_ambiguity: torch.Tensor | None = None,  # [T_radar]
    radar_attends_captions: bool | None = None,
    surround_clips: list[Any] | None = None,
    radar_sensors: Sequence[str] | None = None,
    front_scan_seconds: torch.Tensor | None = None,  # [T_radar]
    first_camera_frame_id: float | None = None,
) -> dict[str, object]:
    """``build_joint_cam_lidar_radar_batch`` (:3873): ``video``, ``lidar`` and ``radar`` each ``[ctrl,target]`` on the one
    source-frame clock the two ID tensors index. The tri-sensor recipe does not set training's ``joint_cam_lidar`` flag, so it
    never reaches the joint camera+LiDAR task: training routes it through the multiview transfer task on view count.
    A measured LiDAR prefix (``lidar_condition``) and the camera condition frames are placed exactly as in the camera +
    LiDAR batch; radar is always generated. ``radar_attends_captions`` is the request's radar caption rule, as in the
    camera + radar batch."""
    if lidar_control.ndim != 4:
        raise ValueError(f"Expected LiDAR control [C,T,H,W], got {tuple(lidar_control.shape)}")
    camera = build_joint_camera_items(
        camera_control,
        camera_conditions,
        num_camera_frames=num_camera_frames,
        camera_height=camera_height,
        camera_width=camera_width,
        condition_frame_indexes_vision=condition_frame_indexes_vision,
        device=device,
        optimize_raw_pixel_memory=optimize_raw_pixel_memory,
        mode_name="camera+LiDAR+radar",
        condition_view_indexes_vision=condition_view_indexes_vision,
    )
    sweep_ids = _joint_sensor_frame_indices(lidar_frame_ids, num_lidar_sweeps, name="lidar_frame_ids", unit="sweeps")
    lidar_control, lidar_target, num_lidar_condition_sweeps = _lidar_control_and_target(
        lidar_control, lidar_condition, num_lidar_sweeps
    )  # [C,T,H,W] x2
    radar_control = coerce_radar_clip(radar_control)
    num_radar_scans = int(radar_control.shape[1])
    scan_ids = _joint_sensor_frame_indices(radar_frame_ids, num_radar_scans, name="radar_frame_ids", unit="scans")
    radar_ambiguity = radar_ambiguity_rows(radar_doppler_ambiguity, num_radar_scans, device)
    batch = _common_batch(
        camera,
        camera_geometry=camera_geometry,
        dataset_name=JOINT_CAM_LIDAR_RADAR_DATASET_NAME,
        system_prompt=(_SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER if camera.sample_n_views > 1 else _SYSTEM_PROMPT_TRANSFER),
        num_camera_frames=num_camera_frames,
        camera_fps=camera_fps,
        control_weight=control_weight,
        device=device,
    )
    batch["lidar"] = [lidar_control.to(device=device), lidar_target.to(device=device)]
    radar_items, radar_rows, radar_plan = _radar_stream(
        radar_control,
        radar_ambiguity,
        scan_ids,
        surround_clips,
        device,
        sensors=radar_sensors,
        front_scan_seconds=front_scan_seconds,
        first_camera_frame_id=first_camera_frame_id,
    )
    batch["radar"] = radar_items
    # These place each sweep and scan on the camera clock, the only thing tying the three rates to one timeline.
    batch["lidar_frame_indices"] = sweep_ids.unsqueeze(0).to(device=device)
    batch["radar_frame_indices"] = scan_ids.unsqueeze(0).to(device=device)
    batch["num_lidar_items_per_sample"] = [2]
    batch["num_radar_items_per_sample"] = [len(radar_items)]
    batch.update(radar_rows)
    batch["sequence_plan"] = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            has_lidar=True,
            has_radar=True,
            condition_frame_indexes_vision=camera.condition_frame_indexes_vision,
            condition_view_indexes_vision=camera.condition_view_indexes_vision,
            condition_frame_indexes_lidar=list(range(num_lidar_condition_sweeps)),
            condition_frame_indexes_radar=[],
            radar_attends_captions=radar_attends_captions,
            vision_temporal_position_groups=[0, 0],
            **radar_plan,
        )
    ]
    _set_camera_view_ids(batch, camera, camera_view_ids, device)
    return _finish_batch(
        batch,
        camera,
        prompt_key=prompt_key,
        prompt=prompt,
        negative_prompt=negative_prompt,
        optimize_raw_pixel_memory=optimize_raw_pixel_memory,
    )


def wsm_control_weight(sample: OmniSampleArgs) -> float:
    """``wsm_weight`` of the three samplers (:3468): the WSM hint's weight, 1.0 when the hint is bare."""
    wsm = getattr(sample, "wsm", None)
    return 1.0 if wsm is None or getattr(wsm, "weight", None) is None else float(wsm.weight)

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Warmup requests that Triton sends to the pipeline before it reports ready."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from pytriton.model_config.common import ModelWarmup, WarmupInput

from ..media import encode_video_frames
from ..multiview import MULTIVIEW_LIDAR_CHANNELS, MULTIVIEW_LIDAR_GRID, MULTIVIEW_LIDAR_TENSOR, multiview_lidar_sweeps
from ..schemas import (
    MULTIVIEW_CAMERA_KEYS,
    MULTIVIEW_CONTROL_MODALITY,
    MULTIVIEW_DEFAULT_FLOW_SHIFT,
    MULTIVIEW_DEFAULT_FPS,
    MULTIVIEW_DEFAULT_GUIDANCE_SCALE,
    SUPPORTED_RESOLUTIONS,
    Cosmos3Request,
)
from ..schemas.droid import (
    DROID_MODEL_VARIANTS,
    POLICY_DROID_ACTION_CHUNK_SIZE,
    POLICY_DROID_IMAGE_HEIGHT,
    POLICY_DROID_IMAGE_WIDTH,
    apply_policy_droid_contract,
    build_policy_droid_extra_args,
)
from ..schemas.shapes import tier_and_aspect

_PROMPT = "A cat walking on a beach at sunset with a hat."
_SEED = 42
_WARMUP_RESOLUTIONS = ["256_1_1", "480_16_9", "720_16_9"]

# Three cameras plus LiDAR run the camera and LiDAR VAEs end to end with a
# short 4k+1 clip to keep warmup fast.
_MULTIVIEW_VIEWS = MULTIVIEW_CAMERA_KEYS[:3]
_MULTIVIEW_NUM_FRAMES = 17
_MULTIVIEW_RESOLUTIONS = ["480_16_9", "720_16_9"]
_MULTIVIEW_CAPTION = "A car driving down a city street on a sunny day."


def build_warmup_models(enable_warmup: bool, config) -> list[ModelWarmup]:
    """Short requests at each resolution tier, following the deployed variant's contract."""
    if not enable_warmup:
        return []
    root = Path(tempfile.mkdtemp(prefix="cosmos3_warmup_"))
    if config.core.model_variant == "multiview":
        resolutions = _MULTIVIEW_RESOLUTIONS
    elif config.core.model_variant in DROID_MODEL_VARIANTS:
        resolutions = ["480_16_9"]
    else:
        resolutions = _WARMUP_RESOLUTIONS
    entries = []
    for resolution in resolutions:
        directory = root / resolution
        directory.mkdir()
        request_file = WarmupInput(
            dtype=np.bytes_, shape=(1,), input_data_file=_write_warmup_request(str(directory), resolution, config)
        )
        entries.append(
            ModelWarmup(
                name=f"cosmos3_warmup_{config.core.model_variant}_{resolution}",
                batch_size=1,
                inputs={"request_json": request_file},
                count=1,
            )
        )
    return entries


def _write_warmup_request(directory: str, resolution: str, config) -> str:
    if config.core.model_variant == "multiview":
        payload = _multiview_request(directory, resolution)
    elif config.core.model_variant in DROID_MODEL_VARIANTS:
        payload = _droid_request(config.core.model_variant)
    else:
        payload = _generation_request(resolution, config)
    if payload["model_mode"] in {"image2video", "policy"}:
        payload["input_path"] = os.path.join(directory, "input_image.png")
        Image.new("RGB", (payload["width"], payload["height"]), color=(127, 127, 127)).save(payload["input_path"])
    path = os.path.join(directory, "request_json.npy")
    # The pipeline drops the output of every flagged request.
    encoded = json.dumps({**payload, "warmup": True}, separators=(",", ":"), allow_nan=False).encode()
    np.save(path, np.array([encoded], dtype=np.bytes_))
    return path


def _generation_request(resolution: str, config) -> dict:
    mode = {"text2image": "text2image", "image2video": "image2video", "action": "image2video"}.get(
        config.allowed_mode, "text2video"
    )
    width, height = SUPPORTED_RESOLUTIONS[resolution]
    distilled = config.default_steps is not None
    return _payload(
        model_mode=mode,
        width=width,
        height=height,
        num_frames=1 if mode == "text2image" else 5,
        num_inference_steps=config.default_steps if distilled else 5,
        guidance_scale=1.0 if distilled else 6.0,
        flow_shift=config.default_flow_shift if config.default_flow_shift is not None else 10.0,
        fps=24.0,
        action_args=None,
    )


def _multiview_request(directory: str, resolution: str) -> dict:
    from safetensors.numpy import save_file

    tier, aspect_ratio = tier_and_aspect(resolution)
    width, height = SUPPORTED_RESOLUTIONS[resolution]
    frame = np.full((height, width, 3), 127, dtype=np.uint8)
    # One flat world scenario map serves every camera.
    control_path = os.path.join(directory, "wsm_control.mp4")
    with open(control_path, "wb") as handle:
        handle.write(
            encode_video_frames(
                (frame for _ in range(_MULTIVIEW_NUM_FRAMES)),
                width=width,
                height=height,
                fps=MULTIVIEW_DEFAULT_FPS,
                crf=30,
                timeout=120,
                max_encoded_bytes=frame.nbytes * _MULTIVIEW_NUM_FRAMES,
            )
        )
    sweeps = multiview_lidar_sweeps(_MULTIVIEW_NUM_FRAMES, MULTIVIEW_DEFAULT_FPS)
    lidar_path = os.path.join(directory, "lidar_control.safetensors")
    save_file(
        {MULTIVIEW_LIDAR_TENSOR: np.zeros((len(MULTIVIEW_LIDAR_CHANNELS), sweeps, *MULTIVIEW_LIDAR_GRID), dtype=np.float32)},
        lidar_path,
    )
    return _payload(
        model_mode="text2video",
        prompt="",
        width=None,
        height=None,
        num_frames=_MULTIVIEW_NUM_FRAMES,
        num_inference_steps=5,
        guidance_scale=MULTIVIEW_DEFAULT_GUIDANCE_SCALE,
        flow_shift=MULTIVIEW_DEFAULT_FLOW_SHIFT,
        fps=MULTIVIEW_DEFAULT_FPS,
        action_args=None,
        video_args={
            "multiview": {
                "views": [
                    {"camera_key": camera, "prompt": _MULTIVIEW_CAPTION, "control_path": control_path}
                    for camera in _MULTIVIEW_VIEWS
                ],
                "num_frames": _MULTIVIEW_NUM_FRAMES,
                "resolution": tier,
                "aspect_ratio": aspect_ratio,
            },
            MULTIVIEW_CONTROL_MODALITY: {},
            "per_view_negative_prompt": "",
            "lidar": {"control_path": lidar_path, "return_output": True},
        },
    )


def _droid_request(model_variant: str) -> dict:
    request = Cosmos3Request.model_validate(
        {
            "model_mode": "policy",
            "prompt": _PROMPT,
            "input_reference": "warmup",
            "seed": _SEED,
            "action_params": {
                "domain_name": "droid_lerobot",
                "action_chunk_size": POLICY_DROID_ACTION_CHUNK_SIZE,
                "observation": {"observation/joint_position": [0.0] * 7, "observation/gripper_position": 0.0},
            },
        }
    ).root
    apply_policy_droid_contract(request, model_variant)
    return _payload(
        model_mode="policy",
        width=POLICY_DROID_IMAGE_WIDTH,
        height=POLICY_DROID_IMAGE_HEIGHT,
        num_frames=request.num_frames,
        num_inference_steps=request.num_inference_steps,
        guidance_scale=request.guidance_scale,
        flow_shift=request.flow_shift,
        fps=request.fps,
        action_args=build_policy_droid_extra_args(request),
    )


def _payload(**fields) -> dict:
    """The pipeline's internal request JSON, as produced by the API's request mapping."""
    return {
        "prompt": _PROMPT,
        "negative_prompt": None,
        "seed": _SEED,
        "request_dir": "",
        "input_path": "",
        "video_args": None,
        **fields,
    }

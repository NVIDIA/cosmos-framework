# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LR-to-HR (super-resolution) request media and raw-batch preparation.

Ported from the legacy ``packages/cosmos3/cosmos3/vision.py`` (LR media loading) and
``packages/cosmos3/cosmos3/inference.py`` (``get_sample_data``'s LR-to-HR block), a51298a600c.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from cosmos_framework.data.generator.conditioning.data_and_condition import (
    INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY,
)
from cosmos_framework.data.generator.conditioning.high_resolution_adapter import (
    fit_super_resolution_content_size,
)
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.inference.preprocessing.control_media import uint8_to_normalized_float
from cosmos_framework.inference.preprocessing.images import _IMAGE_EXTENSIONS, _VIDEO_EXTENSIONS
from cosmos_framework.inference.preprocessing.samples import _fallback_seed

if TYPE_CHECKING:
    from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs



def probe_super_resolution_source_size(path: Path) -> tuple[int, int]:
    """Return source-native SR media dimensions in width-by-height order."""
    # legacy: packages/cosmos3/cosmos3/vision.py:probe_super_resolution_source_size
    extension = path.suffix.lower()
    if extension in _IMAGE_EXTENSIONS:
        with path.open("rb") as file:
            with Image.open(file) as image:
                return image.size
    if extension not in _VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported LR media extension: {extension}")

    from cosmos_framework.data.decoders.torchcodec_video import probe_video

    # Inference installs a CUDA default-device context. Keep TorchCodec's CPU-only decoder state on CPU.
    with torch.device("cpu"):
        metadata = probe_video(path, device="cpu", include_dimensions=True)
    if metadata.width is None or metadata.height is None:
        raise ValueError(f"Unable to determine LR source dimensions: {path}")
    return metadata.width, metadata.height


def adapt_super_resolution_pixels(
    pixels: torch.Tensor,  # [C,T,H_source,W_source]
    *,
    target_width: int,
    target_height: int,
) -> torch.Tensor:  # [C,T,H_target,W_target]
    """Down-resize same-aspect-ratio SR boundary pixels."""
    # legacy: packages/cosmos3/cosmos3/vision.py:adapt_super_resolution_pixels
    if pixels.ndim != 4:
        raise ValueError(f"SR boundary adaptation requires [C,T,H,W] pixels, got {pixels.ndim} dimensions.")
    source_height, source_width = (int(pixels.shape[-2]), int(pixels.shape[-1]))
    if target_width <= 0 or target_height <= 0:
        raise ValueError(f"SR adapter target dimensions must be positive, got {target_width}x{target_height}.")
    if target_width > source_width or target_height > source_height:
        raise ValueError(
            f"SR boundary adaptation must not upscale {source_width}x{source_height} pixels to "
            f"{target_width}x{target_height}."
        )
    if source_width * target_height != target_width * source_height:
        raise ValueError(
            f"SR boundary adaptation cannot change aspect ratio from {source_width}x{source_height} to "
            f"{target_width}x{target_height}."
        )
    if (source_width, source_height) == (target_width, target_height):
        return pixels

    source_min = float(pixels.min().item())  # []
    source_max = float(pixels.max().item())  # []
    frames = pixels.permute(1, 0, 2, 3).to(torch.float32)  # [T,C,H_source,W_source]
    resized = F.interpolate(
        frames,
        size=(target_height, target_width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )  # [T,C,H_target,W_target]
    resized = resized.clamp(source_min, source_max)  # [T,C,H_target,W_target]
    return resized.permute(1, 0, 2, 3).to(dtype=pixels.dtype)  # [C,T,H_target,W_target]


def _check_adapter_source_size(source_size: tuple[int, int], adapter_source_size: tuple[int, int] | None) -> None:
    """Require the source dimensions a resolution-adapter plan was built from."""
    if adapter_source_size is not None and tuple(source_size) != tuple(adapter_source_size):
        raise ValueError(f"LR source is {source_size[0]}x{source_size[1]}; expected {adapter_source_size}.")




def _fit_super_resolution_pixels(
    pixels: torch.Tensor,  # [C,T,H_source,W_source]
    *,
    expected_width: int,
    expected_height: int,
    adapter_source_size: tuple[int, int] | None,
) -> torch.Tensor:  # [C,T,H_expected,W_expected]
    """Fit normalized LR pixels into the declared LR size and pad its bottom/right."""
    source_height, source_width = (int(pixels.shape[-2]), int(pixels.shape[-1]))
    content_width, content_height = fit_super_resolution_content_size(
        (source_width, source_height), (expected_width, expected_height)
    )
    if adapter_source_size is not None:
        # A resolution-adapter plan selected this content size; it only down-resizes, keeping the aspect ratio.
        pixels = adapt_super_resolution_pixels(
            pixels,
            target_width=content_width,
            target_height=content_height,
        )  # [C,T,H_content,W_content]
    elif (content_width, content_height) != (source_width, source_height):
        frames = F.interpolate(
            pixels.permute(1, 0, 2, 3).to(torch.float32),
            size=(content_height, content_width),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )  # [T,C,H_content,W_content]
        pixels = frames.clamp(-1.0, 1.0).permute(1, 0, 2, 3).to(dtype=pixels.dtype)  # [C,T,H_content,W_content]
    # Bottom/right padding matches the training ReflectionPadding stage.
    pad_right, pad_bottom = expected_width - content_width, expected_height - content_height
    if pad_right == 0 and pad_bottom == 0:
        return pixels
    mode = "edge" if pad_right >= content_width or pad_bottom >= content_height else "reflect"
    return TF.pad(pixels, [0, 0, pad_right, pad_bottom], padding_mode=mode).contiguous()  # [C,T,H_expected,W_expected]


def load_super_resolution_source(
    path: Path,
    *,
    expected_width: int,
    expected_height: int,
    target_fps: float,
    num_frames: int,
    num_decode_threads: int = 4,
    adapter_source_size: tuple[int, int] | None = None,
) -> torch.Tensor:  # [C,T,H,W]
    """Load LR media at its declared size.

    With a resolution-adapter plan, the source must match the planned input size exactly and is
    down-resized to the declared size. Without one, a mismatched source is resized to fit the
    declared size and padded at the bottom/right, as training LR is.
    """
    # legacy: packages/cosmos3/cosmos3/vision.py:load_super_resolution_source
    extension = path.suffix.lower()
    if extension in _IMAGE_EXTENSIONS:
        if num_frames != 1:
            raise ValueError(f"Image LR source requires one output frame, got {num_frames}.")
        with path.open("rb") as file:
            image = Image.open(file).convert("RGB")
            _check_adapter_source_size(image.size, adapter_source_size)
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(1)  # [C,1,H,W]
        return _fit_super_resolution_pixels(
            uint8_to_normalized_float(pixels),  # [C,1,H,W]
            expected_width=expected_width,
            expected_height=expected_height,
            adapter_source_size=adapter_source_size,
        )  # [C,1,H_expected,W_expected]
    if extension not in _VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported LR media extension: {extension}")
    if num_frames <= 1:
        raise ValueError(f"Video LR source requires more than one output frame, got {num_frames}.")

    from cosmos_framework.inference.preprocessing.editing import aligned_frame_indices

    # isort: split
    from cosmos_framework.data.decoders.torchcodec_video import decode_frames_tchw_uint8, probe_video

    # Inference installs a CUDA default-device context. Keep TorchCodec's CPU-only decoder state on CPU.
    with torch.device("cpu"):
        metadata = probe_video(path, device="cpu", include_dimensions=True)
    if metadata.average_fps <= 0:
        raise ValueError(f"LR source FPS must be positive, got {metadata.average_fps}: {path}")
    if metadata.width is None or metadata.height is None:
        raise ValueError(f"Unable to determine LR source dimensions: {path}")
    _check_adapter_source_size((metadata.width, metadata.height), adapter_source_size)
    last_source_index = round((num_frames - 1) * metadata.average_fps / target_fps)
    if last_source_index >= metadata.num_frames:
        raise ValueError(f"LR source cannot provide {num_frames} frames at {target_fps} FPS without repeating frames.")
    indices = aligned_frame_indices(metadata, target_fps=target_fps, num_frames=num_frames)
    if len(set(indices)) != len(indices):
        raise ValueError(
            f"LR source cannot provide {num_frames} distinct frames at {target_fps} FPS without repeating frames."
        )
    with torch.device("cpu"):
        frames_tchw, _ = decode_frames_tchw_uint8(  # [T,C,H,W]
            path,
            indices,
            num_threads=num_decode_threads,
            device="cpu",
        )
    if int(frames_tchw.shape[0]) != num_frames:
        raise ValueError(f"Decoded {frames_tchw.shape[0]} LR frames; expected {num_frames}.")
    pixels = frames_tchw.permute(1, 0, 2, 3).contiguous()  # [C,T,H,W]
    return _fit_super_resolution_pixels(
        uint8_to_normalized_float(pixels),  # [C,T,H,W]
        expected_width=expected_width,
        expected_height=expected_height,
        adapter_source_size=adapter_source_size,
    )  # [C,T,H_expected,W_expected]




def require_vae_aligned_size(size: tuple[int, int], spatial_factor: int, *, name: str) -> None:
    """Reject an HR/SR size the VAE cannot encode and decode at exactly its requested dimensions."""
    width, height = size
    if width % spatial_factor or height % spatial_factor:
        raise ValueError(
            f"{name} size {width}x{height} must be divisible by the VAE spatial compression factor {spatial_factor}."
        )


def canonicalize_lr_pixels(pixels: torch.Tensor) -> torch.Tensor:  # [1,C,T,H,W] -> [1,C,T,H,W]
    """Return normalized LR pixels as one contiguous CPU bfloat16 SR conditioning item."""
    if pixels.ndim != 5 or pixels.shape[0] != 1 or pixels.shape[1] != 3:
        raise ValueError(f"LR pixels must have shape [1,3,T,H,W], got {tuple(pixels.shape)}.")
    canonical = pixels.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()  # [1,C,T,H,W]
    if not torch.isfinite(canonical.float()).all():
        raise ValueError("LR pixels must contain only finite values.")
    if float(canonical.min().item()) < -1.0 or float(canonical.max().item()) > 1.0:
        raise ValueError("LR pixels must be normalized to [-1, 1].")
    return canonical


def is_lr_to_high_resolution_request(sample_args: Any, model_config: object) -> bool:
    """Return whether inference must execute an LR-to-HR workflow."""
    # legacy: packages/cosmos3/cosmos3/inference.py:_is_lr_to_high_resolution_request
    high_resolution = getattr(model_config, "high_resolution", None)
    return getattr(high_resolution, "sr_workflow", "none") != "none" and sample_args.lr_resolution is not None


def add_super_resolution_items(
    out: dict[str, Any],
    sample_args: OmniSampleArgs,
    *,
    tokenizer: Any,
    conditioned: bool,
    device: torch.device | str,
) -> dict[str, Any]:
    """Add the explicit tokenizer route and the supplied LR item to one sample's raw vision batch.

    ``out`` is the sample's unconditioned or conditioned vision batch (``input_vision_key`` items, ``image_size``,
    optional ``sequence_plan``); ``tokenizer`` is the runtime vision tokenizer that
    ``validate_high_resolution_tokenizer_route`` returned for the sample's HR route. As in transfer and editing
    requests, each sample then carries its vision items as ``[LR, HR]``: the clean LR before the generated HR, on one
    temporal grid, the LR positions scaled by HR size over LR size.
    """
    # legacy: packages/cosmos3/cosmos3/inference.py:get_sample_data (the explicit-route and supplied-LR blocks)
    tokenizer_resolution = sample_args.vision_tokenizer_resolution
    assert tokenizer_resolution is not None
    input_vision_key = "images" if sample_args.num_frames == 1 else "video"
    video_tensor = out[input_vision_key]  # list[[1,3,T,H,W]]
    w, h = sample_args.vision_size
    out["vision_tokenizer_resolution"] = [tokenizer_resolution] * len(video_tensor)
    if not conditioned:
        # An unconditioned explicit-route pass uses the zero pixel item only to
        # derive the latent layout. Release it before denoising once that layout exists.
        out[INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY] = []
    lr_vision_path = getattr(sample_args, "lr_vision_path", None)
    if lr_vision_path is None:
        return out
    lr_vision_size = sample_args.lr_vision_size
    if lr_vision_size is None or sample_args.lr_resolution is None:
        raise ValueError("Supplied LR media requires a resolved LR input resolution.")
    lr_width, lr_height = lr_vision_size
    resolution_adapter_plan = sample_args.resolution_adapter_plan
    if resolution_adapter_plan is not None and resolution_adapter_plan.model_input_size != (lr_width, lr_height):
        raise ValueError("Resolution adapter plan does not match the resolved LR capability dimensions.")
    lr_source = load_super_resolution_source(
        Path(lr_vision_path),
        expected_width=lr_width,
        expected_height=lr_height,
        target_fps=float(sample_args.fps),
        num_frames=sample_args.num_frames,
        adapter_source_size=(
            resolution_adapter_plan.requested_input_size if resolution_adapter_plan is not None else None
        ),
    ).unsqueeze(0)  # [1,C,T,H_lr,W_lr]
    require_vae_aligned_size((lr_width, lr_height), tokenizer.spatial_compression_factor, name="LR input")
    lr_pixels = canonicalize_lr_pixels(lr_source)  # [1,C,T,H_lr,W_lr]
    out[input_vision_key] = [
        item for hr_item in video_tensor for item in (lr_pixels.to(device=device), hr_item)
    ]  # list[[1,C,T,H,W]]
    lr_size = torch.tensor([[lr_height, lr_width, lr_height, lr_width]], dtype=torch.float32)  # [1,4]
    out["image_size"] = [size for hr_size in out["image_size"] for size in (lr_size, hr_size)]  # list[[1,4]]
    out["num_vision_items_per_sample"] = [2] * sample_args.num_outputs
    out["vision_tokenizer_resolution"] = [sample_args.lr_resolution, tokenizer_resolution] * sample_args.num_outputs
    plans = out.get("sequence_plan") or [
        SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[])
        for _ in range(sample_args.num_outputs)
    ]
    out["sequence_plan"] = [
        replace(
            plan,
            share_vision_temporal_positions=True,
            vision_spatial_position_scales=[(h / lr_height, w / lr_width), None],
        )
        for plan in plans
    ]
    return out

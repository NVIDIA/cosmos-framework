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

"""Output side of single-view Transfer on the standalone route (RF-032-4 T3; transfer_plan.md section 2d, G4 D-T3-6..9).

Legacy ``packages/cosmos3/cosmos3`` at T (f29a23915ed): ``transfer.py:2314-2321`` concatenates the control panels (hint order)
and the normalised input panel in front of the generated clip along the width (``with_panels``); ``inference.py:4683-4694``
dumps the panelled output and every control clip without their singleton batch dimension as ``output.safetensors``
(``_unbatch_transfer_debug_tensor`` :516-522, moved here as ``unbatch_transfer_tensor``; ``transfer_output_payload``);
``inference.py:4730-4745`` writes one ``control_<hint><vision_extension>`` per hint through ``save_img_or_video`` with the quality
keyed on the OUTPUT's frame count (``save_control_videos``). Pure functions in the ``sound_outputs`` shape: tensors and the
request in, tensors or written paths out. T1c adds the ``direct_resize`` writers: ``restore_transfer_output_size``
(``transfer_output.py:20-56`` verbatim) and ``save_transfer_rgb`` (= ``_save_transfer_rgb``, ``inference.py:578-621``: the native
``vision_model<ext>`` and the source-size restore under ``transfer_output_size="original"``, the ``transfer_geometry`` receipt block).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from cosmos_framework.inference.postprocessing.media import _save_vision, save_img_or_video
from cosmos_framework.inference.preprocessing.control_media import uint8_to_normalized_float
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs, TransferHintKey
from cosmos_framework.runtime.logging import log


def unbatch_transfer_tensor(
    tensor: torch.Tensor, *, name: str
) -> torch.Tensor:  # tensor: [B,C,T,H,W], returns: [C,T,H,W]
    """Validate and remove one Transfer debug tensor's singleton batch dimension."""
    if tensor.ndim != 5 or tensor.shape[0] != 1:
        raise ValueError(f"Transfer debug tensor {name!r} must have shape [1,C,T,H,W]; got {tuple(tensor.shape)}")
    return tensor[0]  # [C,T,H,W]


def transfer_output_payload(
    output_video: torch.Tensor, control_videos: Mapping[TransferHintKey, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """The ``--debug`` ``output.*`` entries of a Transfer sample (inference.py:4683-4694).

    ``vision`` is the panelled, ``[-1, 1]``-clamped decode ``[C,T,H,W_out]`` (transfer.py:2273, :2317-2322); each ``control_<hint>``
    is the model-side control clip ``[C,T,H,W]`` (bf16, hint order). ``TransferHintKey`` is a ``StrEnum``: ``control_edge`` and so on.
    """
    payload = {"vision": unbatch_transfer_tensor(output_video, name="vision")}
    payload.update(
        {
            f"control_{hint_key}": unbatch_transfer_tensor(control_video, name=f"control_{hint_key}")
            for hint_key, control_video in control_videos.items()
        }
    )
    return payload


def save_control_videos(
    control_videos: Mapping[TransferHintKey, torch.Tensor],
    *,
    output_dir: Path,
    fps: float,
    sample: OmniSampleArgs,
    vision_frames: int,
) -> list[Path]:
    """Write ``control_<hint><vision_extension>`` per hint (inference.py:4730-4745).

    Control hint videos are auxiliary debug overlays; the original kept the simple qscale path: ``image_save_quality`` when the
    OUTPUT is a single frame (``vision_cthw.shape[1] == 1``, so a one-frame output beside a longer control still picks the image
    quality), ``video_save_quality`` otherwise; ``save_img_or_video`` writes ``.jpg`` for one frame and ``.mp4`` for more.
    """
    control_quality = sample.image_save_quality if vision_frames == 1 else sample.video_save_quality
    files: list[Path] = []
    for hint_key, control_video in control_videos.items():
        control_cthw = ((1.0 + control_video.squeeze(0)) / 2).clamp(0, 1)
        control_file = output_dir / f"control_{hint_key}{sample.vision_extension}"
        save_img_or_video(
            control_cthw,
            str(control_file.with_suffix("")),
            fps=fps,
            quality=control_quality,
        )
        files.append(control_file)
        log.info(f"Saved control video to '{control_file}'", rank0_only=False)
    return files


def with_panels(
    output_video: torch.Tensor,
    control_videos: Mapping[TransferHintKey, torch.Tensor],
    input_frames: torch.Tensor | None,
    *,
    show_control_condition: bool,
    show_input: bool,
    total_frames: int,
) -> torch.Tensor:
    """The saved clip with the control and input panels in front of it along the width (transfer.py:2314-2321).

    ``output_video`` ``[B,C,T,H,W]``; ``control_videos`` ``[B,C,T,H,W]`` per hint (hint order), concatenated along the width first;
    ``input_frames`` the PADDED uint8 ``[C,T,H,W]`` clip of ``vision_path`` (transfer.py:2062-2064) or ``None``, whose first
    ``total_frames`` frames go first as ``uint8_to_normalized_float(..., dtype=torch.float32)``.
    """
    full_output = output_video
    if show_control_condition:
        all_controls = torch.cat(list(control_videos.values()), dim=-1)
        full_output = torch.cat([all_controls, full_output], dim=-1)
    if show_input and input_frames is not None:
        normalized_input = uint8_to_normalized_float(input_frames[:, :total_frames], dtype=torch.float32).unsqueeze(0)
        full_output = torch.cat([normalized_input, full_output], dim=-1)
    return full_output


# ---- packages/cosmos3/cosmos3/transfer_output.py at T, verbatim ---------------------------------------------------------


def restore_transfer_output_size(
    video: torch.Tensor,  # [C,T,H_model,W_panels], floating-point pixels in [0,1]
    *,
    original_hw: tuple[int, int],
    model_hw: tuple[int, int],
) -> torch.Tensor:  # [C,T,H_source,W_source*panels]
    """Resize each RGB/preview panel separately, retaining all frames and the complete image.

    Interpolating the concatenated preview would blend pixels across panel boundaries.
    Processing a few frames at once bounds the interpolation workspace for large exports.
    This is the inverse geometry of direct resizing, not a way to undo center cropping.
    """
    if video.ndim != 4 or not video.is_floating_point():
        raise ValueError("Transfer output must be a floating-point [C,T,H,W] tensor.")
    source_h, source_w = original_hw
    model_h, model_w = model_hw
    if min(source_h, source_w, model_h, model_w) <= 0:
        raise ValueError("Transfer source and model dimensions must be positive.")
    if video.shape[2] != model_h or video.shape[3] % model_w:
        raise ValueError("Transfer output must contain complete panels at the model resolution.")
    if original_hw == model_hw:
        return video  # [C,T,H_model,W_panels]

    panel_count = video.shape[3] // model_w
    restored = video.new_empty((video.shape[0], video.shape[1], source_h, source_w * panel_count))  # [C,T,Hs,Ws*P]
    for panel_index in range(panel_count):
        for start in range(0, video.shape[1], 8):
            stop = min(start + 8, video.shape[1])
            frames = video[:, start:stop, :, panel_index * model_w : (panel_index + 1) * model_w]  # [C,Tc,Hm,Wm]
            frames = frames.permute(1, 0, 2, 3).float()  # [Tc,C,Hm,Wm]
            resized = F.interpolate(  # [Tc,C,Hs,Ws]
                frames, size=original_hw, mode="bicubic", align_corners=False, antialias=True
            ).clamp_(0, 1)
            restored[:, start:stop, :, panel_index * source_w : (panel_index + 1) * source_w] = resized.permute(
                1, 0, 2, 3
            )  # [C,Tc,Hs,Ws]
    return restored  # [C,T,Hs,Ws*P]


# ---- packages/cosmos3/cosmos3/inference.py at T: _save_transfer_rgb (:578-621) -----------------------------------------


def save_transfer_rgb(
    video: torch.Tensor,  # [C,T,H_model,W_panels], floating-point pixels in [0,1]
    *,
    original_hw: tuple[int, int],
    model_hw: tuple[int, int],
    fps: float,
    sample: OmniSampleArgs,
    content: dict[str, Any],
) -> list[Path]:
    """Save Transfer RGB, retaining native pixels alongside an optional source-size export."""
    sample_args = sample
    assert sample_args.output_dir is not None
    files: list[Path] = []
    if sample_args.transfer_output_size == "original":
        native_file = sample_args.output_dir / f"vision_model{sample_args.vision_extension}"
        native_written = _save_vision(video, native_file, fps=fps, sample_args=sample_args)
        files.extend(native_written)
        content["native_vision_file"] = str(native_written[0])
        video = restore_transfer_output_size(  # [C,T,H_source,W_source*panels]
            video, original_hw=original_hw, model_hw=model_hw
        )
    if sample_args.transfer_resize_mode == "direct_resize":
        scale_x = model_hw[1] / original_hw[1]
        scale_y = model_hw[0] / original_hw[0]
        resized_hw = list(video.shape[-2:])
        # The shared MP4 writer pads an odd height/width by one bottom/right
        # pixel for yuv420p. Record that encoded canvas separately from resizing;
        # still images keep their exact dimensions, including lossless PNG edits.
        encoded_hw = [dimension + dimension % 2 for dimension in resized_hw] if video.shape[1] > 1 else resized_hw
        content["transfer_geometry"] = {
            "resize_mode": "direct_resize",
            "source_hw": list(original_hw),
            "model_hw": list(model_hw),
            "scale_xy": [scale_x, scale_y],
            "aspect_distortion": max(scale_x, scale_y) / min(scale_x, scale_y) - 1.0,
            "output_size": sample_args.transfer_output_size,
            "resized_hw": resized_hw,
            "output_hw": encoded_hw,
            "encoder_padding_hw": [encoded - resized for encoded, resized in zip(encoded_hw, resized_hw, strict=True)],
        }
    vision_file = sample_args.output_dir / f"vision{sample_args.vision_extension}"
    files.extend(_save_vision(video, vision_file, fps=fps, sample_args=sample_args))
    assert all(path.is_file() for path in files), files
    return files

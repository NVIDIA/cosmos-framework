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

"""Transfer request admission and the control media stage on the standalone route (RF-032-4 T1; transfer_plan.md).

The original admitted every field of its Transfer surface (``args.py`` = ``omni_requests.py`` at T) and routed any sample
with ``transfer_hints`` to its Transfer path (``inference.py:4039-4049``). The route admits the same surface once a hint is
present (``TRANSFER_REQUEST_FIELDS`` through ``inferencer._validate_supported``); the route-side refusals in
``validate_transfer_request`` are declared in task_records/RF-032-4.md (D-T1-1..4). ``transfer_sample_inputs`` is the media
stage of the original ``generate_transfer_sample`` (``cosmos3/transfer.py:1962-2044``, centre-crop branch): the input frames,
the per-hint control frames in ``TransferHintKey`` order, the model geometry read from the first control and the output
frame rate -- uint8 tensors, nothing device- or dtype-specific (the chunk loop casts and pads as the original does at
:2062-2064 and :873-874). Only names outside the request schema's release-pruned blocks are imported here, and the hints
are read through ``getattr`` (the original's ``args.py:1996`` pattern), so a pruned build still imports this module.
"""

import dataclasses
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.inference.preprocessing.control_media import (
    detect_aspect_ratio,
    load_transfer_control_frames,
    read_and_resize_media,
)
from cosmos_framework.inference.preprocessing.images import probe_media_hw
from cosmos_framework.inference.preprocessing.omni_requests import (
    ModelMode,
    OmniSampleArgs,
    OmniSampleOverrides,
    TransferHintKey,
)
from cosmos_framework.inference.preprocessing.resolution_presets import (
    VIDEO_RES_SIZE_INFO,  # noqa: F401  (re-exported for the tests / T3)
)
from cosmos_framework.inference.preprocessing.transfer_geometry import (
    TransferGeometry,
    load_direct_transfer_inputs,
)

# Single-view hints the route loads (transfer_plan.md section 5 U4): a precomputed file for every key, edge / blur also
# computed on the fly from vision_path (control_hints). lidar needs the S3 LiDAR tokenizer the HF-only route cannot load
# and radar exists only jointly with cameras: both keep the route's generic refusal (D-T1-4).
SINGLE_VIEW_HINTS = frozenset(
    {TransferHintKey.EDGE, TransferHintKey.BLUR, TransferHintKey.DEPTH, TransferHintKey.SEG, TransferHintKey.WSM}
)
TRANSFER_HINT_FIELDS = frozenset(key.value for key in SINGLE_VIEW_HINTS)
# legacy: args.py:102-103 (SamplingOverrides.control_guidance / _interval), :1515-1534 (TransferDataArgs); admitted with a hint.
TRANSFER_REQUEST_FIELDS = TRANSFER_HINT_FIELDS | frozenset(
    {
        "control_guidance",
        "control_guidance_interval",
        "num_video_frames_per_chunk",
        "num_conditional_frames",
        "max_frames",
        "show_control_condition",
        "show_input",
        "num_first_chunk_conditional_frames",
        "share_vision_temporal_positions",
        "emphasize_control_in_prompt",
        "transfer_resize_mode",
        "transfer_output_size",
        # the request layer has already read the file into ``negative_prompt`` (``_build_transfer_data``); the built
        # sample still carries the path, as the public transfer specs write it
        "negative_prompt_file",
    }
)
# The original ran Transfer for any model_mode once a hint was present; the route admits the five vision modes it generates (D-T1-2).
TRANSFER_MODEL_MODES = frozenset(
    {ModelMode.TEXT2VIDEO, ModelMode.IMAGE2VIDEO, ModelMode.VIDEO2VIDEO, ModelMode.TEXT2IMAGE, ModelMode.IMAGE2IMAGE}
)

SF_DMD_STUDENT_REFUSED = (
    "This checkpoint is an autoregressive (SF-DMD) Transfer student (video_temporal_causal, fixed_step_sampler_config, "
    "teacher_forcing_frames_per_chunk=1, causal replay policy): autoregressive Transfer needs the autoregressive executor of "
    "the Interactive area and is not on the standalone route (RF-032-4 D2)."
)


def transfer_hints(sample: Any) -> dict[TransferHintKey, Any]:
    """The request's hints in ``TransferHintKey`` order; ``{}`` when the schema carries no Transfer surface (pruned build)."""
    return dict(getattr(sample, "transfer_hints", None) or {})


def validate_transfer_request(overrides: OmniSampleOverrides, mode: ModelMode) -> None:
    """The route-side refusals for a request that carries a hint (declared, task_records/RF-032-4.md D-T1-1..3, D-T2-4)."""
    if mode not in TRANSFER_MODEL_MODES:
        raise ValueError(
            "Transfer control hints are supported on text2video, image2video, video2video, text2image and image2image only."
        )
    if overrides.enable_sound:
        raise ValueError("Transfer control hints and enable_sound are not supported together on the standalone route.")


@dataclasses.dataclass(frozen=True)
class TransferSampleInputs:
    """The media stage of a single-view Transfer sample, as the original holds it before chunking (transfer.py:2037-2044)."""

    hints: dict[TransferHintKey, torch.Tensor]
    """[3,T,H,W] per hint in [0, 255], TransferHintKey order (the model sees [ctrl_1, ..., ctrl_N]); uint8, except a directly
    resized depth control, which keeps training's float32 (transfer_preprocessing.resize_transfer_frames)."""
    weights: dict[TransferHintKey, float]
    """Raw per-hint weights (the original normalises them in build_transfer_batch, :881-889)."""
    input_frames: torch.Tensor | None
    """uint8 [3,T,H,W] from vision_path, or None."""
    input_fps: float
    """The vision_path clip's fps; 0 without vision_path (the original's initial value)."""
    output_fps: float
    """input_fps if > 0 else float(sample.fps) (transfer.py:2040)."""
    original_hw: tuple[int, int]
    aspect_ratio: str
    height: int
    width: int
    total_frames: int
    geometry: TransferGeometry | None = None
    """The direct_resize source-to-model geometry (transfer.py:1997, ``spatial_geometry``); None on the centre-crop path."""


def transfer_sample_inputs(sample: OmniSampleArgs) -> TransferSampleInputs:
    """transfer.py:1962-2044: read the input and the controls -- the direct_resize branch (:1992-1999, T1c) through
    ``load_direct_transfer_inputs``, the centre-crop branch (:2000-2030) taking the geometry from the input or the first control."""
    hints = transfer_hints(sample)
    if not hints:
        raise ValueError("transfer_sample_inputs needs a sample with at least one control hint")
    if sample.resolution is None:
        raise ValueError("resolution is required for transfer inference")
    max_frames = sample.max_frames

    input_frames: torch.Tensor | None = None
    input_fps: float = 0
    final_aspect_ratio: str | None = sample.aspect_ratio
    geometry: TransferGeometry | None = None
    if sample.transfer_resize_mode == "direct_resize":
        # transfer.py:1992-1999: the full-frame media stage; the original decoded it before any model collective
        # (inference.py:4585-4590), which is where this media stage runs on the route as well.
        prepared = load_direct_transfer_inputs(sample)
        input_frames = prepared.input_frames  # [3,T,H,W] or None
        per_hint_frames = prepared.control_frames
        input_fps = prepared.fps
        geometry = prepared.geometry
        original_hw = geometry.original_hw
        final_aspect_ratio = geometry.aspect_ratio
    else:
        if sample.vision_path is not None:
            input_frames, input_fps, detected_aspect_ratio, original_hw = read_and_resize_media(
                Path(sample.vision_path),
                resolution=sample.resolution,
                aspect_ratio=sample.aspect_ratio,
                max_frames=max_frames,
            )
            final_aspect_ratio = sample.aspect_ratio or detected_aspect_ratio
        else:
            # No vision_path -- infer the aspect from the first control only when no override was requested.
            first_control = next((h.control_path for h in hints.values() if h.control_path is not None), None)
            assert first_control is not None, "_build_transfer_data should have rejected this case"
            original_hw = probe_media_hw(Path(first_control))
            final_aspect_ratio = sample.aspect_ratio or detect_aspect_ratio(original_hw[1], original_hw[0])

        if sample.num_first_chunk_conditional_frames > 0 and input_frames is None:
            raise ValueError(
                "num_first_chunk_conditional_frames > 0 requires 'vision_path' for first-chunk conditioning"
            )

        # Load control frames for each hint independently -- no averaging.
        per_hint_frames = {
            hint_key: load_transfer_control_frames(
                hint_key=hint_key,
                transfer=transfer,
                resolution=sample.resolution,
                aspect_ratio=final_aspect_ratio,
                max_frames=max_frames,
                input_frames=input_frames,
            )
            for hint_key, transfer in hints.items()
        }
    first_frames = next(iter(per_hint_frames.values()))
    output_fps = input_fps if input_fps > 0 else float(sample.fps)
    height, width = first_frames.shape[2], first_frames.shape[3]
    assert final_aspect_ratio is not None
    return TransferSampleInputs(
        hints=per_hint_frames,
        weights={key: float(hint.weight) for key, hint in hints.items()},
        input_frames=input_frames,
        input_fps=float(input_fps),
        output_fps=output_fps,
        original_hw=original_hw,
        aspect_ratio=final_aspect_ratio,
        height=height,
        width=width,
        total_frames=first_frames.shape[1],
        geometry=geometry,
    )


def append_control_emphasis(prompt: str, hint_keys: Iterable[TransferHintKey]) -> str:
    """The original's emphasis sentence (transfer.py:2125-2134), appended to the already formatted user prompt."""
    hint_names = ", ".join(k.value for k in hint_keys)
    return (
        prompt.rstrip() + f" Follow the {hint_names} control video precisely: shape, contour, silhouette,"
        f" position, and motion of every visible structure must align with the {hint_names}"
        f" signal at every frame."
    )


def is_sf_dmd_transfer_config(model_config: Mapping[str, Any]) -> bool:
    """The SF-DMD Transfer student contract of ``omni_requests.py:2798-2809`` on the resolved ``model.config`` mapping.

    The setup-side recogniser needs a checkpoint directory and is never reached by the route; the route holds the parsed
    root config (``inferencer._request_view``), so the same six keys are read here (equivalence pinned by the test).
    """
    replay_policy = model_config.get("teacher_forcing_replay_policy")
    if not isinstance(replay_policy, Mapping):
        return False
    return (
        model_config.get("fixed_step_sampler_config") is not None
        and model_config.get("video_temporal_causal") is True
        and model_config.get("teacher_forcing_frames_per_chunk") == 1
        and replay_policy.get("control_visibility") == "causal"
        and replay_policy.get("controls_read_strict_past_clean_rgb") is True
        and replay_policy.get("clean_pass_causality") == "frame"
    )

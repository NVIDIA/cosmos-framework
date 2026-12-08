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

"""Request side of ``condition_stream_encode``: batched streaming causal single-view Transfer.

Port of the original's CPU-side preparation (``cosmos3/transfer.py:163-229`` dataclasses, ``:1478-1720`` functions) and of
its scheduling rules (``cosmos3/inference.py:3821-3828`` ``transfer_batch_key``, ``:3835-3841`` the mixed-sample refusal).
Every refusal keeps the original's wording.

Declared adaptations:

A1. The original read ``model.config`` and ``model.input_caption_key``; the route passes ``settings`` (the checkpoint's
    ``model.config`` view the inferencer already builds) and ``prompt_port`` (``input_caption_key``), as its other
    preparation stages do.
A2. The prompt is formatted with ``device="cpu"`` (the original passed ``"cuda"``; the formatter only produces strings here),
    as ``ar_video.transfer_ar_prompts`` does.
A3. The horizon notice, the prompt sample and the emphasis sentence come from the route's existing helpers
    (``ar_requests.trained_horizon_warning``, ``control_chunks.transfer_prompt_args``,
    ``control_requests.append_control_emphasis``); the texts are the original's.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.inference.preprocessing import ar_requests, control_requests
from cosmos_framework.inference.preprocessing.control_chunks import transfer_prompt_args
from cosmos_framework.inference.preprocessing.control_media import (
    load_transfer_control_frames,
    pad_temporal_frames,
    read_and_resize_media,
)
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs, TransferHintKey
from cosmos_framework.inference.preprocessing.prompts import _get_prompt_sample_data
from cosmos_framework.inference.preprocessing.samples import _fallback_seed
from cosmos_framework.runtime.logging import log

MIXED_TRANSFER_SAMPLES = "condition_stream_encode cannot mix Transfer and non-Transfer samples"


@dataclass
class StreamingTransferInput:
    """CPU-side inputs for one member of a streaming Transfer batch.

    Control frames remain uint8 on CPU and are encoded one causal chunk at a time. Input frames are retained only for
    ``show_input`` output concatenation.
    """

    sample_args: OmniSampleArgs
    hint_key: TransferHintKey
    control_frames: torch.Tensor  # [3,T,H,W]
    input_frames: torch.Tensor | None  # [3,T_input,H,W] or None; T_input >= total_frames
    prompt: str
    negative_prompt: str | None
    total_frames: int
    height: int
    width: int
    output_fps: float
    original_hw: tuple[int, int]
    seed: int


@dataclass
class StreamingTransferMedia:
    """Decoded CPU media needed to prepare one streaming Transfer sample.

    The scheduler uses the resolved shape for its batch key; preparation consumes the frames.
    """

    hint_key: TransferHintKey
    control_frames: torch.Tensor  # [3,T,H,W]
    input_frames: torch.Tensor | None  # [3,T_input,H,W] or None
    total_frames: int
    height: int
    width: int
    output_fps: float
    original_hw: tuple[int, int]


@dataclass(frozen=True)
class StreamingTransferBatchKey:
    """Fields that must match before streaming Transfer samples can share a batch."""

    hint_key: TransferHintKey
    total_frames: int
    height: int
    width: int
    resolution: str
    num_steps: int
    shift: float
    normalize_cfg: bool
    guidance: float
    show_control_condition: bool
    show_input: bool


def is_streaming_transfer_sample(sample_args: Any) -> bool:
    """The original's ``transfer_flags`` member: a single-view sample that carries a control hint."""
    return bool(control_requests.transfer_hints(sample_args)) and getattr(sample_args, "multiview", None) is None


def refuse_mixed_transfer_samples(samples: Sequence[Any]) -> None:
    """Refuse a request list that mixes Transfer and non-Transfer samples (inference.py:3835-3841)."""
    transfer_flags = [is_streaming_transfer_sample(sample_args) for sample_args in samples]
    if any(transfer_flags) and not all(transfer_flags):
        raise ValueError(MIXED_TRANSFER_SAMPLES)


def resolve_transfer_seed(sample_args: OmniSampleArgs) -> int:
    if sample_args.seed is not None:
        return sample_args.seed
    return _fallback_seed(sample_args)


def load_streaming_transfer_media(sample_args: OmniSampleArgs) -> StreamingTransferMedia:
    """Decode the exact media whose resolved shape defines batch compatibility."""
    if getattr(sample_args, "transfer_resize_mode", "center_crop") == "direct_resize":
        raise ValueError(
            "Direct Transfer resizing requires condition_stream_encode=false; "
            "the batched condition-streaming path uses legacy spatial preprocessing"
        )
    if sample_args.resolution is None:
        raise ValueError("resolution is required for transfer inference")
    transfer_hints = control_requests.transfer_hints(sample_args)
    if len(transfer_hints) != 1:
        raise ValueError(f"Streaming causal Transfer requires exactly one control hint; got {list(transfer_hints)}")
    if TransferHintKey.LIDAR in transfer_hints:
        raise ValueError("condition_stream_encode does not support LiDAR Transfer inference")
    hint_key, transfer = next(iter(transfer_hints.items()))
    supported_hints = {TransferHintKey.EDGE, TransferHintKey.BLUR, TransferHintKey.DEPTH, TransferHintKey.SEG}
    if hint_key not in supported_hints:
        raise ValueError(f"Streaming causal Transfer does not support control hint {hint_key.value!r}")

    input_frames: torch.Tensor | None = None
    input_fps = 0.0
    original_hw = (0, 0)
    final_aspect_ratio = sample_args.aspect_ratio
    if sample_args.vision_path is not None:
        input_frames, input_fps, detected_aspect_ratio, original_hw = read_and_resize_media(
            Path(sample_args.vision_path),
            resolution=sample_args.resolution,
            aspect_ratio=sample_args.aspect_ratio,
            max_frames=sample_args.max_frames,
        )  # input_frames: [3,T,H,W]
        final_aspect_ratio = sample_args.aspect_ratio or detected_aspect_ratio
    else:
        if transfer.control_path is None:
            raise ValueError("Streaming Transfer requires a control_path when vision_path is omitted")
        _, _, detected_aspect_ratio, original_hw = read_and_resize_media(
            Path(transfer.control_path),
            resolution=sample_args.resolution,
            aspect_ratio=sample_args.aspect_ratio,
            max_frames=sample_args.max_frames,
        )  # discarded frames: [3,T,H,W]
        final_aspect_ratio = sample_args.aspect_ratio or detected_aspect_ratio

    control_frames = load_transfer_control_frames(
        hint_key=hint_key,
        transfer=transfer,
        resolution=sample_args.resolution,
        aspect_ratio=final_aspect_ratio,
        max_frames=sample_args.max_frames,
        input_frames=input_frames,
    )  # [3,T,H,W]
    total_frames = int(control_frames.shape[1])
    height, width = int(control_frames.shape[2]), int(control_frames.shape[3])
    output_fps = input_fps if input_fps > 0 else float(sample_args.fps)
    return StreamingTransferMedia(
        hint_key=hint_key,
        control_frames=control_frames,
        input_frames=input_frames,
        total_frames=total_frames,
        height=height,
        width=width,
        output_fps=output_fps,
        original_hw=original_hw,
    )


def streaming_transfer_batch_compatibility_key(sample_args: OmniSampleArgs) -> StreamingTransferBatchKey:
    media = load_streaming_transfer_media(sample_args)
    assert sample_args.resolution is not None
    return StreamingTransferBatchKey(
        hint_key=media.hint_key,
        total_frames=media.total_frames,
        height=media.height,
        width=media.width,
        resolution=sample_args.resolution,
        num_steps=sample_args.num_steps,
        shift=sample_args.shift,
        normalize_cfg=sample_args.normalize_cfg,
        guidance=sample_args.guidance,
        show_control_condition=bool(sample_args.show_control_condition),
        show_input=bool(sample_args.show_input),
    )


def streaming_transfer_batch_key(sample_args: OmniSampleArgs) -> tuple[bool, StreamingTransferBatchKey | None] | None:
    """The packer's key while ``condition_stream_encode`` is on (inference.py:3821-3828); ``None`` keeps a sample alone."""
    if getattr(sample_args, "multiview", None) is not None:
        return None
    if not control_requests.transfer_hints(sample_args):
        return (False, None)
    return (True, streaming_transfer_batch_compatibility_key(sample_args))


def prepare_streaming_transfer_input(
    sample_args: OmniSampleArgs, settings: Any, prompt_port: Any
) -> StreamingTransferInput:
    """Load and format one condition stream without encoding its full video."""
    if not sample_args.autoregressive:
        raise ValueError("condition_stream_encode requires autoregressive Transfer inference")
    if sample_args.num_first_chunk_conditional_frames != 0:
        raise ValueError("Streaming causal Transfer requires num_first_chunk_conditional_frames=0")
    if sample_args.control_guidance != 1.0:
        raise ValueError("Streaming causal Transfer requires control_guidance=1.0")
    if not sample_args.share_vision_temporal_positions:
        raise ValueError("Streaming causal Transfer requires share_vision_temporal_positions=true")
    strategy = getattr(settings, "causal_training_strategy", None)
    simulation_mode = getattr(settings, "simulation_mode", None)
    video_temporal_causal = bool(getattr(settings, "video_temporal_causal", False))
    is_self_forcing = simulation_mode == "self_forcing" and video_temporal_causal
    if strategy not in ("teacher_forcing", "teacher_forcing_dcm") and not is_self_forcing:
        raise ValueError(
            "Autoregressive transfer requires a teacher-forcing or self-forcing causal checkpoint; "
            f"got causal_training_strategy={strategy!r}, simulation_mode={simulation_mode!r}, and "
            f"video_temporal_causal={video_temporal_causal!r}."
        )

    media = load_streaming_transfer_media(sample_args)
    hint_key = media.hint_key
    control_frames = media.control_frames
    input_frames = media.input_frames
    total_frames = media.total_frames
    height = media.height
    width = media.width
    temporal_compression_factor = int(settings.tokenizer.temporal_compression_factor)
    chunk_size = int(getattr(settings, "teacher_forcing_frames_per_chunk", 1) or 1)
    if input_frames is not None:
        input_frames = pad_temporal_frames(input_frames, total_frames)  # [3,T,H,W]

    latent_frames = ar_requests.latent_frames_for_pixel_frames(total_frames, temporal_compression_factor)
    warning = ar_requests.trained_horizon_warning(latent_frames, chunk_size)
    if warning is not None:
        log.warning(warning)

    output_fps = media.output_fps
    prompt_sample_args = transfer_prompt_args(sample_args, chunk_frames=total_frames, output_fps=output_fps)
    prompt_data = _get_prompt_sample_data(prompt_sample_args, prompt_port, h=height, w=width, device="cpu")
    prompt = prompt_data[prompt_port.input_caption_key][0]
    negative_prompt = prompt_data.get("neg_" + prompt_port.input_caption_key, [None])[0]
    if sample_args.emphasize_control_in_prompt:
        prompt = control_requests.append_control_emphasis(prompt, [hint_key])
    log.info(f"[transfer] final user prompt: {prompt}")

    return StreamingTransferInput(
        sample_args=sample_args,
        hint_key=hint_key,
        control_frames=control_frames,
        input_frames=input_frames,
        prompt=prompt,
        negative_prompt=negative_prompt,
        total_frames=total_frames,
        height=height,
        width=width,
        output_fps=output_fps,
        original_hw=media.original_hw,
        seed=resolve_transfer_seed(sample_args),
    )


def prepare_streaming_transfer_batch_inputs(
    sample_args_list: Sequence[OmniSampleArgs], settings: Any, prompt_port: Any
) -> list[StreamingTransferInput]:
    """Prepare every batch member before entering distributed model collectives."""
    prepared = [
        prepare_streaming_transfer_input(sample_args, settings, prompt_port) for sample_args in sample_args_list
    ]
    validate_streaming_transfer_batch_inputs(prepared)
    return prepared


def validate_streaming_transfer_batch_inputs(prepared: Sequence[StreamingTransferInput]) -> None:
    if not prepared:
        return
    for field_name in ("hint_key", "total_frames", "height", "width"):
        values = [getattr(item, field_name) for item in prepared]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"Streaming Transfer batches require one {field_name}; got {values}")
    show_control_values = [item.sample_args.show_control_condition for item in prepared]
    show_input_values = [item.sample_args.show_input for item in prepared]
    if len(set(show_control_values)) != 1 or len(set(show_input_values)) != 1:
        raise ValueError("Streaming Transfer batch members must use identical show_control_condition/show_input")
    if show_input_values[0] and any(item.input_frames is None for item in prepared):
        raise ValueError("show_input requires vision_path for every streaming Transfer batch member")
    for field_name in ("num_steps", "shift", "normalize_cfg", "guidance"):
        values = [getattr(item.sample_args, field_name) for item in prepared]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"Streaming Transfer batches require one {field_name}; got {values}")


def streaming_control_pixel_ranges(
    latent_frames: int, chunk_size: int, temporal_compression_factor: int
) -> list[tuple[int, int]]:
    """Map the latent ``[1,C,C,...]`` partition to causal pixel chunks."""
    if latent_frames < 1:
        raise ValueError(f"latent_frames must be positive, got {latent_frames}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    ranges = [(0, 1)]
    for latent_start in range(1, latent_frames, chunk_size):
        latent_end = min(latent_start + chunk_size, latent_frames)
        if latent_end - latent_start != chunk_size:
            raise ValueError(
                "Streaming causal Transfer requires a complete final latent chunk; got "
                f"[{latent_start}, {latent_end}) with C={chunk_size}"
            )
        pixel_start = 1 + (latent_start - 1) * temporal_compression_factor
        pixel_end = 1 + (latent_end - 1) * temporal_compression_factor
        ranges.append((pixel_start, pixel_end))
    return ranges

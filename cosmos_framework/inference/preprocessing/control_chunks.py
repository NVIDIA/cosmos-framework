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

"""Transfer chunk geometry and the per-chunk control / target items (RF-032-4 T2; transfer_plan.md).

The inference layer's half of the original ``generate_transfer_sample`` chunk loop (``cosmos3/transfer.py`` at T), pure
tensors in, tensors and dicts out: the chunk rounding (``transfer.py:2047-2049``) and ``_get_num_chunks``
(:356-367), the full-clip padding (:2062-2064), the per-chunk control items and the target with its first-chunk prefix and
last-frame fill (:2159-2207), the control weight normalisation (:881-889), the prompt arguments (:2111-2120) and the
condition frame indexes (:876-879). Pixels are cast to bf16 before the ``/127.5 - 1.0`` (``control_media.uint8_to_normalized_float``),
as the original does, and are handed to the shared executor as ``[3,T,H,W]`` tensors in its ``control=`` request entry.

The weights are normalised here rather than in the executor: the inference layer never imports the trainer package (SPEC I-1) and the
executor only validates the sum. The ``direct_resize`` branch (float32 pixels, T1c) and the LiDAR arms of the original loop are not on this route.
"""

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import torch

from cosmos_framework.inference.preprocessing.control_media import (
    pad_temporal_frames,
    uint8_to_normalized_float,
)
from cosmos_framework.inference.preprocessing.control_requests import TransferSampleInputs
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs, TransferHintKey


def normalize_control_weights(weights: Sequence[float]) -> list[float]:
    """transfer.py:886-889: non-negative weights with a positive sum, each divided by the sum (a single weight becomes 1.0)."""
    control_weights = list(weights)
    assert all(w >= 0 for w in control_weights), f"control_weights must all be non-negative, got {control_weights}"
    total = sum(control_weights)
    assert total > 0, f"control_weights must have a positive sum, got {control_weights}"
    return [w / total for w in control_weights]


@dataclasses.dataclass(frozen=True)
class ChunkGeometry:
    chunk_frames: int
    num_chunks: int
    stride: int


def _get_num_chunks(total_frames: int, frames_per_chunk: int, conditional_frames: int) -> tuple[int, int]:
    """Return ``(num_chunks, stride)`` for autoregressive chunking (transfer.py:356-367)."""
    if frames_per_chunk <= 0:
        raise ValueError("frames_per_chunk must be positive")
    if total_frames <= frames_per_chunk:
        return 1, frames_per_chunk
    stride = frames_per_chunk - conditional_frames
    if stride <= 0:
        raise ValueError("num_conditional_frames must be smaller than num_video_frames_per_chunk")
    remaining = total_frames - frames_per_chunk
    extra_chunks = remaining // stride + (1 if remaining % stride else 0)
    return 1 + extra_chunks, stride


def chunk_geometry(
    total_frames: int,
    num_video_frames_per_chunk: int,
    num_conditional_frames: int,
    temporal_compression_factor: int,
) -> ChunkGeometry:
    """The chunk length (rounded up to ``tcf * k + 1``), the chunk count and the stride (transfer.py:2047-2049)."""
    chunk_frames = 1 if total_frames == 1 else num_video_frames_per_chunk
    chunk_frames = math.ceil((chunk_frames - 1) / temporal_compression_factor) * temporal_compression_factor + 1
    num_chunks, stride = _get_num_chunks(total_frames, chunk_frames, num_conditional_frames)
    return ChunkGeometry(chunk_frames=chunk_frames, num_chunks=num_chunks, stride=stride)


@dataclasses.dataclass(frozen=True)
class ChunkItems:
    controls: list[torch.Tensor]
    """bf16 [3,chunk_frames,H,W] per hint, in hint order."""
    target: torch.Tensor
    """bf16 [3,chunk_frames,H,W]: zeros, or the conditioning prefix followed by its last frame repeated."""
    current_conditional_frames: int
    start_frame: int
    end_frame: int


def _fill_with_last_conditional_frame(
    target_norm: torch.Tensor, current_conditional_frames: int, chunk_frames: int
) -> None:
    """transfer.py:2188-2195 (= :2200-2207): the frames after the conditioning prefix repeat its last frame."""
    if current_conditional_frames < chunk_frames:
        fill_value = target_norm[:, current_conditional_frames - 1 : current_conditional_frames]
        target_norm[:, current_conditional_frames:] = fill_value.expand(
            -1,
            chunk_frames - current_conditional_frames,
            -1,
            -1,
        )


def chunk_items(
    inputs: TransferSampleInputs,
    *,
    chunk_id: int,
    geometry: ChunkGeometry,
    num_first_chunk_conditional_frames: int,
    num_conditional_frames: int,
    previous_output: torch.Tensor | None,
) -> ChunkItems:
    """One chunk's control items and target (transfer.py:2062-2064, :2159-2207, centre-crop branch).

    ``previous_output`` is the previous chunk's decoded video ``[B,C,T,H,W]`` (the original's later-chunk conditioning, :2196-2207);
    a single-chunk request passes ``None``.
    """
    chunk_frames = geometry.chunk_frames
    # The full clips are padded to the chunk length first (:2062-2064), the input too: its length then caps the first-chunk
    # conditioning (:2181).
    padded_frames = max(inputs.total_frames, chunk_frames)
    per_hint_frames = {k: pad_temporal_frames(f, padded_frames) for k, f in inputs.hints.items()}
    input_frames = inputs.input_frames
    if input_frames is not None:
        input_frames = pad_temporal_frames(input_frames, padded_frames)

    start_frame = chunk_id * geometry.stride
    end_frame = min(start_frame + chunk_frames, inputs.total_frames)

    # RGB hints are [0,255] -> [-1,1]: the centre-crop arm casts to bf16 first (:2170); the direct_resize arm (:2167-2168, T1c)
    # normalises in float32 (a directly resized depth keeps fractional pixels) and casts after. The LiDAR arms (:2175-2178,
    # :2217-2230; out of scope) are not on this route.
    direct_resize = inputs.geometry is not None
    control_norms: dict[TransferHintKey, torch.Tensor] = {}
    for hint_key, frames in per_hint_frames.items():
        chunk = pad_temporal_frames(frames[:, start_frame:end_frame], chunk_frames)
        if direct_resize:
            control_norms[hint_key] = (chunk.float() / 127.5 - 1.0).to(torch.bfloat16)  # [3,T,H,W]
        else:
            control_norms[hint_key] = uint8_to_normalized_float(chunk)  # [3,T,H,W]

    target_norm = torch.zeros_like(next(iter(control_norms.values())))
    current_conditional_frames = 0

    if chunk_id == 0 and num_first_chunk_conditional_frames > 0:
        assert input_frames is not None
        current_conditional_frames = min(num_first_chunk_conditional_frames, input_frames.shape[1])
        if current_conditional_frames > 0:
            input_cond = uint8_to_normalized_float(  # [3,T_cond,H,W]
                input_frames[:, :current_conditional_frames],
                dtype=torch.float32 if direct_resize else torch.bfloat16,  # :2185
            )
            target_norm[:, :current_conditional_frames] = input_cond
            _fill_with_last_conditional_frame(target_norm, current_conditional_frames, chunk_frames)
    elif chunk_id > 0 and previous_output is not None:
        current_conditional_frames = min(num_conditional_frames, previous_output.shape[2])
        if current_conditional_frames > 0:
            target_norm[:, :current_conditional_frames] = previous_output[0, :, -current_conditional_frames:]
            _fill_with_last_conditional_frame(target_norm, current_conditional_frames, chunk_frames)

    return ChunkItems(
        controls=list(control_norms.values()),
        target=target_norm,
        current_conditional_frames=current_conditional_frames,
        start_frame=start_frame,
        end_frame=end_frame,
    )


def control_request_for_chunk(
    inputs: TransferSampleInputs,
    chunk: ChunkItems,
    *,
    sample: OmniSampleArgs,
    temporal_compression_factor: int,
) -> dict[str, Any]:
    """The shared executor's ``control=`` entry for one chunk (the original's ``build_transfer_batch``, transfer.py:873-889)."""
    n = chunk.current_conditional_frames
    # :876-879
    condition_frame_indexes = list(range((n - 1) // temporal_compression_factor + 1)) if n > 0 else []
    # :2209-2215: populated by the request layer; None falls back to the post-fix default.
    share_temporal = sample.share_vision_temporal_positions
    if share_temporal is None:
        share_temporal = True
    interval = sample.control_guidance_interval
    return {
        "items": chunk.controls,
        "weights": normalize_control_weights(list(inputs.weights.values())),
        "target": chunk.target,
        "condition_frame_indexes": condition_frame_indexes,
        "share_vision_temporal_positions": share_temporal,
        "control_guidance": float(sample.control_guidance),
        "control_guidance_interval": None if interval is None else list(interval),
    }


def transfer_prompt_args(sample: OmniSampleArgs, *, chunk_frames: int, output_fps: float) -> OmniSampleArgs:
    """The sample the prompt is formatted from (transfer.py:2111-2120): the chunk's length and the output rate, non-autoregressive.

    Transfer training includes duration / FPS / resolution metadata, which the generic autoregressive prompt path suppresses; the chunked
    arm formats per chunk (``chunk_frames``), the autoregressive arm (``ar_video.transfer_ar_prompts``, RF-032-4 T4a) with
    ``chunk_frames = total_frames``, as the original did.
    """
    return sample.model_copy(
        update={
            "num_frames": chunk_frames,
            "fps": int(round(output_fps)),
            "autoregressive": False,
        }
    )

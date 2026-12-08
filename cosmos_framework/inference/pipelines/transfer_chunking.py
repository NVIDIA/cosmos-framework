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

"""The bidirectional single-view Transfer chunk loop on the standalone route (RF-032-4 T3; transfer_plan.md section 4, G4 D-T3-1..9).

The original ``generate_transfer_sample`` (``packages/cosmos3/cosmos3/transfer.py:2158-2322`` at T f29a23915ed) generates a
control-length clip chunk by chunk: every chunk is one ``generate_samples_from_batch`` call on the chunk's control items and a
target whose prefix is the previous chunk's last ``num_conditional_frames`` decoded frames (chunk 0: the first
``num_first_chunk_conditional_frames`` input frames), with ``seed + chunk_id``; the decoded chunk is clamped to ``[-1, 1]``, its
conditioning prefix dropped after chunk 0 and the tail trimmed to the remaining frames; the clips are concatenated along time and the
control / input panels are put in front along the width.

This module is that loop above the shared executor: the per-chunk items come from ``preprocessing.control_chunks`` (T2), the panels
from ``postprocessing.transfer_outputs``, and the executor is reached only through the ``generate`` callable the inferencer hands
in (``Inferencer.generate`` / ``MoTPipelineExecutor.generate``: decoded ``[1,3,T,H,W]`` per prompt), so the module imports no
``cosmos_framework.trainer`` name (layer rule). Only ``seed`` and ``control`` change between the calls of one sample (D-T3-5): the prompt,
geometry, solver and CFG options are the inferencer's single-chunk options. The LiDAR arms (:2170, :2175-2178, :2217-2230,
:2263-2271) and the autoregressive student (:2136-2157) are not on this route (D2).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import torch

from cosmos_framework.inference.postprocessing.action_outputs import split_generated
from cosmos_framework.inference.postprocessing.transfer_outputs import with_panels
from cosmos_framework.inference.preprocessing import control_chunks
from cosmos_framework.inference.preprocessing.control_chunks import ChunkGeometry
from cosmos_framework.inference.preprocessing.control_media import (
    pad_temporal_frames,
    uint8_to_normalized_float,
)
from cosmos_framework.inference.preprocessing.control_requests import TransferSampleInputs
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs, TransferHintKey
from cosmos_framework.inference.preprocessing.requests import MAX_SEED

GenerateFn = Callable[..., list[torch.Tensor] | dict[str, list[torch.Tensor]]]
"""``generate(prompts, **options)``: the executor's decoded clips, one ``[1,3,T,H,W]`` per prompt (optionally a result dict)."""


@dataclasses.dataclass(frozen=True)
class TransferChunkOutput:
    """The original's ``TransferGenerationOutput`` fields this route produces (transfer.py:2324-2331)."""

    output_video: torch.Tensor
    """``[1,3,total_frames,H,W_out]`` fp32 in ``[-1, 1]``, panels included when requested (:2317-2322)."""
    control_videos: dict[TransferHintKey, torch.Tensor]
    """``[1,3,total_frames,H,W]`` bf16 per hint, hint order (:2311-2315)."""


def _decoded_chunk(result: list[torch.Tensor] | dict[str, list[torch.Tensor]]) -> torch.Tensor:
    """The single sample's decoded clip ``[1,3,T,H,W]`` of one ``generate`` call."""
    generated, _ = split_generated(result)
    if len(generated) != 1:
        raise ValueError(f"Transfer generation expected one decoded clip per chunk, got {len(generated)}.")
    return generated[0]


def generate_transfer_chunks(
    generate: GenerateFn,
    model_captions: Sequence[str],
    options: dict[str, Any],
    *,
    inputs: TransferSampleInputs,
    geometry: ChunkGeometry,
    sample: OmniSampleArgs,
    temporal_compression_factor: int,
    seed: int,
    on_output_video_chunk: Callable[[torch.Tensor], None] | None = None,
) -> TransferChunkOutput:
    """Run the original's chunk loop (transfer.py:2158-2322) through ``generate``.

    ``options`` are the inferencer's single-chunk executor options for this sample (``num_frames`` = ``geometry.chunk_frames``,
    ``control`` = the chunk-0 entry); each call replaces only ``seed`` (``[seed + chunk_id]``, :2257) and ``control`` (the chunk's
    entry). ``on_output_video_chunk`` receives every emitted chunk with its panels (:2296-2309), as the original's streaming callback did.
    """
    total_frames = inputs.total_frames
    chunk_frames = geometry.chunk_frames
    # :2062-2064: the input clip is padded to the chunk length once; the panels read its first ``total_frames`` frames (:2320).
    input_frames = inputs.input_frames
    if input_frames is not None:
        input_frames = pad_temporal_frames(input_frames, max(total_frames, chunk_frames))

    output_chunks: list[torch.Tensor] = []
    control_chunks_per_hint: dict[TransferHintKey, list[torch.Tensor]] = {key: [] for key in inputs.hints}
    emitted_frame_count = 0
    previous_output: torch.Tensor | None = None
    for chunk_id in range(geometry.num_chunks):
        chunk = control_chunks.chunk_items(
            inputs,
            chunk_id=chunk_id,
            geometry=geometry,
            num_first_chunk_conditional_frames=sample.num_first_chunk_conditional_frames,
            num_conditional_frames=sample.num_conditional_frames,
            previous_output=previous_output,
        )
        entry = control_chunks.control_request_for_chunk(
            inputs, chunk, sample=sample, temporal_compression_factor=temporal_compression_factor
        )
        current_conditional_frames = chunk.current_conditional_frames
        chunk_options = {**options, "seed": [(seed + chunk_id) % (MAX_SEED + 1)], "control": [entry]}
        # :2241-2273: one generation on the chunk's batch; the decode clamped to the decoder range on the CPU.
        output_video = _decoded_chunk(generate(list(model_captions), **chunk_options)).clamp(-1, 1).cpu()

        # :2275-2278: chunk 0 keeps its conditioning prefix (it is the input), later chunks drop the frames the previous chunk emitted.
        output_chunk = output_video if chunk_id == 0 else output_video[:, :, current_conditional_frames:]
        remaining_frame_count = total_frames - emitted_frame_count
        output_chunk = output_chunk[:, :, :remaining_frame_count]  # [B,C,T_chunk,H,W]
        output_chunks.append(output_chunk)

        # :2280-2290: the control clips follow the same emission so their concatenation lines up with the output.
        control_output_chunks: dict[TransferHintKey, torch.Tensor] = {}
        for hint_key, control_norm in zip(inputs.hints, chunk.controls):
            control_output_chunk = (
                control_norm.unsqueeze(0)
                if chunk_id == 0
                else control_norm[:, current_conditional_frames:].unsqueeze(0)
            )  # [B,C,T_chunk,H,W]
            control_output_chunk = control_output_chunk[:, :, :remaining_frame_count].cpu()  # [B,C,T_chunk,H,W]
            control_chunks_per_hint[hint_key].append(control_output_chunk)
            control_output_chunks[hint_key] = control_output_chunk

        output_start_frame = emitted_frame_count
        emitted_frame_count += output_chunk.shape[2]
        previous_output = output_video

        if on_output_video_chunk is not None:
            # :2296-2309: the streaming consumer sees each emitted chunk with the same panels as the saved clip.
            callback_output_chunk = output_chunk
            if sample.show_control_condition:
                all_control_chunks = torch.cat(list(control_output_chunks.values()), dim=-1)  # [B,C,T_chunk,H,W_all]
                callback_output_chunk = torch.cat([all_control_chunks, callback_output_chunk], dim=-1)
            if sample.show_input and input_frames is not None:
                input_chunk = uint8_to_normalized_float(  # [B,C,T_chunk,H,W]
                    input_frames[:, output_start_frame:emitted_frame_count], dtype=torch.float32
                ).unsqueeze(0)
                callback_output_chunk = torch.cat([input_chunk.cpu(), callback_output_chunk], dim=-1)
            on_output_video_chunk(callback_output_chunk)

    # :2311-2322
    full_output = torch.cat(output_chunks, dim=2)  # [B,C,T,H,W]
    full_controls = {
        hint_key: torch.cat(chunks, dim=2)
        for hint_key, chunks in control_chunks_per_hint.items()  # [B,C,T,H,W]
    }
    full_output = with_panels(
        full_output,
        full_controls,
        input_frames,
        show_control_condition=bool(sample.show_control_condition),
        show_input=bool(sample.show_input),
        total_frames=total_frames,
    )
    return TransferChunkOutput(output_video=full_output, control_videos=full_controls)

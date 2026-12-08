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

"""The entries of a segmented rolling multiview student's full rollout (``use_first_chunk_only=False``).

Legacy's causal entry sends a ``rolling_prompt_policy == "segmented"`` student to ``generate_rolling_sample``
(``scripts/inference_simulation.py:287``, ``:448-565``) instead of the caption-chunk loop: ONE sampler run over the requested horizon
(``sample.num_frames``), the KV cache retained across caption changes. Its input side keeps the caption chunks that start inside
the horizon, requires a source window from frame zero that covers the horizon, loads the condition frames and the control frames
``[0, source_end)`` once, builds the batch from chunk 0's camera captions formatted over the WHOLE horizon, and hands the consumed
chunks to ``prepare_rolling_prompt_schedule`` (:388-447), which walks them on one continuous timeline -- a span that does not start
where the previous one stopped is refused, the last span is held to the end of the horizon -- and formats each span's camera
captions for the span's own frame count (``per_view_prompt_data``, :162-192).

``rolling_generation_entries`` is that input side for both samplers (:501-513, :534: the camera-only one and the joint camera + LiDAR one,
whose LiDAR control the admission reads for the same horizon): the entries are chunk 0's (``caption_chunk_entries`` on
the horizon's frame count and source window) plus ``rolling_segments``, one ``{frame_start, frame_end, source_frame_range,
captions}`` mapping per consumed span, which the AR prep tokenizes into the ``RollingPromptSchedule``
(``ar_rolling_prompts.rolling_prompt_schedule``). A file with one caption span takes the same entries (one segment); the
fixed-caption session (``use_first_chunk_only``) stays on ``multiview_generation_entries``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from cosmos_framework.inference.preprocessing import causal_view_captions, multiview_entries
from cosmos_framework.inference.preprocessing import multiview as multiview_inputs
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs

ROLLING_SOURCE_WINDOW_REFUSED = "Rolling RGB/LiDAR inputs must share a source window starting at frame zero."
ROLLING_CAPTION_COVERAGE_REFUSED = (
    "Rolling caption spans must cover the requested {num_frames}-frame horizon, got {source_end} frames."
)
ROLLING_CAPTION_SPANS_REFUSED = (
    "Segmented caption spans must be contiguous; gaps and overlaps cannot change the control clock."
)
"""Legacy's texts (inference_simulation.py:473, :476-480, :406-409)."""


def rolling_segments(
    sample: OmniSampleArgs, chunks: list[Any], *, per_view_captions: bool, height: int, width: int
) -> tuple[dict[str, Any], ...]:
    """The span walk of ``prepare_rolling_prompt_schedule`` (:398-442) up to the tokenizer: per consumed chunk its frame range on
    the output timeline, its source frame range and the camera captions formatted for the span's frame count."""
    assert sample.multiview is not None
    num_views = len(sample.multiview.views)
    start = chunks[0].frame_start
    end = start + sample.num_frames
    consumed = [chunk for chunk in chunks if chunk.frame_start < end]
    segments: list[dict[str, Any]] = []
    cursor = start
    for index, chunk in enumerate(consumed):
        if chunk.frame_start != cursor:
            raise ValueError(ROLLING_CAPTION_SPANS_REFUSED)
        # :410-412 -- the terminal caption is held to the end of the horizon
        stop = end if index == len(consumed) - 1 else min(end, chunk.frame_end)
        prompts = (
            chunk.view_prompts if per_view_captions and chunk.view_prompts is not None else [chunk.prompt] * num_views
        )
        captions = causal_view_captions.per_view_captions(sample, prompts, h=height, w=width, num_frames=stop - cursor)
        segments.append(
            {
                "frame_start": cursor - start,
                "frame_end": stop - start,
                "source_frame_range": [chunk.frame_start, chunk.frame_end - 1],
                "captions": list(captions.captions),
            }
        )
        cursor = stop
    return tuple(segments)


def rolling_generation_entries(
    sample: OmniSampleArgs,
    prompt_port: Any,
    chunks: list[Any],
    *,
    per_view_captions: bool,
    temporal_compression_factor: int,
    num_view_embeddings: int,
    device: Any,
    video_loader: Any = None,
    image_loader: Any = None,
) -> multiview_entries.MultiviewEntries:
    """``generate_rolling_sample``'s input side (:463-528) for the kept caption ``chunks`` of a camera-only or joint request."""
    assert sample.multiview is not None
    num_frames = sample.num_frames
    source_start = chunks[0].frame_start
    # :469-470 -- spans outside the requested prefix cannot establish its caption coverage
    chunks = [chunk for chunk in chunks if chunk.frame_start < source_start + num_frames]
    source_end = min(source_start + num_frames, chunks[-1].frame_end)
    if source_start != 0:
        raise ValueError(ROLLING_SOURCE_WINDOW_REFUSED)
    if not sample.multiview.use_first_chunk_only and source_end < num_frames:
        raise ValueError(ROLLING_CAPTION_COVERAGE_REFUSED.format(num_frames=num_frames, source_end=source_end))
    condition_frames = multiview_inputs.multiview_condition_frames(
        sample,
        temporal_compression_factor=temporal_compression_factor,
        video_loader=video_loader,
        image_loader=image_loader,
    )
    condition_frame_indexes = multiview_inputs.first_condition_frame_indexes(sample, condition_frames)
    control_source_frames: list[Any] | None = None
    if sample.transfer_hints:
        # :485-494 -- the control frames of the source window, loaded once
        control_source_frames = multiview_inputs.multiview_control_frames(
            sample, num_frames=source_end, video_loader=video_loader, image_loader=image_loader
        )
    plan = multiview_entries.CaptionChunkPlan(
        chunks=tuple(chunks),
        control_source_frames=None if control_source_frames is None else tuple(control_source_frames),
        frames_per_view=num_frames,
        num_feedback_frames=sample.num_conditional_frames if sample.num_conditional_frames is not None else 1,
        per_view_captions=per_view_captions,
        num_view_embeddings=num_view_embeddings,
        causal=True,
    )
    # :495-513 -- the batch is chunk 0's on the whole horizon: its captions, the request's seed, the controls [0, source_end)
    entries = multiview_entries.caption_chunk_entries(
        sample,
        prompt_port,
        dataclasses.replace(chunks[0], frame_end=source_end),
        condition_frames=condition_frames,
        condition_frame_indexes=condition_frame_indexes,
        plan=plan,
        device=device,
    )
    segments = rolling_segments(
        sample,
        chunks,
        per_view_captions=per_view_captions,
        height=entries.inputs.height,
        width=entries.inputs.width,
    )
    return dataclasses.replace(entries, chunk=chunks[0], rolling_segments=segments)

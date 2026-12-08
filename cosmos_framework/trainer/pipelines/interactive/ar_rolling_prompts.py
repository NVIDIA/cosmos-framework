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

"""The rolling-prompt schedule of a segmented (rolling-KV) multiview student, built at prep time (RF-032-4 T4c-A, D-T4c-4).

Legacy ``inference_simulation.py:388-447`` (``prepare_rolling_prompt_schedule``) tokenises the consumed native caption chunks on one
finite video timeline before the loop runs -- on every segmented run, one chunk included -- and ``:434-441`` records one
``{frame_range, source_frame_range, prompt, seed}`` entry per consumed segment (the ``caption_chunks`` receipt the outputs write).
The route's single-chunk arm consumes exactly one chunk: the one segment spans the whole clip and its tokens are the per-view
conditional caption tokens the prep already produced (legacy formats the segment's captions for ``stop - cursor`` frames, which for
one chunk is the full frame count, then ``_tokenize_captions(..., is_video=False)`` -- the same text and tokenizer path as the route's
per-view captions through ``tokenize_caption``). The framing (sink tokens, context, media text extent) comes from the pipeline
config as legacy read it from ``model.config``; the special tokens are the pipeline's ``llm_special_tokens``. The loop's own
single-segment fallback (``ar_multiview_rolling.py``) frames an already tokenised caption with a different horizon rule, so the
row of record takes the schedule from here.

A request that consumes more than one chunk hands the consumed spans as ``caption_chunk["segments"]``
(``multiview_rolling_entries.rolling_segments``: the frame range on the output timeline, the source frame range and the camera
captions formatted for the span's frame count); each span's captions are tokenised here as legacy does at :418-420 and become one
``RollingPromptSegment`` per camera and one receipt entry.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from cosmos_framework.model.mot.causal.rolling_kv.rolling_prompt import (
    RollingPromptSchedule,
    RollingPromptSegment,
)

#: The consumed caption chunk the prep needs: legacy's ``chunk.frame_start`` / ``chunk.frame_end`` (exclusive) and ``sample.seed``.
CAPTION_CHUNK_KEYS: tuple[str, ...] = ("frame_start", "frame_end", "seed")


def is_rolling_student(config: Any) -> bool:
    """A segmented (rolling-KV) student: ``rolling_prompt_policy == "segmented"`` on a published ``rolling_kv_cache_chunks`` -- the
    student legacy's causal entry sends to ``generate_rolling_sample``, the one place a prompt schedule is built (SIM:287, :461,
    :526-528). A rolling-KV student without the segmented policy runs the rolling replay on its plain caption tokens, no schedule
    (``rolling_transfer_ar.py:307-330`` refuses one there)."""
    return (
        getattr(config, "rolling_kv_cache_chunks", None) is not None
        and getattr(config, "rolling_prompt_policy", None) == "segmented"
    )


def rolling_prompt_schedule(
    pipeline: Any,
    cond_text_tokens: Sequence[Sequence[int]],
    *,
    num_views: int,
    fps: float,
    num_frames: int,
    prompt: Any,
    caption_chunk: Mapping[str, Any] | None,
    per_view_captions: bool,
    tokenize: Callable[[Sequence[str]], list[list[int]]] | None = None,
) -> tuple[RollingPromptSchedule, list[dict[str, Any]]]:
    """The schedule and the caption receipt of the consumed chunks (SIM:398-441).

    ``cond_text_tokens`` are the prep's conditional token lists, one per camera on the per-view-caption layout (the text the
    entries formatted as legacy ``per_view_prompt_data`` does, F14); the merged-prompt layout is refused (declared narrowing).
    They are the one segment of a single consumed chunk; ``caption_chunk["segments"]`` (more than one consumed chunk) are
    tokenised with the prep's ``tokenize``.
    """
    if caption_chunk is None or any(key not in caption_chunk for key in CAPTION_CHUNK_KEYS):
        raise ValueError(
            "A rolling (segmented) student needs the consumed caption chunk (frame_start, frame_end, seed) to build its prompt "
            "schedule and caption receipt (RF-032-4 T4c-A)."
        )
    if not per_view_captions:
        # Legacy formats ``[chunk.prompt] * num_views`` per camera through ``per_view_prompt_data`` on this layout (SIM:412-417);
        # the route's prep holds only the merged sample tokens. Declared narrowing (F14, 2026-10-30), lifted when the prep receives
        # the raw chunk prompt and the sample's templates (C's segment-split helper).
        raise NotImplementedError(
            "A rolling (segmented) multiview student on the merged-prompt layout is not on the standalone route (RF-032-4 F14): "
            "legacy tokenises the chunk prompt per camera through per_view_prompt_data; use per-view captions."
        )
    frame_start, frame_end = int(caption_chunk["frame_start"]), int(caption_chunk["frame_end"])
    if frame_end <= frame_start:
        raise ValueError(f"The caption chunk must span at least one frame, got [{frame_start}, {frame_end}).")
    segments = caption_chunk.get("segments")
    if segments is None:
        spans = [(0, int(num_frames), cond_text_tokens)]
        metadata = [
            {
                "frame_range": [0, int(num_frames) - 1],
                "source_frame_range": [frame_start, frame_end - 1],
                "prompt": prompt,
                "seed": caption_chunk["seed"],
            }
        ]
    else:
        if tokenize is None:
            raise ValueError("The prompt segments of a rolling (segmented) student need the prep's caption tokenizer.")
        spans = [
            (int(segment["frame_start"]), int(segment["frame_end"]), tokenize(list(segment["captions"])))
            for segment in segments
        ]
        metadata = [
            {
                "frame_range": [int(segment["frame_start"]), int(segment["frame_end"]) - 1],
                "source_frame_range": list(segment["source_frame_range"]),
                "prompt": list(segment["captions"]),
                "seed": caption_chunk["seed"],
            }
            for segment in segments
        ]
    per_view: list[list[RollingPromptSegment]] = [[] for _ in range(num_views)]
    for start, stop, tokenized in spans:
        if len(tokenized) != num_views:
            raise ValueError("Rolling prompt tokenization must preserve the input camera order.")
        for view_segments, tokens in zip(per_view, tokenized, strict=True):
            view_segments.append(RollingPromptSegment(start, stop, tuple(int(token) for token in tokens)))
    views = tuple(tuple(view_segments) for view_segments in per_view)
    config = pipeline.config
    schedule = RollingPromptSchedule(
        fps=float(fps),
        num_frames=int(num_frames),
        views=views,
        sink_tokens=int(config.rolling_text_sink_tokens),
        special_tokens=dict(pipeline.llm_special_tokens),
        context_before=int(config.rolling_prompt_context_before),
        context_after=int(config.rolling_prompt_context_after),
        media_text_extent=config.rolling_media_text_extent,
    )
    return schedule, metadata

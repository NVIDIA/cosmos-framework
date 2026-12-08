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

"""The multiview caption-chunk loop on the standalone route (RF-032-4 A2; task_records/RF-032-4.md section 42.2).

The original ``_generate_multiview_caption_chunks`` (``packages/cosmos3/cosmos3/inference.py:1783-1901`` at T f29a23915ed) drives
the caption chunks of one multiview sample one after another and its bidirectional driver ``_generate_multiview_caption_chunks_batch``
(:3804-3951) stitches them: chunk 0 is generated on the request's own conditioning; every later chunk opens on the previous chunk's
last ``min(num_conditional_frames or 1, chunk_frame_count)`` decoded frames per camera, re-quantised to uint8 (:1838-1843,
``generated_multiview_condition_frames``), with the seed ``base_seed + chunk.index`` (:1869), the chunk's caption and its window of
the control source loaded once for ``max(frame_end)`` (:1811-1818, :1845-1851); the decoded chunk is split per camera and the chunks
after the first drop their fed-back prefix (:1877-1884), the padded control windows likewise (:1885-1889); the per-camera streams are
concatenated along time and then camera-major (:3905-3911), the control streams become one camera-major clip (:3926-3932), and the
saved record lists every chunk (:1890-1900) with the chunk texts joined by blank lines as its caption and guardrail text (:3916-3925).

This module is that loop above the shared executor, in the shape of ``transfer_chunking`` (T3): the per-chunk entries come from
``preprocessing.multiview_entries.caption_chunk_entries`` (chunk 0's are the inferencer's, byte-identical to the one-chunk path), the
executor is reached only through the ``generate_latents`` callable and the per-camera decode through ``decode_batch``
(``postprocessing.multiview_outputs.decode_camera_major_batch`` bound to the pipeline), so the module imports no ``cosmos_framework.trainer``
name (layer rule). Only the seed, the captions and the ``control`` / ``multiview`` entries change between the calls of one sample;
the geometry, solver and CFG options are the inferencer's chunk-0 options; a finished chunk's entries are dropped as the
original's chunk batch was (:3838-3881), only the assembled CPU output and manifest entries survive. One chunk degenerates to the one-chunk path (the original
ran its loop for one chunk too), so every caption-path sample takes this loop. Camera pose per chunk (:1852-1862, :3842-3846) is not
on this route (camera pose refused, RF-032-MV D-rulings); the per-chunk ``--debug`` input dumps (:3858-3863) are not written (the
route's caption path writes none).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import torch

from cosmos_framework.data.generator.processors.multiview import (
    generated_multiview_condition_frames,
    iter_multiview_video_by_view,
)
from cosmos_framework.inference.postprocessing.multiview_outputs import caption_chunks_guardrail_text
from cosmos_framework.inference.preprocessing import multiview_entries
from cosmos_framework.inference.preprocessing.multiview_entries import MultiviewEntries
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs

GenerateLatentsFn = Callable[..., Sequence[torch.Tensor]]
"""``generate_latents(prompts, **options)``: the executor's latents, one per prompt (``MoTPipelineExecutor.generate_latents``)."""
DecodeBatchFn = Callable[[Sequence[torch.Tensor], Sequence[MultiviewEntries]], Sequence[torch.Tensor]]
"""``decode_batch(latents, entries)``: every sample's per-camera decode, ``[1,3,V*F,H,W]`` in ``[0, 1]`` on the CPU
(``multiview_outputs.decode_camera_major_batch`` bound to the pipeline: a replica-wide collective, so it runs on every rank)."""


@dataclasses.dataclass(frozen=True)
class MultiviewChunkOutput:
    """What the original's driver handed its saver (inference.py:3905-3951)."""

    vision: torch.Tensor
    """``[3,V*F_total,H,W]`` float in ``[0, 1]`` on the CPU: the per-camera streams concatenated along time, then camera-major."""
    control: torch.Tensor | None
    """``[1,3,V*F_total,H,W]`` uint8 camera-major -- the stitched padded control windows; ``None`` without a transfer hint."""
    total_frames: int
    """Frames per camera after stitching: ``F + (K - 1) * (F - n)`` for ``K`` chunks of ``F`` frames and ``n`` feedback frames."""
    caption_chunks: list[dict[str, Any]]
    """The ``sample_outputs.json`` ``caption_chunks`` entries, one per chunk in order (:1890-1900)."""
    guardrail_text: str
    """The chunk texts joined by blank lines (:3916-3925)."""


def feedback_frame_count(entries: MultiviewEntries) -> int:
    """:1839 ``min(num_feedback_frames, chunk_frame_count)``: the frames a later chunk opens on and then drops."""
    if entries.plan is None:
        raise ValueError("The caption-chunk loop needs the chunk plan of a load_caption_from_data sample.")
    return min(int(entries.plan.num_feedback_frames), int(entries.plan.frames_per_view))


def chunk_options(
    entries: MultiviewEntries, options: dict[str, Any], *, caption_key: str
) -> tuple[list[str], dict[str, Any]]:
    """The chunk's captions and executor options: the inferencer's options with the chunk's seed (:1869), negative captions,
    ``multiview=`` entry and, for a transfer request, ``control=`` entry (the original rebuilt the whole batch per chunk, :3847-3857)."""
    captions = [str(caption) for caption in entries.prompt_data[caption_key]]
    negatives = entries.prompt_data.get("neg_" + caption_key)
    chunk = {
        **options,
        "seed": [entries.sample.seed],
        "negative_prompts": None if negatives is None else [str(negative) for negative in negatives],
        "multiview": [entries.multiview],
    }
    if entries.control is not None:
        chunk["control"] = [entries.control]
    return captions, chunk


def _copy_chunk_views(
    views: list[torch.Tensor],  # each [3,F,H,W]
    destination: torch.Tensor,  # [3,V*F_total,H,W]
    *,
    total_frames: int,
    output_start: int,
    keep_start: int,
) -> None:
    """Write a chunk directly into the final camera-major buffer, dropping its feedback prefix."""
    destinations = iter_multiview_video_by_view(
        destination, sample_n_views=len(views), num_video_frames_per_view=total_frames
    )  # iterator[[3,F_total,H,W]]
    for source, target in zip(views, destinations, strict=True):
        if source.shape[:1] + source.shape[2:] != target.shape[:1] + target.shape[2:] or source.dtype != target.dtype:
            raise ValueError(
                "Caption chunks must have matching channels, spatial dimensions and dtype, "
                f"got source={tuple(source.shape)} {source.dtype}, destination={tuple(target.shape)} {target.dtype}."
            )
        kept_frames = source.shape[1] - keep_start
        target[:, output_start : output_start + kept_frames].copy_(source[:, keep_start:])  # [3,F_keep,H,W]


def generate_caption_chunks(
    generate_latents: GenerateLatentsFn,
    decode_batch: DecodeBatchFn,
    entries: MultiviewEntries,
    options: dict[str, Any],
    *,
    sample: OmniSampleArgs,
    prompt_port: Any,
    device: Any,
) -> MultiviewChunkOutput:
    """Run the original's chunk loop (inference.py:1783-1901, :3838-3951) through ``generate_latents`` / ``decode_batch``.

    ``entries`` are chunk 0's (the inferencer's); ``options`` its executor options (``seed`` = the request seed, ``multiview`` /
    ``control`` = chunk 0's entries); ``sample`` the request sample every chunk sample derives from (:1863-1872).
    """
    plan = entries.plan
    if plan is None:
        raise ValueError("The caption-chunk loop needs the chunk plan of a load_caption_from_data sample.")
    assert sample.multiview is not None
    caption_key = prompt_port.input_caption_key
    num_views = int(entries.inputs.num_views)
    frames_per_view = int(plan.frames_per_view)
    num_chunks = len(plan.chunks)
    feedback_frames = feedback_frame_count(entries)
    total_frames = frames_per_view + (num_chunks - 1) * (frames_per_view - feedback_frames)
    full_vision: torch.Tensor | None = None  # [3,V*F_total,H,W]
    control: torch.Tensor | None = None  # [1,3,V*F_total,H,W]
    output_start = 0
    caption_chunks: list[dict[str, Any]] = []
    condition_frames: list[torch.Tensor | None] | None = None  # each [3,F_feedback,H,W] uint8
    for chunk_position, chunk in enumerate(plan.chunks):
        if condition_frames is None:
            current = entries  # chunk 0: the request's own conditioning (:1835-1837)
            keep_start = 0
        else:
            # :1838-1843: the previous chunk's last n decoded frames per camera, re-quantised, are the clean frames [0, n)
            keep_start = feedback_frames
            current = multiview_entries.caption_chunk_entries(
                sample,
                prompt_port,
                chunk,
                condition_frames=condition_frames,
                condition_frame_indexes=list(range(keep_start)),
                plan=plan,
                device=device,
            )
            # The new entry owns its materialized conditioning; release the temporary uint8 feedback before generation.
            condition_frames = None
        if current.chunk is None or int(current.chunk.index) != int(chunk.index):
            raise ValueError("The caption-chunk loop's entries do not belong to the chunk being generated.")
        captions, current_options = chunk_options(current, options, caption_key=caption_key)
        # :3864-3881: one generation on the chunk's batch, decoded per camera on every rank, assembled on the CPU in [0, 1]
        latents = generate_latents(captions, **current_options)
        decoded = list(decode_batch(list(latents), [current]))
        if len(decoded) != 1:
            raise ValueError(
                f"Multiview caption-chunk generation expected one decoded clip per chunk, got {len(decoded)}."
            )
        vision = decoded[0].detach().cpu()[0]  # [3,V*F,H,W]
        view_videos = list(
            iter_multiview_video_by_view(vision, sample_n_views=num_views, num_video_frames_per_view=frames_per_view)
        )  # list[[3,F,H,W]], views into the decode without a contiguous copy
        if full_vision is None:
            # One chunk is already the final camera-major clip. Multiple chunks allocate the final
            # buffer once, rather than retaining all decodes and concatenating them twice on every CP rank.
            full_vision = (
                vision
                if num_chunks == 1
                else vision.new_empty((vision.shape[0], num_views * total_frames, *vision.shape[2:]))
            )  # [3,V*F_total,H,W]
        if num_chunks > 1:
            _copy_chunk_views(
                view_videos, full_vision, total_frames=total_frames, output_start=output_start, keep_start=keep_start
            )
        if current.inputs.control is not None:
            # :1885-1889: the padded control windows -- the chunk's camera-major control item is exactly their concatenation
            # (multiview_sample_inputs: pad_multiview_view_video per camera, then build_camera_major_video), split back
            # as views and copied directly into the final buffer, with the same feedback prefix removed.
            chunk_control = current.inputs.control.detach().cpu()  # [1,3,V*F,H,W]
            control_views = list(
                iter_multiview_video_by_view(
                    chunk_control, sample_n_views=num_views, num_video_frames_per_view=frames_per_view
                )
            )  # list[[3,F,H,W]] uint8
            if control is None:
                control = (
                    chunk_control
                    if num_chunks == 1
                    else chunk_control.new_empty(
                        (1, chunk_control.shape[1], num_views * total_frames, *chunk_control.shape[3:])
                    )
                )  # [1,3,V*F_total,H,W]
            if num_chunks > 1:
                _copy_chunk_views(
                    control_views,
                    control[0],
                    total_frames=total_frames,
                    output_start=output_start,
                    keep_start=keep_start,
                )
            del chunk_control, control_views
        output_start += frames_per_view - keep_start
        # Quantize only the feedback tail before releasing this decode. Reading the stitched output's
        # tail would be wrong when the feedback prefix is longer than the chunk's newly kept suffix.
        condition_frames = (
            generated_multiview_condition_frames(view_videos, num_condition_frames=feedback_frames)
            if chunk_position + 1 < num_chunks
            else None
        )  # list[[3,F_feedback,H,W]] uint8 or None
        del decoded, vision, view_videos, latents, current_options
        if current.manifest is None:
            raise ValueError("A caption chunk's entries carry its sample_outputs.json entry.")
        caption_chunks.append(current.manifest)  # :1891-1900
        # The original's chunk batch (the camera-major items on the device) is a local of its ``generate_chunk`` callback and
        # dies when it returns (:3838-3881); only the assembled CPU output, quantized feedback and manifest dicts survive an
        # iteration (:1877-1900). Drop this chunk's entries here for the same lifetime (chunk 0's stay the inferencer's, as on the
        # one-chunk path), so a long request does not accumulate every chunk's target / control tensors (Greptile P2, tracked change).
        del current
    assert full_vision is not None  # A caption plan always has at least one chunk.
    return MultiviewChunkOutput(
        vision=full_vision,
        control=control,
        total_frames=total_frames,
        caption_chunks=caption_chunks,
        guardrail_text=caption_chunks_guardrail_text(plan.chunks, per_view_captions=plan.per_view_captions),
    )

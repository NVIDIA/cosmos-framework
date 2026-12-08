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

"""The caption-chunk loop of a causal multiview student without segmented prompts (tracked change follow-up, item 3c).

Legacy's causal entry (``projects/cosmos3/cosmos3/scripts/inference_simulation.py:275-386`` at 2cb149ac10a, ``generate_sample``)
sends a segmented student to one rolling sample over every kept caption chunk (:287; the route's ``multiview_rolling_entries``) and
every other student through ``_generate_multiview_caption_chunks`` (``packages/cosmos3/cosmos3/inference.py:2017-2132``) around the
causal chunk generator: chunk 0 is generated on the request's own conditioning; every later chunk opens on the previous chunk's last
``min(num_conditional_frames or 1, chunk_frame_count)`` decoded frames per camera, re-quantised to uint8, with the seed
``base_seed + chunk.index``, the chunk's camera captions and its window of the control source; each chunk is one causal sample decoded
frame by frame in its own cached-decoder scope (``generate_rgb_chunk`` :242-274); the chunks after the first drop their fed-back
prefix, the per-camera streams are concatenated along time, and the receipt lists one ``{frame_range, prompt, seed}`` entry per chunk
(:361-367) next to one ``*_latent`` entry per chunk of a ``save_latents`` sample (:359-360). No ``rolling_prompt`` receipt is written.

This module is that loop above the Interactive driver, in the shape of ``pipelines/multiview_chunking`` (the bidirectional twin): the
per-chunk entries come from ``preprocessing.multiview_entries.caption_chunk_entries``, the driver is reached through the ``admit`` /
``iter_frames`` callables of the dispatch (``ar_requests.admit_ar_request`` / ``ar_video.iter_ar_video``), the decode and the save are
the causal multiview writer's (``postprocessing.ar_multiview_outputs``). One chunk degenerates to one causal sample (the original ran
its loop for one chunk too). Both per-view captions and the merged-prompt layout use the same feedback loop; receipts retain their respective caption shape.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.data.generator.processors.multiview import (
    generated_multiview_condition_frames,
    split_multiview_video_by_view,
)
from cosmos_framework.inference.pipelines.interactive.ar_video import AR_MULTIVIEW_META_KEY
from cosmos_framework.inference.pipelines.multiview_chunking import feedback_frame_count
from cosmos_framework.inference.postprocessing.ar_multiview_outputs import (
    ARMultiviewDecoder,
    save_causal_multiview_outputs,
)
from cosmos_framework.inference.preprocessing import multiview_entries
from cosmos_framework.inference.preprocessing.multiview_entries import MultiviewEntries


def run_caption_chunks(
    sample: Any,
    entries: MultiviewEntries,
    *,
    admit: Callable[[MultiviewEntries], Any],
    iter_frames: Callable[[Any], Iterable[Mapping[str, Any]]],
    decode: Callable[[torch.Tensor], torch.Tensor],
    cached_decoder: Callable[[], AbstractContextManager[Any]],
    prompt_port: Any,
    device: Any,
    writer: bool,
    content: dict[str, Any] | None = None,
    run_text_guardrail: Callable[[str, str], None] | None = None,
    partitioner: Any = None,
    output_range: str = "[-1,1]",
) -> list[Path]:
    """Generate every kept caption chunk as one causal sample and save the stitched per-camera videos (SIM:275-386, :688-786).

    ``sample`` is the request sample every chunk sample derives from, ``entries`` chunk 0's (the inferencer's); ``admit`` turns a
    chunk's entries into its ``ARRequest`` (the chunk sample's seed, guidance, steps), ``iter_frames`` runs the driver on it. Every
    rank generates and decodes; the writing rank saves and returns the files. ``output_range`` is the active decoder's declared
    range (SIM:195).
    """
    plan = entries.plan
    if plan is None:
        raise ValueError("The causal caption-chunk loop needs the chunk plan of a load_caption_from_data sample.")
    num_views = int(entries.inputs.num_views)
    frames_per_view = int(plan.frames_per_view)
    save_latents = bool(getattr(sample, "save_latents", False))
    streams: list[list[torch.Tensor]] = [[] for _ in range(num_views)]
    metadata: list[dict[str, Any]] = []
    chunk_latents: list[dict[str, torch.Tensor]] = []
    previous_view_videos: list[torch.Tensor] | None = None
    for chunk in plan.chunks:
        if previous_view_videos is None:
            current = entries  # chunk 0: the request's own conditioning (LP:2069-2071)
            keep_start = 0
        else:
            # LP:2072-2077: the previous chunk's last n decoded frames per camera, re-quantised, are the clean frames [0, n)
            keep_start = feedback_frame_count(entries)
            current = multiview_entries.caption_chunk_entries(
                sample,
                prompt_port,
                chunk,
                condition_frames=generated_multiview_condition_frames(
                    previous_view_videos, num_condition_frames=keep_start
                ),
                condition_frame_indexes=list(range(keep_start)),
                plan=plan,
                device=device,
            )
        if current.chunk is None or int(current.chunk.index) != int(chunk.index):
            raise ValueError("The causal caption-chunk loop's entries do not belong to the chunk being generated.")
        request = admit(current)
        # SIM:250 -- a fresh decoder cache per chunk, around the chunk's whole generation
        with cached_decoder():
            decoder = ARMultiviewDecoder(
                decode=decode,
                num_views=num_views,
                output_range=output_range,
                partitioner=partitioner,
                save_latents=save_latents and writer,
            )
            video = decoder.consume(
                payload for payload in iter_frames(request) if AR_MULTIVIEW_META_KEY not in payload
            )  # [1,3,V*F,H,W]
        view_videos = split_multiview_video_by_view(
            video.detach().cpu()[0], sample_n_views=num_views, num_video_frames_per_view=frames_per_view
        )  # list[[3,F,H,W]]
        for stream, view_video in zip(streams, view_videos, strict=True):
            stream.append(view_video[:, keep_start:])  # LP:2114-2116 [3,F_keep,H,W]
        previous_view_videos = view_videos
        if save_latents and writer:
            chunk_latents.append({"vision_latent": decoder.vision_latent})  # SIM:359-360
        # SIM:361-367 -- ``data[input_caption_key][0]`` is the chunk's formatted camera captions on this layout (:190)
        metadata.append(
            {
                "frame_range": [int(chunk.frame_start), int(chunk.frame_end) - 1],
                "prompt": (
                    list(current.captions.captions)
                    if current.captions is not None
                    else current.prompt_data[prompt_port.input_caption_key][0]
                ),
                "seed": current.sample.seed,
            }
        )
        # the chunk's camera-major items die with the iteration, as the original's chunk batch did (pipelines/multiview_chunking)
        del current, request
    if not writer:
        return []
    outputs = save_causal_multiview_outputs(
        sample,
        videos=[torch.cat(stream, dim=1).contiguous() for stream in streams],  # SIM:381 list[[3,F_total,H,W]]
        caption_chunks=metadata,
        rolling_prompt=None,
        run_text_guardrail=run_text_guardrail,
        latents=chunk_latents if save_latents else None,
    )
    if content is not None:
        content.update(outputs.outputs[0].content)
    return list(outputs.outputs[0].files)

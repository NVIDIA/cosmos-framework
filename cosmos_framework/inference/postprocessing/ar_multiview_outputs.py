# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Decode and save of the causal multiview (Sim-Auto) AR route (RF-032-4 T4c-A4).

Moved from main T: ``_prepare_ar_vision_chunk_for_decode`` / ``_assemble_decoded_ar_vision_chunks``
(``packages/cosmos3/cosmos3/inference.py:224-279``, IDENTICAL), ``_decode_rgb`` / ``_decode_rgb_stream_chunk`` and the decode cadence
of ``generate_rgb_chunk`` (``projects/cosmos3/cosmos3/scripts/inference_simulation.py:193-274``), the ``rolling_prompt`` receipt of
``generate_rolling_sample`` (:536-559) and the RGB arm of ``save_causal_multiview_outputs`` (:688-786). The original decoded every
logical latent frame the AR loop yielded (``[1,C,V,H,W]`` -> a ``[V,C,1,H,W]`` view batch) under the tokenizer's cached decoder,
concatenated the decoded chunks per view, restored the camera-major layout, split the clip per camera and saved one
``vision_view{ii:02d}_{camera}`` video per camera next to ``sample_args.json`` / ``caption_chunks.json`` / ``rolling_prompt.json``.

Declared adaptations (task record RF-032-4 section 29.4):
- O1 ``model.decode`` / ``model.tokenizer_vision_gen.get_output_range()`` are the ``decode`` callable and ``output_range`` the caller
  passes (the inferencer's, as ``ar_outputs.run``); the cached-decoder scope is the dispatch's (``ar_dispatch.py:100``), as for the
  single-view loops.
- O2 the per-rank save transaction (``_save_outputs_transactionally``, the replica partitioner's staging) is the single-writer
  ``writer`` gate of ``ar_outputs.run``; the partitioned decode arm (``WorkUnit`` over ``replica_partitioner``) is kept verbatim and
  inert at group size 1 (P-4).
- O3 the caption-chunk metadata and the prompt schedule come from the prepared request (Area A's prep arm / C's admission) instead of
  the entry's local variables; the LiDAR arm (``lidar.pt``, surround preview) is ``ar_multiview_joint_outputs``. ``save_latents``
  (:266-270, :545, :743-750) keeps every yielded view batch on the host and writes ``latents.pt`` -- one ``{"vision_latent"}`` entry,
  ``[1,C,V*T,h,w]`` -- before the json receipts, as the original.
- O4 the text guardrail over the consumed prompts (:822-825) is the caller's callable; none when guardrails are off.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.replica_partition import WorkUnit
from cosmos_framework.data.generator.processors.multiview import (
    iter_multiview_video_by_view,
    require_multiview_tensor_by_view,
    safe_multiview_camera_name,
)

# The Interactive driver is not part of the public release; the entry metadata key it defines is spelled out here.
AR_MULTIVIEW_META_KEY = "multiview_meta"
from cosmos_framework.inference.postprocessing.media import _save_vision
from cosmos_framework.inference.postprocessing.multiview_outputs import save_thread_budget
from cosmos_framework.inference.preprocessing.requests import SampleOutput, SampleOutputs


def _prepare_ar_vision_chunk_for_decode(
    vision_latent: torch.Tensor,
    *,
    sample_n_views: int | None,
) -> torch.Tensor:  # vision_latent: [B,C,T,H,W], returns [B,C,T,H,W] or [V,C,T_view,H,W]
    """Turn a camera-major AR chunk into a view batch for independent streaming decode."""
    if sample_n_views is None:
        return vision_latent
    if sample_n_views < 1:
        raise ValueError(f"sample_n_views must be positive, got {sample_n_views}.")
    if vision_latent.ndim != 5:
        raise ValueError(f"AR vision chunks must have rank 5, got shape {tuple(vision_latent.shape)}.")
    if vision_latent.shape[0] != 1:
        raise ValueError(
            "Multiview transfer autoregressive decode requires batch_size=1 before views become decode batch rows, "
            f"got shape {tuple(vision_latent.shape)}."
        )
    flat_latent_frames = int(vision_latent.shape[2])
    if flat_latent_frames % sample_n_views != 0:
        raise ValueError(
            f"Camera-major AR chunk length {flat_latent_frames} is not divisible by {sample_n_views} views."
        )
    latent_frames_per_view = flat_latent_frames // sample_n_views
    return require_multiview_tensor_by_view(  # [V,C,T_view,H,W]
        vision_latent,
        sample_n_views,
        latent_frames_per_view,
    )


def _assemble_decoded_ar_vision_chunks(
    decoded_vision_chunks: list[torch.Tensor],
    *,
    sample_n_views: int | None,
) -> torch.Tensor:  # chunks: list[[B_or_V,C,F_chunk,H,W]], returns [B,C,F,H,W]
    """Concatenate streaming decode chunks per view, then restore camera-major layout."""
    if not decoded_vision_chunks:
        raise RuntimeError("Autoregressive generation produced no decoded vision chunks.")
    decoded_by_stream = torch.cat(decoded_vision_chunks, dim=2)  # [B_or_V,C,F,H,W]
    if sample_n_views is None:
        return decoded_by_stream
    if decoded_by_stream.shape[0] != sample_n_views:
        raise ValueError(
            f"Expected one decoded stream per view, got {decoded_by_stream.shape[0]} streams for "
            f"sample_n_views={sample_n_views}."
        )
    decoded_camera_major = decoded_by_stream.permute(1, 0, 2, 3, 4).contiguous()  # [C,V,F,H,W]
    return decoded_camera_major.reshape(  # [1,C,V*F,H,W]
        1,
        decoded_camera_major.shape[0],
        sample_n_views * decoded_camera_major.shape[2],
        decoded_camera_major.shape[3],
        decoded_camera_major.shape[4],
    )


def _decode_rgb(
    decode: Callable[[torch.Tensor], torch.Tensor], latent: torch.Tensor, *, output_range: str
) -> torch.Tensor:  # [B,C,T,H,W] -> [B,3,F,H,W]
    video = decode(latent)  # [B,3,F,H,W]  (O1)
    if output_range == "[-1,1]":
        return ((1 + video) / 2).clamp(0, 1)  # [B,3,F,H,W]
    if output_range == "[0,1]":
        return video  # [B,3,F,H,W]
    raise ValueError(f"Unsupported decoder output range: {output_range}")


def _decode_rgb_stream_chunk(
    decode: Callable[[torch.Tensor], torch.Tensor],
    latent: torch.Tensor,  # [V,C,T_chunk,h,w]
    *,
    output_range: str,
    partitioner: Any = None,
) -> torch.Tensor:  # [V,3,F_chunk,H,W], on CPU
    """Decode stable rank-local camera batches, retaining their temporal decoder state.

    Rank r owns views r, r + replica_size, ... for every chunk in the enclosing
    cached-decoder scope. One batched decode per rank keeps each camera's state
    in the same batch slot; sequential per-camera calls would mix decoder caches.
    Broadcast complete outputs for callers that condition subsequent caption
    segments on decoded RGB. Host output storage therefore remains replicated.
    """
    if partitioner is None or partitioner.group_size == 1:
        return _decode_rgb(decode, latent, output_range=output_range).cpu()  # [V,3,F_chunk,H,W]

    num_views = latent.shape[0]
    stride = partitioner.group_size
    decoded: torch.Tensor | None = None  # [V,3,F_chunk,H,W]

    def decode_batch(owner: int) -> torch.Tensor:  # [V_local,3,F_chunk,H,W]
        local_latent = latent[owner::stride].contiguous()  # [V_local,C,T_chunk,h,w]
        return _decode_rgb(decode, local_latent, output_range=output_range)  # [V_local,3,F_chunk,H,W]

    def collect(owner: int, video: torch.Tensor) -> None:  # video: [V_local,3,F_chunk,H,W]
        nonlocal decoded
        if decoded is None:
            decoded = torch.empty((num_views, *video.shape[1:]), dtype=video.dtype, device="cpu")  # [V,3,F_chunk,H,W]
        decoded[owner::stride].copy_(video)  # [V_local,3,F_chunk,H,W]

    # Unit r runs on replica rank r. Ranks beyond the camera count only receive;
    # they must not call the decoder with an empty batch or alter its cache.
    units = [WorkUnit(run=partial(decode_batch, owner)) for owner in range(min(num_views, stride))]
    partitioner.run(units, collect_on=None, on_collected=collect, label="streaming RGB decode")
    assert decoded is not None
    return decoded


def decode_rgb_chunk(
    decode: Callable[[torch.Tensor], torch.Tensor],
    latent: torch.Tensor,  # [1,C,V*T,h,w]
    *,
    num_views: int,
    output_range: str,
    partitioner: Any = None,
) -> torch.Tensor:  # CPU [V,3,F,H,W] in [0,1]
    """Decode a camera-major AR chunk while retaining each view's causal state.

    The caller owns the cached-decoder scope. All views are decoded together
    in stable batch slots so their temporal histories remain independent.
    With a ``ReplicaPartitioner`` of several ranks, every rank of its group must
    call this with the same chunk: rank r decodes views r, r + n, ... and every
    rank receives every view.
    """
    per_view = _prepare_ar_vision_chunk_for_decode(latent, sample_n_views=num_views)
    return _decode_rgb_stream_chunk(decode, per_view, output_range=output_range, partitioner=partitioner)


class ARMultiviewDecoder:
    """The decode cadence of ``generate_rgb_chunk`` (:242-274): every yielded logical latent frame becomes a view batch, is decoded
    under the caller's cached-decoder scope and collected per view; ``finish`` restores the camera-major clip. ``save_latents``
    (:266-270) also keeps each view batch on the host for :attr:`vision_latent`."""

    def __init__(
        self,
        *,
        decode: Callable[[torch.Tensor], torch.Tensor],
        num_views: int,
        output_range: str = "[-1,1]",
        partitioner: Any = None,
        save_latents: bool = False,
    ) -> None:
        if num_views < 1:
            raise ValueError(f"num_views must be positive, got {num_views}.")
        self._decode = decode
        self._num_views = num_views
        self._output_range = output_range
        self._partitioner = partitioner
        self._save_latents = save_latents
        self._decoded: list[torch.Tensor] = []  # list[[V,3,F_chunk,H,W]]
        self._latents: list[torch.Tensor] = []  # list[[V,C,T_chunk,h,w]]

    def consume(self, frames: Iterable[Mapping[str, Any]]) -> torch.Tensor:  # [1,3,V*F,H,W] in [0, 1], on the CPU
        for output in frames:
            latent = _prepare_ar_vision_chunk_for_decode(
                output["vision"], sample_n_views=self._num_views
            )  # [V,C,T_chunk,h,w]
            self._decoded.append(
                _decode_rgb_stream_chunk(
                    self._decode, latent, output_range=self._output_range, partitioner=self._partitioner
                )
            )  # [V,3,F_chunk,H,W]
            if self._save_latents:
                self._latents.append(latent.detach().cpu())  # [V,C,T_chunk,h,w]
        return _assemble_decoded_ar_vision_chunks(self._decoded, sample_n_views=self._num_views)  # [1,3,V*F,H,W]

    @property
    def vision_latent(self) -> torch.Tensor:  # [1,C,V*T,h,w], on the CPU
        """The consumed latent clip in the camera-major layout (``result["vision_latent"]``, :270)."""
        return _assemble_decoded_ar_vision_chunks(self._latents, sample_n_views=self._num_views)  # [1,C,V*T,h,w]


def rolling_prompt_receipt(
    schedule: Any, *, num_frames: int, fps: float, caption_chunks: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The ``rolling_prompt`` receipt of ``generate_rolling_sample`` (:536-559 with :470-478): the consumed source window is the
    requested horizon clipped to the last consumed caption span, which the caption-chunk metadata records per segment."""
    if not caption_chunks:
        raise ValueError("The rolling prompt receipt needs the consumed caption-chunk metadata.")
    source_start = int(caption_chunks[0]["source_frame_range"][0])
    source_end = min(source_start + int(num_frames), int(caption_chunks[-1]["source_frame_range"][1]) + 1)
    return {
        "policy": "segmented",
        "num_frames": int(num_frames),
        "fps": fps,
        "source_frame_range": [source_start, source_end - 1],
        "prompt_repeat": False,
        "control_repeat": False,
        "sink_tokens": schedule.sink_tokens,
        "context_before": schedule.context_before,
        "context_after": schedule.context_after,
        "media_text_extent": schedule.fixed_text_extent,
    }


def save_latents_file(latents: Sequence[Mapping[str, torch.Tensor]], output_dir: Path) -> Path:
    """``latents.pt`` of a ``save_latents`` sample (:743-750): the per-caption-chunk ``*_latent`` tensors, as the original's list."""
    path = output_dir / "latents.pt"
    torch.save([dict(chunk) for chunk in latents], path)
    return path


def save_causal_multiview_outputs(
    sample: Any,
    *,
    videos: Sequence[torch.Tensor],  # one [3,F,H,W] clip per camera, in [0, 1]
    caption_chunks: Sequence[Mapping[str, Any]],
    rolling_prompt: Mapping[str, Any] | None,
    run_text_guardrail: Callable[[str, str], None] | None = None,
    latents: Sequence[Mapping[str, torch.Tensor]] | None = None,
) -> SampleOutputs:
    """The RGB arm of ``save_causal_multiview_outputs`` (:688-786) on the writing rank: one ``vision_view{ii}_{camera}`` video per
    camera, ``latents.pt`` for a ``save_latents`` sample (:743-750), the ``sample_args.json`` / ``caption_chunks.json`` /
    ``rolling_prompt.json`` receipts, and the manifest content (``multiview_cameras``, ``vision_files_by_camera``,
    ``caption_chunks``, ``rolling_prompt``)."""
    assert sample.multiview is not None and sample.output_dir is not None
    output_dir: Path = sample.output_dir
    cameras = list(sample.multiview.camera_keys)
    if len(videos) != len(cameras):
        raise ValueError(f"Expected one generated clip per camera ({len(cameras)}), got {len(videos)}.")
    if (
        run_text_guardrail is not None
    ):  # :822-825 -- the actual formatted captions the sampler consumed, every camera and segment
        for chunk in caption_chunks:
            prompts = chunk["prompt"]
            for prompt in [prompts] if isinstance(prompts, str) else prompts:
                run_text_guardrail(str(output_dir), str(prompt))
    fps = sample.multiview.output_fps or sample.fps
    # F15: inference_simulation.py:699-708 runs the camera jobs through _run_multiview_video_save_jobs, whose budget
    # (inference.py:3261, :553) sets x264's `-threads` from the camera count; the Stage-0 saver (multiview_outputs) does the same
    _, encoder_threads = save_thread_budget(len(cameras))
    files: list[Path] = []
    written: dict[str, list[str]] = {}
    for index, (camera, view) in enumerate(zip(cameras, videos, strict=True)):
        output_file = output_dir / f"vision_{safe_multiview_camera_name(camera, index)}{sample.vision_extension}"
        paths = _save_vision(
            view.detach().cpu(), output_file, fps=fps, sample_args=sample, encoder_threads=encoder_threads
        )
        written[camera] = [str(path) for path in paths]
        files.extend(paths)
    if latents is not None:
        files.append(save_latents_file(latents, output_dir))
    metadata = {
        "sample_args.json": sample.model_dump_json(indent=2),
        "caption_chunks.json": json.dumps(list(caption_chunks), indent=2),
    }
    if rolling_prompt is not None:
        metadata["rolling_prompt.json"] = json.dumps(dict(rolling_prompt), indent=2)
    for name, text in metadata.items():
        path = output_dir / name
        path.write_text(text)
        files.append(path)
    content: dict[str, Any] = {
        "multiview_cameras": cameras,
        "vision_files_by_camera": written,
        "caption_chunks": list(caption_chunks),
    }
    if rolling_prompt is not None:
        content["rolling_prompt"] = dict(rolling_prompt)
    return SampleOutputs(args=sample.model_dump(mode="json"), outputs=[SampleOutput(content=content, files=files)])


def run(
    request: Any,
    *,
    frames: Iterable[Mapping[str, Any]],
    decode: Callable[[torch.Tensor], torch.Tensor],
    writer: bool,
    caption_chunks: Sequence[Mapping[str, Any]] | None = None,
    rolling_prompt_schedule: Any | None = None,
    output_range: str = "[-1,1]",
    content: dict[str, Any] | None = None,
    run_text_guardrail: Callable[[str, str], None] | None = None,
    partitioner: Any = None,
) -> list[Path]:
    """Decode, split per camera and save one admitted causal multiview ``ARRequest`` (the multiview twin of ``ar_outputs.run``):
    every rank decodes, the writing rank saves; ``content`` receives the manifest keys the original published. The caption-chunk
    metadata and the prompt schedule come either as keywords or from the entry's leading :data:`AR_MULTIVIEW_META_KEY` payload
    (``iter_ar_video`` yields it first for a multiview request; the dispatch never holds the prep)."""
    sample = request.sample
    num_views = len(sample.multiview.views)
    frames = iter(frames)
    first = next(frames, None)
    if isinstance(first, Mapping) and AR_MULTIVIEW_META_KEY in first:  # the entry's leading metadata payload
        meta = first[AR_MULTIVIEW_META_KEY]
        caption_chunks = meta.get("caption_chunks") if caption_chunks is None else caption_chunks
        rolling_prompt_schedule = (
            meta.get("rolling_prompt_schedule") if rolling_prompt_schedule is None else rolling_prompt_schedule
        )
        first = None
    if first is None:
        first = next(frames, None)
    frames = frames if first is None else itertools.chain([first], frames)
    if caption_chunks is None:
        raise ValueError(
            "The causal multiview outputs need the consumed caption-chunk metadata (prep / leading payload)."
        )
    save_latents = bool(getattr(sample, "save_latents", False))
    decoder = ARMultiviewDecoder(
        decode=decode,
        num_views=num_views,
        output_range=output_range,
        partitioner=partitioner,
        save_latents=save_latents and writer,
    )
    video = decoder.consume(frames)  # [1,3,V*F,H,W]
    if not writer:
        return []
    videos = list(
        iter_multiview_video_by_view(
            video[0], sample_n_views=num_views, num_video_frames_per_view=int(request.total_frames)
        )
    )  # list[[3,F,H,W]]  (:548-550)
    rolling_prompt = (
        rolling_prompt_receipt(
            rolling_prompt_schedule, num_frames=int(request.total_frames), fps=sample.fps, caption_chunks=caption_chunks
        )
        if rolling_prompt_schedule is not None
        else None
    )
    outputs = save_causal_multiview_outputs(
        sample,
        videos=videos,
        caption_chunks=caption_chunks,
        rolling_prompt=rolling_prompt,
        run_text_guardrail=run_text_guardrail,
        latents=[{"vision_latent": decoder.vision_latent}] if save_latents else None,
    )
    if content is not None:
        content.update(outputs.outputs[0].content)
    return list(outputs.outputs[0].files)

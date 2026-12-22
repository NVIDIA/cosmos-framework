# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Per-camera decode and the camera videos of one multiview sample (RF-032-MV MV4).

The original decodes a camera-major latent one camera at a time (``_decode_output_vision``, inference.py:3638-3689 ->
``decode_multiview_latent_per_view``, utils/multiview.py:247-270: each view's latent decoded on its own, normalized to
``[0, 1]`` (:3599-3610) and copied into a CPU-resident camera-major clip, ``assemble_on_cpu=True`` on the caption-chunk
path :3877) and saves one video per camera and artifact (``_save_multiview_sample`` :3298-3379 -> ``_save_multiview_view_video``
:3184-3207: ``{vision,control}_view{ii:02d}_{safe_camera_key}.mp4`` at ``multiview.output_fps or fps`` with
``video_save_quality``; the video guardrail per camera on the generated views only, :3217-3220; a uint8 control view saved
as it is, :3221-3229; the x264 thread count in-band from the rank's CPU budget, :324-334) and writes the manifest
(``multiview_cameras``, ``vision_files_by_camera``, ``control_files_by_camera``, ``caption_chunks``; :3362-3378).

What this module leaves out, as file-placement mechanics rather than output bytes (multiview_plan.md §3 D8): the
``ThreadPoolExecutor`` that encoded the per-camera files concurrently (the same files, written one after another here;
the encoder thread count the pool derived IS reproduced, it is in the files) and the sharded writes across a replica
(every rank writes nothing but the output rank, which writes every camera).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.data.generator.processors.multiview import (
    MultiviewDecode,
    decode_multiview_latent_per_view,
    iter_multiview_video_by_view,
    safe_multiview_camera_name,
)
from cosmos_framework.inference.postprocessing.debug_data import save_data
from cosmos_framework.inference.postprocessing.media import (
    _save_vision,
    decoded_vision_range,
    normalize_decoded_vision,
)
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs
from cosmos_framework.inference.preprocessing.requests import SampleOutput, SampleOutputs

# inference.py:308-316, :321-322
_MIN_ENCODER_THREADS = 2
_MAX_ENCODER_THREADS = 4


def decode_camera_major(
    decode: Callable[[torch.Tensor], torch.Tensor],
    latent: torch.Tensor,
    *,
    num_views: int,
    frames_per_view: int,
    partitioner: Any = None,
    output_range: str = "[-1,1]",
    collect_on: int | None = None,
) -> torch.Tensor | None:  # latent: [1,C,V*T_latent,h,w], returns [1,3,V*F,H,W] on the CPU in [0, 1]
    """Decode the camera-major latent view by view, each view normalized to ``[0, 1]`` as the original's
    ``_decode_vision_latent`` did from the decoder's declared range (:3599-3610), assembled on the CPU (:3877)."""

    def decode_view(view_latent: torch.Tensor) -> torch.Tensor:  # [1,C,T_latent,h,w] -> [1,3,F,H,W]
        return normalize_decoded_vision(decode(view_latent), output_range)

    if collect_on is not None and partitioner is not None:
        camera = MultiviewDecode(decode_view, latent, num_views, frames_per_view, assemble_on_cpu=True)
        partitioner.run(camera.units, collect_on=collect_on, on_collected=camera.collect, label="multiview decode")
        return camera.result()
    return decode_multiview_latent_per_view(
        decode_view, latent, num_views, frames_per_view, assemble_on_cpu=True, partitioner=partitioner
    )


def decode_camera_major_batch(
    pipeline: Any, latents: Sequence[torch.Tensor], multiview_samples: Sequence[Any], *, writer_only: bool = False
) -> list[torch.Tensor]:
    """Decode every multiview sample of a batch per camera, on EVERY rank of the replica.

    legacy inference.py:3873-3880: ``_generate_one_shot_outputs(..., distribute_multiview_decode=True)`` ran on every
    replica rank, not only the writer; the partitioned per-view decode is a collective of the whole replica
    (processors/multiview.py:258 "requires every replica rank to call with the same views"), so the non-writer ranks
    decode too and discard the result (MV3-F1)."""
    partitioner = getattr(pipeline, "replica_partitioner", None)
    output_range = decoded_vision_range(pipeline)
    videos = [
        decode_camera_major(
            pipeline.decode,
            latent,
            num_views=entries.multiview["num_views"],
            frames_per_view=entries.multiview["frames_per_view"],
            partitioner=partitioner,
            output_range=output_range,
            collect_on=0 if writer_only and (entries.plan is None or len(entries.plan.chunks) == 1) else None,
        )
        for latent, entries in zip(latents, multiview_samples)
        if entries is not None
    ]
    return [video for video in videos if video is not None]


def _available_cpu_count() -> int:
    """inference.py:318-324: the CPUs this rank and its FFmpeg children may schedule on."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def save_thread_budget(num_jobs: int, *, cpu_count: int | None = None) -> tuple[int, int]:
    """inference.py:325-334: ``(workers, encoder_threads)`` -- the thread count is written into every file's x264
    header, so the budget is the original's even though the files are encoded one after another here."""
    affinity_cpu_count = _available_cpu_count() if cpu_count is None else max(1, cpu_count)
    minimum_encoder_threads = min(_MIN_ENCODER_THREADS, affinity_cpu_count)
    workers = max(1, min(num_jobs, affinity_cpu_count // minimum_encoder_threads))
    threads = min(_MAX_ENCODER_THREADS, max(minimum_encoder_threads, affinity_cpu_count // workers))
    return workers, threads


def save_multiview_sample(
    sample: OmniSampleArgs,
    *,
    vision: torch.Tensor,  # [1,3,V*F,H,W] or [3,V*F,H,W] in [0, 1]
    control: torch.Tensor | None,  # [1,3,V*F,H,W] or [3,V*F,H,W] uint8, the transfer request's camera-major control
    num_views: int,
    frames_per_view: int,
    caption_chunks: Sequence[dict[str, Any]] | None,  # None on the request-prompt arm (G1): no manifest entry (:3372)
    guardrail_text: str,
    run_text_guardrail: Callable[[str, str], None],
    run_video_guardrail: Callable[[str, torch.Tensor], torch.Tensor],
    debug: bool = False,
) -> SampleOutputs:
    """The camera videos and the manifest of one generated multiview sample (inference.py:3900-3960, :3298-3379)."""
    assert sample.multiview is not None and sample.output_dir is not None
    output_dir: Path = sample.output_dir
    camera_keys = sample.multiview.camera_keys
    if num_views != len(camera_keys):
        raise ValueError(f"Expected {len(camera_keys)} generated camera views, got {num_views}.")
    # :3939-3943: the chunk texts the sample was generated from, before any file is written
    run_text_guardrail(str(output_dir), guardrail_text)
    output_fps = sample.multiview.output_fps or sample.fps
    output_frames = sample.multiview.output_num_frames or frames_per_view
    if output_frames > frames_per_view:
        raise ValueError("multiview.output_num_frames exceeds the decoded frames per camera")
    videos: list[tuple[str, torch.Tensor]] = [("vision", vision)]
    if sample.transfer_hints:
        if control is None:
            raise ValueError("A transfer request saves its camera-major control video beside the generated views.")
        videos.append(("control", control))
    # :3210-3230: the generated views pass the video guardrail (per camera, labelled by camera); a uint8 control view
    # is saved at its levels (``control_in_unit_range`` False on this path)
    prepared: list[tuple[str, str, int, torch.Tensor]] = []
    for artifact, video in videos:
        for view_index, view in enumerate(
            iter_multiview_video_by_view(video, sample_n_views=num_views, num_video_frames_per_view=frames_per_view)
        ):
            view = view[:, :output_frames].detach()  # [3,F_out,H,W]
            if artifact == "vision":
                view = run_video_guardrail(f"{output_dir}/{camera_keys[view_index]}", view)
            prepared.append((artifact, camera_keys[view_index], view_index, view.cpu()))
    _, encoder_threads = save_thread_budget(len(prepared))
    files_by_artifact: dict[str, dict[str, list[str]]] = {"vision": {}, "control": {}}
    files: list[Path] = []
    debug_views: list[torch.Tensor] = []
    if debug:
        # :3356-3358 the ``output`` dump of the prepared generated views, written before the camera files
        debug_views = [view for artifact, _, _, view in prepared if artifact == "vision"]
        dump: dict[str, Any] = {"vision": torch.cat(debug_views, dim=1)}
        if caption_chunks is not None:
            dump = {"caption_chunks": list(caption_chunks), **dump}
        files.extend(save_data(dump, output_dir=output_dir, output_name="output"))
    for artifact, camera_key, view_index, view in prepared:
        output_file = (
            output_dir / f"{artifact}_{safe_multiview_camera_name(camera_key, view_index)}{sample.vision_extension}"
        )
        written = _save_vision(view, output_file, fps=output_fps, sample_args=sample, encoder_threads=encoder_threads)
        files_by_artifact[artifact][camera_key] = [str(path) for path in written]
        files.extend(written)
    content: dict[str, Any] = {
        "multiview_cameras": list(camera_keys),
        "vision_files_by_camera": files_by_artifact["vision"],
    }
    if sample.transfer_hints:
        content["control_files_by_camera"] = files_by_artifact["control"]
    if caption_chunks is not None:  # :3371-3372 -- the caption-chunk path's entry only
        content["caption_chunks"] = list(caption_chunks)
    return SampleOutputs(args=sample.model_dump(mode="json"), outputs=[SampleOutput(content=content, files=files)])


def chunk_guardrail_text(chunk: Any, *, per_view_captions: bool) -> str:
    """inference.py:3916-3922: one text per chunk for the record and the text guardrail, however the captions were
    packed -- the per-camera captions joined by newlines, or the merged prompt."""
    return "\n".join(chunk.view_prompts or []) if per_view_captions else chunk.prompt


def caption_chunks_guardrail_text(chunks: Sequence[Any], *, per_view_captions: bool) -> str:
    """inference.py:3916-3925: the chunk texts joined by blank lines -- the one caption of the saved record and the text the
    writer runs through the text guardrail, covering every chunk the sample was generated from (RF-032-4 A2, section 42.2)."""
    return "\n\n".join(chunk_guardrail_text(chunk, per_view_captions=per_view_captions) for chunk in chunks)

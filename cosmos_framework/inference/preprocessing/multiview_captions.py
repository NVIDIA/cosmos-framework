# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Caption chunks and per-view prompts of a multiview request (RF-032-MV MV2a).

The public ``Cosmos3-Nano-Transfer-Auto`` checkpoint tokenizes one caption per camera, and the original drives it only
through ``multiview.load_caption_from_data`` (multiview_plan.md F1). This module is that text path of
``packages/cosmos3/cosmos3/inference.py`` (T f29a23915ed): the caption-chunk driver's loading / selection / frame-count
block (:3818-3835), the chunk loop's per-chunk sample args (:1805, :1863-1872) and manifest entry (:1890-1900),
``get_prompt_sample_data``'s per-view branch (:1044-1059) -> ``_get_per_view_prompt_sample_data`` (:1355-1407) with
``_format_sample_prompt`` (:996-1030), and the control emphasis sentence (:2127-2141). The reader is the retained
``datasets/multiview/caption_chunks.py`` the original itself runs (``inference.py:1352``), bound function-locally like
``preprocessing/action.py`` binds its retained units (D5 i, I-4d entries in ``checks/refactor_rules.toml``); the prompt
metadata formatter is the route's ``prompts.py``. The system prompt is a parameter; the value MV3 packs whenever per-view
captions are present is ``_SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER`` below (D5 β, D12).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

from cosmos_framework.datasets.generator.multiview.camera_geometry import static_sensor_rig_poses
from cosmos_framework.datasets.generator.multiview.caption_format import format_camera_pose_caption
from cosmos_framework.inference.preprocessing import prompts
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs
from cosmos_framework.inference.preprocessing.requests import MAX_SEED
from cosmos_framework.inference.preprocessing.samples import _fallback_seed
from cosmos_framework.runtime.logging import log

# --- caption chunks (inference.py:3818-3835) ----------------------------------------------------------------------------


def bind_training_view_slots(multiview: dict[str, Any]) -> dict[str, str]:
    """Sort whole camera records as in training. Keep file paths and physical pose stream IDs intact."""
    from cosmos_framework.datasets.generator.multiview.multiview_data_source import generic_view_slots

    views = sorted(multiview["views"], key=lambda view: view["camera_key"])
    slots = generic_view_slots(len(views))
    camera_by_slot = {slot: view["camera_key"] for slot, view in zip(slots, views, strict=True)}
    multiview["views"] = [{**view, "camera_key": slot} for slot, view in zip(slots, views, strict=True)]
    if multiview.get("sensor_rig") is not None:
        rig = multiview["sensor_rig"]
        extrinsics = rig["camera_to_rig"]
        multiview["sensor_rig"] = {
            **rig,
            "camera_to_rig": {slot: extrinsics[key] for slot, key in camera_by_slot.items()},
        }
    return camera_by_slot


def load_caption_chunks(
    sample: OmniSampleArgs,
    *,
    hold_first_caption: bool = False,
    causal: bool = False,
    rolling: bool = False,
    sample_rig_captions: bool = False,
) -> list[Any]:
    """Load the selected text field through the shared old/new-format dispatcher.

    First-chunk requests validate coverage of the generated window independently
    for each camera. Full rollouts require contiguous, aligned chunks. Each result
    carries both a merged prompt and per-camera prompts; the checkpoint chooses its
    tokenization layout downstream. A recorded control window or explicit
    ``hold_first_caption`` retains one aligned source caption independently of
    generation length for fixed-caption sessions.

    The causal entry reads the files without ``first_caption_paragraph_only``
    (``scripts/inference_simulation.py:303``), so ``causal`` keeps the whole caption whatever the request says. A held
    first caption (recorded control window, fixed-caption session) has no legacy counterpart and keeps the request's flag.
    ``rolling`` is a segmented rolling student: its full rollout is ONE sample over the requested horizon, whose coverage
    the rolling arm checks itself (``multiview_rolling_entries``, :466-480), so no per-chunk window applies.
    """
    assert sample.multiview is not None
    from cosmos_framework.datasets.generator.multiview.caption_chunks import (
        load_multiview_caption_chunks_per_view,
        validate_caption_coverage,
    )

    multiview = sample.multiview
    hold_first_caption = hold_first_caption or multiview.control_frame_start is not None
    caption_chunks = load_multiview_caption_chunks_per_view(
        multiview.views,
        first_only=hold_first_caption or multiview.use_first_chunk_only,
        sample_rig_captions=sample_rig_captions,
        generated_frame_count=sample.num_video_frames_per_chunk,
        caption_style=multiview.caption_style,
        first_caption_paragraph_only=multiview.first_caption_paragraph_only and (hold_first_caption or not causal),
    )
    if hold_first_caption:
        chunk = caption_chunks[0]
        assert chunk.frame_ranges_by_camera is not None
        source_ranges = set(chunk.frame_ranges_by_camera.values())
        if len(source_ranges) != 1:
            raise ValueError("Held first captions must share a source frame range across cameras.")
        frame_start, frame_end = source_ranges.pop()
        return [dataclasses.replace(chunk, frame_start=frame_start, frame_end=frame_end)]
    if rolling and not multiview.use_first_chunk_only:
        return caption_chunks
    generated_frames = chunk_frame_count(sample, caption_chunks)
    for chunk in caption_chunks:
        assert chunk.frame_ranges_by_camera is not None
        for camera, frame_range in chunk.frame_ranges_by_camera.items():
            validate_caption_coverage(camera, frame_range, (chunk.frame_start, chunk.frame_start + generated_frames))
    return caption_chunks


def chunk_frame_count(sample: OmniSampleArgs, caption_chunks: Sequence[Any]) -> int:
    """Use the framework-resolved chunk length, otherwise snap the caption span to the tokenizer grid.

    Request building preserves an explicit ``num_video_frames_per_chunk`` or resolves an explicit
    ``num_frames`` into that field for ``use_first_chunk_only``. An explicit ``num_frames`` without
    a chunk length is ambiguous for multi-chunk rollouts and is rejected during request building.
    When neither length is supplied, retain the caption-derived rule: ``1 + 4 * ((span - 1) // 4)``
    for the Wan2.2 tokenizer. Caption coverage is checked against this same resolved length.
    """
    return sample.num_video_frames_per_chunk or _snapped_caption_span(caption_chunks)


def _snapped_caption_span(caption_chunks: Sequence[Any]) -> int:
    # editing.py imports images.py (TorchCodec) at module scope; the snap helper is bound here so this module imports without it.
    from cosmos_framework.inference.preprocessing.editing import valid_video_frame_count

    spans = sorted({chunk.frame_end - chunk.frame_start for chunk in caption_chunks})
    if len(spans) > 1:
        raise ValueError(
            f"Caption chunks cover differing frame counts {spans}; one count has to serve every "
            "chunk. Set num_video_frames_per_chunk to choose it explicitly."
        )
    return valid_video_frame_count(spans[0], spans[0])


def chunk_sample_args(
    sample: OmniSampleArgs, chunk: Any, *, chunk_frame_count: int, condition_frame_indexes: Sequence[int]
) -> OmniSampleArgs:
    """``inference.py:1805, :1863-1872``: the chunk's sample args -- its merged prompt, the shared frame count, its clean
    indexes and the seed ``base_seed + chunk.index`` (base = the request's seed or the route's identical fallback)."""
    base_seed = sample.seed if sample.seed is not None else _fallback_seed(sample)
    return sample.model_copy(
        deep=True,
        update={
            "prompt": chunk.prompt,
            "num_frames": chunk_frame_count,
            "condition_frame_indexes_vision": list(condition_frame_indexes),
            "seed": (base_seed + chunk.index) % (MAX_SEED + 1),
        },
    )


def caption_chunk_manifest_entry(
    chunk: Any, *, condition_frame_indexes: Sequence[int], chunk_frame_count: int, per_view_captions: bool
) -> dict[str, Any]:
    """``inference.py:1890-1900``: the ``sample_outputs.json`` ``caption_chunks`` entry -- end-inclusive frame range and
    the prompt the model read (the per-camera captions when packed separately, the merged prompt otherwise)."""
    return {
        "index": chunk.index,
        "frame_range": [chunk.frame_start, chunk.frame_end - 1],
        # Match frame_range's end-inclusive convention while retaining each camera's source span.
        "frame_ranges_by_camera": {
            camera: [start, end - 1] for camera, (start, end) in (chunk.frame_ranges_by_camera or {}).items()
        },
        "prompt": chunk.view_prompts if per_view_captions else chunk.prompt,
        "condition_frame_indexes_vision": list(condition_frame_indexes),
        "num_frames": chunk_frame_count,
    }


# --- per-view prompts (inference.py:1044-1059, :1355-1407, :2127-2141) -------------------------------------------------


# D5 β (Liang, 2026-10-26; multiview_plan.md §3.D5): the ONE data copy the route holds -- legacy T's
# `_SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER` (`cosmos_framework/datasets/generator/augmentors/text_tokenizer.py:133-148`, an
# f-string over `_AV_WSM_CONTROLLED_CATEGORIES` and `_AV_WSM_CONTROL_INSTRUCTION`; that module imports `imaginaire` at
# module level, so it cannot be retained-bound) as its composed runtime value, pinned byte for byte against T's source
# in `multiview_captions_test.py`. Removed when α lands (a leaf `datasets/augmentors/system_prompts.py` on i4 main,
# retained-bound here; the removal ledger row lands with α). The inferencer packs it as `system_prompt=` whenever
# per-view captions are present, regardless of the checkpoint's `per_view_caption_task` (D12; `inference.py:2050-2054`).
_SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER = (
    "You are a helpful assistant that generates temporally synchronized, geometrically consistent autonomous-driving "
    "videos from per-camera scene descriptions and World Scenario Map (WSM) control videos depicting the controlled "
    "objects and road layout. Treat all camera views as simultaneous observations of the same driving scene, "
    "preserving each camera's viewpoint, shared ego motion, road layout, object identity and motion, weather, "
    "lighting, and cross-view consistency.\n\n"
    "Follow WSM controls for vehicles (including trucks), cyclists, pedestrians, traffic lights, traffic signs, "
    "road markings, lane boundaries, and road boundaries. "
    "Do not add objects or road features in these categories that are absent from WSM. "
    "Use captions for appearance and unconstrained background details; WSM takes precedence in any conflict."
)

SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER = _SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER

# 1326aefc3ec (AV multiview editing): the same D5 β arrangement for legacy's `_SYSTEM_PROMPT_AV_MULTIVIEW_EDIT`
# (`datasets/generator/augmentors/text_tokenizer.py:160-168`), pinned byte for byte in `multiview_editing_test.py`; packed as
# `system_prompt=` for every editing request (legacy inference.py:2307-2308).
_SYSTEM_PROMPT_AV_MULTIVIEW_EDIT = (
    "You are a helpful assistant who edits temporally synchronized, geometrically consistent autonomous-driving "
    "camera videos based on the user's instructions. The source video of every camera is provided; apply the "
    "requested change (for example the weather, time of day or lighting) identically and simultaneously to all "
    "camera views, and keep everything the instruction does not mention exactly as in the source: each camera's "
    "viewpoint, shared ego motion, road layout, lane markings, traffic signs and signals, every object and its "
    "identity and motion, and cross-view consistency."
)


@dataclasses.dataclass(frozen=True)
class MultiviewCaptions:
    """The text of one per-view-caption sample: one caption per camera (metadata + emphasis), one optional negative
    caption (expanded per camera on the model side, ``omni_mot_model.py:240-263``) and the system prompt to pack."""

    captions: list[str]
    negative_caption: str | None
    system_prompt: str | None


def control_emphasis(sample: OmniSampleArgs) -> str | None:
    """``inference.py:2127-2133``: the sentence every per-view caption of a transfer request ends with."""
    if not (sample.transfer_hints and sample.emphasize_control_in_prompt):
        return None
    hint_names = ", ".join(hint_key.value for hint_key in sample.transfer_hints) or "transfer"
    return (
        f" Follow the {hint_names} control videos precisely for every camera view: shape, contour,"
        f" position, and motion must align with the {hint_names} signal at every frame."
    )


def with_camera_pose_info(
    sample: OmniSampleArgs, captions: Sequence[str], *, available: bool | None = None
) -> list[str]:
    """Use the request's actual static rig, with the same whole-sample rule as AV training."""
    multiview = sample.multiview
    if multiview is None or not multiview.add_camera_pose_info_to_caption:
        return list(captions)
    if available is None:
        record = {"camera_keys": multiview.camera_keys, "rig_geometry": multiview.sensor_rig}
        available = static_sensor_rig_poses(record, has_lidar=sample.is_joint_cam_lidar_transfer) is not None
    return [format_camera_pose_caption(caption, available=available) for caption in captions]


def per_view_captions(
    sample: OmniSampleArgs,
    view_prompts: Sequence[str],
    *,
    h: int,
    w: int,
    system_prompt: str | None = None,
    pose_available: bool | None = None,
) -> MultiviewCaptions:
    """``_get_per_view_prompt_sample_data`` (``inference.py:1355-1407``) + the emphasis loop (:2134-2141) for one sample.

    Every camera's caption is decorated on its own with ``truncate_duration=True`` (whole seconds, as multiview training).
    The request's top-level ``negative_prompt`` is ignored with one warning when no ``per_view_negative_prompt`` is set
    (:1376-1381; the model pairs the captions with one empty caption per camera, D17); a ``per_view_negative_prompt``
    becomes one formatted negative caption (:1395-1406), without the emphasis. ``view_prompts`` are the chunk's
    ``view_prompts`` (one per camera, request order; :1925-1926 checks the count).
    """
    assert sample.multiview is not None
    duration_template = sample.duration_template
    if sample.autoregressive:  # inference.py:1047-1049
        duration_template = None
    if not view_prompts:
        raise ValueError("Per-view captions were requested for a sample that has no camera captions.")
    sample_n_views = len(sample.multiview.views)
    if len(view_prompts) != sample_n_views:
        raise ValueError(f"Multiview inference received {len(view_prompts)} prompts for {sample_n_views} camera views.")
    per_view_negative_prompt = sample.per_view_negative_prompt
    if sample.negative_prompt and per_view_negative_prompt is None:
        log.warning(
            "Ignoring negative_prompt: this checkpoint tokenizes one caption per camera, and its "
            "unconditional branch uses an empty caption per camera, as training's dropout did."
        )
    captions = [
        _format_view_prompt(view_prompt, sample, h=h, w=w, duration_template=duration_template)
        for view_prompt in view_prompts
    ]
    negative_caption: str | None = None
    if per_view_negative_prompt:
        negative_caption = _format_view_prompt(
            per_view_negative_prompt, sample, h=h, w=w, duration_template=duration_template
        )
        log.info(f"Using an explicit negative caption for each of {len(view_prompts)} camera views.")
    emphasis = control_emphasis(sample)
    if emphasis is not None:
        captions = [caption.rstrip() + emphasis for caption in captions]
    captions = with_camera_pose_info(sample, captions, available=pose_available)
    return MultiviewCaptions(captions=captions, negative_caption=negative_caption, system_prompt=system_prompt)


def _format_view_prompt(
    raw_prompt: str, sample: OmniSampleArgs, *, h: int, w: int, duration_template: str | None
) -> str:
    """``prompts._format_sample_prompt`` with ``truncate_duration=True``: multiview training uses whole seconds."""
    return prompts._format_sample_prompt(
        raw_prompt, sample, h=h, w=w, duration_template=duration_template, truncate_duration=True
    )

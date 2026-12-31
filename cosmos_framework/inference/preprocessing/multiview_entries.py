# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The executor entries of one multiview sample (RF-032-MV MV3; the inferencer's multiview branch).

The original dispatches a multiview sample -- always a singleton batch -- to the caption-chunk path
(``inference.py:4018-4037`` -> ``_generate_multiview_caption_chunks_batch`` :3804-3900 ->
``_generate_multiview_caption_chunks`` :1783-1901): every camera's caption file is read and cross-checked, chunk 0 alone
is kept iff ``use_first_chunk_only`` (:3822-3823), the chunk length is resolved by request building from an explicit
``num_video_frames_per_chunk`` or first-chunk ``num_frames``, otherwise the snapped caption span (D13), the condition frames and the control source frames are loaded once (the latter for
``max(chunk.frame_end)``) and windowed per chunk, the chunk sample carries the chunk's prompt / frame count / clean
indexes / seed, and ``_get_multiview_sample_data`` (:1904-2142) builds the camera-major items, the per-view captions
(``view_prompts`` when the checkpoint packs one caption per camera, :3862) and the AV system prompt (:2050-2054).

This module runs exactly those steps through the RF-032-MV MV2a modules and turns the result into the shared
executor's ``control=`` entry (RF-032-4 T2: the uint8 camera-major control item and target, ``weights``, the
per-view-local clean indexes, ``num_views_per_vision_item=[V, V]``, the request's control guidance) and ``multiview=``
entry (``multiview_generation``). The two declared narrowings of this block were lifted by G1 (2026-10-31): a multiview
request without a transfer hint packs the single target item (``inference.py:1960-1962``, no control entry, the target rides in the
``multiview=`` entry), and a request without ``load_caption_from_data`` takes the request-prompt arm of the one-shot path
(``multiview_prompt_entries``; legacy ``inference.py:4024-4037`` + ``:2221`` -> ``_get_multiview_sample_data`` without
``view_prompts``), which legacy refuses on a per-view-caption checkpoint (``:4029-4037``, kept verbatim). A1 (2026-11-02)
lifted view completion: the known cameras' indexes ride in the ``multiview=`` entry (``multiview_completion``), the caption arm
keeps legacy's first-chunk rule (``:3824-3828``).

RF-032-4 A2 (2026-11-02, section 42.2) lifted the chunk-0 narrowing (D2): ``caption_chunk_entries`` builds ANY chunk's entries
from the chunk's conditioning, ``multiview_generation_entries`` returns chunk 0's together with the ``CaptionChunkPlan`` (every kept
chunk, the control source loaded once, the frame counts, the construction facts), and ``pipelines/multiview_chunking`` runs the
original's loop (:1783-1901) and stitching (:3905-3951) above the executor for the chunks after it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import torch

from cosmos_framework.data.reasoner.processors.qwen3_vl import _SYSTEM_PROMPT_TRANSFER
from cosmos_framework.datasets.generator.multiview.camera_geometry import static_sensor_rig_poses
from cosmos_framework.inference.config.caption_layout import PER_VIEW_CAPTIONS_KEY
from cosmos_framework.inference.preprocessing import (
    camera_pose,
    causal_view_captions,
    multiview_captions,
    multiview_completion,
)
from cosmos_framework.inference.preprocessing import multiview as multiview_inputs
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs, TransferHintKey
from cosmos_framework.inference.preprocessing.prompts import get_prompt_sample_data

# The exported checkpoint's caption layout (legacy common/multiview_captions.py:44, read off the HF wrapper config at
# inference.py:2969: an exported checkpoint carries no training dataloaders, so export_model records the flag).
# PER_VIEW_CAPTIONS_KEY is shared with training-config detection and export.

# The hint-less target item rides in the ``multiview=`` entry under this key (``multiview_generation.MULTIVIEW_TARGET_KEY``; a
# string here so the inference layer imports nothing from the trainer layer for it).
MULTIVIEW_TARGET_KEY = "target"


def _camera_transfer_system_prompt(sample: OmniSampleArgs) -> str | None:
    hints = set(sample.transfer_hints)
    if not hints:
        return sample.system_prompt
    if hints == {TransferHintKey.WSM}:
        return multiview_captions._SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER
    if len(hints) == 1 and hints <= {
        TransferHintKey.EDGE,
        TransferHintKey.DEPTH,
        TransferHintKey.SEG,
        TransferHintKey.BLUR,
    }:
        return sample.system_prompt or _SYSTEM_PROMPT_TRANSFER
    raise ValueError("Multiview camera transfer requires one supported control modality")


@dataclasses.dataclass(frozen=True)
class CaptionChunkPlan:
    """The caption-chunk loop's prologue facts (``inference.py:1783-1831``, ``:3818-3835``) carried past chunk 0 (A2).

    Every kept chunk (``use_first_chunk_only`` truncates to one, :3822-3823), the control source frames loaded ONCE for
    ``max(chunk.frame_end)`` (:1811-1818; ``None`` without a hint) or an explicit control window, then windowed per chunk,
    the shared frame count (:3830-3835),
    the feedback frame count ``num_conditional_frames or 1`` (:1803) and the sample-constant construction facts
    ``caption_chunk_entries`` rebuilds a later chunk's entries from (``pipelines/multiview_chunking``)."""

    chunks: tuple[Any, ...]
    control_source_frames: tuple[torch.Tensor, ...] | None  # one [3,T_source,H,W] uint8 per camera, request order
    frames_per_view: int
    num_feedback_frames: int
    per_view_captions: bool
    num_view_embeddings: int
    causal: bool
    camera_action_dim: int | None = None
    use_rotary_cape: bool = False
    control_frame_range: tuple[int, int] | None = None
    # An explicit recorded-control window can differ from the retained caption's source bounds.


@dataclasses.dataclass(frozen=True)
class MultiviewEntries:
    """What the inferencer's per-sample loop needs for one multiview sample."""

    chunk: Any | None  # the caption chunk the sample generates (index 0); None on the request-prompt arm (G1)
    sample: OmniSampleArgs  # the chunk sample: chunk prompt, frames per view, clean indexes, seed (the request sample on G1)
    inputs: multiview_inputs.MultiviewSampleInputs
    captions: multiview_captions.MultiviewCaptions | None  # per-view captions, None on the merged-prompt layout
    prompt_data: dict[str, Any]  # the inferencer's prompt sample data: one prompt string for the executor
    # None = legacy's batch without a ``system_prompt`` key (hint-less, inference.py:2050-2054)
    system_prompt: str | None
    control: dict[str, Any] | None  # the executor's ``control=`` entry; None for a hint-less sample (G1)
    multiview: dict[str, Any]  # the executor's ``multiview=`` entry (+ the target item when there is no control entry)
    # the ``caption_chunks`` entry of ``sample_outputs.json``; None on the request-prompt arm
    manifest: dict[str, Any] | None
    # A2: the caption-chunk loop's plan (section 42.2); None on the request-prompt arm (G1)
    plan: CaptionChunkPlan | None = None
    # the prompt segments of a segmented rolling student's full rollout (``multiview_rolling_entries``)
    rolling_segments: tuple[dict[str, Any], ...] | None = None


def control_entry(inputs: multiview_inputs.MultiviewSampleInputs, sample: OmniSampleArgs) -> dict[str, Any] | None:
    """The executor's ``control=`` entry of a transfer sample (RF-032-4 T2 form): the uint8 camera-major control item and
    target, ``weights``, the per-view-local clean indexes, ``num_views_per_vision_item=[V, V]``, the request's control
    guidance; ``None`` for a hint-less sample (legacy packs the single target item then, ``inference.py:1960-1962``)."""
    if inputs.control is None:
        return None
    assert inputs.control_weights is not None
    num_views = inputs.num_views
    interval = sample.control_guidance_interval
    return {
        "items": [inputs.control[0]],  # [3,V*F,H,W] uint8 (the batch item without its batch dim)
        "weights": list(inputs.control_weights),
        "target": inputs.target[0],  # [3,V*F,H,W] uint8
        "condition_frame_indexes": list(inputs.condition_frame_indexes_vision),
        "share_vision_temporal_positions": bool(inputs.share_vision_temporal_positions),
        "num_views_per_vision_item": [num_views, num_views],
        "control_guidance": float(sample.control_guidance),
        "control_guidance_interval": None if interval is None else list(interval),
    }


def multiview_entry(
    inputs: multiview_inputs.MultiviewSampleInputs,
    *,
    frames_per_view: int,
    captions: multiview_captions.MultiviewCaptions | None,
) -> dict[str, Any]:
    """The executor's ``multiview=`` entry; a hint-less sample adds its camera-major target item (the one vision item of
    legacy's batch, ``inference.py:1960-1962``) and the plan's clean indexes / shared temporal grid (:1996-2003), which
    otherwise ride in the control entry; a view-completion sample adds its known cameras' indexes (:1983-1996), the only
    key the entries of the other rows never carry."""
    entry: dict[str, Any] = {
        "num_views": inputs.num_views,
        "frames_per_view": frames_per_view,
        "camera_ids": None if inputs.camera_ids is None else list(inputs.camera_ids),
        "captions": None if captions is None else list(captions.captions),
        "negative_caption": None if captions is None else captions.negative_caption,
    }
    if inputs.control is None:
        # the plan facts a control entry carries on the hinted path (control_plans; legacy SequencePlan :1996-2003 either way)
        entry[MULTIVIEW_TARGET_KEY] = inputs.target[0]  # [3,V*F,H,W] uint8
        entry["condition_frame_indexes"] = list(inputs.condition_frame_indexes_vision)
        entry["share_vision_temporal_positions"] = bool(inputs.share_vision_temporal_positions)
    if inputs.condition_view_indexes_vision:
        entry[multiview_completion.MULTIVIEW_CONDITION_VIEW_KEY] = list(inputs.condition_view_indexes_vision)
    return entry


def uses_per_view_captions(config: Any) -> bool:
    """Caption layout resolved from training streams or a published checkpoint flag."""
    return bool(config.get(PER_VIEW_CAPTIONS_KEY, False)) if config is not None else False


def multiview_generation_entries(
    sample: OmniSampleArgs,
    prompt_port: Any,
    *,
    per_view_captions: bool,
    temporal_compression_factor: int,
    num_view_embeddings: int,
    device: Any,
    video_loader: Any = None,
    image_loader: Any = None,
    causal: bool = False,
    model_config: Any = None,
    rolling_prompt_policy: str | None = None,
    sample_rig_captions: bool = False,
) -> MultiviewEntries:
    """Chunk 0 of the caption-chunk path as the executor's entries (see the module docstring); ``entries.plan`` carries what
    the loop (``pipelines/multiview_chunking``) needs for the chunks after it (A2). A causal student with the segmented
    ``rolling_prompt_policy`` takes a full rollout (``use_first_chunk_only=False``, one caption span or several) through
    ``multiview_rolling_entries`` (camera-only and joint camera + LiDAR requests alike)."""
    assert sample.multiview is not None
    control_start = sample.multiview.control_frame_start
    if control_start is not None and not (
        sample.multiview.load_caption_from_data and sample.multiview.use_first_chunk_only
    ):
        raise ValueError("control_frame_start requires load_caption_from_data and use_first_chunk_only.")
    if not sample.multiview.load_caption_from_data:
        # G1: legacy inference.py:4024-4037 -- without load_caption_from_data the request prompt drives the one-shot path
        # (:2221 -> _get_multiview_sample_data without view_prompts); a per-view-caption checkpoint refuses it (:4029-4037)
        from cosmos_framework.inference.preprocessing import (
            multiview_prompt_entries,  # function-level: no import cycle
        )

        return multiview_prompt_entries.prompt_generation_entries(
            sample,
            prompt_port,
            per_view_captions=per_view_captions,
            temporal_compression_factor=temporal_compression_factor,
            num_view_embeddings=num_view_embeddings,
            device=device,
            video_loader=video_loader,
            image_loader=image_loader,
        )
    # :3818-3835 -- legacy's order: the files read and the kept chunks sliced (:3818-3823, inside load_caption_chunks), THEN the
    # view-completion rule on the kept chunks' first chunk (:3824-3828, A1), then the shared frame count (:3830-3835)
    rolling = causal and rolling_prompt_policy == "segmented"
    if sample_rig_captions:
        sample = sample.model_copy(
            update={"multiview": sample.multiview.model_copy(update={"add_camera_pose_info_to_caption": True})}
        )
        assert sample.multiview is not None
    chunks = multiview_captions.load_caption_chunks(
        sample, causal=causal, rolling=rolling, sample_rig_captions=sample_rig_captions
    )
    multiview_completion.check_first_chunk_starts_at_zero(sample, chunks)
    if rolling and not sample.multiview.use_first_chunk_only:
        # legacy inference_simulation.py:287 -- a segmented student runs ONE rolling sample over every kept chunk, with either
        # sampler; a single caption span is the same sample (the horizon is num_frames, never the span's length)
        from cosmos_framework.inference.preprocessing import (
            multiview_rolling_entries,  # function-level: no import cycle
        )

        return multiview_rolling_entries.rolling_generation_entries(
            sample,
            prompt_port,
            chunks,
            per_view_captions=per_view_captions,
            temporal_compression_factor=temporal_compression_factor,
            num_view_embeddings=num_view_embeddings,
            device=device,
            video_loader=video_loader,
            image_loader=image_loader,
        )
    frames_per_view = multiview_captions.chunk_frame_count(sample, chunks)
    control_range = None
    if control_start is not None:
        if len(chunks) != 1 or len(sample.transfer_hints) != 1 or sample.joint_generation:
            raise ValueError("control_frame_start requires a single-caption RGB transfer request.")
        control_range = (control_start, control_start + frames_per_view)
    # :1805-1826 (the first chunk's condition frames and indexes; the control source frames for max(frame_end)).
    # An explicit control start selects a full rollout independently of the caption's recorded span.
    condition_frames = multiview_inputs.multiview_condition_frames(
        sample,
        temporal_compression_factor=temporal_compression_factor,
        video_loader=video_loader,
        image_loader=image_loader,
    )
    condition_frame_indexes = multiview_inputs.first_condition_frame_indexes(sample, condition_frames)
    control_source_frames: list[torch.Tensor] | None = None
    if sample.transfer_hints:  # :1783-1790 reads the control source only for a transfer request (G1)
        control_source_frames = multiview_inputs.multiview_control_frames(
            sample,
            num_frames=control_range[1] if control_range is not None else max(c.frame_end for c in chunks),
            video_loader=video_loader,
            image_loader=image_loader,
        )
    camera_action_dim = None
    if sample.multiview.has_camera_pose:
        if model_config is None or not model_config.action_gen:
            raise ValueError("Multiview camera-pose control requires a model trained with action_gen=True.")
        camera_action_dim = int(model_config.max_action_dim)
    if control_range is not None and (
        control_source_frames is None or any(frames.shape[1] < control_range[1] for frames in control_source_frames)
    ):
        raise ValueError(f"Recorded controls must cover source frames [{control_range[0]}, {control_range[1]}).")
    plan = CaptionChunkPlan(
        chunks=tuple(chunks),
        camera_action_dim=camera_action_dim,
        use_rotary_cape=(
            getattr(getattr(model_config, "multiview_attention", None), "geometry_position_encoding", None)
            == "rotary_cape"
            or getattr(getattr(model_config, "camera_pose", None), "method", None) == "rotary_cape"
        ),
        control_source_frames=None if control_source_frames is None else tuple(control_source_frames),
        frames_per_view=frames_per_view,
        # :1803 -- the frames a later chunk opens on: the request's num_conditional_frames, else one
        num_feedback_frames=sample.num_conditional_frames if sample.num_conditional_frames is not None else 1,
        per_view_captions=per_view_captions,
        num_view_embeddings=num_view_embeddings,
        causal=causal,
        control_frame_range=control_range,
    )
    return caption_chunk_entries(
        sample,
        prompt_port,
        chunks[0],
        condition_frames=condition_frames,
        condition_frame_indexes=condition_frame_indexes,
        plan=plan,
        device=device,
    )


def caption_chunk_entries(
    sample: OmniSampleArgs,
    prompt_port: Any,
    chunk: Any,
    *,
    condition_frames: Sequence[torch.Tensor | None],
    condition_frame_indexes: Sequence[int],
    plan: CaptionChunkPlan,
    device: Any,
) -> MultiviewEntries:
    """One caption chunk's entries (``inference.py:1845-1872`` + ``_get_multiview_sample_data`` :1904-2142): chunk 0 on the
    request's own conditioning (``multiview_generation_entries``), a later chunk on the previous chunk's fed-back frames and
    their indexes ``[0, n)`` (the loop, :1838-1843). The body is the one-chunk path's, unchanged (A2)."""
    assert sample.multiview is not None
    per_view_captions, causal, frames_per_view = plan.per_view_captions, plan.causal, plan.frames_per_view
    control_frames: list[torch.Tensor] | None = None
    if plan.control_source_frames is not None:
        # :1845-1851, :1863-1872
        frame_start, frame_end = plan.control_frame_range or (chunk.frame_start, chunk.frame_end)
        control_frames = multiview_inputs.chunk_control_frames(
            plan.control_source_frames, frame_start=frame_start, frame_end=frame_end
        )
    chunk_sample = multiview_captions.chunk_sample_args(
        sample, chunk, chunk_frame_count=frames_per_view, condition_frame_indexes=condition_frame_indexes
    )
    assert chunk_sample.multiview is not None
    camera_action = camera_geometry = None
    pose_available = None
    if plan.camera_action_dim is not None:
        chunk_sample.multiview.camera_pose_frame_indices = camera_pose.chunk_frame_indices(
            sample, chunk, num_frames=frames_per_view, feedback_frames=plan.num_feedback_frames
        )
        camera_action, camera_geometry = camera_pose.conditioning(
            chunk_sample, max_action_dim=plan.camera_action_dim, use_cape=plan.use_rotary_cape
        )
        pose_available = camera_geometry is not None and camera_geometry["sample_cape_poses"] is not None
    elif chunk_sample.multiview.sensor_rig is not None:
        camera_geometry = {
            "camera_keys": chunk_sample.multiview.camera_keys,
            "rig_geometry": chunk_sample.multiview.sensor_rig,
        }
    # :1904-2142 (the camera-major items), :2050-2054 (the system prompt), :2126-2141 (the prompts)
    joint = bool(causal and chunk_sample.is_joint_cam_lidar_transfer)  # T4d J4: the causal joint camera + LiDAR sample
    # T4d J4: legacy prepare_joint_batch hands only the camera controls to _build_joint_camera_items and carries the LiDAR control
    # apart (the admission's LidarARInputs here), so the camera block sees the WSM hint alone -- the one-hint rule of the camera-only
    # path (inference.py:1920-1996) is not a joint rule.
    camera_sample = chunk_sample.model_copy(update={"lidar": None}) if joint else chunk_sample
    inputs = multiview_inputs.multiview_sample_inputs(
        camera_sample,
        condition_frames=condition_frames,
        control_frames=control_frames,
        num_view_embeddings=plan.num_view_embeddings,
        device=device,
    )
    captions: multiview_captions.MultiviewCaptions | None = None
    system_prompt: str | None
    if per_view_captions:
        # build_joint_cam_lidar_batch :3068-3070: the joint system prompt with per-view captions; inference.py:2050-2054 otherwise
        # (the AV prompt is a transfer-request key: a hint-less sample leaves the batch without one, G1)
        system_prompt = (
            causal_view_captions.JOINT_CAMERA_LIDAR_SYSTEM_PROMPT if joint else _camera_transfer_system_prompt(sample)
        )
        # F14 (2026-10-30, A): a recognised causal multiview student (``causal``: legacy's SIM dispatch predicate
        # ``is_causal_multiview_config``, inference.py:2811-2817) formats each camera caption as ``per_view_prompt_data`` does
        # (inference_simulation.py:162-192: the segment's duration sentence, no control-emphasis directive, no negative caption);
        # the bidirectional students keep ``multiview_captions.per_view_captions`` (inference.py:1355-1407 + :2134-2141).
        if joint and pose_available is None and chunk_sample.multiview.add_camera_pose_info_to_caption:
            # Report only the geometry passed to the executor, including the LiDAR pose.
            pose_available = static_sensor_rig_poses(camera_geometry, has_lidar=True) is not None
        per_view = causal_view_captions.per_view_captions if causal else multiview_captions.per_view_captions
        captions = per_view(
            chunk_sample,
            chunk.view_prompts,
            h=inputs.height,
            w=inputs.width,
            system_prompt=system_prompt,
            pose_available=pose_available,
        )
        # The executor tokenizes the per-view captions; the sample prompt it receives is the chunk's merged prompt,
        # not tokenized on this layout (multiview_generation.text_tokens).
        prompt_data = {prompt_port.input_caption_key: [chunk.prompt]}
    else:
        system_prompt = _SYSTEM_PROMPT_TRANSFER if sample.transfer_hints else sample.system_prompt  # :2050-2054
        prompt_data = dict(
            get_prompt_sample_data(chunk_sample, prompt_port, h=inputs.height, w=inputs.width, device=device)
        )
        emphasis = multiview_captions.control_emphasis(chunk_sample)
        if joint and chunk_sample.emphasize_control_in_prompt:
            emphasis = (
                causal_view_captions.JOINT_CAMERA_LIDAR_CONTROL_EMPHASIS
            )  # inference_simulation.py:607-611 (T4d J4)
        if emphasis is not None:  # :2134-2141, the merged prompt
            prompt_data[prompt_port.input_caption_key] = [
                caption.rstrip() + emphasis for caption in prompt_data[prompt_port.input_caption_key]
            ]
    control = control_entry(inputs, chunk_sample)
    multiview = multiview_entry(inputs, frames_per_view=frames_per_view, captions=captions)
    if camera_action is not None:
        multiview["camera_action"] = camera_action
    if camera_geometry is not None:
        multiview["camera_geometry"] = camera_geometry
    manifest = multiview_captions.caption_chunk_manifest_entry(
        chunk,
        condition_frame_indexes=condition_frame_indexes,
        chunk_frame_count=frames_per_view,
        per_view_captions=per_view_captions,
    )
    if pose_available is not None and plan.use_rotary_cape:
        manifest["camera_pose_conditioning"] = {
            "camera_pose_available": pose_available,
            "reference": "camera_to_rig" if chunk_sample.multiview.sensor_rig is not None else "mean_start_pose",
        }
    if plan.control_frame_range is not None:
        manifest["control_frame_range"] = list(plan.control_frame_range)
    return MultiviewEntries(
        chunk=chunk,
        sample=chunk_sample,
        inputs=inputs,
        captions=captions,
        prompt_data=prompt_data,
        system_prompt=system_prompt,
        control=control,
        multiview=multiview,
        manifest=manifest,
        plan=plan,
    )

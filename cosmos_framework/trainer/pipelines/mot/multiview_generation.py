# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Multiview items of ``MoTPipelineExecutor.generate_latents`` (RF-032-MV MV3, the ``multiview=`` hooks).

The original multiview Transfer sample (``_get_multiview_sample_data``, inference.py:1904-2142) packs ONE camera-major
uint8 control item and the camera-major uint8 target ``[1,3,V*F,H,W]`` as its vision items (:1981), declares
``num_views_per_vision_item = [V, V]`` (``_validate_and_get_num_views``, omni_mot_model.py:5069-5135), the rig's camera
ids (``view_indices_selection`` :2045 -> ``vision_view_ids``, :5871-5879) and, with per-view captions, one caption per
camera (``text_view_ids = range(V)``, :2869-2897). The model encodes every item per camera -- uint8 pixels normalized
view by view to fp32 ``/127.5 - 1`` and encoded one view at a time (``_encode_vision_item(state, num_views)``,
:5204-5272) -- and tokenizes the captions sample by sample, camera by camera, with one empty (or the sample's one
negative) caption per camera on the unconditional side (:2899-2943, :240-263).

The control items, their weights and the control-CFG path come from RF-032-4 T2's ``control=`` entry
(``control_generation``; the entry carries the uint8 camera-major pixels, admitted since a4913ea3b3f). This module
adds the view geometry, the per-view encode at T2's encode seam, the view ids and the per-view text as hooks beside
the control hooks. Batched CFG is off for every control batch (D-T2-1); a hint-less multiview sample takes the doubled
forward with its view fields repeated (``doubled_multiview_data_fields``). The request-local text K/V and
packed-template caches stay inert for multiview packs by their own predicates.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

from cosmos_framework.data.generator.conditioning.action_stream_views import (
    ACTION_STREAM_VIEW_KEY,
    stream_mounts,
)
from cosmos_framework.data.generator.conditioning.camera_pose_sets import (
    CameraPoseConfig,
    sample_camera_poses_from_batch,
)
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.generator.conditioning.rig_view_embedding import vision_view_ids
from cosmos_framework.data.generator.conditioning.rotary_cape import prepare_rotary_cape_poses
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.trainer.pipelines.mot.action_generation import action_data_fields

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.mot.control_generation import ControlRequest
    from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

MULTIVIEW_REQUEST_KEYS = ("num_views", "frames_per_view", "camera_ids", "captions", "negative_caption")
# G1 (2026-10-31, RF-032-MV D23 lifted): a hint-less multiview sample carries its camera-major target item here -- legacy's
# batch has the one target item and no control (inference.py:1960-1962); with a control request the target rides there.
# The item is uint8 as the original's (pad_multiview_view_video), the pixel form encode_items normalizes view by view.
MULTIVIEW_TARGET_KEY = "target"
# ... together with the plan facts a control request carries on the hinted path (control_plans, transfer.py:911-918; legacy's
# multiview SequencePlan takes them either way, inference.py:1996-2003): the per-view-local clean indexes and the shared grid.
MULTIVIEW_HINTLESS_KEYS = (MULTIVIEW_TARGET_KEY, "condition_frame_indexes", "share_vision_temporal_positions")
# A1 (2026-11-02, RF-032-MV D3 lifted): a view-completion sample names its known cameras here -- legacy's multiview SequencePlan
# carries them as ``condition_view_indexes_vision`` (inference.py:1983-2003) and the packer unions their latent frames into the
# clean mask (packers.py:146-200, :767-785). Completion is a transfer sample (:1985-1986), so the key rides beside a control
# request only.
MULTIVIEW_CONDITION_VIEW_KEY = "condition_view_indexes"
MULTIVIEW_OPTIONAL_KEYS = ("camera_geometry", "camera_action", *MULTIVIEW_HINTLESS_KEYS, MULTIVIEW_CONDITION_VIEW_KEY)

_HINTLESS_TARGET_REQUIRED = (
    "A multiview request without a control request needs its camera-major target item under "
    f"'{MULTIVIEW_TARGET_KEY}' (the original's single target item, inference.py:1960-1962) with "
    "'condition_frame_indexes' and 'share_vision_temporal_positions' (its plan, :1996-2003)."
)
_TARGET_WITH_CONTROL = (
    f"A multiview request with a control request must not carry {list(MULTIVIEW_HINTLESS_KEYS)}: the target and the plan "
    "facts ride in the control request (inference.py:1976-1983, transfer.py:911-918)."
)
_COMPLETION_WITHOUT_CONTROL = (
    f"A multiview request carrying '{MULTIVIEW_CONDITION_VIEW_KEY}' (view completion) rides with a control request: the "
    "original refuses view completion without a transfer hint (inference.py:1985-1986)."
)


@dataclasses.dataclass(frozen=True)
class MultiviewRequest:
    """One sample's view geometry and text (the original batch's ``sample_n_views`` / ``num_video_frames_per_view`` /
    ``view_indices_selection`` / per-view ``ai_caption`` and ``neg_ai_caption``)."""

    num_views: int
    frames_per_view: int
    camera_ids: tuple[int, ...] | None
    captions: tuple[str, ...] | None
    negative_caption: str | None
    target: torch.Tensor | None = None  # [3,V*F,H,W] uint8, the hint-less sample's one vision item (G1)
    condition_frame_indexes: tuple[int, ...] | None = None  # hint-less: the plan's per-view-local clean indexes (G1)
    share_vision_temporal_positions: bool | None = None  # hint-less: the plan's shared temporal grid (G1)
    condition_view_indexes: tuple[int, ...] | None = None  # view completion: the known cameras' indexes (A1)
    camera_geometry: Mapping[str, Any] | None = None
    camera_action: Mapping[str, Any] | None = None

    @property
    def stream_views(self) -> tuple[int, ...]:
        mounts = stream_mounts(self.camera_action.get(ACTION_STREAM_VIEW_KEY)) if self.camera_action is not None else ()
        if any(index < 0 or index >= self.num_views for index in mounts):
            raise ValueError("Action stream mount is outside the selected camera views")
        return mounts

    @property
    def action_blocks(self) -> int:
        return len(self.stream_views) or self.num_views


def _request(entry: Mapping[str, Any]) -> MultiviewRequest:
    if set(entry) - set(MULTIVIEW_OPTIONAL_KEYS) != set(MULTIVIEW_REQUEST_KEYS):
        raise ValueError(f"A multiview request carries exact keys {MULTIVIEW_REQUEST_KEYS}; got {sorted(entry)}.")
    num_views, frames_per_view = int(entry["num_views"]), int(entry["frames_per_view"])
    if num_views < 1 or frames_per_view < 1:
        raise ValueError("num_views and frames_per_view must be positive.")
    camera_ids = entry["camera_ids"]
    if camera_ids is not None:
        camera_ids = tuple(int(i) for i in camera_ids)
        if len(camera_ids) != num_views:
            raise ValueError("camera_ids needs one physical camera id per view.")
    captions = entry["captions"]
    if captions is not None:
        captions = tuple(str(c) for c in captions)
        if len(captions) != num_views:
            raise ValueError(f"Multiview inference received {len(captions)} captions for {num_views} camera views.")
    negative_caption = entry["negative_caption"]
    if negative_caption is not None and captions is None:
        raise ValueError("A per-view negative caption needs per-view captions.")
    target = entry.get(MULTIVIEW_TARGET_KEY)
    if target is not None:
        # uint8 only: the original's target item is pad_multiview_view_video's uint8 clip (utils/multiview.py: torch.full(..., 128,
        # dtype=torch.uint8) with the loaded uint8 frames copied in), concatenated camera-major (inference.py:1955-1962)
        if (
            not isinstance(target, torch.Tensor)
            or target.dim() != 4
            or target.shape[0] != 3
            or target.dtype != torch.uint8
        ):
            raise ValueError("A multiview target must be a uint8 tensor shaped [3,V*F,H,W].")
        if target.shape[1] != num_views * frames_per_view:
            raise ValueError(
                f"A multiview target must hold num_views * frames_per_view frames ({num_views * frames_per_view}); "
                f"got {target.shape[1]}."
            )
    indexes = entry.get("condition_frame_indexes")
    if indexes is not None:
        indexes = tuple(int(i) for i in indexes)
        if any(i < 0 or i >= frames_per_view for i in indexes):
            raise ValueError(
                f"condition_frame_indexes must index the per-view frames [0, {frames_per_view}); got {list(indexes)}."
            )
    share = entry.get("share_vision_temporal_positions")
    if share is not None and not isinstance(share, bool):
        raise ValueError("share_vision_temporal_positions must be a bool.")
    hintless = [key for key in MULTIVIEW_HINTLESS_KEYS if entry.get(key) is not None]
    if hintless and len(hintless) != len(MULTIVIEW_HINTLESS_KEYS):
        raise ValueError(_HINTLESS_TARGET_REQUIRED)
    view_indexes = entry.get(MULTIVIEW_CONDITION_VIEW_KEY)
    if view_indexes is not None:
        view_indexes = tuple(int(i) for i in view_indexes)
        if len(set(view_indexes)) != len(view_indexes) or any(i < 0 or i >= num_views for i in view_indexes):
            raise ValueError(
                f"{MULTIVIEW_CONDITION_VIEW_KEY} must be unique camera indexes in [0, {num_views}); got {list(view_indexes)}."
            )
        if hintless:
            raise ValueError(_COMPLETION_WITHOUT_CONTROL)
    return MultiviewRequest(
        num_views,
        frames_per_view,
        camera_ids,
        captions,
        negative_caption,
        target,
        indexes,
        share,
        view_indexes,
        entry.get("camera_geometry"),
        entry.get("camera_action"),
    )


def multiview_requests(
    multiview: Sequence[Mapping[str, Any] | None] | None, *, count: int, controls: list[ControlRequest] | None
) -> list[MultiviewRequest] | None:
    """One request per sample, or ``None`` for the untouched paths (the original's multiview batches are singletons)."""
    if multiview is None:
        return None
    entries = list(multiview)
    if len(entries) != count:
        raise ValueError("Prompts and multiview requests must have matching lengths.")
    if all(entry is None for entry in entries):
        return None
    if any(entry is None for entry in entries):
        raise ValueError(
            "Every sample of a multiview batch must carry a multiview request (mixed batches are refused)."
        )
    requests = [_request(entry) for entry in entries]
    if controls is None:
        if any(request.target is None for request in requests):
            raise ValueError(_HINTLESS_TARGET_REQUIRED)
        return requests
    if any(request.target is not None for request in requests):
        raise ValueError(_TARGET_WITH_CONTROL)
    for request, control in zip(requests, controls, strict=True):
        if any(views != request.num_views for views in control.num_views_per_vision_item):
            raise ValueError(
                "The control request's num_views_per_vision_item must equal the multiview request's num_views for "
                f"every item: got {list(control.num_views_per_vision_item)} for {request.num_views} views."
            )
    return requests


def multiview_plans(
    requests: list[MultiviewRequest] | None, plans: list[SequencePlan], *, joint_attn_implementation: str
) -> list[SequencePlan]:
    """Per-view captions: ``text_view_ids = range(V)`` (omni_mot_model.py:2869-2897) on the multiview pathway only
    (``_check_per_view_captions_supported``, :2321-2340); a view-completion sample's known cameras as
    ``condition_view_indexes_vision`` (A1; legacy inference.py:1996-2003, the field stays ``[]`` on every other row)."""
    if requests is None:
        return plans
    plans = [
        plan
        if request.camera_action is None
        else dataclasses.replace(
            plan,
            has_action=True,
            condition_frame_indexes_action=list(range(request.action_blocks * (request.frames_per_view - 1))),
            action_start_frame_offset=1,
        )
        for plan, request in zip(plans, requests, strict=True)
    ]
    plans = [
        plan
        if not request.condition_view_indexes
        else dataclasses.replace(plan, condition_view_indexes_vision=list(request.condition_view_indexes))
        for plan, request in zip(plans, requests, strict=True)
    ]
    # G1 hint-less: the plan facts a control request carries on the hinted path (control_plans), legacy :1996-2003 either way
    plans = [
        plan
        if request.target is None
        else dataclasses.replace(
            plan,
            condition_frame_indexes_vision=list(request.condition_frame_indexes or ()),
            share_vision_temporal_positions=bool(request.share_vision_temporal_positions),
        )
        for plan, request in zip(plans, requests, strict=True)
    ]
    if any(request.captions is not None for request in requests) and joint_attn_implementation != "multiview":
        raise ValueError(
            "This request carries per-view captions, which attend view-scoped only on the multiview pathway -- it is "
            "the one that applies the view-scoped key sets and the per-caption causal boundaries. Set "
            f"model.config.joint_attn_implementation='multiview'. Got {joint_attn_implementation!r}."
        )
    return [
        plan if request.captions is None else dataclasses.replace(plan, text_view_ids=list(range(request.num_views)))
        for plan, request in zip(plans, requests, strict=True)
    ]


def latent_frames(requests: list[MultiviewRequest] | None, frames: list[int], tokenizer: Any) -> list[int]:
    """The latent frame count of a camera-major item: ``V`` times the per-view count (the executor's ``num_frames`` of a
    multiview sample is the per-view count ``F``)."""
    if requests is None:
        return frames
    return [request.num_views * tokenizer.get_latent_num_frames(request.frames_per_view) for request in requests]


def _encode_per_view(
    pipeline: MoTPipeline, state: torch.Tensor, *, num_views: int, frames_per_view: int
) -> torch.Tensor:
    # The mother's T-synced seam derives the per-view frame count from the item itself (pipeline.py
    # ``_encode_vision_item``); ``frames_per_view`` stays in this signature for the callers' shape bookkeeping.
    del frames_per_view
    return pipeline._encode_vision_item(state, num_views=num_views)


def encode_items(
    pipeline: MoTPipeline,
    request: MultiviewRequest,
    pixels: Sequence[torch.Tensor],
    *,
    sample_height: int,
    sample_width: int,
) -> list[torch.Tensor]:
    """Encode the sample's items ``[ctrl_1, ..., ctrl_N, target]`` per camera, as the original ``_encode_vision_x0_tokens``
    did for every item of a per-camera batch (omni_mot_model.py:5274-5329 -> :5204-5272): uint8 camera-major pixels
    ``[3,V*F,H,W]`` normalized view by view; the item's frame count is checked against ``V*F`` first (:5120-5134)."""
    spatial = pipeline.video_tokenizer.spatial_compression_factor
    expected_frames = request.num_views * request.frames_per_view
    expected_latent_frames = request.num_views * pipeline.video_tokenizer.get_latent_num_frames(request.frames_per_view)
    latents: list[torch.Tensor] = []
    for item in pixels:
        if (
            item.dim() != 4
            or item.shape[0] != 3
            or item.shape[2:] != (sample_height, sample_width)
            or not (item.is_floating_point() or item.dtype == torch.uint8)
        ):
            raise ValueError(
                "Multiview items must be uint8 or floating tensors shaped [3,V*F,H,W] at the generation size."
            )
        if item.shape[1] != expected_frames:
            raise ValueError(
                "Multiview vision length must equal num_views * frames_per_view: "
                f"got T={item.shape[1]}, num_views={request.num_views}, frames_per_view={request.frames_per_view}."
            )
        # uint8 camera pixels may stay on the host (multiview.optimize_raw_pixel_memory): the per-view encode moves and
        # normalizes one camera at a time, so the whole item never lands on the device.
        if item.is_floating_point():
            item = item.to(device=pipeline.device)  # [3,V*F,H,W]
        encoded = _encode_per_view(
            pipeline,
            item[None],  # [1,3,V*F,H,W], the original batch item's layout
            num_views=request.num_views,
            frames_per_view=request.frames_per_view,
        )
        if encoded.shape != (
            1,
            pipeline.video_tokenizer.latent_ch,
            expected_latent_frames,
            sample_height // spatial,
            sample_width // spatial,
        ):
            raise ValueError(
                "The per-view encode must produce num_views times the per-view latent frames at the generation size."
            )
        latents.append(encoded.contiguous().float())
    return latents


def _with_non_rig_view_ids(data: GenerationDataClean, *, num_view_embeddings: int) -> GenerationDataClean:
    """A plain RGB sample on a network with rig view embeddings (legacy T' f7c4262841e, inference.py:2314-2315 at T'':
    the generic sample batch carries ``view_indices_selection`` = a singleton -1, "non-rig RGB without a physical camera
    offset"; omni_mot_model.py:6186 turns it into one [-1] id per vision item and the network adds no offset for it,
    network.add_view_embeddings). Only the generic path carries the marker: editing and Transfer batches (two or more
    vision items) and action batches do not, and the network refuses them without ids exactly as the original's
    ``vision_view_ids`` did; without view embeddings the ids stay unset, as for a multiview request."""
    if not num_view_embeddings or data.num_vision_items_per_sample is not None or data.x0_tokens_action is not None:
        return data
    ids = [torch.tensor([-1], dtype=torch.long) for _ in range(data.batch_size)]
    return dataclasses.replace(data, vision_view_ids=ids)


def with_multiview_data(
    data: GenerationDataClean,
    requests: list[MultiviewRequest] | None,
    *,
    num_view_embeddings: int,
    geometry_mode: str = "baseline",
    camera_pose: CameraPoseConfig | None = None,
) -> GenerationDataClean:
    """The rig view ids of every vision item (omni_mot_model.py:5871-5879: only when the network has view embeddings;
    ``view_indices_selection`` = the request's canonical camera ids, inference.py:2045); the per-item view counts are
    T2's (``with_control_data``). Without a multiview request the plain sample's non-rig marker (T') applies."""
    if requests is None:
        return _with_non_rig_view_ids(data, num_view_embeddings=num_view_embeddings)
    if any(request.camera_action is not None for request in requests):
        if not all(request.camera_action is not None for request in requests):
            raise ValueError("Cannot mix camera-pose and unconditioned multiview samples.")
        actions = [request.camera_action for request in requests]
        assert data.fps_vision is not None
        for request, action in zip(requests, actions, strict=True):
            expected = request.action_blocks * (request.frames_per_view - 1)
            if action["action"].ndim != 2 or action["action"].shape[0] != expected:
                raise ValueError(f"Camera actions need {expected} camera-major transitions.")
        fields = action_data_fields(
            [action["action"] for action in actions],
            [action["domain_id"] for action in actions],
            [action["raw_action_dim"] for action in actions],
            data.fps_vision,
            device=data.x0_tokens_vision[0].device,
            action_valid_masks=[
                action["action_valid_mask"].to(device=data.x0_tokens_vision[0].device) for action in actions
            ],  # [D_model] per sample
        )
        mounts = [r.stream_views for r in requests]
        data = dataclasses.replace(
            data,
            **fields,
            num_views_per_action_item=[r.action_blocks for r in requests],
            action_stream_views=mounts if any(mounts) else None,
        )
    counts = data.num_vision_items_per_sample or [1] * data.batch_size
    if data.num_views_per_vision_item is None:
        # G1 hint-less: no control request threaded the per-item view counts (T2's with_control_data); the single target item
        # of every sample is camera-major with the request's views (legacy derives it from ``sample_n_views`` per item,
        # omni_mot_model.py / pipeline.py:1278-1283)
        data = dataclasses.replace(
            data,
            num_views_per_vision_item=[
                request.num_views for request, count in zip(requests, counts, strict=True) for _ in range(count)
            ],
        )
    if camera_pose is not None and camera_pose.method == "rotary_cape":
        if geometry_mode == "rotary_cape":
            raise ValueError("camera_pose and AV rotary_cape are exclusive")
        for request in requests:
            if request.camera_geometry is None:
                if request.camera_action is not None:
                    raise ValueError("Pose CaPE camera actions require camera_geometry or an explicit pose fallback")
            elif len(request.camera_geometry["camera_keys"]) != request.num_views:
                raise ValueError("camera_geometry must match the selected views")
        poses_by_sample = sample_camera_poses_from_batch(
            {
                "camera_geometry": [r.camera_geometry for r in requests],
                "action": [r.camera_action for r in requests],
                ACTION_STREAM_VIEW_KEY: [r.stream_views for r in requests],
            },
            data.batch_size,
            single_view_mrope=camera_pose.single_view_mrope,
            lidar_counts=data.num_lidar_items_per_sample,
            radar_counts=data.num_radar_items_per_sample,
        )
        if any(pose is not None for pose in poses_by_sample):
            data = dataclasses.replace(data, camera_pose_sets=poses_by_sample)
    elif geometry_mode == "rotary_cape":
        poses = prepare_rotary_cape_poses(
            [request.camera_geometry for request in requests],
            vision_counts=data.num_vision_items_per_sample or [1] * data.batch_size,
            num_views=data.num_views_per_vision_item,
            lidar_counts=data.num_lidar_items_per_sample or [0] * data.batch_size,
        )
        data = dataclasses.replace(data, rotary_cape_poses_per_sample=poses)
    if not num_view_embeddings:
        return data
    ids: list[torch.Tensor] = []
    for request, count in zip(requests, counts, strict=True):
        selection = None if request.camera_ids is None else [list(request.camera_ids)]
        ids.extend(
            vision_view_ids(
                {"view_indices_selection": selection},
                batch_size=1,
                item_counts=[count],
                views_per_item=[request.num_views] * count,
                num_embeddings=num_view_embeddings,
            )
        )
    return dataclasses.replace(data, vision_view_ids=ids)


_MULTIVIEW_DATA_FIELDS = (
    "num_views_per_vision_item",
    "vision_view_ids",
    "num_views_per_action_item",
    "action_stream_views",
    "rotary_cape_poses_per_sample",
    "sample_has_sensor_layout",
    "camera_pose_sets",
)


def doubled_multiview_data_fields(data: GenerationDataClean) -> dict[str, Any]:
    """The view fields of ``doubled_context`` (both guidance branches as one forward): every per-item list repeated, as
    ``_duplicate_gen_data_clean`` repeats every list of the batch (omni_mot_model.py:4033-4067); ``None`` stays ``None``."""
    return {
        name: None if (value := getattr(data, name)) is None else list(value) * 2 for name in _MULTIVIEW_DATA_FIELDS
    }


def text_tokens(
    requests: list[MultiviewRequest] | None,
    prompts: Sequence[str],
    negatives: Sequence[str],
    tokenize: Callable[[Sequence[str]], list[list[int]]],
) -> tuple[list[list[int]], list[list[int]]]:
    """The conditional and unconditional token lists in the packer's reading order: one per sample, or -- for a sample
    with per-view captions -- one per camera, the negative caption (or ``""``) repeated per camera
    (omni_mot_model.py:2899-2943, ``_expand_negative_captions`` :240-263). The sample prompt of such a sample is not
    tokenized."""
    if requests is None:
        return tokenize(prompts), tokenize(negatives)
    cond: list[list[int]] = []
    uncond: list[list[int]] = []
    for prompt, negative, request in zip(prompts, negatives, requests, strict=True):
        if request.captions is None:
            cond += tokenize([prompt])
            uncond += tokenize([negative])
        else:
            cond += tokenize(list(request.captions))
            uncond += tokenize([request.negative_caption or ""] * request.num_views)
    return cond, uncond

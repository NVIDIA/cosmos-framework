# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Per-view media of a multiview (AV WSM-transfer) request -> the camera-major items the executor encodes (RF-032-MV MV2a).

The original (``packages/cosmos3/cosmos3/inference.py`` at T f29a23915ed): ``_get_multiview_condition_pixel_frames``
(:1478-1541), ``_get_multiview_control_pixel_frames`` (:1544-1574), the camera-only item / weight / index block of
``_get_multiview_sample_data`` (:1904-1996), the caption chunk loop's control window (:1811-1818, :1845-1851); pixel helpers =
the route's verbatim twins in ``data/generator/processors/multiview.py`` (T ``utils/multiview.py:273-381``, ``:398-413``).
Camera ids = the retained MADS table of ``datasets/multiview/camera_attributes.py`` (D5 i), bound function-locally as
``preprocessing/action.py`` binds its retained units (I-4d entries); the snapshot's table is asserted equal, never read as the
source. Decoders are injectable (``video_loader`` / ``image_loader``, as the original's ``load_multiview_media_pixels`` takes
them) and default lazily to ``images.load_conditioning_video`` / ``load_conditioning_image_pixels`` (TorchCodec). Replica
partitioning is MV5b (local loads here), admission / refusals MV2b, captions ``multiview_captions.py``, executor hooks MV3.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.replica_partition import WorkUnit
from cosmos_framework.data.generator.processors.multiview import (
    build_camera_major_video,
    load_multiview_media_pixels,
    load_multiview_media_units,
    normalize_multiview_control_weights,
    pad_multiview_view_video,
    slice_multiview_view_frames,
)
from cosmos_framework.inference.preprocessing import multiview_completion
from cosmos_framework.inference.preprocessing.omni_requests import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    ConditionVisionMode,
    OmniSampleArgs,
)

MediaLoader = Callable[..., torch.Tensor]

# View completion (a vision_path on some cameras only: inference.py:1484-1486, :1983-1996) = ``multiview_completion`` (RF-032-4
# A1, 2026-11-02; the RF-032-MV D3 narrowing lifted).


@dataclasses.dataclass(frozen=True)
class MultiviewSampleInputs:
    """One multiview sample's camera-major items (the original's ``_get_multiview_sample_data`` :1927-1996)."""

    camera_keys: list[str]  # request (JSON) order = camera-major order (args.py:560-561)
    camera_ids: list[int] | None  # physical MADS view ids for the rig view embeddings, None without them (:1930-1935)
    num_views: int
    num_frames_per_view: int
    height: int
    width: int
    target: torch.Tensor  # [1,3,V*F,H,W] uint8: gray 128, the condition frames in place, last frame repeated
    control: torch.Tensor | None  # [1,3,V*F,H,W] uint8: the one camera-major control item of a transfer request
    control_weights: list[float] | None
    condition_frame_indexes_vision: list[
        int
    ]  # per-view-local: the request's when every camera has frames, else [] (:1987)
    condition_view_indexes_vision: list[int]  # the known cameras of a view-completion sample (:1988-1996), else []
    share_vision_temporal_positions: bool


# --- camera ids (D5) --------------------------------------------------------------------------------------------------


def mads_camera_view_mapping() -> Mapping[str, int]:
    """The retained MADS camera -> physical view id table (``camera_attributes.py:104-116`` at T), the original's source of
    ``camera_view_ids`` (``inference.py:105``, ``:1935``, reached there through the imaginaire-importing ``multiview_data_source``)."""
    from cosmos_framework.datasets.generator.multiview.camera_attributes import (
        MADS_CAMERA_VIEW_MAPPING,
    )

    return MADS_CAMERA_VIEW_MAPPING


def check_snapshot_camera_ids(mapping: Mapping[str, int], snapshot_ids: Mapping[str, int]) -> None:
    """D5: the published ``transformer/config.json`` ``multiview.rig_view_embedding.camera_ids`` must equal the table."""
    if dict(mapping) != dict(snapshot_ids):
        raise ValueError(
            "The snapshot's rig_view_embedding.camera_ids differ from the MADS camera table the route uses: "
            f"snapshot={dict(sorted(snapshot_ids.items()))}, table={dict(sorted(mapping.items()))}."
        )


def camera_view_ids(camera_keys: Sequence[str], mapping: Mapping[str, int]) -> list[int]:
    """``inference.py:1931-1935``: subsets and reordered views retain the physical ids used during training."""
    unknown_keys = [key for key in camera_keys if key not in mapping]
    if unknown_keys:
        raise ValueError(f"Multiview rig view embeddings require known MADS camera keys: {unknown_keys}")
    return [mapping[key] for key in camera_keys]


# --- per-view pixels ----------------------------------------------------------------------------------------------------


def _loaders(video_loader: MediaLoader | None, image_loader: MediaLoader | None) -> tuple[MediaLoader, MediaLoader]:
    """The production decoders (``images.py`` imports TorchCodec, so they bind only when a loader is missing)."""
    if video_loader is not None and image_loader is not None:
        return video_loader, image_loader
    from cosmos_framework.inference.preprocessing.images import (
        load_conditioning_image_pixels,
        load_conditioning_video,
    )

    return video_loader or load_conditioning_video, image_loader or load_conditioning_image_pixels


def _load_view_pixels(
    path: Any,
    *,
    height: int,
    width: int,
    max_frames: int,
    keep: str,
    loaders: tuple[MediaLoader, MediaLoader],
    allow_mkv: bool = False,
) -> torch.Tensor:  # [3,T,H,W] uint8
    video_loader, image_loader = loaders
    return load_multiview_media_pixels(
        Path(path),
        target_h=height,
        target_w=width,
        max_frames=max_frames,
        keep=keep,
        video_loader=video_loader,
        image_loader=image_loader,
        video_extensions=frozenset(VIDEO_EXTENSIONS) | ({".mkv"} if allow_mkv else set()),
        image_extensions=IMAGE_EXTENSIONS,
    )


def multiview_condition_frames(
    sample: OmniSampleArgs,
    *,
    temporal_compression_factor: int,
    video_loader: MediaLoader | None = None,
    image_loader: MediaLoader | None = None,
) -> list[torch.Tensor | None]:  # list[[3,T_cond,H,W] uint8 | None]
    """``_get_multiview_condition_pixel_frames`` (``inference.py:1478-1541``): no conditioning -> one ``None`` per camera
    (:1488-1489); view completion -> ``multiview_completion`` (:1491-1493, :1519, :1525-1529); image conditioning
    (``condition_video_as_image`` or image files) -> the first frame (``max_frames=1``, :1504-1505); video conditioning -> the
    tokenizer window of the request's clean latents, ``get_pixel_num_frames(max(idx) + 1) = max(idx) * stride + 1``
    (:1492-1500); ``keep`` = ``condition_video_keep`` or ``"first"`` (:1523); geometry = the request's ``vision_size``."""
    assert sample.multiview is not None
    multiview = sample.multiview
    condition_mode = multiview.condition_vision_mode
    if condition_mode is None:
        return [None for _ in multiview.views]
    if multiview.is_view_completion:
        return multiview_completion.completion_condition_frames(
            sample, load_pixels=partial(_load_view_pixels, loaders=_loaders(video_loader, image_loader))
        )
    if sample.condition_frame_indexes_vision:
        num_condition_latent_frames = max(sample.condition_frame_indexes_vision) + 1
    else:
        num_condition_latent_frames = 1
    if condition_mode == ConditionVisionMode.VIDEO:
        max_frames = (num_condition_latent_frames - 1) * int(temporal_compression_factor) + 1
    else:
        max_frames = 1
    keep = sample.condition_video_keep or "first"
    loaders = _loaders(video_loader, image_loader)
    width, height = sample.vision_size
    views = multiview.views

    def load_view(view_index: int) -> torch.Tensor:  # [3,T_cond,H,W]
        view = views[view_index]
        assert view.vision_path is not None
        return _load_view_pixels(
            view.vision_path, height=height, width=width, max_frames=max_frames, keep=keep, loaders=loaders
        )

    view_indices = [index for index, view in enumerate(views) if view.vision_path is not None]
    frames_by_view = load_multiview_media_units(
        [WorkUnit(run=partial(load_view, index)) for index in view_indices], label="camera condition media load"
    )
    condition_frames: list[torch.Tensor | None] = [None] * len(views)
    for index, frames in zip(view_indices, frames_by_view, strict=True):
        condition_frames[index] = frames
    return condition_frames


def multiview_control_frames(
    sample: OmniSampleArgs,
    *,
    num_frames: int,
    video_loader: MediaLoader | None = None,
    image_loader: MediaLoader | None = None,
) -> list[torch.Tensor]:  # list[[3,T_control,H,W] uint8]
    """``_get_multiview_control_pixel_frames`` (``inference.py:1544-1574``): the first ``num_frames`` source frames of every
    camera's control clip at the source rate (no resampling). The caption chunk loop asks for ``max(chunk.frame_end)``
    once and windows per chunk (:1811-1818, ``chunk_control_frames``); the one-shot path asks for ``sample.num_frames``."""
    assert sample.multiview is not None
    views = sample.multiview.views
    loaders = _loaders(video_loader, image_loader)
    width, height = sample.vision_size

    def load_view(view_index: int) -> torch.Tensor:  # [3,T_control,H,W]
        view = views[view_index]
        if view.control_path is None:
            raise ValueError("Multiview transfer inference requires control_path for every view.")
        frames = _load_view_pixels(
            view.control_path,
            height=height,
            width=width,
            max_frames=num_frames,
            keep="first",
            loaders=loaders,
            allow_mkv=True,
        )
        # Midtraining decodes persisted controls as uint8 pixels and broadcasts
        # a one-channel depth decode to the VAE's three channels. It does not
        # apply the Gray12 calibration sidecar to model input. Palette semantic
        # video is already RGB; preserve its pixels, including black unlabeled.
        if frames.ndim != 4 or frames.shape[0] not in (1, 3) or frames.dtype != torch.uint8:
            raise ValueError(
                f"Multiview control for {view.camera_key} must decode as one or three uint8 channels, "
                f"got shape={tuple(frames.shape)} dtype={frames.dtype}"
            )
        return frames.expand(3, -1, -1, -1) if frames.shape[0] == 1 else frames

    return load_multiview_media_units(
        [WorkUnit(run=partial(load_view, index)) for index in range(len(views))], label="camera control media load"
    )


def first_condition_frame_indexes(sample: OmniSampleArgs, condition_frames: Sequence[torch.Tensor | None]) -> list[int]:
    """``inference.py:1808-1810``: the request's indexes, or ``[0]`` when every camera has frames and none were given."""
    indexes = list(sample.condition_frame_indexes_vision)
    if all(frames is not None for frames in condition_frames) and not indexes:
        indexes = [0]
    return indexes


def chunk_control_frames(
    control_source_frames: Sequence[torch.Tensor], *, frame_start: int, frame_end: int
) -> list[torch.Tensor]:  # list[[3,T_slice,H,W]]
    """``inference.py:1845-1851``: the caption chunk's window of every camera's source control frames (``umv:398-413``)."""
    return [
        slice_multiview_view_frames(frames, start_frame=frame_start, end_frame=frame_end)
        for frames in control_source_frames
    ]


# --- the sample's items --------------------------------------------------------------------------------------------------


def multiview_editing_frames(sample: OmniSampleArgs) -> list[torch.Tensor]:  # list[[3,F,H,W] uint8]
    """The per-camera editing sources of an AV multiview editing request (legacy ``_get_multiview_sample_data``,
    1326aefc3ec): every camera's resolved ``source_frame_indices`` decoded at the request geometry; they are the one
    camera-major control item of the batch, the targets stay unconditioned."""
    from cosmos_framework.inference.preprocessing import editing as multiview_editing

    assert sample.multiview is not None
    width, height = sample.vision_size
    frames = []
    for view in sample.multiview.views:
        if view.vision_path is None or view.source_frame_indices is None:
            raise ValueError(f"Editing camera {view.camera_key} has no resolved source frames; call build_sample().")
        frames.append(
            multiview_editing.load_multiview_editing_source(
                Path(view.vision_path), frame_indices=list(view.source_frame_indices), target_h=height, target_w=width
            )  # [3,F,H,W]
        )
    return frames


def multiview_sample_inputs(
    sample: OmniSampleArgs,
    *,
    condition_frames: Sequence[torch.Tensor | None],
    control_frames: Sequence[torch.Tensor] | None = None,
    num_view_embeddings: int,
    device: Any = "cpu",
) -> MultiviewSampleInputs:
    """The camera-only block of ``_get_multiview_sample_data`` (``inference.py:1920-1996``) for one chunk sample
    (``num_frames`` = frames per view): every camera's condition frames padded to that length with gray 128 and a last-frame
    repeat (``pad_multiview_view_video``), concatenated camera-major (``build_camera_major_video``); a transfer request adds
    ONE camera-major control item built the same way (frames loaded here when the caller has none, :1974-1975) and the
    normalised weight of its single hint (:1965-1966); condition indexes per-view-local (:1987); the known cameras of a
    view-completion sample as ``condition_view_indexes_vision`` (:1983-1996, ``multiview_completion``).

    With ``multiview.optimize_raw_pixel_memory`` the items are built on the host instead of ``device`` (legacy
    ``inference.py`` ``raw_pixel_device``); the per-camera encode moves one camera at a time to the device."""
    # Supplied control tensors need no file paths; disk loading still validates each camera path.
    assert sample.multiview is not None
    views = sample.multiview.views
    sample_n_views = len(views)
    if sample_n_views < 1:
        raise ValueError("Multiview inference requires at least one camera view.")
    camera_keys = [view.camera_key for view in views]
    # A view's learned embedding follows its trained identity (identity_camera, else camera_key).
    camera_ids = (
        camera_view_ids(sample.multiview.identity_keys, mads_camera_view_mapping()) if num_view_embeddings else None
    )
    num_video_frames_per_view = sample.num_frames
    width, height = sample.vision_size
    if len(condition_frames) != sample_n_views:
        raise ValueError(f"Expected {sample_n_views} multiview condition frame tensors, got {len(condition_frames)}.")
    target_view_videos = [
        pad_multiview_view_video(frames, num_frames=num_video_frames_per_view, height=height, width=width)
        for frames in condition_frames
    ]  # list[[3,F,H,W]]
    raw_pixel_device = "cpu" if sample.multiview.optimize_raw_pixel_memory else device
    target_video = build_camera_major_video(target_view_videos, device=raw_pixel_device)  # [1,3,V*F,H,W]

    is_transfer = bool(sample.transfer_hints)
    # 1326aefc3ec: an editing request packs its per-camera sources as the one control item with weight 1.0
    is_editing = sample.multiview.has_editing_instructions
    control_video: torch.Tensor | None = None
    control_weights: list[float] | None = None
    if sample.multiview.has_control and not is_transfer:
        raise ValueError("Multiview transfer inference requires an explicit transfer hint such as wsm={}.")
    if control_frames is not None and not (is_transfer or is_editing):
        raise ValueError("Multiview transfer inference requires an explicit transfer hint such as wsm={}.")
    if is_transfer or is_editing:
        if len(sample.transfer_hints) > 1:
            raise ValueError("Multiview transfer inference currently supports one transfer hint/control tensor.")
        control_weights = (
            [1.0]
            if is_editing
            else normalize_multiview_control_weights([float(hint.weight) for hint in sample.transfer_hints.values()])
        )
        if control_frames is None and not sample.multiview.has_control and not is_editing:
            raise ValueError("Multiview transfer inference requires control_path for every view.")
        if control_frames is None:
            control_frames = (
                multiview_editing_frames(sample)
                if is_editing
                else multiview_control_frames(sample, num_frames=num_video_frames_per_view)
            )
        if len(control_frames) != sample_n_views:
            raise ValueError(f"Expected {sample_n_views} multiview control frame tensors, got {len(control_frames)}.")
        control_view_videos = [
            pad_multiview_view_video(frames, num_frames=num_video_frames_per_view, height=height, width=width)
            for frames in control_frames
        ]  # list[[3,F,H,W]]
        control_video = build_camera_major_video(control_view_videos, device=raw_pixel_device)  # [1,3,V*F,H,W]

    has_condition_frames = [frames is not None for frames in condition_frames]
    condition_view_indexes = multiview_completion.completion_view_indexes(sample, has_condition_frames)  # :1983-1996
    condition_frame_indexes = list(sample.condition_frame_indexes_vision) if all(has_condition_frames) else []
    share_temporal = sample.share_vision_temporal_positions
    if share_temporal is None:
        share_temporal = True
    return MultiviewSampleInputs(
        camera_keys=camera_keys,
        camera_ids=camera_ids,
        num_views=sample_n_views,
        num_frames_per_view=num_video_frames_per_view,
        height=height,
        width=width,
        target=target_video,
        control=control_video,
        control_weights=control_weights,
        condition_frame_indexes_vision=condition_frame_indexes,
        condition_view_indexes_vision=condition_view_indexes,
        share_vision_temporal_positions=share_temporal,
    )

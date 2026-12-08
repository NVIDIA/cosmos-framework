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

"""Multiview VIEW COMPLETION -- some cameras arrive as video, the rest are generated (RF-032-4 A1, 2026-11-02; lifts the
RF-032-MV D3 narrowing).

Legacy T_mv d8876d0294e (``packages/cosmos3/cosmos3/inference.py``): ``_get_multiview_condition_pixel_frames`` loads the known
cameras whole -- ``max_frames = sample_args.num_frames`` (:1491-1493; the REQUEST sample's on the caption path too, :1805-1807),
``keep="first"`` pinned (:1519), a known clip shorter than the clip refused (:1525-1529); ``_get_multiview_sample_data`` refuses
completion without a transfer hint (:1983-1986), keeps ``condition_frame_indexes = []`` and lists the known views as
``condition_view_indexes`` (:1987-1996, logged), which its ``SequencePlan`` carries (:1996-2003) so the packer unions their latent
frames into the clean mask (``sequence_packing/packers.py:146-200``, the route's byte-identical twin
``data/sequence_packing/generator/packers.py``); the caption path refuses a first chunk not starting at frame 0 (:3824-3828).
The request-layer rules (``args.py:759-762``, ``:782-786``, ``:881-891``) are the route's verbatim ``omni_requests`` body already;
saving has no completion branch (:3298-3379); rolling AR refuses it (``rolling_transfer_ar.py:252-257`` = ``ar_multiview_rolling``).

The known views' indexes ride in the executor's ``multiview=`` entry under ``MULTIVIEW_CONDITION_VIEW_KEY`` only when non-empty,
so every other multiview entry is unchanged (``multiview_entries.multiview_entry``; ``multiview_generation`` sets the plan field).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.replica_partition import WorkUnit
from cosmos_framework.data.generator.processors.multiview import load_multiview_media_units
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs
from cosmos_framework.runtime.logging import log

# The executor entry key (``multiview_generation.MULTIVIEW_CONDITION_VIEW_KEY``; a string here so the inference layer imports
# nothing from the trainer layer for it).
MULTIVIEW_CONDITION_VIEW_KEY = "condition_view_indexes"

# inference.py:1985-1986, verbatim.
COMPLETION_WITHOUT_TRANSFER = "Multiview view completion requires per-view controls and exactly one transfer hint."


def completion_condition_frames(
    sample: OmniSampleArgs, *, load_pixels: Callable[..., torch.Tensor]
) -> list[torch.Tensor | None]:  # list[[3,T_cond,H,W] uint8 | None]
    """``_get_multiview_condition_pixel_frames``'s view-completion branch (``inference.py:1491-1493``, ``:1519``, ``:1525-1529``):
    every known camera loaded whole at the request geometry -- ``max_frames = sample.num_frames``, ``keep="first"`` whatever
    ``condition_video_keep`` says -- and refused when shorter than the clip; ``None`` for a camera without ``vision_path``.
    ``load_pixels(path, *, height, width, max_frames, keep)`` is ``multiview._load_view_pixels`` bound to the decoders."""
    assert sample.multiview is not None and sample.multiview.is_view_completion
    views = sample.multiview.views
    max_frames = int(sample.num_frames)
    width, height = sample.vision_size

    def load_view(view_index: int) -> torch.Tensor:  # [3,T_cond,H,W]
        view = views[view_index]
        assert view.vision_path is not None
        frames = load_pixels(view.vision_path, height=height, width=width, max_frames=max_frames, keep="first")
        if frames.shape[1] < sample.num_frames:
            raise ValueError(
                "Multiview view-completion condition video is shorter than the requested clip: "
                f"camera={view.camera_key!r}, frames={frames.shape[1]}, requested={sample.num_frames}."
            )
        return frames

    view_indices = [index for index, view in enumerate(views) if view.vision_path is not None]
    frames_by_view = load_multiview_media_units(
        [WorkUnit(run=partial(load_view, index)) for index in view_indices], label="camera condition media load"
    )
    condition_frames: list[torch.Tensor | None] = [None] * len(views)
    for index, frames in zip(view_indices, frames_by_view, strict=True):
        condition_frames[index] = frames
    return condition_frames


def completion_view_indexes(sample: OmniSampleArgs, has_condition_frames: Sequence[bool]) -> list[int]:
    """``inference.py:1983-1996``: the known cameras' indexes of a view-completion sample (``[]`` when every camera or no camera
    has frames); refused without a transfer hint, logged as the original does."""
    is_view_completion = any(has_condition_frames) and not all(has_condition_frames)
    if not is_view_completion:
        return []
    if not sample.transfer_hints:
        raise ValueError(COMPLETION_WITHOUT_TRANSFER)
    known = [index for index, has_frames in enumerate(has_condition_frames) if has_frames]
    generated = [index for index, has_frames in enumerate(has_condition_frames) if not has_frames]
    log.info(f"Detected multiview view completion: known_view_indexes={known}, generated_view_indexes={generated}.")
    return known


def check_first_chunk_starts_at_zero(sample: OmniSampleArgs, caption_chunks: Sequence[Any]) -> None:
    """``inference.py:3824-3828``: on the caption path a view-completion sample's first chunk must start at frame 0."""
    assert sample.multiview is not None
    if sample.multiview.is_view_completion and caption_chunks[0].frame_start != 0:
        raise ValueError(
            "Multiview view-completion caption inference requires the first caption chunk "
            f"to start at frame 0, got frame_start={caption_chunks[0].frame_start}."
        )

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

"""Joint RGB/LiDAR replay helpers of the multiview Transfer AR route (INT-06c).

The seven joint helpers of ``models/utils/multiview_ar.py`` at main T. Their host is the Interactive pipeline; the
Joint Self-Forcing executor passes ``self.pipeline`` to the branch builders. The multiview Transfer AR backend and its
session, replay-context and host types are the landed Self-Forcing receiver's (``self_forcing_ar_backend.py``,
``ar_layout.py``, ``model/mot/causal/multiview_ar.py``; tracked change, Area A decision on the tracked change/tracked change overlap); the
joint replay cache types stay with the model (``model/mot/causal/multiview_ar.py``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.generator.processors.multiview import slice_camera_major_frames
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.data.sequence_packing.generator.packers import mark_modality_as_clean_condition
from cosmos_framework.model.mot.causal.kv_cache import JointChunkMemory, TeacherForcingMemoryState
from cosmos_framework.model.mot.causal.multiview_ar import JointARCache, JointARChunk

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.interactive.pipeline import InteractiveMoTPipeline


def _conditioned_target(
    latent: torch.Tensor,  # [1,C,T,H,W]
    mask: torch.Tensor,  # [T,1,1]
) -> torch.Tensor:  # [1,C,T,H,W]
    """Discard every unconditioned target value before any model forward."""
    condition = mask.to(device=latent.device, dtype=torch.bool).reshape(1, 1, -1, 1, 1)  # [1,1,T,1,1]
    return torch.where(condition, latent, torch.zeros_like(latent))  # [1,C,T,H,W]


def _validate_persistent_chunks(chunks: list[JointARChunk], vision_condition: int, lidar_condition: int) -> None:
    """Check whether persistent K/V can replace replay for the complete chunk schedule.

    Persistent K/V reuses stored clean history instead of rebuilding it through replay,
    but cannot currently handle:

    1. A causal chunk missing frames from a sensor present elsewhere in the clip.
       Whole-stream LiDAR dropout is supported; RGB must always be present.
    2. User-provided RGB/LiDAR target conditioning extending beyond the first
       chunk containing generated targets. Later conditioned queries may read
       earlier noisy target representations in replay; substituting stored clean
       K/V is not equivalent. Conditioning within the first generated chunk is safe.

    For either case, use the replay K/V mechanism by setting joint_ar_use_persistent_kv=False.
    This check raises rather than silently falling back to replay.
    """
    has_lidar = any(chunk.lidar_frames for chunk in chunks)
    if not chunks or any(not chunk.vision_frames or (has_lidar and not chunk.lidar_frames) for chunk in chunks):
        raise ValueError(
            "Persistent joint K/V requires RGB and every present sensor in every causal chunk. "
            "Use the replay K/V mechanism: set joint_ar_use_persistent_kv=False."
        )
    first_generated_step = next(
        (
            chunk.step
            for chunk in chunks
            if any(frame >= vision_condition for frame in chunk.vision_frames)
            or any(frame >= lidar_condition for frame in chunk.lidar_frames)
        ),
        None,
    )
    if first_generated_step is not None and any(
        chunk.step > first_generated_step
        and (
            any(frame < vision_condition for frame in chunk.vision_frames)
            or any(frame < lidar_condition for frame in chunk.lidar_frames)
        )
        for chunk in chunks
    ):
        raise ValueError(
            "Persistent joint K/V supports target conditioning only through the first generated chunk; "
            "later conditioning can read noisy replay history. Use the replay K/V mechanism: "
            "set joint_ar_use_persistent_kv=False."
        )


def _prefix_data(
    data: GenerationDataClean,
    *,
    vision_target: torch.Tensor,  # [1,Cv,V*Tv,Hv,Wv]
    lidar_target: torch.Tensor,  # [1,Cl,Tl,Hl,Wl]
    num_views: int,
    chunk: JointARChunk,
) -> GenerationDataClean:
    """Keep complete sensor chunks, with no future target or control positions."""
    assert data.x0_tokens_vision is not None and data.x0_tokens_lidar is not None
    if data.temporal_positions_vision is not None:
        raise ValueError("Joint AR currently requires the training latent-index temporal positions")
    return replace(
        data,
        raw_state_vision=None,
        raw_state_lidar=None,
        x0_tokens_vision=[
            slice_camera_major_frames(
                data.x0_tokens_vision[0], num_views, 0, chunk.vision_prefix_end
            ),  # [1,Cv,V*Tv_prefix,Hv,Wv]
            slice_camera_major_frames(vision_target, num_views, 0, chunk.vision_prefix_end),  # [1,Cv,V*Tv_prefix,Hv,Wv]
        ],
        x0_tokens_lidar=[
            data.x0_tokens_lidar[0][:, :, : chunk.lidar_prefix_end],  # [1,Cl,Tl_prefix,Hl,Wl]
            lidar_target[:, :, : chunk.lidar_prefix_end],  # [1,Cl,Tl_prefix,Hl,Wl]
        ],
    )


def _build_replay_branch(
    host: InteractiveMoTPipeline,
    plans: list[SequencePlan],
    data: GenerationDataClean,
    text_tokens: list[list[int]],
    *,
    persistent_cache: JointARCache | None = None,
) -> tuple[PackedSequence, TeacherForcingMemoryState]:
    """Use the actual joint training clean/noisy passes, including caption isolation."""
    pack = host._pack_input_sequence(plans, text_tokens, data, torch.zeros(1, dtype=torch.float32))  # timestep: [1]
    pack.to_cuda()
    host._cast_generated_tokens_to_precision(pack)
    host._validate_teacher_forcing_pack(pack)
    # Replay recomputes clean K/V for the complete causal prefix unless the
    # student's no-grad rollout already captured the same clean target history.
    memory = host._build_clean_tf_cache(
        net=host.net,
        packed_sequence=pack,
        gen_data_clean=data,
        memory_info={},
        detach_clean_kv=True,
        **({"persistent_cache": persistent_cache} if persistent_cache is not None else {}),
    )
    return pack, memory


def _current_chunk_data(
    data: GenerationDataClean,
    vision_target: torch.Tensor,  # [1,Cv,V*Tv,Hv,Wv]
    lidar_target: torch.Tensor | None,  # [1,Cl,Tl,Hl,Wl] or None
    num_views: int,
    chunk: JointARChunk,
) -> GenerationDataClean:
    """Materialize only this shared-clock chunk, keeping control/target pairing."""
    assert data.x0_tokens_vision is not None
    frames = vision_target.shape[2] // num_views
    if data.temporal_positions_vision is not None:
        raise ValueError("Joint AR currently requires the training latent-index temporal positions")
    indexes = [view * frames + frame for view in range(num_views) for frame in chunk.vision_frames]
    lidar = None
    if data.x0_tokens_lidar is not None:
        assert lidar_target is not None
        lidar = [
            data.x0_tokens_lidar[0][:, :, list(chunk.lidar_frames)],
            lidar_target[:, :, list(chunk.lidar_frames)],
        ]  # each [1,Cl,C_lidar,Hl,Wl]
    else:
        assert lidar_target is None
    return replace(
        data,
        raw_state_vision=None,
        raw_state_lidar=None,
        x0_tokens_vision=[
            data.x0_tokens_vision[0][:, :, indexes],
            vision_target[:, :, indexes],
        ],  # each [1,Cv,V*C_rgb,Hv,Wv]
        x0_tokens_lidar=lidar,
    )


def _build_persistent_branch(
    host: InteractiveMoTPipeline,
    plans: list[SequencePlan],
    data: GenerationDataClean,
    text: list[list[int]],
    cache: JointARCache,
    chunk: JointARChunk,
    *,
    clean: bool = False,
) -> tuple[PackedSequence, JointChunkMemory]:
    """Prepare current-chunk inputs for attention against persistent history K/V."""
    local_plans = [
        replace(
            plans[0],
            condition_frame_indexes_vision=[
                i for i, frame in enumerate(chunk.vision_frames) if frame in plans[0].condition_frame_indexes_vision
            ],
            condition_frame_indexes_lidar=[
                i for i, frame in enumerate(chunk.lidar_frames) if frame in plans[0].condition_frame_indexes_lidar
            ],
        )
    ]
    pack = host._pack_input_sequence(local_plans, text, data, torch.zeros(1))  # timestep: [1]
    host._validate_teacher_forcing_pack(pack)
    assert pack.vision is not None
    modalities = [pack.vision] if pack.lidar is None else [pack.vision, pack.lidar]
    original_masks = [mask.clone() for modality in modalities for mask in modality.condition_mask]  # list of [V*C,1,1]
    cache.prepare(pack, chunk.vision_frames, chunk.lidar_frames)
    if clean:
        for modality in modalities:
            mark_modality_as_clean_condition(modality)
    pack.teacher_forcing_pass = "clean" if clean else "noisy"
    pack.teacher_forcing_original_condition_masks_sensors = original_masks
    pack.to_cuda()
    host._cast_generated_tokens_to_precision(pack)
    return pack, cache.memory


def _commit_persistent_joint_chunk(
    host: InteractiveMoTPipeline,
    plans: list[SequencePlan],
    data: GenerationDataClean,
    branches: list[tuple[list[list[int]], JointARCache]],
    chunk: JointARChunk,
) -> None:
    """Store a finalized chunk's clean K/V and attention metadata in persistent history.

    Prior persistent history metadata stays unchanged.
    """
    for text, cache in branches:
        pack, memory = _build_persistent_branch(host, plans, data, text, cache, chunk, clean=True)
        cache.memory.spans = cache.spans
        try:
            host.denoise(data_batch_packed=pack, memory=memory)
            cache.commit_metadata()
        finally:
            cache.memory.spans = None

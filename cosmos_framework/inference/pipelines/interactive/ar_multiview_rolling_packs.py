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

"""Pack and tensor helpers of the rolling-KV multiview Transfer AR loop (RF-032-4 T4c-A2; split from the loop, no-file-bloat rule).

Moved from main T ``projects/cosmos3/cosmos3/models/utils/rolling_kv/rolling_transfer_ar.py``: ``_initial_target`` (:50-63),
``_chunk_data`` (:65-92), ``shift_rolling_positions`` (:94-126) and ``_build_branch_pack`` (:128-215). The first three are pure;
``_chunk_data`` adds the optional rolling-buffer slot mapping (``rolling_buffer_slot``) and is otherwise identical; ``_build_branch_pack`` differs by adaptation R1 only: the legacy ``host`` (``OmniMoTCausalModel``) is the executor host and the
members it read on ``self`` (``_pack_input_sequence``, ``config``, ``tokenizer_vision_gen``, ``net``,
``_cast_generated_tokens_to_precision``, ``_validate_teacher_forcing_pack``, ``ar_use_text_cache``) live on ``host.pipeline``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.generator.processors.multiview import slice_camera_major_frames
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.data.sequence_packing.generator.packers import mark_modality_as_clean_condition
from cosmos_framework.model.mot.causal.memory_modules import (
    ARTextLayerCache,  # exact import (refactor_rules: inference_exact_imports)
)
from cosmos_framework.model.mot.causal.multiview_ar import JointARChunk  # exact import (same row)
from cosmos_framework.model.mot.causal.rolling_kv.rolling_prompt import (
    RollingPromptPack,  # exact import (same row)
)
from cosmos_framework.model.mot.causal.rolling_kv.rolling_replay import (  # exact imports (same row)
    RollingReplayCache,
    RollingReplayRequest,
)
from cosmos_framework.model.mot.causal.rolling_kv.rolling_sink_rope import (
    prepare_media_sink_key_rotation,  # exact import (same row)
)


def _initial_target(
    target: torch.Tensor,
    num_views: int,
    condition_count: int,
    device: torch.device,  # target: [1,C,V*T,H,W]
) -> torch.Tensor:  # [1,C,V*T,H,W]
    """Read only explicitly observed targets, never future ground truth."""
    result = torch.zeros(target.shape, device=device, dtype=torch.float32)  # [1,C,V*T,H,W]
    if condition_count:
        frames = target.shape[2] // num_views
        indexes = [view * frames for view in range(num_views)]
        result[:, :, indexes] = target[:, :, indexes].to(device=device, dtype=torch.float32)  # [1,C,V,H,W]
    return result


def rolling_buffer_slot(frame: int, ring: int | None) -> int:
    """Return a latent frame's per-view backing-buffer slot.

    Args:
        frame: Absolute latent frame index.
        ring: None for full-horizon buffers (identity), otherwise the ring size of
            rolling buffers that hold the opening latent at slot 0 and frame f >= 1
            at slot 1 + (f - 1) % ring.
    """
    return frame if ring is None or frame == 0 else 1 + (frame - 1) % ring


def _chunk_data(
    data: GenerationDataClean,
    vision: torch.Tensor,  # [1,Cv,V*Tv,Hv,Wv]
    lidar: torch.Tensor | None,  # [1,Cl,Tl,Hl,Wl] or None
    num_views: int,
    chunk: JointARChunk,
    ring: int | None = None,
) -> GenerationDataClean:
    assert data.x0_tokens_vision is not None
    # A chunk never wraps the ring: after the opening latent, chunks start at 1 + k * ring.
    start = rolling_buffer_slot(chunk.vision_frames[0], ring)
    stop = start + len(chunk.vision_frames)
    assert ring is None or stop <= 1 + ring, (chunk, ring)
    lidar_items = None
    if lidar is not None:
        assert data.x0_tokens_lidar is not None
        lidar_start, lidar_stop = chunk.lidar_frames[0], chunk.lidar_frames[-1] + 1
        lidar_items = [
            data.x0_tokens_lidar[0][:, :, lidar_start:lidar_stop],
            lidar[:, :, lidar_start:lidar_stop],
        ]  # each [1,Cl,Tlc,Hl,Wl]
    return replace(
        data,
        raw_state_vision=None,
        raw_state_lidar=None,
        x0_tokens_vision=[
            slice_camera_major_frames(data.x0_tokens_vision[0], num_views, start, stop - start),
            slice_camera_major_frames(vision, num_views, start, stop - start),
        ],  # each [1,Cv,V*Tvc,Hv,Wv]
        x0_tokens_lidar=lidar_items,
    )


def shift_rolling_positions(
    pack: PackedSequence,
    *,
    vision_start: int,
    lidar_start: int,
    enable_fps_modulation: bool,
    base_fps: float,
    vision_temporal_compression: int,
    temporal_scale: float = 1.0,
) -> None:
    """Offset sensor RoPE only; caption positions and spatial grids stay fixed.

    The caller requires shared control/target vision positions, so each sensor
    starts at the caption boundary regardless of the local chunk length. Both
    sensor RoPE grids use the vision base temporal compression, as in training.
    """
    for modality, start in ((pack.vision, vision_start), (pack.lidar, lidar_start)):
        if modality is None:
            continue
        if not modality.seconds_per_frame or len(set(modality.seconds_per_frame)) != 1:
            raise ValueError("Rolling replay requires one sensor period per modality.")
        scale = modality.seconds_per_frame[0] * base_fps / vision_temporal_compression if enable_fps_modulation else 1
        if temporal_scale == 1.0:
            pack.position_ids[0, modality.sequence_indexes] += start * scale  # [S_modality]
            continue
        if not pack.position_ids.is_floating_point():
            pack.position_ids = pack.position_ids.float()  # [3,S]
        local_time = pack.position_ids[0, modality.sequence_indexes]  # [S_modality]
        origin = local_time.min()  # []
        pack.position_ids[0, modality.sequence_indexes] = (
            origin + (local_time - origin + start * scale) * temporal_scale
        )  # [S_modality]


def _build_branch_pack(
    host: Any,
    *,
    plan: SequencePlan,
    data: GenerationDataClean,
    text: list[list[int]],
    chunk: JointARChunk,
    cache: RollingReplayCache,
    clean: bool,
    prompt: RollingPromptPack | None = None,
) -> tuple[PackedSequence, RollingReplayRequest]:
    pipeline = host.pipeline  # R1
    pack = pipeline._pack_input_sequence([plan], text, data, torch.zeros(1))  # timestep: [1]
    expert = pipeline.config.diffusion_expert_config
    shift_rolling_positions(
        pack,
        vision_start=chunk.vision_frames[0],
        lidar_start=chunk.lidar_frames[0] if plan.has_lidar else 0,
        enable_fps_modulation=expert.enable_fps_modulation,
        base_fps=float(expert.base_fps),
        vision_temporal_compression=pipeline.tokenizer_vision_gen.temporal_compression_factor,
        temporal_scale=getattr(pipeline.config, "rolling_media_rope_scale", 1.0),
    )
    pack.to_cuda()
    age_cap = getattr(pipeline.config, "rolling_media_sink_age_cap_seconds", None)
    cache.sink_key_rotation = None
    if age_cap is not None:
        assert pack.vision is not None
        starts_seconds = [chunk.vision_frames[0] * pack.vision.seconds_per_frame[0]]
        if pack.lidar is not None:
            starts_seconds.append(chunk.lidar_frames[0] * pack.lidar.seconds_per_frame[0])
        cache.sink_key_rotation = prepare_media_sink_key_rotation(
            pipeline.net.language_model.model.rotary_emb,
            token_count=cache.initial_sink_token_count,
            chunk_start_seconds=min(starts_seconds),
            age_cap_seconds=age_cap,
            temporal_units_per_second=(
                float(expert.base_fps)
                / pipeline.tokenizer_vision_gen.temporal_compression_factor
                * getattr(pipeline.config, "rolling_media_rope_scale", 1.0)
            ),
        )
    cache.prompt_layout = None
    if prompt is not None:
        assert pack.vision is not None
        vision_period = pack.vision.seconds_per_frame[0]
        temporal_units = (
            float(expert.base_fps) / pipeline.tokenizer_vision_gen.temporal_compression_factor
            if expert.enable_fps_modulation
            else 1.0 / vision_period
        )
        cache.prompt_layout = prompt.prepare(
            pack,
            position_mode=getattr(pipeline.config, "rolling_text_position_mode", "fixed"),
            temporal_units_per_second=temporal_units * getattr(pipeline.config, "rolling_media_rope_scale", 1.0),
            chunk_start_seconds=chunk.vision_frames[0] * vision_period,
        )
    pipeline._cast_generated_tokens_to_precision(pack)
    pipeline._validate_teacher_forcing_pack(pack)
    condition_masks = [
        mask.clone()
        for modality in (pack.vision, pack.lidar)
        if modality is not None
        for mask in modality.condition_mask
    ]  # each [V*T,1,1]
    starts = (chunk.vision_frames[0],) * 2
    if plan.has_lidar:
        starts += (chunk.lidar_frames[0],) * 2
    request = RollingReplayRequest(
        step=chunk.step,
        frame_starts=starts,
        frames_per_chunk=int(pipeline.config.teacher_forcing_frames_per_chunk),
        pass_kind="clean" if clean else "noisy",
        condition_masks=condition_masks,
        history=cache.metadata,
        prompt_layout=cache.prompt_layout,
        text_cache_layers=(
            [ARTextLayerCache() for _ in cache.cache]
            if not clean and getattr(pipeline, "ar_use_text_cache", False)
            else None
        ),
    )
    if clean:
        for modality in (pack.vision, pack.lidar):
            if modality is not None:
                mark_modality_as_clean_condition(modality)
    setattr(pack, "rolling_replay_request", request)
    return pack, request

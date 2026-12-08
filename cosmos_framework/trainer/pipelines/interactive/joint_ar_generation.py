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

"""Non-rolling joint RGB/LiDAR sampling on the Interactive executor.

The solver, clock, CFG order, chunk seeds and persistent-cache restrictions follow legacy sample_joint_transfer_ar.
Packing and clean/noisy replay reuse trainer/pipelines/interactive/multiview_ar; weights and denoising stay on the pipeline.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch

from cosmos_framework.contracts.inference import ARGenerationInputs
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.runtime.manifests.interactive.mot import (
    JointARCache,
    JointARChunk,
    JointChunkMemory,
    TeacherForcingMemoryState,
    build_interactive_multiview_mask_items,
    joint_ar_chunks,
    multiview_conditioned_prefix_length,
)
from cosmos_framework.trainer.pipelines.interactive.multiview_ar import (
    _build_persistent_branch,
    _build_replay_branch,
    _commit_persistent_joint_chunk,
    _conditioned_target,
    _current_chunk_data,
    _prefix_data,
    _validate_persistent_chunks,
)


def sample_nonrolling_joint_ar(
    host: Any,
    inputs: ARGenerationInputs,
    *,
    guidance: float,
    seed: int,
    num_steps: int,
    shift: float,
    sampler_mode: Literal["rf", "distilled"],
    distilled_num_steps: int | None,
    joint_ar_use_persistent_kv: bool,
) -> dict[str, list[torch.Tensor]]:
    """Denoise both target streams on one sensor clock, using prefix replay or persistent clean history."""
    pipeline = host.pipeline
    plans, data = inputs.sequence_plans, inputs.gen_data_clean
    assert plans is not None and data.x0_tokens_vision is not None and data.x0_tokens_lidar is not None
    assert data.num_views_per_vision_item is not None and inputs.cond_text_tokens is not None
    num_views = data.num_views_per_vision_item[0]
    conditional_text, unconditional_text = inputs.cond_text_tokens, inputs.uncond_text_tokens
    initial_pack = pipeline._pack_input_sequence(plans, conditional_text, data, torch.zeros(1))  # timestep: [1]
    if initial_pack.vision is None or initial_pack.lidar is None:
        raise ValueError("The joint inference pack omitted a required modality")
    # Keep clock and prefix helpers independent of full transformer construction.

    sensor_items = build_interactive_multiview_mask_items(initial_pack)
    if len(sensor_items) != 1 or len(sensor_items[0]) != 4:
        raise ValueError("Joint AR requires the training [RGB control, RGB target, LiDAR control, LiDAR target] layout")
    rgb_control, rgb_item, lidar_control, lidar_item = sensor_items[0]
    if not (rgb_control.is_control and lidar_control.is_control) or rgb_item.is_control or lidar_item.is_control:
        raise ValueError("Joint AR sensor control/target roles differ from the training layout")
    vision_condition = multiview_conditioned_prefix_length(initial_pack.vision.condition_mask[1], num_views)
    lidar_condition = multiview_conditioned_prefix_length(initial_pack.lidar.condition_mask[1], 1)
    vision_target = _conditioned_target(data.x0_tokens_vision[1], initial_pack.vision.condition_mask[1]).to(
        device=pipeline.tensor_kwargs["device"], dtype=torch.float32
    )  # [1,Cv,V*Tv,Hv,Wv]
    lidar_target = _conditioned_target(data.x0_tokens_lidar[1], initial_pack.lidar.condition_mask[1]).to(
        device=pipeline.tensor_kwargs["device"], dtype=torch.float32
    )  # [1,Cl,Tl,Hl,Wl]
    frames_per_view = vision_target.shape[2] // num_views
    chunks = joint_ar_chunks(
        vision_frames=frames_per_view,
        lidar_frames=lidar_target.shape[2],
        vision_seconds_per_frame=rgb_item.seconds_per_frame,
        lidar_seconds_per_frame=lidar_item.seconds_per_frame,
        frames_per_chunk=int(pipeline.config.teacher_forcing_frames_per_chunk),
    )
    persistent_branches = None
    if joint_ar_use_persistent_kv:
        if pipeline._get_teacher_forcing_kv_implementation() != "multiview_maskless_kv":
            raise ValueError("Persistent joint K/V requires maskless attention")
        if pipeline.config.kv_cache_inference_size is not None or pipeline.config.attention_sink_size != 0:
            raise ValueError("Persistent joint K/V is unbounded in this phase; leave the window unset and sink at zero")
        _validate_persistent_chunks(chunks, vision_condition, lidar_condition)
        persistent_branches = [(conditional_text, JointARCache(initial_pack, pipeline.net.num_hidden_layers))]
        if guidance != 1.0 and unconditional_text is not None:
            reference = pipeline._pack_input_sequence(plans, unconditional_text, data, torch.zeros(1))  # timestep: [1]
            persistent_branches.append((unconditional_text, JointARCache(reference, pipeline.net.num_hidden_layers)))
    del initial_pack
    for chunk in chunks:
        _sample_joint_chunk(
            host,
            plans=plans,
            data=data,
            conditional_text=conditional_text,
            unconditional_text=unconditional_text,
            guidance=guidance,
            seed=seed,
            num_steps=num_steps,
            shift=shift,
            vision_target=vision_target,
            lidar_target=lidar_target,
            num_views=num_views,
            frames_per_view=frames_per_view,
            vision_condition=vision_condition,
            lidar_condition=lidar_condition,
            chunk=chunk,
            sampler_mode=sampler_mode,
            distilled_num_steps=distilled_num_steps,
            persistent_branches=persistent_branches,
            # The last chunk need not be retained: no later chunk reads its K/V.
            retain_history=persistent_branches is not None and chunk is not chunks[-1],
        )
    return {"vision": [vision_target], "lidar": [lidar_target]}


def _sample_joint_chunk(
    host: Any,
    *,
    plans: list[SequencePlan],
    data: GenerationDataClean,
    conditional_text: list[list[int]],
    unconditional_text: list[list[int]] | None,
    guidance: float,
    seed: int,
    num_steps: int,
    shift: float,
    vision_target: torch.Tensor,  # [1,Cv,V*Tv,Hv,Wv]
    lidar_target: torch.Tensor,  # [1,Cl,Tl,Hl,Wl]
    num_views: int,
    frames_per_view: int,
    vision_condition: int,
    lidar_condition: int,
    chunk: JointARChunk,
    sampler_mode: Literal["rf", "distilled"] = "rf",
    distilled_num_steps: int | None = None,
    persistent_branches: list[tuple[list[list[int]], JointARCache]] | None = None,
    retain_history: bool = True,
) -> None:
    """Denoise the current RGB/LiDAR chunk and cache its clean K/V if persistent history is needed."""
    pipeline = host.pipeline
    vision_frames = [frame for frame in chunk.vision_frames if frame >= vision_condition]
    lidar_frames = [frame for frame in chunk.lidar_frames if frame >= lidar_condition]
    if not vision_frames and not lidar_frames:
        if persistent_branches is not None and retain_history:
            current = _current_chunk_data(data, vision_target, lidar_target, num_views, chunk)
            _commit_persistent_joint_chunk(pipeline, plans, current, persistent_branches, chunk)
        return
    forward_data = (
        _prefix_data(data, vision_target=vision_target, lidar_target=lidar_target, num_views=num_views, chunk=chunk)
        if persistent_branches is None
        else _current_chunk_data(data, vision_target, lidar_target, num_views, chunk)
    )
    assert forward_data.x0_tokens_vision is not None and forward_data.x0_tokens_lidar is not None
    vision_indexes = [view * chunk.vision_prefix_end + frame for view in range(num_views) for frame in vision_frames]
    final_vision_indexes = [view * frames_per_view + frame for view in range(num_views) for frame in vision_frames]
    local_lidar_frames = lidar_frames
    if persistent_branches is not None:
        vision_indexes = [
            view * len(chunk.vision_frames) + i
            for view in range(num_views)
            for i, frame in enumerate(chunk.vision_frames)
            if frame >= vision_condition
        ]
        local_lidar_frames = [i for i, frame in enumerate(chunk.lidar_frames) if frame >= lidar_condition]
    vision_shape = (1, vision_target.shape[1], len(vision_indexes), *vision_target.shape[-2:])
    lidar_shape = (1, lidar_target.shape[1], len(lidar_frames), *lidar_target.shape[-2:])
    vision_size = math.prod(vision_shape)
    lidar_size = math.prod(lidar_shape)
    generator = torch.Generator(device=vision_target.device).manual_seed(seed + chunk.step)
    initial_noise = torch.randn(
        (1, vision_size + lidar_size), device=vision_target.device, dtype=torch.float32, generator=generator
    )  # [1,D_vision+D_lidar]
    if persistent_branches is None:
        cond_pack, cond_memory = _build_replay_branch(pipeline, plans, forward_data, conditional_text)
        uncond_branch = (
            _build_replay_branch(pipeline, plans, forward_data, unconditional_text)
            if guidance != 1.0 and unconditional_text is not None
            else None
        )
    else:
        branches = [
            _build_persistent_branch(pipeline, plans, forward_data, text, cache, chunk)
            for text, cache in persistent_branches
        ]
        cond_pack, cond_memory = branches[0]
        uncond_branch = branches[1] if len(branches) > 1 else None

    def branch_velocity(
        pack: PackedSequence,
        memory: TeacherForcingMemoryState | JointChunkMemory,
        noise: torch.Tensor,  # [1,D_vision+D_lidar]
        timestep: torch.Tensor,  # [1,1]
    ) -> torch.Tensor:  # [1,D_vision+D_lidar]
        assert pack.vision is not None and pack.lidar is not None
        noisy_vision = forward_data.x0_tokens_vision[1].clone()  # [1,Cv,V*Tv_forward,Hv,Wv]
        noisy_lidar = forward_data.x0_tokens_lidar[1].clone()  # [1,Cl,Tl_forward,Hl,Wl]
        noisy_vision[:, :, vision_indexes] = noise[:, :vision_size].reshape(vision_shape)  # [1,Cv,V*Tv_chunk,Hv,Wv]
        noisy_lidar[:, :, local_lidar_frames] = noise[:, vision_size:].reshape(lidar_shape)  # [1,Cl,Tl_chunk,Hl,Wl]
        pipeline._update_inference_pack_template(
            packed_sequence=pack,
            noise_x_vision=[forward_data.x0_tokens_vision[0], noisy_vision],  # list of [1,Cv,V*Tv_forward,Hv,Wv]
            noise_x_lidar=[forward_data.x0_tokens_lidar[0], noisy_lidar],  # list of [1,Cl,Tl_forward,Hl,Wl]
            noise_x_radar=None,
            noise_x_action=None,
            noise_x_sound=None,
            timestep=timestep,  # [1,1]
        )
        prediction = pipeline.denoise(data_batch_packed=pack, memory=memory)
        vision_velocity = prediction["preds_vision"][1]  # [1,Cv,V*Tv_forward,Hv,Wv]
        lidar_velocity = prediction["preds_lidar"][1]  # [1,Cl,Tl_forward,Hl,Wl]
        if vision_velocity.shape != noisy_vision.shape or lidar_velocity.shape != noisy_lidar.shape:
            raise ValueError("Joint model predictions must retain each input item's [1,C,T,H,W] shape")
        # Grid-stream decoding retains its singleton batch dimension. Select time,
        # preserving every channel before flattening for the shared diffusion solver.
        return torch.cat(
            [
                vision_velocity[:, :, vision_indexes].reshape(1, -1),
                lidar_velocity[:, :, local_lidar_frames].reshape(1, -1),
            ],
            dim=1,
        )  # [1,D_vision+D_lidar]

    def velocity(noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:  # [1,D], [1,1] -> [1,D]
        conditional = branch_velocity(cond_pack, cond_memory, noise, timestep)  # [1,D]
        if uncond_branch is None:
            return conditional  # [1,D]
        unconditional = branch_velocity(*uncond_branch, noise, timestep)  # [1,D]
        return unconditional + guidance * (conditional - unconditional)  # [1,D]

    # Match the joint SF-DMD RGB clock, including a final LiDAR-only chunk.
    # Keep chunk-based noise seeds independent of the schedule's frame index.
    schedule_frame_idx = chunk.vision_frames[0] if chunk.vision_frames else frames_per_view - 1
    denoised = host._run_ar_sampler(
        velocity,
        initial_noise,
        sampler_mode=sampler_mode,
        num_steps=num_steps,
        shift=shift,
        seed=seed,
        sample_idx=chunk.step,
        num_frames=frames_per_view,
        distilled_num_steps=distilled_num_steps,
        schedule_frame_idx=schedule_frame_idx,
    )  # [1,D_vision+D_lidar]
    if not torch.isfinite(denoised).all():
        raise FloatingPointError(f"Joint AR produced nonfinite latents in causal chunk {chunk.step}")
    vision_target[:, :, final_vision_indexes] = denoised[:, :vision_size].reshape(
        vision_shape
    )  # [1,Cv,V*Tv_chunk,Hv,Wv]
    lidar_target[:, :, lidar_frames] = denoised[:, vision_size:].reshape(lidar_shape)  # [1,Cl,Tl_chunk,Hl,Wl]
    if persistent_branches is not None and retain_history:
        current = _current_chunk_data(data, vision_target, lidar_target, num_views, chunk)
        # No later query reads the last chunk; do not run an unused clean forward.
        _commit_persistent_joint_chunk(pipeline, plans, current, persistent_branches, chunk)

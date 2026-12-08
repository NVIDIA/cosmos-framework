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


import math
from typing import Callable, Optional, TypeVar

import av as av
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.inference.sampling.velocity_postprocess import VelocityPostprocess
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

_T = TypeVar("_T")


def _item_counts_or_ones(counts: list[int] | None, n_samples: int) -> list[int]:
    return [1] * n_samples if counts is None else list(counts)


def _keep_last_items(items: list[_T] | None, counts: list[int]) -> list[_T] | None:
    """Drop leading control items; keep the last item of each sample, as with camera views."""
    if items is None:
        return None
    kept: list[_T] = []
    offset = 0
    for count in counts:
        if count > 0:
            kept.append(items[offset + count - 1])
            offset += count
    return kept


def _target_ranges_for_streams(
    token_streams: list[list[torch.Tensor] | None],
    count_streams: list[list[int]],
) -> list[list[tuple[int, int]]]:
    """Target ranges in packed ``[vision items | lidar items]`` order.

    Each stream keeps its last item per sample, the same way camera control
    views are dropped and the camera target is kept.
    """
    n_samples = len(count_streams[0]) if count_streams else 0
    ranges_per_sample: list[list[tuple[int, int]]] = [[] for _ in range(n_samples)]
    offsets = [0] * len(token_streams)
    for sample_idx in range(n_samples):
        flat_offset = 0
        for stream_idx, counts in enumerate(count_streams):
            tokens = token_streams[stream_idx]
            count = counts[sample_idx]
            if tokens is None or count <= 0:
                continue
            for item_idx in range(count):
                dim = math.prod(tokens[offsets[stream_idx] + item_idx].shape)
                if item_idx == count - 1:
                    ranges_per_sample[sample_idx].append((flat_offset, flat_offset + dim))
                flat_offset += dim
            offsets[stream_idx] += count
    return ranges_per_sample


def _gather_flat_ranges(tensor: torch.Tensor, ranges: list[tuple[int, int]]) -> torch.Tensor:
    if len(ranges) == 1:
        start, end = ranges[0]
        return tensor[start:end]
    return torch.cat([tensor[start:end] for start, end in ranges], dim=0)


def _scatter_mix_flat_ranges(
    v_full: torch.Tensor,
    v_nc: torch.Tensor,
    ranges: list[tuple[int, int]],
    control_guidance: float,
) -> torch.Tensor:
    """Mix no-control velocity into target items; leave control items untouched."""
    mixed = v_full.clone()
    offset = 0
    for start, end in ranges:
        width = end - start
        full_slice = v_full[start:end]
        nc_slice = v_nc[offset : offset + width]
        assert full_slice.shape == nc_slice.shape, (
            f"shape mismatch in control-CFG mix: full {full_slice.shape} vs no-control {nc_slice.shape}"
        )
        mixed[start:end] = nc_slice + control_guidance * (full_slice - nc_slice)
        offset += width
    return mixed


def _build_no_control_inference_state(
    sequence_plans: list[SequencePlan],
    gen_data_clean: GenerationDataClean,
) -> tuple[list[SequencePlan], GenerationDataClean, list[list[tuple[int, int]]]] | None:
    """Build a target-only counterpart of ``(sequence_plans, gen_data_clean)`` for
    control-CFG. Camera and LiDAR each keep their last item per sample and drop
    the leading control items, the same way multi-view transfer keeps the target
    camera view.

    Packed layout is ``[vision items | lidar items]``, so LiDAR control is not a
    prefix. The third return value is per-sample target ranges in that layout.

    Returns ``None`` when no sample has a control item to drop.
    """
    n_samples = len(sequence_plans)
    vision_counts = _item_counts_or_ones(gen_data_clean.num_vision_items_per_sample, n_samples)
    lidar_counts = [
        0
        if not plan.has_lidar
        else (
            int(gen_data_clean.num_lidar_items_per_sample[i])
            if gen_data_clean.num_lidar_items_per_sample is not None
            else 1
        )
        for i, plan in enumerate(sequence_plans)
    ]
    if all(n <= 1 for n in vision_counts) and all(n <= 1 for n in lidar_counts):
        return None

    assert gen_data_clean.x0_tokens_vision is not None
    new_x0_tokens_vision = _keep_last_items(gen_data_clean.x0_tokens_vision, vision_counts)
    new_raw_state_vision = _keep_last_items(gen_data_clean.raw_state_vision, vision_counts)
    new_temporal_positions_vision = _keep_last_items(gen_data_clean.temporal_positions_vision, vision_counts)
    new_num_views_per_vision_item = _keep_last_items(gen_data_clean.num_views_per_vision_item, vision_counts)
    new_x0_tokens_lidar = _keep_last_items(gen_data_clean.x0_tokens_lidar, lidar_counts)
    new_raw_state_lidar = _keep_last_items(gen_data_clean.raw_state_lidar, lidar_counts)
    target_ranges_per_sample = _target_ranges_for_streams(
        [gen_data_clean.x0_tokens_vision, gen_data_clean.x0_tokens_lidar],
        [vision_counts, lidar_counts],
    )

    gdc_nc = GenerationDataClean(
        rotary_cape_poses_per_sample=gen_data_clean.rotary_cape_poses_per_sample,
        batch_size=gen_data_clean.batch_size,
        is_image_batch=gen_data_clean.is_image_batch,
        raw_state_vision=new_raw_state_vision,
        x0_tokens_vision=new_x0_tokens_vision,
        fps_vision=gen_data_clean.fps_vision,
        temporal_positions_vision=new_temporal_positions_vision,  # type: ignore[arg-type]
        num_vision_items_per_sample=None,
        num_views_per_vision_item=new_num_views_per_vision_item,  # type: ignore[arg-type]
        vision_view_ids=_keep_last_items(gen_data_clean.vision_view_ids, vision_counts),  # per-item [V]
        raw_state_lidar=new_raw_state_lidar,
        x0_tokens_lidar=new_x0_tokens_lidar,
        fps_lidar=gen_data_clean.fps_lidar,
        num_lidar_items_per_sample=None,
        raw_state_action=gen_data_clean.raw_state_action,
        x0_tokens_action=gen_data_clean.x0_tokens_action,
        action_domain_id=gen_data_clean.action_domain_id,
        fps_action=gen_data_clean.fps_action,
        raw_action_dim=gen_data_clean.raw_action_dim,
        raw_state_sound=gen_data_clean.raw_state_sound,
        x0_tokens_sound=gen_data_clean.x0_tokens_sound,
        fps_sound=gen_data_clean.fps_sound,
    )

    sp_nc = [
        SequencePlan(
            has_text=sp.has_text,
            has_vision=sp.has_vision,
            condition_frame_indexes_vision=sp.condition_frame_indexes_vision,
            condition_view_indexes_vision=sp.condition_view_indexes_vision,
            share_vision_temporal_positions=False,
            vision_temporal_position_groups=None,
            has_lidar=sp.has_lidar,
            condition_frame_indexes_lidar=sp.condition_frame_indexes_lidar,
            has_action=sp.has_action,
            condition_frame_indexes_action=sp.condition_frame_indexes_action,
            action_start_frame_offset=sp.action_start_frame_offset,
            has_sound=sp.has_sound,
            condition_frame_indexes_sound=sp.condition_frame_indexes_sound,
        )
        for sp in sequence_plans
    ]

    return sp_nc, gdc_nc, target_ranges_per_sample


def build_control_cfg_postprocess(
    *,
    control_guidance: float,
    control_guidance_interval: Optional[list[float]] = None,
) -> Optional[
    Callable[..., Optional[Callable[[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float], list[torch.Tensor]]]]
]:
    """Return a ``velocity_postprocess_builder`` that injects control-CFG.

    Pass the returned builder to ``MoTPipelineExecutor.generate_samples_from_batch``.
    The builder is invoked once at the start of sampling with the prepared
    inference state; it builds the alternate (target-only) state and returns a
    per-step closure that mixes the conditional velocity with an extra forward
    pass that has all control items dropped. The model supplies the active text
    guidance scale so the requested control-CFG increment is not multiplied by
    text CFG when both guidance mechanisms are enabled.

    Returns ``None`` when control-CFG is a no-op (``control_guidance == 1.0``),
    so the model takes its fast single-forward path.
    """
    if control_guidance == 1.0:
        return None

    def builder(
        *,
        model: MoTPipeline,
        net: torch.nn.Module | None = None,
        cond_tokens: list[list[int]],
        sequence_plans: list[SequencePlan],
        gen_data_clean: GenerationDataClean,
    ) -> Optional[Callable[[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float], list[torch.Tensor]]]:
        nc_state = _build_no_control_inference_state(sequence_plans, gen_data_clean)
        if nc_state is None:
            log.warning(
                "control_guidance != 1.0 but no multi-item camera/LiDAR sample found; "
                "falling back to single-branch inference."
            )
            return None

        if any(sp.has_action or sp.has_sound for sp in sequence_plans):
            raise ValueError("control_guidance currently supports video transfer only, not action/sound generation.")

        sp_nc, gdc_nc, target_ranges = nc_state
        control_guidance_bounds: tuple[float, float] | None = None
        if control_guidance_interval is not None:
            if len(control_guidance_interval) != 2:
                raise ValueError(f"control_guidance_interval must be [lo, hi], got {control_guidance_interval}")
            control_guidance_bounds = (control_guidance_interval[0], control_guidance_interval[1])

        def control_active(timestep: torch.Tensor) -> bool:  # timestep: [B,1]
            return control_guidance_bounds is None or (
                control_guidance_bounds[0] < timestep[0].item() < control_guidance_bounds[1]
            )

        def cfg_branches(timestep: torch.Tensor) -> tuple[str, ...]:  # timestep: [B,1]
            # Declare the no-control forward while active. Changing the branch set
            # resets all diffusion-cache histories at the interval boundary.
            return ("cond_no_control",) if control_active(timestep) else ()

        def postprocess(
            cond_v_full: list[torch.Tensor],
            noise_x: list[torch.Tensor],
            timestep: torch.Tensor,
            text_guidance_scale: float,
        ) -> list[torch.Tensor]:  # cond_v_full/noise_x: list of [N_i], timestep: [B], returns list of [N_i]
            if not control_active(timestep):
                return cond_v_full

            if text_guidance_scale == 0.0:
                raise ValueError(
                    "control_guidance != 1.0 cannot be composed with text guidance scale 0.0 because "
                    "the text-CFG blend would discard every conditional control increment."
                )

            # Text CFG subsequently multiplies every change to the conditional
            # branch by its guidance scale. Compensate here so the final control
            # increment remains exactly (control_guidance - 1) * (full - no-control).
            effective_control_guidance = 1.0 + (control_guidance - 1.0) / text_guidance_scale

            # Camera and LiDAR each keep their target item. Those targets are not
            # always a packed suffix: joint is [cam_ctrl, cam_tgt, lidar_ctrl, lidar_tgt].
            noise_x_nc = [
                _gather_flat_ranges(nx, ranges) for nx, ranges in zip(noise_x, target_ranges, strict=True)
            ]  # list of [N_target_i]
            cond_v_nc = model._get_velocity(
                net=net,
                noise_x=noise_x_nc,
                timestep=timestep,
                text_tokens=cond_tokens,
                sequence_plans=sp_nc,
                gen_data_clean=gdc_nc,
                skip_text_tokens=False,
                has_noisy_actions=False,
            )  # list of [N_target_i]

            # Mix only the target items. Control tokens are already zeroed by the
            # velocity mask (fully conditioned), so leave those ranges untouched.
            return [
                _scatter_mix_flat_ranges(v_full_i, v_nc_i, ranges, effective_control_guidance)
                for v_full_i, v_nc_i, ranges in zip(cond_v_full, cond_v_nc, target_ranges, strict=True)
            ]  # list of [N_i]

        return VelocityPostprocess(apply=postprocess, cfg_branches=cfg_branches)

    return builder

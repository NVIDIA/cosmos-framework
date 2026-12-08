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

"""Top-level input sequence packing orchestration."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING

import torch

from cosmos_framework.data.sequence_packing.common.modality import ModalityData
from cosmos_framework.data.sequence_packing.common.sequence import (
    PackedSequence,
    PackedSequenceBuilder,
    SequencePlan,
)
from cosmos_framework.data.sequence_packing.common.temporal_causal import (
    pack_supertokens_temporal_causal,
)

if TYPE_CHECKING:
    from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean


def _get_optional_fps(
    fps_values: torch.Tensor | list[torch.Tensor | float] | None,
    index: int,
) -> float | None:
    """Return an optional FPS value as a float.

    Args:
        fps_values: Optional tensor/list of per-sample or per-item FPS values.
        index: Entry to read from ``fps_values``.

    Returns:
        FPS value as ``float`` when present, otherwise ``None``.
    """
    if fps_values is None or index >= len(fps_values):
        return None
    fps_value = fps_values[index]  # []
    if isinstance(fps_value, torch.Tensor):
        return float(fps_value.item())
    return float(fps_value)


def validate_cross_view_fps(
    sequence_plans: list[SequencePlan],
    gen_data_clean: GenerationDataClean,
) -> None:
    """Require real capture clocks for cross-view attention.

    Call before packing replaces absent FPS with a fallback clock. Single-view,
    single-sensor samples have no cross-view edges and need no capture clock here.
    Control items share their target's view groups, so item count alone does not
    make a sample cross-view. Sensor FPS remains indexed by sample, not by vision item.
    """
    vision_cursor = 0
    for sample_idx, plan in enumerate(sequence_plans):
        vision_views = 0
        if plan.has_vision:
            num_items = (
                gen_data_clean.num_vision_items_per_sample[sample_idx]
                if gen_data_clean.num_vision_items_per_sample is not None
                else 1
            )
            vision_views = (
                max(gen_data_clean.num_views_per_vision_item[vision_cursor : vision_cursor + num_items], default=0)
                if gen_data_clean.num_views_per_vision_item is not None
                else 1
            )
            vision_cursor += num_items
        if vision_views + int(plan.has_lidar) + int(plan.has_radar) <= 1:
            continue
        for modality, present, fps_values, fps_idx in (
            ("vision", plan.has_vision, gen_data_clean.fps_vision, sample_idx),
            ("lidar", plan.has_lidar, gen_data_clean.fps_lidar, sample_idx),
            ("radar", plan.has_radar, gen_data_clean.fps_radar, sample_idx),
        ):
            if not present:
                continue
            fps = _get_optional_fps(fps_values, fps_idx)
            if fps is None or fps <= 0 or not math.isfinite(fps):
                raise ValueError(
                    "Multiview attention requires positive, finite "
                    f"fps_{modality} for sample {sample_idx}; got {fps!r}."
                )


def validate_multiview_action_start_frame_offset(sequence_plans: list[SequencePlan]) -> None:
    """Refuse action rows that do not start at video frame 1 under multiview attention.

    Call only when multiview attention lays the pack out. The multiview mask times action row r
    at video frame r + 1, independently of the plan (see ``_multiview_sensor_mask_items``). An
    initial-state row (Case B, offset 0) or history rows (negative offset) would sit earlier in
    mRoPE than in the mask, so refuse them. Two-way attention packs keep any offset.
    """
    for sample_idx, plan in enumerate(sequence_plans):
        if plan.has_action and plan.action_start_frame_offset != 1:
            raise ValueError(
                "The multiview layout requires action_start_frame_offset=1 (action row r is the step into "
                f"video frame r + 1); sample {sample_idx} has action_start_frame_offset="
                f"{plan.action_start_frame_offset}, from an initial-state action row (Case B) or "
                "history action rows."
            )


def resolve_item_condition_frames(
    stream_condition_frames: list[int],
    *,
    item_idx: int,
    num_items: int,
    latent_t: int,
    group_size: int | None = None,
) -> list[int]:
    """Return the clean (conditioning) latent frames of one item of a stream.

    With several items, all but the last are clean controls and the last carries the plan's
    ``stream_condition_frames``, which is the positional convention the packer has always
    followed. Shared with the inference decode path so the packer's notion of which items are
    generated and the decoder's cannot drift apart.

    ``group_size`` (surround radar: ``SequencePlan.radar_items_per_sensor``) applies the same rule
    within each consecutive group of that many items, one group per sensor; None treats all items
    as one group.
    """
    if group_size is not None:
        if group_size < 1 or num_items % group_size:
            raise ValueError(f"{num_items} items do not split into groups of {group_size}")
        return resolve_item_condition_frames(
            stream_condition_frames, item_idx=item_idx % group_size, num_items=group_size, latent_t=latent_t
        )
    if num_items > 1 and item_idx < num_items - 1:
        return list(range(latent_t))
    return stream_condition_frames


def is_item_generated(
    stream_condition_frames: list[int],
    *,
    item_idx: int,
    num_items: int,
    latent_t: int,
    group_size: int | None = None,
) -> bool:
    """Whether any latent frame of one item is noised, and so supervised or sampled."""
    condition_frames = resolve_item_condition_frames(
        stream_condition_frames, item_idx=item_idx, num_items=num_items, latent_t=latent_t, group_size=group_size
    )
    clean_frames = {idx for idx in condition_frames if 0 <= idx < latent_t}
    return len(clean_frames) < latent_t


def expand_multiview_condition_frame_indexes(
    condition_frame_indexes_vision: list[int],
    *,
    condition_view_indexes_vision: list[int] | None,
    num_views: int,
    latent_t: int,
) -> list[int]:
    """Map per-view-local latent frame indexes to camera-major flat indexes.

    Per-camera VAE encoding concatenates view latents as
    ``[view0 frames | view1 frames | ...]``. ``SequencePlan.condition_frame_indexes_vision``
    stores the same per-view-local indexes used for single-view transfer (e.g. ``[0]`` for
    one conditioning frame). When ``num_views > 1``, expand so each listed local frame is
    conditioned for every selected camera. Complete camera views listed in
    ``condition_view_indexes_vision`` are then unioned into the resulting flat indexes.
    """
    condition_view_indexes_vision = condition_view_indexes_vision or []
    if len(condition_view_indexes_vision) != len(set(condition_view_indexes_vision)):
        raise ValueError(
            "condition_view_indexes_vision must not contain duplicate camera indexes: "
            f"got {condition_view_indexes_vision}."
        )
    invalid_view_indexes = [idx for idx in condition_view_indexes_vision if not (0 <= idx < num_views)]
    if invalid_view_indexes:
        raise ValueError(
            "condition_view_indexes_vision contains camera indexes outside the sampled view range "
            f"[0, {num_views}): {invalid_view_indexes}."
        )
    if num_views <= 1 and not condition_view_indexes_vision:
        return condition_frame_indexes_vision
    if not condition_frame_indexes_vision and not condition_view_indexes_vision:
        return []
    if latent_t % num_views != 0:
        raise ValueError(
            "Multiview vision conditioning requires latent_t divisible by num_views: "
            f"got latent_t={latent_t}, num_views={num_views}."
        )

    frames_per_view = latent_t // num_views
    expanded: list[int] = []
    seen: set[int] = set()
    for local_frame_idx in condition_frame_indexes_vision:
        if not (0 <= local_frame_idx < frames_per_view):
            continue
        for view_idx in range(num_views):
            flat_idx = view_idx * frames_per_view + local_frame_idx
            if flat_idx not in seen:
                seen.add(flat_idx)
                expanded.append(flat_idx)
    for view_idx in condition_view_indexes_vision:
        for local_frame_idx in range(frames_per_view):
            flat_idx = view_idx * frames_per_view + local_frame_idx
            if flat_idx not in seen:
                seen.add(flat_idx)
                expanded.append(flat_idx)
    return sorted(expanded)


def is_vision_item_generated(
    stream_condition_frames: list[int],
    *,
    condition_view_indexes_vision: list[int] | None,
    item_idx: int,
    num_items: int,
    latent_t: int,
    num_views: int,
) -> bool:
    """Whether any latent frame of one camera item is noised, on the packer's expanded mask.

    The packer resolves the item's clean frames, then expands the per-view indexes across every camera of a
    camera-major item (``expand_multiview_condition_frame_indexes``). Callers that decide which camera items are
    drawn as generated (the sampling preview) must use the same expanded mask: comparing the unexpanded per-view
    indexes with the full camera-major length labels a fully conditioned multiview camera as generated. The
    sampler's own return keeps the unexpanded rule so joint inference still receives that camera.
    """
    condition_frames = expand_multiview_condition_frame_indexes(
        resolve_item_condition_frames(
            stream_condition_frames, item_idx=item_idx, num_items=num_items, latent_t=latent_t
        ),
        condition_view_indexes_vision=condition_view_indexes_vision,
        num_views=num_views,
        latent_t=latent_t,
    )
    clean_frames = {idx for idx in condition_frames if 0 <= idx < latent_t}
    return len(clean_frames) < latent_t


def uses_single_timestep(input_timesteps: torch.Tensor) -> bool:
    """Whether every entry of ``input_timesteps`` is the same scalar.

    This gates the timestep-embedding fast path in
    ``Cosmos3VFMNetwork._embed_packed_timesteps``, which embeds ``timesteps[:1]``
    and broadcasts the result over every noisy token. The flag is therefore a
    statement about timestep *values*: it must be false whenever any two noised
    tokens carry different timesteps, and it is safe whenever they do not,
    regardless of batch size or tensor shape.

    Callers hold a CPU tensor -- ``pack_input_sequence`` rejects CUDA input --
    so reading the values costs no device synchronization.
    """
    if input_timesteps.numel() == 0:
        return False
    flat = input_timesteps.reshape(-1)
    return bool((flat == flat[0]).all())


def pack_input_sequence(
    sequence_plans: list[SequencePlan],
    input_text_indexes: list[list[int]],
    gen_data_clean: GenerationDataClean,
    input_timesteps: torch.Tensor,
    special_tokens: dict[str, int],
    max_num_tokens: int | None = None,
    latent_patch_size: int = 1,
    skip_text_tokens: bool = False,
    include_end_of_generation_token: bool = False,
    unified_3d_mrope_reset_spatial_ids: bool = True,
    unified_3d_mrope_temporal_modality_margin: int = 0,
    enable_fps_modulation: bool = False,
    base_fps: float = 24.0,
    sound_base_temporal_compression_factor: int | None = None,
    temporal_compression_factor: int = 4,
    vision_temporal_position_mode: str = "latent_index",
    video_temporal_causal: bool = False,
    action_dim: int = 32,
    initial_mrope_temporal_offset: int | float | list[int | float] = 0,
    lidar_temporal_compression_factor: int | None = None,
    radar_temporal_compression_factor: int | None = None,
    lidar_patch_spatial_hw: int | tuple[int, int] | None = None,
    radar_patch_spatial_hw: int | tuple[int, int] | None = None,
) -> PackedSequence:
    """
    Pack a sequence of input strings and VAE latents into a packed tensor format.
    Uses SequencePlan to determine which modalities are present for each sample,
    and maintains separate indices for text, vision, action, and sound to handle variable modality presence.

    Args:
        sequence_plans: List of SequencePlan items describing which modalities are present.
        input_text_indexes: List of text token ID sequences (only for samples where has_text=True).
        gen_data_clean: GenerationDataClean containing vision, LiDAR, action, and sound tensors.
            - x0_tokens_vision: Vision tensors for samples where has_vision=True
            - x0_tokens_lidar: LiDAR tensors for samples where has_lidar=True
            - x0_tokens_radar: Radar tensors for samples where has_radar=True
            - x0_tokens_action: Action tensors for samples where has_action=True
            - x0_tokens_sound: Sound tensors (list of [C, T]) for samples where has_sound=True
        input_timesteps: Diffusion timesteps for each sample. Shape (B,) or (B, 1) for
            teacher_forcing/none (all frames share the same sigma), or (B, T_max) for
            diffusion_forcing (per-frame independent sigma). Entries are extracted per
            sample as a float (numel==1) or Tensor(T_max,) for per-frame indexing.
        special_tokens: Dictionary containing special token IDs (eos_token_id, start_of_generation, end_of_generation)
        max_num_tokens: Maximum number of tokens in the packed sequence
        latent_patch_size: Patch size used by the network to pack camera latents.
        lidar_patch_spatial_hw: LiDAR patch side or (height, width); None inherits latent_patch_size.
        radar_patch_spatial_hw: Radar patch side or (height, width); None inherits latent_patch_size.
        skip_text_tokens: If True, skip packing text tokens
        include_end_of_generation_token: If True, append end-of-generation token
        unified_3d_mrope_reset_spatial_ids: If True (default), spatial (H, W) indices
            start from 0 for each vision segment. If False, spatial indices are offset
            by the temporal offset (Qwen2VL-style).
        unified_3d_mrope_temporal_modality_margin: Extra temporal offset inserted between
            text and generation modalities.
        enable_fps_modulation: If True, scale temporal position IDs based on video FPS
            to reflect real time. Requires fps_vision in gen_data_clean.
            Uses the same flag as diffusion_expert_config.enable_fps_modulation.
        base_fps: Base FPS for normalization (default 24.0).
            Uses the same value as diffusion_expert_config.base_fps.
        sound_base_temporal_compression_factor: Base temporal compression factor for sound FPS scaling.
            ``None`` preserves the current behavior where sound advances at ``base_fps`` positions/sec.
        temporal_compression_factor: VAE temporal compression factor (default 4).
            Obtained from the VAE tokenizer at runtime.
        vision_temporal_position_mode: Temporal coordinates used for unified_3d_mrope vision tokens.
            "latent_index" uses latent-frame indexes; "uniae_source_right_edge" uses
            per-latent positions from gen_data_clean.temporal_positions_vision.
        video_temporal_causal: If True, pack vision and optional action as temporal-causal
            supertokens instead of separate modality blocks.
        action_dim: Action feature dimension used when temporal-causal packing creates
            null action tokens.
        initial_mrope_temporal_offset: Initial temporal cursor used by autoregressive
            inference to seed mRoPE positions. A scalar applies to every sample; a
            list supplies one offset per sample for batched prompts with different
            cached text lengths.
        lidar_temporal_compression_factor: Temporal compression of the LiDAR VAE, obtained
            from the LiDAR tokenizer at runtime. With the sweep rate in
            ``gen_data_clean.fps_lidar`` it places LiDAR latents on the same real-time axis
            as the camera, the way action tokens are placed on it.

    Returns:
        PackedSequence containing all packed tensors and metadata. See PackedSequence for field details.
    """
    del max_num_tokens

    assert special_tokens is not None, "Special tokens must be provided"
    assert isinstance(input_timesteps, torch.Tensor), "input_timesteps must be a tensor"
    if input_timesteps.is_cuda:
        raise ValueError("input_timesteps must be on CPU, not CUDA")
    if isinstance(input_text_indexes, torch.Tensor):
        raise ValueError("input_text_tokens must be a list, not a tensor")

    supported_vision_temporal_position_modes = {"latent_index", "uniae_source_right_edge"}
    if vision_temporal_position_mode not in supported_vision_temporal_position_modes:
        raise ValueError(
            "Unsupported vision_temporal_position_mode: "
            f"{vision_temporal_position_mode}. Supported modes: {supported_vision_temporal_position_modes}."
        )
    has_any_vision = any(plan.has_vision for plan in sequence_plans)
    explicit_vision_temporal_positions_active = vision_temporal_position_mode != "latent_index" and has_any_vision
    has_multiview_vision_items = (
        has_any_vision
        and gen_data_clean.num_views_per_vision_item is not None
        and any(num_views > 1 for num_views in gen_data_clean.num_views_per_vision_item)
    )
    has_view_conditioning = any(plan.condition_view_indexes_vision for plan in sequence_plans)
    if has_view_conditioning and video_temporal_causal:
        raise NotImplementedError("View completion is not supported by video_temporal_causal packing.")
    num_action_items = sum(1 for plan in sequence_plans if plan.has_action)
    num_views_per_action_item = gen_data_clean.num_views_per_action_item
    if num_views_per_action_item is not None:
        if len(num_views_per_action_item) != num_action_items:
            raise ValueError(
                "num_views_per_action_item must have one entry per dense action item: "
                f"got {len(num_views_per_action_item)} entries for {num_action_items} action item(s)."
            )
        if any(num_views <= 0 for num_views in num_views_per_action_item):
            raise ValueError(f"num_views_per_action_item values must be positive, got {num_views_per_action_item}.")
    has_multiview_action_items = num_views_per_action_item is not None and any(
        num_views > 1 for num_views in num_views_per_action_item
    )
    if has_multiview_vision_items and video_temporal_causal:
        raise NotImplementedError("video_temporal_causal=True is not wired for multiview vision items yet.")
    if has_multiview_action_items and video_temporal_causal:
        raise NotImplementedError("video_temporal_causal=True is not wired for multiview action items yet.")
    if explicit_vision_temporal_positions_active:
        if gen_data_clean.temporal_positions_vision is None:
            raise ValueError(
                f"vision_temporal_position_mode={vision_temporal_position_mode} requires "
                "gen_data_clean.temporal_positions_vision."
            )
        if gen_data_clean.x0_tokens_vision is not None and len(gen_data_clean.temporal_positions_vision) != len(
            gen_data_clean.x0_tokens_vision
        ):
            raise ValueError(
                "temporal_positions_vision must have one entry per x0_tokens_vision item, "
                f"got {len(gen_data_clean.temporal_positions_vision)} positions for "
                f"{len(gen_data_clean.x0_tokens_vision)} vision items."
            )
        if video_temporal_causal:
            raise NotImplementedError(
                "video_temporal_causal=True is not wired for explicit UniAE vision temporal positions yet."
            )
        if any(plan.has_action for plan in sequence_plans):
            raise NotImplementedError("Action packing is not wired for explicit UniAE vision temporal positions yet.")
        if initial_mrope_temporal_offset != 0:
            raise NotImplementedError(
                "Autoregressive mRoPE temporal offsets are not wired for explicit UniAE vision temporal positions yet."
            )
    if any(plan.has_lidar for plan in sequence_plans):
        if gen_data_clean.x0_tokens_lidar is None:
            raise ValueError("A sequence plan sets has_lidar, but gen_data_clean.x0_tokens_lidar is None.")
        if video_temporal_causal:
            raise NotImplementedError("Temporal-causal packing is not wired for the LiDAR stream yet.")
    if any(plan.has_radar for plan in sequence_plans):
        if gen_data_clean.x0_tokens_radar is None:
            raise ValueError("A sequence plan sets has_radar, but gen_data_clean.x0_tokens_radar is None.")
        if gen_data_clean.temporal_seconds_radar is not None:
            if len(gen_data_clean.temporal_seconds_radar) != len(gen_data_clean.x0_tokens_radar):
                raise ValueError(
                    "temporal_seconds_radar must have one entry per x0_tokens_radar item, got "
                    f"{len(gen_data_clean.temporal_seconds_radar)} for {len(gen_data_clean.x0_tokens_radar)}."
                )
            if not enable_fps_modulation:
                # Without FPS modulation no stream's positions are in seconds, so a measured scan
                # time has no shared axis to land on.
                raise ValueError("temporal_seconds_radar requires enable_fps_modulation=True.")
        if video_temporal_causal:
            raise NotImplementedError("Temporal-causal packing is not wired for the radar stream yet.")

    use_float_mrope_positions = enable_fps_modulation or explicit_vision_temporal_positions_active

    if isinstance(initial_mrope_temporal_offset, list) and len(initial_mrope_temporal_offset) != len(sequence_plans):
        raise ValueError(
            "initial_mrope_temporal_offset must contain one value per sequence plan, "
            f"got {len(initial_mrope_temporal_offset)} offsets for {len(sequence_plans)} plans."
        )

    # Initialize mutable builder state for sequence construction.
    seq_builder = PackedSequenceBuilder(uses_single_timestep=uses_single_timestep(input_timesteps))

    # Configure 3D mRoPE on the builder.
    seq_builder._mrope_reset_spatial = unified_3d_mrope_reset_spatial_ids

    # Maintain separate indices for each modality
    idx_text = 0
    idx_vision = 0
    idx_lidar = 0
    idx_radar = 0
    radar_item_sensor_slots: list[int] = []  # surround radar: sensor slot of each packed radar item
    idx_action = 0
    idx_sound = 0
    null_action_flags: list[bool] = []  # collected from TC path; asserted consistent after the loop

    # Validate: all samples must have text (causal split is always required for two-way attention).
    # CFG dropout only drops text *content*, not the structural text split.
    if not skip_text_tokens:
        for plan in sequence_plans:
            assert plan.has_text, "All sequence plans must have has_text=True when skip_text_tokens=False"

    # Pack each sample based on its sequence plan
    for sample_idx, sequence_plan in enumerate(sequence_plans):
        sample_len = 0

        # mRoPE temporal offset resets per sample.
        # initial_mrope_temporal_offset is non-zero only for AR inference (frame N seeds at N*tcf).
        sample_initial_mrope_temporal_offset = (
            initial_mrope_temporal_offset[sample_idx]
            if isinstance(initial_mrope_temporal_offset, list)
            else initial_mrope_temporal_offset
        )
        seq_builder.begin_sample(sample_initial_mrope_temporal_offset)

        _ts = input_timesteps[sample_idx]
        input_timestep = _ts.item() if _ts.numel() == 1 else _ts  # float (TF) or Tensor(T_max,) (DF)

        # Pack text tokens if has_text=True and not skipped
        if sequence_plan.has_text and not skip_text_tokens:
            has_generation_for_sample = (
                sequence_plan.has_vision
                or sequence_plan.has_lidar
                or sequence_plan.has_radar
                or sequence_plan.has_action
                or sequence_plan.has_sound
            )
            if sequence_plan.text_view_ids is None:
                text_ids = input_text_indexes[idx_text]
                idx_text += 1
                text_sample_len = seq_builder.pack_text_tokens(
                    text_ids,
                    special_tokens,
                    has_generation=has_generation_for_sample,
                    use_float_positions=use_float_mrope_positions,
                )
            else:
                # Per-view captions: the sample owns one caption per camera, laid consecutively
                # in input_text_indexes, and they share the sample's single causal split.
                num_captions = len(sequence_plan.text_view_ids)
                text_ids_per_view = input_text_indexes[idx_text : idx_text + num_captions]
                if len(text_ids_per_view) != num_captions:
                    raise ValueError(
                        f"Sample {sample_idx} declares {num_captions} per-view captions but only "
                        f"{len(text_ids_per_view)} remain in input_text_indexes."
                    )
                idx_text += num_captions
                text_sample_len = seq_builder.pack_text_tokens_per_view(
                    text_ids_per_view,
                    sequence_plan.text_view_ids,
                    special_tokens,
                    has_generation=has_generation_for_sample,
                    use_float_positions=use_float_mrope_positions,
                )
            sample_len += text_sample_len

            # End of text modality, add an offset as the boundary between text and vision.
            seq_builder.advance_mrope_temporal_offset(unified_3d_mrope_temporal_modality_margin)

        # Save temporal offset before vision for action tokens (action uses same offset as vision start)
        vision_start_temporal_offset = seq_builder.mrope_temporal_offset

        # Pack vision (and optionally action) tokens
        if video_temporal_causal and sequence_plan.has_vision:
            # Temporal causal path: when sequence_plan.has_action=True, interleaved supertokens
            # [action_t, vision_t]; when False, supertokens are just vision patches.
            # Transfer training owns two aligned vision items (clean control, then target).
            # Pack both as separate payloads while sharing their temporal mRoPE grid; the
            # teacher-forcing attention path uses the recorded item lengths to keep control
            # and target visibility distinct.
            num_vis = (
                gen_data_clean.num_vision_items_per_sample[sample_idx]
                if gen_data_clean.num_vision_items_per_sample is not None
                else 1
            )
            if num_vis not in (1, 2):
                raise ValueError(
                    "Temporal-causal packing supports one vision item, or exactly two aligned "
                    f"transfer items (control + target); got {num_vis} items for sample {sample_idx}."
                )
            if num_vis == 2 and sequence_plan.has_action:
                raise ValueError("Temporal-causal transfer packing does not support action tokens.")
            if num_vis == 2 and not sequence_plan.share_vision_temporal_positions:
                raise ValueError(
                    "Temporal-causal transfer requires share_vision_temporal_positions=True "
                    "for aligned control and target frames."
                )

            # FPS is per logical sample, including samples with multiple vision items.
            vision_fps = _get_optional_fps(gen_data_clean.fps_vision, sample_idx)

            input_action_tokens_tc: torch.Tensor | None = None
            action_fps_tc = None
            if sequence_plan.has_action:
                input_action_tokens_tc = gen_data_clean.x0_tokens_action[idx_action]  # [B,T_action,D]
                action_fps_tc = _get_optional_fps(gen_data_clean.fps_action, idx_action)
                idx_action += 1

            vision_split_len = 0
            item_split_lens: list[int] = []
            item_temporal_offset = seq_builder.mrope_temporal_offset
            null_flag = False
            expected_transfer_shape: tuple[int, ...] | None = None
            for item_idx in range(num_vis):
                input_vision_tokens = gen_data_clean.x0_tokens_vision[idx_vision]  # [B,C,T,H,W]
                idx_vision += 1
                if num_vis == 2:
                    item_shape = tuple(input_vision_tokens.shape[2:])
                    if expected_transfer_shape is None:
                        expected_transfer_shape = item_shape
                    elif item_shape != expected_transfer_shape:
                        raise ValueError(
                            "Temporal-causal transfer requires aligned control and target latent shapes; "
                            f"got {expected_transfer_shape} and {item_shape}."
                        )
                    # Rewind before the target so control_t and target_t receive identical
                    # temporal coordinates. The target call advances the cursor back to the
                    # correct single-video high-water mark.
                    if item_idx > 0:
                        seq_builder.set_mrope_temporal_offset(item_temporal_offset)

                item_condition_frames = resolve_item_condition_frames(
                    sequence_plan.condition_frame_indexes_vision,
                    item_idx=item_idx,
                    num_items=num_vis,
                    latent_t=input_vision_tokens.shape[2],
                )
                item_split_len, item_null_flag = pack_supertokens_temporal_causal(
                    seq_builder=seq_builder,
                    input_vision_tokens=input_vision_tokens,
                    input_action_tokens=input_action_tokens_tc,
                    condition_frame_indexes_vision=item_condition_frames,
                    input_timestep=input_timestep,
                    latent_patch_size=latent_patch_size,
                    temporal_compression_factor=temporal_compression_factor,
                    action_dim=action_dim,
                    vision_fps=vision_fps,
                    action_fps=action_fps_tc,
                    enable_fps_modulation=enable_fps_modulation,
                    base_fps=base_fps,
                    pack_action_tokens=sequence_plan.has_action,
                )
                vision_split_len += item_split_len
                item_split_lens.append(item_split_len)
                null_flag = null_flag or item_null_flag

            if num_vis == 2:
                seq_builder.vision_item_split_lens.append(item_split_lens)
            null_action_flags.append(null_flag)
            # We assume all samples in a batch share the same has_action layout, so
            # stamp the supertoken layout constant directly here. This is the
            # single source of truth read by downstream attention / KV-cache
            # code (no recomputation in the network).
            seq_builder.num_action_tokens_per_supertoken = (
                temporal_compression_factor if sequence_plan.has_action else 0
            )
            sample_len += vision_split_len
            action_split_len = 0  # Already absorbed into vision_split_len
            lidar_split_len = 0  # Temporal-causal packing rejects LiDAR above
            radar_split_len = 0  # Temporal-causal packing rejects radar above

        else:
            # Standard path: vision and action packed separately
            if sequence_plan.has_vision:
                # Determine how many vision items this sample owns.
                # For multi-item samples (e.g. image editing), num_vision_items_per_sample
                # records [2, 2, ...]; for standard T2I/T2V it is None (1 item per sample).
                num_vis = (
                    gen_data_clean.num_vision_items_per_sample[sample_idx]
                    if gen_data_clean.num_vision_items_per_sample is not None
                    else 1
                )

                vision_split_len = 0
                # Per-item split lengths for multi-control attention routing.
                # Only tracked when control_weights are present (inference-only);
                # skipped during training to avoid unnecessary side effects.
                track_item_split_lens = gen_data_clean.control_weights is not None
                sample_item_split_lens: list[int] = []
                # Controlnet-style transfer: when set, all vision items share the same
                # temporal mRoPE grid. We snapshot the offset before the loop and
                # rewind to it before each item, so every item produces identical
                # temporal IDs. Each pack_vision_tokens call still advances the
                # offset internally; in shared-grid mode the post-loop offset equals
                # the first item's effective temporal span (T_view when temporal
                # positions are also shared across camera views).
                shared_grid = sequence_plan.share_vision_temporal_positions and num_vis > 1
                temporal_groups = sequence_plan.vision_temporal_position_groups
                if temporal_groups is not None:
                    if shared_grid:
                        raise ValueError(
                            "Use either share_vision_temporal_positions or vision_temporal_position_groups, not both."
                        )
                    if len(temporal_groups) != num_vis:
                        raise ValueError(
                            "vision_temporal_position_groups must have one entry per vision item, "
                            f"got {len(temporal_groups)} groups for {num_vis} items."
                        )
                # Items with a spatial scale place their patches in a finer item's coordinates
                # (LR conditioning of an HR target), so aligned items may differ in spatial size.
                spatial_scales = sequence_plan.vision_spatial_position_scales
                if spatial_scales is not None and len(spatial_scales) != num_vis:
                    raise ValueError(
                        "vision_spatial_position_scales must have one entry per vision item, "
                        f"got {len(spatial_scales)} scales for {num_vis} items."
                    )
                items_temporal_offset_snapshot = seq_builder.mrope_temporal_offset
                # State for selectively shared temporal grids:
                # - group_offsets records each group's starting mRoPE offset, which
                #   later members rewind to before packing.
                # - group_shapes and group_temporal_positions validate that members
                #   of a shared group use compatible latent grids and explicit IDs.
                # - grouped_end_offset tracks the furthest offset reached by either
                #   grouped or independent items, so downstream tokens follow all of them.
                group_offsets: dict[int, int | float] = {}
                grouped_end_offset: int | float = items_temporal_offset_snapshot
                group_shapes: dict[int, tuple[int, int, int]] = {}
                group_temporal_positions: dict[int, torch.Tensor] = {}
                shared_latent_t: int | None = None
                shared_patch_h: int | None = None
                shared_patch_w: int | None = None
                shared_temporal_positions: torch.Tensor | None = None
                # FPS is recorded per-sample (shape [B]); for multi-item samples
                # (transfer / image-edit) every vision item in this sample shares
                # the same conditioning FPS, so we read by sample_idx, not by the
                # flat idx_vision counter (which would alias to a neighbor sample's
                # fps and corrupt RoPE FPS modulation).
                sample_vision_fps = _get_optional_fps(gen_data_clean.fps_vision, sample_idx)

                for item_idx in range(num_vis):
                    flat_vision_idx = idx_vision
                    input_vision_tokens = gen_data_clean.x0_tokens_vision[flat_vision_idx]  # [1,C,T,H,W]
                    vision_temporal_positions: torch.Tensor | None = None
                    if explicit_vision_temporal_positions_active:
                        assert gen_data_clean.temporal_positions_vision is not None
                        vision_temporal_positions = gen_data_clean.temporal_positions_vision[flat_vision_idx]  # [T]
                        if vision_temporal_positions.shape[0] != input_vision_tokens.shape[2]:
                            raise ValueError(
                                "vision_temporal_positions must match latent_t for each vision item, "
                                f"got {vision_temporal_positions.shape[0]} positions and "
                                f"latent_t={input_vision_tokens.shape[2]} for item {flat_vision_idx}."
                            )
                    idx_vision += 1

                    item_condition_frames = resolve_item_condition_frames(
                        sequence_plan.condition_frame_indexes_vision,
                        item_idx=item_idx,
                        num_items=num_vis,
                        latent_t=input_vision_tokens.shape[2],
                    )

                    num_views = 1
                    if gen_data_clean.num_views_per_vision_item is not None:
                        num_views = gen_data_clean.num_views_per_vision_item[flat_vision_idx]
                    elif sequence_plan.condition_view_indexes_vision:
                        raise ValueError(
                            "condition_view_indexes_vision requires per-camera VAE metadata in "
                            "gen_data_clean.num_views_per_vision_item."
                        )
                    latent_t = input_vision_tokens.shape[2]
                    temporal_position_period: int | None = None
                    if num_views > 1:
                        if latent_t % num_views != 0:
                            raise ValueError(
                                "Aligning temporal positions across views requires latent_t divisible by num_views: "
                                f"got latent_t={latent_t}, num_views={num_views} for item {flat_vision_idx}."
                            )
                        temporal_position_period = latent_t // num_views
                    item_condition_frames = expand_multiview_condition_frame_indexes(
                        item_condition_frames,
                        condition_view_indexes_vision=sequence_plan.condition_view_indexes_vision,
                        num_views=num_views,
                        latent_t=latent_t,
                    )

                    item_spatial_scale = spatial_scales[item_idx] if spatial_scales is not None else None
                    item_group = temporal_groups[item_idx] if temporal_groups is not None else None
                    if item_group is not None:
                        item_shape = (
                            (input_vision_tokens.shape[2],)
                            if spatial_scales is not None
                            else (
                                input_vision_tokens.shape[2],
                                input_vision_tokens.shape[3],
                                input_vision_tokens.shape[4],
                            )
                        )
                        if item_group in group_shapes and item_shape != group_shapes[item_group]:
                            raise ValueError(
                                "Vision items sharing a temporal-position group must have equal latent shapes, "
                                f"got {item_shape} and {group_shapes[item_group]} for group {item_group}."
                            )
                        group_shapes.setdefault(item_group, item_shape)
                        if vision_temporal_positions is not None:
                            if item_group in group_temporal_positions:
                                expected_positions = group_temporal_positions[item_group]
                                if not torch.allclose(
                                    vision_temporal_positions.to(device=expected_positions.device), expected_positions
                                ):
                                    raise ValueError(
                                        "Vision items sharing a temporal-position group must have equal explicit "
                                        f"temporal positions for group {item_group}."
                                    )
                            else:
                                group_temporal_positions[item_group] = vision_temporal_positions
                        if item_group in group_offsets:
                            seq_builder.set_mrope_temporal_offset(group_offsets[item_group])
                        else:
                            group_offsets[item_group] = seq_builder.mrope_temporal_offset

                    if shared_grid:
                        item_latent_t = input_vision_tokens.shape[2]
                        item_latent_h = input_vision_tokens.shape[3]
                        item_latent_w = input_vision_tokens.shape[4]
                        if shared_latent_t is None:
                            shared_latent_t = item_latent_t
                            shared_patch_h = item_latent_h
                            shared_patch_w = item_latent_w
                        else:
                            assert item_latent_t == shared_latent_t, (
                                f"share_vision_temporal_positions requires equal latent_t across items, "
                                f"got item {item_idx} latent_t={item_latent_t} vs first={shared_latent_t}"
                            )
                            assert spatial_scales is not None or (
                                item_latent_h == shared_patch_h and item_latent_w == shared_patch_w
                            ), (
                                f"share_vision_temporal_positions requires equal spatial grid across items, "
                                f"got item {item_idx} (H,W)=({item_latent_h},{item_latent_w}) "
                                f"vs first=({shared_patch_h},{shared_patch_w})"
                            )
                        if vision_temporal_positions is not None:
                            if shared_temporal_positions is None:
                                shared_temporal_positions = vision_temporal_positions
                            else:
                                comparison_temporal_positions = vision_temporal_positions.to(
                                    device=shared_temporal_positions.device
                                )  # [T]
                                assert torch.allclose(comparison_temporal_positions, shared_temporal_positions), (
                                    "share_vision_temporal_positions requires equal explicit temporal positions "
                                    f"across vision items, got item {item_idx} positions "
                                    f"{vision_temporal_positions.tolist()} vs first "
                                    f"{shared_temporal_positions.tolist()}."
                                )
                        # Rewind so this item starts at the same temporal offset as item 0.
                        seq_builder.set_mrope_temporal_offset(items_temporal_offset_snapshot)

                    item_split_len = seq_builder.pack_vision_tokens(
                        input_vision_tokens=input_vision_tokens,
                        condition_frame_indexes_vision=item_condition_frames,
                        input_timestep=input_timestep,
                        latent_patch_size=latent_patch_size,
                        vision_fps=sample_vision_fps,
                        enable_fps_modulation=enable_fps_modulation,
                        base_fps=base_fps,
                        temporal_compression_factor=temporal_compression_factor,
                        vision_temporal_positions=vision_temporal_positions,
                        temporal_position_period=temporal_position_period,
                        spatial_position_scale=item_spatial_scale,
                    )
                    if temporal_groups is not None:
                        grouped_end_offset = max(grouped_end_offset, seq_builder.mrope_temporal_offset)
                    vision_split_len += item_split_len
                    if track_item_split_lens:
                        sample_item_split_lens.append(item_split_len)

                if temporal_groups is not None:
                    seq_builder.set_mrope_temporal_offset(max(grouped_end_offset, seq_builder.mrope_temporal_offset))
                if track_item_split_lens:
                    seq_builder.vision_item_split_lens.append(sample_item_split_lens)
                sample_len += vision_split_len

            else:
                vision_split_len = 0

            # Pack LiDAR tokens if has_lidar=True. They follow this sample's vision items, so
            # the packed stream reads [camera items | LiDAR items] and the multiview mask can
            # describe the sample as one item list.
            if sequence_plan.has_lidar:
                num_lidar = (
                    gen_data_clean.num_lidar_items_per_sample[sample_idx]
                    if gen_data_clean.num_lidar_items_per_sample is not None
                    else 1
                )
                if lidar_temporal_compression_factor is None:
                    raise ValueError("lidar_temporal_compression_factor must be set when has_lidar=True")

                sample_lidar_fps = _get_optional_fps(gen_data_clean.fps_lidar, sample_idx)
                if sample_lidar_fps is None:
                    raise ValueError("sample_lidar_fps must be set when has_lidar=True")

                # Both sensors of a sample were cut from one window, so every LiDAR item starts
                # where the vision items started and the sample's clock ends at whichever stream
                # reaches furthest -- a 9.4 s camera clip and the sweeps taken during it.
                streams_end_offset = seq_builder.mrope_temporal_offset

                lidar_split_len = 0
                for item_idx in range(num_lidar):
                    input_lidar_tokens = gen_data_clean.x0_tokens_lidar[idx_lidar]  # [1,C,T,H,W]
                    idx_lidar += 1

                    item_condition_frames = resolve_item_condition_frames(
                        sequence_plan.condition_frame_indexes_lidar,
                        item_idx=item_idx,
                        num_items=num_lidar,
                        latent_t=input_lidar_tokens.shape[2],
                    )

                    seq_builder.set_mrope_temporal_offset(vision_start_temporal_offset)
                    lidar_split_len += seq_builder.pack_lidar_tokens(
                        input_lidar_tokens=input_lidar_tokens,
                        condition_frame_indexes_lidar=item_condition_frames,
                        input_timestep=input_timestep,
                        latent_patch_size=(
                            latent_patch_size if lidar_patch_spatial_hw is None else lidar_patch_spatial_hw
                        ),
                        lidar_fps=sample_lidar_fps,
                        enable_fps_modulation=enable_fps_modulation,
                        base_fps=base_fps,
                        temporal_compression_factor=lidar_temporal_compression_factor,
                        base_temporal_compression_factor=temporal_compression_factor,
                    )
                    streams_end_offset = max(streams_end_offset, seq_builder.mrope_temporal_offset)

                seq_builder.set_mrope_temporal_offset(streams_end_offset)
                sample_len += lidar_split_len
            else:
                lidar_split_len = 0

            # Pack radar tokens if has_radar=True. They follow this sample's LiDAR items, so
            # the packed stream reads [camera items | LiDAR items | radar items] and the
            # multiview mask still sees one item list per sample.
            if sequence_plan.has_radar:
                num_radar = (
                    gen_data_clean.num_radar_items_per_sample[sample_idx]
                    if gen_data_clean.num_radar_items_per_sample is not None
                    else 1
                )
                if radar_temporal_compression_factor is None:
                    raise ValueError("radar_temporal_compression_factor must be set when has_radar=True")

                sample_radar_fps = _get_optional_fps(gen_data_clean.fps_radar, sample_idx)
                if sample_radar_fps is None:
                    raise ValueError("sample_radar_fps must be set when has_radar=True")

                # Radar was cut from the same window as the other sensors, so each radar item
                # starts where the vision items started and only extends the sample's clock if
                # its scans outlast them.
                streams_end_offset = seq_builder.mrope_temporal_offset

                radar_split_len = 0
                for item_idx in range(num_radar):
                    input_radar_tokens = gen_data_clean.x0_tokens_radar[idx_radar]  # [1,C,T,H,W]
                    # Surround radar: a corner's scans sit at their measured times; the front (None) keeps the grid.
                    scan_seconds = (
                        gen_data_clean.temporal_seconds_radar[idx_radar]  # [T]
                        if gen_data_clean.temporal_seconds_radar is not None
                        else None
                    )
                    idx_radar += 1

                    group_size = sequence_plan.radar_items_per_sensor
                    item_condition_frames = resolve_item_condition_frames(
                        sequence_plan.condition_frame_indexes_radar,
                        item_idx=item_idx,
                        num_items=num_radar,
                        latent_t=input_radar_tokens.shape[2],
                        group_size=group_size,
                    )
                    sensor_group = 0 if group_size is None else item_idx // group_size
                    radar_item_sensor_slots.append(
                        sensor_group
                        if sequence_plan.radar_sensor_slots is None
                        else sequence_plan.radar_sensor_slots[sensor_group]
                    )

                    seq_builder.set_mrope_temporal_offset(vision_start_temporal_offset)
                    radar_split_len += seq_builder.pack_radar_tokens(
                        input_radar_tokens=input_radar_tokens,
                        condition_frame_indexes_radar=item_condition_frames,
                        input_timestep=input_timestep,
                        latent_patch_size=(
                            latent_patch_size if radar_patch_spatial_hw is None else radar_patch_spatial_hw
                        ),
                        radar_fps=sample_radar_fps,
                        enable_fps_modulation=enable_fps_modulation,
                        base_fps=base_fps,
                        temporal_compression_factor=radar_temporal_compression_factor,
                        base_temporal_compression_factor=temporal_compression_factor,
                        scan_seconds=scan_seconds,
                        attends_captions=sequence_plan.radar_attends_captions,
                    )
                    streams_end_offset = max(streams_end_offset, seq_builder.mrope_temporal_offset)

                seq_builder.set_mrope_temporal_offset(streams_end_offset)
                sample_len += radar_split_len
            else:
                radar_split_len = 0

            # Pack action tokens if has_action=True
            if sequence_plan.has_action:
                input_action_tokens = gen_data_clean.x0_tokens_action[idx_action]  # [T_action,D]
                action_fps = _get_optional_fps(gen_data_clean.fps_action, idx_action)
                action_num_views = 1
                if num_views_per_action_item is not None:
                    action_num_views = num_views_per_action_item[idx_action]
                idx_action += 1

                action_split_len = seq_builder.pack_action_tokens(
                    input_action_tokens=input_action_tokens,
                    condition_frame_indexes_action=sequence_plan.condition_frame_indexes_action,
                    input_timestep=input_timestep,
                    action_temporal_offset=vision_start_temporal_offset,
                    enable_fps_modulation=enable_fps_modulation,
                    base_fps=base_fps,
                    action_fps=action_fps,
                    base_temporal_compression_factor=temporal_compression_factor,
                    action_start_frame_offset=sequence_plan.action_start_frame_offset,
                    num_views=action_num_views,
                )
                sample_len += action_split_len
            else:
                action_split_len = 0

        # Pack sound tokens if has_sound=True
        if sequence_plan.has_sound:
            input_sound_tokens = gen_data_clean.x0_tokens_sound[idx_sound]
            sound_fps = _get_optional_fps(gen_data_clean.fps_sound, idx_sound)
            idx_sound += 1

            sound_split_len = seq_builder.pack_sound_tokens(
                input_sound_tokens=input_sound_tokens,
                condition_frame_indexes_sound=sequence_plan.condition_frame_indexes_sound,
                input_timestep=input_timestep,
                sound_temporal_offset=vision_start_temporal_offset,
                enable_fps_modulation=enable_fps_modulation,
                base_fps=base_fps,
                sound_fps=sound_fps,
                sound_base_temporal_compression_factor=sound_base_temporal_compression_factor,
            )
            sample_len += sound_split_len
        else:
            sound_split_len = 0

        # Add end-of-generation token if needed
        eov_len = 0
        has_any_generation = (
            sequence_plan.has_vision
            or sequence_plan.has_lidar
            or sequence_plan.has_radar
            or sequence_plan.has_action
            or sequence_plan.has_sound
        )
        if include_end_of_generation_token and has_any_generation:
            eov_len = seq_builder.append_end_of_generation_token(
                token_id=special_tokens["end_of_generation"],
                use_float_mrope_positions=use_float_mrope_positions,
            )
            sample_len += eov_len

        combined_split_len = (
            vision_split_len + lidar_split_len + radar_split_len + action_split_len + sound_split_len + eov_len
        )
        seq_builder.finish_sample(combined_split_len, sample_len)

    # Assert consistent null_action_supertokens across all TC samples, then set once
    if null_action_flags:
        assert len(set(null_action_flags)) == 1, (
            f"Inconsistent null_action_supertokens across samples: {null_action_flags}. "
            "All samples in a batch must have the same structure (all training or all AR inference)."
        )
        seq_builder.null_action_supertokens = null_action_flags[0]

    # Finalize and return packed data
    packed = seq_builder.finalize(
        gen_data_clean=gen_data_clean,
    )
    if any(plan.has_radar and plan.radar_items_per_sensor is not None for plan in sequence_plans):
        packed.radar_item_sensor_slots = radar_item_sensor_slots
    # Loss normalization counts logical owners, not flattened control/target items.
    # Keep this metadata outside the token layout so attention packing is unchanged.
    for name in ("vision", "lidar", "radar", "action", "sound"):
        counts = getattr(gen_data_clean, f"num_{name}_items_per_sample", None)
        packed.modality_sample_ids[name] = [
            sample_index
            for sample_index, plan in enumerate(sequence_plans)
            if getattr(plan, f"has_{name}")
            for _ in range(counts[sample_index] if counts is not None else 1)
        ]
    return packed


def make_teacher_forcing_clean_pack(
    packed_seq: PackedSequence,
) -> PackedSequence:
    """Return a clean replay pack with generated modalities treated as conditions."""
    clean_pack = copy.deepcopy(packed_seq)
    for modality in (clean_pack.vision, clean_pack.lidar, clean_pack.action, clean_pack.sound):
        if modality is not None:
            mark_modality_as_clean_condition(modality)
    return clean_pack


def mark_modality_as_clean_condition(modality: ModalityData) -> None:
    """Clear noised-token metadata for a finalized modality in the TF clean pass."""
    modality.condition_mask = [torch.ones_like(mask) for mask in modality.condition_mask]  # list[[N_modality]]
    modality.mse_loss_indexes = torch.empty(
        0, dtype=modality.mse_loss_indexes.dtype, device=modality.mse_loss_indexes.device
    )  # [0]
    modality.timesteps = torch.empty(0, dtype=modality.timesteps.dtype, device=modality.timesteps.device)  # [0]
    modality.noisy_frame_indexes = [
        torch.empty(0, dtype=indexes.dtype, device=indexes.device) for indexes in modality.noisy_frame_indexes
    ]  # list of [0]

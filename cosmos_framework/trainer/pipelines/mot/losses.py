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

"""Rectified-flow matching loss (vision / action / sound modalities).

Compatible items share packed, variable-length reductions. Tensor arithmetic is
batched while per-item normalization and logical-sample logging stay unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import torch

from cosmos_framework.datasets.generator.action.utils.unified_action_schema import (
    UNIFIED_ACTION_DIM,
    UNIFIED_ACTION_SLOT_GROUPS,
)
from cosmos_framework.generation.diffusion.process import RectifiedFlow
from cosmos_framework.generation.diffusion.schedules import TrainTimeWeight
from cosmos_framework.trainer.pipelines.mot.spatial_loss import spatial_flow_loss

ACTION_SLOT_SAMPLE_LOSS_KEY = "_action_slot_sample_loss"
ACTION_SLOT_SAMPLE_COUNT_KEY = "_action_slot_sample_count"
# Bound temporary concatenations without padding videos to a common length.
# A single item larger than this budget is processed in its own group.
_PACKED_LOSS_ELEMENTS = 16 * 1024 * 1024
_LossBucket = tuple[int | None, bool, int | None, int, torch.dtype, torch.dtype, torch.dtype]


@dataclass(frozen=True)
class ActionSlotLossStats:
    """Detached per-sample slot losses and contribution indicators, shape ``[B,S]``."""

    sample_loss: torch.Tensor
    sample_count: torch.Tensor


@dataclass
class FlowMatchingLossItems:
    """Optional differentiable output for sample-aware supervised reductions.

    Logging uses the helper's timestep-unweighted return value, including any
    optional spatial weighting. Training reducers
    must use ``weighted_losses``, which includes per-frame timestep weights.
    ``valid`` excludes items with no supervised elements, including fully masked
    action channels. The legacy scalar reduction and logging outputs are unchanged.
    """

    weighted_losses: torch.Tensor | None = None  # [N_items]
    valid: torch.Tensor | None = None  # [N_items]


def _equal_width_chunks(indices: list[int], widths: list[int], numels: list[int]) -> list[list[int]]:
    """Split width-sorted items into equal-width runs within the packed element budget.

    ``numels`` follows ``indices``. A run starts a new chunk once adding an item would
    exceed ``_PACKED_LOSS_ELEMENTS``; a single larger item is processed alone.
    """
    chunks: list[list[int]] = []
    size = 0
    for item, numel in zip(indices, numels, strict=True):
        if not chunks or widths[chunks[-1][0]] != widths[item] or size + numel > _PACKED_LOSS_ELEMENTS:
            chunks.append([])
            size = 0
        chunks[-1].append(item)
        size += numel
    return chunks


def _loss_frame_sums(
    pred: torch.Tensor,  # [T,D]
    target: torch.Tensor,  # [T,D]
    noisy: torch.Tensor,  # [T]
    owners: torch.Tensor,  # [T]
    widths: torch.Tensor | None,  # [B] or None
    channel_mask: torch.Tensor | None,  # [B,D] or None
    time_weights: torch.Tensor | None,  # [T] or None
    row_weights: torch.Tensor | None,  # [T] or None
    collect_slots: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce features eagerly before the packed per-item reductions."""
    error = (pred - target).square()  # [T,D]
    if row_weights is not None:
        error = error * row_weights[:, None]  # [T,D]
    if widths is not None:
        channels = torch.arange(pred.shape[1], device=pred.device)  # [D]
        error = torch.where(channels[None, :] < widths[owners, None], error, 0)  # [T,D]
    if channel_mask is not None:
        error = error * channel_mask[owners]  # [T,D]
    masked = error * noisy[:, None]  # [T,D]
    # Accumulate before the final item reduction in FP32, as native mean does.
    # A half-precision frame sum can overflow even when its mean is small.
    accumulation_dtype = torch.float32 if masked.dtype in (torch.float16, torch.bfloat16) else masked.dtype
    unweighted = masked.sum(dim=1, dtype=accumulation_dtype)  # [T]
    if time_weights is None:
        weighted = masked  # [T,D]
        weighted_sums = unweighted  # [T]
    else:
        weighted = error * time_weights[:, None] * noisy[:, None]  # [T,D]
        accumulation_dtype = torch.float32 if weighted.dtype in (torch.float16, torch.bfloat16) else weighted.dtype
        weighted_sums = weighted.sum(dim=1, dtype=accumulation_dtype)  # [T]
    slots = (
        weighted[:, :UNIFIED_ACTION_DIM].detach() if collect_slots else pred.new_empty((0, 0))
    )  # [T,D_slot] or [0,0]
    return unweighted, weighted_sums, slots  # [T], [T], [T,D_slot] or [0,0]


def _packed_slot_stats(
    weighted_error: torch.Tensor,  # [T,D_slot]
    channel_mask: torch.Tensor,  # [B,D]
    widths: torch.Tensor,  # [B]
    lengths: torch.Tensor,  # [B]
    frame_counts: torch.Tensor,  # [B]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute all seven detached action metrics for every item together."""
    with torch.no_grad():
        channel_sums = torch.segment_reduce(weighted_error.float(), "sum", lengths=lengths, unsafe=True)  # [B,D_slot]
        slot_ids = torch.tensor(
            [index for index, (_, slot) in enumerate(UNIFIED_ACTION_SLOT_GROUPS) for _ in range(slot.start, slot.stop)],
            device="cpu",
        ).to(device=weighted_error.device, non_blocking=True)[: weighted_error.shape[1]]  # [D_slot]
        slot_ids = slot_ids[None, :].expand(channel_mask.shape[0], -1)  # [B,D_slot]
        zeros = channel_sums.new_zeros((channel_mask.shape[0], len(UNIFIED_ACTION_SLOT_GROUPS)))  # [B,S]
        slot_sums = zeros.scatter_add(1, slot_ids, channel_sums)  # [B,S]
        active = zeros.scatter_add(1, slot_ids, channel_mask[:, : weighted_error.shape[1]].float())  # [B,S]
        count = active.gt(0).float() * widths.eq(UNIFIED_ACTION_DIM)[:, None]  # [B,S]
        denominator = (frame_counts[:, None] * active).clamp(min=1)  # [B,S]
        return slot_sums / denominator * count, count  # [B,S], [B,S]


def compute_flow_matching_loss(
    pred: list[torch.Tensor],
    target: list[torch.Tensor],
    condition_mask: list[torch.Tensor],
    timesteps: torch.Tensor,
    has_valid_tokens: bool,
    rectified_flow: RectifiedFlow | list[RectifiedFlow],
    tensor_kwargs_fp32: dict,
    raw_action_dim: list[torch.Tensor | None] | None = None,
    action_valid_mask: list[torch.Tensor | None] | None = None,
    normalize_by_active: bool = False,
    exclude_fully_conditioned_items: bool = False,
    action_slot_stats: ActionSlotLossStats | None = None,
    item_losses: FlowMatchingLossItems | None = None,
    time_axis: int = 0,
    row_weights: list[torch.Tensor | None] | None = None,
    spatial_components: list[torch.Tensor | None] | None = None,
    spatial_metrics: dict[str, torch.Tensor] | None = None,
    spatial_group_names: tuple[str, ...] | None = None,
    unweighted_per_instance: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute flow matching loss for a modality.

    Args:
        pred: Predicted velocity field (list of tensors, one per sample).
        target: Target velocity field (list of tensors, one per sample).
            Under rectified flow the target is ``v = eps - x0``.
        condition_mask: Mask where 1 = clean/conditioning, 0 = noisy/generation (list of tensors).
        timesteps: Diffusion timesteps for time weighting. Shape [B,1] for
            base/teacher_forcing (all frames share one timestep) or [B,T_max]
            for diffusion_forcing (per-frame independent timesteps). Time weights
            are applied per-frame before averaging, so non-uniform weight functions
            are handled correctly.
        has_valid_tokens: Whether this modality has valid noisy tokens.
        rectified_flow: The rectified flow object for time weighting.
        tensor_kwargs_fp32: Dict of dtype/device kwargs forwarded to
            ``rectified_flow.train_time_weight``.
        raw_action_dim: Optional unpadded Action width for each sample.
        action_valid_mask: Optional per-sample channel-validity masks. Invalid
            action channels are excluded from both numerator and denominator.
        normalize_by_active: When True, normalize per-instance loss by the count of
            active (noisy) elements rather than all elements. Preserves the
            ``sum / active_count`` semantics needed for distillation critics where
            conditioned frames contribute no signal and should not dilute the
            denominator.
        exclude_fully_conditioned_items: When True, omit items with no noisy tokens
            from the final scalar mean while preserving their zero entries in the
            per-instance output. This prevents clean controls in flattened transfer
            samples from diluting the generated target loss.
        action_slot_stats: Optional collector for detached normalized per-sample
            losses over the canonical unified Action slots.
        item_losses: Optional collector for differentiable timestep-weighted item
            losses and supervision validity. Does not change the legacy reduction.
        time_axis: Temporal axis of the conditioning mask. The new reduction uses
            axis 1 for [C,T] sound predictions; default 0 preserves legacy weighting.
        row_weights: Optional per-sample ``[T,1]`` multipliers on the squared error
            (``None`` entries = no weighting). Used to upweight the frame-0 initial-state
            action row. Applied before the slot mask; denominators are unchanged, so a
            weight of ``w`` scales that row's contribution by exactly ``w``.
        spatial_components: Optional weighted region coverage, [G,T,H,W] per vision item.
            None entries preserve the uniform objective. Spatial normalization is per frame.
        spatial_metrics: Optional destination for detached spatial diagnostics.
        spatial_group_names: Names of the component channels for regional diagnostics.
        unweighted_per_instance: Report spatially unweighted per-instance errors while
            optimizing spatial_components. Caption ROI retains its ordinary FM metrics;
            the default preserves existing WSM diagnostics.

    Returns:
        tuple: A tuple containing two elements:
            - Flow matching loss (or dummy loss for gradient consistency).
            - Per-instance loss, including a zero entry per prediction when fully conditioned.
    """
    if not has_valid_tokens:
        # Dummy loss to maintain backward graph consistency across ranks
        dummy_loss = 0.0 * sum(p.sum() for p in pred)
        if item_losses is not None:
            item_losses.weighted_losses = torch.stack([p.sum() * 0.0 for p in pred])  # [N_items]
            item_losses.valid = torch.zeros(len(pred), dtype=torch.bool, device=dummy_loss.device)  # [N_items]
        if spatial_metrics is not None and spatial_components is not None:
            spatial_metrics["flow_matching_loss_vision_uniform"] = dummy_loss.detach()  # []
        # Policy/ID-only packs still have N vision items and N sigmas. Preserve
        # that logging contract while keeping the scalar FSDP dummy unchanged.
        return dummy_loss, dummy_loss.expand(len(pred))  # [N_items]

    if spatial_components is not None and len(spatial_components) != len(pred):
        raise ValueError("Spatial loss components must follow vision-item ownership")

    # condition_mask[i] is T-first with trailing singletons: [T,1,1] vision, [T,1] action.
    # Sound instead uses [1,T], with time_axis=1. Move time first before packing;
    # the remaining feature dimensions need not agree, only their total width.
    groups: dict[_LossBucket, list[int]] = {}
    frame_lengths: list[int] = []
    feature_widths: list[int] = []
    time_dims: list[int] = []
    flows: list[RectifiedFlow] = rectified_flow if isinstance(rectified_flow, list) else [rectified_flow] * len(pred)
    uniform_weights: list[bool] = []
    for i, (prediction, mask, flow) in enumerate(zip(pred, condition_mask, flows, strict=True)):
        length = mask.shape[time_axis]
        if row_weights is not None and row_weights[i] is not None and row_weights[i].shape[0] != length:
            raise ValueError(f"row_weights[{i}] has {row_weights[i].shape[0]} rows, action has {length}")
        time_dim = prediction.ndim - mask.ndim + time_axis
        width = prod(prediction.shape[:time_dim]) * prod(prediction.shape[time_dim + 1 :])
        raw_width = raw_action_dim[i] if raw_action_dim is not None else None  # [] or None
        valid_mask = action_valid_mask[i] if action_valid_mask is not None else None  # [D_mask] or None
        mask_width = valid_mask.numel() if valid_mask is not None else None
        if mask_width is not None and mask_width < width:
            # CPU metadata can be validated without a device read. CUDA widths are
            # checked together below, without turning device values into slice bounds.
            if raw_width is None or (raw_width.device.type == "cpu" and int(raw_width) > mask_width):
                raise ValueError(f"action_valid_mask width {mask_width} < action width {width}")
        uniform = isinstance(flow.train_time_weight, TrainTimeWeight) and flow.train_time_weight.weight == "uniform"
        # Channel widths and masks are per-item [B,D] tensors, so channel-masked items
        # still share one width per group. Every other item is reduced to per-frame sums
        # before the per-item reductions, which therefore span items of any width.
        channel_masked = raw_width is not None or mask_width is not None
        key = (
            width if channel_masked else None,
            raw_width is not None,
            mask_width,
            0 if uniform else id(flow),
            prediction.dtype,
            target[i].dtype,
            mask.dtype,
        )
        if spatial_components is None or spatial_components[i] is None:
            groups.setdefault(key, []).append(i)
        frame_lengths.append(length)
        feature_widths.append(width)
        time_dims.append(time_dim)
        uniform_weights.append(uniform)

    per_instance_losses: list[torch.Tensor] = []
    per_instance_weighted_losses: list[torch.Tensor] = []
    has_noisy_items: list[torch.Tensor] = []
    has_supervised_items: list[torch.Tensor] = []
    slot_losses: list[torch.Tensor] = []
    slot_counts: list[torch.Tensor] = []
    item_order: list[int] = []
    spatial_contributions: list[torch.Tensor] = []
    spatial_masses: list[torch.Tensor] = []
    uniform_losses: list[torch.Tensor] = []
    uniform_noisy_items: list[torch.Tensor] = []
    collect_uniform = spatial_metrics is not None and spatial_components is not None
    # Spatial normalization is per frame and cannot share the uniform packed
    # denominator. Keep these items separate, then restore original item order.
    for i, components_i in enumerate(spatial_components or []):
        if components_i is None:
            continue
        if raw_action_dim is not None or action_valid_mask is not None or time_axis != 0 or row_weights is not None:
            raise ValueError("Spatial weighting is only supported for vision without row weights")
        length = frame_lengths[i]
        sqerr_i = (pred[i] - target[i]) ** 2  # [1,C,T,H,W] or [C,T,H,W]
        noisy_mask_i = 1.0 - condition_mask[i]  # [T,1,1]
        ts_i = timesteps[i, :length] if timesteps.dim() > 1 else timesteps[i]  # [T] or [1]
        tw_i = flows[i].train_time_weight(ts_i, tensor_kwargs_fp32)  # [T] or [1]
        raw_i, weighted_i, valid_i, contribution_i, mass_i = spatial_flow_loss(
            sqerr_i,
            components_i,
            noisy_mask_i,
            tw_i,
            normalize_by_active,
            unweighted_per_instance=unweighted_per_instance,
        )  # [], [], [], [G], [G]
        per_instance_losses.append(raw_i.reshape(1))  # [1]
        per_instance_weighted_losses.append(weighted_i.reshape(1))  # [1]
        has_noisy_items.append(valid_i.reshape(1))  # [1]
        has_supervised_items.append(valid_i.reshape(1))  # [1]
        spatial_contributions.append(contribution_i)  # [G]
        spatial_masses.append(mass_i)  # [G]
        if collect_uniform:
            # Compare the same predictions with the baseline objective, independently
            # of spatial zero weights. Keep the usual time and conditioning weights.
            with torch.no_grad():
                error = sqerr_i.detach().movedim(time_dims[i], 0).reshape(length, -1)  # [T,D]
                noisy = noisy_mask_i.reshape(length)  # [T]
                weighted = error * tw_i.reshape(-1, 1) * noisy[:, None]  # [T,D]
                uniform = (
                    weighted.sum() / (noisy.sum().clamp_min(1) * error.shape[1])
                    if normalize_by_active
                    else weighted.mean()
                )  # []
                uniform_losses.append(uniform.reshape(1))  # [1]
                uniform_noisy_items.append(noisy.ne(0).any().reshape(1))  # [1]
        item_order.append(i)
        if action_slot_stats is not None:
            slot_losses.append(pred[i].new_zeros((1, len(UNIFIED_ACTION_SLOT_GROUPS))))  # [1,S]
            slot_counts.append(torch.zeros_like(slot_losses[-1]))  # [1,S]
    for group_items in groups.values():
        # Order equal-width items contiguously (stably) so each width's frames form one
        # slice of the group's per-frame tensors.
        indices = sorted(group_items, key=lambda item: feature_widths[item])
        first = indices[0]
        width = feature_widths[first]  # shared by all items of a channel-masked group
        device = pred[first].device
        host_lengths = [frame_lengths[i] for i in indices]
        lengths = torch.tensor(host_lengths, dtype=torch.long, device="cpu").to(device, non_blocking=True)  # [B]
        # Host-known offsets avoid repeat_interleave's dynamic-output-size sync.
        owners = torch.tensor(
            [row for row, length in enumerate(host_lengths) for _ in range(length)], dtype=torch.long, device="cpu"
        ).to(device, non_blocking=True)  # [T]
        condition = torch.cat([condition_mask[i].reshape(frame_lengths[i]) for i in indices])  # [T]
        noisy = 1.0 - condition  # [T]
        raw_widths = None
        widths = None
        if raw_action_dim is not None and raw_action_dim[first] is not None:
            raw_dims = [raw_action_dim[i] for i in indices]
            assert all(value is not None for value in raw_dims)
            raw_widths = torch.stack([value for value in raw_dims if value is not None]).to(
                device, non_blocking=True
            )  # [B]
            # Match Python's clipped (including negative) slice endpoints.
            widths = torch.where(raw_widths < 0, raw_widths + width, raw_widths).clamp(0, width)  # [B]
        error_dtype = torch.promote_types(pred[first].dtype, target[first].dtype)
        channel_mask = None
        if action_valid_mask is not None and action_valid_mask[first] is not None:
            masks = [action_valid_mask[i] for i in indices]
            assert all(mask is not None for mask in masks)
            channel_mask = torch.stack([mask.reshape(-1) for mask in masks if mask is not None]).to(
                device=device, dtype=error_dtype, non_blocking=True
            )  # [B,D_mask]
            if channel_mask.shape[1] < width:
                assert widths is not None
                torch._assert_async((widths <= channel_mask.shape[1]).all(), "action_valid_mask width < action width")
                channel_mask = torch.nn.functional.pad(channel_mask, (0, width - channel_mask.shape[1]))  # [B,D]
            else:
                channel_mask = channel_mask[:, :width]  # [B,D]
            if widths is not None:
                channel_mask = torch.where(
                    torch.arange(width, device=device)[None, :] < widths[:, None], channel_mask, 0
                )  # [B,D]

        time_weights = None
        packed_row_weights = None
        if row_weights is not None and any(row_weights[i] is not None for i in indices):
            # Preserve main's row weighting before channel masks and timestep weights;
            # absent per-item weights are identity multipliers in a mixed bucket.
            packed_row_weights = torch.cat(
                [
                    row_weights[i].to(device=device, dtype=error_dtype).reshape(frame_lengths[i])
                    if row_weights[i] is not None
                    else torch.ones(frame_lengths[i], device=device, dtype=error_dtype)
                    for i in indices
                ]
            )  # [T]
        unweighted_dtype = torch.promote_types(error_dtype, noisy.dtype)
        if uniform_weights[first]:
            # Ones still promote the weighted error to the timestep dtype.
            # Reuse the unweighted result only when that arithmetic is identical.
            weighted_dtype = torch.promote_types(torch.promote_types(error_dtype, timesteps.dtype), noisy.dtype)
            if weighted_dtype != unweighted_dtype:
                time_weights = torch.ones(1, dtype=timesteps.dtype, device=device).expand(owners.shape[0])  # [T]
        else:
            # tw_i gets the same temporal broadcasting as the original per-item
            # call, including one shared sigma or independently sampled frames.
            selected = torch.tensor(indices, dtype=torch.long, device="cpu").to(
                timesteps.device, non_blocking=True
            )  # [B]
            ts = timesteps.index_select(0, selected)  # [B] or [B,T_max]
            weights = flows[first].train_time_weight(ts, tensor_kwargs_fp32)  # [B] or [B,T_max]
            if weights.ndim == 1 or weights.shape[1] == 1:
                time_weights = weights.reshape(-1)[owners]  # [T]
            else:
                positions = torch.tensor(
                    [frame for length in host_lengths for frame in range(length)], dtype=torch.long, device="cpu"
                ).to(device, non_blocking=True)  # [T]
                time_weights = weights[owners, positions]  # [T]
            weighted_dtype = torch.promote_types(torch.promote_types(error_dtype, time_weights.dtype), noisy.dtype)
        reuse_weighted = uniform_weights[first] and weighted_dtype == unweighted_dtype
        collect_slots = action_slot_stats is not None and raw_widths is not None and channel_mask is not None
        # Reduce features to per-frame sums one equal-width chunk at a time, exactly as
        # before; the per-item reductions below then run once over all of them.
        unweighted_parts: list[torch.Tensor] = []
        weighted_parts: list[torch.Tensor] = []
        slot_parts: list[torch.Tensor] = []
        frame_start = 0
        for chunk in _equal_width_chunks(indices, feature_widths, [pred[i].numel() for i in indices]):
            chunk_width = feature_widths[chunk[0]]
            chunk_frames = sum(frame_lengths[i] for i in chunk)
            prediction_rows = [
                pred[i].movedim(time_dims[i], 0).reshape(frame_lengths[i], chunk_width) for i in chunk
            ]  # list[[T_i,D]]
            packed_pred = prediction_rows[0] if len(chunk) == 1 else torch.cat(prediction_rows)  # [T_c,D]
            del prediction_rows
            target_rows = [
                target[i].movedim(time_dims[i], 0).reshape(frame_lengths[i], chunk_width) for i in chunk
            ]  # list[[T_i,D]]
            packed_target = target_rows[0] if len(chunk) == 1 else torch.cat(target_rows)  # [T_c,D]
            del target_rows
            chunk_unweighted, chunk_weighted, chunk_slots = _loss_frame_sums(
                packed_pred,
                packed_target,
                noisy.narrow(0, frame_start, chunk_frames),
                owners.narrow(0, frame_start, chunk_frames),
                widths,
                channel_mask,
                time_weights.narrow(0, frame_start, chunk_frames) if time_weights is not None else None,
                packed_row_weights.narrow(0, frame_start, chunk_frames) if packed_row_weights is not None else None,
                collect_slots,
            )  # [T_c], [T_c], [T_c,D_slot] or [0,0]
            del packed_pred, packed_target
            unweighted_parts.append(chunk_unweighted)
            weighted_parts.append(chunk_weighted)
            slot_parts.append(chunk_slots)
            frame_start += chunk_frames
        unweighted = unweighted_parts[0] if len(unweighted_parts) == 1 else torch.cat(unweighted_parts)  # [T]
        weighted = weighted_parts[0] if len(weighted_parts) == 1 else torch.cat(weighted_parts)  # [T]
        slot_error = slot_parts[0] if len(slot_parts) == 1 or not collect_slots else torch.cat(slot_parts)
        # Like native sum, accumulate low-precision masks in FP32 before
        # converting the training denominator back to the mask's dtype.
        count_values = noisy.float() if noisy.dtype in (torch.float16, torch.bfloat16) else noisy  # [T]
        accumulated_counts = torch.segment_reduce(count_values, "sum", lengths=lengths, unsafe=True)  # [B]
        noisy_counts = accumulated_counts.to(noisy.dtype)  # [B]
        noisy_items = torch.segment_reduce(noisy.ne(0).to(noisy.dtype), "sum", lengths=lengths, unsafe=True).gt(
            0
        )  # [B]
        if channel_mask is not None:
            channels = channel_mask.sum(dim=1)  # [B]
            valid_channels = channel_mask.ne(0).any(dim=1)  # [B]
        else:
            channels = (
                widths
                if widths is not None
                else torch.tensor([feature_widths[i] for i in indices], dtype=torch.long, device="cpu").to(
                    device, non_blocking=True
                )
            )  # [B]
            valid_channels = channels.gt(0)  # [B]
        # Preserve the default mean contract: conditioned timesteps remain in
        # the denominator; only normalize_by_active excludes them. Channel
        # masks exclude invalid slots in both numerator and denominator.
        denominator = (noisy_counts if normalize_by_active else lengths) * channels  # [B]
        if normalize_by_active or channel_mask is not None:
            denominator = denominator.clamp(min=1)  # [B]
        plain_sums = torch.segment_reduce(unweighted, "sum", lengths=lengths, unsafe=True)  # [B]
        weighted_sums = (
            plain_sums if reuse_weighted else torch.segment_reduce(weighted, "sum", lengths=lengths, unsafe=True)
        )  # [B]
        if normalize_by_active or channel_mask is not None:
            # These branches used sum()/count rather than mean(): preserve
            # the sum's dtype conversion before the division, too.
            losses = plain_sums.to(unweighted_dtype) / denominator  # [B]
            weighted_losses = losses if reuse_weighted else weighted_sums.to(weighted_dtype) / denominator  # [B]
        else:
            losses = (plain_sums / denominator).to(unweighted_dtype)  # [B]
            weighted_losses = losses if reuse_weighted else (weighted_sums / denominator).to(weighted_dtype)  # [B]
        per_instance_losses.append(losses)
        per_instance_weighted_losses.append(weighted_losses)
        if collect_uniform:
            uniform_losses.append(weighted_losses.detach())  # [B]
            uniform_noisy_items.append(noisy_items)  # [B]
        has_noisy_items.append(noisy_items)
        has_supervised_items.append(noisy_items & valid_channels & lengths.gt(0))  # [B]
        item_order.extend(indices)
        if action_slot_stats is not None:
            if collect_slots:
                assert channel_mask is not None and raw_widths is not None
                # Slot logging has always counted noisy frames in FP32.
                slot_frames = lengths  # [B]
                if normalize_by_active:
                    slot_frames = (
                        accumulated_counts
                        if count_values.dtype == torch.float32
                        else torch.segment_reduce(noisy.float(), "sum", lengths=lengths, unsafe=True)
                    )  # [B]
                loss, count = _packed_slot_stats(
                    slot_error,
                    channel_mask,
                    raw_widths,
                    lengths,
                    slot_frames,
                )  # [B,S], [B,S]
            else:
                loss = pred[first].new_zeros((len(indices), len(UNIFIED_ACTION_SLOT_GROUPS)))  # [B,S]
                count = torch.zeros_like(loss)  # [B,S]
            slot_losses.append(loss)
            slot_counts.append(count)

    inverse_order = [0] * len(item_order)
    for position, item in enumerate(item_order):
        inverse_order[item] = position
    restore = torch.tensor(inverse_order, dtype=torch.long, device="cpu").to(
        pred[0].device, non_blocking=True
    )  # [N_items]
    per_instance_loss = torch.cat(per_instance_losses).index_select(0, restore)  # [N_items]
    per_instance_weighted_loss = torch.cat(per_instance_weighted_losses).index_select(0, restore)  # [N_items]
    if collect_uniform:
        assert spatial_metrics is not None
        uniform = torch.cat(uniform_losses)  # [N_items], order-independent reduction
        if exclude_fully_conditioned_items:
            active = torch.cat(uniform_noisy_items).to(uniform.dtype)  # [N_items]
            uniform_loss = (uniform * active).sum() / active.sum().clamp_min(1)  # []
        else:
            uniform_loss = uniform.mean()  # []
        spatial_metrics["flow_matching_loss_vision_uniform"] = uniform_loss.detach()  # []
    if spatial_metrics is not None and spatial_group_names is not None and spatial_contributions:
        contributions = torch.stack(spatial_contributions).sum(dim=0)  # [G]
        shares = contributions / contributions.sum().clamp_min(torch.finfo(torch.float32).tiny)  # [G]
        masses = torch.stack(spatial_masses).mean(dim=0)  # [G]
        for name, share, mass in zip(spatial_group_names, shares.unbind(), masses.unbind(), strict=True):
            spatial_metrics[f"spatial_loss_share/{name}"] = share  # []
            spatial_metrics[f"spatial_loss_weight_share/{name}"] = mass  # []
    if item_losses is not None:
        item_losses.weighted_losses = per_instance_weighted_loss  # [N_items]
        item_losses.valid = torch.cat(has_supervised_items).index_select(0, restore)  # [N_items]
    if action_slot_stats is not None:
        action_slot_stats.sample_loss.add_(torch.cat(slot_losses).index_select(0, restore))  # [N_items,S]
        action_slot_stats.sample_count.add_(torch.cat(slot_counts).index_select(0, restore))  # [N_items,S]
    if exclude_fully_conditioned_items:
        active_item_mask = (
            torch.cat(has_noisy_items).index_select(0, restore).to(per_instance_weighted_loss.dtype)
        )  # [N_items]
        active_item_count = active_item_mask.sum().clamp(min=1)  # []
        weighted_loss = (per_instance_weighted_loss * active_item_mask).sum() / active_item_count  # []
    else:
        weighted_loss = per_instance_weighted_loss.mean()  # []
    return weighted_loss, per_instance_loss  # [], [N_items]


def compute_action_row_mse(
    pred: list[torch.Tensor],
    target: list[torch.Tensor],
    rows: list[int | None],
    raw_action_dim: list[torch.Tensor | None] | None = None,
    action_valid_mask: list[torch.Tensor | None] | None = None,
) -> torch.Tensor | None:
    """Detached mean squared error of one action row per sample, for monitoring (e.g. the initial-state row a0).

    Covers the channels the action loss supervises: the raw (unpadded) width and, when given, only the
    channels ``action_valid_mask`` marks valid. Samples whose row is ``None`` are skipped; returns ``None``
    when no sample has a row.
    """
    terms = []
    for i, row in enumerate(rows):
        if row is None:
            continue
        sqerr = (pred[i].float() - target[i].float())[row] ** 2  # [D]
        if raw_action_dim is not None and raw_action_dim[i] is not None:
            sqerr = sqerr[: int(raw_action_dim[i])]
        if action_valid_mask is not None and action_valid_mask[i] is not None:
            mask = action_valid_mask[i].to(dtype=sqerr.dtype, device=sqerr.device).reshape(-1)[: sqerr.shape[-1]]
            terms.append((sqerr * mask).sum() / mask.sum().clamp(min=1))
        else:
            terms.append(sqerr.mean())
    return torch.stack(terms).mean().detach() if terms else None

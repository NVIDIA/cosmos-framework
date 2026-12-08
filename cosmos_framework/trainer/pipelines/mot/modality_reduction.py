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

"""Global sample or token means for the supervised terms of one training microbatch.

In sample mode, the objective is a fixed weighted sum of image, video, action, sound, LiDAR
and radar sample means. A sample can supervise several modalities, but owns at most one
entry in each modality's denominator. Multiple supervised items in that entry
are averaged first. This prevents extra camera/control items, missing audio, or
the number of tokens in a sample from implicitly changing its loss weight.

Token mode instead weights each modality token mean by its configured scale and
its fraction of the global supervised tokens with nonzero scales. Nonzero scale
magnitudes affect only the numerator; zero-scale terms are excluded entirely.

These are timestep-weighted training losses. The unweighted per-instance values
returned for logging by ``compute_flow_matching_loss`` are not suitable inputs.
The trainer retains its existing gradient-accumulation averaging: normalization
here is per global microbatch, not across an optimizer's accumulation window.
MoE auxiliary losses are added by the caller after this supervised reduction.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod

import torch
import torch.distributed as dist

from cosmos_framework.data.sequence_packing.common.modality import MODALITIES, ModalityData
from cosmos_framework.trainer.pipelines.mot.losses import FlowMatchingLossItems


def _local_presence_tensor(local_presence: Mapping[str, bool], device: torch.device) -> torch.Tensor:
    """Return one local stream-presence flag per canonical modality."""
    unknown = set(local_presence) - set(MODALITIES)
    if unknown:
        raise ValueError(f"Unknown modalities in stream presence: {sorted(unknown)}")
    return torch.tensor(
        [bool(local_presence.get(name, False)) for name in MODALITIES], dtype=torch.float64, device=device
    )  # [6]


def reduce_global_modality_activity(
    local_input_presence: Mapping[str, bool],
    local_target_presence: Mapping[str, bool],
    *,
    device: torch.device,
    group: dist.ProcessGroup | None = None,
    gradient_average_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return globally consistent input-token and loss-target presence flags."""
    if gradient_average_size < 1:
        raise ValueError("gradient_average_size must be positive.")
    if gradient_average_size > 1:
        if not dist.is_initialized() or dist.get_world_size(group) != gradient_average_size:
            raise ValueError("The reduction group must match the model's gradient-averaging group size.")

    global_activity = torch.stack(
        (
            _local_presence_tensor(local_input_presence, device),
            _local_presence_tensor(local_target_presence, device),
        )
    )  # [2,6]
    if gradient_average_size > 1:
        dist.all_reduce(global_activity, group=group)
    global_input_presence = global_activity[0].gt(0)  # [6]
    global_target_presence = global_activity[1].gt(0)  # [6]
    return global_input_presence, global_target_presence


@dataclass(frozen=True)
class ModalityLossItems:
    """Differentiable item losses and their ownership in a single modality.

    ``valid`` excludes fully conditioned items and items with no valid supervised
    elements. An enabled but locally absent modality should supply a zero loss
    connected to its network predictions with ``valid=False``; its parameters
    then participate in backward without adding a sample to the denominator.
    Sample IDs only need to be unique within the local batch, and may be sparse.
    ``num_samples`` is supplied when CPU metadata has already mapped IDs into
    ``[0,num_samples)``, avoiding a dynamic-output GPU ``unique`` operation.
    """

    weighted_losses: torch.Tensor  # [N_items]
    sample_ids: torch.Tensor  # [N_items]
    valid: torch.Tensor  # [N_items]
    num_samples: int | None = None
    token_counts: torch.Tensor | None = None  # [N_items], supervised packed tokens

    def token_sum_and_count(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Weight active-token item means by their supervised packed-token counts."""
        losses = self.weighted_losses  # [N_items]
        if losses.ndim != 1 or self.valid.shape != losses.shape:
            raise ValueError("Item losses and validity must be aligned one-dimensional tensors.")
        if self.valid.dtype != torch.bool:
            raise ValueError("Item validity must be boolean.")
        if self.valid.device != losses.device:
            raise ValueError("Losses and validity must share a device.")
        if self.token_counts is None or self.token_counts.shape != losses.shape:
            raise ValueError("Global token mean requires one supervised token count per item.")
        if self.token_counts.device != losses.device:
            raise ValueError("Losses and token counts must share a device.")
        counts = torch.where(self.valid, self.token_counts.float(), 0.0)  # [N_items]
        losses = torch.where(self.valid, self.weighted_losses.float(), 0.0)  # [N_items]
        return (losses * counts).sum(), counts.sum()  # [], []

    def sample_sum_and_count(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Average supervised items per sample, then return a sum and sample count."""
        losses = self.weighted_losses  # [N_items]
        if losses.ndim != 1 or self.sample_ids.shape != losses.shape or self.valid.shape != losses.shape:
            raise ValueError("Item losses, sample IDs and validity must be aligned one-dimensional tensors.")
        if self.sample_ids.dtype != torch.long or self.valid.dtype != torch.bool:
            raise ValueError("Sample IDs must be int64 and item validity must be boolean.")
        if self.sample_ids.device != losses.device or self.valid.device != losses.device:
            raise ValueError("Losses, sample IDs and validity must share a device.")
        if losses.numel() == 0:
            return losses.sum(), losses.new_zeros(())  # [], []

        if self.num_samples is None:
            sample_ids, inverse = torch.unique(self.sample_ids, sorted=True, return_inverse=True)  # [B], [N_items]
            num_samples = sample_ids.numel()
        else:
            inverse = self.sample_ids  # [N_items]
            num_samples = self.num_samples
        valid_losses = torch.where(self.valid, losses, torch.zeros_like(losses))  # [N_items]
        sample_sums = losses.new_zeros(num_samples).scatter_add(0, inverse, valid_losses)  # [B]
        item_counts = losses.new_zeros(num_samples).scatter_add(0, inverse, self.valid.to(losses.dtype))  # [B]
        sample_means = sample_sums / item_counts.clamp(min=1)  # [B]
        sample_count = item_counts.gt(0).sum().to(losses.dtype)  # []
        return sample_means.sum(), sample_count  # [], []


def supervised_token_counts(modality: ModalityData | None) -> torch.Tensor | None:
    """Count patch tokens, action rows, or audio tokens, excluding conditioning.

    Packer shapes are post-patchification (T,H,W), or (T,) for action. All
    spatial patches in a frame share its conditioning mask. Padding is absent
    from these payloads. Invalid action-channel items are excluded by `valid`.
    """
    if modality is None or not modality.condition_mask:
        return None
    if len(modality.token_shapes) != len(modality.condition_mask):
        raise ValueError("Global token mean requires packed token shapes for every payload.")
    noisy_frame_indexes = getattr(modality, "noisy_frame_indexes", [])
    if len(noisy_frame_indexes) == len(modality.condition_mask):
        # numel() reads host-known shape metadata even when the indexes are on CUDA.
        # Build one host vector, avoiding per-item mask kernels on large image packs.
        return torch.tensor(
            [
                indexes.numel() * prod(shape[1:])
                for shape, indexes in zip(modality.token_shapes, noisy_frame_indexes, strict=True)
            ],
            dtype=torch.float32,
            device="cpu",
        )  # [N_items]
    # Hand-built packs without noisy-frame indexes retain the mask-based fallback.
    return torch.stack(
        [
            (1.0 - mask.float()).sum() * prod(shape[1:])
            for shape, mask in zip(modality.token_shapes, modality.condition_mask, strict=True)
        ]
    )  # [N_items]


def build_modality_loss_items(
    collectors: Mapping[str, FlowMatchingLossItems],
    predictions: Mapping[str, list[torch.Tensor]],
    sample_ids: Mapping[str, list[int]],
    *,
    vision_is_image: list[bool] | None,
    is_image_batch: bool,
    token_counts: Mapping[str, torch.Tensor | None] | None = None,
) -> dict[str, ModalityLossItems]:
    """Associate weighted flow losses with logical owners and image/video identity.

    Absent enabled streams retain the network's zero-weighted probes, so all
    enabled heads remain connected to backward even on a rank without that data.
    """
    result: dict[str, ModalityLossItems] = {}
    for name, collector in collectors.items():
        losses, valid = collector.weighted_losses, collector.valid  # [N_items] or None
        if losses is None or valid is None:
            losses = torch.stack([prediction.sum() * 0.0 for prediction in predictions[f"preds_{name}"]])  # [N_probe]
            valid = torch.zeros_like(losses, dtype=torch.bool)  # [N_probe]
        counts = (
            token_counts.get(name) if token_counts is not None and collector.weighted_losses is not None else None
        )  # [N_items] or None
        if token_counts is not None and counts is None:
            counts = torch.zeros_like(losses)  # [N_probe]
        if counts is not None:
            if counts.shape != losses.shape:
                raise ValueError(f"{name} token counts must align with collected losses")
            counts = counts.to(device=losses.device, non_blocking=True)  # [N_items]
        if name not in sample_ids:
            raise ValueError(f"Missing logical sample ownership for {name}.")
        owners = sample_ids[name]
        # An absent stream has no owners but carries one graph-connected probe.
        owner_ids = owners if owners else [0] * losses.numel()
        if len(owner_ids) != losses.numel():
            raise ValueError(f"{name} has {losses.numel()} item losses but {len(owner_ids)} owners.")
        rows_by_modality: dict[str, list[int] | None]
        if name == "vision":
            flags = vision_is_image if vision_is_image else [is_image_batch] * losses.numel()
            if len(flags) != losses.numel():
                raise ValueError("Vision image identities must align with item losses.")
            rows_by_modality = {
                "image": [index for index, flag in enumerate(flags) if flag],
                "video": [index for index, flag in enumerate(flags) if not flag],
            }
        else:
            rows_by_modality = {name: None}
        for modality, rows in rows_by_modality.items():
            selected_owners = owner_ids if rows is None else [owner_ids[index] for index in rows]
            owner_to_index = {owner: index for index, owner in enumerate(sorted(set(selected_owners)))}
            dense_owners = [owner_to_index[owner] for owner in selected_owners]
            # Both split lengths and sample counts are known on the CPU. Fixed-size
            # index_select avoids CUDA nonzero/unique and their host synchronization.
            metadata_cpu = torch.tensor(
                [dense_owners] if rows is None else [dense_owners, rows], dtype=torch.long
            )  # [K,N_selected], K=1 or 2
            metadata = metadata_cpu.to(device=losses.device, non_blocking=True)  # [K,N_selected]
            selected_losses, selected_valid = losses, valid  # [N_items], [N_items]
            if rows is not None:
                selected_losses = losses.index_select(0, metadata[1])  # [N_selected]
                selected_valid = valid.index_select(0, metadata[1])  # [N_selected]
            selected_counts = (
                counts if rows is None or counts is None else counts.index_select(0, metadata[1])
            )  # [N_selected] or None
            result[modality] = ModalityLossItems(
                selected_losses,
                metadata[0],
                selected_valid,
                num_samples=len(owner_to_index),
                token_counts=selected_counts,
            )
    return result


def reduce_global_modality_means_with_activity(
    items: Mapping[str, ModalityLossItems],
    weights: Mapping[str, float],
    *,
    local_input_presence: Mapping[str, bool] | None = None,
    group: dist.ProcessGroup | None = None,
    gradient_average_size: int = 1,
    token_mean: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Return the objective, modality means, input presence, and target presence.

    Every rank reduces the same six sums/counts/presence flags, even when it has
    no local data for a modality. Differentiable local sums are multiplied by the actual
    FSDP/DDP gradient-averaging group size and divided by global sample counts.
    Detached global sums supply consistent logged values without changing that
    backward computation. CP copies must participate through the same averaging
    group as the model: equal replication of sums and counts cancels, rather than
    giving each copy a new share of the objective.
    Sharded CP hidden states use summed gather gradients; counting replicas alone
    cannot correct the backbone gradient without incorrectly rescaling replicated
    output heads.

    With `token_mean=True`, use active-token item means and token counts
    instead. Each modality retains its configured weight, and all modalities share
    one unweighted token-count denominator over terms with nonzero weights.
    Zero-weight terms contribute neither loss nor denominator tokens. Weights
    are applied locally before aggregation, so batch-specific scales may differ
    across ranks. Returned modality means remain unscaled diagnostics over all targets.

    Otherwise, fixed configured weights are summed, never normalized over present modalities.
    A globally absent modality contributes a graph-connected zero and keeps its
    weight; it does not transfer that weight to other modalities. This deliberately
    differs from both legacy rank-level and homogeneous sample-level averaging.
    """
    unknown = (set(items) | set(weights)) - set(MODALITIES)
    if unknown:
        raise ValueError(f"Unknown supervised modalities: {sorted(unknown)}")
    if not items:
        raise ValueError("At least one modality must provide losses or graph-connected dummy predictions.")
    if gradient_average_size < 1:
        raise ValueError("gradient_average_size must be positive.")
    if gradient_average_size > 1:
        if not dist.is_initialized() or dist.get_world_size(group) != gradient_average_size:
            raise ValueError("The reduction group must match the model's gradient-averaging group size.")

    reference = next(iter(items.values())).weighted_losses  # [N_items]
    local_sums: list[torch.Tensor] = []
    local_counts: list[torch.Tensor] = []
    for name in MODALITIES:
        if name in items:
            local_sum, local_count = (
                items[name].sample_sum_and_count() if not token_mean else items[name].token_sum_and_count()
            )  # [], []
        else:
            local_sum = reference[:0].sum()  # [], graph-connected zero without reading invalid entries
            local_count = reference.new_zeros(())  # []
        local_sums.append(local_sum)
        local_counts.append(local_count)

    sums = torch.stack(local_sums)  # [6]
    counts = torch.stack(local_counts)  # [6]
    if local_input_presence is None:
        local_input_presence = {name: name in items for name in MODALITIES}
    input_presence = _local_presence_tensor(local_input_presence, reference.device)  # [6]
    weight_cpu = torch.tensor([float(weights.get(name, 0.0)) for name in MODALITIES], dtype=sums.dtype)  # [6]
    weight_tensor = weight_cpu.to(device=sums.device, non_blocking=True)  # [6]
    # Counts are contributing samples, or supervised tokens for global_token_mean.
    # FP64 keeps the small collective stable for large distributed sample totals.
    stats = [sums.detach().double(), counts.detach().double(), input_presence]  # list[[6]]
    if token_mean:
        enabled = weight_tensor.ne(0)  # [6]
        weighted_sums = torch.where(enabled, weight_tensor * sums, 0.0)  # [6]
        enabled_counts = torch.where(enabled, counts, 0.0)  # [6]
        # Preserve raw sums/counts for diagnostics. Aggregate weighted numerators
        # and enabled counts locally, before mixing ranks with different SR scales.
        stats.extend([weighted_sums.detach().double(), enabled_counts.detach().double()])
    global_stats = torch.stack(stats)  # [3,6] or [5,6]
    if gradient_average_size > 1:
        dist.all_reduce(global_stats, group=group)

    denominators = global_stats[1].clamp(min=1)  # [6]
    backward_means = sums * gradient_average_size / denominators.to(sums.dtype)  # [6]
    logged_means = (global_stats[0] / denominators).to(sums.dtype)  # [6]
    means_tensor = logged_means + (backward_means - backward_means.detach())  # [6]
    if token_mean:
        denominator = global_stats[4].sum().clamp(min=1).to(sums.dtype)  # []
        backward_loss = weighted_sums.sum() * gradient_average_size / denominator  # []
        logged_loss = global_stats[3].sum().to(sums.dtype) / denominator  # []
        total_loss = logged_loss + (backward_loss - backward_loss.detach())  # []
    else:
        total_loss = sums.sum() * 0.0 + (weight_tensor * means_tensor).sum()  # []
    means = dict(zip(MODALITIES, means_tensor.unbind(), strict=True))  # dict of []
    global_input_presence = global_stats[2].gt(0)  # [6]
    global_target_presence = global_stats[1].gt(0)  # [6]
    return total_loss, means, global_input_presence, global_target_presence


def reduce_global_modality_means(
    items: Mapping[str, ModalityLossItems],
    weights: Mapping[str, float],
    *,
    group: dist.ProcessGroup | None = None,
    gradient_average_size: int = 1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return the weighted global supervised objective and unscaled modality means."""
    total_loss, means, _, _ = reduce_global_modality_means_with_activity(
        items,
        weights,
        group=group,
        gradient_average_size=gradient_average_size,
    )
    return total_loss, means

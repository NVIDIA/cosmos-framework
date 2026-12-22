# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Per-stream action loss: sample or token reduction per action stream type (``MoTPipelineConfig.action_stream_loss``).

An action item that packs several streams (CAM UVA: one block of ``T`` steps per stream, the per-row ``domain_id`` the
stream type, rows zero-padded to ``max_action_dim``) cannot be supervised by the uniform action term: that is a mean over
the padded item, a gripper block's dead channels (whose target is noise) included. Instead, per stream type:

1. per stream (block): the MSE of the predicted velocity over the block's GENERATION rows (conditioning rows excluded) and
   the stream's REAL channels (9 for a camera trajectory, 1 for a gripper width);
2. per sample: the mean over its streams of that type;
3. per type: ``gradient_average_size x weight x sum_local(L_i) / sum_global(1)`` through the framework's global sample
   reducer (``reduce_global_modality_means_with_activity``), the same arithmetic as every other modality under
   ``loss_reduction_mode="global_sample_mean"``.

In sample mode, the terms are ADDED to the total after the framework's own reduction, in which the uniform action term stays at weight 0
as the FSDP probe (its predictions remain in the graph). The uniform term's logged keys are removed; the two means are
logged as ``global_sample_loss_<term>``.

In token mode, every enabled generation row contributes one token, scaled by its stream weight.
The MoT reducer shares the denominator with all other modalities. Unscaled per-stream means are diagnostics only.

Required companions (:func:`check_action_stream_loss_config`): ``rectified_flow_training_config.action_loss_weight=0.0``,
``global_sample_mean`` or ``global_token_mean``, ``train_time_weight="uniform"`` (no timestep weight), ``action_gen=True``.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from cosmos_framework.data.sequence_packing.common.modality import MODALITIES
from cosmos_framework.model.common.modeling_utils import has_noisy_tokens
from cosmos_framework.trainer.pipelines.mot.losses import (
    ACTION_SLOT_SAMPLE_COUNT_KEY,
    ACTION_SLOT_SAMPLE_LOSS_KEY,
    FlowMatchingLossItems,
)
from cosmos_framework.trainer.pipelines.mot.modality_reduction import (
    ModalityLossItems,
    build_modality_loss_items,
    reduce_global_modality_means_with_activity,
)

# (term name = the config weight field's prefix, stream type = the per-row domain_id, real channels of the stream).
ACTION_STREAM_LOSS_TERMS: tuple[tuple[str, int, int], ...] = (
    ("camera_trajectory", 0, 9),
    ("gripper_width", 1, 1),
)
# The uniform action term's logged keys: a mean over the padded item, dead channels included.
UNIFORM_ACTION_LOSS_KEYS: tuple[str, ...] = (
    "flow_matching_loss_action",
    "global_sample_loss_action",
    ACTION_SLOT_SAMPLE_LOSS_KEY,
    ACTION_SLOT_SAMPLE_COUNT_KEY,
)
_REQUIRED_KNOBS: dict[str, Any] = {
    "action_loss_weight": 0.0,
    "train_time_weight": "uniform",
    "action_gen": True,
}


def check_action_stream_loss_config(config: Any) -> None:
    """Raise unless ``config`` (the pipeline config) carries the companions of the module docstring."""
    rf_cfg = config.rectified_flow_training_config
    knobs = {name: getattr(config if name == "action_gen" else rf_cfg, name) for name in _REQUIRED_KNOBS}
    weights = {
        name: getattr(config.action_stream_loss, f"{name}_loss_weight", None) for name, _, _ in ACTION_STREAM_LOSS_TERMS
    }
    valid_mode = rf_cfg.loss_reduction_mode in ("global_sample_mean", "global_token_mean")
    if (
        not valid_mode
        or knobs != _REQUIRED_KNOBS
        or not all(isinstance(weight, (int, float)) and not isinstance(weight, bool) for weight in weights.values())
    ):
        raise ValueError(
            f"action_stream_loss needs global_sample_mean or global_token_mean, {_REQUIRED_KNOBS} and a float weight "
            f"per stream term; got {rf_cfg.loss_reduction_mode!r}, {knobs}, {weights}"
        )


def _row_stream_types(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Condition-only camera items can carry one domain ID. Supervised streams must label every row."""
    if ids.numel() == mask.numel():
        return ids.reshape(-1)
    if ids.numel() == 1 and mask.bool().all():
        return ids.reshape(1).expand(mask.numel())
    raise ValueError(f"Expected {mask.numel()} per-row stream types (domain_id), got {ids.numel()}")


def action_stream_token_items(
    preds: list[torch.Tensor],
    targets: list[torch.Tensor],
    condition_masks: list[torch.Tensor],
    domain_ids: list[torch.Tensor],
    weights: Any,
) -> tuple[ModalityLossItems, torch.Tensor]:
    """Return one pre-weighted loss per supervised action row and detached stream sums/counts."""
    types = []
    for pred, target, mask, ids in zip(preds, targets, condition_masks, domain_ids, strict=True):
        if pred.ndim != 2 or pred.shape[1] < 9 or target.shape != pred.shape or mask.numel() != pred.shape[0]:
            raise ValueError("Action token loss requires matching [T,D>=9] predictions and targets and a mask per row")
        types.append(_row_stream_types(ids, mask))
    stream_ids = torch.cat(types)
    noisy = ~torch.cat([mask.reshape(-1) for mask in condition_masks]).bool()
    error = (torch.cat(preds).float() - torch.cat(targets).float()).square()
    active = torch.zeros_like(noisy)
    row_loss = error[:, :0].sum(dim=1)  # graph-connected zero even when both weights are zero
    stats = []
    for name, stream_type, channels in ACTION_STREAM_LOSS_TERMS:
        weight = float(getattr(weights, f"{name}_loss_weight"))
        selected = noisy & (stream_ids == stream_type)
        unscaled = torch.where(selected, error[:, :channels].mean(dim=1), 0.0)
        stats.append(torch.stack((unscaled.detach().sum(), selected.sum())))
        if weight != 0:
            active = active | selected
            row_loss = row_loss + weight * unscaled
    items = ModalityLossItems(row_loss, torch.arange(len(row_loss), device=error.device), active, token_counts=active)
    return items, torch.stack(stats).double()


def record_action_token_metrics(
    losses: dict[str, torch.Tensor], stats: torch.Tensor, group: torch.distributed.ProcessGroup | None, group_size: int
) -> None:
    """All ranks participate, including ranks with only the action probe."""
    for key in UNIFORM_ACTION_LOSS_KEYS:
        losses.pop(key, None)
    losses["global_token_scaled_loss_action"] = losses.pop("global_token_loss_action")
    if group_size > 1:
        torch.distributed.all_reduce(stats, group=group)
    for (name, _, _), (total, count) in zip(ACTION_STREAM_LOSS_TERMS, stats, strict=True):
        losses[f"global_token_loss_{name}"] = (total / count.clamp(min=1)).float()


def action_stream_loss_items(
    preds: list[torch.Tensor],
    targets: list[torch.Tensor],
    condition_masks: list[torch.Tensor],
    domain_ids: list[torch.Tensor],
    blocks_per_item: list[int] | None,
    sample_ids: list[int],
    stream_type: int,
    channels: int,
) -> ModalityLossItems:
    """One entry per action BLOCK (stream), owned by its sample: the MSE of the predicted velocity over the block's
    generation rows and its ``channels`` leading channels. ``ModalityLossItems.sample_sum_and_count`` then averages a
    sample's valid entries and counts the sample once. Each supervised item needs a block count and one type per row (a
    single block and a scalar domain id would count a gripper block as a trajectory over 9 channels). Valid = every row of
    the block is of ``stream_type`` and the block has a generation row; a block whose rows mix types is valid for neither
    type."""
    row_ids: list[torch.Tensor] = []
    blocks_per: list[int] = []
    owners: list[int] = []
    for item, (pred, target, condition_mask, ids) in enumerate(
        zip(preds, targets, condition_masks, domain_ids, strict=True)
    ):
        rows, blocks = pred.shape[0], int(blocks_per_item[item]) if blocks_per_item is not None else 0
        if blocks < 1 or rows % blocks:
            raise ValueError(
                f"action item {item}: {rows} rows, {blocks} stream blocks (num_views_per_action_item), "
                f"{ids.numel()} per-row stream types (domain_id)"
            )
        if target.shape[0] != rows or condition_mask.numel() != rows:
            raise ValueError(
                f"action item {item}: {rows} predicted rows, {target.shape[0]} target rows, "
                f"{condition_mask.numel()} condition-mask rows"
            )
        row_ids.append(_row_stream_types(ids, condition_mask))
        blocks_per.append(blocks)
        owners.extend([int(sample_ids[item])] * blocks)
    if any(pred.shape[1] < channels or target.shape[1] < channels for pred, target in zip(preds, targets, strict=True)):
        raise ValueError(f"action loss items need at least {channels} channels per row for stream type {stream_type}")
    losses, valid = _batched_stream_losses(preds, targets, condition_masks, row_ids, blocks_per, stream_type, channels)
    return ModalityLossItems(losses, torch.tensor(owners).to(losses.device, non_blocking=True), valid)


def _batched_stream_losses(
    preds: list[torch.Tensor],
    targets: list[torch.Tensor],
    condition_masks: list[torch.Tensor],
    domain_ids: list[torch.Tensor],
    blocks_per: list[int],
    stream_type: int,
    channels: int,
) -> tuple[torch.Tensor, torch.Tensor]:  # [N_blocks], [N_blocks]
    """Every block's MSE and validity from the items' rows laid end to end.

    Blocks are reduced in groups of equal length, each block over its own ``[T, channels]``
    slab as the per-item form reduces it, so a pack of a few hundred items issues a handful
    of ops (and autograd nodes) rather than about twenty per item. The values agree with the
    per-item form up to the order of each block's floating-point sum, and are deterministic.
    """
    lengths = [pred.shape[0] // blocks for pred, blocks in zip(preds, blocks_per, strict=True)]  # rows per block
    squared_error = (
        torch.cat([pred[:, :channels] for pred in preds]).float()
        - torch.cat([target[:, :channels] for target in targets]).float()
    ).pow(2)  # [N_rows,C]
    generation = 1.0 - torch.cat([mask.reshape(-1) for mask in condition_masks]).float()  # [N_rows]
    stream_rows = torch.cat([ids.reshape(-1) for ids in domain_ids]) == stream_type  # [N_rows]
    block_lengths = np.repeat(np.asarray(lengths, dtype=np.int64), blocks_per)  # [N_blocks]
    block_starts = np.cumsum(block_lengths) - block_lengths  # [N_blocks]
    losses_by_length: list[tuple[np.ndarray, torch.Tensor, torch.Tensor]] = []
    for length in np.unique(block_lengths).tolist():
        block_ids = np.flatnonzero(block_lengths == length)  # [N_blocks_T]
        host_rows = torch.from_numpy((block_starts[block_ids, None] + np.arange(length)).reshape(-1))  # [N_blocks_T*T]
        if squared_error.device.type == "cuda":
            host_rows = host_rows.pin_memory()
        rows = host_rows.to(squared_error.device, non_blocking=True)  # [N_blocks_T*T]
        block_error = squared_error.index_select(0, rows).view(-1, length, channels)  # [N_blocks_T,T,C]
        block_generation = generation.index_select(0, rows).view(-1, length, 1)  # [N_blocks_T,T,1]
        count = block_generation.sum(dim=(1, 2)) * channels  # [N_blocks_T]: generation elements of each block
        loss = (block_error * block_generation).sum(dim=(1, 2)) / count.clamp(min=1)  # [N_blocks_T]: per-stream MSE
        valid = stream_rows.index_select(0, rows).view(-1, length).all(dim=1) & (count > 0)  # [N_blocks_T]
        losses_by_length.append((block_ids, loss, valid))
    if len(losses_by_length) == 1:
        return losses_by_length[0][1], losses_by_length[0][2]
    # Several block lengths: put each block's results back at its position in item order.
    order = torch.from_numpy(np.argsort(np.concatenate([ids for ids, _, _ in losses_by_length]), kind="stable"))
    order = order.to(squared_error.device, non_blocking=True)  # [N_blocks]
    losses = torch.cat([loss for _, loss, _ in losses_by_length]).index_select(0, order)  # [N_blocks]
    valid = torch.cat([valid for _, _, valid in losses_by_length]).index_select(0, order)  # [N_blocks]
    return losses, valid


def add_action_stream_losses(
    total_loss: torch.Tensor,
    losses_dict: dict[str, torch.Tensor],
    *,
    weights: Any,
    out_net: Mapping[str, Any],
    action: Any,
    vt_target_action: list[torch.Tensor] | None,
    num_views_per_action_item: list[int] | None,
    action_sample_ids: list[int],
    group: torch.distributed.ProcessGroup | None,
    group_size: int,
) -> torch.Tensor:
    """``total_loss`` plus one weighted global-sample term per stream type; ``losses_dict`` loses the uniform action keys
    and gains ``global_sample_loss_<term>``. Every rank runs the same collectives: a rank without a generation row adds the
    network's graph-connected probe, which owns no sample."""
    for key in UNIFORM_ACTION_LOSS_KEYS:
        losses_dict.pop(key, None)
    row_stats = losses_dict.get("_row_objective_stats")
    stream_stats: list[torch.Tensor] = []
    for name, stream_type, channels in ACTION_STREAM_LOSS_TERMS:
        if has_noisy_tokens(action):
            if vt_target_action is None:
                raise ValueError("per-stream action loss: action targets are required when the batch generates actions")
            items = action_stream_loss_items(
                out_net["preds_action"],
                vt_target_action,
                action.condition_mask,
                action.domain_id,
                num_views_per_action_item,
                action_sample_ids,
                stream_type,
                channels,
            )
        else:
            items = build_modality_loss_items(
                {"action": FlowMatchingLossItems()},
                out_net,
                {"action": []},
                vision_is_image=None,
                is_image_batch=False,
            )["action"]
        weight = float(getattr(weights, f"{name}_loss_weight"))
        row_metrics: dict[str, torch.Tensor] | None = {} if row_stats is not None else None
        term, means, _, _ = reduce_global_modality_means_with_activity(
            {"action": items},
            {"action": weight},
            group=group,
            gradient_average_size=group_size,
            row_metrics=row_metrics,
        )
        if row_metrics is not None:
            # Each stream has its own local sample count. The callback pools these across ranks and microbatches.
            stream_stats.append(row_metrics["_row_objective_stats"][:, MODALITIES.index("action")])  # [2]
        total_loss = total_loss + term
        losses_dict[f"global_sample_loss_{name}"] = means["action"]
    if row_stats is not None:
        losses_dict["_row_objective_stats"] = torch.cat((row_stats, torch.stack(stream_stats, dim=1)), dim=1)
    return total_loss

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Map shard-local decoder outputs to the response scores consumed by an RL objective."""

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.nn.functional import all_reduce

from cosmos_framework.parallelism.vlm_context_parallel import shard_text_batch


@dataclass(frozen=True)
class ResponseShard:
    group: dist.ProcessGroup
    start: int

    def scores(
        self,
        logits: torch.Tensor,  # [B,S,V]
        input_ids: torch.Tensor,  # [B,L]
        selection: torch.Tensor,  # [B,L-1]
        temperature: float,
        dtype: torch.dtype,
        head_ids: torch.Tensor | None = None,  # [N,K]
    ) -> torch.Tensor:  # [N,1+K]
        """Exchange selected scores only. Each predictor owns its global next-token target."""
        rows, positions = selection.nonzero(as_tuple=True)  # [N], [N]
        owned = (positions >= self.start) & (positions < self.start + logits.size(1))  # [N]
        row, pos = rows[owned], positions[owned]  # [M], [M]
        targets = input_ids[row, pos + 1, None]  # [M,1]
        if head_ids is not None:
            targets = torch.cat((targets, head_ids[owned]), dim=1)  # [M,1+K]
        selected = logits[row, pos - self.start]  # [M,V]
        logp = F.log_softmax(selected / temperature, dim=-1, dtype=dtype)  # [M,V]
        values = logp.gather(1, targets)  # [M,1+K]
        window = values.new_zeros((rows.numel(), targets.size(1)))  # [N,1+K]
        window[owned] = values  # [N,1+K]; keep the empty owner's backward graph
        return all_reduce(window, group=self.group)  # [N,1+K]


def shard_grpo_text_batch(batch: dict[str, Any], group: dist.ProcessGroup) -> tuple[dict[str, Any], ResponseShard]:
    """Prepare padded text rows before forward. Score ownership is independent of input modality."""
    packed = "cu_seq_lens_q" in batch
    supported = {"input_ids", "logprob_masks", "attention_mask"}
    if packed:
        supported |= {
            "position_ids",
            "sequence_lengths",
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
        }
    unsupported = batch.keys() - supported
    if unsupported:
        raise ValueError(f"context-parallel GRPO requires text-only inputs; got {sorted(unsupported)}")
    size = dist.get_world_size(group)
    ids = batch["input_ids"]  # [B,L]
    mask = batch.get("attention_mask")
    if mask is None:
        mask = torch.ones_like(ids)  # [B,L]
    pad = (-ids.size(1)) % size
    ids = F.pad(ids, (0, pad))  # [B,L_pad]
    mask = F.pad(mask.to(ids.device), (0, pad))  # [B,L_pad]
    if packed:
        # Padding is a separate, unscored sequence: it cannot attend to a real conversation.
        positions = F.pad(batch["position_ids"].to(ids.device), (0, pad))  # [3,1,L_pad]
        boundaries = batch["cu_seq_lens_q"].to(ids.device)  # [N+1]
        if pad:
            boundaries = torch.cat((boundaries, boundaries.new_tensor([ids.size(1)])))  # [N+2]
        maximum = max(batch["max_length_q"], pad)
        local = shard_text_batch(
            {
                "input_ids": ids,
                "labels": torch.full_like(ids, -100),  # [1,L_pad]
                "attention_mask": mask,
                "position_ids": positions,
                "cu_seq_lens_q": boundaries,
                "cu_seq_lens_k": boundaries,
                "max_length_q": maximum,
                "max_length_k": maximum,
                "context_parallel_size": size,
            },
            group,
            position_axes=3,
        )
        local.pop("labels")
        local.pop("context_parallel_size")
        # Varlen attention represents padding through the final sequence boundary.
        local.pop("attention_mask")
        return local, ResponseShard(group, dist.get_rank(group) * local["input_ids"].size(1))
    rows = [
        shard_text_batch(
            {
                "input_ids": row,
                "labels": torch.full_like(row, -100),
                "attention_mask": attention,
                "context_parallel_size": size,
            },
            group,
            position_axes=3,
        )
        for row, attention in zip(ids.split(1), mask.split(1), strict=True)
    ]
    local = {
        "input_ids": torch.cat([row["input_ids"] for row in rows]),  # [B,S]
        "attention_mask": torch.cat([row["attention_mask"] for row in rows]),  # [B,S]
        "position_ids": torch.cat([row["position_ids"] for row in rows], dim=1),  # [3,B,S]
    }
    return local, ResponseShard(group, dist.get_rank(group) * local["input_ids"].size(1))

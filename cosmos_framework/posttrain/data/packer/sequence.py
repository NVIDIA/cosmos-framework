# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Model-independent concatenation of an already selected policy microbatch."""

from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from cosmos_framework.posttrain.schema.routing import FORWARD_REPLAY_BATCH_KEY


def pack_policy_batch(batch: dict[str, Any], lengths: list[int]) -> dict[str, Any]:
    """Concatenate a collated batch's token tensors, leaving media unchanged.

    Loss masks index predictor positions, so every sample's final position must
    remain unselected even when another sample follows it in the packed row.
    """
    if not lengths or min(lengths) < 1:
        raise ValueError("Sequence packing requires nonempty token sequences")
    ids = batch["input_ids"]  # [B,T]
    if len(lengths) != ids.shape[0] or max(lengths) > ids.shape[1]:
        raise ValueError("Sequence lengths must align with the collated token rows")
    attention_mask = batch.get("attention_mask")  # [B,T] or None
    if attention_mask is not None and any(
        not bool(attention_mask[i, :length].all()) for i, length in enumerate(lengths)
    ):
        raise ValueError("Sequence packing requires unpadded prefixes")
    packed = dict(batch)
    packed.pop("attention_mask", None)
    for key in ("input_ids", "logprob_masks", FORWARD_REPLAY_BATCH_KEY):
        if key in batch:
            packed[key] = torch.cat([batch[key][i, :length] for i, length in enumerate(lengths)], dim=0).unsqueeze(
                0
            )  # [1,S,...]
    if "position_ids" in batch:
        positions = batch["position_ids"]  # [B,T] or [A,B,T]
        packed["position_ids"] = torch.cat(
            [positions[..., i, :length] for i, length in enumerate(lengths)], dim=-1
        ).unsqueeze(-2)  # [1,S] or [A,1,S]
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
        packed["logprob_masks"][0, boundaries[-1] - 1] = False  # []
    cu_seq_lens = torch.tensor(boundaries, dtype=torch.int32, device=ids.device)  # [B+1]
    packed.update(
        cu_seq_lens_q=cu_seq_lens,
        cu_seq_lens_k=cu_seq_lens,
        max_length_q=max(lengths),
        max_length_k=max(lengths),
        sequence_lengths=lengths,
    )
    return packed


def get_per_sample_loss_mask(batch: dict[str, Any]) -> torch.Tensor:
    """Return per-sample predictor masks for rollout records and sequence reductions.

    Only these small boolean masks are padded. Model tokens and logits stay
    concatenated, with selected logprobs in the same sample-major order.
    """
    masks = batch["logprob_masks"]  # [B,T] or [1,S]
    lengths = batch.get("sequence_lengths")
    if lengths is None:
        return masks[:, :-1]  # [B,T-1]
    pieces = masks[0].split(lengths)  # B tensors [T_i]
    return pad_sequence([piece[:-1] for piece in pieces], batch_first=True, padding_value=False)  # [B,T_max-1]

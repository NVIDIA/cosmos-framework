# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------
"""Independent CPU references and joint RGB/LiDAR packs for multiview attention tests."""

import math
from typing import Any

import torch

from cosmos_framework.model.mot.attention import multiview_maskless_attention as dense
from cosmos_framework.model.mot.sequence_pack import SequencePack, get_causal_seq, get_full_only_seq
from cosmos_framework.runtime.manifests.mot import sequence_pack_from_packed_sequence


def _batch(
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
    kv_heads: int = 2,
    cross_window: tuple[float, float] | None = None,
) -> tuple[list[torch.Tensor], list[SequencePack], dense.MultiviewMasklessPlan]:
    # RGB control + target (3 views, 2 frames, 2 spatial tokens), then
    # LiDAR control + target (1 view, 2 frames, 1 spatial token), and 3 captions.
    tensors = [
        torch.randn(34, heads, head_dim, device=device, dtype=dtype, requires_grad=True)  # [N,H,D]
        for heads in (2, kv_heads, kv_heads)
    ]
    packs = [
        sequence_pack_from_packed_sequence(
            tensor,
            attn_modes=["causal", "full"],
            split_lens=[6, 28],
            sample_lens=[34],
            packed_und_token_indexes=torch.arange(6, device=device),  # [N_text]
            packed_gen_token_indexes=torch.arange(6, 34, device=device),  # [N_gen]
            text_caption_lens=[[2, 3, 1]],
        )
        for tensor in tensors
    ]
    plan = dense.build_multiview_maskless_plan(
        [3, 3, 1, 1],
        [(6, 1, 2), (6, 1, 2), (2, 1, 1), (2, 1, 1)],
        device=device,
        items_per_sample=[4],
        is_control=[True, False, True, False],
        view_axis=[0, 0, 1, 1],
        seconds_per_frame=[0.133, 0.133, 0.1, 0.1],
        captions=[[(0, 2), (1, 3), (2, 1)]],
        padded_gen_tokens=get_full_only_seq(packs[0])[0].shape[0],
        cross_view=dense.CrossViewAttentionMaskConfig(temporal_window_bounds=cross_window),
    )
    return tensors, packs, plan


def _reference_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    groups = q.shape[2] // k.shape[2]
    k = k.repeat_interleave(groups, dim=2)  # [1,Nk,H,D]
    v = v.repeat_interleave(groups, dim=2)  # [1,Nk,H,D]
    q_group = torch.searchsorted(
        kwargs["cumulative_seqlen_Q"][1:], torch.arange(q.shape[1], device=q.device), right=True
    )  # [Nq]
    k_group = torch.searchsorted(
        kwargs["cumulative_seqlen_KV"][1:], torch.arange(k.shape[1], device=k.device), right=True
    )  # [Nk]
    allowed = q_group[:, None] == k_group[None, :]  # [Nq,Nk]
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(q.shape[-1])  # [1,H,Nq,Nk]
    scores = scores.masked_fill(~allowed, torch.finfo(q.dtype).min)  # [1,H,Nq,Nk]
    probabilities = scores.softmax(-1) * allowed  # [1,H,Nq,Nk]
    output = torch.einsum("bhqk,bkhd->bqhd", probabilities, v)  # [1,Nq,H,D]
    return output, scores.logsumexp(-1).transpose(1, 2)  # [1,Nq,H,D], [1,Nq,H]


def _reference_merge(
    *, outputs: list[torch.Tensor], lse_tensors: list[torch.Tensor], **kwargs: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    normalizers = torch.stack(lse_tensors)  # [P,1,N,H]
    weights = normalizers.softmax(0).unsqueeze(-1)  # [P,1,N,H,1]
    return (torch.stack(outputs) * weights).sum(0), normalizers.logsumexp(0)  # [1,N,H,D], [1,N,H]


def _pairwise_reference(
    packs: list[SequencePack],
    cross_window: tuple[float, float] | None = None,
) -> torch.Tensor:  # [28,H,D]
    q, k, v = [get_full_only_seq(pack)[0] for pack in packs]  # each [29,H,D]
    text_k, text_v = [get_causal_seq(pack)[0] for pack in packs[1:]]  # each [7,H,D]
    groups = q.shape[1] // k.shape[1]
    k, v, text_k, text_v = [item.repeat_interleave(groups, dim=1) for item in (k, v, text_k, text_v)]  # each [N,H,D]
    # Independent explicit physical layout: (axis, camera, frame, is_control).
    layout = [
        (axis, view, frame, control)
        for axis, views, spatial in ((0, 3, 2), (1, 1, 1))
        for control in (True, False)
        for view in range(views)
        for frame in range(2)
        for _ in range(spatial)
    ]
    outputs = []
    for qi, (axis, view, frame, control) in enumerate(layout):
        keys, values = [], []
        # Same-view pass includes both control and target at all times.
        for ki, (ka, kv, _kf, _kc) in enumerate(layout):
            if axis == ka and view == kv:
                keys.append(k[ki])  # [H,D]
                values.append(v[ki])  # [H,D]
        if not control:
            for ki, (ka, kv, kf, kc) in enumerate(layout):
                if kc or (axis == ka and view == kv):
                    continue
                if cross_window is None:
                    if kf != frame:
                        continue
                else:
                    delta = kf * (0.133 if ka == 0 else 0.1) - frame * (0.133 if axis == 0 else 0.1)
                    if not cross_window[0] <= delta <= cross_window[1]:
                        continue
                keys.append(k[ki])  # [H,D]
                values.append(v[ki])  # [H,D]
        caption_start, caption_end = ((0, 2), (2, 5), (5, 6))[view] if axis == 0 else (0, 6)
        keys.extend(text_k[caption_start:caption_end])  # each [H,D]
        values.extend(text_v[caption_start:caption_end])  # each [H,D]
        scores = (torch.stack(keys) * q[qi]).sum(-1) / math.sqrt(q.shape[-1])  # [Nk,H]
        outputs.append((scores.softmax(0).unsqueeze(-1) * torch.stack(values)).sum(0))  # [H,D]
    return torch.stack(outputs)  # [28,H,D]

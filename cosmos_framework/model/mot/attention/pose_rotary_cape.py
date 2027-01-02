# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Rotary CaPE from per-sample camera start poses: one pose per packed token, and the attention payload.

Every packed token carries the pose of its camera (``GenerationDataClean`` / ``PackedSequence.camera_pose_sets``,
``data/generator/conditioning/camera_pose_sets.py``): a video token its view's, an action token its stream's, a LiDAR /
radar token its sensor's, a caption token its view's for a per-view caption or the sample's caption pose for shared text;
anything else, and every token of a sample without a pose set, the identity. After mRoPE, on every attention read, the
q / k rotate-half pairs are transformed by that pose with the shared rotary CaPE core (``model/attention/rotary_cape.py``)
at the AV path's application point and constants (translation pairs [31, 55), rotation pairs [55, 64), 10 rad/m,
theta 1000; CAM UVA's production values), so ``mot_attention.dispatch_attention`` applies it unchanged.

Ported from cam_uva's legacy adapter (``cam_uva/model/camera_pose.py``: ``camera_pose_per_token`` and the payload of its
``_prepare_multiview_attention``).
"""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from cosmos_framework.contracts.representation import SampleCameraPoses
from cosmos_framework.model.attention.rotary_cape import (
    rotary_cape_payload,
    translation_rope_inv_freq,
)
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    from_all_seq,
    get_gen_seq,
    get_und_seq,
)

# The rotary CaPE geometry the attention applies (``apply_av_cape``): head_dim 128, translation pairs [31, 55) over 3
# axes (8 frequencies), rotation pairs [55, 64), 10 rad per metre, theta 1000.
ROTARY_CAPE_TRANSLATION_START = 31
ROTARY_CAPE_ROTATION_START = 55
ROTARY_CAPE_SCALE = 10.0
ROTARY_CAPE_THETA = 1000.0
ROTARY_CAPE_HEAD_DIM = 128


def _block_poses_per_token(
    name: str,
    modality: Any,
    views_per_item: Sequence[int] | None,
    sample_ids: Sequence[int],
    poses: Sequence[torch.Tensor | None],
    *,
    device: torch.device,
) -> torch.Tensor:
    """[N_tokens,4,4] for one modality: item by item, the sample's next ``views`` poses, each repeated over its
    camera-major block of ``tokens / views`` tokens; every sample must spend exactly its poses.

    The item walk only plans on the host: (sample, first pose, views, tokens per view) per item, ``None`` for the
    identity of a sample without poses. The rows are then read in one gather from the concatenated poses, the
    same values the per-item slice-and-repeat produced, rather than two ops per item of a few hundred."""
    cursor = [0] * len(poses)
    plan: list[tuple[int | None, int, int, int]] = []
    for item, (shape, sample) in enumerate(zip(modality.token_shapes, sample_ids, strict=True)):
        views = views_per_item[item] if views_per_item is not None else 1
        tokens = math.prod(shape)
        sample_poses = poses[sample]
        if sample_poses is None:
            plan.append((None, 0, 1, tokens))
            continue
        if name != "action" and cursor[sample] == len(sample_poses):
            cursor[sample] = 0
        left = max(0, min(views, len(sample_poses) - cursor[sample]))  # rows of sample_poses[cursor : cursor + views]
        if left != views or tokens % views:
            raise ValueError(f"{name} item {item}: {views} blocks for {tokens} tokens and {left} poses left")
        plan.append((sample, cursor[sample], views, tokens // views))
        cursor[sample] += views
    if any(pose is not None and spent != pose.shape[0] for spent, pose in zip(cursor, poses, strict=True)):
        raise ValueError(
            f"{name}: poses per sample {[None if p is None else p.shape[0] for p in poses]} do not match the packed "
            f"blocks {cursor}"
        )
    if not plan:
        return torch.zeros(0, 4, 4, device=device)  # [0,4,4]
    read = sorted({sample for sample, _, _, _ in plan if sample is not None})
    parts: list[torch.Tensor] = []
    for sample in read:
        sample_poses = poses[sample]
        assert sample_poses is not None
        parts.append(sample_poses)  # list[[P_s,4,4]]
    if any(sample is None for sample, _, _, _ in plan):
        parts.append(torch.eye(4, device=device)[None])  # [1,4,4]
    if not all(part.dtype == parts[0].dtype and part.device == parts[0].device for part in parts):
        # Mixed dtypes or devices: concatenate the per-item rows themselves, as their promotion and placement require.
        fallback_rows: list[torch.Tensor] = []
        for sample, start, views, repeat in plan:
            if sample is None:
                fallback_rows.append(torch.eye(4, device=device).expand(repeat, 4, 4))
            else:
                sample_poses = poses[sample]
                assert sample_poses is not None
                fallback_rows.append(sample_poses[start : start + views].repeat_interleave(repeat, dim=0))
        return torch.cat(fallback_rows)  # [N_tokens,4,4]
    offsets = np.cumsum([0] + [part.shape[0] for part in parts[: len(read)]]).tolist()
    first_row = dict(zip(read, offsets[:-1], strict=True))
    identity_row = int(offsets[-1])
    starts = np.asarray(
        [identity_row if sample is None else first_row[sample] + start for sample, start, _, _ in plan], dtype=np.int64
    )  # [N_items]
    views_per_block = np.asarray([views for _, _, views, _ in plan], dtype=np.int64)  # [N_items]
    tokens_per_view = np.asarray([repeat for _, _, _, repeat in plan], dtype=np.int64)  # [N_items]
    view_rows = np.repeat(starts, views_per_block) + (
        np.arange(int(views_per_block.sum())) - np.repeat(np.cumsum(views_per_block) - views_per_block, views_per_block)
    )  # [N_views]
    host = torch.from_numpy(np.repeat(view_rows, np.repeat(tokens_per_view, views_per_block)))  # [N_tokens]
    table = torch.cat(parts)  # [P,4,4]
    if table.device.type == "cuda":
        host = host.pin_memory()
    return table[host.to(table.device, non_blocking=True)]  # [N_tokens,4,4]


def camera_pose_per_token(packed: Any, sample_poses: Sequence[SampleCameraPoses | None]) -> torch.Tensor:
    """[N,4,4] fp32 start pose of every packed token in packed order: caption tokens -> the sample's caption pose (its
    view's for a per-view caption), vision tokens -> their view's, LiDAR / radar -> theirs, action tokens -> their
    stream's, anything else -> the identity."""
    device = next((sample.caption.device for sample in sample_poses if sample is not None), torch.device("cpu"))
    poses = torch.eye(4, device=device).repeat(packed.sequence_length, 1, 1)  # [N,4,4]
    if packed.text_indexes.numel():
        text_indexes = packed.text_indexes.to(device)  # [N_text]
        sample_of_token = torch.repeat_interleave(
            torch.arange(len(packed.sample_lens), device=device), torch.tensor(packed.sample_lens, device=device)
        )  # [sum(sample_lens)]
        poses[text_indexes] = torch.stack(
            [s.caption if s is not None else torch.eye(4, device=device) for s in sample_poses]
        )[sample_of_token[text_indexes]]  # [N_text,4,4]
    # Per-view text takes its camera's pose; shared captions keep the common reference. Caption boundaries are exactly
    # the packer's.
    if packed.text_caption_lens:
        sample_start = 0
        for sample, (lengths, view_ids, sample_len) in enumerate(
            zip(packed.text_caption_lens, packed.text_caption_view_ids, packed.sample_lens, strict=True)
        ):
            cursor = sample_start
            for count, view_id in zip(lengths, view_ids, strict=True):
                sample_pose = sample_poses[sample]
                if view_id >= 0 and sample_pose is not None:
                    if view_id >= len(sample_pose.views):
                        raise ValueError("Caption view has no corresponding camera pose")
                    poses[cursor : cursor + count] = sample_pose.views[view_id]  # [count,4,4]
                cursor += count
            # EOG is a text token after the generated stream, not a caption token: it keeps the shared anchor.
            sample_start += sample_len
    for name, modality, views_per_item, blocks in (
        (
            "vision",
            packed.vision,
            packed.num_views_per_vision_item,
            [None if s is None else s.views for s in sample_poses],
        ),
        ("lidar", packed.lidar, None, [None if s is None else s.lidar for s in sample_poses]),
        ("radar", packed.radar, None, [None if s is None else s.radar for s in sample_poses]),
        (
            "action",
            packed.action,
            packed.num_views_per_action_item,
            [None if s is None else s.streams for s in sample_poses],
        ),
    ):
        if modality is not None:
            sample_ids = packed.modality_sample_ids[name]
            poses[modality.sequence_indexes.to(device)] = _block_poses_per_token(
                name, modality, views_per_item, sample_ids, blocks, device=device
            )
    return poses


def pose_cape_payload(token_poses: torch.Tensor, input_pack: SequencePack) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-token poses ``[N,4,4]`` (packed order) as the attention's rotary CaPE payload: the und and gen streams in
    their padded order, padding rows the identity ([UND,57], [GEN,57])."""
    device = get_gen_seq(input_pack).device
    inv_freq = translation_rope_inv_freq(
        (ROTARY_CAPE_ROTATION_START - ROTARY_CAPE_TRANSLATION_START) // 3, ROTARY_CAPE_SCALE, ROTARY_CAPE_THETA, device
    )  # [8]
    payload_pack = from_all_seq(rotary_cape_payload(token_poses.to(device), inv_freq), input_pack)  # zero padding
    identity = rotary_cape_payload(torch.eye(4, device=device)[None], inv_freq)  # [1,57]
    und, gen = get_und_seq(payload_pack), get_gen_seq(payload_pack)  # fresh tensors
    und[len(input_pack["_causal_indices"]) :] = identity
    gen[len(input_pack["_full_indices"]) :] = identity
    return und, gen

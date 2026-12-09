# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

"""Assign static rig CaPE to native AV controls, targets and per-view captions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from cosmos_framework.model.attention.rotary_cape import (
    _rotary_cape_transform,
    rotary_cape_payload,
    translation_rope_inv_freq,
)
from cosmos_framework.model.mot.sequence_pack import from_und_gen_splits, get_gen_seq, get_und_seq

if TYPE_CHECKING:
    from cosmos_framework.model.mot.attention.multiview_mask import SensorMaskItem
    from cosmos_framework.model.mot.sequence_pack import SequencePack


def build_av_cape_payload(
    poses: Sequence[torch.Tensor],  # per sample [V+has_lidar+R,4,4]
    sensors: Sequence[Sequence[SensorMaskItem]],
    caption_lens: Sequence[Sequence[int]],
    caption_views: Sequence[Sequence[int]],
    *,
    und_len: int,
    gen_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [UND,57], [GEN,57] in native packed order, with identity on padding.

    Match Xin's head_dim=128 rotary_cape: translation slots 31:55, rotation
    slots 55:64, scale=10 rad/m and theta=1000. A per-camera caption shares its
    camera pose; a shared caption uses the common rig origin. Sensor view offsets
    already distinguish LiDAR and front radar from RGB, and repeat for each control/target pair.
    Every token of a sensor shares its extrinsics, including polar radar tokens; grid cells are not projected to XYZ.
    """
    if not (len(poses) == len(sensors) == len(caption_lens) == len(caption_views)):
        raise ValueError("CaPE requires geometry, sensors and captions for every packed sample")
    inv_freq = translation_rope_inv_freq(8, 10.0, 1000.0, device)  # [8]
    identity = rotary_cape_payload(torch.eye(4, device=device)[None], inv_freq)  # [1,57]
    und = identity.expand(und_len, -1).clone()  # [UND,57]
    gen = identity.expand(gen_len, -1).clone()  # [GEN,57]
    ui = gi = 0
    for matrices, items, lengths, views in zip(poses, sensors, caption_lens, caption_views, strict=True):
        payload = rotary_cape_payload(matrices.to(device=device), inv_freq)  # [V+has_lidar+R,57]
        num_camera_views = max(item.num_views for item in items if item.view_offset == 0)
        radar_views = list(dict.fromkeys(item.view_offset for item in items if item.is_radar))
        for count, view in zip(lengths, views, strict=True):
            if count < 0 or ui + count > und_len or view < -1 or view >= len(payload):
                raise ValueError("Invalid CaPE caption view or packed token count")
            if view >= 0:
                und[ui : ui + count] = payload[view]  # [count,57]
            ui += count
        for item in items:
            count = math.prod(item.token_shape)
            # RGB starts at zero; LiDAR's mask offset follows the batch's widest rig,
            # but its calibration follows this sample's cameras, then radar. Radar-only
            # samples omit the LiDAR row. Control/target items share each sensor's transform.
            has_lidar = any(other.view_offset > 0 and not other.is_radar for other in items)
            first = (
                num_camera_views + int(has_lidar) + radar_views.index(item.view_offset)
                if item.is_radar
                else (num_camera_views if item.view_offset > 0 else item.view_offset)
            )
            last = first + item.num_views
            if first < 0 or last > len(payload) or gi + count > gen_len or count % item.num_views:
                raise ValueError("Invalid CaPE sensor view or packed token count")
            gen[gi : gi + count] = payload[first:last].repeat_interleave(count // item.num_views, dim=0)  # [count,57]
            gi += count
    return und, gen


def apply_av_cape(
    pack: SequencePack,
    payload: tuple[torch.Tensor, torch.Tensor],  # [UND,57], [GEN,57]
) -> SequencePack:
    """Rotate post-mRoPE Q or K after CP all-to-all; V and the attention mask stay unchanged."""
    und = _rotary_cape_transform(get_und_seq(pack), payload[0], 31, 55)  # [UND,H,128]
    gen = _rotary_cape_transform(get_gen_seq(pack), payload[1], 31, 55)  # [GEN,H,128]
    return from_und_gen_splits(und, gen, pack)

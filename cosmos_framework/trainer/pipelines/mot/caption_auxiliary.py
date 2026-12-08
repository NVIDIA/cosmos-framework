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

"""Camera-local bbox weights for the existing flow-matching objective.

Recipes mix whole ordinary-generation batches with annotated batches using the
joint dataloader's stream ratios. Only annotated streams attach JSON metadata;
ordinary streams retain their captions and objective. Model forward is unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from cosmos_framework.data.generator.caption_roi import (
    build_caption_roi_candidates,
    build_caption_roi_mask,
    select_rotating_caption_candidates,
)
from cosmos_framework.trainer.pipelines.mot.config import CaptionAuxiliaryConfig

if TYPE_CHECKING:
    from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
    from cosmos_framework.data.sequence_packing.common.sequence import PackedSequence


def build_roi_loss_components(
    roi: torch.Tensor,  # [T,H,W]
    components: torch.Tensor | None,  # [G,T,H,W] or None
    *,
    target_share: float,
    max_multiplier: float,
) -> torch.Tensor:  # [G,T,H,W]
    """Multiply spatial components so the ROI reaches its target share of weight.

    Clean frames are masked by flow matching afterwards. The shared spatial
    reducer normalizes once per frame. Unannotated frames retain their incoming
    weights. With no existing components, use a single uniform component.
    """
    if components is None:
        components = torch.ones_like(roi, dtype=torch.float32)[None]  # [1,T,H,W]
    roi_float = roi.to(device=components.device, dtype=torch.float32)  # [T,H,W]
    base = components.sum(dim=0)  # [T,H,W]
    mass = base.sum(dim=(-2, -1), keepdim=True)  # [T,1,1]
    fraction = (base * roi_float).sum(dim=(-2, -1), keepdim=True) / mass.clamp_min(1e-8)  # [T,1,1]
    multiplier = (target_share * (1 - fraction) / (fraction.clamp_min(1e-8) * (1 - target_share))).clamp(
        min=1, max=max_multiplier
    )  # [T,1,1]
    weights = 1 + roi_float * (multiplier - 1)  # [T,H,W]
    return components * weights[None]  # [G,T,H,W]


def prepare_multiview_caption_auxiliary(
    *,
    packed: PackedSequence,
    clean: GenerationDataClean,
    input_tokens: list[list[int]],
    metadata: Sequence[str | None] | None,
    tokenizer: Any,
    temporal_compression: int,
    iteration: int,
    config: CaptionAuxiliaryConfig,
) -> tuple[list[torch.Tensor | None] | None, dict[str, float]]:
    """Compose ROI and WSM components from the same CP payload as captions/latents.

    Caption lengths include packing special tokens. Restrict substring matching to
    each camera's own slice, even when two captions have identical object prose.
    The supported layout is a camera-major target plus zero or one WSM item.
    """
    # The selected dataloader determines the batch's mode. No metadata denotes
    # ordinary generation: skip JSON parsing and ROI weights entirely.
    if metadata is None or not config.roi_weighting_enabled:
        return clean.vision_spatial_components, {}
    if packed.vision is None or clean.x0_tokens_vision is None or clean.fps_vision is None:
        raise ValueError("Caption auxiliary losses require camera vision and FPS metadata")
    if len(metadata) != clean.batch_size or len(packed.text_caption_lens) != clean.batch_size:
        raise ValueError("Caption auxiliary metadata must accompany every packed sample")
    if packed.num_views_per_vision_item is None:
        raise ValueError("Caption auxiliary losses require per-camera VAE encoding")
    item_counts = packed.num_vision_items_per_sample or [1] * clean.batch_size
    shapes = packed.vision.token_shapes
    max_objects = config.max_objects_per_camera
    roi_masks: dict[int, torch.Tensor] = {}  # annotated target item -> [T,H,W]
    fps_values = clean.fps_vision.detach().float().reshape(-1).cpu()  # [B]
    text_start = token_slot = item_start = 0
    has_candidates = False
    for sample_index, (value, item_count) in enumerate(zip(metadata, item_counts, strict=True)):
        caption_lengths = packed.text_caption_lens[sample_index]
        if value is None:
            # Other VET transfer controls can share this payload with WSM.
            text_start += sum(caption_lengths)
            token_slot += len(caption_lengths)
            item_start += item_count
            continue
        if item_count not in (1, 2):
            raise ValueError("Caption auxiliary losses support RGB with zero or one aligned WSM control")
        record = json.loads(value)
        views = record["views"]
        target_item = item_start + item_count - 1
        roi_masks[target_item] = torch.zeros(clean.x0_tokens_vision[target_item].shape[-3:], dtype=torch.bool)
        if len(views) != len(caption_lengths) or packed.num_views_per_vision_item[target_item] != len(views):
            raise ValueError("Caption/camera/latent view counts do not match")
        target_t = shapes[target_item][0]
        if target_t % len(views):
            raise ValueError("Camera-major latent time must divide evenly into views")
        frames = target_t // len(views)
        for item in range(item_start, item_start + item_count):
            if shapes[item] != shapes[target_item] or packed.num_views_per_vision_item[item] != len(views):
                raise ValueError("WSM and RGB views must have matching grids")
        for view_index, (view, caption_length) in enumerate(zip(views, caption_lengths, strict=True)):
            text_end = text_start + caption_length
            candidates = build_caption_roi_candidates(
                caption=view["caption"],
                annotations=view["roi_annotations"],
                input_token_ids=input_tokens[token_slot],
                packed_text_ids=packed.text_ids[text_start:text_end],  # [N_view_text]
                tokenizer=tokenizer,
                include_static_objects=config.include_static_objects,
                vision_fps=float(fps_values[sample_index]),
                temporal_compression_factor=temporal_compression,
                num_latent_frames=frames,
                time_offset_s=float(view["time_offset_s"]),
            )
            # A whole-frame box produces uniform FM weights; keep it out of the budget.
            candidates = [
                c
                for c in candidates
                if (c.bbox_xyxy[2] - c.bbox_xyxy[0]) * (c.bbox_xyxy[3] - c.bbox_xyxy[1]) < 1e6 * (1 - 1e-6)
            ]
            text_start, token_slot = text_end, token_slot + 1
            selected = select_rotating_caption_candidates(
                candidates,
                max_objects=max_objects,
                sample_id=f"{record['sample_id']}:{view['camera']}:{view['caption_field']}",
                iteration=iteration,
                seed=config.seed,
            )
            has_candidates = has_candidates or bool(selected)
            _, latent_h, latent_w = roi_masks[target_item].shape
            if roi_masks[target_item].shape[0] != target_t:
                raise ValueError("Caption ROI requires transformer temporal patch size one")
            # Dilate within this view BEFORE inserting it into camera-major time.
            roi_masks[target_item][view_index * frames : (view_index + 1) * frames] = build_caption_roi_mask(
                selected,
                num_latent_frames=frames,
                latent_height=latent_h,
                latent_width=latent_w,
                spatial_dilation=config.roi_spatial_dilation,
                temporal_dilation=config.roi_temporal_dilation,
            )  # [T_view,H_lat,W_lat]
        item_start += item_count
    # An annotated stream can retain dense-only captions, an empty object list,
    # or boxes lost to crop/token truncation. Preserve existing spatial weights in those cases.
    if not has_candidates:
        return clean.vision_spatial_components, {"caption_roi_loss_target_fraction": 0.0}
    components = list(clean.vision_spatial_components or [None] * len(clean.x0_tokens_vision))
    for item, mask in roi_masks.items():
        if mask.any():
            components[item] = build_roi_loss_components(
                mask,
                components[item],
                target_share=config.roi_target_share,
                max_multiplier=config.roi_max_multiplier,
            )  # [G,T,H,W]
    fraction = sum(float(mask.float().mean()) for mask in roi_masks.values()) / len(roi_masks)
    return components, {"caption_roi_loss_target_fraction": fraction}

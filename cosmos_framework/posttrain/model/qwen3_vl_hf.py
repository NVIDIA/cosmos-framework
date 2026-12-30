# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Qwen3-VL HF backbone adaptation for Transformers 5 (5.17).

The Transformers 5 counterpart of the framework's one-vision-call forward
(``cosmos_framework/model/reasoner/qwen3_vl/single_vision_forward.py``), whose installer accepts a
Transformers ``Qwen3VLModel`` only on Transformers 4.57. That forward changes three things in
``Qwen3VLModel.forward``:

1. Exactly one vision-tower call per forward on every rank. FSDP all-gathers the vision blocks once
   per call, so ranks must agree on the call count: images and videos are encoded in ONE call, and a
   text-only batch encodes a zero dummy image whose merged and DeepStack features are sliced to
   ``[0:0]`` and still scattered, keeping the tower in the graph with exact-zero gradients. Stock
   Transformers 5 still skips the tower for text-only batches and encodes images and videos in two
   calls, so this module restores (1).
2. M-RoPE positions and the ``rope_deltas`` cache. Stock ``compute_3d_position_ids`` now derives them
   from ``mm_token_type_ids`` (``HFModel.prepare_policy_batch`` supplies them when the processor did
   not), so it is reused and fed only the REAL grids. Its text-only positions are ``arange`` instead
   of 4.57's attention-mask cumsum: equal on every non-pad token of right-padded batches.
3. The framework's multimodal context-parallel input sharding (``_cosmos_multimodal_cp_group``).
   ``HFModel`` never sets that group, so it is not carried over.

Install on the backbone before FSDP wrapping. The stock dense and MoE text backbones keep
their state-dict names, block types and output classes.
"""

from __future__ import annotations

from functools import partial
from types import MethodType
from typing import Any

import torch
from transformers.cache_utils import Cache
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel, Qwen3VLModelOutputWithPast
from transformers.utils.generic import can_return_tuple

# Prefixes of Transformers' precomputed per-modality vision kwargs (``image_cu_seqlens``, ...).
_MODALITY_KWARG_PREFIXES = ("image_", "video_", "audio_")


def _dummy_pixels(model: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero patches for one spatially merged token, using the actual vision patch geometry."""
    merge = model.visual.spatial_merge_size
    patch = model.visual.patch_embed
    width = patch.in_channels * patch.temporal_patch_size * patch.patch_size**2
    pixels = torch.zeros(merge**2, width, device=device, dtype=model.visual.dtype)  # [patches,patch_width]
    grid = torch.tensor([[1, merge, merge]], device=device, dtype=torch.long)  # [1,THW]
    return pixels, grid


@can_return_tuple
def _forward(
    self: Any,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    past_key_values: Cache | None = None,
    inputs_embeds: torch.Tensor | None = None,
    pixel_values: torch.Tensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    video_grid_thw: torch.Tensor | None = None,
    mm_token_type_ids: torch.Tensor | None = None,
    *,
    _output_class: type = Qwen3VLModelOutputWithPast,
    **kwargs: Any,
) -> Qwen3VLModelOutputWithPast:
    """Upstream multimodal assembly, with exactly one vision-tower call per forward."""
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)  # [B,L,H]

    media = [
        (p, g) for p, g in ((pixel_values, image_grid_thw), (pixel_values_videos, video_grid_thw)) if p is not None
    ]
    if any(grid is None for _, grid in media):
        raise ValueError("image_grid_thw / video_grid_thw must accompany pixel_values / pixel_values_videos")
    if media:
        pixels = torch.cat([p for p, _ in media], dim=0)  # [patches,patch_width], images first
        grid = torch.cat([g for _, g in media], dim=0)  # [media,THW]
    else:
        pixels, grid = _dummy_pixels(self, inputs_embeds.device)
    # Precomputed per-modality layouts describe one modality's grid, not the merged one; the tower
    # derives every layout from `grid` instead.
    tower_kwargs = {key: value for key, value in kwargs.items() if not key.startswith(_MODALITY_KWARG_PREFIXES)}
    vision = self.get_image_features(pixels, grid, return_dict=True, **tower_kwargs)
    embeds = torch.cat(vision.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)  # [tokens,H]
    # The dummy counts as an image with zero tokens: its slices are empty but graph-connected.
    image_tokens = 0 if pixel_values is None else sum(len(c) for c in vision.pooler_output[: len(image_grid_thw)])
    image_embeds, video_embeds = embeds[:image_tokens], embeds[image_tokens:]  # [image_tokens,H], [video_tokens,H]
    deepstack_image_embeds = [features[:image_tokens] for features in vision.deepstack_features]
    deepstack_video_embeds = [features[image_tokens:] for features in vision.deepstack_features]

    image_mask = None
    video_mask = None
    if pixel_values is not None or not media:
        image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)  # [B,L,H]
    if pixel_values_videos is not None:
        _, video_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)  # [B,L,H]

    # Upstream DeepStack aggregation, unchanged.
    visual_pos_masks = None
    deepstack_visual_embeds = None
    if image_mask is not None and video_mask is not None:
        image_mask = image_mask[..., 0]  # [B,L]
        video_mask = video_mask[..., 0]  # [B,L]
        visual_pos_masks = image_mask | video_mask  # [B,L]
        deepstack_visual_embeds = []
        image_mask_joint = image_mask[visual_pos_masks]  # [visual_tokens]
        video_mask_joint = video_mask[visual_pos_masks]  # [visual_tokens]
        for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
            embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
            embed_joint[image_mask_joint, :] = img_embed
            embed_joint[video_mask_joint, :] = vid_embed
            deepstack_visual_embeds.append(embed_joint)  # [visual_tokens,H]
    elif image_mask is not None:
        visual_pos_masks = image_mask[..., 0]  # [B,L]
        deepstack_visual_embeds = deepstack_image_embeds
    elif video_mask is not None:
        visual_pos_masks = video_mask[..., 0]  # [B,L]
        deepstack_visual_embeds = deepstack_video_embeds

    if position_ids is None:
        # Only REAL grids reach M-RoPE; the dummy must not change positions or token counts.
        position_ids = self.compute_3d_position_ids(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            mm_token_type_ids=mm_token_type_ids,
        )
    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack_visual_embeds,
        **kwargs,
    )
    return _output_class(**outputs, rope_deltas=self.rope_deltas)


def patch_qwen3_vl_forward(model: Qwen3VLModel) -> None:
    """Bind only this instance; call before ``HFModel.setup`` captures FSDP forwards."""
    # Refuse at construction (as the framework's installer does) rather than failing inside a later forward:
    # remote-code or MoE backbones have other attributes and output types.
    if not isinstance(model, Qwen3VLModel):
        raise TypeError(f"patch_qwen3_vl_forward expects a dense Qwen3VLModel backbone, got {type(model)}")
    model.forward = MethodType(_forward, model)


def patch_qwen3_vl_moe_forward(model: torch.nn.Module) -> None:
    """Use the synchronized media path with stock MoE routing and its output type."""
    from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
        Qwen3VLMoeModel,
        Qwen3VLMoeModelOutputWithPast,
    )

    if type(model) is not Qwen3VLMoeModel:
        raise TypeError(f"expected the stock Qwen3VLMoeModel backbone, got {type(model)}")
    model.forward = MethodType(partial(_forward, _output_class=Qwen3VLMoeModelOutputWithPast), model)


def qwen3_vl_moe_expert_layout(name: str, weight: torch.Tensor, target: torch.Size) -> torch.Tensor:
    """Transpose the original Qwen3-VL-MoE [E,in,out] expert layout when required."""
    if not name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
        return weight
    if weight.ndim != 3:
        raise ValueError(f"Qwen3-VL-MoE expert tensor {name} must have three axes")
    flipped = weight.transpose(-1, -2)
    if weight.shape == target and flipped.shape == target:
        raise ValueError(f"Qwen3-VL-MoE expert tensor {name} has ambiguous square weight layout")
    if weight.shape == target:
        return weight
    if flipped.shape == target:
        return flipped.contiguous()
    raise ValueError(f"Qwen3-VL-MoE expert tensor {name} has layout {weight.shape}, expected {target}")

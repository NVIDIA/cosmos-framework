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
"""Batch-level helpers for paired super-resolution training with LR conditioning."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.configs.base.defaults.high_resolution import ResolutionCapability
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.utils import (
    SR_LR_TOKENIZER_RESOLUTION_KEY,
    SR_MODALITIES,
    SR_MODALITY_KEY,
    SR_PAIRED_SAMPLE_TYPE,
    SR_SAMPLE_METADATA_KEYS,
    SR_SAMPLE_TYPE_KEY,
)


def aligned_optional_batch_values(
    data_batch: dict[str, Any],
    key: str,
    batch_size: int,
) -> list[Any | None]:
    """Return one optional value per sample for a ragged SR batch field."""
    value = data_batch.get(key)
    if value is None:
        return [None] * batch_size
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{key} must be a per-sample list for HR/SR training.")
    if len(value) != batch_size:
        raise ValueError(f"{key} has {len(value)} entries for a batch of {batch_size} samples.")
    return list(value)


def resolve_hr_sr_loss_multiplier(
    data_batch: dict[str, Any],
    *,
    batch_size: int,
    configured_scale: float,
) -> float:
    """Return the HR/SR vision-loss multiplier for one homogeneous packed batch."""
    sample_types = aligned_optional_batch_values(data_batch, SR_SAMPLE_TYPE_KEY, batch_size)
    explicit_types = [sample_type is not None for sample_type in sample_types]
    if any(explicit_types) and not all(explicit_types):
        raise ValueError("A packed batch must not mix legacy and explicit HR/SR sample types.")
    if not any(explicit_types):
        return 1.0
    if any(sample_type != SR_PAIRED_SAMPLE_TYPE for sample_type in sample_types):
        raise ValueError(f"Unsupported {SR_SAMPLE_TYPE_KEY}: {sample_types!r}.")
    return configured_scale


SEQUENCE_LR_CONDITIONING_WORKFLOW = "sequence_lr_conditioning"


def _enabled_sr_workflow(config: object) -> str:
    high_resolution = getattr(config, "high_resolution", None)
    if not getattr(high_resolution, "enabled", False):
        return "none"
    return getattr(high_resolution, "sr_workflow", "none")


def sequence_lr_conditioning_enabled(config: object) -> bool:
    """Return whether a model config packs the LR latent as a clean item before the HR target."""
    return _enabled_sr_workflow(config) == SEQUENCE_LR_CONDITIONING_WORKFLOW


def crop_scaled_condition_items(
    x0_tokens_vision: list[torch.Tensor] | None,  # list[[1,C,T,H,W]]
    num_vision_items_per_sample: list[int] | None,
    sequence_plans: Sequence[SequencePlan],
) -> list[torch.Tensor] | None:
    """Crop each spatially scaled vision item to the part that covers its sample's target.

    A scaled item (``SequencePlan.vision_spatial_position_scales``) sits in the coordinates of its
    sample's last vision item and covers that item's whole padded canvas: a paired-SR LR is degraded
    from the padded HR. Padding removal keeps only the target's top-left content, so the scaled item
    keeps the top-left rows and columns that cover it, ``ceil(target / scale)``, and drops the ones
    that cover only padding.
    """
    if not any(plan.vision_spatial_position_scales for plan in sequence_plans):
        return x0_tokens_vision
    if x0_tokens_vision is None or num_vision_items_per_sample is None:
        raise ValueError("Spatially scaled vision items require multi-item vision samples.")
    cropped = list(x0_tokens_vision)
    item_start = 0
    for plan, num_items in zip(sequence_plans, num_vision_items_per_sample, strict=True):
        scales = plan.vision_spatial_position_scales
        if scales is not None:
            if len(scales) != num_items:
                raise ValueError("vision_spatial_position_scales must have one entry per vision item.")
            target = cropped[item_start + num_items - 1]  # [1,C,T,H,W]
            target_height, target_width = int(target.shape[-2]), int(target.shape[-1])
            for item_index, scale in enumerate(scales[:-1]):
                if scale is None:
                    continue
                item = cropped[item_start + item_index]  # [1,C,T,h,w]
                crop_height = min(int(item.shape[-2]), math.ceil(target_height / scale[0]))
                crop_width = min(int(item.shape[-1]), math.ceil(target_width / scale[1]))
                cropped[item_start + item_index] = item[..., :crop_height, :crop_width].contiguous()  # [1,C,T,h',w']
        item_start += num_items
    return cropped


def aligned_sr_sample_metadata(
    data_batch: dict[str, Any],
    batch_size: int,
) -> tuple[list[Any | None], list[Any | None]]:
    """Validate the paired-SR sample type and its declared modality."""
    sample_types = aligned_optional_batch_values(data_batch, SR_SAMPLE_TYPE_KEY, batch_size)
    modalities = aligned_optional_batch_values(data_batch, SR_MODALITY_KEY, batch_size)
    for sample_idx, (sample_type, modality) in enumerate(zip(sample_types, modalities, strict=True)):
        if sample_type not in {None, SR_PAIRED_SAMPLE_TYPE}:
            raise ValueError(f"Unsupported {SR_SAMPLE_TYPE_KEY} at sample {sample_idx}: {sample_type!r}.")
        if sample_type == SR_PAIRED_SAMPLE_TYPE:
            if modality not in SR_MODALITIES:
                raise ValueError(
                    f"Paired SR sample {sample_idx} requires {SR_MODALITY_KEY} to be one of "
                    f"{sorted(SR_MODALITIES)}; got {modality!r}."
                )
        elif modality is not None:
            raise ValueError(
                f"{SR_MODALITY_KEY} at sample {sample_idx} requires {SR_SAMPLE_TYPE_KEY}={SR_PAIRED_SAMPLE_TYPE!r}."
            )
    return sample_types, modalities


def validate_sr_training_samples(
    data_batch: dict[str, Any],
    lr_items: Sequence[torch.Tensor],
    capabilities: list[ResolutionCapability],
    requested_hr_sizes: list[tuple[int, int]],
    resolution_sizes: Mapping[str, Mapping[str, tuple[int, int]]],
    *,
    sr_workflow: str,
    num_frames: Sequence[int] | None = None,
) -> None:
    """Validate paired-SR metadata and each sample's LR item before the VAE runs.

    ``lr_items`` holds each sample's first vision item, its LR. ``num_frames`` is each sample's HR
    frame count. It defaults to the capability's declared count, which is exact unless the
    capability declares a variable-length range.
    """
    batch_size = len(capabilities)
    expected_frames = [capability.num_frames for capability in capabilities] if num_frames is None else list(num_frames)
    sample_types, modalities = aligned_sr_sample_metadata(data_batch, batch_size)
    metadata_values = {
        key: aligned_optional_batch_values(data_batch, key, batch_size) for key in SR_SAMPLE_METADATA_KEYS
    }

    for sample_idx, (sample_type, modality, lr_pixels, capability, requested_hr_size, sample_frames) in enumerate(
        zip(sample_types, modalities, lr_items, capabilities, requested_hr_sizes, expected_frames, strict=True)
    ):
        values = {key: metadata_values[key][sample_idx] for key in SR_SAMPLE_METADATA_KEYS}
        present_keys = {key for key, value in values.items() if value is not None}

        if sample_type is None and present_keys:
            raise ValueError(f"SR metadata at sample {sample_idx} requires {SR_SAMPLE_TYPE_KEY}='paired_sr'.")
        if sample_type != SR_PAIRED_SAMPLE_TYPE:
            continue
        if sr_workflow != SEQUENCE_LR_CONDITIONING_WORKFLOW:
            raise ValueError("Paired SR training samples require the sequence LR-conditioning workflow.")
        if present_keys != set(SR_SAMPLE_METADATA_KEYS):
            missing_keys = sorted(set(SR_SAMPLE_METADATA_KEYS).difference(present_keys))
            raise ValueError(f"Paired SR sample {sample_idx} is missing metadata: {missing_keys}.")
        if modality != capability.modality:
            raise ValueError(
                f"Paired SR sample {sample_idx} declares modality {modality!r}; "
                f"resolved capability uses {capability.modality!r}."
            )

        lr_route = values[SR_LR_TOKENIZER_RESOLUTION_KEY]
        if not isinstance(lr_pixels, torch.Tensor) or lr_pixels.ndim not in {3, 4, 5}:
            raise ValueError(
                f"Paired SR sample {sample_idx} requires an LR item shaped [C,H,W], [C,T,H,W] or [B,C,T,H,W]."
            )
        if lr_pixels.ndim == 3:
            lr_pixels = lr_pixels.unsqueeze(1)  # [C,1,H,W]
        if lr_pixels.ndim == 5 and int(lr_pixels.shape[0]) != 1:
            raise ValueError(
                f"Paired SR sample {sample_idx} requires one LR item, got batch size {lr_pixels.shape[0]}."
            )
        if int(lr_pixels.shape[-4]) != 3:
            raise ValueError(f"Paired SR sample {sample_idx} requires three-channel LR pixels.")
        if lr_pixels.dtype != torch.uint8:
            raise ValueError(f"Paired SR sample {sample_idx} requires uint8 LR pixels before VAE normalization.")
        if int(lr_pixels.shape[-3]) != sample_frames:
            raise ValueError(
                f"Paired SR sample {sample_idx} has {int(lr_pixels.shape[-3])} LR frames; expected {sample_frames}."
            )
        if lr_route != capability.lr_resolution:
            raise ValueError(
                f"Paired SR sample {sample_idx} declares LR tokenizer route {lr_route!r}; "
                f"expected {capability.lr_resolution!r}."
            )
        hr_size_map = resolution_sizes.get(capability.hr_resolution)
        lr_size_map = resolution_sizes.get(capability.lr_resolution)
        if hr_size_map is None or lr_size_map is None:
            raise ValueError(
                f"Paired SR sample {sample_idx} references undefined resolution families "
                f"{capability.lr_resolution!r} -> {capability.hr_resolution!r}."
            )
        matching_aspects = [aspect for aspect, size in hr_size_map.items() if size == requested_hr_size]
        if len(matching_aspects) != 1:
            raise ValueError(
                f"Paired SR sample {sample_idx} cannot resolve one aspect ratio for HR size {requested_hr_size}."
            )
        aspect_ratio = matching_aspects[0]
        if aspect_ratio not in lr_size_map:
            raise ValueError(
                f"Paired SR sample {sample_idx} has no {capability.lr_resolution!r} LR size for {aspect_ratio}."
            )
        expected_lr_size = lr_size_map[aspect_ratio]
        actual_lr_size = (int(lr_pixels.shape[-1]), int(lr_pixels.shape[-2]))
        if actual_lr_size != expected_lr_size:
            raise ValueError(
                f"Paired SR sample {sample_idx} has LR size {actual_lr_size[0]}x{actual_lr_size[1]}; "
                f"expected {expected_lr_size[0]}x{expected_lr_size[1]}."
            )

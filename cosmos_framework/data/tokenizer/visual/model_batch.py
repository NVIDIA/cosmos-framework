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

"""UniAE media crop/resize helpers (data-side members of the source ``uniae/models/utils.py``)."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

EPS = 1e-6


def crop_tensors_to_match(rec_list: list[torch.Tensor], img_list: list[torch.Tensor]) -> list[torch.Tensor]:
    """Crop tensors in rec_list to match shapes in img_list.

    Args:
        rec_list: List of tensors to be cropped.
        img_list: List of reference tensors with target shapes.

    Returns:
        List of cropped tensors.
    """
    if len(rec_list) != len(img_list):
        raise ValueError(f"Lists must have same length. Got {len(rec_list)} and {len(img_list)}")

    cropped_list = []
    for rec_tensor, img_tensor in zip(rec_list, img_list):
        # Get the minimum shape for each dimension
        min_shapes = [min(r, i) for r, i in zip(rec_tensor.shape, img_tensor.shape)]

        # Create slicing for each dimension
        slices = tuple(slice(0, min_shape) for min_shape in min_shapes)

        # Crop the rec_tensor
        cropped_tensor = rec_tensor[slices]
        cropped_list.append(cropped_tensor.clamp(-1 + EPS, 1 - EPS))

    return cropped_list


def resize_and_crop(
    imgs: list[torch.Tensor],
    target_length: int | tuple[int, int] = 256,
    crop: Literal["center", "given", "random"] = "center",
    crop_pos: tuple[tuple[int, int], ...] = ((0, 0),),
) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[tuple[int, int]]]:
    """Resize images based on shortest edge and perform crop.

    Args:
        imgs: List of input tensors, each of shape [C, H, W] or [B, C, H, W].
        target_length: Target length for shortest edge.
        crop: Crop mode ("center", "random", or "given").
        crop_pos: Position to crop when crop="given".

    Returns:
        List of resized and cropped images, or tuple with crop positions for random.
    """
    processed_imgs = []
    all_crop_pos = []

    for idx, img in enumerate(imgs):
        # Add batch dimension if needed
        if len(img.shape) == 3:
            img = img.unsqueeze(0)

        # Get current dimensions
        _, _, h, w = img.shape

        # Handle tuple vs int target length
        if isinstance(target_length, tuple):
            target_h, target_w = target_length
        else:
            target_h = target_w = target_length

        # Calculate scale factor
        scale_h = target_h / h
        scale_w = target_w / w
        scale = max(scale_h, scale_w)

        # Calculate new dimensions after scaling
        new_h = int(h * scale)
        new_w = int(w * scale)

        # Resize image
        img = F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=False)

        # For safety, ensure new dimensions are at least as large as target
        if new_h < target_h or new_w < target_w:
            scale_fix = max(target_h / new_h, target_w / new_w)
            new_h = int(new_h * scale_fix)
            new_w = int(new_w * scale_fix)
            img = F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=False)

        if crop == "center":
            start_h = (new_h - target_h) // 2
            start_w = (new_w - target_w) // 2
        elif crop == "random":
            h_range = max(1, new_h - target_h + 1)
            w_range = max(1, new_w - target_w + 1)
            start_h = torch.randint(0, h_range, (1,)).item()
            start_w = torch.randint(0, w_range, (1,)).item()
        elif crop == "given":
            if idx < len(crop_pos):
                start_h, start_w = crop_pos[idx]
            else:
                start_h = (new_h - target_h) // 2
                start_w = (new_w - target_w) // 2
        else:
            raise ValueError(f"Invalid crop mode: {crop}")

        # Ensure start positions don't go out of bounds
        start_h = min(start_h, new_h - target_h)
        start_w = min(start_w, new_w - target_w)
        start_h = max(0, start_h)
        start_w = max(0, start_w)

        # Perform crop
        img = img[:, :, start_h : start_h + target_h, start_w : start_w + target_w]
        processed_imgs.append(img)
        all_crop_pos.append((start_h, start_w))

    if crop == "random":
        return processed_imgs, all_crop_pos

    return processed_imgs

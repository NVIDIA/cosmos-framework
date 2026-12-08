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

"""Shared image-augmentation recipes for Action datasets."""

from collections.abc import Callable

import torch
import torchvision.transforms.v2 as T

from cosmos_framework.datasets.generator.action.utils.viewpoint_utils import compose_multiview

DROID_IMAGE_CROP_RATIO = 0.95


def build_droid_image_augmentor(image_height: int, image_width: int) -> T.Compose:
    """Build the spatial and photometric augmentation recipe used by DROID."""
    return T.Compose(
        [
            T.RandomCrop((int(image_height * DROID_IMAGE_CROP_RATIO), int(image_width * DROID_IMAGE_CROP_RATIO))),
            T.Resize((image_height, image_width), antialias=True),
            T.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
        ]
    )


def apply_synchronized_image_augmentation(
    videos: list[torch.Tensor],  # Each video: [T,C,H,W]
    augmentor: Callable[[torch.Tensor], torch.Tensor],
) -> list[torch.Tensor]:  # Each returned video: [T,C,H,W]
    """Apply one sampled augmentation consistently across every frame and view."""
    if not videos:
        raise ValueError("At least one video is required for image augmentation")

    reference_shape = videos[0].shape[1:]
    if any(video.ndim != 4 or video.shape[1:] != reference_shape for video in videos):
        shapes = [tuple(video.shape) for video in videos]
        raise ValueError(f"All videos must have matching [C,H,W] dimensions, got {shapes}")

    frame_counts = [video.shape[0] for video in videos]
    combined = torch.cat(videos, dim=0)  # [sum(T),C,H,W]
    augmented = augmentor(combined)  # [sum(T),C,H,W]
    return list(torch.split(augmented, frame_counts, dim=0))


CROSS_RESOLUTION_IMAGE_CROP_RATIO = 0.95
CROSS_RESOLUTION_TOP_VIEW_SIZE = (480, 640)


def build_cross_resolution_image_augmentor() -> tuple[T.RandomCrop, T.ColorJitter]:
    """ """
    return T.RandomCrop(1), T.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08)


def apply_synchronized_cross_resolution_crop(
    groups: list[torch.Tensor],  # Each group: [N,C,H,W]; H,W may differ across groups
    crop: T.RandomCrop,
    crop_ratio: float = CROSS_RESOLUTION_IMAGE_CROP_RATIO,
) -> list[torch.Tensor]:  # Each returned group: [N,C,H,W], same shapes as input
    """Apply one sampled crop window across groups of differing resolution.

    Unlike ``apply_synchronized_image_augmentation``, groups do not need matching
    [C,H,W] -- each keeps its own size/aspect ratio. The crop keeps the same
    *relative* window (e.g. "2% down, 3% in from the left") across groups instead
    of the same pixel offsets.
    """
    if not groups:
        raise ValueError("At least one group is required for image augmentation")

    top_frac = torch.rand(()).item()
    left_frac = torch.rand(()).item()

    cropped = []
    for group in groups:
        _, _, height, width = group.shape
        crop_h = round(height * crop_ratio)
        crop_w = round(width * crop_ratio)
        crop_params = {
            "needs_pad": False,
            "needs_crop": True,
            "top": round(top_frac * (height - crop_h)),
            "left": round(left_frac * (width - crop_w)),
            "height": crop_h,
            "width": crop_w,
        }
        c = crop.transform(group, crop_params)  # [N,C,crop_h,crop_w]
        cropped.append(T.Resize((height, width), antialias=True)(c))  # [N,C,H,W]
    return cropped


def augment_cross_resolution_concat_view(
    top: torch.Tensor,  # [T,C,H,W] float in [0,1]
    left: torch.Tensor,  # [T,C,H_l,W_l]
    right: torch.Tensor,  # [T,C,H_r,W_r]
    augmentor: tuple[T.RandomCrop, T.ColorJitter],
) -> torch.Tensor:  # [T,C,H'+H_bottom,W']
    """Downsize the top view, crop all views with one shared window, compose them, then color-jitter.

    The top view is downsized first because color jitter on the composed video is the training-speed
    bottleneck at the native top resolution.
    """
    crop, color_jitter = augmentor
    top = torch.nn.functional.interpolate(
        top, size=CROSS_RESOLUTION_TOP_VIEW_SIZE, mode="bilinear", align_corners=False
    )  # [T,C,480,640]
    wrist = torch.cat([left, right], dim=0)  # [2T,C,H,W]
    top, wrist = apply_synchronized_cross_resolution_crop([top, wrist], crop)
    left, right = wrist[: left.shape[0]], wrist[left.shape[0] :]
    return color_jitter(compose_multiview(top, left, right))  # [T,C,3H/2,W]

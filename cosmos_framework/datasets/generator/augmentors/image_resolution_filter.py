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

from typing import Optional

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.datasets.generator.image_720_policy import (
    IMAGE_720_POLICY_CATALOGS,
    expanded_720_eligible,
    image_720_catalog,
)
from cosmos_framework.datasets.generator.utils import IMAGE_RES_SIZE_INFO, image_resolution_is_eligible

# Map dataset_resolution_type to resolution tier key in IMAGE_RES_SIZE_INFO
_DATASET_RESOLUTION_TIER: dict[str, str] = {
    "gt480p": "480",
    "gt720p": "720",
    "gt1080p": "1080",
    "gt1440p": "1440",
    "gt1024_shortside": "1024_shortside",
}


class ImageResolutionFilter(Augmentor):
    """
    Filters out image samples whose (width, height) are below the minimum for
    the sample's aspect ratio when dataset_resolution_type is not "all".
    Mirrors the resolution check used in video_parsing. With
    ``exclude_dataset_resolution_type``, samples that also pass that tier are
    filtered out too (see ``LanceImageDataset``).
    """

    def __init__(self, input_keys: list, output_keys: Optional[list] = None, args: Optional[dict] = None) -> None:
        super().__init__(input_keys, output_keys, args)
        self.image_key = args.get("image_key", "images") if args else "images"
        self.dataset_resolution_type = args.get("dataset_resolution_type", "all") if args else "all"
        self.resolution_tier = _DATASET_RESOLUTION_TIER.get(self.dataset_resolution_type)
        exclude = args.get("exclude_dataset_resolution_type") if args else None
        self.excluded_tier = _DATASET_RESOLUTION_TIER[exclude] if exclude is not None else None
        self.image_720_policy: str | None = args.get("image_720_policy") if args else None
        if self.image_720_policy is not None and (
            self.image_720_policy not in IMAGE_720_POLICY_CATALOGS or self.resolution_tier != "720"
        ):
            raise ValueError("image_720_policy requires a known 720 policy and gt720p filtering")
        self.allow_720p_upscale: bool = args.get("allow_720p_upscale", False) if args else False
        if self.allow_720p_upscale and self.resolution_tier != "720":
            raise ValueError("allow_720p_upscale requires dataset_resolution_type='gt720p'.")

    def __call__(self, data_dict: dict) -> dict | None:
        image = data_dict.get(self.image_key)
        if image is None:
            return data_dict

        # PIL Image has .size as (width, height)
        width, height = image.size

        aspect_ratio: str | None = None
        if "__url__" in data_dict:
            aspect_ratio = data_dict["__url__"].meta.opts["aspect_ratio"]

        if self.resolution_tier is not None:
            if self.image_720_policy is not None:
                catalog = image_720_catalog(self.image_720_policy)
                eligible = expanded_720_eligible(width, height, aspect_ratio, catalog)
            else:
                # Keep the legacy either-axis minimum, with an optional additive 10%
                # enlargement allowance at 720. The legacy rule is not a no-upscaling guarantee.
                min_w, min_h = IMAGE_RES_SIZE_INFO[self.resolution_tier][aspect_ratio]
                eligible = image_resolution_is_eligible(
                    width, height, min_w, min_h, allow_720p_upscale=self.allow_720p_upscale
                )
            if not eligible:
                return None
            # The excluded tier applies after either admission rule, as in the Arrow cache filter.
            if self.excluded_tier is not None:
                min_w, min_h = IMAGE_RES_SIZE_INFO[self.excluded_tier][aspect_ratio]
                if width >= min_w or height >= min_h:
                    return None

        return data_dict

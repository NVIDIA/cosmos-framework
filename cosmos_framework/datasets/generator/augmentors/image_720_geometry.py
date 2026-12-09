# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# NVIDIA proprietary and confidential.

"""Upsample or preserve native image pixels, then reflect-pad a 720 canvas."""

import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.datasets.generator.image_720_policy import image_720_catalog, image_720_target


class Image720Geometry(Augmentor):
    def __init__(self, policy: str) -> None:
        super().__init__(["images"])
        image_720_catalog(policy)
        self.policy: str = policy

    def __call__(self, data_dict: dict) -> dict:
        image = data_dict["images"]
        width, height = image.size
        aspect = data_dict["__url__"].meta.opts["aspect_ratio"]
        target_w, target_h = image_720_target(width, height, aspect, self.policy)
        scale = min(target_w / width, target_h / height)
        if self.policy != "upsample":
            scale = min(1.0, scale)
        resized_w, resized_h = round(width * scale), round(height * scale)
        if (resized_w, resized_h) != (width, height):
            image = TF.resize(image, [resized_h, resized_w], interpolation=InterpolationMode.BICUBIC, antialias=True)
        right, bottom = target_w - resized_w, target_h - resized_h
        if right or bottom:
            mode = "edge" if right >= resized_w or bottom >= resized_h else "reflect"
            image = TF.pad(image, [0, 0, right, bottom], padding_mode=mode)
        data_dict["images"] = image
        data_dict["image_size"] = torch.tensor([target_h, target_w, resized_h, resized_w], dtype=torch.float)  # [4]
        data_dict["image_720_policy"] = self.policy
        return data_dict

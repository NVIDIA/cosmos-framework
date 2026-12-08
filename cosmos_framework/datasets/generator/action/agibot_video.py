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

"""Video helpers shared by AgiBot action datasets."""

from __future__ import annotations

import torch
import torchvision.transforms.functional as transforms_F

AGIBOT_NATIVE_VIDEO_SIZE_HW: tuple[int, int] = (480, 640)
AGIBOT_RESIZED_VIDEO_SIZE_HW: tuple[int, int] = (360, 640)


def resize_to_640x360(
    video_tchw: torch.Tensor,  # [T,C,H,W]
) -> torch.Tensor:  # returns [T,C,360,640]
    """Resize a video tensor to 640x360."""

    resized = transforms_F.resize(
        video_tchw,
        list(AGIBOT_RESIZED_VIDEO_SIZE_HW),
        interpolation=transforms_F.InterpolationMode.BICUBIC,
        antialias=True,
    )  # [T,C,360,640]
    if video_tchw.is_floating_point():
        resized = resized.clamp_(0.0, 1.0)
    return resized

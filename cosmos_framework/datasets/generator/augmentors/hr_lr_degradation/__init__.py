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
"""On-the-fly HR-to-LR degradation operators for super-resolution training.

The package is device-agnostic (CPU dataloader workers or GPU) and fully seeded:
``degrade_hr_to_lr(hr, profile, scale, seed)`` returns the same LR for the same
inputs on every call, and the sampled parameters are returned as a record.

Modules:
- ``kernels``: blur kernel generators (Real-ESRGAN / BasicSR lineage), numpy.
- ``diffjpeg``: torch JPEG round trip (DiffJPEG lineage), any device.
- ``ops``: per-clip primitives on ``[T,C,H,W]`` float tensors in [0, 1].
- ``profiles``: dataclass configs and the named profile registry (P0, P1, ...).
- ``degrade``: the entry point that runs a profile on an HR clip or image.
"""

from cosmos_framework.datasets.generator.augmentors.hr_lr_degradation.degrade import (
    DegradationResult,
    degrade_hr_to_lr,
)
from cosmos_framework.datasets.generator.augmentors.hr_lr_degradation.profiles import (
    PROFILES,
    CleanResizeProfile,
    RealESRGANProfile,
    get_profile,
)

__all__ = [
    "PROFILES",
    "CleanResizeProfile",
    "DegradationResult",
    "RealESRGANProfile",
    "degrade_hr_to_lr",
    "get_profile",
]

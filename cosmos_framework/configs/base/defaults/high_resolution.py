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


"""Default-off super-resolution (LR-to-HR) architecture and checkpoint-capability configuration.

Ported from the legacy ``configs/base/defaults/model_config.py`` (tracked change, 673ce7641df).
"""

import math
from typing import Literal

import attrs

HighResolutionModality = Literal["text2image", "text2video", "image2image", "image2video", "video2video"]


def validate_finite_nonnegative(
    _instance: object,
    attribute: attrs.Attribute,
    value: float,
) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{attribute.name} must be finite and nonnegative.")


def convert_non_boolean_float(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid floating-point configuration values.")
    return float(value)


@attrs.define(slots=False)
class ResolutionCapability:
    """One LR-to-HR super-resolution route supported by a resolved checkpoint."""

    modality: str = attrs.field(
        validator=attrs.validators.in_({"text2image", "text2video", "image2image", "image2video", "video2video"})
    )
    hr_resolution: str = attrs.field(validator=[attrs.validators.instance_of(str), attrs.validators.min_len(1)])
    num_frames: int = attrs.field(validator=[attrs.validators.instance_of(int), attrs.validators.ge(1)])
    tokenizer_resolution: str = attrs.field(validator=[attrs.validators.instance_of(str), attrs.validators.min_len(1)])
    lr_resolution: str = attrs.field(validator=[attrs.validators.instance_of(str), attrs.validators.min_len(1)])


@attrs.define(slots=False)
class HighResolutionConfig:
    """Default-off super-resolution architecture and checkpoint-capability configuration."""

    enabled: bool = attrs.field(default=False, validator=attrs.validators.instance_of(bool))
    inference_capabilities_enabled: bool = attrs.field(default=False, validator=attrs.validators.instance_of(bool))
    sr_workflow: str = attrs.field(
        default="none",
        validator=attrs.validators.in_({"none", "sequence_lr_conditioning"}),
    )
    capabilities: list[ResolutionCapability] = attrs.field(
        factory=list,
        validator=attrs.validators.deep_iterable(
            member_validator=attrs.validators.instance_of(ResolutionCapability),
            iterable_validator=attrs.validators.instance_of(list),
        ),
    )

    def __attrs_post_init__(self) -> None:
        if self.enabled != (self.sr_workflow != "none"):
            raise ValueError("Enabled high-resolution support requires an SR workflow, and only then.")
        if self.sr_workflow == "none" and self.capabilities:
            raise ValueError("Capabilities apply only to an LR-to-HR workflow.")
        if self.sr_workflow != "none" and not self.capabilities:
            raise ValueError("An LR-to-HR workflow must declare at least one capability.")
        capability_keys = [
            (
                capability.modality,
                capability.lr_resolution,
                capability.hr_resolution,
                capability.num_frames,
            )
            for capability in self.capabilities
        ]
        if len(capability_keys) != len(set(capability_keys)):
            raise ValueError("High-resolution checkpoint capabilities must be unique.")

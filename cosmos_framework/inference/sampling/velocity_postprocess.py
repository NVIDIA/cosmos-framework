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


from __future__ import annotations

import dataclasses
from typing import Callable

import torch


@dataclasses.dataclass(frozen=True)
class VelocityPostprocess:
    """A velocity transform that declares its CFG branches before execution."""

    apply: Callable[[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float], list[torch.Tensor]]
    cfg_branches: Callable[[torch.Tensor], tuple[str, ...]]
    """Return the CFG branch names this postprocessor will execute, in order, at timestep [B,1]."""

    def __call__(
        self,
        velocity: list[torch.Tensor],  # list[[D]]
        noise_x: list[torch.Tensor],  # list[[D]]
        timestep: torch.Tensor,  # [B,1]
        text_guidance_scale: float,
    ) -> list[torch.Tensor]:  # list[[D]]
        return self.apply(velocity, noise_x, timestep, text_guidance_scale)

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

"""Coordinate helpers for the LiDAR TransformerVAE.

Only polar range-map coordinates are used (RoPE / neighborhood attention).
Alternate absolute PE modes (spherical harmonics, Fourier features) are not
part of the shipped checkpoint and were removed.
"""

from __future__ import annotations

import torch


def generate_polar_coords(H: int, W: int, device: torch.device | str = "cpu") -> torch.Tensor:  # returns [1,2,H,W]
    """Build polar angles for a range map.

    theta: azimuthal angle in [-pi, pi]
    phi: polar angle in [0, pi]
    """
    phi = (0.5 - torch.arange(H, device=device) / H) * torch.pi  # [H]
    theta = (1 - torch.arange(W, device=device) / W) * 2 * torch.pi - torch.pi  # [W]
    phi, theta = torch.meshgrid(phi, theta, indexing="ij")  # [H,W], [H,W]
    angles = torch.stack([phi, theta])  # [2,H,W]
    return angles[None]  # [1,2,H,W]

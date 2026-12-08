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

from typing import Any

import pytest
import torch


@pytest.mark.L0
@pytest.mark.CPU
def test_lidar_compression_is_inferred_from_network_architecture() -> None:
    from cosmos_framework.model.tokenizer.lidar.codec_v1 import infer_lidar_compression

    spatial, temporal = infer_lidar_compression(
        {
            "patch_size": [3, 5],
            "depths": [2, 2, 2, 2],
            "temporal_downsample": [True, False, True],
        }
    )

    assert spatial == (24, 40)
    assert temporal == 4


@pytest.mark.L0
@pytest.mark.CPU
def test_four_level_stack_reaches_symmetric_16x16_compression() -> None:
    """V1.2 buys its extra 2x from a fourth merge, not from a coarser patch.

    Built at a reduced resolution because the recipe's own 128x1808 canvas is
    far past what a CPU test can hold, but with V1.1's 2x2 patch and the level
    count that takes 8x8 to 16x16 -- the depth no config here had used before.
    """
    from cosmos_framework.model.tokenizer.lidar.codec_v1 import infer_lidar_compression
    from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import TransformerVAE

    config: dict[str, Any] = {
        "resolution": [64, 128],
        "in_channels": 3,
        "out_channels": 3,
        "z_dim": 16,
        "base_channels": 32,
        "patch_size": [2, 2],
        "window_size": [3, 5],
        "depths": [1, 1, 1, 1],
        "num_heads": [2, 2, 4, 4],
        "dilation": [1, 1, 1, 1],
        "temporal_downsample": [False, False, False],
        "temporal_upsample": [False, False, False],
        "mlp_ratio": 2.0,
        "mapping_depth": 1,
        "mask_as_input": False,
        "formulation": "VAE",
        "bottleneck_3d": True,
        "bottleneck_3d_max_t": 32,
        "bottleneck_3d_causal_time": True,
        "bottleneck_3d_rope": True,
    }
    assert infer_lidar_compression(config) == ((16, 16), 1)

    torch.manual_seed(0)
    model = TransformerVAE(**config).eval()
    clip = torch.randn(1, 3, 2, 64, 128)  # [1,3,2,64,128]

    with torch.no_grad():
        _, (mu, _) = model.encode(clip)
        recon = model.decode(mu, return_validity=False)  # [1,3,2,64,128]

    assert mu.shape == (1, 16, 2, 4, 8)  # 64/16, 128/16
    assert recon.shape == clip.shape
    assert torch.isfinite(mu).all() and torch.isfinite(recon).all()

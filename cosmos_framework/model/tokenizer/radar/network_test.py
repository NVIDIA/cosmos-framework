# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

from __future__ import annotations

from typing import Any

import pytest
import torch


def _tiny_config() -> dict[str, Any]:
    config: dict[str, Any] = {
        "resolution": [32, 64],
        "in_channels": 6,
        "out_channels": 6,
        "z_dim": 16,
        "base_channels": 32,
        "patch_size": [2, 2],
        "window_size": [3, 3],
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
    return config


@pytest.mark.L0
@pytest.mark.CPU
def test_tiny_stack_round_trips_native_shape() -> None:
    pytest.importorskip("natten")
    from cosmos_framework.model.tokenizer.radar.network import RadarTransformerVAE

    torch.manual_seed(0)
    model = RadarTransformerVAE(**_tiny_config()).eval()
    video = torch.randn(1, 6, 2, 32, 64)
    with torch.no_grad():
        _, (mu, _) = model.encode(video)
        reconstruction = model.decode(mu, return_validity=False)
    assert mu.shape == (1, 16, 2, 2, 4)
    assert reconstruction.shape == video.shape
    assert torch.isfinite(mu).all()
    assert torch.isfinite(reconstruction).all()


@pytest.mark.L0
@pytest.mark.CPU
def test_single_frame_clip_keeps_its_time_axis() -> None:
    """A one-frame latent must decode to [B,C,T,H,W], not [B,C,H,W].

    The LiDAR image path squeezes the time axis at T=1, but every radar consumer
    (``network_to_radar_clip`` and so the public tokenizer ``decode``) requires
    five dimensions, so the squeeze turned a single-frame clip into a raise.
    """
    pytest.importorskip("natten")
    from cosmos_framework.model.tokenizer.radar.network import RadarTransformerVAE

    torch.manual_seed(0)
    model = RadarTransformerVAE(**_tiny_config()).eval()
    video = torch.randn(1, 6, 1, 32, 64)
    with torch.no_grad():
        _, (mu, _) = model.encode(video)
        reconstruction = model.decode(mu, return_validity=False)

    assert mu.shape == (1, 16, 1, 2, 4)
    assert reconstruction.shape == video.shape

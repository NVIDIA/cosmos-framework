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

from cosmos_framework.data.tokenizer.radar.grid import MASK, NUM_CHANNELS
from cosmos_framework.runtime.manifests.radar_tokenizer import (
    DEFAULT_INPUT_RESOLUTION,
    DEFAULT_LATENT_SPATIAL,
    DEFAULT_NETWORK_CONFIG,
    RadarTokenizerInterface,
    infer_radar_compression,
    scale_radar_spatial_compression,
)


class _StubTransformerVAE:
    def __init__(self, output: torch.Tensor) -> None:
        self.output = output
        self._input_T = 0
        self.z_dim = 128

    def decode(self, latent: torch.Tensor, return_validity: bool = False) -> torch.Tensor:
        del latent, return_validity
        return self.output


def _stub_tokenizer(mask_logits: list[float]) -> RadarTokenizerInterface:
    output = torch.ones((1, NUM_CHANNELS, 1, 1, len(mask_logits)))
    output[0, MASK, 0, 0] = torch.tensor(mask_logits)
    tokenizer = object.__new__(RadarTokenizerInterface)
    tokenizer.device = torch.device("cpu")
    tokenizer.dtype = torch.float32
    tokenizer.sample_posterior = False
    tokenizer.apply_validity_mask = True
    tokenizer.validity_threshold = 0.5
    tokenizer.streaming_chunk_frames = None
    tokenizer.streaming_context_frames = None
    tokenizer.model = _StubTransformerVAE(output)
    tokenizer.latent_mean = torch.zeros(1, 128, 1, 1, 1)
    tokenizer.latent_std = torch.ones(1, 128, 1, 1, 1)
    return tokenizer


@pytest.mark.L0
@pytest.mark.CPU
def test_decode_resolves_the_mask_channel_and_zeros_rejected_cells() -> None:
    tokenizer = _stub_tokenizer([2.0, -2.0])
    latent = torch.zeros((1, 128, 1, 1, 2))

    output = tokenizer.decode(latent)

    assert output.shape == (1, 6, 1, 1, 2)
    assert output[0, MASK, 0, 0].tolist() == [1.0, 0.0]
    assert output[0, 0, 0, 0].tolist() == pytest.approx([1.0, 0.0])


@pytest.mark.L0
@pytest.mark.CPU
def test_decode_without_a_cut_hands_out_probability_not_logits() -> None:
    tokenizer = _stub_tokenizer([2.0, -2.0])
    latent = torch.zeros((1, 128, 1, 1, 2))

    output = tokenizer.decode(latent, apply_mask=False)

    channel = output[0, MASK, 0, 0]
    torch.testing.assert_close(channel, torch.sigmoid(torch.tensor([2.0, -2.0])))


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_radar_encode_decode_shapes_random_weights() -> None:
    pytest.importorskip("natten")
    tokenizer = RadarTokenizerInterface(
        vae_path=None,
        load_checkpoint=False,
        device="cuda",
        apply_validity_mask=True,
    )
    num_frames = 2
    state = torch.zeros(
        (1, NUM_CHANNELS, num_frames, *DEFAULT_INPUT_RESOLUTION),
        device="cuda",
        dtype=torch.float32,
    )
    state[0, :MASK, :, 0, 0] = 0.25
    state[0, MASK, :, 0, 0] = 1.0

    latent = tokenizer.encode(state)
    recon, validity = tokenizer.decode(latent, return_validity=True)

    assert latent.shape == (1, 128, num_frames, *DEFAULT_LATENT_SPATIAL)
    assert recon.shape == (1, NUM_CHANNELS, num_frames, *DEFAULT_INPUT_RESOLUTION)
    assert validity is not None and validity.shape == (1, 1, num_frames, *DEFAULT_INPUT_RESOLUTION)
    assert torch.isfinite(latent).all()
    assert torch.isfinite(recon).all()
    assert tokenizer.spatial_compression == (16, 16)
    assert tokenizer.temporal_compression_factor == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_tiny_stack_round_trips_six_channels() -> None:
    pytest.importorskip("natten")
    from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import TransformerVAE

    config: dict[str, Any] = {
        "resolution": [64, 64],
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
    assert infer_radar_compression(config) == ((16, 16), 1)

    torch.manual_seed(0)
    model = TransformerVAE(**config).eval()
    clip = torch.randn(1, 6, 2, 64, 64)

    with torch.no_grad():
        _, (mu, _) = model.encode(clip)
        recon = model.decode(mu, return_validity=False)

    assert mu.shape == (1, 16, 2, 4, 4)
    assert recon.shape == clip.shape
    assert torch.isfinite(mu).all() and torch.isfinite(recon).all()


@pytest.mark.L0
@pytest.mark.CPU
def test_scaling_to_32x_adds_one_encoder_stage() -> None:
    scaled = scale_radar_spatial_compression(DEFAULT_NETWORK_CONFIG, 32)

    assert infer_radar_compression(scaled) == ((32, 32), 1)
    # The patch is untouched, so the extra factor comes from one more merge.
    assert scaled["patch_size"] == DEFAULT_NETWORK_CONFIG["patch_size"]
    assert len(scaled["depths"]) == len(DEFAULT_NETWORK_CONFIG["depths"]) + 1
    # Temporal lists describe merges, so they stay one entry shorter than depths.
    for key in ("temporal_downsample", "temporal_upsample"):
        assert len(scaled[key]) == len(scaled["depths"]) - 1
        assert not any(scaled[key])
    for key in ("depths", "dilation"):
        assert len(scaled[key]) == len(scaled["depths"])
        assert scaled[key][-1] == DEFAULT_NETWORK_CONFIG[key][-1]
    # The added stage is twice as wide, so it needs twice the heads to keep the head width.
    assert len(scaled["num_heads"]) == len(scaled["depths"])
    assert scaled["num_heads"][-1] == DEFAULT_NETWORK_CONFIG["num_heads"][-1] * 2


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("factor", [16, 32, 64, 128])
def test_scaling_never_widens_a_head_past_the_fused_kernel_limit(factor: int) -> None:
    """Stage width doubles per stage, so heads must too, or attention leaves its fast path."""
    scaled = scale_radar_spatial_compression(DEFAULT_NETWORK_CONFIG, factor)
    base_channels = int(DEFAULT_NETWORK_CONFIG["base_channels"])

    head_dims = [(base_channels << stage) // heads for stage, heads in enumerate(scaled["num_heads"])]
    assert max(head_dims) <= 128
    # The bottleneck runs at the last stage's width and is the most expensive block.
    assert head_dims[-1] == 128


@pytest.mark.L0
@pytest.mark.CPU
def test_scaling_leaves_the_default_factor_unchanged() -> None:
    assert scale_radar_spatial_compression(DEFAULT_NETWORK_CONFIG, 16) == dict(DEFAULT_NETWORK_CONFIG)


@pytest.mark.L0
@pytest.mark.CPU
def test_scaling_to_32x_quarters_the_latent_grid() -> None:
    latent_16 = [size // 16 for size in DEFAULT_INPUT_RESOLUTION]
    scaled = scale_radar_spatial_compression(DEFAULT_NETWORK_CONFIG, 32)
    spatial, _ = infer_radar_compression(scaled)

    latent_32 = [size // factor for size, factor in zip(DEFAULT_INPUT_RESOLUTION, spatial, strict=True)]
    assert latent_16 == [64, 64]
    assert latent_32 == [32, 32]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("factor", [0, 1, 3, 24, 48])
def test_scaling_rejects_factors_that_are_not_the_patch_times_a_power_of_two(factor: int) -> None:
    with pytest.raises(ValueError):
        scale_radar_spatial_compression(DEFAULT_NETWORK_CONFIG, factor)

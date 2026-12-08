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

import importlib
import sys

import pytest
import torch


@pytest.mark.L0
@pytest.mark.CPU
def test_streaming_encode_decode_matches_oneshot_for_short_clips() -> None:
    """Streaming and a 21-frame single chunk match one-shot when T <= max_t."""
    from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import TransformerVAE

    torch.manual_seed(0)
    model = TransformerVAE(
        resolution=[32, 64],
        in_channels=3,
        out_channels=3,
        z_dim=16,
        base_channels=32,
        patch_size=[2, 2],
        window_size=[3, 5],
        depths=[1, 1, 1],
        num_heads=[2, 2, 4],
        dilation=[1, 1, 1],
        temporal_downsample=[False, False],
        temporal_upsample=[False, False],
        mlp_ratio=2.0,
        mapping_depth=1,
        mask_as_input=False,
        formulation="VAE",
        bottleneck_3d=True,
        bottleneck_3d_max_t=32,
        bottleneck_3d_causal_time=True,
        bottleneck_3d_rope=True,
    ).eval()
    assert model.supports_temporal_kv_cache

    for total_t, chunk in ((9, 1), (9, 9), (18, 9), (21, 21)):
        x = torch.randn(1, 3, total_t, 32, 64)
        with torch.no_grad():
            sample_full, (mu_full, _) = model.encode(x)
            recon_full = model.decode(mu_full, return_validity=False)
            mu_stream = model.encode_streaming(x, chunk_frames=chunk, sample_posterior=False)
            recon_stream = model.decode_streaming(mu_stream, chunk_frames=chunk, return_validity=False)
        assert mu_stream.shape == mu_full.shape
        assert recon_stream.shape == recon_full.shape
        assert recon_full.shape[1] == 3
        torch.testing.assert_close(mu_stream, mu_full, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(recon_stream, recon_full, rtol=1e-4, atol=1e-4)
        del sample_full


@pytest.mark.L0
@pytest.mark.CPU
def test_streaming_cache_limit_keeps_only_prior_context_frames() -> None:
    from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import TransformerVAE

    key = torch.arange(12).reshape(1, 1, 12, 1)
    value = key + 100

    limited = TransformerVAE._limit_streaming_cache({"block": (key, value)}, 9, new_frames=1)

    assert limited is not None
    limited_key, limited_value = limited["block"]
    torch.testing.assert_close(limited_key.flatten(), torch.arange(4, 12))
    torch.testing.assert_close(limited_value.flatten(), torch.arange(104, 112))


@pytest.mark.L0
@pytest.mark.CPU
def test_transformer_vae_imports_without_natten_and_explains_at_use_site(monkeypatch) -> None:
    """Missing NATTEN must not make the module unimportable, and must say what to install.

    NATTEN is platform-gated in the cu128 install group while torch is not, so an aarch64 sync of
    that group has a working torch and no natten. Importing it at module scope made the whole
    tokenizer unimportable there; resolving it at the use site keeps construction and checkpoint
    loading working and reports the real problem when a forward pass needs the kernels.
    ``sys.modules[name] = None`` is the documented way to make ``import name`` raise.
    """
    monkeypatch.setitem(sys.modules, "natten", None)
    for mod in list(sys.modules):
        if mod.endswith("lidar_tokenizer.network.transformer_vae"):
            monkeypatch.delitem(sys.modules, mod)
    tv = importlib.import_module("cosmos_framework.model.tokenizer.lidar.network.transformer_vae")
    tv._natten_na2d.cache_clear()
    model = tv.TransformerVAE(
        resolution=(32, 64),
        in_channels=2,
        z_dim=4,
        base_channels=16,
        patch_size=(1, 4),
        window_size=(3, 9),
        depths=(1, 1),
        num_heads=(2, 2),
        dilation=(1, 1),
        temporal_downsample=(False,),
    )
    assert len(model.state_dict()) == 63
    with pytest.raises(ImportError, match="NATTEN"):
        model(torch.randn(1, 2, 2, 32, 64))
    tv._natten_na2d.cache_clear()

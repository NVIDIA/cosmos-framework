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

from cosmos_framework.trainer.pipelines.tokenizer.radar.executor import RadarTokenizerExecutor
from cosmos_framework.trainer.pipelines.tokenizer.radar.loss import RadarVAELoss
from cosmos_framework.trainer.pipelines.tokenizer.radar.pipeline import RadarTokenizerPipeline


class _StubNetwork(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, video: torch.Tensor) -> dict[str, object]:
        batch, _, frames, _, _ = video.shape
        latent = self.anchor.expand(batch, 1, frames, 1, 1)
        posterior = torch.zeros_like(latent)
        return {
            "reconstructions": video,
            "latent": latent,
            "posteriors": (posterior, posterior),
        }


def _stub_model() -> RadarTokenizerPipeline:
    model = RadarTokenizerPipeline.__new__(RadarTokenizerPipeline)
    torch.nn.Module.__init__(model)
    model.network = _StubNetwork()
    model.loss_fn = RadarVAELoss(kl_weight=0.0)
    model._autocast_dtype = None
    model.latent_stats_ema_momentum = 0.9
    model.register_buffer("latent_mean", torch.zeros(1, 1, 1, 1, 1), persistent=True)
    model.register_buffer("latent_std", torch.ones(1, 1, 1, 1, 1), persistent=True)
    model.register_buffer("_latent_stats_initialized", torch.tensor(False, dtype=torch.bool), persistent=True)
    return model


@pytest.mark.L0
@pytest.mark.CPU
def test_validation_does_not_update_training_latent_statistics() -> None:
    model = _stub_model()
    executor = RadarTokenizerExecutor(model)
    updates: list[torch.Tensor] = []
    executor._update_latent_stats_ema = lambda latent: updates.append(latent)
    model.train()
    video = torch.zeros(1, 6, 2, 1, 1)
    video[:, 5] = 1.0
    batch = {"video": video}

    executor.validation_step(batch, iteration=0)

    assert updates == []
    assert model.network.training

    executor.training_step(batch, iteration=1)
    assert len(updates) == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_the_training_step_passes_its_iteration_to_the_network() -> None:
    model = _stub_model()
    executor = RadarTokenizerExecutor(model)
    seen: list[int] = []
    model.network.start_compile_if_due = seen.append
    model.train()
    video = torch.zeros(1, 6, 2, 1, 1)
    video[:, 5] = 1.0
    executor.training_step({"video": video}, iteration=7)
    executor.training_step({"video": video}, iteration=8)
    assert seen == [7, 8]


def _radar_pipeline(network_config: dict[str, Any], freeze_encoder: bool = False) -> RadarTokenizerPipeline:
    from cosmos_framework.model.tokenizer.radar.network import RadarTransformerVAE

    model = RadarTokenizerPipeline.__new__(RadarTokenizerPipeline)
    torch.nn.Module.__init__(model)
    model._telemetry_weights = None
    model._telemetry_attention = None
    model.network = RadarTransformerVAE(**network_config, freeze_encoder=freeze_encoder)
    return model


_SMALL_NETWORK: dict[str, Any] = {
    "resolution": [64, 64],
    "in_channels": 6,
    "out_channels": 6,
    "z_dim": 8,
    "base_channels": 16,
    "patch_size": [2, 2],
    "window_size": [3, 3],
    "depths": [1, 1, 1, 1],
    "num_heads": [1, 1, 2, 2],
    "dilation": [1, 1, 1, 1],
    "temporal_downsample": [False, False, False],
    "temporal_upsample": [False, False, False],
    "mlp_ratio": 3.0,
    "mapping_depth": 1,
    "positional_embedding": "learnable_embedding",
    "formulation": "VAE",
    "bottleneck_3d": True,
    "bottleneck_3d_max_t": 4,
    "bottleneck_3d_causal_time": True,
    "bottleneck_3d_rope": True,
}


@pytest.mark.L0
@pytest.mark.CPU
def test_radar_pipeline_work_weights_each_layer_by_the_tokens_it_sees() -> None:
    model = _radar_pipeline(_SMALL_NETWORK)
    tokens, flops = model.telemetry_training_work({"video": torch.zeros(2, 6, 2, 64, 64)})
    assert tokens == 2 * 2 * 32 * 32  # B * T * (H / 2) * (W / 2), patch size read from the encoder
    weights, trainable = model._telemetry_weights  # type: ignore[misc]
    # matrix work plus the attention products (checked on its own in the attention reference test below)
    assert weights == trainable and flops > tokens * 6.0 * weights
    naive = sum(p.numel() for p in model.network.parameters())  # every parameter on every token
    assert 0 < weights < naive / 4  # deep layers see 4x..64x fewer tokens, the position tables are no matmul


@pytest.mark.L0
@pytest.mark.CPU
def test_radar_pipeline_forward_flops_match_a_layer_by_layer_count() -> None:
    """Independent reference: forward hooks on every Linear and Conv layer count 2 * weights * positions."""
    model = _radar_pipeline(_SMALL_NETWORK)
    counted = [0.0]

    def count_linear(module: torch.nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        rows = args[0].numel() // args[0].shape[-1]
        counted[0] += 2.0 * module.weight.numel() * rows  # type: ignore[union-attr]

    def count_conv(module: torch.nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        counted[0] += 2.0 * module.weight.numel() * (output.numel() // output.shape[1])  # type: ignore[union-attr]

    for module in model.network.modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_hook(count_linear)
        elif isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d)):
            module.register_forward_hook(count_conv)
    video = torch.randn(1, 6, 2, 64, 64)
    model.network.eval()
    with torch.no_grad():
        model.network(video)
    tokens, _ = model.telemetry_training_work({"video": video})
    assert model._telemetry_weights is not None
    estimate = 2.0 * tokens * model._telemetry_weights[0]
    assert estimate == pytest.approx(counted[0], rel=0.02)


@pytest.mark.L0
@pytest.mark.CPU
def test_radar_pipeline_attention_flops_match_a_counted_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """Independent reference: count the query-key pairs the attention kernels are actually called with.

    Every ``scaled_dot_product_attention`` call (joint 3D, global spatial, temporal) costs 4 * heads * head_dim per
    allowed pair, and so does every neighbourhood-attention call (``kernel`` keys per query); causal pairs are counted
    as the pairs the causal mask allows. The estimate must equal the counted forward products, and with a trainable
    network the backward adds twice that.
    """
    from cosmos_framework.model.tokenizer.lidar.network import transformer_vae

    model = _radar_pipeline(_SMALL_NETWORK)
    counted = [0.0]
    original_sdpa = transformer_vae.F.scaled_dot_product_attention

    def counting_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask=None, is_causal=False, **kwargs):  # type: ignore[no-untyped-def]
        *lead, length_q, head_dim = q.shape
        length_k = k.shape[-2]
        if attn_mask is not None:
            allowed = float(attn_mask.sum())  # per (batch, head) block of the mask
        elif is_causal:
            allowed = length_q * (length_q + 1) / 2
        else:
            allowed = float(length_q * length_k)
        batch_heads = 1
        for size in lead:
            batch_heads *= size
        counted[0] += 4.0 * head_dim * allowed * batch_heads
        return original_sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal, **kwargs)

    def counting_na2d(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kernel_size, **kwargs):  # type: ignore[no-untyped-def]
        batch, height, width, heads, head_dim = query.shape
        width -= 2 * (
            kernel_size[1] // 2
        )  # the circular azimuth padding is not model work: queries are the real columns
        counted[0] += 4.0 * head_dim * heads * batch * height * width * kernel_size[0] * kernel_size[1]
        return value.clone()  # shape-only stand-in: only the call's shapes are counted, so NATTEN is not needed

    monkeypatch.setattr(transformer_vae.F, "scaled_dot_product_attention", counting_sdpa)
    monkeypatch.setattr(transformer_vae, "_natten_na2d", lambda: counting_na2d)
    video = torch.randn(2, 6, 3, 64, 64)
    model.network.eval()
    with torch.no_grad():
        model.network(video)
    monkeypatch.undo()

    assert counted[0] > 0
    tokens, flops = model.telemetry_training_work({"video": video})
    assert model._telemetry_weights is not None
    forward_weights, trainable_weights = model._telemetry_weights
    attention = flops - tokens * (2.0 * forward_weights + 4.0 * trainable_weights)
    assert attention == pytest.approx(3.0 * counted[0], rel=0.01)  # forward + 2x backward, every layer trained

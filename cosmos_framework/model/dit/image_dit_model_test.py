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

"""CPU-only unit tests for image DiT utilities."""

from typing import Any

import huggingface_hub
import pytest
import torch

if not hasattr(huggingface_hub, "is_offline_mode"):
    huggingface_hub.is_offline_mode = lambda: False


from cosmos_framework.model.dit.facebook_dit import (
    FacebookDiTModel,
    FacebookDiTModelConfig,
    FacebookDiTSelfAttention,
    _rms_normalize_last_dim,
)
from cosmos_framework.model.dit.image_dit_model import DiTModel, DiTModelConfig


def _tiny_qwen3_config() -> Any:
    try:
        from cosmos_framework.model.reasoner.llm.qwen3.configuration_qwen3 import Qwen3Config
    except ImportError as error:
        pytest.skip(f"Qwen3 test dependencies are unavailable: {error}")

    return Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        layer_types=["full_attention", "full_attention"],
        use_sliding_window=False,
        sliding_window=None,
        attention_dropout=0.0,
        rope_theta=10000.0,
    )


def _tiny_deepseekv3_config() -> Any:
    try:
        from cosmos_framework.model.reasoner.llm.experimental.deepseekv3.configuration_deepseek_v3 import (
            DeepseekV3Config,
        )
    except ImportError as error:
        pytest.skip(f"DeepSeek-V3 test dependencies are unavailable: {error}")

    return DeepseekV3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        kv_lora_rank=8,
        q_lora_rank=None,
        qk_rope_head_dim=4,
        v_head_dim=8,
        qk_nope_head_dim=4,
        first_k_dense_replace=2,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        rope_interleave=True,
        attention_dropout=0.0,
        rope_theta=10000.0,
    )


def _tiny_gptoss_config() -> Any:
    try:
        from cosmos_framework.model.reasoner.llm.experimental.gptoss.configuration_gptoss import (
            GptOssConfig,
        )
    except ImportError as error:
        pytest.skip(f"GPT-OSS test dependencies are unavailable: {error}")

    return GptOssConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        layer_types=["full_attention", "full_attention"],
        use_sliding_window=False,
        sliding_window=None,
        attention_dropout=0.0,
        rope_theta=10000.0,
        attention_bias=True,
        use_qk_norm=True,
    )


def _tiny_gemma4_config() -> Any:
    try:
        from cosmos_framework.model.reasoner.llm.experimental.gemma4.configuration_gemma4 import (
            Gemma4TextConfig,
        )
    except ImportError as error:
        pytest.skip(f"Gemma4 test dependencies are unavailable: {error}")

    return Gemma4TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        layer_types=["full_attention", "full_attention"],
        use_sliding_window=False,
        sliding_window=None,
        attention_dropout=0.0,
        rope_theta=10000.0,
    )


def _tiny_network(model_key: str = "qwen3") -> DiTModel:
    torch.manual_seed(0)
    if model_key == "qwen3":
        model_config = _tiny_qwen3_config()
    elif model_key == "deepseekv3":
        model_config = _tiny_deepseekv3_config()
    elif model_key == "gptoss":
        model_config = _tiny_gptoss_config()
    elif model_key == "gemma4":
        model_config = _tiny_gemma4_config()
    else:
        raise ValueError(f"Unsupported test model_key={model_key}.")
    try:
        network = DiTModel(
            model_config=model_config,
            config=DiTModelConfig(
                backbone_key=model_key,
                latent_patch_size=2,
                latent_channel_size=4,
                max_latent_h=2,
                max_latent_w=2,
                timestep_scale=0.001,
                num_classes=10,
                null_class_id=10,
                rope_theta=10000.0,
            ),
        )
    except ImportError as error:
        pytest.skip(f"DiT network test dependencies are unavailable: {error}")
    network.init_weights()
    network.eval()
    return network


def _tiny_facebook_dit_network(use_qk_norm: bool = False) -> FacebookDiTModel:
    torch.manual_seed(0)
    network = FacebookDiTModel(
        config=FacebookDiTModelConfig(
            latent_patch_size=2,
            latent_channel_size=4,
            max_latent_h=2,
            max_latent_w=2,
            timestep_scale=0.001,
            hidden_size=32,
            depth=2,
            num_heads=4,
            mlp_ratio=2.0,
            frequency_embedding_size=16,
            num_classes=10,
            null_class_id=10,
            use_qk_norm=use_qk_norm,
        )
    )
    network.init_weights()
    network.eval()
    return network


@pytest.mark.L0
@pytest.mark.CPU
class TestDiTModel:
    def test_dit_model_defines_no_split_modules(self) -> None:
        assert DiTModel._no_split_modules == [
            "Qwen3DiTBlock",
            "DeepseekV3DiTBlock",
            "GptOssDiTBlock",
            "Gemma4DiTBlock",
            "FacebookDiTBlock",
        ]

    def test_forward_shape_with_class_conditioning(self) -> None:
        network = _tiny_network()
        noisy_latents = torch.randn(2, 4, 1, 4, 4)  # [B,C,T,H,W]
        timesteps = torch.tensor([1.0, 2.0])  # [B]
        class_ids = torch.tensor([3, 10], dtype=torch.long)  # [B]

        with torch.no_grad():
            pred = network(noisy_latents=noisy_latents, timesteps=timesteps, class_ids=class_ids)  # [B,C,T,H,W]

        assert pred.shape == noisy_latents.shape
        assert torch.equal(pred, torch.zeros_like(pred))

    def test_deepseekv3_forward_shape_with_class_conditioning(self) -> None:
        network = _tiny_network("deepseekv3")
        noisy_latents = torch.randn(2, 4, 1, 4, 4)  # [B,C,T,H,W]
        timesteps = torch.tensor([1.0, 2.0])  # [B]
        class_ids = torch.tensor([3, 10], dtype=torch.long)  # [B]

        with torch.no_grad():
            pred = network(noisy_latents=noisy_latents, timesteps=timesteps, class_ids=class_ids)  # [B,C,T,H,W]

        assert pred.shape == noisy_latents.shape
        assert torch.equal(pred, torch.zeros_like(pred))

    def test_gptoss_forward_shape_with_class_conditioning(self) -> None:
        network = _tiny_network("gptoss")
        noisy_latents = torch.randn(2, 4, 1, 4, 4)  # [B,C,T,H,W]
        timesteps = torch.tensor([1.0, 2.0])  # [B]
        class_ids = torch.tensor([3, 10], dtype=torch.long)  # [B]

        with torch.no_grad():
            pred = network(noisy_latents=noisy_latents, timesteps=timesteps, class_ids=class_ids)  # [B,C,T,H,W]

        assert pred.shape == noisy_latents.shape
        assert torch.equal(pred, torch.zeros_like(pred))

    def test_gemma4_forward_shape_with_class_conditioning(self) -> None:
        network = _tiny_network("gemma4")
        noisy_latents = torch.randn(2, 4, 1, 4, 4)  # [B,C,T,H,W]
        timesteps = torch.tensor([1.0, 2.0])  # [B]
        class_ids = torch.tensor([3, 10], dtype=torch.long)  # [B]

        with torch.no_grad():
            pred = network(noisy_latents=noisy_latents, timesteps=timesteps, class_ids=class_ids)  # [B,C,T,H,W]

        assert pred.shape == noisy_latents.shape
        assert torch.equal(pred, torch.zeros_like(pred))

    def test_2d_rope_shape(self) -> None:
        network = _tiny_network()

        cos, sin = network._build_2d_rope(2, 2, 2, torch.device("cpu"), torch.float32)

        assert cos.shape == (2, 4, 4)
        assert sin.shape == (2, 4, 4)
        assert torch.allclose(cos[0], cos[1])
        assert torch.allclose(sin[0], sin[1])

    def test_head_dim_must_support_2d_rope(self) -> None:
        config = _tiny_qwen3_config()
        config.head_dim = 6

        with pytest.raises(ValueError, match="divisible by 4"):
            DiTModel(model_config=config, config=DiTModelConfig())

    def test_init_weights_resets_meta_materialized_rmsnorm_weights(self) -> None:
        with torch.device("meta"):
            network = DiTModel(
                model_config=_tiny_qwen3_config(),
                config=DiTModelConfig(
                    latent_patch_size=2,
                    latent_channel_size=4,
                    max_latent_h=2,
                    max_latent_w=2,
                    timestep_scale=0.001,
                    num_classes=10,
                    null_class_id=10,
                ),
            )
        network.to_empty(device="cpu")
        network.init_weights()

        norm_weights = [module.weight for module in network.modules() if module.__class__.__name__ == "Qwen3RMSNorm"]
        assert norm_weights
        for weight in norm_weights:
            assert torch.isfinite(weight).all()
            assert torch.equal(weight, torch.ones_like(weight))
        assert torch.equal(network.llm2vae.weight, torch.zeros_like(network.llm2vae.weight))
        assert torch.equal(network.llm2vae.bias, torch.zeros_like(network.llm2vae.bias))
        for layer in network.layers:
            modulation = layer.adaLN_modulation[-1]
            assert torch.equal(modulation.weight, torch.zeros_like(modulation.weight))
            assert torch.equal(modulation.bias, torch.zeros_like(modulation.bias))


@pytest.mark.L0
@pytest.mark.CPU
class TestFacebookDiTModel:
    def test_facebook_dit_defines_no_split_modules(self) -> None:
        assert FacebookDiTModel._no_split_modules == ["FacebookDiTBlock"]

    def test_trainable_qk_norm_normalizes_last_dim(self) -> None:
        qk_states = torch.randn(2, 4, 5, 8) * 1000.0  # [B,A,N,D]

        normalized_states = _rms_normalize_last_dim(qk_states)  # [B,A,N,D]

        rms = normalized_states.float().pow(2).mean(dim=-1).sqrt()  # [B,A,N]
        expected_rms = torch.ones_like(rms)  # [B,A,N]
        assert normalized_states.dtype == qk_states.dtype
        assert torch.allclose(rms, expected_rms, atol=1e-5, rtol=1e-5)

    def test_init_weights_resets_meta_materialized_qk_norm_scales(self) -> None:
        with torch.device("meta"):
            network = FacebookDiTModel(
                config=FacebookDiTModelConfig(
                    latent_patch_size=2,
                    latent_channel_size=4,
                    max_latent_h=2,
                    max_latent_w=2,
                    hidden_size=32,
                    depth=2,
                    num_heads=4,
                    mlp_ratio=2.0,
                    frequency_embedding_size=16,
                    num_classes=10,
                    null_class_id=10,
                    use_qk_norm=True,
                )
            )
        network.to_empty(device="cpu")
        network.init_weights()

        for layer in network.layers:
            assert layer.attn.q_norm_scale is not None
            assert layer.attn.k_norm_scale is not None
            assert torch.equal(layer.attn.q_norm_scale, torch.ones_like(layer.attn.q_norm_scale))
            assert torch.equal(layer.attn.k_norm_scale, torch.ones_like(layer.attn.k_norm_scale))

    def test_trainable_qk_norm_attention_forward_is_finite_for_large_qk(self) -> None:
        torch.manual_seed(0)
        attention_with_qk_norm = FacebookDiTSelfAttention(hidden_size=32, num_heads=4, use_qk_norm=True)
        hidden_states = torch.randn(2, 5, 32) * 1000.0  # [B,N,H]

        with torch.no_grad():
            output = attention_with_qk_norm(hidden_states)  # [B,N,H]

        assert attention_with_qk_norm.q_norm_scale is not None
        assert attention_with_qk_norm.k_norm_scale is not None
        assert attention_with_qk_norm.q_norm_scale.requires_grad
        assert attention_with_qk_norm.k_norm_scale.requires_grad
        assert output.shape == hidden_states.shape
        assert torch.isfinite(output).all()

    def test_forward_shape_with_class_conditioning(self) -> None:
        network = _tiny_facebook_dit_network()
        noisy_latents = torch.randn(2, 4, 1, 4, 4)  # [B,C,T,H,W]
        timesteps = torch.tensor([1.0, 2.0])  # [B]
        class_ids = torch.tensor([3, 10], dtype=torch.long)  # [B]

        with torch.no_grad():
            pred = network(noisy_latents=noisy_latents, timesteps=timesteps, class_ids=class_ids)  # [B,C,T,H,W]

        assert pred.shape == noisy_latents.shape
        assert torch.equal(pred, torch.zeros_like(pred))

    def test_rejects_unexpected_latent_grid(self) -> None:
        network = _tiny_facebook_dit_network()
        noisy_latents = torch.randn(2, 4, 1, 6, 4)  # [B,C,T,H,W]
        timesteps = torch.tensor([1.0, 2.0])  # [B]
        class_ids = torch.tensor([3, 10], dtype=torch.long)  # [B]

        with pytest.raises(ValueError, match="fixed latent patch grid"):
            network(noisy_latents=noisy_latents, timesteps=timesteps, class_ids=class_ids)

    def test_init_weights_resets_meta_materialized_final_projection(self) -> None:
        with torch.device("meta"):
            network = FacebookDiTModel(
                config=FacebookDiTModelConfig(
                    latent_patch_size=2,
                    latent_channel_size=4,
                    max_latent_h=2,
                    max_latent_w=2,
                    hidden_size=32,
                    depth=2,
                    num_heads=4,
                    mlp_ratio=2.0,
                    frequency_embedding_size=16,
                    num_classes=10,
                    null_class_id=10,
                )
            )
        network.to_empty(device="cpu")
        network.init_weights()

        assert torch.isfinite(network.pos_embed).all()
        assert torch.equal(network.final_layer.linear.weight, torch.zeros_like(network.final_layer.linear.weight))
        assert torch.equal(network.final_layer.linear.bias, torch.zeros_like(network.final_layer.linear.bias))
        for layer in network.layers:
            modulation = layer.adaLN_modulation[-1]
            assert torch.equal(modulation.weight, torch.zeros_like(modulation.weight))
            assert torch.equal(modulation.bias, torch.zeros_like(modulation.bias))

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

"""Dense GPT-OSS-style model configuration."""

from typing import Any

from transformers.configuration_utils import PretrainedConfig

ALLOWED_LAYER_TYPES = ("full_attention", "sliding_attention")


def layer_type_validation(layer_types: list[str]) -> None:
    """Check that each entry in ``layer_types`` is supported."""
    if not all(layer_type in ALLOWED_LAYER_TYPES for layer_type in layer_types):
        raise ValueError(f"The `layer_types` entries must be in {ALLOWED_LAYER_TYPES}")


class GptOssConfig(PretrainedConfig):
    """Configuration for the local dense GPT-OSS-style causal LM.

    This keeps GPT-OSS dense block traits that are useful for ablations, while
    using a normal dense FFN.
    """

    model_type = "gpt_oss_dense"
    keys_to_ignore_at_inference = ["past_key_values"]  # noqa: RUF012

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 1024,
        intermediate_size: int = 3072,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 16,
        num_key_value_heads: int | None = 8,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 40960,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-5,
        use_cache: bool = True,
        tie_word_embeddings: bool = True,
        rope_theta: float = 1000000.0,
        rope_scaling: dict[str, Any] | None = None,
        attention_bias: bool = True,
        attention_dropout: float = 0.0,
        use_i4_attention: bool = False,
        i4_attention_backend: str | None = None,
        i4_attention_deterministic: bool = False,
        use_qk_norm: bool = False,
        use_sliding_window: bool = False,
        sliding_window: int | None = None,
        layer_types: list[str] | None = None,
        mlp_activation_alpha: float = 1.702,
        mlp_activation_limit: float = 7.0,
        bos_token_id: int | None = 151643,
        eos_token_id: int | list[int] | None = 151645,
        pad_token_id: int | None = None,
        **kwargs: Any,
    ) -> None:
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        if layer_types is None:
            layer_types = ["full_attention"] * num_hidden_layers
        layer_type_validation(layer_types)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.use_i4_attention = use_i4_attention
        self.i4_attention_backend = i4_attention_backend
        self.i4_attention_deterministic = i4_attention_deterministic
        self.use_qk_norm = use_qk_norm
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window if use_sliding_window else None
        self.layer_types = layer_types
        self.mlp_activation_alpha = mlp_activation_alpha
        self.mlp_activation_limit = mlp_activation_limit

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["GptOssConfig"]

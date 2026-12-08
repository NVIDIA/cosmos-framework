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

# This is adapted from src/transformers/models/deepseek_v3/configuration_deepseek_v3.py.
"""DeepSeek V3 model configuration"""

from typing import Any

from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_rope_utils import rope_config_validation
from transformers.utils import logging

logger = logging.get_logger(__name__)


class DeepseekV3Config(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`DeepseekV3Model`]. It is used to instantiate a
    DeepseekV3 model according to the specified arguments, defining the model architecture. Instantiating a
    configuration with the defaults will yield a similar configuration to that of DeepSeek-V3.

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 129280):
            Vocabulary size of the DeepSeek-V3 model. Defines the number of different tokens that can be represented
            by the `inputs_ids` passed when calling [`DeepseekV3Model`].
        hidden_size (`int`, *optional*, defaults to 7168):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 18432):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 61):
            Number of hidden layers in the Transformer encoder.
        num_attention_heads (`int`, *optional*, defaults to 128):
            Number of attention heads for each attention layer in the Transformer encoder.
        num_key_value_heads (`int`, *optional*, defaults to 128):
            Number of key_value heads for grouped query attention. If `num_key_value_heads=num_attention_heads`, the
            model will use Multi Head Attention (MHA).
        kv_lora_rank (`int`, *optional*, defaults to 512):
            Rank of the compressed KV latent representation (MLA).
        q_lora_rank (`int`, *optional*, defaults to 1536):
            Rank of the compressed query latent representation (MLA). Set to `None` to use a single-stage projection.
        qk_rope_head_dim (`int`, *optional*, defaults to 64):
            Dimension of the RoPE-encoded portion of each query/key head (MLA decoupled RoPE).
        v_head_dim (`int`, *optional*, defaults to 128):
            Dimension of each value head.
        qk_nope_head_dim (`int`, *optional*, defaults to 128):
            Dimension of the non-RoPE portion of each query/key head.
        first_k_dense_replace (`int`, *optional*):
            Number of leading Transformer layers that use a dense MLP. Defaults to all layers in this dense-only
            VFM adapter.
        hidden_act (`str`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 4096):
            The maximum sequence length that this model might ever be used with.
        initializer_range (`float`, *optional*, defaults to 0.006):
            The standard deviation of the truncated_normal_initializer for initializing all weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-06):
            The epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether or not the model should return the last key/values attentions (not used by all models). Only
            relevant if `config.is_decoder=True`.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether the model's input and output word embeddings should be tied.
        rope_theta (`float`, *optional*, defaults to 10000.0):
            The base period of the RoPE embeddings.
        rope_scaling (`Dict`, *optional*):
            Dictionary containing the scaling configuration for the RoPE embeddings. NOTE: if you apply new rope type
            and you expect the model to work on longer `max_position_embeddings`, we recommend you to update this value
            accordingly.
        rope_interleave (`bool`, *optional*, defaults to `True`):
            Whether to use interleaved RoPE weights (required for checkpoints trained with interleaved RoPE).
        pad_value_to_qk_head_dim_for_sdpa (`bool`, *optional*, defaults to `False`):
            Whether SDPA should zero-pad V from ``v_head_dim`` to ``qk_head_dim`` and slice the output back. This can
            avoid slow fallback kernels on attention backends that require matching QK/V head dimensions.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use a bias in the query, key, value and output projection layers during self-attention.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the attention probabilities.

    ```python
    >>> from transformers import DeepseekV3Model, DeepseekV3Config

    >>> # Initializing a Deepseek-V3 style configuration
    >>> configuration = DeepseekV3Config()

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "deepseek_v3"
    keys_to_ignore_at_inference = ["past_key_values"]  # noqa: RUF012

    base_model_tp_plan = {  # noqa: RUF012
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {  # noqa: RUF012
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size: int | None = 129280,
        hidden_size: int | None = 7168,
        intermediate_size: int | None = 18432,
        num_hidden_layers: int | None = 61,
        num_attention_heads: int | None = 128,
        num_key_value_heads: int | None = 128,
        kv_lora_rank: int | None = 512,
        q_lora_rank: int | None = 1536,
        qk_rope_head_dim: int | None = 64,
        v_head_dim: int | None = 128,
        qk_nope_head_dim: int | None = 128,
        first_k_dense_replace: int | None = None,
        hidden_act: str | None = "silu",
        max_position_embeddings: int | None = 4096,
        initializer_range: float | None = 0.006,
        rms_norm_eps: float | None = 1e-6,
        use_cache: bool | None = True,
        tie_word_embeddings: bool | None = False,
        rope_theta: float | None = 10000.0,
        rope_scaling: dict | None = None,
        rope_interleave: bool | None = True,
        pad_value_to_qk_head_dim_for_sdpa: bool | None = False,
        attention_bias: bool | None = False,
        attention_dropout: float | None = 0.0,
        use_i4_attention: bool = False,
        i4_attention_backend: str | None = None,
        i4_attention_deterministic: bool = False,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads

        # for backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads

        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.head_dim = qk_rope_head_dim  # used by RoPE utilities
        self.first_k_dense_replace = num_hidden_layers if first_k_dense_replace is None else first_k_dense_replace
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.rope_interleave = rope_interleave
        self.pad_value_to_qk_head_dim_for_sdpa = pad_value_to_qk_head_dim_for_sdpa
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.use_i4_attention = use_i4_attention
        self.i4_attention_backend = i4_attention_backend
        self.i4_attention_deterministic = i4_attention_deterministic

        # Validate the correctness of rotary position embeddings parameters.
        # BC: if there is a 'type' field, move it to 'rope_type'.
        if self.rope_scaling is not None and "type" in self.rope_scaling:
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]
        rope_config_validation(self)

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["DeepseekV3Config"]

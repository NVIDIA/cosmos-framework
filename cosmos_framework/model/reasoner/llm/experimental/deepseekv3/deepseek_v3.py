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

# This is adapted from src/transformers/models/deepseek_v3/modeling_deepseek_v3.py.
"""PyTorch DeepSeek V3 model."""

import math
from functools import wraps
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import logging

from cosmos_framework.model.reasoner.llm.experimental.deepseekv3.configuration_deepseek_v3 import (
    DeepseekV3Config,
)
from cosmos_framework.model.reasoner.llm.utils import create_causal_mask, i4_attention_forward

TransformersKwargs = Any

logger = logging.get_logger(__name__)


def can_return_tuple(func):  # noqa: ANN001, ANN202
    """
    Decorator to wrap model method, to call output.to_tuple() if return_dict=False passed as a kwarg or
    use_return_dict=False is set in the config.

    Note:
        output.to_tuple() convert output to tuple skipping all `None` values.
    """

    @wraps(func)
    def wrapper(self, *args, **kwargs):  # noqa: ANN001, ANN202
        return_dict = self.config.return_dict if hasattr(self, "config") else True
        return_dict_passed = kwargs.pop("return_dict", return_dict)
        if return_dict_passed is not None:
            return_dict = return_dict_passed
        output = func(self, *args, **kwargs)
        if not return_dict and not isinstance(output, tuple):
            output = output.to_tuple()
        return output

    return wrapper


class DeepseekV3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        """
        DeepseekV3RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def _compute_default_rope_parameters(
    config: DeepseekV3Config,
    device: torch.device | None = None,
    seq_len: int | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, float]:
    """Computes the default (non-scaled) inverse frequencies for RoPE."""
    base = config.rope_theta
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    attention_factor = 1.0
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, attention_factor


class DeepseekV3RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: DeepseekV3Config, device: torch.device | None = None) -> None:
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type", "default"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        # Use a local default implementation; delegate to ROPE_INIT_FUNCTIONS for scaled variants.
        if self.rope_type == "default":
            self.rope_init_fn = _compute_default_rope_parameters
        else:
            self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        self.device = device
        self._init_weights()

    def _init_weights(self) -> None:
        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, self.device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:  # position_ids: [B,N] -> ([B,N,head_dim], [B,N,head_dim])
        inv_freq_expanded = (
            self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        )  # [B,head_dim//2,1]
        position_ids_expanded = position_ids[:, None, :].float()  # [B,1,N]

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)  # [B,N,head_dim//2]
            emb = torch.cat((freqs, freqs), dim=-1)  # [B,N,head_dim]
            cos = emb.cos() * self.attention_scaling  # [B,N,head_dim]
            sin = emb.sin() * self.attention_scaling  # [B,N,head_dim]

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)  # [B,N,head_dim], [B,N,head_dim]


class DeepseekV3MLP(nn.Module):
    def __init__(self, config: DeepseekV3Config, intermediate_size: int | None = None) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B,N,hidden_size]
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))  # [B,N,hidden_size]
        return down_proj


def rotate_half(x: torch.Tensor) -> torch.Tensor:  # x: [...,head_dim]
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]  # [...,head_dim//2]
    x2 = x[..., x.shape[-1] // 2 :]  # [...,head_dim//2]
    return torch.cat((-x2, x1), dim=-1)  # [...,head_dim]


def apply_rotary_pos_emb(
    q: torch.Tensor,  # [B,num_heads,N,head_dim]
    k: torch.Tensor,  # [B,num_kv_heads,N,head_dim]
    cos: torch.Tensor,  # [B,N,head_dim]
    sin: torch.Tensor,  # [B,N,head_dim]
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:  # ([B,num_heads,N,head_dim], [B,num_kv_heads,N,head_dim])
    """Applies Rotary Position Embedding to the query and key tensors."""
    cos = cos.unsqueeze(unsqueeze_dim)  # [B,1,N,head_dim]
    sin = sin.unsqueeze(unsqueeze_dim)  # [B,1,N,head_dim]
    q_embed = (q * cos) + (rotate_half(q) * sin)  # [B,num_heads,N,head_dim]
    k_embed = (k * cos) + (rotate_half(k) * sin)  # [B,num_kv_heads,N,head_dim]
    return q_embed, k_embed


def apply_rotary_pos_emb_interleave(
    q: torch.Tensor,  # [B,num_heads,N,head_dim]
    k: torch.Tensor,  # [B,num_kv_heads,N,head_dim]
    cos: torch.Tensor,  # [B,N,head_dim]
    sin: torch.Tensor,  # [B,N,head_dim]
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:  # ([B,num_heads,N,head_dim], [B,num_kv_heads,N,head_dim])
    r"""
    Applies Rotary Position Embedding with interleaved weights to the query and key tensors.
    Used for checkpoints that stored interleaved RoPE frequencies.
    """
    cos = cos.unsqueeze(unsqueeze_dim)  # [B,1,N,head_dim]
    sin = sin.unsqueeze(unsqueeze_dim)  # [B,1,N,head_dim]

    b, h, s, d = q.shape
    q = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)

    b, h, s, d = k.shape
    k = k.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)

    q_embed = (q * cos) + (rotate_half(q) * sin)  # [B,num_heads,N,head_dim]
    k_embed = (k * cos) + (rotate_half(k) * sin)  # [B,num_kv_heads,N,head_dim]
    return q_embed, k_embed


def yarn_get_mscale(scale: float = 1, mscale: float = 1) -> float:
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def repeat_kv(
    hidden_states: torch.Tensor,
    n_rep: int,  # [B,num_kv_heads,N,head_dim]
) -> torch.Tensor:  # [B,num_heads,N,head_dim]
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states  # [B,num_kv_heads,N,head_dim]
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )  # [B,num_kv_heads,n_rep,N,head_dim]
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)  # [B,num_heads,N,head_dim]


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,  # [B,num_heads,N_q,head_dim]
    key: torch.Tensor,  # [B,num_kv_heads,N_kv,head_dim]
    value: torch.Tensor,  # [B,num_kv_heads,N_kv,v_head_dim]
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
) -> tuple[torch.Tensor, torch.Tensor]:  # ([B,N_q,num_heads,head_dim], [B,num_heads,N_q,N_kv])
    key_states = repeat_kv(key, module.num_key_value_groups)  # [B,num_heads,N_kv,head_dim]
    value_states = repeat_kv(value, module.num_key_value_groups)  # [B,num_heads,N_kv,v_head_dim]

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling  # [B,num_heads,N_q,N_kv]
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]  # [B,1,N_q,N_kv]
        attn_weights = attn_weights + causal_mask  # [B,num_heads,N_q,N_kv]

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query.dtype
    )  # [B,num_heads,N_q,N_kv]
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)  # [B,num_heads,N_q,N_kv]
    attn_output = torch.matmul(attn_weights, value_states)  # [B,num_heads,N_q,v_head_dim]
    attn_output = attn_output.transpose(1, 2).contiguous()  # [B,N_q,num_heads,v_head_dim]

    return attn_output, attn_weights


class DeepseekV3Attention(nn.Module):
    """Multi-head Latent Attention (MLA) from DeepSeek-V3."""

    def __init__(self, config: DeepseekV3Config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.num_heads = config.num_attention_heads

        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_head_dim

        self.is_causal = True
        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.qk_head_dim, bias=False)
        else:
            self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=config.attention_bias)
            self.q_a_layernorm = DeepseekV3RMSNorm(config.q_lora_rank)
            self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)

        # MLA: single compressed projection for both K and V
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = DeepseekV3RMSNorm(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )

        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )

        self.scaling = self.qk_head_dim**-0.5
        rope_scaling = config.rope_scaling or {}
        rope_type = rope_scaling.get("rope_type", "default")
        if rope_type != "default":
            mscale_all_dim = rope_scaling.get("mscale_all_dim", 0)
            scaling_factor = rope_scaling.get("factor", 1.0)
            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.scaling = self.scaling * mscale * mscale

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B,N,hidden_size]
        position_embeddings: tuple[torch.Tensor, torch.Tensor],  # ([B,N,qk_rope_head_dim], [B,N,qk_rope_head_dim])
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:  # ([B,N,hidden_size], optional attn_weights)
        batch_size, seq_length = hidden_states.shape[:2]

        # --- Query computation ---
        if self.q_lora_rank is None:
            q_states = self.q_proj(hidden_states)  # [B,N,num_heads*qk_head_dim]
        else:
            q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q_states = q_states.view(batch_size, seq_length, self.num_heads, self.qk_head_dim).transpose(
            1, 2
        )  # [B,num_heads,N,qk_head_dim]
        q_pass, q_rot = torch.split(
            q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )  # [B,num_heads,N,qk_nope_head_dim], [B,num_heads,N,qk_rope_head_dim]

        # --- Compressed KV computation (MLA) ---
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)  # [B,N,kv_lora_rank+qk_rope_head_dim]
        kv_a, k_rot = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )  # [B,N,kv_lora_rank], [B,N,qk_rope_head_dim]
        kv_a_norm = self.kv_a_layernorm(kv_a)  # [B,N,kv_lora_rank]

        # --- Apply RoPE to q_rot and k_rot ---
        cos, sin = position_embeddings
        k_rot_4d = k_rot.unsqueeze(1)  # [B,1,N,qk_rope_head_dim]
        if self.config.rope_interleave:
            q_rot, k_rot_rotated = apply_rotary_pos_emb_interleave(q_rot, k_rot_4d, cos, sin)
        else:
            q_rot, k_rot_rotated = apply_rotary_pos_emb(q_rot, k_rot_4d, cos, sin)
        # q_rot: [B,num_heads,N,qk_rope_head_dim], k_rot_rotated: [B,1,N,qk_rope_head_dim]

        # --- KV cache: store compressed representation ---
        # Pack [kv_a_norm, k_rot_rotated] for cache-efficient MLA.
        # Shape: [B,1,N,kv_lora_rank+qk_rope_head_dim] (1 "head" for compressed repr)
        kv_to_cache = torch.cat([kv_a_norm, k_rot_rotated.squeeze(1)], dim=-1).unsqueeze(
            1
        )  # [B,1,N,kv_lora_rank+qk_rope_head_dim]

        if past_key_values is not None:
            # Store compressed KV in key_cache; use a 0-last-dim dummy for value_cache
            dummy_value = kv_to_cache[..., :0]  # [B,1,N,0]
            kv_cached, _ = past_key_values.update(kv_to_cache, dummy_value, self.layer_idx)
            # kv_cached: [B,1,total_N,kv_lora_rank+qk_rope_head_dim]
            kv_cached_2d = kv_cached.squeeze(1)  # [B,total_N,kv_lora_rank+qk_rope_head_dim]
            kv_a_norm_full = kv_cached_2d[..., : self.kv_lora_rank]  # [B,total_N,kv_lora_rank]
            k_rot_full = kv_cached_2d[..., self.kv_lora_rank :].unsqueeze(1)  # [B,1,total_N,qk_rope_head_dim]
        else:
            kv_a_norm_full = kv_a_norm  # [B,N,kv_lora_rank]
            k_rot_full = k_rot_rotated  # [B,1,N,qk_rope_head_dim]

        # --- Expand compressed KV to full K and V ---
        total_seq_len = kv_a_norm_full.shape[1]
        kv_expanded = self.kv_b_proj(kv_a_norm_full)  # [B,total_N,num_heads*(qk_nope_head_dim+v_head_dim)]
        kv_expanded = kv_expanded.view(
            batch_size, total_seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        ).transpose(1, 2)  # [B,num_heads,total_N,qk_nope_head_dim+v_head_dim]
        k_nope, value_states = torch.split(
            kv_expanded, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )  # [B,num_heads,total_N,qk_nope_head_dim], [B,num_heads,total_N,v_head_dim]

        # Broadcast decoupled RoPE key across all heads
        k_rot_broadcast = k_rot_full.expand(-1, self.num_heads, -1, -1)  # [B,num_heads,total_N,qk_rope_head_dim]

        query_states = torch.cat([q_pass, q_rot], dim=-1)  # [B,num_heads,N,qk_head_dim]
        key_states = torch.cat([k_nope, k_rot_broadcast], dim=-1)  # [B,num_heads,total_N,qk_head_dim]

        value_pad_width = self.qk_head_dim - self.v_head_dim
        should_pad_value = value_pad_width > 0 and (
            self.config._attn_implementation == "flash_attention_2"
            or (self.config._attn_implementation == "sdpa" and self.config.pad_value_to_qk_head_dim_for_sdpa)
        )
        if should_pad_value:
            value_states = F.pad(value_states, [0, value_pad_width])  # [B,H,total_N,D]

        attention_interface: Callable = eager_attention_forward
        if getattr(self.config, "use_i4_attention", False):
            attention_interface = i4_attention_forward
        elif self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        # attn_output: [B,N,num_heads,qk_head_dim or v_head_dim]

        if should_pad_value:
            attn_output = attn_output[:, :, :, : self.v_head_dim]  # [B,N,H,Dv]

        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()  # [B,N,num_heads*v_head_dim]
        attn_output = self.o_proj(attn_output)  # [B,N,hidden_size]
        return attn_output, attn_weights


class DeepseekV3DecoderLayer(nn.Module):
    def __init__(self, config: DeepseekV3Config, layer_idx: int) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = DeepseekV3Attention(config=config, layer_idx=layer_idx)

        if layer_idx >= config.first_k_dense_replace:
            raise ValueError(
                "This VFM DeepSeek-V3 implementation is dense-only. "
                "Set first_k_dense_replace equal to num_hidden_layers."
            )
        self.mlp = DeepseekV3MLP(config)

        self.input_layernorm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B,N,hidden_size]
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, ...]:
        residual = hidden_states  # [B,N,hidden_size]
        hidden_states = self.input_layernorm(hidden_states)  # [B,N,hidden_size]

        # Self Attention
        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states  # [B,N,hidden_size]

        # Fully Connected
        residual = hidden_states  # [B,N,hidden_size]
        hidden_states = self.post_attention_layernorm(hidden_states)  # [B,N,hidden_size]
        hidden_states = self.mlp(hidden_states)  # [B,N,hidden_size]
        hidden_states = residual + hidden_states  # [B,N,hidden_size]

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)

        return outputs


class DeepseekV3PreTrainedModel(PreTrainedModel):
    config_class = DeepseekV3Config
    config: DeepseekV3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["DeepseekV3DecoderLayer"]  # noqa: RUF012
    _skip_keys_device_placement = ["past_key_values"]  # noqa: RUF012
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {  # noqa: RUF012
        "hidden_states": DeepseekV3DecoderLayer,
        "attentions": DeepseekV3Attention,
    }
    _keys_to_ignore_on_load_unexpected = [r"model\.layers\.61.*"]  # noqa: RUF012

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, DeepseekV3RMSNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, DeepseekV3RotaryEmbedding):
            module._init_weights()

    def init_weights(self) -> None:
        self.apply(self._init_weights)
        self.tie_weights()


class DeepseekV3Model(DeepseekV3PreTrainedModel):
    def __init__(self, config: DeepseekV3Config) -> None:
        super().__init__(config)
        if config.first_k_dense_replace != config.num_hidden_layers:
            raise ValueError(
                "This VFM DeepSeek-V3 implementation is dense-only. "
                f"Got first_k_dense_replace={config.first_k_dense_replace}, "
                f"num_hidden_layers={config.num_hidden_layers}."
            )
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [DeepseekV3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = DeepseekV3RotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPast:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)  # [B,N,hidden_size]

        if use_cache and past_key_values is None:
            try:
                past_key_values = DynamicCache(config=self.config)
            except TypeError:
                past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds  # [B,N,hidden_size]
        position_embeddings = self.rotary_emb(hidden_states, position_ids)  # ([B,N,head_dim], [B,N,head_dim])

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

            hidden_states = layer_outputs[0]  # [B,N,hidden_size]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)  # [B,N,hidden_size]

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(
                v
                for v in [
                    hidden_states,
                    past_key_values if use_cache else None,
                    all_hidden_states,
                    all_self_attns,
                ]
                if v is not None
            )

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class DeepseekV3ForCausalLM(DeepseekV3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]  # noqa: RUF012
    _tp_plan = {"lm_head": "colwise_rep"}  # noqa: RUF012
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}  # noqa: RUF012

    def __init__(self, config: DeepseekV3Config) -> None:
        super().__init__(config)
        self.model = DeepseekV3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self._tie_or_clone_weights(self.lm_head, self.model.embed_tokens)

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, DeepseekV3ForCausalLM

        >>> model = DeepseekV3ForCausalLM.from_pretrained("deepseek-ai/DeepSeek-V3")
        >>> tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V3")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state  # [B,N,hidden_size]
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])  # [B,N_keep,vocab_size]

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        if not return_dict:
            output = (logits, *outputs[1:])
            return (loss, *output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "DeepseekV3ForCausalLM",
    "DeepseekV3Model",
    "DeepseekV3PreTrainedModel",
    "DeepseekV3RMSNorm",
    "DeepseekV3RotaryEmbedding",
    "apply_rotary_pos_emb",
    "apply_rotary_pos_emb_interleave",
    "eager_attention_forward",
    "repeat_kv",
    "rotate_half",
]

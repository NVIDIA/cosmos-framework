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

"""Shared LLM attention and mask helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, Optional

import torch
from torch import nn
from transformers.cache_utils import Cache
from transformers.configuration_utils import PretrainedConfig


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:  # hidden_states: [B,num_kv_heads,N,D]
    """Repeat key/value heads to match the query head count."""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states  # [B,num_kv_heads,N,D]
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )  # [B,num_kv_heads,n_rep,N,D]
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)  # [B,num_heads,N,D]


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,  # [B,num_heads,N_q,D]
    key: torch.Tensor,  # [B,num_kv_heads,N_kv,D]
    value: torch.Tensor,  # [B,num_kv_heads,N_kv,D]
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:  # ([B,N_q,num_heads,D], [B,num_heads,N_q,N_kv])
    del kwargs
    key_states = repeat_kv(key, module.num_key_value_groups)  # [B,num_heads,N_kv,D]
    value_states = repeat_kv(value, module.num_key_value_groups)  # [B,num_heads,N_kv,D]

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling  # [B,num_heads,N_q,N_kv]
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]  # [B,1,N_q,N_kv]
        attn_weights = attn_weights + causal_mask  # [B,num_heads,N_q,N_kv]

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query.dtype
    )  # [B,num_heads,N_q,N_kv]
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)  # [B,num_heads,N_q,N_kv]
    attn_output = torch.matmul(attn_weights, value_states)  # [B,num_heads,N_q,D]
    attn_output = attn_output.transpose(1, 2).contiguous()  # [B,N_q,num_heads,D]

    return attn_output, attn_weights


def i4_attention_forward(
    module: nn.Module,
    query: torch.Tensor,  # [B,num_heads,N_q,D]
    key: torch.Tensor,  # [B,num_kv_heads,N_kv,D]
    value: torch.Tensor,  # [B,num_kv_heads,N_kv,D]
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:  # ([B,N_q,num_heads,D], None)
    """Attention adapter for the the internal repository attention frontend."""
    from cosmos_framework.model.attention.frontend import attention as i4_attention
    from cosmos_framework.model.attention.masks import CausalType

    del attention_mask, kwargs

    if dropout != 0.0:
        raise ValueError("i4_attention_forward does not support attention dropout.")

    if key.shape[1] != query.shape[1]:
        key = repeat_kv(key, module.num_key_value_groups)  # [B,num_heads,N_kv,D]
        value = repeat_kv(value, module.num_key_value_groups)  # [B,num_heads,N_kv,D]

    query = query.transpose(1, 2).contiguous()  # [B,N_q,num_heads,D]
    key = key.transpose(1, 2).contiguous()  # [B,N_kv,num_heads,D]
    value = value.transpose(1, 2).contiguous()  # [B,N_kv,num_heads,D]

    causal_type = CausalType.DontCare if query.shape[1] == key.shape[1] else CausalType.BottomRight
    attn_output = i4_attention(
        query,
        key,
        value,
        is_causal=module.is_causal,
        causal_type=causal_type,
        scale=scaling,
        backend=getattr(module.config, "i4_attention_backend", None),
        deterministic=getattr(module.config, "i4_attention_deterministic", False),
    )  # [B,N_q,num_heads,D]
    return attn_output, None


def causal_mask_function(batch_idx: int, head_idx: int, q_idx: int, kv_idx: int) -> bool:
    """Return a lower-diagonal causal mask decision."""
    return kv_idx <= q_idx


def sliding_window_overlay(sliding_window: int) -> Callable:
    """Return the non-causal sliding-window portion of a mask function."""

    def inner_mask(batch_idx: int, head_idx: int, q_idx: int, kv_idx: int) -> bool:
        return kv_idx > q_idx - sliding_window

    return inner_mask


def and_masks(*mask_functions: Callable) -> Callable:
    """Return a mask function that is the intersection of the given masks."""
    if not all(callable(arg) for arg in mask_functions):
        raise RuntimeError(f"All inputs should be callable mask_functions: {mask_functions}")

    def and_mask(batch_idx: int, head_idx: int, q_idx: torch.Tensor, kv_idx: torch.Tensor) -> torch.Tensor:
        result = q_idx.new_ones((), dtype=torch.bool)  # []
        for mask in mask_functions:
            result = result & mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device)  # []
        return result

    return and_mask


def sliding_window_causal_mask_function(sliding_window: int) -> Callable:
    """Return a sliding-window causal mask function."""
    return and_masks(sliding_window_overlay(sliding_window), causal_mask_function)


def padding_mask_function(padding_mask: torch.Tensor) -> Callable:  # padding_mask: [B,N_kv]
    """Return a mask function corresponding to a 2D padding mask."""

    def inner_mask(batch_idx: int, head_idx: int, q_idx: int, kv_idx: int) -> torch.Tensor:
        return padding_mask[batch_idx, kv_idx]  # []

    return inner_mask


def _vmap_for_bhqkv(mask_function: Callable, bh_indices: bool = True) -> Callable:
    """Vmap a mask function over q and kv dimensions, optionally batch/head dimensions."""
    dimensions = [(None, None, None, 0), (None, None, 0, None)]
    if bh_indices:
        dimensions.extend([(None, 0, None, None), (0, None, None, None)])

    for dims in dimensions:
        mask_function = torch.vmap(mask_function, in_dims=dims, out_dims=0)
    return mask_function


def prepare_padding_mask(
    attention_mask: Optional[torch.Tensor],  # [B,N]
    kv_length: int,
    kv_offset: int,
    _slice: bool = True,
) -> Optional[torch.Tensor]:  # returns [B,N_kv]
    """Prepare a 2D padding mask by padding and optionally slicing the kv range."""
    local_padding_mask = attention_mask  # [B,N]
    if attention_mask is not None:
        if (padding_length := kv_length + kv_offset - attention_mask.shape[-1]) > 0:
            local_padding_mask = torch.nn.functional.pad(attention_mask, (0, padding_length))  # [B,N+pad]
        if _slice:
            mask_indices = torch.arange(kv_length, device=local_padding_mask.device)  # [N_kv]
            mask_indices += kv_offset  # [N_kv]
            local_padding_mask = local_padding_mask[:, mask_indices]  # [B,N_kv]
    return local_padding_mask


def eager_mask(
    batch_size: int,
    cache_position: torch.Tensor,  # [N_q]
    kv_length: int,
    kv_offset: int = 0,
    mask_function: Callable = causal_mask_function,
    attention_mask: Optional[torch.Tensor] = None,  # [B,N]
    dtype: torch.dtype = torch.float32,
    **kwargs: Any,
) -> torch.Tensor:  # [B,1,N_q,N_kv]
    """Create a 4D additive causal mask for eager attention."""
    del kwargs
    padding_mask = prepare_padding_mask(attention_mask, kv_length, kv_offset)  # [B,N_kv]
    kv_arange = torch.arange(kv_length, device=cache_position.device)  # [N_kv]
    kv_arange += kv_offset  # [N_kv]

    causal_mask = _vmap_for_bhqkv(mask_function, bh_indices=False)(None, None, cache_position, kv_arange)  # [N_q,N_kv]
    causal_mask = causal_mask[None, None, :, :].expand(batch_size, -1, -1, -1)  # [B,1,N_q,N_kv]
    if padding_mask is not None:
        causal_mask = causal_mask * padding_mask[:, None, None, :]  # [B,1,N_q,N_kv]

    min_dtype = torch.finfo(dtype).min
    mask = torch.where(
        causal_mask, torch.tensor(0.0, device=causal_mask.device, dtype=dtype), min_dtype
    )  # [B,1,N_q,N_kv]
    return mask


class AttentionMaskInterface:
    """Container for attention mask creation backends."""

    _global_mapping: ClassVar[dict[str, Callable]] = {
        "eager": eager_mask,
    }

    def __getitem__(self, key: str) -> Callable:
        return self._global_mapping[key]


ALL_MASK_ATTENTION_FUNCTIONS: AttentionMaskInterface = AttentionMaskInterface()


def _preprocess_mask_arguments(
    config: PretrainedConfig,
    input_embeds: torch.Tensor,  # [B,N,D]
    attention_mask: Optional[torch.Tensor],
    cache_position: torch.Tensor,  # [N_q]
    past_key_values: Optional[Cache],
    position_ids: Optional[torch.Tensor],
    layer_idx: Optional[int],
) -> tuple[bool, Optional[torch.Tensor], None, int | None, int | None]:
    """Perform common preprocessing for causal-mask creation."""
    del position_ids
    if isinstance(attention_mask, torch.Tensor) and len(attention_mask.shape) == 4:
        return True, attention_mask, None, None, None

    if config._attn_implementation not in ALL_MASK_ATTENTION_FUNCTIONS._global_mapping:
        return True, None, None, None, None

    if attention_mask is not None and attention_mask.ndim == 2:
        attention_mask = attention_mask.to(device=cache_position.device, dtype=torch.bool)  # [B,N]

    if past_key_values is not None:
        kv_length, kv_offset = past_key_values.get_mask_sizes(cache_position, layer_idx)
    else:
        kv_length, kv_offset = input_embeds.shape[1], 0

    return False, attention_mask, None, kv_length, kv_offset


def create_causal_mask(
    config: PretrainedConfig,
    input_embeds: torch.Tensor,  # [B,N,D]
    attention_mask: Optional[torch.Tensor],
    cache_position: torch.Tensor,  # [N_q]
    past_key_values: Optional[Cache],
    position_ids: Optional[torch.Tensor] = None,
    **kwargs: Any,
) -> Optional[torch.Tensor]:  # [B,1,N_q,N_kv] or None
    """Create a standard causal mask based on the configured attention implementation."""
    del kwargs
    layer_idx = 0
    early_exit, attention_mask, _packed_sequence_mask, kv_length, kv_offset = _preprocess_mask_arguments(
        config, input_embeds, attention_mask, cache_position, past_key_values, position_ids, layer_idx
    )
    if early_exit:
        return attention_mask

    assert kv_length is not None
    assert kv_offset is not None
    batch_size, dtype = input_embeds.shape[0], input_embeds.dtype
    mask_factory_function = causal_mask_function
    mask_interface = ALL_MASK_ATTENTION_FUNCTIONS[config._attn_implementation]

    if attention_mask is not None:
        mask_factory_function = and_masks(mask_factory_function, padding_mask_function(attention_mask))

    causal_mask = mask_interface(
        batch_size=batch_size,
        cache_position=cache_position,
        kv_length=kv_length,
        kv_offset=kv_offset,
        mask_function=mask_factory_function,
        attention_mask=attention_mask,
        dtype=dtype,
        config=config,
    )  # [B,1,N_q,N_kv]
    return causal_mask


def create_sliding_window_causal_mask(
    config: PretrainedConfig,
    input_embeds: torch.Tensor,  # [B,N,D]
    attention_mask: Optional[torch.Tensor],
    cache_position: torch.Tensor,  # [N_q]
    past_key_values: Optional[Cache],
    position_ids: Optional[torch.Tensor] = None,
    **kwargs: Any,
) -> Optional[torch.Tensor]:  # [B,1,N_q,N_kv] or None
    """Create a sliding-window causal mask based on the configured attention implementation."""
    del kwargs
    layer_idx = 0
    early_exit, attention_mask, _packed_sequence_mask, kv_length, kv_offset = _preprocess_mask_arguments(
        config, input_embeds, attention_mask, cache_position, past_key_values, position_ids, layer_idx
    )
    if early_exit:
        return attention_mask

    sliding_window = getattr(config, "sliding_window", None)
    if sliding_window is None:
        raise ValueError("Could not find a `sliding_window` argument in the config, or it is not set")

    assert kv_length is not None
    assert kv_offset is not None
    batch_size, dtype = input_embeds.shape[0], input_embeds.dtype
    mask_factory_function = sliding_window_causal_mask_function(sliding_window)
    mask_interface = ALL_MASK_ATTENTION_FUNCTIONS[config._attn_implementation]

    if attention_mask is not None:
        mask_factory_function = and_masks(mask_factory_function, padding_mask_function(attention_mask))

    causal_mask = mask_interface(
        batch_size=batch_size,
        cache_position=cache_position,
        kv_length=kv_length,
        kv_offset=kv_offset,
        mask_function=mask_factory_function,
        attention_mask=attention_mask,
        dtype=dtype,
        config=config,
    )  # [B,1,N_q,N_kv]
    return causal_mask

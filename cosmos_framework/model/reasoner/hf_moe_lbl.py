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

"""Publish HF MoE router statistics outside compiled activation checkpointing."""

from types import MethodType
from typing import Any

import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from transformers.cache_utils import Cache
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
    Qwen3VLMoeTextDecoderLayer,
    Qwen3VLMoeTextSparseMoeBlock,
)

from cosmos_framework.model.common.load_balancing_stats import LBLMetadata


def _decoder_forward_with_lbl_metadata(
    self: Qwen3VLMoeTextDecoderLayer,
    hidden_states: torch.Tensor,  # [B,T,D]
    position_embeddings: tuple[torch.Tensor, torch.Tensor],  # 2x[B,T,head_dim]
    attention_mask: torch.Tensor | None = None,  # [B,1,T,T] or None
    position_ids: torch.Tensor | None = None,  # [B,T] or None
    past_key_values: Cache | None = None,
    cache_position: torch.Tensor | None = None,  # [T] or None
    **kwargs: Any,
) -> tuple[torch.Tensor, LBLMetadata]:  # [B,T,D], per-layer statistics
    """HF 4.57 decoder math with router statistics as explicit checkpoint outputs.

    The ordinary HF decoder discards the MoE's second return value. This version
    returns the reduced statistics alongside hidden states so AOTAutograd can
    retain their gradient connection without a module mutation inside the
    activation-checkpoint higher-order operator.

    This mirrors ``Qwen3VLMoeTextDecoderLayer.forward`` in
    ``transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe``. On every
    Transformers version upgrade, compare the upstream method with this one
    and manually port any signature or behavior changes while preserving the
    explicit metadata output.
    """
    residual = hidden_states  # [B,T,D]
    hidden_states = self.input_layernorm(hidden_states)  # [B,T,D]

    # Self Attention
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        cache_position=cache_position,
        **kwargs,
    )  # [B,T,D], None
    hidden_states = residual + hidden_states  # [B,T,D]

    # Fully Connected
    residual = hidden_states  # [B,T,D]
    hidden_states = self.post_attention_layernorm(hidden_states)  # [B,T,D]
    hidden_states, metadata = self.mlp(hidden_states)  # [B,T,D], statistics
    hidden_states = residual + hidden_states  # [B,T,D]
    return hidden_states, metadata


def prepare_hf_moe_lbl_decoders(model: nn.Module) -> None:
    """Prepare native MoE decoder outputs and declare their fullgraph compile policy.

    HFModel calls this after installing grouped experts, before any parallelization wraps
    the decoders. CheckpointWrapper forwards attribute reads to its decoder, so the generic
    compile pass can read ``_compile_fullgraph`` without knowing about MoE or its outputs.
    """
    for decoder in model.modules():
        if isinstance(decoder, Qwen3VLMoeTextDecoderLayer) and isinstance(decoder.mlp, Qwen3VLMoeTextSparseMoeBlock):
            decoder.forward = MethodType(_decoder_forward_with_lbl_metadata, decoder)
            decoder._compile_fullgraph = True


def add_hf_moe_lbl_adapter(module: nn.Module) -> nn.Module:
    """Restore HF's hidden-state-only interface after optional compilation.

    Installed AFTER compilation, the Python adapter publishes references to
    returned tensors without detaching them or running tensor operations. Only
    the inner callable is checkpointed, so backward recomputation cannot re-stash
    statistics after the loss collector has popped them. Replacing ``forward``
    adds no registered modules or parameters, preserving checkpoint/FSDP names.
    FSDP subsequently wraps this outer interface and keeps its hooks outside both
    the compiled callable and activation checkpointing.
    """
    # Compilation wraps the checkpoint wrapper (or the raw decoder when AC is disabled).
    decoder = getattr(module, "_orig_mod", module)
    if isinstance(decoder, CheckpointWrapper):
        decoder = decoder._checkpoint_wrapped_module
    if not isinstance(decoder, Qwen3VLMoeTextDecoderLayer) or not isinstance(decoder.mlp, Qwen3VLMoeTextSparseMoeBlock):
        return module

    forward = module.forward

    def adapted_forward(*args: Any, **kwargs: Any) -> torch.Tensor:  # returns [B,T,D]
        hidden_states, metadata = forward(*args, **kwargs)  # [B,T,D], statistics
        decoder.mlp.lbl_metadata = metadata
        return hidden_states  # [B,T,D]

    module.forward = adapted_forward
    return module

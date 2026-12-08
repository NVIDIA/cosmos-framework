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

"""Cluster-aggregated model-performance telemetry for tokenizer training."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from loguru import logger as logging
from torch.utils.hooks import RemovableHandle

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.data.tokenizer.visual.collate import (
    PACKED_TEXT_SEGMENT_LENGTHS_KEY,
    PACKED_TEXT_WORK_COUNTS_KEY,
)
from cosmos_framework.data.tokenizer.visual.task_types import get_task_family
from cosmos_framework.parallelism import context as distributed

try:
    import wandb

    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


# GB200 NVL72 publishes 360 sparse BF16 PFLOPS across 72 GPUs. Dense is
# one-half sparse, yielding 2.5 dense BF16 PFLOPS per GPU.
_GB200_DENSE_BF16_PEAK_TFLOPS = 2500.0
_H100_DENSE_BF16_PEAK_TFLOPS = 989.0
# Cosmos3 Table 8 reports MFU against a 2.25-PFLOPS/GPU GB200 reference.
# Tokenizer reference MFU keeps the tokenizer model-core FLOP numerator, so
# this only aligns the denominator and is not a claim of numerator parity.
_COSMOS3_TABLE8_GB200_REFERENCE_PEAK_TFLOPS = 2250.0
_UNIAE_COSMOS3_FORMULA_VERSION = 4.0
_PERFORMANCE_WINDOW_SCHEMA_VERSION = 2
PERFORMANCE_WINDOW_LOG_PREFIX = "TOKENIZER_PERFORMANCE_WINDOW"
_PACKED_SEQUENCE_PROFILE_SCHEMA = "tokenizer_packed_sequence_shapes_v2"
_MAX_PROFILE_TASK_LABEL_CHARS = 128
_MAX_INT32_SEQUENCE_LENGTH = 2_147_483_647
_TEXT_GRADIENT_CHECKPOINT_SCOPES = frozenset({"full_layer", "mlp_only"})
_SPARSE_TRANSFORMER_GRADIENT_CHECKPOINT_SCOPES = frozenset({"full_layer", "mlp_only"})


@dataclass(frozen=True)
class _TransformerFlopProfile:
    """Static FLOP coefficients for one sparse transformer stack."""

    input_flops_per_token: int
    output_flops_per_token: int
    block_flops_per_token: int
    attention_flops_per_pair: int
    input_training_multiplier: int
    output_training_multiplier: int
    block_training_multiplier: int
    block_useful_training_multiplier: int
    uncheckpointed_block_flops_per_token: int
    uncheckpointed_attention_flops_per_pair: int


@dataclass(frozen=True)
class _TextFlopProfile:
    """Static FLOP coefficients for the image-conditioned text decoder."""

    layer_flops_per_token: int
    attention_flops_per_pair: int
    image_projection_flops_per_token: int
    lm_head_flops_per_token: int
    layer_training_multiplier: int
    layer_useful_training_multiplier: int
    packed_attention_backend: str
    uncheckpointed_layer_flops_per_token: int
    uncheckpointed_attention_flops_per_pair: int


@dataclass(frozen=True)
class _Cosmos3TransformerFlopProfile:
    """OmniMoT-convention FLOP coefficients for one sparse transformer stack."""

    input_flops_per_token: int
    output_flops_per_token: int
    final_norm_flops_per_token: int
    block_flops_per_token: int
    attention_flops_per_pair: int
    edge_training_multiplier: int
    block_training_multiplier: int
    block_useful_training_multiplier: int
    uncheckpointed_block_flops_per_token: int
    uncheckpointed_attention_flops_per_pair: int


@dataclass(frozen=True)
class _Cosmos3TextFlopProfile:
    """OmniMoT-convention FLOP coefficients for the packed text path."""

    layer_flops_per_token: int
    attention_flops_per_pair: int
    final_norm_flops_per_token: int
    image_projection_flops_per_token: int
    image_input_norm_flops_per_token: int
    lm_head_flops_per_token: int
    layer_training_multiplier: int
    uncheckpointed_layer_flops_per_token: int
    uncheckpointed_attention_flops_per_pair: int


@dataclass
class _SparseCallStats:
    """Runtime work counts, including call-local checkpoint-scope provenance."""

    call_count: int = 0
    # input/output projections and final norms see only caller-visible patch rows
    token_count: int = 0
    # transformer blocks additionally see any per-segment internal register rows
    register_token_count: int = 0
    attention_pairs: int = 0
    mlp_only_token_count: int = 0
    mlp_only_register_token_count: int = 0
    mlp_only_attention_pairs: int = 0
    no_checkpoint_token_count: int = 0
    no_checkpoint_register_token_count: int = 0
    no_checkpoint_attention_pairs: int = 0


@dataclass
class _TextCallStats:
    """Runtime work counts for one text-decoder call."""

    compute_tokens: int
    attention_pairs: int
    image_tokens: int
    cosmos3_formula_compute_tokens: int = 0
    cosmos3_formula_attention_pairs: int = 0
    image_input_tokens: int | None = None
    lm_head_tokens: int = 0
    lm_head_forward_tokens: int | None = None

    def __post_init__(self) -> None:
        """Default physical projection rows to one forward per logical row."""
        if self.lm_head_forward_tokens is None:
            self.lm_head_forward_tokens = self.lm_head_tokens


@dataclass(frozen=True)
class _PackedSequenceRecordKey:
    """Identity of one task-specific physical packed transformer shape."""

    module_role: str
    task_type: str
    resolved_task_type: str
    q_seqlen: tuple[int, ...]


@dataclass
class _PackedSequenceRecordStats:
    """Frequency and iteration bounds for one packed transformer shape."""

    calls: int
    first_iteration: int
    last_iteration: int


def _linear_forward_flops_per_token(module: nn.Module | None) -> int:
    """Return GEMM and bias FLOPs performed by all linear layers for one token."""
    if module is None:
        return 0

    total = 0
    for child in module.modules():
        if not isinstance(child, nn.Linear):
            continue
        total += 2 * int(child.in_features) * int(child.out_features)
        if child.bias is not None:
            total += int(child.out_features)
    return total


def _unbiased_linear_forward_flops_per_token(module: nn.Module | None) -> int:
    """Return only the matrix-multiply FLOPs used by the OmniMoT convention."""
    if module is None:
        return 0
    return sum(
        2 * int(child.in_features) * int(child.out_features)
        for child in module.modules()
        if isinstance(child, nn.Linear)
    )


def _normalization_forward_flops_per_token(module: nn.Module, *, context: str) -> int:
    """Return the OmniMoT five-FLOP convention for one normalization module."""
    normalized_shape = getattr(module, "normalized_shape", None)
    if isinstance(normalized_shape, int):
        width = normalized_shape
    elif isinstance(normalized_shape, tuple | list | torch.Size):
        width = 1
        for dimension in normalized_shape:
            width *= int(dimension)
    else:
        scale = getattr(module, "weight", None)
        if not isinstance(scale, torch.Tensor):
            scale = getattr(module, "gamma", None)
        if not isinstance(scale, torch.Tensor):
            raise ValueError(f"Tokenizer Cosmos3 formula cannot determine normalization width for {context}.")
        width = int(scale.numel())
    if width <= 0:
        raise ValueError(f"Tokenizer Cosmos3 formula requires positive normalization width for {context}.")
    return 5 * width


def _attention_geometry(attention: nn.Module) -> tuple[int, int, int]:
    """Return validated query heads, key/value heads, and head dimension."""
    config = getattr(attention, "config", None)
    num_heads = getattr(attention, "num_heads", None)
    if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads <= 0:
        num_heads = getattr(config, "num_attention_heads", None)
    if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads <= 0:
        raise ValueError("Tokenizer Cosmos3 formula cannot determine a positive attention head count.")

    num_key_value_heads = getattr(attention, "num_key_value_heads", None)
    if not isinstance(num_key_value_heads, int) or isinstance(num_key_value_heads, bool) or num_key_value_heads <= 0:
        num_key_value_heads = getattr(config, "num_key_value_heads", num_heads)
    if not isinstance(num_key_value_heads, int) or isinstance(num_key_value_heads, bool) or num_key_value_heads <= 0:
        raise ValueError("Tokenizer Cosmos3 formula cannot determine a positive key/value head count.")

    head_dim = getattr(attention, "head_dim", None)
    if not isinstance(head_dim, int) or isinstance(head_dim, bool) or head_dim <= 0:
        hidden_size = getattr(attention, "channels", None)
        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool) or hidden_size <= 0:
            hidden_size = getattr(attention, "hidden_size", None)
        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool) or hidden_size <= 0:
            hidden_size = getattr(config, "hidden_size", None)
        if (
            not isinstance(hidden_size, int)
            or isinstance(hidden_size, bool)
            or hidden_size <= 0
            or hidden_size % num_heads != 0
        ):
            raise ValueError("Tokenizer Cosmos3 formula cannot determine a positive attention head dimension.")
        head_dim = hidden_size // num_heads
    return num_heads, num_key_value_heads, head_dim


def _cosmos3_attention_forward_flops_per_pair(blocks: Iterable[nn.Module]) -> int:
    """Return QK, five-op softmax, and AV FLOPs per formula attention pair."""
    total = 0
    for block in blocks:
        attention = getattr(block, "attn", None)
        if attention is None:
            attention = getattr(block, "self_attn", None)
        if attention is None or getattr(attention, "_type", "self") != "self":
            raise ValueError("Tokenizer Cosmos3 formula requires self-attention transformer blocks.")
        num_heads, _, head_dim = _attention_geometry(attention)
        total += 4 * num_heads * head_dim + 5 * num_heads
    return total


def _headwise_normalization_forward_flops_per_token(
    module: nn.Module,
    *,
    head_count: int,
    head_dim: int,
    context: str,
) -> int:
    """Count a shared-per-head or explicitly head-shaped Q/K normalization."""
    flops = _normalization_forward_flops_per_token(module, context=context)
    normalized_width = flops // 5
    if normalized_width == head_dim:
        return flops * head_count
    if normalized_width == head_count * head_dim:
        return flops
    raise ValueError(
        f"Tokenizer Cosmos3 formula cannot map {context} width {normalized_width} "
        f"to {head_count} heads of dimension {head_dim}."
    )


def _cosmos3_block_norm_flops_per_token(block: nn.Module) -> int:
    """Return actual layer and optional Q/K normalization FLOPs for one block."""
    first_norm = getattr(block, "norm1", None)
    second_norm = getattr(block, "norm2", None)
    if first_norm is None:
        first_norm = getattr(block, "input_layernorm", None)
    if second_norm is None:
        second_norm = getattr(block, "post_attention_layernorm", None)
    if first_norm is None or second_norm is None:
        raise ValueError(f"Tokenizer Cosmos3 formula requires two layer norms on {type(block).__name__}.")
    total = _normalization_forward_flops_per_token(first_norm, context=f"{type(block).__name__}.first_norm")
    total += _normalization_forward_flops_per_token(second_norm, context=f"{type(block).__name__}.second_norm")
    attention = getattr(block, "attn", None)
    if attention is None:
        attention = getattr(block, "self_attn", None)
    if attention is None:
        raise ValueError(f"Tokenizer Cosmos3 formula requires self-attention on {type(block).__name__}.")
    q_norm_name = "q_rms_norm" if getattr(attention, "q_rms_norm", None) is not None else "q_norm"
    k_norm_name = "k_rms_norm" if getattr(attention, "k_rms_norm", None) is not None else "k_norm"
    q_norm = getattr(attention, q_norm_name, None)
    k_norm = getattr(attention, k_norm_name, None)
    if (q_norm is None) != (k_norm is None):
        raise ValueError("Tokenizer Cosmos3 formula requires matching query and key normalization modules.")
    if q_norm is not None and k_norm is not None:
        num_heads, num_key_value_heads, head_dim = _attention_geometry(attention)
        total += _headwise_normalization_forward_flops_per_token(
            q_norm,
            head_count=num_heads,
            head_dim=head_dim,
            context=f"{type(attention).__name__}.{q_norm_name}",
        )
        total += _headwise_normalization_forward_flops_per_token(
            k_norm,
            head_count=num_key_value_heads,
            head_dim=head_dim,
            context=f"{type(attention).__name__}.{k_norm_name}",
        )
    return total


def _attention_forward_flops_per_pair(blocks: Iterable[nn.Module]) -> int:
    """Return QK, softmax, and AV FLOPs for one attention query/key pair."""
    total = 0
    for block in blocks:
        attention = getattr(block, "attn", None)
        if attention is None:
            attention = getattr(block, "self_attn", None)
        if attention is None:
            raise ValueError(f"Transformer block {type(block).__name__} has no supported attention module.")
        if getattr(attention, "_type", "self") != "self":
            raise ValueError("Tokenizer performance FLOPs currently support only self-attention blocks.")

        num_heads, _, head_dim = _attention_geometry(attention)
        # QK and AV each cost two FLOPs per head dimension; softmax is
        # conventionally approximated as three FLOPs per attention element.
        total += 4 * num_heads * head_dim + 3 * num_heads
    return total


def _training_multiplier(*, forward_only: bool, activation_checkpointing: bool) -> int:
    """Return the conventional forward/backward/recompute FLOP multiplier."""
    if forward_only:
        return 1
    return 4 if activation_checkpointing else 3


def _sparse_transformer_gradient_checkpoint_scope(
    module: nn.Module,
    *,
    allow_inactive_mlp_only: bool = False,
) -> str:
    """Return one scope after validating the stack and every block agree."""
    scope = getattr(module, "gradient_checkpoint_scope", "full_layer")
    if not isinstance(scope, str) or scope not in _SPARSE_TRANSFORMER_GRADIENT_CHECKPOINT_SCOPES:
        raise ValueError(f"Unsupported sparse-transformer gradient-checkpoint scope: {scope!r}.")
    if scope == "mlp_only" and not allow_inactive_mlp_only and not bool(getattr(module, "use_checkpoint", False)):
        raise ValueError("Sparse-transformer MLP-only checkpointing requires use_checkpoint=True.")
    for block_index, block in enumerate(getattr(module, "blocks", ())):
        block_scope = getattr(block, "gradient_checkpoint_scope", "full_layer")
        if not isinstance(block_scope, str) or block_scope not in _SPARSE_TRANSFORMER_GRADIENT_CHECKPOINT_SCOPES:
            raise ValueError(
                f"Unsupported sparse-transformer block {block_index} gradient-checkpoint scope: {block_scope!r}."
            )
        if block_scope != scope:
            raise ValueError(
                "Sparse-transformer stack and block gradient-checkpoint scopes disagree: "
                f"stack={scope!r}, block[{block_index}]={block_scope!r}."
            )
        if scope == "mlp_only" and not allow_inactive_mlp_only and not bool(getattr(block, "use_checkpoint", False)):
            raise ValueError(f"Sparse-transformer MLP-only block {block_index} requires use_checkpoint=True.")
    return scope


def _build_sparse_transformer_profile(
    module: nn.Module,
    *,
    forward_only: bool,
    input_requires_grad: bool = True,
) -> _TransformerFlopProfile:
    """Build static FLOP coefficients from a live sparse transformer module."""
    input_layer = getattr(module, "input_layer", None)
    output_layer = getattr(module, "out_layer", None)
    blocks = getattr(module, "blocks")
    if any(getattr(block, "multiscale", None) is not None for block in blocks):
        raise ValueError("Tokenizer performance FLOPs do not support token-changing multiscale blocks.")
    input_has_trainable_parameters = bool(
        input_layer is not None and any(parameter.requires_grad for parameter in input_layer.parameters())
    )
    input_training_multiplier = (
        1 if forward_only else 1 + int(input_has_trainable_parameters) + int(input_requires_grad)
    )
    output_training_multiplier = _training_multiplier(
        forward_only=forward_only,
        activation_checkpointing=False,
    )
    activation_checkpointing = bool(getattr(module, "use_checkpoint", False))
    _sparse_transformer_gradient_checkpoint_scope(module)
    block_flops = tuple(_linear_forward_flops_per_token(block) for block in blocks)
    attention_flops = tuple(_attention_forward_flops_per_pair([block]) for block in blocks)
    uncheckpointed_block_flops_per_token = 0
    uncheckpointed_attention_flops_per_pair = 0
    if not forward_only and activation_checkpointing:
        uncheckpointed_block_flops_per_token = sum(
            _linear_forward_flops_per_token(getattr(block, "attn")) for block in blocks
        )
        uncheckpointed_attention_flops_per_pair = sum(attention_flops)
    return _TransformerFlopProfile(
        input_flops_per_token=_linear_forward_flops_per_token(input_layer),
        output_flops_per_token=_linear_forward_flops_per_token(output_layer),
        block_flops_per_token=sum(block_flops),
        attention_flops_per_pair=sum(attention_flops),
        input_training_multiplier=input_training_multiplier,
        output_training_multiplier=output_training_multiplier,
        block_training_multiplier=_training_multiplier(
            forward_only=forward_only,
            activation_checkpointing=activation_checkpointing,
        ),
        block_useful_training_multiplier=_training_multiplier(
            forward_only=forward_only,
            activation_checkpointing=False,
        ),
        uncheckpointed_block_flops_per_token=uncheckpointed_block_flops_per_token,
        uncheckpointed_attention_flops_per_pair=uncheckpointed_attention_flops_per_pair,
    )


def _build_cosmos3_sparse_transformer_profile(
    module: nn.Module,
    *,
    forward_only: bool,
) -> _Cosmos3TransformerFlopProfile:
    """Build one fail-closed sparse-stack profile using OmniMoT conventions."""
    blocks = getattr(module, "blocks")
    if len(blocks) <= 0:
        raise ValueError("Tokenizer Cosmos3 formula requires at least one sparse transformer block.")
    if any(getattr(block, "multiscale", None) is not None for block in blocks):
        raise ValueError("Tokenizer Cosmos3 formula does not support token-changing multiscale blocks.")
    final_norm = getattr(module, "post_layernorm", None)
    if final_norm is None:
        final_norm = getattr(module, "out_norm", None)
    if final_norm is None:
        raise ValueError(f"Tokenizer Cosmos3 formula requires a final norm on {type(module).__name__}.")
    activation_checkpointing = bool(getattr(module, "use_checkpoint", False))
    _sparse_transformer_gradient_checkpoint_scope(module)
    block_flops_by_layer = tuple(
        _unbiased_linear_forward_flops_per_token(block) + _cosmos3_block_norm_flops_per_token(block) for block in blocks
    )
    uncheckpointed_block_flops_per_token = 0
    uncheckpointed_attention_flops_per_pair = 0
    if not forward_only and activation_checkpointing:
        checkpointed_mlp_flops_per_token = sum(
            _unbiased_linear_forward_flops_per_token(getattr(block, "mlp"))
            + _normalization_forward_flops_per_token(
                getattr(block, "norm2"),
                context=f"{type(block).__name__}.second_norm",
            )
            for block in blocks
        )
        uncheckpointed_block_flops_per_token = sum(block_flops_by_layer) - checkpointed_mlp_flops_per_token
        uncheckpointed_attention_flops_per_pair = _cosmos3_attention_forward_flops_per_pair(blocks)
    return _Cosmos3TransformerFlopProfile(
        input_flops_per_token=_unbiased_linear_forward_flops_per_token(getattr(module, "input_layer", None)),
        output_flops_per_token=_unbiased_linear_forward_flops_per_token(getattr(module, "out_layer", None)),
        final_norm_flops_per_token=_normalization_forward_flops_per_token(
            final_norm,
            context=f"{type(module).__name__}.final_norm",
        ),
        block_flops_per_token=sum(block_flops_by_layer),
        attention_flops_per_pair=_cosmos3_attention_forward_flops_per_pair(blocks),
        edge_training_multiplier=1 if forward_only else 3,
        block_training_multiplier=_training_multiplier(
            forward_only=forward_only,
            activation_checkpointing=activation_checkpointing,
        ),
        block_useful_training_multiplier=_training_multiplier(
            forward_only=forward_only,
            activation_checkpointing=False,
        ),
        uncheckpointed_block_flops_per_token=uncheckpointed_block_flops_per_token,
        uncheckpointed_attention_flops_per_pair=uncheckpointed_attention_flops_per_pair,
    )


def _build_text_profile(wrapper: nn.Module) -> _TextFlopProfile:
    """Build static FLOP coefficients from a live text-decoder wrapper."""
    text_decoder = getattr(wrapper, "text_decoder")
    decoder_layers = text_decoder.model.layers
    if len(decoder_layers) <= 0:
        raise ValueError("Tokenizer text performance telemetry requires at least one decoder layer.")
    manual_gradient_checkpointing = bool(getattr(wrapper, "_manual_gradient_checkpointing_enabled", False))
    uses_checkpointing = bool(
        manual_gradient_checkpointing or getattr(text_decoder, "is_gradient_checkpointing", False)
    )
    layer_flops = tuple(_linear_forward_flops_per_token(layer) for layer in decoder_layers)
    attention_flops = tuple(_attention_forward_flops_per_pair([layer]) for layer in decoder_layers)
    checkpoint_scope = str(getattr(wrapper, "gradient_checkpoint_scope", "full_layer"))
    if checkpoint_scope not in _TEXT_GRADIENT_CHECKPOINT_SCOPES:
        raise ValueError(f"Unsupported text gradient-checkpoint scope: {checkpoint_scope!r}.")
    uncheckpointed_layer_flops_per_token = 0
    uncheckpointed_attention_flops_per_pair = 0
    if checkpoint_scope == "mlp_only":
        uncheckpointed_layer_flops_per_token = sum(
            _linear_forward_flops_per_token(getattr(layer, "self_attn")) for layer in decoder_layers
        )
        uncheckpointed_attention_flops_per_pair = sum(attention_flops)
    image_projection = getattr(wrapper, "spatial_merger", None)
    if image_projection is None:
        image_projection = getattr(wrapper, "image_proj", None)
    lm_head = getattr(text_decoder, "lm_head")
    return _TextFlopProfile(
        layer_flops_per_token=sum(layer_flops),
        attention_flops_per_pair=sum(attention_flops),
        image_projection_flops_per_token=_linear_forward_flops_per_token(image_projection),
        lm_head_flops_per_token=_linear_forward_flops_per_token(lm_head),
        layer_training_multiplier=_training_multiplier(
            forward_only=False,
            activation_checkpointing=uses_checkpointing,
        ),
        layer_useful_training_multiplier=_training_multiplier(
            forward_only=False,
            activation_checkpointing=False,
        ),
        packed_attention_backend=str(getattr(wrapper, "packed_attention_backend", "sdpa")),
        uncheckpointed_layer_flops_per_token=uncheckpointed_layer_flops_per_token,
        uncheckpointed_attention_flops_per_pair=uncheckpointed_attention_flops_per_pair,
    )


def _build_cosmos3_text_profile(wrapper: nn.Module) -> _Cosmos3TextFlopProfile:
    """Build the packed text profile used only by the versioned formula metric."""
    text_decoder = getattr(wrapper, "text_decoder")
    decoder_layers = text_decoder.model.layers
    if len(decoder_layers) <= 0:
        raise ValueError("Tokenizer Cosmos3 formula requires at least one text decoder layer.")
    final_norm = getattr(text_decoder.model, "norm", None)
    if final_norm is None:
        raise ValueError("Tokenizer Cosmos3 formula requires the text decoder final norm.")
    uses_checkpointing = bool(
        getattr(wrapper, "_manual_gradient_checkpointing_enabled", False)
        or getattr(text_decoder, "is_gradient_checkpointing", False)
    )
    checkpoint_scope = str(getattr(wrapper, "gradient_checkpoint_scope", "full_layer"))
    if checkpoint_scope not in _TEXT_GRADIENT_CHECKPOINT_SCOPES:
        raise ValueError(f"Unsupported text gradient-checkpoint scope: {checkpoint_scope!r}.")
    uncheckpointed_layer_flops_per_token = 0
    uncheckpointed_attention_flops_per_pair = 0
    if checkpoint_scope == "mlp_only":
        uncheckpointed_layer_flops_per_token = sum(
            _unbiased_linear_forward_flops_per_token(getattr(layer, "self_attn"))
            + _normalization_forward_flops_per_token(
                getattr(layer, "input_layernorm"),
                context=f"{type(layer).__name__}.input_layernorm",
            )
            for layer in decoder_layers
        )
        uncheckpointed_attention_flops_per_pair = _cosmos3_attention_forward_flops_per_pair(decoder_layers)
    image_projection = getattr(wrapper, "spatial_merger", None)
    if image_projection is None:
        image_projection = getattr(wrapper, "image_proj", None)
    image_input_norm_flops = 0
    if image_projection is not None and getattr(image_projection, "norm", None) is not None:
        image_input_norm_flops = _normalization_forward_flops_per_token(
            image_projection.norm,
            context=f"{type(image_projection).__name__}.norm",
        )
    return _Cosmos3TextFlopProfile(
        layer_flops_per_token=sum(
            _unbiased_linear_forward_flops_per_token(layer) + _cosmos3_block_norm_flops_per_token(layer)
            for layer in decoder_layers
        ),
        attention_flops_per_pair=_cosmos3_attention_forward_flops_per_pair(decoder_layers),
        final_norm_flops_per_token=_normalization_forward_flops_per_token(
            final_norm,
            context=f"{type(text_decoder.model).__name__}.final_norm",
        ),
        image_projection_flops_per_token=_unbiased_linear_forward_flops_per_token(image_projection),
        image_input_norm_flops_per_token=image_input_norm_flops,
        lm_head_flops_per_token=_unbiased_linear_forward_flops_per_token(getattr(text_decoder, "lm_head")),
        layer_training_multiplier=_training_multiplier(
            forward_only=False,
            activation_checkpointing=uses_checkpointing,
        ),
        uncheckpointed_layer_flops_per_token=uncheckpointed_layer_flops_per_token,
        uncheckpointed_attention_flops_per_pair=uncheckpointed_attention_flops_per_pair,
    )


def _packed_text_work(
    work_counts: dict[str, Any],
    *,
    packed_attention_backend: str,
) -> tuple[int, int]:
    """Return decoder token count and causal pairs from compact host metadata."""
    if packed_attention_backend not in {"natten", "sdpa"}:
        raise ValueError(f"Unsupported packed attention backend: {packed_attention_backend!r}.")
    compute_tokens = work_counts.get(f"{packed_attention_backend}_compute_tokens")
    attention_pairs = work_counts.get(f"{packed_attention_backend}_attention_pairs")
    if (
        isinstance(compute_tokens, bool)
        or not isinstance(compute_tokens, int)
        or compute_tokens < 0
        or isinstance(attention_pairs, bool)
        or not isinstance(attention_pairs, int)
        or attention_pairs < 0
    ):
        raise ValueError(f"Invalid packed text work counts for {packed_attention_backend}: {work_counts!r}.")
    return compute_tokens, attention_pairs


def _cosmos3_packed_text_formula_work(data_batch: dict[str, Any]) -> tuple[int, int]:
    """Return real packed tokens and full-square causal pairs per segment."""
    segment_lengths_by_row = data_batch.get(PACKED_TEXT_SEGMENT_LENGTHS_KEY)
    if not isinstance(segment_lengths_by_row, list):
        raise KeyError("Tokenizer Cosmos3 formula requires host-authored packed text segment lengths.")
    compute_tokens = 0
    attention_pairs = 0
    for segment_lengths in segment_lengths_by_row:
        if not isinstance(segment_lengths, list):
            raise TypeError("Packed text segment lengths must be a list of per-row lists.")
        for length in segment_lengths:
            if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
                raise ValueError(f"Packed text segment lengths must be positive integers, got {length!r}.")
            compute_tokens += length
            attention_pairs += length * length
    return compute_tokens, attention_pairs


def _text_call_stats_from_telemetry_data(
    data_batch: dict[str, Any],
    *,
    packed_attention_backend: str,
) -> _TextCallStats | None:
    """Build one physical text call's stats from compact host metadata."""
    work_counts = data_batch.get(PACKED_TEXT_WORK_COUNTS_KEY)
    if work_counts is None:
        return None
    if not isinstance(work_counts, dict):
        raise TypeError("Packed text work metadata must be a dictionary.")
    compute_tokens, attention_pairs = _packed_text_work(
        work_counts,
        packed_attention_backend=packed_attention_backend,
    )
    formula_compute_tokens, formula_attention_pairs = _cosmos3_packed_text_formula_work(data_batch)
    if packed_attention_backend == "natten" and formula_compute_tokens != compute_tokens:
        raise ValueError(
            "Packed text segment lengths disagree with NATTEN compute-token metadata: "
            f"{formula_compute_tokens} != {compute_tokens}."
        )
    image_patch_indices = data_batch.get("image_patch_indices")  # [N]
    if not isinstance(image_patch_indices, torch.Tensor):
        raise TypeError("Packed text performance telemetry requires tensor image patch indices.")
    image_token_count = int(image_patch_indices.numel())

    return _TextCallStats(
        compute_tokens=compute_tokens,
        attention_pairs=attention_pairs,
        image_tokens=image_token_count,
        cosmos3_formula_compute_tokens=formula_compute_tokens,
        cosmos3_formula_attention_pairs=formula_attention_pairs,
    )


class PackedSequenceProfileCallback(Callback):
    """Write bounded per-rank packed vision sequence shapes for kernel tuning.

    This callback is intentionally absent from production configs. When
    explicitly injected, top-level encoder and decoder pre-hooks observe the
    physical sparse layouts after temporal packing and before their
    layout-preserving input projections. Qualifying eager varlen stacks reuse
    those exact ordered lengths in every attention block. No sample keys,
    coordinates, prompts, paths, or media are serialized.
    """

    def __init__(
        self,
        capture_start_iteration: int,
        capture_end_iteration: int,
        target_ranks: list[int] | None = None,
        max_unique_records: int = 512,
        max_sequences_per_call: int = 512,
    ) -> None:
        super().__init__()
        if (
            isinstance(capture_start_iteration, bool)
            or not isinstance(capture_start_iteration, int)
            or capture_start_iteration < 0
        ):
            raise ValueError(
                f"capture_start_iteration must be a non-negative integer, got {capture_start_iteration!r}."
            )
        if (
            isinstance(capture_end_iteration, bool)
            or not isinstance(capture_end_iteration, int)
            or capture_end_iteration <= capture_start_iteration
        ):
            raise ValueError(
                "capture_end_iteration must be an integer greater than capture_start_iteration, "
                f"got {capture_end_iteration!r}."
            )
        if isinstance(max_unique_records, bool) or not isinstance(max_unique_records, int) or max_unique_records <= 0:
            raise ValueError(f"max_unique_records must be a positive integer, got {max_unique_records!r}.")
        if (
            isinstance(max_sequences_per_call, bool)
            or not isinstance(max_sequences_per_call, int)
            or max_sequences_per_call <= 0
        ):
            raise ValueError(f"max_sequences_per_call must be a positive integer, got {max_sequences_per_call!r}.")
        if target_ranks is not None:
            if any(isinstance(rank, bool) or not isinstance(rank, int) or rank < 0 for rank in target_ranks):
                raise ValueError(f"target_ranks must contain only non-negative integers, got {target_ranks!r}.")
            if len(set(target_ranks)) != len(target_ranks):
                raise ValueError(f"target_ranks must not contain duplicates, got {target_ranks!r}.")

        self.capture_start_iteration: int = capture_start_iteration
        self.capture_end_iteration: int = capture_end_iteration
        self.target_ranks: tuple[int, ...] | None = None if target_ranks is None else tuple(sorted(target_ranks))
        self.max_unique_records: int = max_unique_records
        self.max_sequences_per_call: int = max_sequences_per_call

        self._rank: int = 0
        self._world_size: int = 1
        self._rank_state_initialized: bool = False
        self._targeted_rank: bool = False
        self._profiled_network_id: int | None = None
        self._hook_handles: list[RemovableHandle] = []
        self._module_roles: dict[int, str] = {}
        self._module_metadata: dict[str, dict[str, Any]] = {}
        self._records: dict[_PackedSequenceRecordKey, _PackedSequenceRecordStats] = {}
        self._capture_active: bool = False
        self._current_iteration: int | None = None
        self._current_task_type: str | None = None
        self._current_resolved_task_type: str | None = None
        self._observed_events: int = 0
        self._dropped_unique_events: int = 0
        self._oversize_events: int = 0
        self._last_completed_iteration: int = 0
        self._output_written: bool = False

    @staticmethod
    def _normalize_task_label(value: Any, *, default: str) -> str:
        """Normalize one controlled task label without retaining batch contents."""
        if isinstance(value, list | tuple):
            if not value:
                value = default
            elif any(not isinstance(item, str) for item in value) or len(set(value)) != 1:
                raise ValueError(f"Packed sequence profile batch mixes task labels: {value!r}.")
            else:
                value = value[0]
        if value is None:
            value = default
        label = str(value)
        get_task_family(label)
        if len(label) > _MAX_PROFILE_TASK_LABEL_CHARS:
            raise ValueError(
                f"Packed sequence profile task labels must be at most {_MAX_PROFILE_TASK_LABEL_CHARS} characters."
            )
        if any(ord(character) < 32 for character in label):
            raise ValueError("Packed sequence profile task labels must not contain control characters.")
        return label

    @staticmethod
    def _sparse_input_from_hook(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """Resolve the sparse transformer input without inspecting sample data."""
        if args:
            return args[0]
        if "x" in kwargs:
            return kwargs["x"]
        if "z" in kwargs:
            return kwargs["z"]
        raise ValueError("Packed sequence profile hook could not resolve sparse transformer input.")

    def _initialize_rank_state(self) -> None:
        """Resolve rank targeting once without introducing a collective."""
        if self._rank_state_initialized:
            return
        distributed_ready = dist.is_available() and dist.is_initialized()
        self._rank = int(dist.get_rank()) if distributed_ready else 0
        self._world_size = int(dist.get_world_size()) if distributed_ready else 1
        if self.target_ranks is not None and any(rank >= self._world_size for rank in self.target_ranks):
            raise ValueError(
                f"target_ranks {list(self.target_ranks)!r} must be smaller than world size {self._world_size}."
            )
        self._targeted_rank = self.target_ranks is None or self._rank in self.target_ranks
        self._rank_state_initialized = True

    @staticmethod
    def _resolved_varlen_backend(module: nn.Module, *, role: str) -> str:
        """Resolve and validate the actual eager dense backend for one stack."""
        backend_resolver = getattr(module, "_resolve_dense_train_backend", None)
        if callable(backend_resolver):
            resolved_backend = backend_resolver()
        else:
            requested_backend = getattr(module, "dense_train_backend", None)
            resolved_backend = "varlen" if requested_backend in {"auto", "varlen"} else requested_backend
        if resolved_backend != "varlen":
            raise ValueError(
                f"Packed sequence profiling requires the {role} to resolve to eager varlen, got {resolved_backend!r}."
            )
        return resolved_backend

    @staticmethod
    def _attention_shape(module: nn.Module, *, role: str) -> tuple[int, int]:
        """Return the common attention head shape across one transformer stack."""
        blocks = getattr(module, "blocks", None)
        if blocks is None or len(blocks) == 0:
            raise ValueError(f"Packed sequence profiling requires non-empty {role} transformer blocks.")
        attention_shapes: set[tuple[int, int]] = set()
        for block in blocks:
            if getattr(block, "multiscale", None) is not None:
                raise ValueError(f"Packed sequence profiling does not support multiscale {role} blocks.")
            attention = getattr(block, "attn", None)
            if attention is None or getattr(attention, "_type", "self") != "self":
                raise ValueError(f"Packed sequence profiling requires self-attention-only {role} blocks.")
            num_heads = int(attention.num_heads)
            head_dim = getattr(attention, "head_dim", None)
            if head_dim is None:
                raw_hidden_size = getattr(attention, "channels", getattr(module, "model_channels", None))
                if not isinstance(raw_hidden_size, int) or isinstance(raw_hidden_size, bool):
                    raise ValueError(f"Packed sequence profiling cannot determine {role} hidden size.")
                hidden_size = raw_hidden_size
                head_dim = hidden_size // num_heads
            attention_shapes.add((num_heads, int(head_dim)))
        if len(attention_shapes) != 1:
            raise ValueError(f"Packed sequence profiling requires one common {role} attention shape.")
        return next(iter(attention_shapes))

    def _module_profile_metadata(self, module: nn.Module, *, role: str) -> dict[str, Any]:
        """Build compact kernel-tuning metadata for one transformer stack."""
        resolved_backend = self._resolved_varlen_backend(module, role=role)
        if role == "encoder" and getattr(module, "concat_latent", None) is not None:
            raise ValueError("Packed sequence profiling does not support encoder hidden-state collection.")
        if role != "encoder" and getattr(module, "multiscale_outputs", None) is not None:
            raise ValueError("Packed sequence profiling does not support decoder multiscale outputs.")
        num_heads, head_dim = self._attention_shape(module, role=role)
        first_parameter = next(module.parameters(), None)  # [*]
        dtype_name = "unknown" if first_parameter is None else str(first_parameter.dtype).removeprefix("torch.")
        num_blocks = len(getattr(module, "blocks"))
        activation_checkpointing = bool(getattr(module, "use_checkpoint", False))
        checkpoint_scope = _sparse_transformer_gradient_checkpoint_scope(module)
        configured_checkpoint_group_size = int(getattr(module, "checkpoint_group_size", 1))
        effective_checkpoint_group_size = (
            configured_checkpoint_group_size if activation_checkpointing and checkpoint_scope == "full_layer" else 1
        )
        return {
            "activation_checkpointing": activation_checkpointing,
            "backward_attention_calls_per_module_call": num_blocks,
            "checkpoint_group_size": effective_checkpoint_group_size,
            "configured_checkpoint_group_size": configured_checkpoint_group_size,
            "dtype": dtype_name,
            "forward_attention_calls_per_module_call": num_blocks
            * (2 if activation_checkpointing and checkpoint_scope == "full_layer" else 1),
            "gradient_checkpoint_scope": checkpoint_scope,
            "head_dim": head_dim,
            "is_causal": False,
            "num_blocks": num_blocks,
            "num_heads": num_heads,
            "requested_backend": str(getattr(module, "dense_train_backend", "unknown")),
            "requires_grad": any(parameter.requires_grad for parameter in module.parameters()),
            "resolved_backend": resolved_backend,
        }

    def _register_module_hook(self, module: nn.Module, *, role: str) -> None:
        """Register one role exactly once and retain its tuning metadata."""
        module_id = id(module)
        if module_id in self._module_roles:
            raise ValueError(f"Packed sequence profile roles must reference distinct modules, repeated {role!r}.")
        self._module_roles[module_id] = role
        self._module_metadata[role] = self._module_profile_metadata(module, role=role)
        self._hook_handles.append(module.register_forward_pre_hook(self._capture_sparse_call, with_kwargs=True))

    def _ensure_hooks(self, model: Any) -> None:
        """Install hooks only when this rank enters the requested window."""
        network = getattr(model, "network", None)
        if network is None:
            raise ValueError("PackedSequenceProfileCallback requires model.network.")
        if self._profiled_network_id == id(network):
            return
        self._remove_hooks()
        self._module_roles = {}
        self._module_metadata = {}
        encoder = getattr(network, "encoder", None)
        if not isinstance(encoder, nn.Module):
            raise ValueError("PackedSequenceProfileCallback requires network.encoder.")
        self._register_module_hook(encoder, role="encoder")
        decoder = getattr(network, "decoder", None)
        if isinstance(decoder, nn.Module):
            self._register_module_hook(decoder, role="decoder")
        discrete_decoder = getattr(network, "discrete_decoder", None)
        if isinstance(discrete_decoder, nn.Module):
            self._register_module_hook(discrete_decoder, role="discrete_decoder")
        self._profiled_network_id = id(network)

    def _capture_sparse_call(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        """Aggregate one exact ordered q-length vector from a physical call."""
        if not self._capture_active:
            return
        role = self._module_roles[id(module)]
        if not module.training:
            raise ValueError(f"Packed sequence profiling observed non-training {role} execution.")
        kv_cache = kwargs.get("kv_cache", args[1] if len(args) > 1 else None)
        if kv_cache is not None:
            raise ValueError("Packed sequence profiling does not support sparse KV-cache execution.")
        if role != "encoder":
            kv_cache_size = kwargs.get("kv_cache_size", args[2] if len(args) > 2 else None)
            temporal_causal_mask = kwargs.get("temporal_causal_mask", args[4] if len(args) > 4 else False)
            if kv_cache_size not in {None, 0}:
                raise ValueError("Packed sequence profiling does not support sparse KV-cache execution.")
            if bool(temporal_causal_mask):
                raise ValueError("Packed sequence profiling does not support temporal-causal attention.")
        sparse_input = self._sparse_input_from_hook(args, kwargs)
        has_special_tokens = getattr(sparse_input, "has_special_tokens", None)
        if callable(has_special_tokens) and bool(has_special_tokens()):
            raise ValueError("Packed sequence profiling requires the dense varlen path without special tokens.")
        raw_sequence_lengths = sparse_input.get_batch_seq_lens()
        sequence_lengths = tuple(int(length) for length in raw_sequence_lengths)
        if any(length < 0 or length > _MAX_INT32_SEQUENCE_LENGTH for length in sequence_lengths):
            raise ValueError("Packed sequence lengths must fit non-negative int32 varlen metadata.")
        if sum(sequence_lengths) > _MAX_INT32_SEQUENCE_LENGTH:
            raise ValueError("Packed cumulative sequence length must fit int32 varlen metadata.")

        self._observed_events += 1
        if len(sequence_lengths) > self.max_sequences_per_call:
            self._oversize_events += 1
            return
        if (
            self._current_iteration is None
            or self._current_task_type is None
            or self._current_resolved_task_type is None
        ):
            raise RuntimeError("Packed sequence profile hook ran without an active task context.")
        key = _PackedSequenceRecordKey(
            module_role=role,
            task_type=self._current_task_type,
            resolved_task_type=self._current_resolved_task_type,
            q_seqlen=sequence_lengths,
        )
        stats = self._records.get(key)
        if stats is None:
            if len(self._records) >= self.max_unique_records:
                self._dropped_unique_events += 1
                return
            self._records[key] = _PackedSequenceRecordStats(
                calls=1,
                first_iteration=self._current_iteration,
                last_iteration=self._current_iteration,
            )
            return
        stats.calls += 1
        stats.last_iteration = self._current_iteration

    def _remove_hooks(self) -> None:
        """Remove all profiling hooks without touching model state."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles = []
        self._profiled_network_id = None

    def _output_path(self) -> Path:
        """Return the deterministic per-rank output path under the job root."""
        config = getattr(self, "config", None)
        job = getattr(config, "job", None)
        path_local = getattr(job, "path_local", None)
        if not isinstance(path_local, str) or not path_local:
            raise ValueError("PackedSequenceProfileCallback requires config.job.path_local.")
        output_dir = Path(path_local) / "profiling" / "packed_sequence_shapes"
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = (
            f"steps_{self.capture_start_iteration:06d}_{self.capture_end_iteration:06d}_rank_{self._rank:05d}.json"
        )
        return output_dir / filename

    def _payload(self) -> dict[str, Any]:
        """Build the bounded, privacy-preserving profile payload."""
        records: list[dict[str, Any]] = []
        for key, stats in sorted(
            self._records.items(),
            key=lambda item: (
                item[0].module_role,
                item[0].task_type,
                item[0].resolved_task_type,
                item[0].q_seqlen,
            ),
        ):
            records.append(
                {
                    "attention_pairs_per_call": sum(length * length for length in key.q_seqlen),
                    "calls": stats.calls,
                    "first_iteration": stats.first_iteration,
                    "last_iteration": stats.last_iteration,
                    "max_q_seqlen": max(key.q_seqlen, default=0),
                    "module_role": key.module_role,
                    "q_seqlen": list(key.q_seqlen),
                    "resolved_task_type": key.resolved_task_type,
                    "task_type": key.task_type,
                    "tokens_per_call": sum(key.q_seqlen),
                }
            )
        truncated = self._dropped_unique_events > 0 or self._oversize_events > 0
        return {
            "capture": {
                "completed_window": self._last_completed_iteration >= self.capture_end_iteration,
                "dropped_unique_events": self._dropped_unique_events,
                "end_iteration": self.capture_end_iteration,
                "iteration_semantics": "batch-start completed optimizer updates; half-open [start,end)",
                "observed_events": self._observed_events,
                "oversize_events": self._oversize_events,
                "start_iteration": self.capture_start_iteration,
                "truncated": truncated,
            },
            "modules": self._module_metadata,
            "rank": self._rank,
            "records": records,
            "schema": _PACKED_SEQUENCE_PROFILE_SCHEMA,
            "world_size": self._world_size,
        }

    def _finalize(self, *, require_complete: bool) -> None:
        """Atomically persist the profile and fail closed on incomplete data."""
        self._capture_active = False
        self._remove_hooks()
        if not self._targeted_rank or self._output_written:
            return
        payload = self._payload()
        output_path = self._output_path()
        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
        self._output_written = True
        capture = payload["capture"]
        if bool(capture["truncated"]):
            raise RuntimeError(
                f"Packed sequence profile exceeded its configured bounds; inspect {output_path} and rerun."
            )
        if require_complete and not bool(capture["completed_window"]):
            raise RuntimeError(f"Packed sequence profile ended before its requested window; inspect {output_path}.")

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        """Resolve rank targeting without installing hooks before the window."""
        del model
        self._initialize_rank_state()
        self._last_completed_iteration = iteration

    def on_training_step_batch_start(
        self,
        model: Any,
        data: dict[str, Any],
        iteration: int = 0,
    ) -> None:
        """Activate task-scoped shape capture for one training microbatch."""
        self._initialize_rank_state()
        if (
            not self._targeted_rank
            or self._output_written
            or iteration < self.capture_start_iteration
            or iteration >= self.capture_end_iteration
        ):
            self._capture_active = False
            return
        self._ensure_hooks(model)
        task_type = self._normalize_task_label(data.get("task_type"), default="unknown")
        resolved_task_type = self._normalize_task_label(
            data.get("resolved_task_type"),
            default=task_type,
        )
        self._current_iteration = iteration
        self._current_task_type = task_type
        self._current_resolved_task_type = resolved_task_type
        self._capture_active = True

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Close one task context and verify the model reported the same task."""
        del model, data_batch, loss, iteration
        if self._capture_active and "task_type" in output_batch:
            output_task_type = self._normalize_task_label(output_batch["task_type"], default="unknown")
            if output_task_type != self._current_task_type:
                raise RuntimeError(
                    "Packed sequence profile task context disagreed with model output: "
                    f"{self._current_task_type!r} != {output_task_type!r}."
                )
        self._capture_active = False
        self._current_iteration = None
        self._current_task_type = None
        self._current_resolved_task_type = None

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Persist immediately after the requested optimizer-step window."""
        del model, data_batch, output_batch, loss
        self._last_completed_iteration = iteration
        if self._targeted_rank and not self._output_written and iteration >= self.capture_end_iteration:
            self._finalize(require_complete=True)

    def on_train_end(self, model: Any, iteration: int = 0) -> None:
        """Persist a partial profile before normal trainer shutdown."""
        del model
        self._last_completed_iteration = max(self._last_completed_iteration, iteration)
        self._finalize(require_complete=True)

    def on_app_end(self) -> None:
        """Release hooks and persist any unwritten profile during application shutdown."""
        self._finalize(require_complete=False)


class OverallPerformanceCallback(Callback):
    """Log one cluster-wide performance view for heterogeneous tokenizer steps.

    The FLOP estimate covers model linear layers, attention matmuls, and
    attention softmax work. It follows the actual temporal slices and packed
    text segments executed on every rank and sums every gradient-accumulation
    microbatch. Existing unqualified FLOP and MFU metrics count executed
    activation-checkpoint recomputation. Additive useful metrics count the same
    model work with trainable checkpointed stacks fixed at the conventional
    forward-plus-backward multiplier, excluding only recomputation. The additive
    versioned Cosmos3 formula metric uses unbiased linear FLOPs, five operations
    per norm or attention-softmax element, full-square causal text segments, and
    a 2.25-PFLOPS/GPU reference. It is a formula-comparison view, not executed
    kernel work or a claim of exact Table 8 architecture parity. Loss-only
    kernels, frozen teacher paths, encoder pooling, and quantization are
    intentionally excluded, so both views are relative model-core regression
    signals rather than full-stack hardware-utilization measures. While capture
    is active, unsupported cached or temporal-causal sparse execution and text
    calls without host work metadata fail closed instead of logging inaccurate
    FLOPs.
    """

    def __init__(
        self,
        log_interval: int = 50,
        warmup_steps: int = 5,
        peak_tflops_per_gpu: float | None = None,
        log_to_wandb: bool = True,
        wandb_metric_keys: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        if log_interval <= 0:
            raise ValueError(f"log_interval must be positive, got {log_interval}.")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}.")
        if peak_tflops_per_gpu is not None and peak_tflops_per_gpu <= 0:
            raise ValueError(f"peak_tflops_per_gpu must be positive, got {peak_tflops_per_gpu}.")
        if wandb_metric_keys is not None:
            if not wandb_metric_keys:
                raise ValueError("wandb_metric_keys must be non-empty when configured.")
            if len(set(wandb_metric_keys)) != len(wandb_metric_keys):
                raise ValueError("wandb_metric_keys must not contain duplicates.")
            if any(not key.startswith("performance/") for key in wandb_metric_keys):
                raise ValueError("Every wandb_metric_keys entry must start with 'performance/'.")

        self.log_interval: int = log_interval
        self.warmup_steps: int = warmup_steps
        self.peak_tflops_per_gpu: float | None = peak_tflops_per_gpu
        self.log_to_wandb: bool = log_to_wandb
        self.wandb_metric_keys: tuple[str, ...] | None = wandb_metric_keys

        self._profiled_network_id: int | None = None
        self._hook_handles: list[RemovableHandle] = []
        self._transformer_profiles: dict[int, _TransformerFlopProfile] = {}
        self._cosmos3_transformer_profiles: dict[int, _Cosmos3TransformerFlopProfile] = {}
        self._encoder_module_id: int | None = None
        self._decoder_module_ids: set[int] = set()
        self._encoder_projection_flops_per_token: int = 0
        self._cosmos3_encoder_projection_flops_per_token: int = 0
        self._encoder_projection_consumed_multiplier: int = 3
        self._cosmos3_encoder_projection_consumed_multiplier: int = 3
        self._projection_has_post_alignment_consumer: bool = False
        self._text_profile: _TextFlopProfile | None = None
        self._cosmos3_text_profile: _Cosmos3TextFlopProfile | None = None
        self._lm_head_projection_checkpointed: bool = False

        self._capture_active: bool = False
        self._current_sparse_calls: dict[int, _SparseCallStats] = {}
        self._pending_text_call: _TextCallStats | None = None
        self._current_text_call: _TextCallStats | None = None
        self._training_batches_in_step: int = 0
        self._captured_microbatches_in_step: int = 0
        self._completed_local_steps: int = 0

        self._window_sparse_calls: dict[int, _SparseCallStats] = {}
        self._window_text_call: _TextCallStats | None = None
        self._window_projection_consumed_tokens: int = 0
        self._window_projection_unconsumed_tokens: int = 0
        self._window_has_captured_work: bool = False
        self._window_flops: int = 0
        self._window_useful_flops: int = 0
        self._window_cosmos3_formula_flops: int = 0
        self._window_encoder_calls: int = 0
        self._window_encoder_tokens: int = 0
        self._window_encoder_attention_pairs: int = 0
        self._window_encoder_calls_per_microbatch_max: int = 0
        self._window_decoder_calls: int = 0
        self._window_decoder_tokens: int = 0
        self._window_decoder_attention_pairs: int = 0
        self._window_decoder_calls_per_microbatch_max: int = 0
        self._window_text_calls: int = 0
        self._window_text_compute_tokens: int = 0
        self._window_text_lm_head_tokens: int = 0
        self._window_text_lm_head_forward_tokens: int = 0
        self._window_text_attention_pairs: int = 0
        self._reduction_device: torch.device | None = None
        self._window_steps: int = 0
        self._window_start_time: float | None = None
        self._window_memory_peaks_reset: bool = False
        self._dataloader_start_time: float | None = None
        self._window_dataloader_seconds: float = 0.0
        self._last_training_device: torch.device | None = None
        self._unknown_hardware_warning_emitted: bool = False
        self._align_before_next_window: bool = True

    def _metrics_for_wandb(self, metrics: dict[str, float]) -> dict[str, float]:
        """Return the configured dashboard subset while retaining full structured logs."""
        if self.wandb_metric_keys is None:
            return metrics
        return {key: metrics[key] for key in self.wandb_metric_keys if key in metrics}

    @staticmethod
    def _sparse_input_from_hook(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """Resolve the sparse input passed to one transformer module."""
        if args:
            return args[0]
        if "x" in kwargs:
            return kwargs["x"]
        if "z" in kwargs:
            return kwargs["z"]
        raise ValueError("Tokenizer performance hook could not resolve sparse transformer input.")

    def _capture_sparse_call(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        """Capture exact per-slice sequence lengths before one transformer call."""
        if not self._capture_active:
            return
        kv_cache = kwargs.get("kv_cache", args[1] if len(args) > 1 else None)
        if kv_cache is not None:
            raise ValueError("Tokenizer performance FLOPs do not support sparse KV-cache execution.")
        if id(module) in self._decoder_module_ids:
            kv_cache_size = kwargs.get("kv_cache_size", args[2] if len(args) > 2 else None)
            temporal_causal_mask = kwargs.get("temporal_causal_mask", args[4] if len(args) > 4 else False)
            if kv_cache_size not in {None, 0}:
                raise ValueError("Tokenizer performance FLOPs do not support sparse KV-cache execution.")
            if bool(temporal_causal_mask):
                raise ValueError("Tokenizer performance FLOPs do not support temporal-causal sparse attention.")
        sparse_input = self._sparse_input_from_hook(args, kwargs)
        sequence_lengths = sparse_input.get_batch_seq_lens()
        stats = self._current_sparse_calls.setdefault(id(module), _SparseCallStats())
        stats.call_count += 1
        token_count = sum(int(length) for length in sequence_lengths)
        register_tokens_per_segment = getattr(module, "num_register_tokens", 0)
        if (
            not isinstance(register_tokens_per_segment, int)
            or isinstance(register_tokens_per_segment, bool)
            or register_tokens_per_segment < 0
        ):
            raise ValueError(
                "Tokenizer performance telemetry requires a non-negative integer num_register_tokens, "
                f"got {register_tokens_per_segment!r}."
            )
        register_token_count = len(sequence_lengths) * register_tokens_per_segment
        attention_pairs = sum(
            (int(length) + register_tokens_per_segment) * (int(length) + register_tokens_per_segment)
            for length in sequence_lengths
        )
        stats.token_count += token_count
        stats.register_token_count += register_token_count
        stats.attention_pairs += attention_pairs
        checkpoint_scope = _sparse_transformer_gradient_checkpoint_scope(module, allow_inactive_mlp_only=True)
        activation_checkpointing = bool(getattr(module, "use_checkpoint", False))
        blocks = cast(Iterable[nn.Module], module.blocks)
        block_checkpoint_states = tuple(bool(getattr(block, "use_checkpoint", False)) for block in blocks)
        if any(block_state != activation_checkpointing for block_state in block_checkpoint_states):
            raise ValueError("Sparse-transformer stack and block activation-checkpoint states disagree.")
        if not activation_checkpointing:
            stats.no_checkpoint_token_count += token_count
            stats.no_checkpoint_register_token_count += register_token_count
            stats.no_checkpoint_attention_pairs += attention_pairs
        elif checkpoint_scope == "mlp_only":
            stats.mlp_only_token_count += token_count
            stats.mlp_only_register_token_count += register_token_count
            stats.mlp_only_attention_pairs += attention_pairs

    def _capture_text_call(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        """Mark one text-decoder call after host-side work metadata is prepared."""
        del module
        if not self._capture_active:
            return
        if self._text_profile is None:
            return
        if self._pending_text_call is None:
            raise RuntimeError("Tokenizer text performance telemetry requires host-side packed segment metadata.")
        self._current_text_call = self._pending_text_call
        if self._cosmos3_text_profile is not None and self._cosmos3_text_profile.image_input_norm_flops_per_token > 0:
            image_features = kwargs.get("image_feats_tensor", args[1] if len(args) > 1 else None)
            if not isinstance(image_features, torch.Tensor) or image_features.ndim < 1:
                raise TypeError("Tokenizer Cosmos3 formula requires tensor image features for spatial-merger norms.")
            self._current_text_call.image_input_tokens = int(image_features.shape[0])

    def _capture_lm_head_call(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        """Capture the actual number of hidden rows projected by the LM head."""
        del module
        if not self._capture_active or self._current_text_call is None:
            return
        hidden_states = args[0] if args else kwargs.get("input")
        if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim < 1:
            raise TypeError("Tokenizer LM-head telemetry requires a tensor input with a hidden dimension.")
        hidden_size = int(hidden_states.shape[-1])
        if hidden_size <= 0:
            raise ValueError("Tokenizer LM-head telemetry requires a positive hidden dimension.")
        projected_rows = int(hidden_states.numel()) // hidden_size
        if self._current_text_call.lm_head_forward_tokens is None:
            raise RuntimeError("Tokenizer LM-head physical-row telemetry was not initialized.")
        self._current_text_call.lm_head_forward_tokens += projected_rows
        if not self._lm_head_projection_checkpointed:
            self._current_text_call.lm_head_tokens += projected_rows

    def _normalize_lm_head_tokens_after_backward(self) -> None:
        """Convert observed projection forwards into logical supervised rows."""
        text_call = self._current_text_call
        if text_call is None:
            return
        forward_tokens = text_call.lm_head_forward_tokens
        if forward_tokens is None:
            raise RuntimeError("Tokenizer LM-head physical-row telemetry was not initialized.")
        forward_multiplier = 2 if self._lm_head_projection_checkpointed else 1
        if forward_tokens % forward_multiplier != 0:
            raise RuntimeError(
                "Checkpointed tokenizer LM-head telemetry requires matching original and recompute rows, "
                f"got {forward_tokens}."
            )
        text_call.lm_head_tokens = forward_tokens // forward_multiplier

    def _remove_hooks(self) -> None:
        """Remove hooks registered on a previous model instance."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles = []

    def _deactivate_capture(self) -> None:
        """Disable telemetry and release hooks held on the profiled network."""
        self._capture_active = False
        self._remove_hooks()
        self._profiled_network_id = None

    def _ensure_profile_and_hooks(self, model: Any) -> None:
        """Build FLOP coefficients and install low-frequency top-level hooks."""
        network = getattr(model, "network", None)
        if network is None:
            raise ValueError("OverallPerformanceCallback requires model.network.")
        if self._profiled_network_id == id(network):
            return

        self._remove_hooks()
        self._transformer_profiles = {}
        self._cosmos3_transformer_profiles = {}
        self._encoder_module_id = None
        self._decoder_module_ids = set()
        model_config = getattr(model, "config", None)
        freeze_continuous_path = bool(getattr(model_config, "freeze_continuous_path", False))
        unfreeze_continuous_decoder = bool(getattr(model_config, "unfreeze_continuous_decoder", False))
        if bool(getattr(network, "use_quantizer", False)):
            raise ValueError("Tokenizer Cosmos3 formula does not support quantized training paths.")
        if bool(getattr(network, "use_text_alignment", False)) or bool(
            getattr(network, "use_post_text_alignment", False)
        ):
            raise ValueError("Tokenizer Cosmos3 formula does not support teacher or pooling alignment paths.")
        if getattr(network, "discrete_decoder", None) is not None:
            raise ValueError("Tokenizer Cosmos3 formula does not support discrete decoder paths.")

        encoder = getattr(network, "encoder", None)
        if encoder is None:
            raise ValueError("OverallPerformanceCallback requires network.encoder.")
        encoder_forward_only = freeze_continuous_path or bool(getattr(network, "freeze_encoder", False))
        encoder_profile = _build_sparse_transformer_profile(
            encoder,
            forward_only=encoder_forward_only,
            input_requires_grad=False,
        )
        self._transformer_profiles[id(encoder)] = encoder_profile
        self._cosmos3_transformer_profiles[id(encoder)] = _build_cosmos3_sparse_transformer_profile(
            encoder,
            forward_only=encoder_forward_only,
        )
        self._encoder_module_id = id(encoder)
        self._hook_handles.append(encoder.register_forward_pre_hook(self._capture_sparse_call, with_kwargs=True))

        projection = getattr(network, "proj", None)
        self._encoder_projection_flops_per_token = _linear_forward_flops_per_token(projection)
        self._cosmos3_encoder_projection_flops_per_token = _unbiased_linear_forward_flops_per_token(projection)
        projection_has_trainable_parameters = bool(
            projection is not None and any(parameter.requires_grad for parameter in projection.parameters())
        )
        if freeze_continuous_path:
            self._encoder_projection_consumed_multiplier = 1
            self._cosmos3_encoder_projection_consumed_multiplier = 1
        else:
            self._encoder_projection_consumed_multiplier = (
                1 + int(projection_has_trainable_parameters) + int(not encoder_forward_only)
            )
            self._cosmos3_encoder_projection_consumed_multiplier = 3 if projection_has_trainable_parameters else 1
        self._projection_has_post_alignment_consumer = bool(getattr(network, "use_post_text_alignment", False))

        continuous_decoder = getattr(network, "decoder", None)
        if continuous_decoder is not None:
            continuous_decoder_forward_only = freeze_continuous_path and not unfreeze_continuous_decoder
            decoder_input_requires_grad = not freeze_continuous_path and (
                not encoder_forward_only or projection_has_trainable_parameters
            )
            continuous_decoder_profile = _build_sparse_transformer_profile(
                continuous_decoder,
                forward_only=continuous_decoder_forward_only,
                input_requires_grad=decoder_input_requires_grad,
            )
            self._transformer_profiles[id(continuous_decoder)] = continuous_decoder_profile
            self._cosmos3_transformer_profiles[id(continuous_decoder)] = _build_cosmos3_sparse_transformer_profile(
                continuous_decoder,
                forward_only=continuous_decoder_forward_only,
            )
            self._decoder_module_ids.add(id(continuous_decoder))
            self._hook_handles.append(
                continuous_decoder.register_forward_pre_hook(self._capture_sparse_call, with_kwargs=True)
            )

        discrete_decoder = getattr(network, "discrete_decoder", None)
        if discrete_decoder is not None:
            discrete_decoder_profile = _build_sparse_transformer_profile(
                discrete_decoder,
                forward_only=False,
            )
            self._transformer_profiles[id(discrete_decoder)] = discrete_decoder_profile
            self._decoder_module_ids.add(id(discrete_decoder))
            self._hook_handles.append(
                discrete_decoder.register_forward_pre_hook(self._capture_sparse_call, with_kwargs=True)
            )

        text_wrapper = getattr(network, "text_decoder_wrapper", None)
        if text_wrapper is not None:
            loss_fn = getattr(model, "loss_fn", None)
            self._lm_head_projection_checkpointed = bool(
                loss_fn is not None
                and getattr(loss_fn, "use_itg_loss", False)
                and getattr(loss_fn, "itg_loss_chunk_size", None) is not None
                and getattr(loss_fn, "checkpoint_itg_projection", True)
            )
            self._text_profile = _build_text_profile(text_wrapper)
            self._cosmos3_text_profile = _build_cosmos3_text_profile(text_wrapper)
            self._hook_handles.append(text_wrapper.register_forward_pre_hook(self._capture_text_call, with_kwargs=True))
            lm_head = getattr(text_wrapper.text_decoder, "lm_head")
            self._hook_handles.append(lm_head.register_forward_pre_hook(self._capture_lm_head_call, with_kwargs=True))
        else:
            self._text_profile = None
            self._cosmos3_text_profile = None
            self._lm_head_projection_checkpointed = False

        self._profiled_network_id = id(network)

    def _estimate_current_microbatch_flops(self, *, include_checkpoint_recompute: bool = True) -> int:
        """Estimate model training FLOPs accumulated by the current microbatch."""
        encoder_token_count = sum(
            stats.token_count
            for module_id, stats in self._current_sparse_calls.items()
            if module_id == self._encoder_module_id
        )
        has_decoder_work = any(module_id in self._decoder_module_ids for module_id in self._current_sparse_calls)
        return self._estimate_flops_from_counts(
            sparse_calls=self._current_sparse_calls,
            text_call=self._current_text_call,
            projection_consumed_tokens=(
                encoder_token_count if has_decoder_work or self._projection_has_post_alignment_consumer else 0
            ),
            projection_unconsumed_tokens=(
                0 if has_decoder_work or self._projection_has_post_alignment_consumer else encoder_token_count
            ),
            include_checkpoint_recompute=include_checkpoint_recompute,
        )

    def _estimate_flops_from_counts(
        self,
        *,
        sparse_calls: dict[int, _SparseCallStats],
        text_call: _TextCallStats | None,
        projection_consumed_tokens: int,
        projection_unconsumed_tokens: int,
        include_checkpoint_recompute: bool,
    ) -> int:
        """Estimate executed or useful FLOPs from additive host work counts."""
        static_flops = 0
        for module_id, stats in sparse_calls.items():
            profile = self._transformer_profiles[module_id]
            block_token_count = stats.token_count + stats.register_token_count
            mlp_only_block_token_count = stats.mlp_only_token_count + stats.mlp_only_register_token_count
            no_checkpoint_block_token_count = stats.no_checkpoint_token_count + stats.no_checkpoint_register_token_count
            module_flops = (
                stats.token_count * profile.input_flops_per_token * profile.input_training_multiplier
                + stats.token_count * profile.output_flops_per_token * profile.output_training_multiplier
            )
            block_training_multiplier = (
                profile.block_training_multiplier
                if include_checkpoint_recompute
                else profile.block_useful_training_multiplier
            )
            block_flops = block_token_count * profile.block_flops_per_token * block_training_multiplier
            attention_flops = stats.attention_pairs * profile.attention_flops_per_pair * block_training_multiplier
            if include_checkpoint_recompute:
                block_flops -= mlp_only_block_token_count * profile.uncheckpointed_block_flops_per_token
                attention_flops -= stats.mlp_only_attention_pairs * profile.uncheckpointed_attention_flops_per_pair
                checkpoint_recompute_multiplier = (
                    profile.block_training_multiplier - profile.block_useful_training_multiplier
                )
                block_flops -= (
                    no_checkpoint_block_token_count * profile.block_flops_per_token * checkpoint_recompute_multiplier
                )
                attention_flops -= (
                    stats.no_checkpoint_attention_pairs
                    * profile.attention_flops_per_pair
                    * checkpoint_recompute_multiplier
                )
            module_flops += block_flops + attention_flops
            static_flops += module_flops
        projection_flops = self._encoder_projection_flops_per_token * (
            projection_unconsumed_tokens + projection_consumed_tokens * self._encoder_projection_consumed_multiplier
        )
        static_flops += projection_flops

        if text_call is not None and self._text_profile is not None:
            text_profile = self._text_profile
            static_flops += text_call.image_tokens * text_profile.image_projection_flops_per_token * 3
            layer_training_multiplier = (
                text_profile.layer_training_multiplier
                if include_checkpoint_recompute
                else text_profile.layer_useful_training_multiplier
            )
            layer_flops = text_call.compute_tokens * text_profile.layer_flops_per_token * layer_training_multiplier
            attention_flops = (
                text_call.attention_pairs * text_profile.attention_flops_per_pair * layer_training_multiplier
            )
            if include_checkpoint_recompute:
                layer_flops -= text_call.compute_tokens * text_profile.uncheckpointed_layer_flops_per_token
                attention_flops -= text_call.attention_pairs * text_profile.uncheckpointed_attention_flops_per_pair
            static_flops += layer_flops + attention_flops
            if include_checkpoint_recompute:
                if text_call.lm_head_forward_tokens is None:
                    raise RuntimeError("Tokenizer LM-head physical-row telemetry was not initialized.")
                lm_head_training_tokens = 2 * text_call.lm_head_tokens + text_call.lm_head_forward_tokens
            else:
                lm_head_training_tokens = 3 * text_call.lm_head_tokens
            static_flops += lm_head_training_tokens * text_profile.lm_head_flops_per_token
        return static_flops

    def _estimate_current_microbatch_cosmos3_formula_flops(self) -> int:
        """Estimate one microbatch with the versioned OmniMoT numerator convention."""
        encoder_token_count = sum(
            stats.token_count
            for module_id, stats in self._current_sparse_calls.items()
            if module_id == self._encoder_module_id
        )
        has_decoder_work = any(module_id in self._decoder_module_ids for module_id in self._current_sparse_calls)
        return self._estimate_cosmos3_flops_from_counts(
            sparse_calls=self._current_sparse_calls,
            text_call=self._current_text_call,
            projection_consumed_tokens=(
                encoder_token_count if has_decoder_work or self._projection_has_post_alignment_consumer else 0
            ),
            projection_unconsumed_tokens=(
                0 if has_decoder_work or self._projection_has_post_alignment_consumer else encoder_token_count
            ),
        )

    def _estimate_cosmos3_flops_from_counts(
        self,
        *,
        sparse_calls: dict[int, _SparseCallStats],
        text_call: _TextCallStats | None,
        projection_consumed_tokens: int,
        projection_unconsumed_tokens: int,
    ) -> int:
        """Estimate versioned Cosmos3 FLOPs from additive host work counts."""
        static_flops = 0
        for module_id, stats in sparse_calls.items():
            profile = self._cosmos3_transformer_profiles[module_id]
            block_token_count = stats.token_count + stats.register_token_count
            mlp_only_block_token_count = stats.mlp_only_token_count + stats.mlp_only_register_token_count
            no_checkpoint_block_token_count = stats.no_checkpoint_token_count + stats.no_checkpoint_register_token_count
            module_flops = (
                stats.token_count
                * (profile.input_flops_per_token + profile.output_flops_per_token + profile.final_norm_flops_per_token)
                * profile.edge_training_multiplier
            )
            block_flops = (
                block_token_count * profile.block_flops_per_token
                + stats.attention_pairs * profile.attention_flops_per_pair
            ) * profile.block_training_multiplier
            block_flops -= (
                mlp_only_block_token_count * profile.uncheckpointed_block_flops_per_token
                + stats.mlp_only_attention_pairs * profile.uncheckpointed_attention_flops_per_pair
            )
            checkpoint_recompute_multiplier = (
                profile.block_training_multiplier - profile.block_useful_training_multiplier
            )
            block_flops -= checkpoint_recompute_multiplier * (
                no_checkpoint_block_token_count * profile.block_flops_per_token
                + stats.no_checkpoint_attention_pairs * profile.attention_flops_per_pair
            )
            module_flops += block_flops
            static_flops += module_flops
        static_flops += self._cosmos3_encoder_projection_flops_per_token * (
            projection_unconsumed_tokens
            + projection_consumed_tokens * self._cosmos3_encoder_projection_consumed_multiplier
        )

        if text_call is not None:
            if self._cosmos3_text_profile is None:
                raise RuntimeError("Tokenizer Cosmos3 formula text work has no static profile.")
            text_profile = self._cosmos3_text_profile
            static_flops += text_call.image_tokens * text_profile.image_projection_flops_per_token * 3
            if text_profile.image_input_norm_flops_per_token > 0:
                if text_call.image_input_tokens is None:
                    raise RuntimeError("Tokenizer Cosmos3 formula did not capture spatial-merger input tokens.")
                static_flops += text_call.image_input_tokens * text_profile.image_input_norm_flops_per_token * 3
            text_layer_flops = (
                text_call.cosmos3_formula_compute_tokens * text_profile.layer_flops_per_token
                + text_call.cosmos3_formula_attention_pairs * text_profile.attention_flops_per_pair
            ) * text_profile.layer_training_multiplier
            text_layer_flops -= (
                text_call.cosmos3_formula_compute_tokens * text_profile.uncheckpointed_layer_flops_per_token
                + text_call.cosmos3_formula_attention_pairs * text_profile.uncheckpointed_attention_flops_per_pair
            )
            static_flops += text_layer_flops
            static_flops += text_call.cosmos3_formula_compute_tokens * text_profile.final_norm_flops_per_token * 3
            if text_call.lm_head_forward_tokens is None:
                raise RuntimeError("Tokenizer LM-head physical-row telemetry was not initialized.")
            lm_head_training_tokens = 2 * text_call.lm_head_tokens + text_call.lm_head_forward_tokens
            static_flops += lm_head_training_tokens * text_profile.lm_head_flops_per_token
        return static_flops

    def _accumulate_current_microbatch_work(self) -> None:
        """Accumulate only additive integer work counts on the measured path."""
        self._window_has_captured_work = True
        encoder_token_count = 0
        has_decoder_work = False
        for module_id, current_stats in self._current_sparse_calls.items():
            window_stats = self._window_sparse_calls.setdefault(module_id, _SparseCallStats())
            window_stats.call_count += current_stats.call_count
            window_stats.token_count += current_stats.token_count
            window_stats.register_token_count += current_stats.register_token_count
            window_stats.attention_pairs += current_stats.attention_pairs
            window_stats.mlp_only_token_count += current_stats.mlp_only_token_count
            window_stats.mlp_only_register_token_count += current_stats.mlp_only_register_token_count
            window_stats.mlp_only_attention_pairs += current_stats.mlp_only_attention_pairs
            window_stats.no_checkpoint_token_count += current_stats.no_checkpoint_token_count
            window_stats.no_checkpoint_register_token_count += current_stats.no_checkpoint_register_token_count
            window_stats.no_checkpoint_attention_pairs += current_stats.no_checkpoint_attention_pairs
            if module_id == self._encoder_module_id:
                encoder_token_count += current_stats.token_count
            elif module_id in self._decoder_module_ids:
                has_decoder_work = True
        if has_decoder_work or self._projection_has_post_alignment_consumer:
            self._window_projection_consumed_tokens += encoder_token_count
        else:
            self._window_projection_unconsumed_tokens += encoder_token_count

        current_text_call = self._current_text_call
        if current_text_call is None:
            return
        if (
            self._cosmos3_text_profile is not None
            and self._cosmos3_text_profile.image_input_norm_flops_per_token > 0
            and current_text_call.image_input_tokens is None
        ):
            raise RuntimeError("Tokenizer Cosmos3 formula did not capture spatial-merger input tokens.")
        if self._window_text_call is None:
            self._window_text_call = _TextCallStats(
                compute_tokens=0,
                attention_pairs=0,
                image_tokens=0,
                cosmos3_formula_compute_tokens=0,
                cosmos3_formula_attention_pairs=0,
                image_input_tokens=0 if current_text_call.image_input_tokens is not None else None,
                lm_head_tokens=0,
            )
        window_text_call = self._window_text_call
        window_text_call.compute_tokens += current_text_call.compute_tokens
        window_text_call.attention_pairs += current_text_call.attention_pairs
        window_text_call.image_tokens += current_text_call.image_tokens
        window_text_call.cosmos3_formula_compute_tokens += current_text_call.cosmos3_formula_compute_tokens
        window_text_call.cosmos3_formula_attention_pairs += current_text_call.cosmos3_formula_attention_pairs
        if current_text_call.image_input_tokens is not None:
            if window_text_call.image_input_tokens is None:
                window_text_call.image_input_tokens = 0
            window_text_call.image_input_tokens += current_text_call.image_input_tokens
        window_text_call.lm_head_tokens += current_text_call.lm_head_tokens
        if window_text_call.lm_head_forward_tokens is None or current_text_call.lm_head_forward_tokens is None:
            raise RuntimeError("Tokenizer LM-head physical-row telemetry was not initialized.")
        window_text_call.lm_head_forward_tokens += current_text_call.lm_head_forward_tokens

    def _materialize_window_flops(self) -> None:
        """Calculate all FLOP numerators once, outside the critical window."""
        self._window_flops = self._estimate_flops_from_counts(
            sparse_calls=self._window_sparse_calls,
            text_call=self._window_text_call,
            projection_consumed_tokens=self._window_projection_consumed_tokens,
            projection_unconsumed_tokens=self._window_projection_unconsumed_tokens,
            include_checkpoint_recompute=True,
        )
        self._window_useful_flops = self._estimate_flops_from_counts(
            sparse_calls=self._window_sparse_calls,
            text_call=self._window_text_call,
            projection_consumed_tokens=self._window_projection_consumed_tokens,
            projection_unconsumed_tokens=self._window_projection_unconsumed_tokens,
            include_checkpoint_recompute=False,
        )
        self._window_cosmos3_formula_flops = self._estimate_cosmos3_flops_from_counts(
            sparse_calls=self._window_sparse_calls,
            text_call=self._window_text_call,
            projection_consumed_tokens=self._window_projection_consumed_tokens,
            projection_unconsumed_tokens=self._window_projection_unconsumed_tokens,
        )

    def _resolve_peak_tflops(self, device: torch.device) -> float | None:
        """Resolve dense BF16 peak throughput for the active accelerator."""
        if self.peak_tflops_per_gpu is not None:
            return self.peak_tflops_per_gpu
        if device.type != "cuda":
            return None
        device_name = torch.cuda.get_device_name(device).lower()
        if "gb200" in device_name:
            return _GB200_DENSE_BF16_PEAK_TFLOPS
        if "h100" in device_name:
            return _H100_DENSE_BF16_PEAK_TFLOPS
        if not self._unknown_hardware_warning_emitted:
            logging.warning(
                f"Unknown accelerator {device_name!r}; achieved TFLOPS will be logged without estimated MFU. "
                "Set peak_tflops_per_gpu to enable it."
            )
            self._unknown_hardware_warning_emitted = True
        return None

    def _is_auto_detected_gb200(self, device: torch.device) -> bool:
        """Return whether the standard peak was inferred from a GB200 device."""
        if self.peak_tflops_per_gpu is not None or device.type != "cuda":
            return False
        return "gb200" in torch.cuda.get_device_name(device).lower()

    @staticmethod
    def _read_gpu_snapshot(device: torch.device) -> tuple[float, float, float, float]:
        """Return utilization and peak-window memory percentages for one local GPU."""
        if device.type != "cuda":
            return 0.0, 0.0, 0.0, 0.0

        utilization = 0.0
        utilization_valid = 0.0
        utilization_fn = getattr(torch.cuda, "utilization", None)
        if callable(utilization_fn):
            try:
                raw_utilization = utilization_fn(device)
                if not isinstance(raw_utilization, int | float) or isinstance(raw_utilization, bool):
                    raise TypeError(f"Unexpected CUDA utilization value: {raw_utilization!r}.")
                utilization = float(raw_utilization)
                utilization_valid = 1.0
            except Exception:  # GPU telemetry is best-effort and vendor-library dependent.
                pass

        total_memory = float(torch.cuda.get_device_properties(device).total_memory)
        if total_memory <= 0:
            return utilization, utilization_valid, 0.0, 0.0
        reserved_pct = 100.0 * float(torch.cuda.max_memory_reserved(device)) / total_memory
        allocated_pct = 100.0 * float(torch.cuda.max_memory_allocated(device)) / total_memory
        return utilization, utilization_valid, reserved_pct, allocated_pct

    def _reset_window(self) -> None:
        """Reset window state without including validation or checkpoint stalls."""
        self._window_sparse_calls = {}
        self._window_text_call = None
        self._window_projection_consumed_tokens = 0
        self._window_projection_unconsumed_tokens = 0
        self._window_has_captured_work = False
        self._window_flops = 0
        self._window_useful_flops = 0
        self._window_cosmos3_formula_flops = 0
        self._window_encoder_calls = 0
        self._window_encoder_tokens = 0
        self._window_encoder_attention_pairs = 0
        self._window_encoder_calls_per_microbatch_max = 0
        self._window_decoder_calls = 0
        self._window_decoder_tokens = 0
        self._window_decoder_attention_pairs = 0
        self._window_decoder_calls_per_microbatch_max = 0
        self._window_text_calls = 0
        self._window_text_compute_tokens = 0
        self._window_text_lm_head_tokens = 0
        self._window_text_lm_head_forward_tokens = 0
        self._window_text_attention_pairs = 0
        self._reduction_device = None
        self._window_steps = 0
        self._window_start_time = None
        self._window_memory_peaks_reset = False
        self._dataloader_start_time = None
        self._window_dataloader_seconds = 0.0

    def _reset_window_memory_peaks(self, device: torch.device) -> None:
        """Reset allocator peaks once a measured window's CUDA device is known."""
        if self._window_memory_peaks_reset or device.type != "cuda":
            return
        torch.cuda.reset_peak_memory_stats(device)
        self._window_memory_peaks_reset = True

    def _start_window_timing(self) -> None:
        """Start a clean timing window after any preceding accelerator work."""
        if self._window_start_time is not None:
            return
        if self._last_training_device is not None and self._last_training_device.type == "cuda":
            torch.cuda.synchronize(self._last_training_device)
            self._reset_window_memory_peaks(self._last_training_device)
        self._window_start_time = time.monotonic()

    def _close_report_boundary(self) -> None:
        """Defer alignment until excluded periodic work finishes on every rank."""
        self._reset_window()
        self._align_before_next_window = True

    def _critical_wall_callback(self) -> Any | None:
        """Return an earlier authoritative critical-wall callback when configured."""
        trainer = getattr(self, "trainer", None)
        callback_group = getattr(trainer, "callbacks", None)
        for callback in getattr(callback_group, "_callbacks", ()):
            if callback is self:
                break
            if type(callback).__name__ == "CriticalWallTimingCallback":
                return callback
        return None

    def _shared_critical_wall_payload(
        self,
        *,
        iteration: int,
        window_steps: int,
    ) -> dict[str, float | int | str] | None:
        """Return the matching authoritative timing payload from the preceding callback."""
        callback = self._critical_wall_callback()
        if callback is None:
            return None
        payload = getattr(callback, "_last_payload", None)
        if not isinstance(payload, dict):
            raise RuntimeError("Critical-wall callback did not publish a completed timing payload.")
        if payload.get("window_end_iteration") != iteration or payload.get("window_steps") != window_steps:
            raise RuntimeError(
                "Critical-wall and overall-performance callbacks observed different measurement windows: "
                f"critical={payload!r}, overall_end={iteration}, overall_steps={window_steps}."
            )
        critical_wall_seconds = payload.get("critical_wall_sec")
        if not isinstance(critical_wall_seconds, int | float) or isinstance(critical_wall_seconds, bool):
            raise RuntimeError("Critical-wall callback published a nonnumeric wall time.")
        if critical_wall_seconds <= 0:
            raise RuntimeError(f"Critical-wall callback published nonpositive wall time {critical_wall_seconds}.")
        return payload

    def _report_window(self, iteration: int) -> None:
        """Reduce and log one overall performance window."""
        if self._window_has_captured_work:
            self._materialize_window_flops()
        device = self._reduction_device or self._last_training_device
        if device is None:
            use_cuda_collective = (
                dist.is_available()
                and dist.is_initialized()
                and str(dist.get_backend()).lower() == "nccl"
                and torch.cuda.is_available()
            )
            device = torch.device("cuda", torch.cuda.current_device()) if use_cuda_collective else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = 0.0 if self._window_start_time is None else time.monotonic() - self._window_start_time
        local_ready = self._window_start_time is not None and self._window_steps > 0 and elapsed > 0.0
        utilization, utilization_valid, reserved_pct, allocated_pct = self._read_gpu_snapshot(device)

        sum_values = torch.tensor(
            [
                float(self._window_flops) if local_ready else 0.0,
                elapsed if local_ready else 0.0,
                self._window_dataloader_seconds if local_ready else 0.0,
                utilization,
                utilization_valid,
                float(local_ready),
                float(self._window_steps) if local_ready else 0.0,
                float(self._window_encoder_calls) if local_ready else 0.0,
                float(self._window_encoder_tokens) if local_ready else 0.0,
                float(self._window_encoder_attention_pairs) if local_ready else 0.0,
                float(self._window_text_calls) if local_ready else 0.0,
                float(self._window_text_compute_tokens) if local_ready else 0.0,
                float(self._window_text_lm_head_tokens) if local_ready else 0.0,
                float(self._window_text_attention_pairs) if local_ready else 0.0,
                float(self._window_decoder_calls) if local_ready else 0.0,
                float(self._window_decoder_tokens) if local_ready else 0.0,
                float(self._window_decoder_attention_pairs) if local_ready else 0.0,
                float(self._window_useful_flops) if local_ready else 0.0,
                float(self._window_cosmos3_formula_flops) if local_ready else 0.0,
                float(self._window_text_lm_head_forward_tokens) if local_ready else 0.0,
            ],
            device=device,
            dtype=torch.float64,
        )  # [20]
        max_values = torch.tensor(
            [
                elapsed if local_ready else 0.0,
                reserved_pct,
                allocated_pct,
                float(self._window_steps),
                float(self._window_encoder_calls_per_microbatch_max) if local_ready else 0.0,
                float(self._window_decoder_calls_per_microbatch_max) if local_ready else 0.0,
                self._window_dataloader_seconds if local_ready else 0.0,
            ],
            device=device,
            dtype=torch.float64,
        )  # [7]
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sum_values, op=dist.ReduceOp.SUM)
            dist.all_reduce(max_values, op=dist.ReduceOp.MAX)

        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        reduced_sums = sum_values.detach().cpu().tolist()  # [20]
        reduced_max = max_values.detach().cpu().tolist()  # [7]
        ready_rank_count = int(reduced_sums[5])
        if ready_rank_count != world_size:
            if distributed.is_rank0():
                logging.warning(
                    "Tokenizer performance window was incomplete on "
                    f"{world_size - ready_rank_count}/{world_size} ranks; dropping the window."
                )
            self._close_report_boundary()
            return

        window_steps = int(reduced_max[3])
        if int(reduced_sums[6]) != window_steps * world_size:
            if distributed.is_rank0():
                logging.warning("Tokenizer performance ranks observed different numbers of optimizer steps.")
            self._close_report_boundary()
            return

        global_flops = float(reduced_sums[0])
        global_useful_flops = float(reduced_sums[17])
        global_cosmos3_formula_flops = float(reduced_sums[18])
        elapsed_max = float(reduced_max[0])
        elapsed_sum = float(reduced_sums[1])
        if (
            global_flops <= 0
            or global_useful_flops <= 0
            or global_cosmos3_formula_flops <= 0
            or global_useful_flops > global_flops
            or elapsed_max <= 0
            or elapsed_sum <= 0
        ):
            if distributed.is_rank0():
                logging.warning("Tokenizer performance window contained invalid executed or useful model FLOPs.")
            self._close_report_boundary()
            return

        shared_critical_payload = self._shared_critical_wall_payload(iteration=iteration, window_steps=window_steps)
        shared_critical_wall = (
            None if shared_critical_payload is None else float(shared_critical_payload["critical_wall_sec"])
        )
        denominator_elapsed = elapsed_max if shared_critical_wall is None else shared_critical_wall
        dataloader_seconds_rank_mean = float(reduced_sums[2]) / float(world_size)
        dataloader_fraction = (
            float(reduced_sums[2]) / elapsed_sum
            if shared_critical_wall is None
            else dataloader_seconds_rank_mean / shared_critical_wall
        )

        per_gpu_flops = global_flops / float(world_size)
        per_gpu_useful_flops = global_useful_flops / float(world_size)
        per_gpu_cosmos3_formula_flops = global_cosmos3_formula_flops / float(world_size)
        achieved_tflops_per_gpu = per_gpu_flops / denominator_elapsed / 1.0e12
        useful_tflops_per_gpu = per_gpu_useful_flops / denominator_elapsed / 1.0e12
        cosmos3_formula_tflops_per_gpu = per_gpu_cosmos3_formula_flops / denominator_elapsed / 1.0e12
        metrics: dict[str, float] = {
            "performance/achieved_tflops_per_gpu": achieved_tflops_per_gpu,
            "performance/estimated_flops_per_step_per_gpu": per_gpu_flops / float(window_steps),
            "performance/useful_tflops_per_gpu": useful_tflops_per_gpu,
            "performance/estimated_useful_flops_per_step_per_gpu": per_gpu_useful_flops / float(window_steps),
            "performance/step_time_sec": denominator_elapsed / float(window_steps),
            "performance/critical_wall_denominator_sec": denominator_elapsed,
            "performance/uses_shared_critical_wall": float(shared_critical_wall is not None),
            "performance/dataloader_fraction": min(dataloader_fraction, 1.0),
            "performance/dataloader_fraction_rank_max": min(float(reduced_max[6]) / denominator_elapsed, 1.0),
            "performance/dataloader_sec_rank_mean": dataloader_seconds_rank_mean,
            "performance/dataloader_sec_rank_max": float(reduced_max[6]),
            "performance/gpu_memory_reserved_pct_max": float(reduced_max[1]),
            "performance/gpu_memory_allocated_pct_max": float(reduced_max[2]),
            "performance/window_steps": float(window_steps),
            "performance/uniae_cosmos3_formula_version": _UNIAE_COSMOS3_FORMULA_VERSION,
            "performance/estimated_uniae_cosmos3_formula_flops_per_step_per_gpu": (
                per_gpu_cosmos3_formula_flops / float(window_steps)
            ),
            "performance/estimated_uniae_cosmos3_formula_tflops_per_gpu": cosmos3_formula_tflops_per_gpu,
            "performance/estimated_uniae_cosmos3_formula_mfu": (
                cosmos3_formula_tflops_per_gpu / _COSMOS3_TABLE8_GB200_REFERENCE_PEAK_TFLOPS
            ),
            "performance/uniae_cosmos3_formula_peak_tflops_per_gpu": (_COSMOS3_TABLE8_GB200_REFERENCE_PEAK_TFLOPS),
        }
        if shared_critical_payload is not None:
            for payload_name, metric_name in (
                ("rank_wall_sec_max", "performance/rank_wall_sec_max"),
                ("rank_wall_sec_mean", "performance/rank_wall_sec_mean"),
                ("rank_wall_sec_min", "performance/rank_wall_sec_min"),
                ("rank_wall_skew_sec", "performance/rank_wall_skew_sec"),
                ("rank_wall_skew_fraction", "performance/rank_wall_skew_fraction"),
            ):
                value = shared_critical_payload.get(payload_name)
                if not isinstance(value, int | float) or isinstance(value, bool):
                    raise RuntimeError(f"Critical-wall callback published invalid {payload_name}: {value!r}.")
                metrics[metric_name] = float(value)
        global_encoder_calls = float(reduced_sums[7])
        global_encoder_tokens = float(reduced_sums[8])
        if global_encoder_calls > 0:
            metrics["performance/encoder_calls_per_step_per_gpu"] = (
                global_encoder_calls / float(world_size) / float(window_steps)
            )
            metrics["performance/encoder_tokens_per_call"] = global_encoder_tokens / global_encoder_calls
            metrics["performance/encoder_calls_per_microbatch_max"] = float(reduced_max[4])
        if global_encoder_tokens > 0:
            metrics["performance/encoder_attention_pairs_per_token"] = float(reduced_sums[9]) / global_encoder_tokens
        global_text_calls = float(reduced_sums[10])
        global_text_compute_tokens = float(reduced_sums[11])
        global_text_lm_head_tokens = float(reduced_sums[12])
        global_text_lm_head_forward_tokens = float(reduced_sums[19])
        if global_text_calls > 0:
            metrics["performance/text_calls_per_step_per_gpu"] = (
                global_text_calls / float(world_size) / float(window_steps)
            )
            metrics["performance/text_compute_tokens_per_step_per_gpu"] = (
                global_text_compute_tokens / float(world_size) / float(window_steps)
            )
            metrics["performance/text_lm_head_tokens_per_step_per_gpu"] = (
                global_text_lm_head_tokens / float(world_size) / float(window_steps)
            )
            metrics["performance/text_lm_head_forward_tokens_per_step_per_gpu"] = (
                global_text_lm_head_forward_tokens / float(world_size) / float(window_steps)
            )
        if global_text_compute_tokens > 0:
            metrics["performance/text_lm_head_tokens_per_compute_token"] = (
                global_text_lm_head_tokens / global_text_compute_tokens
            )
            metrics["performance/text_attention_pairs_per_token"] = float(reduced_sums[13]) / global_text_compute_tokens
        global_decoder_calls = float(reduced_sums[14])
        global_decoder_tokens = float(reduced_sums[15])
        if global_decoder_calls > 0:
            metrics["performance/decoder_calls_per_step_per_gpu"] = (
                global_decoder_calls / float(world_size) / float(window_steps)
            )
            metrics["performance/decoder_tokens_per_call"] = global_decoder_tokens / global_decoder_calls
            metrics["performance/decoder_calls_per_microbatch_max"] = float(reduced_max[5])
        if global_decoder_tokens > 0:
            metrics["performance/decoder_attention_pairs_per_token"] = float(reduced_sums[16]) / global_decoder_tokens
        peak_tflops = self._resolve_peak_tflops(device)
        if peak_tflops is not None:
            metrics["performance/dense_bf16_peak_tflops_per_gpu"] = peak_tflops
            metrics["performance/estimated_mfu"] = achieved_tflops_per_gpu / peak_tflops
            metrics["performance/estimated_useful_mfu"] = useful_tflops_per_gpu / peak_tflops
        if self._is_auto_detected_gb200(device):
            # These retain the tokenizer model-core numerator and only provide
            # the denominator used by Cosmos3 Table 8 for reference.
            metrics["performance/cosmos3_table8_reference_peak_tflops_per_gpu"] = (
                _COSMOS3_TABLE8_GB200_REFERENCE_PEAK_TFLOPS
            )
            metrics["performance/estimated_mfu_cosmos3_table8_reference"] = (
                achieved_tflops_per_gpu / _COSMOS3_TABLE8_GB200_REFERENCE_PEAK_TFLOPS
            )
            metrics["performance/estimated_useful_mfu_cosmos3_table8_reference"] = (
                useful_tflops_per_gpu / _COSMOS3_TABLE8_GB200_REFERENCE_PEAK_TFLOPS
            )
        utilization_sample_count = float(reduced_sums[4])
        if utilization_sample_count > 0:
            metrics["performance/gpu_busy_snapshot_pct_mean"] = float(reduced_sums[3]) / utilization_sample_count

        if distributed.is_rank0():
            structured_payload = {
                "iteration": int(iteration),
                "metrics": metrics,
                "schema_version": _PERFORMANCE_WINDOW_SCHEMA_VERSION,
            }
            logging.info(
                f"{PERFORMANCE_WINDOW_LOG_PREFIX} "
                f"{json.dumps(structured_payload, allow_nan=False, separators=(',', ':'), sort_keys=True)}"
            )
            if self.log_to_wandb and HAS_WANDB and wandb.run is not None:
                wandb.log(self._metrics_for_wandb(metrics), step=iteration)
            mfu_text = (
                ", executed_mfu={:.3f}, useful_mfu={:.3f}".format(
                    metrics["performance/estimated_mfu"],
                    metrics["performance/estimated_useful_mfu"],
                )
                if "performance/estimated_mfu" in metrics
                else ""
            )
            logging.info(
                "[Iter {}] overall performance: {:.1f} TFLOPS/GPU{}, {:.3f} sec/step over {} steps".format(
                    iteration,
                    achieved_tflops_per_gpu,
                    mfu_text,
                    metrics["performance/step_time_sec"],
                    window_steps,
                )
            )
        self._close_report_boundary()

    def on_before_dataloading(self, iteration: int = 0) -> None:
        """Start end-to-end and dataloader timing after warmup."""
        del iteration
        if self._completed_local_steps < self.warmup_steps:
            return
        if self._window_start_time is None and self._align_before_next_window:
            if self._critical_wall_callback() is None and dist.is_available() and dist.is_initialized():
                dist.barrier()
            self._align_before_next_window = False
        self._start_window_timing()
        self._dataloader_start_time = time.monotonic()

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        """Reset relative warmup and reporting windows for fresh or resumed training."""
        del model, iteration
        self._completed_local_steps = 0
        self._training_batches_in_step = 0
        self._captured_microbatches_in_step = 0
        self._align_before_next_window = True
        self._reset_window()

    def on_after_dataloading(self, iteration: int = 0) -> None:
        """Accumulate host dataloader time for the active window."""
        del iteration
        if self._dataloader_start_time is None:
            return
        self._window_dataloader_seconds += time.monotonic() - self._dataloader_start_time
        self._dataloader_start_time = None

    def on_training_step_batch_start(
        self,
        model: Any,
        data: dict[str, Any],
        iteration: int = 0,
    ) -> None:
        """Prepare one gradient-accumulation microbatch for work capture."""
        del iteration
        self._ensure_profile_and_hooks(model)
        self._capture_active = self._completed_local_steps >= self.warmup_steps
        self._current_sparse_calls = {}
        self._pending_text_call = None
        self._current_text_call = None
        if self._capture_active and not self._window_memory_peaks_reset:
            network = getattr(model, "network", None)
            first_parameter = next(network.parameters(), None) if isinstance(network, nn.Module) else None
            if first_parameter is not None:
                self._reset_window_memory_peaks(first_parameter.device)
        if self._capture_active and self._text_profile is not None:
            self._pending_text_call = _text_call_stats_from_telemetry_data(
                data,
                packed_attention_backend=self._text_profile.packed_attention_backend,
            )
        if self._capture_active:
            self._start_window_timing()

    def _end_batch_capture(self, loss: torch.Tensor) -> None:  # loss: []
        """Finalize one model execution into the active window."""
        self._training_batches_in_step += 1
        self._last_training_device = loss.device
        if not self._capture_active:
            return
        self._normalize_lm_head_tokens_after_backward()
        self._accumulate_current_microbatch_work()
        if self._encoder_module_id is not None:
            encoder_stats = self._current_sparse_calls.get(self._encoder_module_id)
            if encoder_stats is not None:
                self._window_encoder_calls += encoder_stats.call_count
                self._window_encoder_tokens += encoder_stats.token_count
                self._window_encoder_attention_pairs += encoder_stats.attention_pairs
                self._window_encoder_calls_per_microbatch_max = max(
                    self._window_encoder_calls_per_microbatch_max,
                    encoder_stats.call_count,
                )
        decoder_stats = [
            self._current_sparse_calls[module_id]
            for module_id in self._decoder_module_ids
            if module_id in self._current_sparse_calls
        ]
        decoder_calls = sum(stats.call_count for stats in decoder_stats)
        self._window_decoder_calls += decoder_calls
        self._window_decoder_tokens += sum(stats.token_count for stats in decoder_stats)
        self._window_decoder_attention_pairs += sum(stats.attention_pairs for stats in decoder_stats)
        self._window_decoder_calls_per_microbatch_max = max(
            self._window_decoder_calls_per_microbatch_max,
            decoder_calls,
        )
        if self._current_text_call is not None:
            self._window_text_calls += 1
            self._window_text_compute_tokens += self._current_text_call.compute_tokens
            self._window_text_lm_head_tokens += self._current_text_call.lm_head_tokens
            if self._current_text_call.lm_head_forward_tokens is None:
                raise RuntimeError("Tokenizer LM-head physical-row telemetry was not initialized.")
            self._window_text_lm_head_forward_tokens += self._current_text_call.lm_head_forward_tokens
            self._window_text_attention_pairs += self._current_text_call.attention_pairs
        self._reduction_device = loss.device
        self._captured_microbatches_in_step += 1
        self._capture_active = False

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Add one actual microbatch's model FLOPs to the current window."""
        del model, data_batch, output_batch, iteration
        self._end_batch_capture(loss)

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Finish one optimizer step and periodically report the aggregate window."""
        del model, data_batch, output_batch, loss
        if self._training_batches_in_step == 0:
            return
        self._completed_local_steps += 1
        captured_step = self._captured_microbatches_in_step > 0
        if captured_step:
            self._window_steps += 1
        self._training_batches_in_step = 0
        self._captured_microbatches_in_step = 0
        if self._window_steps > self.log_interval:
            raise RuntimeError("Tokenizer performance window exceeded its configured optimizer-step count.")
        if self._completed_local_steps > self.warmup_steps and self._window_steps == self.log_interval:
            self._report_window(iteration)

    def on_train_end(self, model: Any, iteration: int = 0) -> None:
        """Release network hooks when training finishes."""
        del model, iteration
        self._deactivate_capture()

    def on_app_end(self) -> None:
        """Release hooks if application shutdown occurs before normal train end."""
        self._deactivate_capture()


__all__ = ["OverallPerformanceCallback", "PERFORMANCE_WINDOW_LOG_PREFIX", "PackedSequenceProfileCallback"]

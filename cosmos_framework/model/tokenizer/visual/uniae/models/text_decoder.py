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

"""Text decoder modules for image-to-text generation in the tokenizer.

Provides:
    - ImagePositionEmbeddings: Learnable 2D spatial position embeddings
    - SpatialPatchMerger: 2x2 spatial-to-channel merger for image token reduction
    - TextDecoderWrapper: causal LM wrapper with vision token injection

Architecture flow (mid-training / ITG path):
    x_no_proj [N, encoder_dim]
        -> SpatialPatchMerger (2x2 concat + MLP) -> [N/4, decoder_hidden]
        -> optional legacy ImagePositionEmbeddings -> [N/4, decoder_hidden]
        -> inject into text token embeddings at image_patch_indices
        -> causal LM -> logits [B, S, vocab_size]
        -> CrossEntropy ITG loss (ignore_index=-100 masks vision/padding tokens)

Label alignment (next-token prediction):
    input_ids and labels have the same length (no pre-shift).
    Vision token targets are -100, so loss only backprops through caption tokens.
    The shift (logits[:-1] vs labels[1:]) happens in the loss function.

Ownership (RF-021 U2): this module holds the decoder family/token configuration,
the pure Nemotron/Qwen layer math, ImagePositionEmbeddings/SpatialPatchMerger and the
TextDecoderWrapper state/forward receivers. Pretrained construction, tokenizer loading and
instance patch installation live in ``cosmos_framework.runtime.manifests.tokenizer_uniae_text``;
token sampling in ``cosmos_framework.generation.autoregressive.tokenizer_text``; VQA prompt blocks in
``cosmos_framework.data.tokenizer.visual.text_prompt``; caption/answer generation orchestration in
``cosmos_framework.inference.pipelines.tokenizer.text``.
"""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cosmos_framework.model.attention.frontend import attention as i4_attention
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder_mrope import (
    NEMOTRON_2B_MROPE_SECTION,
    build_multimodal_rope_position_ids,
    build_nemotron_mrope_rotary_embeddings,
)
from cosmos_framework.model.tokenizer.visual.uniae.precision import activation_dtype
from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import (
    cat_with_bounded_inputs,
    stack_with_bounded_inputs,
)

QWEN3_PAD_TOKEN_ID = 151643
QWEN3_IM_START_TOKEN_ID = 151644
QWEN3_IM_END_TOKEN_ID = 151645
QWEN3_VISION_START_TOKEN_ID = 151652
QWEN3_VISION_END_TOKEN_ID = 151653
QWEN3_VISION_PAD_TOKEN_ID = 151655
QWEN3_VIDEO_PAD_TOKEN_ID = 151656
QWEN3_THINK_START_TOKEN_ID = 151667
QWEN3_THINK_END_TOKEN_ID = 151668
NEMOTRON_2B_PAD_TOKEN_ID = 0
NEMOTRON_2B_EOS_TOKEN_ID = 11
NEMOTRON_2B_VIDEO_PAD_TOKEN_ID = 18
NEMOTRON_2B_IMAGE_PAD_TOKEN_ID = 19
NEMOTRON_2B_VISION_START_TOKEN_ID = 20
NEMOTRON_2B_VISION_END_TOKEN_ID = 21
NEMOTRON_2B_VISION_PAD_TOKEN_ID = 22
NEMOTRON_2B_IM_START_TOKEN = "<|im_start|>"
NEMOTRON_2B_IM_END_TOKEN = "<|im_end|>"
NEMOTRON_2B_THINK_START_TOKEN = "<think>"
NEMOTRON_2B_THINK_END_TOKEN = "</think>"
PACKED_ATTENTION_BACKEND_SDPA = "sdpa"
PACKED_ATTENTION_BACKEND_NATTEN = "natten"
PACKED_ATTENTION_BACKENDS = frozenset({PACKED_ATTENTION_BACKEND_SDPA, PACKED_ATTENTION_BACKEND_NATTEN})
TEXT_DECODER_CHECKPOINT_SCOPE_FULL_LAYER = "full_layer"
TEXT_DECODER_CHECKPOINT_SCOPE_MLP_ONLY = "mlp_only"
TEXT_DECODER_CHECKPOINT_SCOPES = frozenset(
    {TEXT_DECODER_CHECKPOINT_SCOPE_FULL_LAYER, TEXT_DECODER_CHECKPOINT_SCOPE_MLP_ONLY}
)
TEXT_DECODER_POSITION_EMBEDDING_ROPE = "rope"
TEXT_DECODER_POSITION_EMBEDDING_MROPE = "mrope"
TEXT_DECODER_POSITION_EMBEDDING_MODES = frozenset(
    {TEXT_DECODER_POSITION_EMBEDDING_ROPE, TEXT_DECODER_POSITION_EMBEDDING_MROPE}
)


def _rotate_half_for_nemotron(hidden_states: torch.Tensor) -> torch.Tensor:
    """Rotate the two RoPE feature halves using Nemotron's convention."""
    midpoint = hidden_states.shape[-1] // 2
    first_half = hidden_states[..., :midpoint]  # [B,H,T,D/2]
    second_half = hidden_states[..., midpoint:]  # [B,H,T,D/2]
    rotated = torch.cat((-second_half, first_half), dim=-1)  # [B,H,T,D]
    return rotated


def _apply_nemotron_rotary_embeddings(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the remote Nemotron model's RoPE formulation to Q and K."""
    rotated_query = _rotate_half_for_nemotron(query_states)  # [B,Hq,T,D]
    rotated_key = _rotate_half_for_nemotron(key_states)  # [B,Hkv,T,D]
    query_states_ = query_states * cosine + rotated_query * sine  # [B,Hq,T,D]
    key_states_ = key_states * cosine + rotated_key * sine  # [B,Hkv,T,D]
    return query_states_, key_states_


def _forward_nemotron_natten_attention(
    attention_module: nn.Module,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    cumulative_seqlen: torch.Tensor,
    max_seqlen: int,
    rotary_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run one Nemotron self-attention block with NATTEN causal varlen attention."""
    batch_size, sequence_length, _ = hidden_states.shape
    if batch_size != 1:
        raise ValueError(f"NATTEN varlen requires packed batch size 1, got {batch_size}.")

    query_states = attention_module.q_proj(hidden_states)  # [1,T,Hq*D]
    query_states = query_states.view(
        batch_size,
        sequence_length,
        attention_module.num_heads,
        attention_module.head_dim,
    ).transpose(1, 2)  # [1,Hq,T,D]
    key_states = attention_module.k_proj(hidden_states)  # [1,T,Hkv*D]
    key_states = key_states.view(
        batch_size,
        sequence_length,
        attention_module.num_key_value_heads,
        attention_module.head_dim,
    ).transpose(1, 2)  # [1,Hkv,T,D]
    value_states = attention_module.v_proj(hidden_states)  # [1,T,Hkv*D]
    value_states = value_states.view(
        batch_size,
        sequence_length,
        attention_module.num_key_value_heads,
        attention_module.head_dim,
    ).transpose(1, 2)  # [1,Hkv,T,D]

    if rotary_embeddings is None:
        normalized_position_ids = position_ids.reshape(batch_size, sequence_length).long()  # [1,T]
        cosine, sine = attention_module.rotary_emb(
            value_states,
            normalized_position_ids,
        )  # each [1,1,T,D]
    else:
        cosine, sine = rotary_embeddings
    query_states_, key_states_ = _apply_nemotron_rotary_embeddings(
        query_states,
        key_states,
        cosine,
        sine,
    )  # [1,Hq,T,D], [1,Hkv,T,D]

    query_states_ = query_states_.transpose(1, 2).contiguous()  # [1,T,Hq,D]
    key_states_ = key_states_.transpose(1, 2).contiguous()  # [1,T,Hkv,D]
    value_states = value_states.transpose(1, 2).contiguous()  # [1,T,Hkv,D]
    attention_output = i4_attention(
        query=query_states_,
        key=key_states_,
        value=value_states,
        is_causal=True,
        causal_type=CausalType.DontCare,
        cumulative_seqlen_Q=cumulative_seqlen,
        cumulative_seqlen_KV=cumulative_seqlen,
        max_seqlen_Q=max_seqlen,
        max_seqlen_KV=max_seqlen,
        backend=PACKED_ATTENTION_BACKEND_NATTEN,
    )
    if not isinstance(attention_output, torch.Tensor):
        raise TypeError("NATTEN attention unexpectedly returned log-sum-exp output.")
    attention_output = attention_output.reshape(batch_size, sequence_length, attention_module.hidden_size)  # [1,T,D]
    projected_output = attention_module.o_proj(attention_output)  # [1,T,D]
    return projected_output


def _repeat_nemotron_key_value_states(
    key_value_states: torch.Tensor,
    num_repeats: int,
) -> torch.Tensor:  # key_value_states: [B,Hkv,T,D], returns: [B,Hq,T,D]
    """Repeat grouped-query key/value heads using Nemotron's native layout."""
    if num_repeats <= 0:
        raise ValueError(f"Nemotron key/value head repeat count must be positive, got {num_repeats}.")
    if num_repeats == 1:
        return key_value_states
    batch_size, num_key_value_heads, sequence_length, head_dim = key_value_states.shape
    expanded_states = key_value_states[:, :, None, :, :].expand(
        batch_size,
        num_key_value_heads,
        num_repeats,
        sequence_length,
        head_dim,
    )  # [B,Hkv,G,T,D]
    return expanded_states.reshape(
        batch_size,
        num_key_value_heads * num_repeats,
        sequence_length,
        head_dim,
    )  # [B,Hq,T,D]


def _forward_nemotron_mrope_sdpa_attention(
    attention_module: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    rotary_embeddings: tuple[torch.Tensor, torch.Tensor],
    past_key_value: tuple[torch.Tensor, torch.Tensor] | None,
    use_cache: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Run non-packed Nemotron attention with mRoPE and the native tuple cache.

    Args:
        attention_module: Nemotron grouped-query attention module.
        hidden_states: Current-token hidden states with shape ``[B,T,D]``.
        attention_mask: Optional key mask with shape ``[B,Tkv]``.
        rotary_embeddings: Cosine and sine tensors, each with shape ``[B,1,T,Dh]``.
        past_key_value: Optional key/value cache tensors, each with shape ``[B,Hkv,Tpast,Dh]``.
        use_cache: Whether to return the extended key/value cache.

    Returns:
        Attention output with shape ``[B,T,D]`` and the optional extended cache.
    """
    batch_size, query_length, _ = hidden_states.shape
    query_states = attention_module.q_proj(hidden_states)  # [B,T,Hq*D]
    query_states = query_states.view(
        batch_size,
        query_length,
        attention_module.num_heads,
        attention_module.head_dim,
    ).transpose(1, 2)  # [B,Hq,T,D]
    key_states = attention_module.k_proj(hidden_states)  # [B,T,Hkv*D]
    key_states = key_states.view(
        batch_size,
        query_length,
        attention_module.num_key_value_heads,
        attention_module.head_dim,
    ).transpose(1, 2)  # [B,Hkv,T,D]
    value_states = attention_module.v_proj(hidden_states)  # [B,T,Hkv*D]
    value_states = value_states.view(
        batch_size,
        query_length,
        attention_module.num_key_value_heads,
        attention_module.head_dim,
    ).transpose(1, 2)  # [B,Hkv,T,D]
    cosine, sine = rotary_embeddings  # each [B,1,T,Dh]
    query_states_, key_states_ = _apply_nemotron_rotary_embeddings(
        query_states,
        key_states,
        cosine,
        sine,
    )  # [B,Hq,T,D], [B,Hkv,T,D]

    if past_key_value is not None:
        if len(past_key_value) != 2 or not all(isinstance(state, torch.Tensor) for state in past_key_value):
            raise TypeError("Nemotron mRoPE cache entries must be (key, value) tensor pairs.")
        past_key_states, past_value_states = past_key_value  # each [B,Hkv,Tpast,Dh]
        expected_cache_prefix = (batch_size, attention_module.num_key_value_heads)
        if (
            past_key_states.ndim != 4
            or past_value_states.shape != past_key_states.shape
            or tuple(past_key_states.shape[:2]) != expected_cache_prefix
            or past_key_states.shape[-1] != attention_module.head_dim
        ):
            raise ValueError(
                "Nemotron mRoPE cache tensors must share shape [B,Hkv,T,D], got "
                f"{tuple(past_key_states.shape)} and {tuple(past_value_states.shape)}."
            )
        key_states_ = torch.cat([past_key_states, key_states_], dim=2)  # [B,Hkv,Tkv,D]
        value_states = torch.cat([past_value_states, value_states], dim=2)  # [B,Hkv,Tkv,D]

    present_key_value = (key_states_, value_states) if use_cache else None  # optional each [B,Hkv,Tkv,Dh]
    num_key_value_groups = attention_module.num_heads // attention_module.num_key_value_heads
    key_states_for_attention = _repeat_nemotron_key_value_states(
        key_states_,
        num_key_value_groups,
    )  # [B,Hq,Tkv,D]
    value_states_for_attention = _repeat_nemotron_key_value_states(
        value_states,
        num_key_value_groups,
    )  # [B,Hq,Tkv,D]
    key_value_length = key_states_for_attention.shape[-2]

    resolved_attention_mask: torch.Tensor | None = None
    if attention_mask is not None:
        expected_mask_shape = (batch_size, key_value_length)
        if tuple(attention_mask.shape) != expected_mask_shape:
            raise ValueError(
                f"Nemotron mRoPE attention_mask must have shape {expected_mask_shape}, "
                f"got {tuple(attention_mask.shape)}."
            )
        resolved_attention_mask = attention_mask.to(
            device=hidden_states.device,
            dtype=torch.bool,
        )[:, None, None, :]  # [B,1,1,Tkv]
    needs_explicit_causal_mask = query_length > 1 and (
        resolved_attention_mask is not None or key_value_length != query_length
    )
    if needs_explicit_causal_mask:
        causal_mask = torch.ones(
            query_length,
            key_value_length,
            device=hidden_states.device,
            dtype=torch.bool,
        )  # [T,Tkv]
        causal_mask = torch.tril(causal_mask, diagonal=key_value_length - query_length)  # [T,Tkv]
        expanded_causal_mask = causal_mask[None, None, :, :]  # [1,1,T,Tkv]
        resolved_attention_mask = (
            expanded_causal_mask if resolved_attention_mask is None else resolved_attention_mask & expanded_causal_mask
        )  # [B|1,1,T,Tkv]

    attention_output = F.scaled_dot_product_attention(
        query_states_,
        key_states_for_attention,
        value_states_for_attention,
        attn_mask=resolved_attention_mask,
        dropout_p=0.0,
        is_causal=resolved_attention_mask is None and query_length > 1,
    )  # [B,Hq,T,D]
    attention_output = attention_output.transpose(1, 2).contiguous()  # [B,T,Hq,D]
    attention_output = attention_output.reshape(
        batch_size,
        query_length,
        attention_module.hidden_size,
    )  # [B,T,D]
    projected_output = attention_module.o_proj(attention_output)  # [B,T,D]
    return projected_output, present_key_value


def _forward_nemotron_mrope_sdpa_decoder_layer(
    decoder_layer: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    rotary_embeddings: tuple[torch.Tensor, torch.Tensor],
    past_key_value: tuple[torch.Tensor, torch.Tensor] | None,
    use_cache: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Run one non-packed Nemotron layer with explicit mRoPE attention.

    Args:
        decoder_layer: Nemotron decoder layer.
        hidden_states: Current-token hidden states with shape ``[B,T,D]``.
        attention_mask: Optional key mask with shape ``[B,Tkv]``.
        rotary_embeddings: Cosine and sine tensors, each with shape ``[B,1,T,Dh]``.
        past_key_value: Optional key/value cache tensors, each with shape ``[B,Hkv,Tpast,Dh]``.
        use_cache: Whether to return the extended key/value cache.

    Returns:
        Decoder hidden states with shape ``[B,T,D]`` and the optional extended cache.
    """
    residual = hidden_states  # [B,T,D]
    normalized_hidden_states = decoder_layer.input_layernorm(hidden_states)  # [B,T,D]
    attention_output, present_key_value = _forward_nemotron_mrope_sdpa_attention(
        decoder_layer.self_attn,
        normalized_hidden_states,
        attention_mask,
        rotary_embeddings,
        past_key_value,
        use_cache,
    )  # [B,T,D], optional ([B,Hkv,Tkv,D], [B,Hkv,Tkv,D])
    hidden_states = residual + attention_output  # [B,T,D]
    hidden_states = _forward_nemotron_mlp_sublayer(decoder_layer, hidden_states)  # [B,T,D]
    return hidden_states, present_key_value


def _forward_nemotron_natten_attention_sublayer(
    decoder_layer: nn.Module,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    cumulative_seqlen: torch.Tensor,
    max_seqlen: int,
    rotary_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run the residual NATTEN attention sublayer of one Nemotron decoder layer."""
    residual = hidden_states  # [1,T,D]
    normalized_hidden_states = decoder_layer.input_layernorm(hidden_states)  # [1,T,D]
    attention_output = _forward_nemotron_natten_attention(
        decoder_layer.self_attn,
        normalized_hidden_states,
        position_ids,
        cumulative_seqlen,
        max_seqlen,
        rotary_embeddings,
    )  # [1,T,D]
    return residual + attention_output  # [1,T,D]


def _forward_nemotron_mlp_sublayer(
    decoder_layer: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Run the residual MLP sublayer of one Nemotron decoder layer."""
    residual = hidden_states  # [1,T,D]
    normalized_hidden_states = decoder_layer.post_attention_layernorm(hidden_states)  # [1,T,D]
    mlp_output = decoder_layer.mlp(normalized_hidden_states)  # [1,T,D]
    return residual + mlp_output  # [1,T,D]


def _forward_nemotron_natten_decoder_layer(
    decoder_layer: nn.Module,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    cumulative_seqlen: torch.Tensor,
    max_seqlen: int,
    rotary_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run one remote-code Nemotron layer while replacing only self-attention."""
    hidden_states = _forward_nemotron_natten_attention_sublayer(
        decoder_layer,
        hidden_states,
        position_ids,
        cumulative_seqlen,
        max_seqlen,
        rotary_embeddings,
    )  # [1,T,D]

    return _forward_nemotron_mlp_sublayer(decoder_layer, hidden_states)  # [1,T,D]


@dataclass(frozen=True)
class TextDecoderFamilySpec:
    """Static configuration for one supported text decoder family."""

    family: str
    default_model_name: str
    pad_token_id: int
    eos_token_ids: tuple[int, ...]
    vision_start_token_id: int
    vision_end_token_id: int
    vision_pad_token_id: int
    distinct_image_pad_token_id: int | None = None
    distinct_video_pad_token_id: int | None = None
    suppress_token_ids: tuple[int, ...] = ()
    trust_remote_code: bool = True
    supports_inputs_embeds_forward: bool = True
    supports_inputs_embeds_generate: bool = True
    supports_cache_position: bool = True


QWEN3_SPEC = TextDecoderFamilySpec(
    family="qwen3",
    default_model_name="Qwen/Qwen3-0.6B",
    pad_token_id=QWEN3_PAD_TOKEN_ID,
    eos_token_ids=(QWEN3_IM_END_TOKEN_ID,),
    vision_start_token_id=QWEN3_VISION_START_TOKEN_ID,
    vision_end_token_id=QWEN3_VISION_END_TOKEN_ID,
    vision_pad_token_id=QWEN3_VISION_PAD_TOKEN_ID,
    distinct_image_pad_token_id=QWEN3_VISION_PAD_TOKEN_ID,
    distinct_video_pad_token_id=QWEN3_VIDEO_PAD_TOKEN_ID,
    suppress_token_ids=(QWEN3_THINK_START_TOKEN_ID,),
)
NEMOTRON_2B_SPEC = TextDecoderFamilySpec(
    family="nemotron_2b",
    default_model_name="",
    pad_token_id=NEMOTRON_2B_PAD_TOKEN_ID,
    eos_token_ids=(NEMOTRON_2B_EOS_TOKEN_ID,),
    vision_start_token_id=NEMOTRON_2B_VISION_START_TOKEN_ID,
    vision_end_token_id=NEMOTRON_2B_VISION_END_TOKEN_ID,
    vision_pad_token_id=NEMOTRON_2B_VISION_PAD_TOKEN_ID,
    distinct_image_pad_token_id=NEMOTRON_2B_IMAGE_PAD_TOKEN_ID,
    distinct_video_pad_token_id=NEMOTRON_2B_VIDEO_PAD_TOKEN_ID,
    trust_remote_code=True,
    supports_inputs_embeds_forward=False,
    supports_inputs_embeds_generate=False,
    supports_cache_position=False,
)


TEXT_DECODER_FAMILY_SPECS: dict[str, TextDecoderFamilySpec] = {
    QWEN3_SPEC.family: QWEN3_SPEC,
    NEMOTRON_2B_SPEC.family: NEMOTRON_2B_SPEC,
}


def _forward_nemotron_native_rms_norm(
    rms_norm: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:  # hidden_states: [B,T,D], returns: [B,T,D]
    """Run native RMSNorm while retaining Nemotron's cast-before-affine ordering."""
    normalized_shape = tuple(rms_norm.weight.shape)  # type: ignore[attr-defined]
    normalized_hidden_states = F.rms_norm(
        hidden_states,
        normalized_shape=normalized_shape,
        weight=None,
        eps=float(rms_norm.variance_epsilon),  # type: ignore[attr-defined]
    )  # [B,T,D]
    return rms_norm.weight * normalized_hidden_states  # type: ignore[attr-defined]  # [B,T,D]


def infer_text_decoder_family(model_name: str) -> str:
    """Infer the decoder family from a HuggingFace model name."""
    model_name_lower = model_name.lower()
    if "nemotron" in model_name_lower:
        return NEMOTRON_2B_SPEC.family
    return QWEN3_SPEC.family


def get_text_decoder_family_spec(
    family: str | None = None,
    model_name: str | None = None,
) -> TextDecoderFamilySpec:
    """Resolve one supported text decoder family specification."""
    resolved_family = family or infer_text_decoder_family(model_name or QWEN3_SPEC.default_model_name)
    if resolved_family not in TEXT_DECODER_FAMILY_SPECS:
        raise ValueError(f"Unsupported text decoder family: {resolved_family}")
    return TEXT_DECODER_FAMILY_SPECS[resolved_family]


class ImagePositionEmbeddings(nn.Module):
    """Learnable position embeddings added per coordinate dimension.

    For the text decoder, we use coord_dim=2 for (H, W) after spatial merging.
    Each dimension has its own embedding table; embeddings are summed and added to features.

    Args:
        hidden_size: Feature dimension (must match input features).
        max_position: Maximum coordinate value in any dimension.
        coord_dim: Number of coordinate dimensions (default 2 for H, W).
    """

    def __init__(self, hidden_size: int, max_position: int = 128, coord_dim: int = 2) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.max_position = max_position
        self.coord_dim = coord_dim

        self.position_embeddings = nn.ModuleList([nn.Embedding(max_position, hidden_size) for _ in range(coord_dim)])
        for emb in self.position_embeddings:
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)

    def forward(self, features: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Add position embeddings to features.

        Args:
            features: [N, hidden_size] feature tensor.
            coords: [N, coord_dim] integer coordinates, each in [0, max_position).

        Returns:
            [N, hidden_size] features with position embeddings added.
        """
        pos_emb = torch.zeros_like(features)
        for dim in range(self.coord_dim):
            positions = coords[:, dim].long().clamp(0, self.max_position - 1)
            pos_emb = pos_emb + self.position_embeddings[dim](positions)
        return features + pos_emb


class SpatialPatchMerger(nn.Module):
    """Qwen3VL-style spatial patch merger for reducing visual tokens before LLM.

    Merges spatial patches by:
    1. Grouping tokens into merge_size x merge_size windows by (H, W) coordinates
    2. Concatenating features within each window (preserves all information)
    3. Projecting through a 2-layer MLP to the LLM hidden size

    Reduces token count by merge_size^2 (e.g., 4x for 2x2 merging).

    Design notes vs reference qwen_text_decoder.py:
    - Vectorized scatter instead of Python for-loop for placing features into windows.
      The reference iterates per-token which is O(N) Python ops; we use advanced indexing.
    - Properly segments by (batch/segment, T) to support video frames.

    Args:
        input_hidden_size: Encoder output dim (e.g., 1152 for SigLIP2 SO400M).
        out_hidden_size: LLM hidden dim (e.g., 896 for Qwen3-0.6B, read from model config).
        spatial_merge_size: Window size (default 2 for 2x2 merging).
        intermediate_hidden_size: Optional MLP intermediate width. Defaults to
            the concatenated post-merge width for backward compatibility.
    """

    def __init__(
        self,
        input_hidden_size: int = 1152,
        out_hidden_size: int = 896,
        spatial_merge_size: int = 2,
        intermediate_hidden_size: int | None = None,
    ) -> None:
        super().__init__()
        self.input_hidden_size: int = input_hidden_size
        self.out_hidden_size: int = out_hidden_size
        self.spatial_merge_size: int = spatial_merge_size
        self.merged_hidden_size: int = input_hidden_size * (spatial_merge_size**2)
        resolved_intermediate_hidden_size = (
            self.merged_hidden_size if intermediate_hidden_size is None else intermediate_hidden_size
        )
        if (
            isinstance(resolved_intermediate_hidden_size, bool)
            or not isinstance(resolved_intermediate_hidden_size, int)
            or resolved_intermediate_hidden_size <= 0
        ):
            raise ValueError(
                "SpatialPatchMerger intermediate_hidden_size must be a positive integer, "
                f"got {intermediate_hidden_size!r}."
            )
        self.intermediate_hidden_size: int = resolved_intermediate_hidden_size

        # Pre-merge LayerNorm on input features
        self.norm: nn.LayerNorm = nn.LayerNorm(input_hidden_size, eps=1e-6)
        # 2-layer MLP: concat_dim -> intermediate_dim (GELU) -> out_hidden_size
        self.linear_fc1: nn.Linear = nn.Linear(self.merged_hidden_size, self.intermediate_hidden_size)
        self.act_fn: nn.GELU = nn.GELU()
        self.linear_fc2: nn.Linear = nn.Linear(self.intermediate_hidden_size, out_hidden_size)

    def forward(
        self,
        feats: torch.Tensor,
        coords: torch.Tensor,
        layout: list[slice] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[slice] | None]:
        """Merge spatial patches and project to LLM hidden size.

        Args:
            feats: [N, input_hidden_size] token features.
            coords: [N, 4] as (T, H, W, Z) or [N, 5] as (batch/seg, T, H, W, Z).
            layout: Optional batch layout slices from SparseTensor.

        Returns:
            merged_feats: [N', out_hidden_size] where N' ~ N / merge_size^2.
            merged_coords: [N', coord_dims] with scaled H, W.
            new_layout: Updated layout slices.
        """
        if feats.shape[0] == 0:
            empty = torch.zeros(0, self.out_hidden_size, device=feats.device, dtype=feats.dtype)
            return empty, coords, layout

        merge_size = self.spatial_merge_size
        device = feats.device
        orig_dtype = feats.dtype

        # LayerNorm in float32 for numerical stability, cast back
        feats = F.layer_norm(
            feats.float(),
            self.norm.normalized_shape,
            self.norm.weight.float() if self.norm.weight is not None else None,
            self.norm.bias.float() if self.norm.bias is not None else None,
            self.norm.eps,
        ).to(orig_dtype)

        coords_int = coords.long()
        has_segment_dim = coords_int.shape[1] == 5

        if has_segment_dim:
            seg_col, t_col, h_col, w_col, z_col = 0, 1, 2, 3, 4
        else:
            # 4-dim: T serves as segment indicator
            seg_col, t_col, h_col, w_col, z_col = 0, 0, 1, 2, 3

        # Iterate over unique segment values. For images (T=0 always), this
        # gives one group per batch element. For video, different T frames
        # within the same segment share the same seg_col value (the batch idx),
        # so they are merged together spatially — which is correct since spatial
        # merging operates on (H, W) within a frame, and all frames of one image
        # in a packed sample share the same segment_id.
        segment_indices = coords_int[:, seg_col].unique(sorted=True)

        merged_feats_list = []
        merged_coords_list = []
        new_layout = [] if layout is not None else None
        current_offset = 0

        for seg_idx in segment_indices:
            seg_mask = coords_int[:, seg_col] == seg_idx
            seg_feats = feats[seg_mask]
            seg_coords = coords_int[seg_mask]

            h_coords = seg_coords[:, h_col]
            w_coords = seg_coords[:, w_col]

            # Compute merged position and local position within window
            merged_h = h_coords // merge_size
            merged_w = w_coords // merge_size
            local_h = h_coords % merge_size
            local_w = w_coords % merge_size
            local_idx = local_h * merge_size + local_w  # 0..merge_size^2-1

            # Include T in merge keys so patches from different frames are never merged.
            t_coords = seg_coords[:, t_col]
            max_merged_w = (w_coords.max().item() // merge_size) + 1
            max_merged_h = (h_coords.max().item() // merge_size) + 1
            merge_keys = t_coords * (max_merged_h * max_merged_w) + merged_h * max_merged_w + merged_w

            unique_keys, inverse_indices = merge_keys.unique(sorted=True, return_inverse=True)
            num_merged = unique_keys.shape[0]

            # Allocate [num_merged, merge_size^2, input_hidden_size]
            merged_seg_feats = torch.zeros(
                num_merged,
                merge_size * merge_size,
                self.input_hidden_size,
                device=device,
                dtype=orig_dtype,
            )
            # Vectorized scatter: O(1) GPU ops instead of O(N) Python loop.
            # Each token at (inverse_indices[i], local_idx[i]) gets seg_feats[i].
            merged_seg_feats[inverse_indices, local_idx] = seg_feats

            # Flatten: [num_merged, merge_size^2 * input_hidden_size]
            merged_seg_feats = merged_seg_feats.view(num_merged, self.merged_hidden_size)
            merged_feats_list.append(merged_seg_feats)

            # Build merged coordinates (recover T, H, W from flattened key)
            hw_size = max_merged_h * max_merged_w
            merged_t_coords = unique_keys // hw_size
            merged_h_coords = (unique_keys % hw_size) // max_merged_w
            merged_w_coords = (unique_keys % hw_size) % max_merged_w
            z_coord = seg_coords[0, z_col]

            if has_segment_dim:
                merged_seg_coords = torch.stack(
                    [
                        seg_idx.expand(num_merged),
                        merged_t_coords,
                        merged_h_coords,
                        merged_w_coords,
                        z_coord.expand(num_merged),
                    ],
                    dim=1,
                )
            else:
                merged_seg_coords = torch.stack(
                    [
                        merged_t_coords,
                        merged_h_coords,
                        merged_w_coords,
                        z_coord.expand(num_merged),
                    ],
                    dim=1,
                )

            merged_coords_list.append(merged_seg_coords)

            if new_layout is not None:
                new_layout.append(slice(current_offset, current_offset + num_merged))
                current_offset += num_merged

        merged_feats = cat_with_bounded_inputs(merged_feats_list, dim=0)
        merged_coords = cat_with_bounded_inputs(merged_coords_list, dim=0)

        # MLP projection: merged_hidden_size -> out_hidden_size
        merged_feats = self.linear_fc2(self.act_fn(self.linear_fc1(merged_feats)))  # [N',D_out]

        return merged_feats, merged_coords, new_layout


# Preserve the original method docstring literals during relocation.
# fmt: off
def _get_visual_placeholder_mask(
    self,
    input_ids: torch.Tensor,
) -> torch.Tensor:  # input_ids: [B,S], returns: [B,S]
    """Return the union of configured image and video placeholder positions."""
    visual_placeholder_mask = torch.zeros_like(input_ids, dtype=torch.bool)  # [B,S]
    for token_id in self.visual_token_ids:
        visual_placeholder_mask |= input_ids == token_id  # [B,S]
    return visual_placeholder_mask


def _add_image_position_embeddings(
    self,
    image_features: torch.Tensor,
    image_coords: torch.Tensor,
) -> torch.Tensor:  # image_features: [N,D], image_coords: [N,4|5], returns: [N,D]
    """Apply the optional legacy post-projector 2D position embedding."""
    if self.image_pos_embed is None:
        return image_features
    if image_coords.shape[1] == 5:
        coords_2d = image_coords[:, 2:4]  # [N,5] -> [N,2] (H, W)
    else:
        coords_2d = image_coords[:, 1:3]  # [N,4] -> [N,2] (H, W)
    return self.image_pos_embed(features=image_features, coords=coords_2d)  # [N,D]


def _get_eos_token_ids(self) -> tuple[int, ...]:
    """Resolve all EOS token IDs used for generation and bookkeeping."""
    eos_token_id = getattr(self.lm_config, "eos_token_id", None)
    if isinstance(eos_token_id, list):
        return tuple(int(token_id) for token_id in eos_token_id)
    if eos_token_id is None:
        return self.spec.eos_token_ids
    return (int(eos_token_id),)


def _embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
    """Embed token IDs using the model's input embedding module."""
    text_embeds = self.text_decoder.get_input_embeddings()(input_ids)
    # Embedding lookups are not an autocast op, so FP32 embedding weights hand back an
    # FP32 sequence. Stage it in the compute dtype instead: everything merged into it
    # (image features, masks) follows this dtype, so leaving it FP32 would widen the
    # whole decoder residual stream.
    return text_embeds.to(activation_dtype(text_embeds.dtype))


def _forward_nemotron_natten_from_embeddings(
    self,
    text_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    cumulative_seqlen: torch.Tensor,
    max_seqlen: int,
) -> SimpleNamespace:
    """Run packed Nemotron layers with NATTEN varlen self-attention."""
    if self.spec.family != NEMOTRON_2B_SPEC.family:
        raise ValueError("NATTEN packed attention currently supports only the Nemotron 2B text decoder.")
    if text_embeds.shape[0] != 1:
        raise ValueError(f"NATTEN varlen requires packed batch size 1, got {text_embeds.shape[0]}.")
    if cumulative_seqlen.dtype != torch.int32:
        raise ValueError(f"NATTEN cumulative sequence lengths must be int32, got {cumulative_seqlen.dtype}.")

    hidden_states = text_embeds  # [1,T,D]
    decoder_layers = self.text_decoder.model.layers
    if not decoder_layers:
        raise ValueError("NATTEN packed attention requires at least one Nemotron decoder layer.")
    first_attention = decoder_layers[0].self_attn
    rotary_reference = hidden_states.new_empty(
        (
            hidden_states.shape[0],
            first_attention.num_key_value_heads,
            0,
            first_attention.head_dim,
        )
    )  # [1,Hkv,0,D]
    if position_ids.ndim == 2:
        normalized_position_ids = position_ids.reshape(
            hidden_states.shape[0],
            hidden_states.shape[1],
        ).long()  # [1,T]
        rotary_embeddings = first_attention.rotary_emb(
            rotary_reference,
            normalized_position_ids,
        )  # each [1,1,T,D]
    elif (
        position_ids.ndim == 3
        and position_ids.shape[0] == 3
        and position_ids.shape[1] == hidden_states.shape[0]
        and position_ids.shape[2] == hidden_states.shape[1]
    ):
        inv_freq = getattr(first_attention.rotary_emb, "inv_freq", None)  # [Dh/2] or None
        if not isinstance(inv_freq, torch.Tensor):
            raise TypeError("Nemotron mRoPE requires the decoder rotary module's inv_freq tensor.")
        rotary_embeddings = build_nemotron_mrope_rotary_embeddings(
            inv_freq=inv_freq,
            position_ids=position_ids,
            reference=rotary_reference,
            mrope_section=NEMOTRON_2B_MROPE_SECTION,
        )  # each [1,1,T,D]
    else:
        raise ValueError(
            "NATTEN position_ids must have shape [1,T] for RoPE or [3,1,T] for mRoPE, "
            f"got {tuple(position_ids.shape)}."
        )
    use_manual_gradient_checkpointing = (
        self._manual_gradient_checkpointing_enabled and self.training and hidden_states.requires_grad
    )
    for decoder_layer in decoder_layers:
        if use_manual_gradient_checkpointing:
            if self.gradient_checkpoint_scope == TEXT_DECODER_CHECKPOINT_SCOPE_MLP_ONLY:
                hidden_states = _forward_nemotron_natten_attention_sublayer(
                    decoder_layer,
                    hidden_states,
                    position_ids,
                    cumulative_seqlen,
                    max_seqlen,
                    rotary_embeddings,
                )  # [1,T,D]

                def _mlp_forward(
                    layer_hidden_states: torch.Tensor,
                    layer_module: nn.Module = decoder_layer,
                ) -> torch.Tensor:
                    return _forward_nemotron_mlp_sublayer(layer_module, layer_hidden_states)  # [1,T,D]

                hidden_states = torch.utils.checkpoint.checkpoint(
                    _mlp_forward,
                    hidden_states,
                    preserve_rng_state=True,
                    use_reentrant=False,
                )  # [1,T,D]
            else:

                def _layer_forward(
                    layer_hidden_states: torch.Tensor,
                    layer_module: nn.Module = decoder_layer,
                ) -> torch.Tensor:
                    return _forward_nemotron_natten_decoder_layer(
                        layer_module,
                        layer_hidden_states,
                        position_ids,
                        cumulative_seqlen,
                        max_seqlen,
                        rotary_embeddings,
                    )  # [1,T,D]

                hidden_states = torch.utils.checkpoint.checkpoint(
                    _layer_forward,
                    hidden_states,
                    preserve_rng_state=True,
                    use_reentrant=False,
                )  # [1,T,D]
        else:
            hidden_states = _forward_nemotron_natten_decoder_layer(
                decoder_layer,
                hidden_states,
                position_ids,
                cumulative_seqlen,
                max_seqlen,
                rotary_embeddings,
            )  # [1,T,D]

    hidden_states = self.text_decoder.model.norm(hidden_states)  # [1,T,D]
    return SimpleNamespace(last_hidden_state=hidden_states, past_key_values=None)


def _forward_nemotron_mrope_from_embeddings(
    self,
    text_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    past_key_values: Any | None,
    use_cache: bool,
) -> SimpleNamespace:
    """Run non-packed mRoPE for validation and cached generation.

        Args:
            text_embeds: Current-token embeddings with shape ``[B,T,D]``.
            attention_mask: Optional key mask with shape ``[B,Tkv]``.
            position_ids: Current-token multimodal positions with shape ``[3,B,T]``.
            past_key_values: Optional per-layer key/value caches.
            use_cache: Whether to return extended per-layer caches.

        Returns:
            Decoder hidden states with shape ``[B,T,D]`` and optional caches.
        """
    if self.spec.family != NEMOTRON_2B_SPEC.family:
        raise ValueError("Multimodal RoPE currently supports only the Nemotron 2B text decoder.")
    expected_position_shape = (3, text_embeds.shape[0], text_embeds.shape[1])
    if tuple(position_ids.shape) != expected_position_shape:
        raise ValueError(
            f"Non-packed multimodal RoPE position_ids must have shape {expected_position_shape}, "
            f"got {tuple(position_ids.shape)}."
        )
    if self.training and torch.is_grad_enabled():
        raise RuntimeError("Non-packed mRoPE training is disabled; training must use packed NATTEN metadata.")

    hidden_states = text_embeds  # [B,T,D]
    decoder_layers = self.text_decoder.model.layers
    if not decoder_layers:
        raise ValueError("Multimodal RoPE requires at least one Nemotron decoder layer.")
    if past_key_values is not None and len(past_key_values) != len(decoder_layers):
        raise ValueError(f"Nemotron mRoPE expected {len(decoder_layers)} layer caches, got {len(past_key_values)}.")

    first_attention = decoder_layers[0].self_attn
    rotary_reference = hidden_states.new_empty(
        (
            hidden_states.shape[0],
            first_attention.num_key_value_heads,
            0,
            first_attention.head_dim,
        )
    )  # [B,Hkv,0,D]
    inv_freq = getattr(first_attention.rotary_emb, "inv_freq", None)  # [Dh/2] or None
    if not isinstance(inv_freq, torch.Tensor):
        raise TypeError("Nemotron mRoPE requires the decoder rotary module's inv_freq tensor.")
    rotary_embeddings = build_nemotron_mrope_rotary_embeddings(
        inv_freq=inv_freq,
        position_ids=position_ids,
        reference=rotary_reference,
        mrope_section=NEMOTRON_2B_MROPE_SECTION,
    )  # each [B,1,T,D]

    hidden_padding_mask = None
    if attention_mask is not None and tuple(attention_mask.shape) == tuple(hidden_states.shape[:2]):
        hidden_padding_mask = attention_mask.to(
            device=hidden_states.device,
            dtype=torch.bool,
        )  # [B,T]
    next_decoder_cache: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = (
        () if use_cache else None
    )  # optional L x each [B,Hkv,Tkv,D]
    for layer_index, decoder_layer in enumerate(decoder_layers):
        layer_past = (
            past_key_values[layer_index] if past_key_values is not None else None
        )  # optional each [B,Hkv,Tpast,D]
        hidden_states, layer_cache = _forward_nemotron_mrope_sdpa_decoder_layer(
            decoder_layer=decoder_layer,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            rotary_embeddings=rotary_embeddings,
            past_key_value=layer_past,
            use_cache=use_cache,
        )  # [B,T,D], optional ([B,Hkv,Tkv,D], [B,Hkv,Tkv,D])
        if hidden_padding_mask is not None:
            hidden_states = hidden_states.masked_fill(~hidden_padding_mask[:, :, None], 0)  # [B,T,D]
        if use_cache:
            if layer_cache is None or next_decoder_cache is None:
                raise RuntimeError("Nemotron mRoPE attention did not return a requested layer cache.")
            next_decoder_cache += (layer_cache,)  # L x each [B,Hkv,Tkv,Dh]

    hidden_states = self.text_decoder.model.norm(hidden_states)  # [B,T,D]
    return SimpleNamespace(last_hidden_state=hidden_states, past_key_values=next_decoder_cache)


def _forward_from_embeddings(
    self,
    text_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    cache_position: torch.Tensor | None = None,
    use_cache: bool = False,
    past_key_values: Any | None = None,
    packed_cumulative_seqlen: torch.Tensor | None = None,
    packed_max_seqlen: int | None = None,
) -> SimpleNamespace:
    """Run the LM from caller-provided token embeddings."""
    has_packed_cumulative_seqlen = packed_cumulative_seqlen is not None
    has_packed_max_seqlen = packed_max_seqlen is not None
    if has_packed_cumulative_seqlen != has_packed_max_seqlen:
        raise ValueError("packed_cumulative_seqlen and packed_max_seqlen must be provided together.")
    if self.position_embedding_mode == TEXT_DECODER_POSITION_EMBEDDING_MROPE:
        expected_position_shape = (3, text_embeds.shape[0], text_embeds.shape[1])
        if position_ids is None or tuple(position_ids.shape) != expected_position_shape:
            actual_position_shape = None if position_ids is None else tuple(position_ids.shape)
            raise ValueError(
                f"Multimodal RoPE position_ids must have shape {expected_position_shape}, "
                f"got {actual_position_shape}."
            )
    if has_packed_cumulative_seqlen:
        if self.packed_attention_backend != PACKED_ATTENTION_BACKEND_NATTEN:
            raise ValueError("Packed varlen metadata was provided without the NATTEN packed attention backend.")
        if attention_mask is not None or use_cache or past_key_values is not None:
            raise ValueError("NATTEN packed training does not support masks or KV-cache inputs.")
        if position_ids is None:
            raise ValueError("NATTEN packed attention requires per-token position IDs.")
        assert packed_cumulative_seqlen is not None
        assert packed_max_seqlen is not None
        return self._forward_nemotron_natten_from_embeddings(
            text_embeds=text_embeds,
            position_ids=position_ids,
            cumulative_seqlen=packed_cumulative_seqlen,
            max_seqlen=packed_max_seqlen,
        )
    if self.position_embedding_mode == TEXT_DECODER_POSITION_EMBEDDING_MROPE:
        assert position_ids is not None
        return self._forward_nemotron_mrope_from_embeddings(
            text_embeds=text_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

    if self.spec.supports_inputs_embeds_forward:
        model_kwargs: dict[str, Any] = {
            "inputs_embeds": text_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": use_cache,
            "return_dict": True,
        }
        if past_key_values is not None:
            model_kwargs["past_key_values"] = past_key_values
        if self.spec.supports_cache_position and cache_position is not None:
            model_kwargs["cache_position"] = cache_position
        return self.text_decoder.model(**model_kwargs)

    hidden_states = text_embeds
    next_decoder_cache = () if use_cache else None
    hidden_padding_mask = None
    if (
        attention_mask is not None
        and attention_mask.dim() == 2
        and attention_mask.shape[0] == hidden_states.shape[0]
        and attention_mask.shape[1] == hidden_states.shape[1]
    ):
        # The manual Nemotron path batches unequal packed segments. Keep
        # padded rows finite between layers so masked SDPA outputs cannot
        # poison later key/value projections.
        hidden_padding_mask = attention_mask.to(device=hidden_states.device, dtype=torch.bool)  # [B,T]
    use_manual_gradient_checkpointing = (
        self._manual_gradient_checkpointing_enabled
        and self.training
        and not use_cache
        and hidden_states.requires_grad
    )
    if (
        use_manual_gradient_checkpointing
        and self.gradient_checkpoint_scope == TEXT_DECODER_CHECKPOINT_SCOPE_MLP_ONLY
    ):
        raise RuntimeError("MLP-only text checkpointing requires packed NATTEN training metadata.")
    for idx, decoder_layer in enumerate(self.text_decoder.model.layers):
        layer_past = past_key_values[idx] if past_key_values is not None else None
        if use_manual_gradient_checkpointing:

            def _layer_forward(
                layer_hidden_states: torch.Tensor,
                layer_module: nn.Module = decoder_layer,
            ) -> torch.Tensor:
                layer_outputs = layer_module(
                    layer_hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=None,
                    use_cache=False,
                )
                return layer_outputs[0]

            hidden_states = torch.utils.checkpoint.checkpoint(
                _layer_forward,
                hidden_states,
                preserve_rng_state=True,
                use_reentrant=False,
            )
            if hidden_padding_mask is not None:
                hidden_states = hidden_states.masked_fill(~hidden_padding_mask[:, :, None], 0)  # [B,T,D]
        else:
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=layer_past,
                use_cache=use_cache,
            )
            hidden_states = layer_outputs[0]
            if hidden_padding_mask is not None:
                hidden_states = hidden_states.masked_fill(~hidden_padding_mask[:, :, None], 0)  # [B,T,D]
            if use_cache:
                next_decoder_cache += (layer_outputs[1],)

    hidden_states = self.text_decoder.model.norm(hidden_states)  # [B,T,D]
    return SimpleNamespace(last_hidden_state=hidden_states, past_key_values=next_decoder_cache)


def _lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Project decoder hidden states to token logits."""
    return self.text_decoder.lm_head(hidden_states)


def text_decoder_output_projection(self) -> nn.Module:
    """Return the LM head used by the chunked training loss."""
    return self.text_decoder.lm_head


def text_decoder_forward(
    self,
    input_ids: torch.Tensor,
    image_feats_tensor: torch.Tensor,
    image_coords: torch.Tensor,
    image_patch_indices: torch.Tensor,
    image_layout: list[slice] | None = None,
    segment_ids: torch.Tensor | None = None,
    return_hidden_states: bool = False,
) -> tuple[torch.Tensor, int]:
    """Forward pass: inject image features into text and run causal LM.

        When segment_ids are provided, SDPA reshapes the packed sequence into a
        padded per-segment batch, while NATTEN retains the packed layout and uses
        cumulative sequence offsets. Both paths provide segment-isolated causal attention.
        Position IDs reset per segment for correct RoPE.

        Args:
            input_ids: [B, S] text token IDs (with <|image_pad|> as placeholders).
            image_feats_tensor: [N, encoder_dim] raw encoder output features.
            image_coords: [N, 4 or 5] spatial coordinates.
            image_patch_indices: [N_pooled] flat indices into [B*S] sequence where
                merged image features should be inserted. The host collator validates
                and removes padding sentinels before device transfer.
            image_layout: Optional batch layout slices for the image features.
            segment_ids: [B, S] segment IDs for packed sequences. Values >= 0 indicate
                valid segments, -1 indicates padding. When provided, enables
                segment-isolated attention and per-segment position IDs.
            return_hidden_states: Return decoder hidden states instead of projecting
                the complete sequence to vocabulary logits. This is used by the
                chunked training loss to bound LM-head memory.

        Returns:
            Dense [B, S, vocab_size] logits, or [B, S, hidden_size] hidden
            states when ``return_hidden_states=True``.
            num_pooled_tokens: Number of image tokens after spatial merging.
        """
    image_features = image_feats_tensor
    current_coords = image_coords

    if len(image_features) > 0:
        # Spatial merging + MLP projection
        if self.spatial_merger is not None:
            image_features, current_coords, _ = self.spatial_merger(
                feats=image_features,
                coords=current_coords,
                layout=image_layout,
            )
        elif self.image_proj is not None:
            image_features = self.image_proj(image_features)

        image_features = self._add_image_position_embeddings(image_features, current_coords)  # [N',D]

    num_pooled_tokens = len(image_features)

    # Embed text tokens
    text_embeds = self._embed_input_ids(input_ids)  # [B, S, d]
    B, S, d = text_embeds.shape

    # The host collator validates exact placeholder/index coverage and removes
    # padding sentinels before tensors move to the accelerator.
    # Zero out vision placeholder positions, then insert real image features.
    vision_mask = (~self._get_visual_placeholder_mask(input_ids)).to(dtype=text_embeds.dtype)  # [B,S]
    text_embeds = text_embeds * vision_mask[:, :, None]  # [B,S,d]

    if image_patch_indices.ndim != 1:
        raise ValueError(
            f"Image patch indices must be one-dimensional, got shape {tuple(image_patch_indices.shape)}."
        )
    if (
        image_patch_indices.dtype == torch.bool
        or image_patch_indices.is_floating_point()
        or image_patch_indices.is_complex()
    ):
        raise TypeError(f"Image patch indices must use an integer dtype, got {image_patch_indices.dtype}.")
    if image_patch_indices.numel() != num_pooled_tokens:
        raise ValueError(
            "Image feature/index count mismatch: "
            f"got {num_pooled_tokens} pooled features and {image_patch_indices.numel()} indices."
        )
    multimodal_position_ids: torch.Tensor | None = None
    if self.position_embedding_mode == TEXT_DECODER_POSITION_EMBEDDING_MROPE:
        multimodal_position_ids = build_multimodal_rope_position_ids(
            input_ids=input_ids,
            image_patch_indices=image_patch_indices,
            image_coords=current_coords,
            segment_ids=segment_ids,
            pad_token_id=self.lm_config.pad_token_id,
            vision_token_id=self.visual_token_ids,
        )  # [3,B,S]
    if image_patch_indices.numel() > 0:
        insert_idx = image_patch_indices.to(device=input_ids.device, dtype=torch.long)  # [N]
        text_embeds_flat = text_embeds.reshape(B * S, d)  # [B*S,d]
        text_insert_idx = insert_idx.to(device=text_embeds.device)  # [N]
        text_embeds_flat[text_insert_idx] = image_features.to(text_embeds.dtype)  # [N,d]
        text_embeds = text_embeds_flat.reshape(B, S, d)  # [B,S,d]

    # Segment-aware forward pass for packed sequences
    if segment_ids is not None:
        if return_hidden_states:
            decoder_output = self._forward_packed(  # [B,S,D]
                text_embeds,
                segment_ids,
                return_hidden_states=True,
                position_ids=multimodal_position_ids,
            )
        else:
            decoder_output = self._forward_packed(  # [B,S,Vocab]
                text_embeds,
                segment_ids,
                position_ids=multimodal_position_ids,
            )
    else:
        if multimodal_position_ids is not None and return_hidden_states:
            decoder_output = self._forward_standard(  # [B,S,D]
                text_embeds,
                input_ids=input_ids,
                return_hidden_states=True,
                position_ids=multimodal_position_ids,
            )
        elif multimodal_position_ids is not None:
            decoder_output = self._forward_standard(  # [B,S,Vocab]
                text_embeds,
                input_ids=input_ids,
                position_ids=multimodal_position_ids,
            )
        elif return_hidden_states:
            decoder_output = self._forward_standard(  # [B,S,D]
                text_embeds,
                input_ids=input_ids,
                return_hidden_states=True,
            )
        else:
            decoder_output = self._forward_standard(  # [B,S,Vocab]
                text_embeds,
                input_ids=input_ids,
            )

    return decoder_output, num_pooled_tokens


def _forward_standard(
    self,
    text_embeds: torch.Tensor,
    input_ids: torch.Tensor | None = None,
    return_hidden_states: bool = False,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Standard forward pass without segment isolation.

        Args:
            text_embeds: Input embeddings with shape ``[B,S,D]``.
            input_ids: Optional token IDs with shape ``[B,S]``.
            return_hidden_states: Return hidden states instead of vocabulary logits.
            position_ids: Optional multimodal positions with shape ``[3,B,S]``.

        Returns:
            Hidden states or vocabulary logits with shape ``[B,S,D|Vocab]``.
        """
    effective_text_embeds = text_embeds
    original_seq_len = text_embeds.shape[1]
    effective_seq_len = original_seq_len
    attention_mask = None
    if input_ids is not None:
        pad_token_id = self.lm_config.pad_token_id
        if pad_token_id is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        else:
            attention_mask = (input_ids != pad_token_id).to(dtype=torch.long)
            valid_lengths = attention_mask.sum(dim=1)
            if valid_lengths.numel() > 0:
                # Caption/VQA batches are right padded. Trim the common trailing
                # padding tail so non-packed Nemotron runs do not forward the
                # entire fixed max_seq_len block through the decoder.
                effective_seq_len = max(int(valid_lengths.max().item()), 1)
                if effective_seq_len < original_seq_len:
                    effective_text_embeds = text_embeds[:, :effective_seq_len, :]
                    attention_mask = attention_mask[:, :effective_seq_len]

    cache_position = torch.arange(effective_seq_len, device=text_embeds.device)  # [T]
    if position_ids is None:
        effective_position_ids = cache_position.unsqueeze(0)  # [1,T]
    else:
        if tuple(position_ids.shape) != (3, text_embeds.shape[0], original_seq_len):
            raise ValueError(
                "Non-packed mRoPE position_ids must have shape "
                f"{(3, text_embeds.shape[0], original_seq_len)}, got {tuple(position_ids.shape)}."
            )
        effective_position_ids = position_ids[:, :, :effective_seq_len]  # [3,B,T]
    outputs = self._forward_from_embeddings(
        text_embeds=effective_text_embeds,
        attention_mask=attention_mask,
        position_ids=effective_position_ids,
        cache_position=cache_position,
        use_cache=False,
    )
    decoder_hidden_states = outputs.last_hidden_state  # [B,T,D]
    decoder_output = (
        decoder_hidden_states if return_hidden_states else self._lm_head(decoder_hidden_states)
    )  # [B,T,D|Vocab]
    if effective_seq_len == original_seq_len:
        return decoder_output

    pad_len = original_seq_len - effective_seq_len
    padded_output = decoder_output.new_zeros(  # [B,S-T,D|Vocab]
        decoder_output.shape[0],
        pad_len,
        decoder_output.shape[-1],
    )
    return torch.cat([decoder_output, padded_output], dim=1)  # [B,S,D|Vocab]


def _forward_packed(
    self,
    text_embeds: torch.Tensor,
    segment_ids: torch.Tensor,
    return_hidden_states: bool = False,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Segment-isolated forward pass for packed sequences.

        SDPA reshapes packed [B, S] into padded per-segment batches. NATTEN keeps
        valid tokens contiguous and uses cumulative sequence offsets. Position IDs
        reset per segment for correct RoPE in both paths.

        Args:
            text_embeds: [B, S, d] embeddings with image features already injected.
            segment_ids: [B, S] segment IDs (>=0 for valid, -1 for padding).
            position_ids: Optional mRoPE IDs with shape [3, B, S].

        Returns:
            Dense [B, S, vocab_size] logits, or [B, S, hidden_size] hidden
            states when ``return_hidden_states=True``.
        """
    B, S, d = text_embeds.shape
    device = text_embeds.device
    dtype = text_embeds.dtype
    if position_ids is not None:
        if position_ids.shape != (3, B, S):
            raise ValueError(f"Packed mRoPE position_ids must have shape {(3, B, S)}, got {position_ids.shape}.")
        if self.packed_attention_backend != PACKED_ATTENTION_BACKEND_NATTEN:
            raise ValueError("Packed mRoPE position IDs require the NATTEN packed attention backend.")

    # Process each batch element (typically B=1 for packed sequences)
    all_outputs: list[torch.Tensor] = []
    for b in range(B):
        seg_ids = segment_ids[b]  # [S]
        embeds = text_embeds[b]  # [S, d]

        # Find valid segments (>= 0)
        valid_indices = (seg_ids >= 0).nonzero(as_tuple=True)[0]
        if valid_indices.numel() == 0:
            # All padding — return zeros
            output_size = self.lm_config.hidden_size if return_hidden_states else self.lm_config.vocab_size
            all_outputs.append(torch.zeros(S, output_size, device=device, dtype=dtype))  # [S,D|Vocab]
            continue

        valid_seg_ids = seg_ids.index_select(0, valid_indices)
        valid_embeds = embeds.index_select(0, valid_indices)

        # Packed collate emits each segment as one contiguous run, so
        # unique_consecutive gives the per-segment lengths without
        # scalarizing each segment length back to Python.
        segment_values, seg_lengths = torch.unique_consecutive(valid_seg_ids, return_counts=True)
        if __debug__:
            unique_segment_count = int(valid_seg_ids.unique().numel())
            assert segment_values.numel() == unique_segment_count, (
                "Segment IDs must be contiguous within packed text decoder inputs"
            )
        num_segments = seg_lengths.numel()

        segment_starts = torch.cumsum(seg_lengths, dim=0) - seg_lengths  # [R]
        segment_positions = torch.arange(valid_indices.numel(), device=device, dtype=torch.long)  # [V]
        segment_positions = segment_positions - torch.repeat_interleave(segment_starts, seg_lengths)  # [V]
        valid_multimodal_position_ids = (
            position_ids[:, b].index_select(1, valid_indices) if position_ids is not None else None
        )  # [3,V] or None

        if self.packed_attention_backend == PACKED_ATTENTION_BACKEND_NATTEN:
            segment_lengths_int32 = seg_lengths.to(dtype=torch.int32)  # [R]
            zero_offset = torch.zeros(1, device=device, dtype=torch.int32)  # [1]
            cumulative_lengths = segment_lengths_int32.cumsum(dim=0, dtype=torch.int32)  # [R]
            cumulative_seqlen = torch.cat([zero_offset, cumulative_lengths], dim=0)  # [R+1]
            max_seqlen = int(seg_lengths.max().item())
            packed_embeds = valid_embeds.unsqueeze(0)  # [1,V,D]
            packed_position_ids = (
                valid_multimodal_position_ids.unsqueeze(1)
                if valid_multimodal_position_ids is not None
                else segment_positions.unsqueeze(0)
            )  # [3,1,V] or [1,V]
            outputs = self._forward_from_embeddings(
                text_embeds=packed_embeds,
                attention_mask=None,
                position_ids=packed_position_ids,
                use_cache=False,
                packed_cumulative_seqlen=cumulative_seqlen,
                packed_max_seqlen=max_seqlen,
            )
            valid_hidden_states = outputs.last_hidden_state  # [1,V,D]
            valid_output = (
                valid_hidden_states if return_hidden_states else self._lm_head(valid_hidden_states)
            )  # [1,V,D|Vocab]
            packed_output = valid_output.new_zeros((S, valid_output.shape[-1]))  # [S,D|Vocab]
            packed_output[valid_indices] = valid_output[0]  # [V,D|Vocab]
            all_outputs.append(packed_output)
            continue

        segment_rows = torch.repeat_interleave(
            torch.arange(num_segments, device=device, dtype=torch.long),
            seg_lengths,
        )  # [V]
        max_seg_len = int(seg_lengths.max().item())
        batch_embeds = torch.zeros(num_segments, max_seg_len, d, device=device, dtype=dtype)  # [R,T,D]
        batch_embeds[segment_rows, segment_positions] = valid_embeds  # [V,D]

        position_template = torch.arange(max_seg_len, device=device, dtype=torch.long)  # [T]
        batch_mask = (position_template.unsqueeze(0) < seg_lengths.unsqueeze(1)).to(dtype=torch.long)  # [R,T]
        batch_pos = position_template.unsqueeze(0).expand(num_segments, -1) * batch_mask  # [R,T]
        outputs = self._forward_from_embeddings(
            text_embeds=batch_embeds,
            attention_mask=batch_mask,
            position_ids=batch_pos,
            cache_position=position_template,
            use_cache=False,
        )
        segment_hidden_states = outputs.last_hidden_state  # [R,T,D]
        segment_output = (
            segment_hidden_states if return_hidden_states else self._lm_head(segment_hidden_states)
        )  # [R,T,D|Vocab]
        packed_output = segment_output.new_zeros((S, segment_output.shape[-1]))  # [S,D|Vocab]
        packed_output[valid_indices] = segment_output[segment_rows, segment_positions]  # [V,D|Vocab]
        all_outputs.append(packed_output)

    # Guard: empty batch (all samples skipped by collate) -> empty output tensor.
    if len(all_outputs) == 0:
        output_size = self.lm_config.hidden_size if return_hidden_states else self.lm_config.vocab_size
        return torch.zeros(0, S, output_size, device=device, dtype=dtype)  # [0,S,D|Vocab]
    return stack_with_bounded_inputs(all_outputs, dim=0)  # [B,S,D|Vocab]
# fmt: on

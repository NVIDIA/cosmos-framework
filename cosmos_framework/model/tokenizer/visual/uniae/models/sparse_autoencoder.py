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

"""Sparse Autoencoder for image/video tokenization.

This module provides:
    - DiagonalGaussianDistribution: VAE latent distribution
    - SparseTransformerBase: Base transformer class for encoder/decoder
    - Encoder: Vision transformer encoder with pretrained weight loading
    - Decoder: Transformer decoder with multiscale support
    - AutoencoderKLConfig: Configuration dataclass for the autoencoder
    - AutoencoderKL: Base VAE model with KL loss for encoding/decoding

Ownership (RF-021 U3): the public Diffusers ``AutoencoderKL`` surface lives in
``cosmos_framework.compatibility.diffusers.uniae`` and its source-shaped construction and codec
scheduling in ``cosmos_framework.runtime.manifests.tokenizer_uniae``. This module keeps the pure
network classes, helpers and the AutoencoderKL tensor/state receivers; no class here
inherits Diffusers.
"""

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.utils.torch_utils import randn_tensor

from cosmos_framework.model.tokenizer.visual.uniae.models.dense_backends import (
    resolve_dense_backend,
    run_batched_block_stack,
    run_varlen_block_stack,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules import (
    AbsolutePositionEmbedder,
    LayerNorm32,
    LearnedPositionEmbedder,
    LearnedPositionEmbedder4D,
    RMSNorm32,
    SparseLinear,
    SparseMultiheadAttentionPoolingHead,
    SparseTensor,
    SparseTransformerBlock,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers import (
    FSQ,
    LFQ,
    RQBottleneck,
    levels_from_codebook_size,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPES,
)
from cosmos_framework.model.tokenizer.visual.uniae.precision import activation_dtype
from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import (
    cat_with_bounded_inputs,
    stack_with_bounded_inputs,
)

# =============================================================================
# Helper Functions
# =============================================================================


def _validate_vision_checkpoint_group_size(*, name: str | None, group_size: int) -> None:
    """Validate one default-off vision grouped-checkpointing request."""
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        prefix = "" if name is None else f"{name}_"
        raise ValueError(f"{prefix}checkpoint_group_size must be a positive integer, got {group_size!r}.")


def _validate_position_embedding_scale(*, name: str, scale: float) -> float:
    """Return one finite vision position-embedding scale."""
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError(f"{name}_position_embedding_scale must be a finite number, got {scale!r}.")
    resolved_scale = float(scale)
    if not np.isfinite(resolved_scale):
        raise ValueError(f"{name}_position_embedding_scale must be finite, got {scale!r}.")
    return resolved_scale


def _validate_encoder_mlp_only_checkpoint_max_tokens(
    *,
    max_tokens: int | None,
    encoder_use_checkpoint: bool,
    encoder_gradient_checkpoint_scope: str,
    freeze_encoder: bool,
) -> None:
    """Validate the default-off call-local encoder checkpoint optimization."""
    if max_tokens is None:
        return
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(
            f"encoder_mlp_only_checkpoint_max_tokens must be a positive integer or None, got {max_tokens!r}."
        )
    if not encoder_use_checkpoint:
        raise ValueError("encoder_mlp_only_checkpoint_max_tokens requires encoder checkpointing.")
    if encoder_gradient_checkpoint_scope != SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER:
        raise ValueError(
            "encoder_mlp_only_checkpoint_max_tokens requires encoder_gradient_checkpoint_scope='full_layer'."
        )
    if freeze_encoder:
        raise ValueError("encoder_mlp_only_checkpoint_max_tokens is incompatible with freeze_encoder=True.")


def _validate_encoder_fused_max_padded_tokens(
    *,
    max_padded_tokens: int | None,
    fuse_encoder_temporal_batches: bool,
) -> None:
    """Validate the default-off fused-encoder attention workspace guard."""
    if max_padded_tokens is None:
        return
    if isinstance(max_padded_tokens, bool) or not isinstance(max_padded_tokens, int) or max_padded_tokens < 1:
        raise ValueError(
            f"encoder_fused_max_padded_tokens must be a positive integer or None, got {max_padded_tokens!r}."
        )
    if not fuse_encoder_temporal_batches:
        raise ValueError("encoder_fused_max_padded_tokens requires fuse_encoder_temporal_batches=True.")


def _partition_consecutive_batches_by_padded_token_budget(
    sequence_lengths: list[int],
    max_padded_tokens: int | None,
) -> list[tuple[int, int]]:
    """Partition independent attention segments under a Blackwell varlen workspace proxy.

    NATTEN Blackwell FMHA backward allocates against the number of segments
    multiplied by the longest sequence rounded to eight tokens. Keeping this
    product bounded avoids pathological ragged-batch workspace amplification
    without dropping, resizing, or reordering any segment.
    """
    if len(sequence_lengths) == 0:
        return []
    if any(sequence_length <= 0 for sequence_length in sequence_lengths):
        raise ValueError(f"Fused encoder sequence lengths must be positive, got {sequence_lengths!r}.")
    if max_padded_tokens is None:
        return [(0, len(sequence_lengths))]

    padded_lengths = [((sequence_length + 7) // 8) * 8 for sequence_length in sequence_lengths]
    for batch_index, padded_length in enumerate(padded_lengths):
        if padded_length > max_padded_tokens:
            raise ValueError(
                "One fused encoder attention segment exceeds encoder_fused_max_padded_tokens: "
                f"segment={batch_index}, padded_tokens={padded_length}, limit={max_padded_tokens}."
            )

    ranges: list[tuple[int, int]] = []
    group_start = 0
    group_max_padded_length = 0
    for batch_index, padded_length in enumerate(padded_lengths):
        candidate_max_padded_length = max(group_max_padded_length, padded_length)
        candidate_batch_size = batch_index - group_start + 1
        if candidate_batch_size * candidate_max_padded_length > max_padded_tokens:
            ranges.append((group_start, batch_index))
            group_start = batch_index
            group_max_padded_length = padded_length
        else:
            group_max_padded_length = candidate_max_padded_length
    ranges.append((group_start, len(sequence_lengths)))
    return ranges


def _validate_decoder_no_checkpoint_max_tokens(
    *,
    max_tokens: int | None,
    use_decoder: bool,
    decoder_use_checkpoint: bool,
    decoder_temporal_mode: str,
    decoder_multiscale: dict[int, dict[str, Any]] | None,
    decoder_multiscale_outputs: dict[int, dict[str, Any]] | None,
) -> None:
    """Validate the default-off call-local decoder checkpoint optimization."""
    if max_tokens is None:
        return
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(f"decoder_no_checkpoint_max_tokens must be a positive integer or None, got {max_tokens!r}.")
    if not use_decoder:
        raise ValueError("decoder_no_checkpoint_max_tokens requires use_decoder=True.")
    if not decoder_use_checkpoint:
        raise ValueError("decoder_no_checkpoint_max_tokens requires decoder checkpointing.")
    if decoder_temporal_mode != "bidirectional":
        raise ValueError("decoder_no_checkpoint_max_tokens requires decoder_temporal_mode='bidirectional'.")
    if decoder_multiscale is not None or decoder_multiscale_outputs is not None:
        raise ValueError("decoder_no_checkpoint_max_tokens does not support multiscale decoders.")


def _validate_register_token_config(
    *,
    num_learned_register_tokens: int,
    use_zero_input_register_token: bool,
    register_token_init_std: float,
    multiscale: dict[int, dict[str, Any]] | None,
) -> None:
    """Validate one transformer's optional suffix-register configuration."""
    if (
        isinstance(num_learned_register_tokens, bool)
        or not isinstance(num_learned_register_tokens, int)
        or num_learned_register_tokens < 0
    ):
        raise ValueError(
            f"num_learned_register_tokens must be a non-negative integer, got {num_learned_register_tokens!r}."
        )
    if not isinstance(use_zero_input_register_token, bool):
        raise TypeError(
            f"use_zero_input_register_token must be a bool, got {type(use_zero_input_register_token).__name__}."
        )
    if (
        isinstance(register_token_init_std, bool)
        or not isinstance(register_token_init_std, int | float)
        or not math.isfinite(register_token_init_std)
        or register_token_init_std < 0.0
    ):
        raise ValueError(f"register_token_init_std must be finite and non-negative, got {register_token_init_std!r}.")
    if (num_learned_register_tokens > 0 or use_zero_input_register_token) and multiscale is not None:
        raise ValueError("Register tokens are not supported with multiscale transformer blocks.")


def _run_sparse_checkpoint_group(
    hidden_states: SparseTensor,
    rng_device_tensor: torch.Tensor,  # [T,C]
    *,
    blocks: tuple[nn.Module, ...],
) -> SparseTensor:
    """Run consecutive sparse blocks with their inner checkpoints disabled."""
    # Expose a CUDA tensor to checkpoint's device-state inference. SparseTensor
    # is intentionally opaque to PyTorch's argument traversal.
    del rng_device_tensor
    output = hidden_states  # [B,*S,C]
    for block in blocks:
        output = block.forward_no_cache(output, checkpoint_override=False)  # [B,*S,C]
    return output  # [B,*S,C]


def multiply_all_factors(config: dict[int, dict[str, Any]]) -> list[int]:
    """Multiply all factors from a multiscale config.

    Args:
        config: Dict mapping layer indices to config dicts with 'factor' keys.

    Returns:
        List of multiplied factors.
    """
    config_values = list(config.values())

    if not config_values:
        return []

    first_factor = config_values[0]["factor"]
    result = [1] * len(first_factor)

    for value_dict in config_values:
        factor_list = value_dict["factor"]
        for i in range(len(result)):
            result[i] *= factor_list[i]
    return result


def expand_multiscale_cfg(config: dict[int, dict[str, Any]], num_layer: int) -> dict[int, dict[str, Any]]:
    """Expand multiscale config to cover layers that have corresponding configs.

    Args:
        config: Dict with layer numbers as keys and config dicts as values.
        num_layer: Total number of layers (0 to num_layer-1).

    Returns:
        Dict with config for layers that have a corresponding config key.
    """
    expanded_config = {}
    config_keys = sorted(config.keys())

    for layer in range(num_layer):
        best_key = None
        for key in config_keys:
            if key <= layer:
                best_key = key
            else:
                break

        if best_key is not None:
            if layer == best_key:
                expanded_config[layer] = config[best_key].copy()
            else:
                layer_config = {}
                for key, value in config[best_key].items():
                    if key not in ["factor", "channel_duplication"]:
                        layer_config[key] = value
                expanded_config[layer] = layer_config

    return expanded_config


def _sparse_tensor_to_dense_batch_tokens(sparse_tensor: SparseTensor) -> tuple[torch.Tensor, bool] | None:
    """Convert a uniform sparse batch into dense `[B, S, D]` token features.

    Returns:
        Tuple of (`dense_feats`, `used_reshape_fast_path`) when every batch has
        the same token count, otherwise `None`.
    """
    q_seqlen = sparse_tensor.get_batch_seq_lens()
    if not q_seqlen:
        return None
    seq_len = q_seqlen[0]
    if any(current_seq_len != seq_len for current_seq_len in q_seqlen):
        return None

    batch_size = sparse_tensor.shape[0]
    feature_shape = sparse_tensor.feats.shape[1:]
    contiguous_layout = all(
        batch_slice.start == batch_idx * seq_len and batch_slice.stop == (batch_idx + 1) * seq_len
        for batch_idx, batch_slice in enumerate(sparse_tensor.layout)
    )
    if contiguous_layout:
        dense_feats = sparse_tensor.feats.reshape(batch_size, seq_len, *feature_shape)
        return dense_feats, True

    dense_feats = stack_with_bounded_inputs(
        [sparse_tensor.feats[batch_slice] for batch_slice in sparse_tensor.layout], dim=0
    )  # [B,S,*F]
    return dense_feats, False


def _dense_batch_tokens_to_flat_features(dense_feats: torch.Tensor, used_reshape_fast_path: bool) -> torch.Tensor:
    """Restore dense `[B, S, D]` features to the sparse flat token order."""
    if used_reshape_fast_path:
        return dense_feats.reshape(-1, *dense_feats.shape[2:])
    return cat_with_bounded_inputs(dense_feats.unbind(dim=0), dim=0)


def _has_contiguous_nonempty_batch_layout(sparse_tensor: SparseTensor, q_seqlen: list[int]) -> bool:
    """Return whether flat features exactly concatenate every nonempty batch slice."""
    if len(q_seqlen) == 0 or len(q_seqlen) != len(sparse_tensor.layout):
        return False

    offset = 0
    for batch_slice, seq_len in zip(sparse_tensor.layout, q_seqlen):
        if (
            seq_len <= 0
            or batch_slice.start != offset
            or batch_slice.stop != offset + seq_len
            or batch_slice.step not in (None, 1)
        ):
            return False
        offset += seq_len
    return offset == sparse_tensor.feats.shape[0]


def _crop_temporal_slices_to_ownership(
    slices: list[SparseTensor],
    *,
    frame_batch_size: int,
    frame_batch_strides: int,
) -> list[SparseTensor]:
    """Crop overlapping temporal slices to non-overlapping ownership regions.

    Adjacent slices split their actual overlap at the midpoint, with odd-length
    overlaps assigning the extra timestep to the later slice. This keeps one
    owner per reconstructed timestep even when the final slice is truncated.
    """
    if frame_batch_size <= frame_batch_strides or len(slices) <= 1:
        return slices

    slice_bounds: list[tuple[int, int, int | None] | None] = []
    owned_starts: list[int] = []
    owned_ends: list[int] = []

    for slice_tensor in slices:
        min_frame, max_frame = slice_tensor.get_temporal_range()
        temporal_offset = slice_tensor.get_spatial_cache("temporal_offset")
        if min_frame is None or max_frame is None:
            slice_bounds.append(None)
            owned_starts.append(0)
            owned_ends.append(0)
            continue

        global_start = min_frame + (0 if temporal_offset is None else temporal_offset)
        global_end = max_frame + 1 + (0 if temporal_offset is None else temporal_offset)
        slice_bounds.append((global_start, global_end, temporal_offset))
        owned_starts.append(global_start)
        owned_ends.append(global_end)

    for slice_index in range(len(slices) - 1):
        current_bounds = slice_bounds[slice_index]
        next_bounds = slice_bounds[slice_index + 1]
        if current_bounds is None or next_bounds is None:
            continue

        current_start, current_end, _ = current_bounds
        next_start, next_end, _ = next_bounds
        overlap_start = max(current_start, next_start)
        overlap_end = min(current_end, next_end)
        if overlap_start >= overlap_end:
            continue

        boundary = overlap_start + (overlap_end - overlap_start) // 2
        owned_ends[slice_index] = min(owned_ends[slice_index], boundary)
        owned_starts[slice_index + 1] = max(owned_starts[slice_index + 1], boundary)

    cropped_slices: list[SparseTensor] = []
    for slice_tensor, bounds, owned_start, owned_end in zip(slices, slice_bounds, owned_starts, owned_ends):
        if bounds is None:
            cropped_slices.append(slice_tensor)
            continue

        _, _, temporal_offset = bounds
        offset_value = 0 if temporal_offset is None else temporal_offset
        local_start = owned_start - offset_value
        local_end = owned_end - offset_value
        cropped_slice = slice_tensor.slice_temporal_range(local_start, local_end, adjust_temporal=False)
        if temporal_offset is not None:
            cropped_slice.register_spatial_cache("temporal_offset", temporal_offset)
        cropped_slices.append(cropped_slice)

    return cropped_slices


def _validate_no_legacy_attention_block_cfg(
    cfg: dict[int, dict[str, Any]],
    num_blocks: int,
) -> None:
    """Reject removed sparse-attention overrides inside per-block configs."""
    for block_index in range(num_blocks):
        block_cfg = cfg.get(block_index, {})
        block_attn_mode = block_cfg.get("attn_mode")
        if block_attn_mode is not None and block_attn_mode != "full":
            raise ValueError(
                "Tokenizer sparse attention only supports full attention. "
                f"Got attn_mode={block_attn_mode!r} for block {block_index}."
            )
        if block_cfg.get("window_size") is not None:
            raise ValueError(
                "Tokenizer sparse attention no longer supports windowed attention. "
                f"Got window_size={block_cfg['window_size']!r} for block {block_index}."
            )
        for legacy_key in ("shift_sequence", "shift_window", "serialize_mode"):
            if block_cfg.get(legacy_key) is not None:
                raise ValueError(
                    "Tokenizer sparse attention only supports full attention. "
                    f"Got legacy override {legacy_key}={block_cfg[legacy_key]!r} for block {block_index}."
                )


# =============================================================================
# Distribution Classes
# =============================================================================


class DiagonalGaussianDistribution:
    """Diagonal Gaussian distribution for VAE latent space.

    Parameterized by mean and log-variance, supports sampling and KL divergence.
    """

    def __init__(
        self,
        parameters: torch.Tensor | SparseTensor,
        deterministic: bool = False,
    ) -> None:
        """Initialize distribution from parameters.

        Args:
            parameters: Tensor containing concatenated [mean, logvar] along dim 1.
            deterministic: If True, sampling returns the mean.
        """
        if isinstance(parameters, SparseTensor):
            self.raw_parameters = parameters
            self.parameters = parameters.feats
        else:
            self.raw_parameters = None
            self.parameters = parameters

        self.original_dtype = self.parameters.dtype
        self.parameters = self.parameters.to(torch.float32)
        self.mean, self.logvar = torch.chunk(self.parameters, 2, dim=1)
        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)

        if self.deterministic:
            self.var = self.std = torch.zeros_like(
                self.mean, device=self.parameters.device, dtype=self.parameters.dtype
            )

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample from the distribution.

        Args:
            generator: Optional random generator for reproducibility.

        Returns:
            Sampled tensor.
        """
        sample = randn_tensor(
            self.mean.shape,
            generator=generator,
            device=self.parameters.device,
            dtype=self.parameters.dtype,
        )
        x = self.mean + self.std * sample
        return x.to(self.original_dtype)

    def kl(self, other: "DiagonalGaussianDistribution | None" = None) -> torch.Tensor:
        """Compute KL divergence.

        Args:
            other: Other distribution to compare against (defaults to N(0,1)).

        Returns:
            KL divergence tensor.
        """
        reduce_dims = tuple(range(1, self.mean.ndim))
        if self.deterministic:
            return torch.zeros(
                self.mean.shape[0],
                device=self.parameters.device,
                dtype=self.parameters.dtype,
            )
        else:
            if other is None:
                return 0.5 * torch.sum(
                    torch.pow(self.mean, 2) + self.var - 1.0 - self.logvar,
                    dim=reduce_dims,
                )
            else:
                return 0.5 * torch.sum(
                    torch.pow(self.mean - other.mean, 2) / other.var
                    + self.var / other.var
                    - 1.0
                    - self.logvar
                    + other.logvar,
                    dim=reduce_dims,
                )

    def nll(self, sample: torch.Tensor, dims: tuple[int, ...] = (1, 2, 3)) -> torch.Tensor:
        """Compute negative log-likelihood.

        Args:
            sample: Sample to evaluate.
            dims: Dimensions to sum over.

        Returns:
            NLL tensor.
        """
        if self.deterministic:
            return torch.zeros(
                self.mean.shape[0],
                device=self.parameters.device,
                dtype=self.parameters.dtype,
            )
        logtwopi = np.log(2.0 * np.pi)
        reduce_dims = dims if sample.ndim > max(dims, default=0) else tuple(range(1, sample.ndim))
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=reduce_dims,
        )

    def mode(self) -> torch.Tensor:
        """Return the mode (mean) of the distribution."""
        return self.mean.to(self.original_dtype)


# =============================================================================
# Transformer Base Classes
# =============================================================================


class SparseTransformerBase(nn.Module):
    """Base class for sparse transformer encoder and decoder."""

    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        num_blocks: int,
        num_heads: int | None = None,
        num_head_channels: int | None = 64,
        mlp_channels: int = 2048,
        pe_mode: Literal["ape", "rope", "learned", "learned4d", "joint"] = "rope",
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        use_bias: bool = False,
        use_rms_norm: bool = True,
        ln_affine: bool = True,
        multiscale: dict[int, dict[str, Any]] | None = None,
        dense_train_backend: Literal["disabled", "varlen", "batched", "auto"] = "disabled",
        checkpoint_group_size: int = 1,
        gradient_checkpoint_scope: Literal["full_layer", "mlp_only"] = SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
        fast_position_embedding_upsample_backward: bool = False,
        use_ragged_varlen_train_path: bool = False,
        position_embedding_scale: float = 1.0,
        num_learned_register_tokens: int = 0,
        use_zero_input_register_token: bool = False,
        register_token_init_std: float = 0.0,
        qk_rms_norm_eps: float | None = None,
    ) -> None:
        """Initialize SparseTransformerBase.

        Args:
            in_channels: Number of input channels.
            model_channels: Hidden dimension size.
            num_blocks: Number of transformer blocks.
            num_heads: Number of attention heads.
            num_head_channels: Channels per head (used if num_heads is None).
            mlp_channels: MLP hidden size.
            pe_mode: Position embedding mode.
            use_checkpoint: Whether to use gradient checkpointing.
            qk_rms_norm: Whether to apply RMS norm to Q/K.
            qk_rms_norm_eps: Optional finite epsilon for true Q/K RMS
                normalization. ``None`` preserves historical behavior.
            use_bias: Whether to use bias in linear layers.
            use_rms_norm: Whether to use RMSNorm (vs LayerNorm).
            ln_affine: Whether to use affine parameters in LayerNorm.
            multiscale: Multiscale configuration.
            dense_train_backend: Optional dense tensor backend to use for the
                supported fixed-shape train-time subset.
            use_ragged_varlen_train_path: Whether the varlen train backend may
                consume supported ragged sparse batches as flat token tensors.
            checkpoint_group_size: Number of consecutive fully checkpointed
                blocks to place under one outer checkpoint. One preserves the
                established per-block behavior.
            gradient_checkpoint_scope: Whether training checkpoints each full
                transformer layer or only its MLP residual sublayer.
            fast_position_embedding_upsample_backward: Whether qualifying
                learned 2D position upsampling uses the faster adjoint.
            position_embedding_scale: Multiplicative scale for additive APE.
                Zero disables APE while retaining RoPE for ``joint`` mode.
            num_learned_register_tokens: Number of learned suffix tokens added
                independently to every attention segment.
            use_zero_input_register_token: Whether to append one parameter-free
                zero-input suffix token after the learned register tokens.
            register_token_init_std: Standard deviation for independent normal
                initialization of learned register tokens. Zero initializes the
                learned registers exactly without advancing the RNG state.
        """
        super().__init__()
        _validate_vision_checkpoint_group_size(name=None, group_size=checkpoint_group_size)
        _validate_register_token_config(
            num_learned_register_tokens=num_learned_register_tokens,
            use_zero_input_register_token=use_zero_input_register_token,
            register_token_init_std=register_token_init_std,
            multiscale=multiscale,
        )
        if (
            not isinstance(gradient_checkpoint_scope, str)
            or gradient_checkpoint_scope not in SPARSE_TRANSFORMER_CHECKPOINT_SCOPES
        ):
            raise ValueError(f"Unsupported sparse-transformer checkpoint scope: {gradient_checkpoint_scope!r}.")
        if gradient_checkpoint_scope != SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER and not use_checkpoint:
            raise ValueError("Sparse-transformer MLP-only checkpointing requires use_checkpoint=True.")
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_channels = mlp_channels
        self.pe_mode = pe_mode
        self.position_embedding_scale: float = _validate_position_embedding_scale(
            name="vision",
            scale=position_embedding_scale,
        )
        self.use_checkpoint = use_checkpoint
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_eps: float | None = qk_rms_norm_eps
        self.use_bias = use_bias
        self.use_rms_norm = use_rms_norm
        self.dense_train_backend = dense_train_backend
        self.use_ragged_varlen_train_path: bool = use_ragged_varlen_train_path
        self.checkpoint_group_size: int = checkpoint_group_size
        self.gradient_checkpoint_scope: Literal["full_layer", "mlp_only"] = gradient_checkpoint_scope
        self.preserve_fp32_residual_stream: bool = False
        self.num_learned_register_tokens: int = num_learned_register_tokens
        self.use_zero_input_register_token: bool = use_zero_input_register_token
        self.register_token_init_std: float = register_token_init_std

        self.register_tokens: nn.Parameter | None
        if num_learned_register_tokens > 0:
            self.register_tokens = nn.Parameter(  # [1,R,D]
                torch.empty(1, num_learned_register_tokens, model_channels)  # [1,R,D]
            )
            if register_token_init_std == 0.0:
                nn.init.zeros_(self.register_tokens)
            else:
                nn.init.normal_(self.register_tokens, mean=0.0, std=register_token_init_std)
        else:
            self.register_tokens = None

        if pe_mode == "ape":
            self.pos_embedder = AbsolutePositionEmbedder(model_channels)
        elif pe_mode == "learned4d":
            self.pos_embedder = LearnedPositionEmbedder4D(model_channels)
        elif pe_mode in ["joint", "learned"]:
            self.pos_embedder = LearnedPositionEmbedder(
                model_channels,
                fast_upsample_backward=fast_position_embedding_upsample_backward,
            )

        self.input_layer = SparseLinear(in_channels, model_channels, bias=use_bias)

        if multiscale is not None:
            cfg = expand_multiscale_cfg(multiscale, num_blocks)
        else:
            cfg = {}

        _validate_no_legacy_attention_block_cfg(cfg=cfg, num_blocks=num_blocks)

        self.blocks = nn.ModuleList(
            [
                SparseTransformerBlock(
                    cfg[i]["model_channels"] if i in cfg else model_channels,
                    num_heads=cfg[i]["num_heads"] if i in cfg else self.num_heads,
                    mlp_channels=cfg[i]["mlp_channels"] if i in cfg else mlp_channels,
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode in ["rope", "joint"]),
                    qk_rms_norm=self.qk_rms_norm,
                    qk_rms_norm_eps=self.qk_rms_norm_eps,
                    use_bias=self.use_bias,
                    use_rms_norm=self.use_rms_norm,
                    multiscale=cfg.get(i, None),
                    ln_affine=ln_affine,
                    layer_idx=i,
                    gradient_checkpoint_scope=gradient_checkpoint_scope,
                )
                for i in range(num_blocks)
            ]
        )

    @property
    def device(self) -> torch.device:
        """Return the device of the model."""
        return next(self.parameters()).device

    def _resolve_dense_train_backend(self) -> Literal["varlen", "batched"] | None:
        """Resolve the optional dense-train backend for the current execution mode."""
        if self.dense_train_backend == "disabled":
            return None
        return resolve_dense_backend(
            self.dense_train_backend,
            use_compile=torch.compiler.is_compiling(),
        )

    def _resolve_block_dtype(self) -> torch.dtype:
        """Resolve the transformer residual-stream dtype for this invocation.

        Reduced-precision autocast normally keeps the residual stream in its
        compute dtype. Offline reconstruction evaluation may retain an FP32
        decoder residual stream while autocast still runs the expensive
        attention and MLP projections in reduced precision.
        """
        block_parameter = next(self.blocks.parameters(), None)
        if block_parameter is None:
            return next(self.input_layer.parameters()).dtype
        if (
            self.preserve_fp32_residual_stream
            and block_parameter.dtype == torch.float32
            and torch.is_autocast_enabled(block_parameter.device.type)
        ):
            return torch.float32
        return activation_dtype(block_parameter.dtype, device_type=block_parameter.device.type)

    @property
    def num_register_tokens(self) -> int:
        """Return the number of learned plus parameter-free suffix tokens."""
        return self.num_learned_register_tokens + int(self.use_zero_input_register_token)

    def _append_register_tokens(self, hidden_states: SparseTensor) -> SparseTensor:
        """Append suffix registers to every sparse attention segment."""
        if self.num_register_tokens == 0:
            return hidden_states

        feature_parts: list[torch.Tensor] = []
        coordinate_parts: list[torch.Tensor] = []
        layout: list[slice] = []
        offset = 0
        register_parts: list[torch.Tensor] = []
        if self.register_tokens is not None:
            learned_registers = self.register_tokens[0].to(dtype=hidden_states.dtype)  # [R,D]
            register_parts.append(learned_registers)
        if self.use_zero_input_register_token:
            zero_register = hidden_states.feats.new_zeros((1, hidden_states.feats.shape[-1]))  # [1,D]
            register_parts.append(zero_register)
        suffix_features = cat_with_bounded_inputs(register_parts, dim=0)  # [K,D]

        for batch_index, batch_slice in enumerate(hidden_states.layout):
            batch_features = hidden_states.feats[batch_slice]  # [S,D]
            batch_coordinates = hidden_states.coords[batch_slice]  # [S,P]
            special_coordinates = torch.full(  # [K,P]
                (self.num_register_tokens, hidden_states.coords.shape[-1]),
                -1,
                dtype=hidden_states.coords.dtype,
                device=hidden_states.coords.device,
            )
            special_coordinates[:, 0] = batch_index
            segment_features = torch.cat((batch_features, suffix_features), dim=0)  # [S+K,D]
            segment_coordinates = torch.cat((batch_coordinates, special_coordinates), dim=0)  # [S+K,P]
            feature_parts.append(segment_features)
            coordinate_parts.append(segment_coordinates)
            segment_length = segment_features.shape[0]
            layout.append(slice(offset, offset + segment_length))
            offset += segment_length

        features = cat_with_bounded_inputs(feature_parts, dim=0)  # [T+B*K,D]
        coordinates = cat_with_bounded_inputs(coordinate_parts, dim=0)  # [T+B*K,P]
        return SparseTensor(
            feats=features,
            coords=coordinates,
            shape=torch.Size([hidden_states.shape[0], *features.shape[1:]]),
            layout=layout,
            scale=hidden_states._scale,
            has_special_tokens=True,
        )

    def _strip_register_tokens(
        self,
        hidden_states: SparseTensor,
        output_template: SparseTensor,
    ) -> SparseTensor:
        """Drop internal suffix registers and restore the caller's sparse metadata."""
        if self.num_register_tokens == 0:
            return hidden_states
        if len(hidden_states.layout) != len(output_template.layout):
            raise RuntimeError(
                "Register-token execution changed the attention-segment count: "
                f"expected {len(output_template.layout)}, got {len(hidden_states.layout)}."
            )

        feature_parts: list[torch.Tensor] = []
        for batch_index, (batch_slice, template_slice) in enumerate(
            zip(hidden_states.layout, output_template.layout, strict=True)
        ):
            expected_patch_tokens = template_slice.stop - template_slice.start
            expected_segment_tokens = expected_patch_tokens + self.num_register_tokens
            actual_segment_tokens = batch_slice.stop - batch_slice.start
            if actual_segment_tokens != expected_segment_tokens:
                raise RuntimeError(
                    "Register-token execution changed segment length for batch "
                    f"{batch_index}: expected {expected_segment_tokens}, got {actual_segment_tokens}."
                )
            patch_end = batch_slice.stop - self.num_register_tokens
            feature_parts.append(hidden_states.feats[batch_slice.start : patch_end])  # [S,D]

        patch_features = cat_with_bounded_inputs(feature_parts, dim=0)  # [T,D]
        if patch_features.shape[0] != output_template.feats.shape[0]:
            raise RuntimeError(
                "Register-token removal did not restore the original row count: "
                f"expected {output_template.feats.shape[0]}, got {patch_features.shape[0]}."
            )
        return output_template.replace(patch_features)

    def _finalize_register_token_outputs(
        self,
        hidden_states: SparseTensor,
        intermediate_hidden_states: list[SparseTensor] | None,
        output_template: SparseTensor,
    ) -> tuple[SparseTensor, list[SparseTensor] | None]:
        """Remove internal registers from final and intermediate outputs."""
        hidden_states = self._strip_register_tokens(hidden_states, output_template)  # [B,*S,D]
        if intermediate_hidden_states is not None:
            intermediate_hidden_states = [
                self._strip_register_tokens(state, output_template) for state in intermediate_hidden_states
            ]  # list[[B,*S,D]]
        return hidden_states, intermediate_hidden_states

    def _can_use_grouped_checkpointing(
        self,
        *,
        hidden_states: list[SparseTensor] | None,
        kv_cache_size: int | None,
        temporal_causal_mask: bool,
    ) -> bool:
        """Return whether this execution can safely group all block checkpoints."""
        if (
            not self.training
            or hidden_states is not None
            or kv_cache_size is not None
            or temporal_causal_mask
            or self.checkpoint_group_size <= 1
            or self.gradient_checkpoint_scope != SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
            or len(self.blocks) == 0
        ):
            return False
        return all(
            block.training
            and getattr(block, "use_checkpoint", False)
            and getattr(block, "gradient_checkpoint_scope", SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER)
            == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
            and callable(getattr(block, "forward_no_cache", None))
            and getattr(block, "multiscale", None) is None
            for block in self.blocks
        )

    def forward(
        self,
        x: SparseTensor,
        kv_cache: dict[str, SparseTensor] | None = None,
        kv_cache_size: int | None = None,
        kv_cache_detach: bool = True,
        temporal_causal_mask: bool = False,
        collect_hidden_states: bool = True,
    ) -> tuple[SparseTensor, list[SparseTensor] | None, dict[str, SparseTensor]]:
        """Forward pass through transformer blocks.

        Args:
            x: Input SparseTensor.
            kv_cache: Optional KV cache for autoregressive generation.
            kv_cache_size: Maximum KV cache size.
            kv_cache_detach: Whether tensors stored in the KV cache should be detached.
            temporal_causal_mask: Whether to apply temporal-causal, same-timestep
                bidirectional self-attention in decoder blocks.
            collect_hidden_states: Whether to retain per-block hidden states for
                downstream consumers such as concat_latent or multiscale outputs.

        Returns:
            Tuple of (output, hidden_states, updated_kv_cache).
        """
        hs: list[SparseTensor] | None = [] if collect_hidden_states else None

        input_dtype = activation_dtype(next(self.input_layer.parameters()).dtype)
        if x.dtype != input_dtype:
            x = x.to(input_dtype)

        h = self.input_layer(x)

        if self.position_embedding_scale != 0.0:
            if self.pe_mode == "ape":
                position_embedding = self.pos_embedder(x.coords[:, 1:]).to(h.dtype)  # [N,D]
            elif self.pe_mode in ["learned", "learned4d", "joint"]:
                position_embedding = self.pos_embedder(x)  # [N,D]
            else:
                position_embedding = None
            if position_embedding is not None and self.position_embedding_scale == 1.0:
                h = h + position_embedding  # [N,D]
            elif position_embedding is not None:
                h = h + position_embedding * self.position_embedding_scale  # [N,D]

        block_dtype = self._resolve_block_dtype()
        if h.dtype != block_dtype:
            h = h.to(block_dtype)  # [N,D]
        output_template = h
        if self.num_register_tokens > 0:
            if temporal_causal_mask:
                raise ValueError("Register tokens are not supported with temporal-causal decoder attention.")
            if kv_cache_size is not None and kv_cache_size > 0:
                raise ValueError("Register tokens are not supported with a non-empty decoder KV cache.")
            h = self._append_register_tokens(h)  # [B,*S+K,D]
        use_grouped_checkpointing = self._can_use_grouped_checkpointing(
            hidden_states=hs,
            kv_cache_size=kv_cache_size,
            temporal_causal_mask=temporal_causal_mask,
        )
        checkpoint_group_size = self.checkpoint_group_size if use_grouped_checkpointing else 1

        if hs is not None:
            hs.append(h)
        dense_train_backend = self._resolve_dense_train_backend() if self.training else None
        can_use_dense_train_path = dense_train_backend is not None and all(
            (
                hs is None,
                kv_cache_size is None,
                not temporal_causal_mask,
                not x.has_special_tokens(),
                all(getattr(block, "multiscale", None) is None for block in self.blocks),
                all(getattr(block.attn, "_type", None) == "self" for block in self.blocks),
            )
        )
        if can_use_dense_train_path:
            q_freqs_cis: torch.Tensor | None = None
            blocks_with_rope = [block for block in self.blocks if getattr(block.attn, "use_rope", False)]
            if blocks_with_rope:
                rope_configs = {
                    (
                        block.attn.rope.head_dim,
                        block.attn.rope.pos_cls_token,
                    )
                    for block in blocks_with_rope
                }
                if len(rope_configs) != 1:
                    can_use_dense_train_path = False
                else:
                    q_freqs_cis = blocks_with_rope[
                        0
                    ].attn.rope.compute_freqs_cis(  # [T,D_rope]
                        h.coords[:, 1:],
                        has_special_tokens=h.has_special_tokens(),
                    )
            # dense_batch_tokens: ([B,S,D], bool) or None
            dense_batch_tokens = _sparse_tensor_to_dense_batch_tokens(h) if can_use_dense_train_path else None
            if dense_batch_tokens is None and self.use_ragged_varlen_train_path and can_use_dense_train_path:
                q_seqlen = h.get_batch_seq_lens()
                can_use_ragged_varlen_path = bool(
                    dense_train_backend == "varlen"
                    and not torch.compiler.is_compiling()
                    and _has_contiguous_nonempty_batch_layout(h, q_seqlen)
                    and not any(getattr(block.attn, "_debug_capture_enabled", False) for block in self.blocks)
                    and all(callable(getattr(block, "forward_tensor_no_cache", None)) for block in self.blocks)
                )
                if can_use_ragged_varlen_path:
                    flat_features = h.feats  # [T,D]
                    max_q_seqlen = max(q_seqlen)
                    cu_seqlens_q = h.get_cu_seqlens(device=h.device)  # [B+1]
                    flat_features = run_varlen_block_stack(  # [T,D]
                        self.blocks,
                        flat_features,
                        q_seqlen=q_seqlen,
                        cu_seqlens_q=cu_seqlens_q,
                        max_q_seqlen=max_q_seqlen,
                        q_freqs_cis=q_freqs_cis,
                        checkpoint_group_size=checkpoint_group_size,
                    )
                    h = h.replace(flat_features)  # [B,*S+K,D]
                    h, hs = self._finalize_register_token_outputs(h, hs, output_template)
                    empty_kv_cache: dict[str, SparseTensor]
                    if kv_cache is None:
                        empty_kv_cache = {}
                    else:
                        kv_cache.clear()
                        empty_kv_cache = kv_cache
                    return h, hs, empty_kv_cache
            if dense_batch_tokens is None:
                can_use_dense_train_path = False
            if can_use_dense_train_path and dense_batch_tokens is not None:
                dense_feats, used_reshape_fast_path = dense_batch_tokens
                q_seqlen = h.get_batch_seq_lens()
                max_q_seqlen = q_seqlen[0] if q_seqlen else 0
                cu_seqlens_q = h.get_cu_seqlens(device=h.device)  # [B+1]
                if dense_train_backend == "varlen":
                    dense_feats = run_varlen_block_stack(
                        self.blocks,
                        dense_feats,
                        q_seqlen=q_seqlen,
                        cu_seqlens_q=cu_seqlens_q,
                        max_q_seqlen=max_q_seqlen,
                        q_freqs_cis=q_freqs_cis,
                        checkpoint_group_size=checkpoint_group_size,
                    )
                else:
                    dense_feats = run_batched_block_stack(
                        self.blocks,
                        dense_feats,
                        q_freqs_cis=q_freqs_cis,
                        checkpoint_group_size=checkpoint_group_size,
                    )
                h = h.replace(  # [B,*S+K,D]
                    _dense_batch_tokens_to_flat_features(dense_feats, used_reshape_fast_path)  # [T+B*K,D]
                )
                h, hs = self._finalize_register_token_outputs(h, hs, output_template)
                empty_kv_cache: dict[str, SparseTensor]
                if kv_cache is None:
                    empty_kv_cache = {}
                else:
                    kv_cache.clear()
                    empty_kv_cache = kv_cache
                return h, hs, empty_kv_cache
        can_use_tensor_no_cache_fast_path = (
            not self.training
            and hs is None
            and kv_cache_size is None
            and not temporal_causal_mask
            and all(callable(getattr(block, "forward_tensor_no_cache", None)) for block in self.blocks)
            and all(getattr(block, "multiscale", None) is None for block in self.blocks)
            and all(getattr(block.attn, "_type", None) == "self" for block in self.blocks)
        )
        if can_use_tensor_no_cache_fast_path:
            q_freqs_cis: torch.Tensor | None = None
            if (
                any(getattr(block.attn, "_debug_capture_enabled", False) for block in self.blocks)
                and h.has_special_tokens()
            ):
                raise AssertionError(
                    "Debug attention capture for the encoder tensor fast path requires image-like tokens without "
                    "special sparse tokens."
                )
            blocks_with_rope = [block for block in self.blocks if getattr(block.attn, "use_rope", False)]
            if blocks_with_rope:
                rope_configs = {
                    (
                        block.attn.rope.head_dim,
                        block.attn.rope.pos_cls_token,
                    )
                    for block in blocks_with_rope
                }
                if len(rope_configs) != 1:
                    can_use_tensor_no_cache_fast_path = False
                else:
                    q_freqs_cis = blocks_with_rope[0].attn.rope.compute_freqs_cis(
                        h.coords[:, 1:],
                        has_special_tokens=h.has_special_tokens(),
                    )
            if can_use_tensor_no_cache_fast_path:
                q_seqlen = h.get_batch_seq_lens()
                max_q_seqlen = max(q_seqlen) if q_seqlen else 0
                cu_seqlens_q = h.get_cu_seqlens(device=h.device)
                feats = h.feats
                for block in self.blocks:
                    feats = block.forward_tensor_no_cache(
                        feats,
                        q_seqlen=q_seqlen,
                        cu_seqlens_q=cu_seqlens_q,
                        max_q_seqlen=max_q_seqlen,
                        q_freqs_cis=q_freqs_cis,
                    )
                h = h.replace(feats)  # [B,*S+K,D]
                h, hs = self._finalize_register_token_outputs(h, hs, output_template)
                empty_kv_cache: dict[str, SparseTensor]
                if kv_cache is None:
                    empty_kv_cache = {}
                else:
                    kv_cache.clear()
                    empty_kv_cache = kv_cache
                return h, hs, empty_kv_cache

        can_use_tensor_flat_kv_fast_path = (
            not self.training
            and hs is None
            and kv_cache_size is not None
            and kv_cache_size > 0
            and not temporal_causal_mask
            and h.shape[0] == 1
            and not h.has_special_tokens()
            and all(callable(getattr(block, "forward_tensor_flat_kv", None)) for block in self.blocks)
            and all(getattr(block, "multiscale", None) is None for block in self.blocks)
            and all(getattr(block.attn, "_type", None) == "self" for block in self.blocks)
        )
        if can_use_tensor_flat_kv_fast_path:
            q_seqlen = h.get_batch_seq_lens()
            max_q_seqlen = max(q_seqlen) if q_seqlen else 0
            cu_seqlens_q = h.get_cu_seqlens(device=h.device)
            current_times = h.coords[:, 1].contiguous()
            q_freqs_cis: torch.Tensor | None = None
            blocks_with_rope = [block for block in self.blocks if getattr(block.attn, "use_rope", False)]
            if blocks_with_rope:
                rope_configs = {
                    (
                        block.attn.rope.head_dim,
                        block.attn.rope.pos_cls_token,
                    )
                    for block in blocks_with_rope
                }
                if len(rope_configs) != 1:
                    can_use_tensor_flat_kv_fast_path = False
                else:
                    q_freqs_cis = blocks_with_rope[0].attn.rope.compute_freqs_cis(
                        h.coords[:, 1:],
                        has_special_tokens=h.has_special_tokens(),
                    )
            if kv_cache is not None:
                for block_idx, block in enumerate(self.blocks):
                    block_cache = kv_cache.get(f"block_{block_idx}", {})
                    if not block.attn._has_compatible_flat_kv_cache_state(block_cache):
                        can_use_tensor_flat_kv_fast_path = False
                        break
            if can_use_tensor_flat_kv_fast_path:
                if kv_cache is None:
                    kv_cache = {}
                feats = h.feats
                for block_idx, block in enumerate(self.blocks):
                    block_cache_key = f"block_{block_idx}"
                    if block_cache_key not in kv_cache:
                        kv_cache[block_cache_key] = {}
                    block_cache = kv_cache[block_cache_key]
                    feats, updated_block_cache = block.forward_tensor_flat_kv(
                        feats,
                        current_times=current_times,
                        q_seqlen=q_seqlen,
                        cu_seqlens_q=cu_seqlens_q,
                        max_q_seqlen=max_q_seqlen,
                        kv_cache=block_cache,
                        kv_cache_size=kv_cache_size,
                        kv_cache_detach=kv_cache_detach,
                        q_freqs_cis=q_freqs_cis,
                    )
                    kv_cache[block_cache_key] = updated_block_cache
                h = h.replace(feats)  # [B,*S+K,D]
                h, hs = self._finalize_register_token_outputs(h, hs, output_template)
                return h, hs, kv_cache

        if kv_cache_size is None and not temporal_causal_mask:
            if use_grouped_checkpointing:
                assert hs is None, "Grouped checkpointing cannot collect intermediate hidden states."
                for group_start in range(0, len(self.blocks), checkpoint_group_size):
                    checkpoint_blocks = tuple(self.blocks[group_start : group_start + checkpoint_group_size])
                    h = torch.utils.checkpoint.checkpoint(  # [B,*S,C]
                        partial(_run_sparse_checkpoint_group, blocks=checkpoint_blocks),
                        h,
                        h.feats,
                        preserve_rng_state=True,
                        use_reentrant=False,
                    )
            else:
                for block in self.blocks:
                    forward_no_cache = getattr(block, "forward_no_cache", None)
                    if callable(forward_no_cache):
                        h = forward_no_cache(h)
                    else:
                        h, _ = block(
                            h,
                            kv_cache=None,
                            kv_cache_size=None,
                            kv_cache_detach=kv_cache_detach,
                            temporal_causal_mask=False,
                        )

                    if hs is not None:
                        hs.append(h)

            empty_kv_cache: dict[str, SparseTensor]
            if kv_cache is None:
                empty_kv_cache = {}
            else:
                kv_cache.clear()
                empty_kv_cache = kv_cache
            h, hs = self._finalize_register_token_outputs(h, hs, output_template)
            return h, hs, empty_kv_cache

        if kv_cache is None:
            kv_cache = {}

        for block_idx, block in enumerate(self.blocks):
            block_cache_key = f"block_{block_idx}"
            if block_cache_key not in kv_cache:
                kv_cache[block_cache_key] = {}

            block_cache = kv_cache[block_cache_key]

            h, updated_block_cache = block(
                h,
                kv_cache=block_cache,
                kv_cache_size=kv_cache_size,
                kv_cache_detach=kv_cache_detach,
                temporal_causal_mask=temporal_causal_mask,
            )

            kv_cache[block_cache_key] = updated_block_cache

            if hs is not None:
                hs.append(h)

        h, hs = self._finalize_register_token_outputs(h, hs, output_template)
        return h, hs, kv_cache


class Decoder(SparseTransformerBase):
    """Sparse Transformer Decoder with multiscale output support."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        model_channels: int,
        num_blocks: int,
        num_heads: int | None = None,
        num_head_channels: int = 64,
        mlp_channels: int = 2048,
        pe_mode: Literal["ape", "rope", "learned", "learned4d", "joint"] = "ape",
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        use_bias: bool = False,
        use_rms_norm: bool = True,
        multiscale: dict[int, dict[str, Any]] | None = None,
        multiscale_outputs: dict[int, dict[str, Any]] | None = None,
        dense_train_backend: Literal["disabled", "varlen", "batched", "auto"] = "disabled",
        checkpoint_group_size: int = 1,
        fast_position_embedding_upsample_backward: bool = False,
        use_ragged_varlen_train_path: bool = False,
        position_embedding_scale: float = 1.0,
        num_learned_register_tokens: int = 0,
        use_zero_input_register_token: bool = False,
        register_token_init_std: float = 0.0,
        qk_rms_norm_eps: float | None = None,
    ) -> None:
        """Initialize Decoder.

        Args:
            in_channels: Number of input channels (latent dimension).
            out_channels: Number of output channels.
            model_channels: Hidden dimension size.
            num_blocks: Number of transformer blocks.
            num_heads: Number of attention heads.
            num_head_channels: Channels per head.
            mlp_channels: MLP hidden size.
            pe_mode: Position embedding mode.
            use_checkpoint: Whether to use gradient checkpointing.
            qk_rms_norm: Whether to apply RMS norm to Q/K.
            qk_rms_norm_eps: Optional finite epsilon for true Q/K RMS
                normalization. ``None`` preserves historical behavior.
            use_bias: Whether to use bias in linear layers.
            use_rms_norm: Whether to use RMSNorm.
            multiscale: Multiscale expansion configuration.
            multiscale_outputs: Multiscale output layer configuration.
            dense_train_backend: Optional dense tensor backend for the
                supported fixed-shape train-time subset.
            use_ragged_varlen_train_path: Whether the varlen train backend may
                consume supported ragged sparse batches as flat token tensors.
            checkpoint_group_size: Number of consecutive blocks per activation
                checkpoint. One preserves per-block checkpointing.
            fast_position_embedding_upsample_backward: Whether qualifying
                learned 2D position upsampling uses the faster adjoint.
            position_embedding_scale: Multiplicative scale for additive APE.
            num_learned_register_tokens: Number of learned suffix register tokens.
            use_zero_input_register_token: Whether to add one parameter-free
                zero-input suffix register token.
            register_token_init_std: Learned-register initialization standard deviation.
        """
        super().__init__(
            in_channels,
            model_channels,
            num_blocks,
            num_heads,
            num_head_channels,
            mlp_channels,
            pe_mode,
            use_checkpoint,
            qk_rms_norm,
            qk_rms_norm_eps=qk_rms_norm_eps,
            use_bias=use_bias,
            use_rms_norm=use_rms_norm,
            multiscale=multiscale,
            dense_train_backend=dense_train_backend,
            use_ragged_varlen_train_path=use_ragged_varlen_train_path,
            checkpoint_group_size=checkpoint_group_size,
            fast_position_embedding_upsample_backward=fast_position_embedding_upsample_backward,
            position_embedding_scale=position_embedding_scale,
            num_learned_register_tokens=num_learned_register_tokens,
            use_zero_input_register_token=use_zero_input_register_token,
            register_token_init_std=register_token_init_std,
        )
        self.multiscale = multiscale
        self.multiscale_outputs = multiscale_outputs
        self.force_fp32_output_projection: bool = False

        # Select last multiscale channel configuration
        if multiscale is not None and multiscale_outputs is None:
            last_layer = max(multiscale.keys())
            model_channels = multiscale[last_layer]["model_channels"]

        if use_rms_norm:
            self.out_norm = RMSNorm32(model_channels, eps=1e-6)
        else:
            self.out_norm = LayerNorm32(model_channels, elementwise_affine=False, eps=1e-6)

        self.out_layer = SparseLinear(
            model_channels,
            out_channels,
            bias=False,
        )

        if multiscale is not None:
            self.recover_factor = multiply_all_factors(multiscale)

        if multiscale_outputs is not None:
            self.multiscale_out_layers = nn.ModuleList()
            self.multiscale_out_norms = nn.ModuleList()
            self.recover_factors = []

            for cfg in multiscale_outputs[1:]:
                if use_rms_norm:
                    out_norm = RMSNorm32(cfg["model_channels"], eps=1e-6)
                else:
                    out_norm = LayerNorm32(cfg["model_channels"], elementwise_affine=False, eps=1e-6)

                out_layer = SparseLinear(
                    cfg["model_channels"],
                    cfg["out_channels"],
                    bias=False,
                )

                scale = {k: v for k, v in multiscale.items() if k < cfg["layer_id"]}
                recover_factor = multiply_all_factors(scale)

                self.multiscale_out_norms.append(out_norm)
                self.multiscale_out_layers.append(out_layer)
                self.recover_factors.append(recover_factor)

    def _apply_output_projection(
        self,
        output_layer: SparseLinear,
        hidden_states: SparseTensor,  # [B,*S,D]
    ) -> SparseTensor:  # returns: [B,*S,P]
        """Apply one decoder output projection under its configured compute policy."""
        if self.force_fp32_output_projection:
            projection_input = hidden_states.to(torch.float32)  # [B,*S,D]
            with torch.autocast(device_type=hidden_states.device.type, enabled=False):
                return output_layer(projection_input)  # [B,*S,P]
        return output_layer(hidden_states)  # [B,*S,P]

    def forward(
        self,
        x: SparseTensor,
        kv_cache: dict[str, SparseTensor] | None = None,
        kv_cache_size: int | None = None,
        kv_cache_detach: bool = True,
        temporal_causal_mask: bool = False,
    ) -> tuple[SparseTensor, dict[str, SparseTensor]]:
        """Forward pass through decoder.

        Args:
            x: Input SparseTensor (latent representation).
            kv_cache: Optional KV cache.
            kv_cache_size: Maximum KV cache size.
            kv_cache_detach: Whether tensors stored in the KV cache should be detached.
            temporal_causal_mask: Whether to apply temporal-causal, same-timestep
                bidirectional self-attention in decoder blocks.

        Returns:
            Tuple of (decoded output, updated kv_cache).
        """
        collect_hidden_states = self.multiscale_outputs is not None
        h, hs, kv_cache = super().forward(
            x,
            kv_cache=kv_cache,
            kv_cache_size=kv_cache_size,
            kv_cache_detach=kv_cache_detach,
            temporal_causal_mask=temporal_causal_mask,
            collect_hidden_states=collect_hidden_states,
        )

        if self.multiscale_outputs is not None:
            assert hs is not None, "multiscale_outputs requires hidden states to be collected"
            requested_layer_ids = [cfg["layer_id"] for cfg in self.multiscale_outputs]
            assert all(0 <= layer_id < len(hs) for layer_id in requested_layer_ids), (
                f"multiscale layer_ids {requested_layer_ids} must be within [0, {len(hs) - 1}]"
            )
            h = hs[self.multiscale_outputs[0]["layer_id"]]
            h = h.replace(self.out_norm(h.feats))
            h = self._apply_output_projection(self.out_layer, h)  # [B,*S,P]

            for i, cfg in enumerate(self.multiscale_outputs[1:]):
                h_i = hs[cfg["layer_id"]]
                h_i = h_i.replace(self.multiscale_out_norms[i](h_i.feats))
                h_i = self._apply_output_projection(self.multiscale_out_layers[i], h_i)  # [B,*S,P]
                if self.multiscale is not None:
                    h_i = h_i.shrink_by_factors(self.recover_factors[i])
                h = h + h_i

            h = h.replace(h.feats / len(self.multiscale_outputs))

        else:
            h = h.replace(self.out_norm(h.feats))
            h = self._apply_output_projection(self.out_layer, h)  # [B,*S,P]

            if self.multiscale is not None:
                h = h.shrink_by_factors(self.recover_factor)

        return h, kv_cache


def initialize_uniae_encoder_modules(
    self,
    concat_latent: list[int] | None,
    use_head: bool,
    use_rms_norm: bool,
    model_channels: int,
    mlp_channels: int,
    use_bias: bool,
    qk_rms_norm: bool,
    qk_rms_norm_eps: float | None,
) -> None:
    """Create the Encoder output norm and pooling head (pure block of the source Encoder constructor)."""
    self.concat_latent = concat_latent
    self.use_head = use_head

    if use_rms_norm:
        self.post_layernorm = RMSNorm32(model_channels, eps=1e-6)
    else:
        self.post_layernorm = LayerNorm32(model_channels, elementwise_affine=True, eps=1e-6)

    self.head = SparseMultiheadAttentionPoolingHead(
        hidden_size=model_channels,
        num_attention_heads=self.num_heads,
        intermediate_size=mlp_channels,
        use_bias=use_bias,
        use_rms_norm=use_rms_norm,
        qk_rms_norm=qk_rms_norm,
        qk_rms_norm_eps=qk_rms_norm_eps,
    )


def finalize_uniae_encoder_outputs(
    self,
    h: "SparseTensor",
    hs: "list[SparseTensor] | None",
    kv_cache: "dict[str, SparseTensor]",
) -> "tuple[SparseTensor, dict[str, SparseTensor]] | tuple[SparseTensor, torch.Tensor, dict[str, SparseTensor]]":
    """Apply the Encoder output norm, optional hidden-state concatenation and pooling head."""
    h = h.replace(self.post_layernorm(h.feats))

    if self.concat_latent is not None:
        assert hs is not None, "concat_latent requires hidden states to be collected"
        assert all(0 <= idx < len(hs) for idx in self.concat_latent), (
            f"concat_latent indices {self.concat_latent} must be within [0, {len(hs) - 1}]"
        )
        hs_concat = [hs[i].feats for i in self.concat_latent]
        hs_concat = torch.cat(hs_concat, dim=1)
        h = h.replace(hs_concat)

    if self.use_head:
        pooler_output = self.head(h)
        return h, pooler_output.feats, kv_cache
    else:
        return h, kv_cache


@dataclass
class AutoencoderKLConfig:
    """Configuration for AutoencoderKL model."""

    patch_size: tuple[int, int, int] = (1, 8, 8)
    in_channels: int = 192
    out_channels: int = 192
    latent_channels: int = 8
    encoder_model_channels: int = 768
    encoder_num_blocks: int = 12
    encoder_num_heads: int | None = None
    encoder_mlp_channels: float = 2048
    encoder_pe_mode: str = "rope"
    encoder_position_embedding_scale: float = 1.0
    encoder_qk_rms_norm: bool = True
    encoder_qk_rms_norm_eps: float | None = None
    encoder_use_bias: bool = False
    encoder_use_rms_norm: bool = True
    encoder_num_learned_register_tokens: int = 0
    encoder_use_zero_input_register_token: bool = False
    encoder_register_token_init_std: float = 0.0
    decoder_model_channels: int = 768
    decoder_num_blocks: int = 12
    decoder_num_heads: int | None = None
    decoder_mlp_channels: float = 2048
    decoder_pe_mode: str = "rope"
    decoder_position_embedding_scale: float = 1.0
    decoder_qk_rms_norm: bool = True
    decoder_qk_rms_norm_eps: float | None = None
    decoder_use_bias: bool = False
    decoder_use_rms_norm: bool = True
    decoder_num_learned_register_tokens: int = 0
    decoder_use_zero_input_register_token: bool = False
    decoder_register_token_init_std: float = 0.0
    decoder_multiscale: dict[int, dict[str, Any]] | None = None
    decoder_multiscale_outputs: dict[int, dict[str, Any]] | None = None
    use_decoder: bool = True
    use_quantizer: bool = False
    quantizer_type: Literal["fsq", "lfq", "rq"] = "rq"
    quantizer_codebook_size: int = 16384
    quantizer_num_codebooks: int = 1
    quantizer_feature_dim: int = 48
    quantizer_chunk_size: int = 1
    use_text_alignment: bool = False
    use_post_text_alignment: bool = False
    use_text_decoder: bool = False
    spatial_pool_size: int = 1
    text_decoder_model_name: str | None = None  # e.g., "Qwen/Qwen3-0.6B" or local path
    text_decoder_family: str = "qwen3"
    text_decoder_gradient_checkpointing: bool = True
    text_decoder_packed_attention_backend: Literal["sdpa", "natten"] = "sdpa"
    text_decoder_natten_native_rms_norm: bool = False
    text_decoder_gradient_checkpoint_scope: Literal["full_layer", "mlp_only"] = "full_layer"
    encoder_use_checkpoint: bool | None = None
    encoder_gradient_checkpoint_scope: Literal["full_layer", "mlp_only"] = "full_layer"
    encoder_mlp_only_checkpoint_max_tokens: int | None = None
    encoder_fused_max_padded_tokens: int | None = None
    decoder_use_checkpoint: bool | None = None
    decoder_no_checkpoint_max_tokens: int | None = None
    encoder_checkpoint_group_size: int = 1
    decoder_checkpoint_group_size: int = 1
    fast_position_embedding_upsample_backward: bool = False
    encoder_dense_train_backend: Literal["disabled", "varlen", "batched", "auto"] = "disabled"
    decoder_dense_train_backend: Literal["disabled", "varlen", "batched", "auto"] = "disabled"
    decoder_temporal_mode: Literal["bidirectional", "causal_mask", "causal"] = "bidirectional"
    decoder_temporal_query_latent_steps: int = 1
    decoder_temporal_cache_latent_steps: int | None = None
    decoder_temporal_detach_cache: bool = True
    inference_num_sample_frames_batch_size: int = 16
    inference_num_sample_frames_stride: int = 16
    inference_kv_cache_size: int = 0
    task_decode_runtime_settings: dict[str, dict[str, int]] | None = None
    freeze_encoder: bool = False
    pretrained_model_name: str | None = None
    concat_latent: list | None = None
    random_num_sample_frames_batch_sizes: list[int] | None = None
    task_random_num_sample_frames_batch_sizes: dict[str, list[int]] | None = None
    fuse_encoder_temporal_batches: bool = False
    fuse_decoder_temporal_batches: bool = False
    use_dual_latent: bool = False
    use_checkpoint: bool = True
    use_ragged_varlen_train_path: bool = False
    text_decoder_projector_intermediate_size: int | None = None
    text_decoder_position_embedding_mode: Literal["rope", "mrope"] = "rope"
    text_decoder_use_image_position_embeddings: bool = True
    text_decoder_use_distinct_media_tokens: bool = False
    text_decoder_model_revision: str | None = None


def initialize_uniae_projection(
    self, concat_latent: list | None, encoder_model_channels: int, latent_channels: int
) -> "int":
    """Create the latent projection (pure block of the AutoencoderKL constructor)."""
    if concat_latent is not None:
        proj_in_channels = encoder_model_channels * len(concat_latent)
    else:
        proj_in_channels = encoder_model_channels

    self.proj = SparseLinear(proj_in_channels, 2 * latent_channels)
    return proj_in_channels


def initialize_uniae_quantizer(self, use_quantizer: bool, latent_channels: int) -> None:
    """Create the optional LFQ/RQ/FSQ quantizer (pure block of the AutoencoderKL constructor)."""
    if use_quantizer:
        if self.quantizer_type == "lfq":
            self.quantizer = LFQ(
                dim=self.quantizer_feature_dim // self.quantizer_chunk_size,
                codebook_size=self.quantizer_codebook_size // self.quantizer_chunk_size,
                num_codebooks=self.quantizer_num_codebooks,
                sample_minimization_weight=1.0,
                batch_maximization_weight=1.0,
                token_factorization=False,
                factorized_bits=[9, 9],
            )
        elif self.quantizer_type == "rq":
            self.quantizer = RQBottleneck(
                latent_shape=(16, 16, latent_channels),
                code_shape=(16, 16, self.quantizer_num_codebooks),
                n_embed=self.quantizer_codebook_size,
                decay=0.99,
                shared_codebook=True,
                restart_unused_codes=True,
            )
        else:
            levels, _ = levels_from_codebook_size(self.quantizer_codebook_size)
            self.quantizer = FSQ(
                levels=levels,
                dim=self.quantizer_feature_dim // self.quantizer_chunk_size,
                num_codebooks=self.quantizer_num_codebooks,
            )


def initialize_uniae_decoders(
    self,
    use_decoder: bool,
    latent_channels: int,
    out_channels: int,
    decoder_model_channels: int,
    decoder_num_blocks: int,
    decoder_num_heads: int | None,
    decoder_mlp_channels: float,
    decoder_qk_rms_norm: bool,
    decoder_qk_rms_norm_eps: float | None,
    decoder_use_bias: bool,
    decoder_use_rms_norm: bool,
    decoder_pe_mode: str,
    decoder_multiscale: dict[int, dict[str, Any]] | None,
    decoder_multiscale_outputs: dict[int, dict[str, Any]] | None,
    decoder_position_embedding_scale: float,
    decoder_num_learned_register_tokens: int,
    decoder_use_zero_input_register_token: bool,
    decoder_register_token_init_std: float,
    use_dual_latent: bool,
) -> None:
    """Create the continuous and optional discrete decoders (pure block of the AutoencoderKL constructor)."""
    if use_decoder:
        self.decoder = Decoder(
            in_channels=latent_channels,
            out_channels=out_channels,
            model_channels=decoder_model_channels,
            num_blocks=decoder_num_blocks,
            num_heads=decoder_num_heads,
            mlp_channels=decoder_mlp_channels,
            qk_rms_norm=decoder_qk_rms_norm,
            qk_rms_norm_eps=decoder_qk_rms_norm_eps,
            use_bias=decoder_use_bias,
            use_rms_norm=decoder_use_rms_norm,
            pe_mode=decoder_pe_mode,
            use_checkpoint=self.decoder_use_checkpoint,
            multiscale=decoder_multiscale,
            multiscale_outputs=decoder_multiscale_outputs,
            dense_train_backend=self.decoder_dense_train_backend,
            use_ragged_varlen_train_path=self.use_ragged_varlen_train_path,
            checkpoint_group_size=self.decoder_checkpoint_group_size,
            fast_position_embedding_upsample_backward=self.fast_position_embedding_upsample_backward,
            position_embedding_scale=decoder_position_embedding_scale,
            num_learned_register_tokens=decoder_num_learned_register_tokens,
            use_zero_input_register_token=decoder_use_zero_input_register_token,
            register_token_init_std=decoder_register_token_init_std,
        )

    if use_decoder and use_dual_latent:
        self.discrete_decoder = Decoder(
            in_channels=latent_channels,
            out_channels=out_channels,
            model_channels=decoder_model_channels,
            num_blocks=decoder_num_blocks,
            num_heads=decoder_num_heads,
            mlp_channels=decoder_mlp_channels,
            qk_rms_norm=decoder_qk_rms_norm,
            qk_rms_norm_eps=decoder_qk_rms_norm_eps,
            use_bias=decoder_use_bias,
            use_rms_norm=decoder_use_rms_norm,
            pe_mode=decoder_pe_mode,
            use_checkpoint=self.decoder_use_checkpoint,
            multiscale=decoder_multiscale,
            multiscale_outputs=decoder_multiscale_outputs,
            dense_train_backend=self.decoder_dense_train_backend,
            use_ragged_varlen_train_path=self.use_ragged_varlen_train_path,
            checkpoint_group_size=self.decoder_checkpoint_group_size,
            fast_position_embedding_upsample_backward=self.fast_position_embedding_upsample_backward,
            position_embedding_scale=decoder_position_embedding_scale,
            num_learned_register_tokens=decoder_num_learned_register_tokens,
            use_zero_input_register_token=decoder_use_zero_input_register_token,
            register_token_init_std=decoder_register_token_init_std,
        )


# Preserve the original method docstring literals during relocation.
# fmt: off
def decode_text(
    self,
    input_ids: torch.Tensor,
    image_feats: "SparseTensor",
    image_patch_indices: torch.Tensor,
    segment_ids: torch.Tensor | None = None,
    return_hidden_states: bool = False,
) -> tuple[Any, int]:
    """Decode text from image features using the configured text decoder.

        Passes encoder output (x_no_proj) through spatial merger + causal LM.

        Args:
            input_ids: [B, S] text token IDs with vision placeholders.
            image_feats: SparseTensor from encoder output (x_no_proj).
            image_patch_indices: [N_pooled] flat indices into [B*S].
            segment_ids: [B, S] segment IDs for packed sequences. Enables
                segment-isolated attention with per-segment position reset.
            return_hidden_states: Return decoder hidden states instead of full
                vocabulary logits for chunked training loss projection.

        Returns:
            Tuple of decoder output [B,S,Vocab] or [B,S,D] and pooled-token count.
        """
    if self.text_decoder_wrapper is None:
        raise RuntimeError("Text decoder not initialized. Set use_text_decoder=True and text_decoder_model_name.")
    return self.text_decoder_wrapper(
        input_ids=input_ids,
        image_feats_tensor=image_feats.feats,
        image_coords=image_feats.coords,
        image_patch_indices=image_patch_indices,
        image_layout=image_feats.layout if hasattr(image_feats, "layout") else None,
        segment_ids=segment_ids,
        return_hidden_states=return_hidden_states,
    )


def encode_text(self, text: torch.Tensor, normalize: bool = False) -> torch.Tensor:
    """Encode text using the text encoder.

        Args:
            text: Input text token IDs.
            normalize: Whether to L2 normalize the output.

        Returns:
            Text embeddings.
        """
    text_outputs = self.text_encoder(text)
    pooled_output = text_outputs.pooler_output
    return F.normalize(pooled_output, dim=-1) if normalize else pooled_output


@staticmethod
def _has_empty_batch_elements(value: SparseTensor) -> bool:
    """Return whether a sparse batch contains an element with no rows."""
    return any(batch_slice.start >= batch_slice.stop for batch_slice in value.layout)


def _frame_count_to_latent_steps(self, frame_count: int, name: str, *, allow_zero: bool = False) -> int:
    """Convert a raw frame count to latent temporal steps with strict divisibility checks."""
    frame_count = int(frame_count)
    temporal_patch_size = int(self.patch_size[0])
    if temporal_patch_size <= 0:
        raise ValueError(f"patch_size[0] must be positive, got {temporal_patch_size}.")
    if frame_count == 0 and allow_zero:
        return 0
    if frame_count < 0 and allow_zero:
        raise ValueError(f"{name} must be non-negative, got {frame_count}.")
    if frame_count <= 0:
        raise ValueError(f"{name} must be positive, got {frame_count}.")
    if frame_count % temporal_patch_size != 0:
        raise ValueError(f"{name} must be divisible by patch_size[0]={temporal_patch_size}, got {frame_count}.")
    return frame_count // temporal_patch_size


def _can_fuse_encoder_temporal_batches(self, x: SparseTensor) -> bool:
    """Return whether temporal chunks can be encoded as independent packed segments."""
    return bool(
        self.fuse_encoder_temporal_batches
        and x.coords.shape[0] > 0
        and not x.has_special_tokens()
        and all(getattr(block, "multiscale", None) is None for block in self.encoder.blocks)
    )


def _call_main_encoder(
    self,
    x: SparseTensor,  # [B,*S,C]
) -> tuple[SparseTensor, dict[str, SparseTensor]]:
    """Call the non-pooling encoder while honoring the frozen-encoder mode."""
    if self.freeze_encoder:
        with torch.no_grad():
            result = self.encoder(x)  # [B,*S,D], cache
    else:
        result = self.encoder(x)  # [B,*S,D], cache
    return cast(tuple[SparseTensor, dict[str, SparseTensor]], result)


@staticmethod
def _pack_independent_temporal_batches(x: SparseTensor, frame_batch_size: int) -> SparseTensor:
    """Remap ordered ``[B,T,...]`` rows to independent temporal segments without reordering."""
    if frame_batch_size <= 0:
        raise ValueError(f"frame_batch_size must be positive, got {frame_batch_size}.")
    if x.coords.shape[0] == 0:
        return x

    temporal_coords = x.coords[:, 1].long()  # [N]
    min_frame = int(temporal_coords.min().item())
    max_frame = int(temporal_coords.max().item())
    relative_temporal_coords = temporal_coords - min_frame  # [N]
    temporal_order_span = max_frame - min_frame + 1
    temporal_order_keys = x.coords[:, 0].long() * temporal_order_span + relative_temporal_coords  # [N]
    if bool((temporal_order_keys[1:] < temporal_order_keys[:-1]).any().item()):
        raise ValueError(
            "Fused temporal batching requires rows ordered by batch and nondecreasing temporal coordinate."
        )

    num_chunks = (max_frame - min_frame) // frame_batch_size + 1
    chunk_indices = torch.div(relative_temporal_coords, frame_batch_size, rounding_mode="floor")  # [N]
    segment_keys = x.coords[:, 0].long() * num_chunks + chunk_indices  # [N]
    unique_segment_keys, packed_batch_indices = torch.unique_consecutive(
        segment_keys,
        return_inverse=True,
    )  # [M], [N]

    packed_coords = x.coords.clone()  # [N,D]
    packed_coords[:, 0] = packed_batch_indices.to(dtype=packed_coords.dtype)
    packed_coords[:, 1] = torch.remainder(relative_temporal_coords, frame_batch_size).to(dtype=packed_coords.dtype)
    packed_shape = torch.Size([unique_segment_keys.numel(), *x.feats.shape[1:]])
    return SparseTensor(
        feats=x.feats,
        coords=packed_coords,
        shape=packed_shape,
        scale=x._scale,
        has_special_tokens=False,
    )


def _can_fuse_decoder_temporal_batches(
    self,
    z: SparseTensor,
    decoder_module: Decoder,
    *,
    training: bool,
    frame_batch_size: int,
    frame_batch_strides: int,
    kv_cache_size: int,
    discrete_decoder: bool,
) -> bool:
    """Return whether decoder chunks are independent and safe to pack."""
    return bool(
        self.fuse_decoder_temporal_batches
        and self.training
        and training
        and self.decoder_temporal_mode == "bidirectional"
        and frame_batch_strides == frame_batch_size
        and kv_cache_size == 0
        and z.coords.shape[0] > 0
        and not z.has_special_tokens()
        and not self.use_dual_latent
        and not discrete_decoder
        and getattr(decoder_module, "multiscale", None) is None
        and getattr(decoder_module, "multiscale_outputs", None) is None
        and all(getattr(block, "multiscale", None) is None for block in decoder_module.blocks)
    )


@staticmethod
def _call_main_decoder(
    z: SparseTensor,  # [B,*S,L]
    decoder_module: Decoder,
    *,
    kv_cache: dict[str, SparseTensor] | None,
    kv_cache_size: int | None,
    kv_cache_detach: bool,
    temporal_causal_mask: bool,
) -> tuple[SparseTensor, dict[str, SparseTensor]]:
    """Call one vision decoder with explicit temporal-attention state."""
    return decoder_module(  # [B,*S,Cout], cache
        z,
        kv_cache=kv_cache,
        kv_cache_size=kv_cache_size,
        kv_cache_detach=kv_cache_detach,
        temporal_causal_mask=temporal_causal_mask,
    )
# fmt: on

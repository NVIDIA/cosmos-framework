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

"""Source-shaped UniAE AutoencoderKL construction and codec scheduling (RF-021 U3 runtime owner).

Dedicated module (not the shared ``runtime/manifests/tokenizer.py``): it imports transformers
SigLIP2, Diffusers outputs and the UniAE model, which SD/Flux/Wan/DC-AE consumers of the shared
module must not load. Every receiver operates on the original public AutoencoderKL instance.
"""

import os
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.autoencoders.vae import DecoderOutput
from einops import rearrange
from loguru import logger as logging
from transformers import Siglip2Model

from cosmos_framework.checkpoint.tokenizer_uniae import (
    initialize_uniae_encoder_head_weights,
    initialize_uniae_encoder_weights,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules import (
    SparseLinear,
    SparseMultiheadAttentionPoolingHead,
    SparseTensor,
    sparse_cat,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
    Decoder,
    SparseTransformerBase,
    _crop_temporal_slices_to_ownership,
    _partition_consecutive_batches_by_padded_token_budget,
    _validate_decoder_no_checkpoint_max_tokens,
    _validate_encoder_fused_max_padded_tokens,
    _validate_encoder_mlp_only_checkpoint_max_tokens,
    _validate_vision_checkpoint_group_size,
    finalize_uniae_encoder_outputs,
    initialize_uniae_decoders,
    initialize_uniae_encoder_modules,
    initialize_uniae_projection,
    initialize_uniae_quantizer,
)
from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
    batch_tensor_to_sparse,
    reconstruct_from_temporal_slices,
    sparse_to_batched_tensor,
    sparse_to_img_list,
)
from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import (
    cat_with_bounded_inputs,
    stack_with_bounded_inputs,
)


class Encoder(SparseTransformerBase):
    """Sparse Transformer Encoder with optional pretrained weight loading."""

    def __init__(
        self,
        in_channels: int,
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
        pretrained_model: nn.Module | None = None,
        concat_latent: list[int] | None = None,
        use_head: bool = False,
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
        """Initialize Encoder.

        Args:
            in_channels: Number of input channels.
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
            pretrained_model: Optional pretrained vision model for weight init.
            concat_latent: List of layer indices to concatenate for output.
            use_head: Whether to apply pooling head for image features.
            dense_train_backend: Optional dense tensor backend for the
                supported fixed-shape train-time subset.
            use_ragged_varlen_train_path: Whether the varlen train backend may
                consume supported ragged sparse batches as flat token tensors.
            checkpoint_group_size: Number of consecutive blocks per activation
                checkpoint. One preserves per-block checkpointing.
            gradient_checkpoint_scope: Whether training checkpoints each full
                encoder layer or only its MLP residual sublayer.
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
            dense_train_backend=dense_train_backend,
            use_ragged_varlen_train_path=use_ragged_varlen_train_path,
            checkpoint_group_size=checkpoint_group_size,
            gradient_checkpoint_scope=gradient_checkpoint_scope,
            fast_position_embedding_upsample_backward=fast_position_embedding_upsample_backward,
            position_embedding_scale=position_embedding_scale,
            num_learned_register_tokens=num_learned_register_tokens,
            use_zero_input_register_token=use_zero_input_register_token,
            register_token_init_std=register_token_init_std,
        )
        initialize_uniae_encoder_modules(
            self,
            concat_latent=concat_latent,
            use_head=use_head,
            use_rms_norm=use_rms_norm,
            model_channels=model_channels,
            mlp_channels=mlp_channels,
            use_bias=use_bias,
            qk_rms_norm=qk_rms_norm,
            qk_rms_norm_eps=qk_rms_norm_eps,
        )

        if pretrained_model is not None:
            self._initialize_weights(pretrained_model=pretrained_model)

    def _initialize_weights(self, pretrained_model: nn.Module) -> None:
        """Initialize weights from pretrained vision model.

        Args:
            pretrained_model: Pretrained vision model (e.g., SigLIP2).
        """
        return initialize_uniae_encoder_weights(self, pretrained_model=pretrained_model)

    def _initialize_head_weights(self, pretrained_weight: dict[str, torch.Tensor]) -> None:
        """Initialize pooling head weights from pretrained model.

        Args:
            pretrained_weight: State dict from pretrained model.
        """
        return initialize_uniae_encoder_head_weights(self, pretrained_weight=pretrained_weight)

    def forward(
        self,
        x: SparseTensor,
        kv_cache: dict[str, SparseTensor] | None = None,
    ) -> tuple[SparseTensor, dict[str, SparseTensor]] | tuple[SparseTensor, torch.Tensor, dict[str, SparseTensor]]:
        """Forward pass through encoder.

        Args:
            x: Input SparseTensor.
            kv_cache: Optional KV cache.

        Returns:
            If use_head: (encoded, pooled_features, kv_cache).
            Otherwise: (encoded, kv_cache).
        """
        collect_hidden_states = self.concat_latent is not None
        h, hs, kv_cache = super().forward(
            x,
            kv_cache=kv_cache,
            collect_hidden_states=collect_hidden_states,
        )
        return finalize_uniae_encoder_outputs(self, h=h, hs=hs, kv_cache=kv_cache)


def initialize_uniae_autoencoder(
    self,
    patch_size: tuple[int, int, int] = (1, 8, 8),
    in_channels: int = 192,
    out_channels: int = 192,
    latent_channels: int = 8,
    encoder_model_channels: int = 768,
    encoder_num_blocks: int = 12,
    encoder_num_heads: int | None = None,
    encoder_mlp_channels: float = 2048,
    encoder_pe_mode: str = "rope",
    encoder_position_embedding_scale: float = 1.0,
    encoder_qk_rms_norm: bool = True,
    encoder_use_bias: bool = False,
    encoder_use_rms_norm: bool = True,
    encoder_num_learned_register_tokens: int = 0,
    encoder_use_zero_input_register_token: bool = False,
    encoder_register_token_init_std: float = 0.0,
    decoder_model_channels: int = 768,
    decoder_num_blocks: int = 12,
    decoder_num_heads: int | None = None,
    decoder_mlp_channels: float = 2048,
    decoder_pe_mode: str = "rope",
    decoder_position_embedding_scale: float = 1.0,
    decoder_qk_rms_norm: bool = True,
    decoder_use_bias: bool = False,
    decoder_use_rms_norm: bool = True,
    decoder_num_learned_register_tokens: int = 0,
    decoder_use_zero_input_register_token: bool = False,
    decoder_register_token_init_std: float = 0.0,
    decoder_multiscale: dict[int, dict[str, Any]] | None = None,
    decoder_multiscale_outputs: dict[int, dict[str, Any]] | None = None,
    use_decoder: bool = True,
    use_quantizer: bool = False,
    quantizer_type: Literal["fsq", "lfq", "rq"] = "rq",
    quantizer_codebook_size: int = 16384,
    quantizer_num_codebooks: int = 1,
    quantizer_feature_dim: int = 48,
    quantizer_chunk_size: int = 1,
    use_text_alignment: bool = False,
    use_post_text_alignment: bool = False,
    use_text_decoder: bool = False,
    spatial_pool_size: int = 1,
    text_decoder_model_name: str | None = None,
    text_decoder_family: str = "qwen3",
    text_decoder_gradient_checkpointing: bool = True,
    text_decoder_packed_attention_backend: Literal["sdpa", "natten"] = "sdpa",
    text_decoder_natten_native_rms_norm: bool = False,
    text_decoder_gradient_checkpoint_scope: Literal["full_layer", "mlp_only"] = "full_layer",
    encoder_use_checkpoint: bool | None = None,
    encoder_gradient_checkpoint_scope: Literal["full_layer", "mlp_only"] = "full_layer",
    encoder_mlp_only_checkpoint_max_tokens: int | None = None,
    encoder_fused_max_padded_tokens: int | None = None,
    decoder_use_checkpoint: bool | None = None,
    decoder_no_checkpoint_max_tokens: int | None = None,
    encoder_checkpoint_group_size: int = 1,
    decoder_checkpoint_group_size: int = 1,
    fast_position_embedding_upsample_backward: bool = False,
    encoder_dense_train_backend: Literal["disabled", "varlen", "batched", "auto"] = "disabled",
    decoder_dense_train_backend: Literal["disabled", "varlen", "batched", "auto"] = "disabled",
    decoder_temporal_mode: Literal["bidirectional", "causal_mask", "causal"] = "bidirectional",
    decoder_temporal_query_latent_steps: int = 1,
    decoder_temporal_cache_latent_steps: int | None = None,
    decoder_temporal_detach_cache: bool = True,
    inference_num_sample_frames_batch_size: int = 16,
    inference_num_sample_frames_stride: int = 16,
    inference_kv_cache_size: int = 0,
    task_decode_runtime_settings: dict[str, dict[str, int]] | None = None,
    freeze_encoder: bool = False,
    pretrained_model_name: str | None = None,
    concat_latent: list | None = None,
    random_num_sample_frames_batch_sizes: list[int] | None = None,
    task_random_num_sample_frames_batch_sizes: dict[str, list[int]] | None = None,
    fuse_encoder_temporal_batches: bool = False,
    fuse_decoder_temporal_batches: bool = False,
    use_dual_latent: bool = False,
    use_checkpoint: bool = True,
    use_ragged_varlen_train_path: bool = False,
    text_decoder_projector_intermediate_size: int | None = None,
    text_decoder_position_embedding_mode: Literal["rope", "mrope"] = "rope",
    text_decoder_use_image_position_embeddings: bool = True,
    text_decoder_use_distinct_media_tokens: bool = False,
    text_decoder_model_revision: str | None = None,
    encoder_qk_rms_norm_eps: float | None = None,
    decoder_qk_rms_norm_eps: float | None = None,
) -> None:
    """Run the source AutoencoderKL constructor body after ``ModelMixin.__init__`` (RF-021 U3).

    The public ``compatibility.diffusers.uniae.AutoencoderKL.__init__`` calls this once on
    the same receiver with all 83 source arguments; statement order, the SigLIP2 load before
    encoder allocation, freezes, parameter registration and the lazy text-decoder import are
    unchanged.
    """
    self.use_checkpoint = use_checkpoint
    self.encoder_use_checkpoint = use_checkpoint if encoder_use_checkpoint is None else encoder_use_checkpoint
    self.decoder_use_checkpoint = use_checkpoint if decoder_use_checkpoint is None else decoder_use_checkpoint
    self.encoder_gradient_checkpoint_scope: Literal["full_layer", "mlp_only"] = encoder_gradient_checkpoint_scope
    _validate_encoder_mlp_only_checkpoint_max_tokens(
        max_tokens=encoder_mlp_only_checkpoint_max_tokens,
        encoder_use_checkpoint=self.encoder_use_checkpoint,
        encoder_gradient_checkpoint_scope=self.encoder_gradient_checkpoint_scope,
        freeze_encoder=freeze_encoder,
    )
    self.encoder_mlp_only_checkpoint_max_tokens: int | None = encoder_mlp_only_checkpoint_max_tokens
    _validate_encoder_fused_max_padded_tokens(
        max_padded_tokens=encoder_fused_max_padded_tokens,
        fuse_encoder_temporal_batches=fuse_encoder_temporal_batches,
    )
    self.encoder_fused_max_padded_tokens: int | None = encoder_fused_max_padded_tokens
    _validate_decoder_no_checkpoint_max_tokens(
        max_tokens=decoder_no_checkpoint_max_tokens,
        use_decoder=use_decoder,
        decoder_use_checkpoint=self.decoder_use_checkpoint,
        decoder_temporal_mode=decoder_temporal_mode,
        decoder_multiscale=decoder_multiscale,
        decoder_multiscale_outputs=decoder_multiscale_outputs,
    )
    self.decoder_no_checkpoint_max_tokens: int | None = decoder_no_checkpoint_max_tokens
    _validate_vision_checkpoint_group_size(name="encoder", group_size=encoder_checkpoint_group_size)
    _validate_vision_checkpoint_group_size(name="decoder", group_size=decoder_checkpoint_group_size)
    self.encoder_checkpoint_group_size: int = encoder_checkpoint_group_size
    self.decoder_checkpoint_group_size: int = decoder_checkpoint_group_size
    self.fast_position_embedding_upsample_backward: bool = fast_position_embedding_upsample_backward
    self.encoder_dense_train_backend = encoder_dense_train_backend
    self.decoder_dense_train_backend = decoder_dense_train_backend
    self.use_ragged_varlen_train_path: bool = use_ragged_varlen_train_path
    self.patch_size = patch_size
    self.use_text_alignment = use_text_alignment
    self.use_post_text_alignment = use_post_text_alignment
    self.use_text_decoder = use_text_decoder
    self.spatial_pool_size = spatial_pool_size
    self.text_decoder_projector_intermediate_size: int | None = text_decoder_projector_intermediate_size
    self.text_decoder_position_embedding_mode: Literal["rope", "mrope"] = text_decoder_position_embedding_mode
    self.text_decoder_use_image_position_embeddings: bool = text_decoder_use_image_position_embeddings
    self.text_decoder_use_distinct_media_tokens: bool = text_decoder_use_distinct_media_tokens
    self.text_decoder_model_revision: str | None = text_decoder_model_revision
    self.text_decoder_family = text_decoder_family
    self.text_decoder_packed_attention_backend: Literal["sdpa", "natten"] = text_decoder_packed_attention_backend
    self.text_decoder_natten_native_rms_norm: bool = text_decoder_natten_native_rms_norm
    self.text_decoder_gradient_checkpoint_scope: Literal["full_layer", "mlp_only"] = (
        text_decoder_gradient_checkpoint_scope
    )
    self.decoder_temporal_mode = decoder_temporal_mode
    self.decoder_temporal_query_latent_steps = decoder_temporal_query_latent_steps
    self.decoder_temporal_cache_latent_steps = decoder_temporal_cache_latent_steps
    self.decoder_temporal_detach_cache = decoder_temporal_detach_cache
    self.inference_num_sample_frames_batch_size = inference_num_sample_frames_batch_size
    self.inference_num_sample_frames_stride = inference_num_sample_frames_stride
    self.inference_kv_cache_size = inference_kv_cache_size
    self.task_decode_runtime_settings = task_decode_runtime_settings
    self.use_quantizer = use_quantizer
    self.quantizer_type = quantizer_type
    self.quantizer_codebook_size = quantizer_codebook_size
    self.quantizer_num_codebooks = quantizer_num_codebooks
    self.quantizer_feature_dim = quantizer_feature_dim
    self.freeze_encoder = freeze_encoder
    self.quantizer_chunk_size = quantizer_chunk_size
    self.use_dual_latent = use_dual_latent

    self.latent_channels = latent_channels
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.random_num_sample_frames_batch_sizes = random_num_sample_frames_batch_sizes
    self.task_random_num_sample_frames_batch_sizes = task_random_num_sample_frames_batch_sizes
    self.fuse_encoder_temporal_batches: bool = fuse_encoder_temporal_batches
    self.fuse_decoder_temporal_batches: bool = fuse_decoder_temporal_batches
    self.num_sample_frames_batch_size = 16
    self.num_sample_frames_stride = 12
    self.kv_cache_size = 4
    self._logged_encoder_fusion_split = False
    self._logged_decoder_temporal_plan = False

    # Load SigLIP2 pretrained model (text encoder always needed for text alignment)
    # Prefer HF_HUB_CACHE (set by configure_hf_cache_env to HF_HOME/hub), then fall back to
    # HF_HOME/hub (where transformers stores models), then HF_HOME itself. This handles jobs
    # that set HF_HOME but not HF_HUB_CACHE (e.g. VFM training via submit_helper).
    _hf_home = os.environ.get("HF_HOME")
    hf_cache_dir = os.environ.get("HF_HUB_CACHE") or (os.path.join(_hf_home, "hub") if _hf_home else None) or _hf_home
    local_files_only = hf_cache_dir is not None
    pretrained_model = None
    pretrained_vision_model = None
    need_pretrained_for_text = use_text_alignment or use_post_text_alignment
    if pretrained_model_name is not None or need_pretrained_for_text:
        model_name = pretrained_model_name or "google/siglip2-so400m-patch16-naflex"
        pretrained_model = Siglip2Model.from_pretrained(
            model_name,
            cache_dir=hf_cache_dir,
            local_files_only=local_files_only,
        )
        if pretrained_model_name is not None:
            pretrained_vision_model = pretrained_model.vision_model

    # Initialize encoder
    self.encoder = Encoder(
        in_channels=in_channels,
        model_channels=encoder_model_channels,
        num_blocks=encoder_num_blocks,
        num_heads=encoder_num_heads,
        mlp_channels=encoder_mlp_channels,
        pe_mode=encoder_pe_mode,
        qk_rms_norm=encoder_qk_rms_norm,
        qk_rms_norm_eps=encoder_qk_rms_norm_eps,
        use_bias=encoder_use_bias,
        use_rms_norm=encoder_use_rms_norm,
        pretrained_model=pretrained_vision_model,
        concat_latent=concat_latent,
        use_checkpoint=self.encoder_use_checkpoint,
        dense_train_backend=self.encoder_dense_train_backend,
        use_ragged_varlen_train_path=self.use_ragged_varlen_train_path,
        checkpoint_group_size=self.encoder_checkpoint_group_size,
        gradient_checkpoint_scope=self.encoder_gradient_checkpoint_scope,
        fast_position_embedding_upsample_backward=self.fast_position_embedding_upsample_backward,
        position_embedding_scale=encoder_position_embedding_scale,
        num_learned_register_tokens=encoder_num_learned_register_tokens,
        use_zero_input_register_token=encoder_use_zero_input_register_token,
        register_token_init_std=encoder_register_token_init_std,
    )

    # Initialize teacher encoder (frozen) — only needed for ITD loss
    # which requires use_text_alignment=True. Skip when only using text decoder (ITG)
    # to save ~3GB GPU memory.
    if use_text_alignment:
        self.teacher_encoder = Encoder(
            in_channels=in_channels,
            model_channels=encoder_model_channels,
            num_blocks=encoder_num_blocks,
            num_heads=encoder_num_heads,
            mlp_channels=encoder_mlp_channels,
            pe_mode="learned",
            qk_rms_norm=False,
            use_bias=True,
            use_rms_norm=False,
            pretrained_model=pretrained_vision_model,
            use_head=True,
            dense_train_backend="disabled",
        )
        self.teacher_encoder.requires_grad_(False)

    # Projection layer
    proj_in_channels = initialize_uniae_projection(
        self,
        concat_latent=concat_latent,
        encoder_model_channels=encoder_model_channels,
        latent_channels=latent_channels,
    )

    # Initialize quantizer
    initialize_uniae_quantizer(self, use_quantizer=use_quantizer, latent_channels=latent_channels)

    # Initialize decoder
    initialize_uniae_decoders(
        self,
        use_decoder=use_decoder,
        latent_channels=latent_channels,
        out_channels=out_channels,
        decoder_model_channels=decoder_model_channels,
        decoder_num_blocks=decoder_num_blocks,
        decoder_num_heads=decoder_num_heads,
        decoder_mlp_channels=decoder_mlp_channels,
        decoder_qk_rms_norm=decoder_qk_rms_norm,
        decoder_qk_rms_norm_eps=decoder_qk_rms_norm_eps,
        decoder_use_bias=decoder_use_bias,
        decoder_use_rms_norm=decoder_use_rms_norm,
        decoder_pe_mode=decoder_pe_mode,
        decoder_multiscale=decoder_multiscale,
        decoder_multiscale_outputs=decoder_multiscale_outputs,
        decoder_position_embedding_scale=decoder_position_embedding_scale,
        decoder_num_learned_register_tokens=decoder_num_learned_register_tokens,
        decoder_use_zero_input_register_token=decoder_use_zero_input_register_token,
        decoder_register_token_init_std=decoder_register_token_init_std,
        use_dual_latent=use_dual_latent,
    )

    self.use_slicing: bool = False
    self.logit_bias = None
    self.logit_scale = None

    # Text alignment
    if self.use_text_alignment:
        self.text_encoder = pretrained_model.text_model
        self.text_encoder.requires_grad_(False)

        self.logit_scale = nn.Parameter(pretrained_model.logit_scale.data.clone())
        self.logit_bias = nn.Parameter(pretrained_model.logit_bias.data.clone())

        self.teacher_logit_scale = nn.Parameter(pretrained_model.logit_scale.data.clone())
        self.teacher_logit_bias = nn.Parameter(pretrained_model.logit_bias.data.clone())
        self.teacher_logit_scale.requires_grad = False
        self.teacher_logit_bias.requires_grad = False
    else:
        self.teacher_logit_bias = None
        self.teacher_logit_scale = None

    if self.use_post_text_alignment:
        self.post_logit_scale = nn.Parameter(pretrained_model.logit_scale.data.clone())
        self.post_logit_bias = nn.Parameter(pretrained_model.logit_bias.data.clone())
        self.post_alignment_proj = SparseLinear(latent_channels, proj_in_channels)
        self.post_alignment_head = SparseMultiheadAttentionPoolingHead(
            hidden_size=encoder_model_channels,
            num_attention_heads=encoder_num_heads,
            intermediate_size=encoder_mlp_channels,
            use_bias=encoder_use_bias,
            use_rms_norm=encoder_use_rms_norm,
            qk_rms_norm=False,
        )
    else:
        self.post_logit_scale = None
        self.post_logit_bias = None

    # Text decoder (configured causal LM for image-to-text generation)
    if self.use_text_decoder and text_decoder_model_name is not None:
        from cosmos_framework.runtime.manifests.tokenizer_uniae_text import (
            TextDecoderWrapper,
            get_text_decoder_family_spec,
        )

        self.text_decoder_wrapper = TextDecoderWrapper(
            model_name=text_decoder_model_name,
            model_revision=text_decoder_model_revision,
            image_hidden_size=encoder_model_channels,
            spatial_pool_size=spatial_pool_size,
            projector_intermediate_size=text_decoder_projector_intermediate_size,
            position_embedding_mode=text_decoder_position_embedding_mode,
            use_image_position_embeddings=text_decoder_use_image_position_embeddings,
            use_distinct_media_tokens=text_decoder_use_distinct_media_tokens,
            gradient_checkpointing=text_decoder_gradient_checkpointing,
            packed_attention_backend=text_decoder_packed_attention_backend,
            natten_native_rms_norm=text_decoder_natten_native_rms_norm,
            gradient_checkpoint_scope=text_decoder_gradient_checkpoint_scope,
            family_spec=get_text_decoder_family_spec(
                family=text_decoder_family,
                model_name=text_decoder_model_name,
            ),
        )
    else:
        self.text_decoder_wrapper = None


# Preserve the original method docstring literals during relocation.
# fmt: off
def set_uniae_gradient_checkpointing(self, module: nn.Module, value: bool = False) -> None:
    if isinstance(module, (Encoder, Decoder)):
        module.gradient_checkpointing = value


def enable_uniae_slicing(self) -> None:
    """Enable per-sample VAE encoding and decoding for memory efficiency."""
    self.use_slicing = True


def disable_uniae_slicing(self) -> None:
    """Disable sliced VAE decoding."""
    self.use_slicing = False


def should_use_uniae_encoder_mlp_checkpoint(self, x: SparseTensor) -> bool:  # x: [B,*S,C]
    """Return whether this physical encoder call fits the configured token bound."""
    max_tokens = self.encoder_mlp_only_checkpoint_max_tokens
    if (
        max_tokens is None
        or not self.encoder.training
        or not torch.is_grad_enabled()
        or x.feats.shape[0] > max_tokens
    ):
        return False
    if not self.encoder.use_checkpoint or any(
        not block.training or not block.use_checkpoint for block in self.encoder.blocks
    ):
        raise RuntimeError(
            "Call-local encoder MLP-only checkpointing requires the encoder and every block to be in "
            "training mode with checkpointing enabled."
        )
    return True


def run_uniae_encoder(
    self,
    x: SparseTensor,  # [B,*S,C]
) -> tuple[SparseTensor, dict[str, SparseTensor]]:
    """Run one physical encoder call with a temporary token-gated checkpoint scope."""
    if not self._should_use_call_local_encoder_mlp_checkpoint(x):
        return self._call_main_encoder(x)

    original_encoder_scope = self.encoder.gradient_checkpoint_scope
    original_block_scopes = tuple(block.gradient_checkpoint_scope for block in self.encoder.blocks)
    if original_encoder_scope != SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER or any(
        scope != SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER for scope in original_block_scopes
    ):
        raise RuntimeError(
            "Call-local encoder MLP-only checkpointing requires the encoder and every block to be in "
            "full_layer checkpoint scope before the physical call."
        )

    try:
        self.encoder.gradient_checkpoint_scope = SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY
        for block in self.encoder.blocks:
            block.gradient_checkpoint_scope = SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY
        return self._call_main_encoder(x)
    finally:
        self.encoder.gradient_checkpoint_scope = original_encoder_scope
        for block, scope in zip(self.encoder.blocks, original_block_scopes, strict=True):
            block.gradient_checkpoint_scope = scope


def encode_uniae_fused_temporal_batches(self, x: SparseTensor, frame_batch_size: int) -> SparseTensor:
    """Encode independent temporal chunks once and restore the original sparse metadata."""
    packed_x = self._pack_independent_temporal_batches(x, frame_batch_size)
    sequence_lengths = [
        sequence_length + self.encoder.num_register_tokens for sequence_length in packed_x.get_batch_seq_lens()
    ]
    batch_ranges = _partition_consecutive_batches_by_padded_token_budget(
        sequence_lengths,
        self.encoder_fused_max_padded_tokens,
    )
    if len(batch_ranges) > 1 and not self._logged_encoder_fusion_split:
        logging.warning(
            "Splitting fused encoder attention into {} consecutive calls: segments={}, max_segment_tokens={}, "
            "padded_token_surface={}, limit={}",
            len(batch_ranges),
            len(sequence_lengths),
            max(sequence_lengths),
            len(sequence_lengths) * (((max(sequence_lengths) + 7) // 8) * 8),
            self.encoder_fused_max_padded_tokens,
        )
        self._logged_encoder_fusion_split = True
    encoded_feature_parts: list[torch.Tensor] = []
    for batch_start, batch_end in batch_ranges:
        packed_chunk = packed_x[batch_start:batch_end] if len(batch_ranges) > 1 else packed_x
        encoded_chunk, _ = self._run_main_encoder(packed_chunk)
        if encoded_chunk.feats.shape[0] != packed_chunk.feats.shape[0]:
            raise RuntimeError(
                "Fused temporal encoder must preserve sparse row count, got "
                f"{encoded_chunk.feats.shape[0]} rows for {packed_chunk.feats.shape[0]} inputs."
            )
        if (
            encoded_chunk.coords.data_ptr() != packed_chunk.coords.data_ptr()
            or encoded_chunk.layout is not packed_chunk.layout
        ):
            raise RuntimeError("Fused temporal encoder must preserve packed coordinate and row-layout identity.")
        encoded_feature_parts.append(encoded_chunk.feats)  # [N_i,D]

    packed_encoded_features = (
        encoded_feature_parts[0]
        if len(encoded_feature_parts) == 1
        else cat_with_bounded_inputs(encoded_feature_parts, dim=0)
    )  # [N,D]
    if packed_encoded_features.shape[0] != x.feats.shape[0]:
        raise RuntimeError(
            "Fused temporal encoder must preserve sparse row count, got "
            f"{packed_encoded_features.shape[0]} rows for {x.feats.shape[0]} inputs."
        )
    return x.replace(packed_encoded_features)


def decode_uniae_fused_temporal_batches(
    self,
    z: SparseTensor,
    decoder_module: Decoder,
    frame_batch_size: int,
    kv_cache_detach: bool,
) -> SparseTensor:
    """Decode independent temporal chunks once and restore the original sparse metadata."""
    packed_z = self._pack_independent_temporal_batches(z, frame_batch_size)
    packed_decoded, _ = self._run_main_decoder(
        packed_z,
        decoder_module,
        kv_cache=None,
        kv_cache_size=None,
        kv_cache_detach=kv_cache_detach,
        temporal_causal_mask=False,
    )
    if packed_decoded.feats.shape[0] != z.feats.shape[0]:
        raise RuntimeError(
            "Fused temporal decoder must preserve sparse row count, got "
            f"{packed_decoded.feats.shape[0]} rows for {z.feats.shape[0]} inputs."
        )
    if (
        packed_decoded.coords.data_ptr() != packed_z.coords.data_ptr()
        or packed_decoded.layout is not packed_z.layout
    ):
        raise RuntimeError("Fused temporal decoder must preserve packed coordinate and row-layout identity.")
    return z.replace(packed_decoded.feats)


def should_disable_uniae_decoder_checkpoint(
    self,
    z: SparseTensor,  # [B,*S,L]
    decoder_module: Decoder,
    *,
    kv_cache_size: int | None,
    temporal_causal_mask: bool,
) -> bool:
    """Return whether this physical decoder call fits the uncheckpointed token bound."""
    max_tokens = self.decoder_no_checkpoint_max_tokens
    if (
        max_tokens is None
        or not decoder_module.training
        or not torch.is_grad_enabled()
        or z.feats.shape[0] > max_tokens
        or kv_cache_size is not None
        or temporal_causal_mask
    ):
        return False
    if not decoder_module.use_checkpoint or any(
        not block.training or not block.use_checkpoint for block in decoder_module.blocks
    ):
        raise RuntimeError(
            "Call-local decoder checkpoint disabling requires the decoder and every block to be in "
            "training mode with checkpointing enabled."
        )
    return True


def run_uniae_decoder(
    self,
    z: SparseTensor,  # [B,*S,L]
    decoder_module: Decoder,
    *,
    kv_cache: dict[str, SparseTensor] | None,
    kv_cache_size: int | None,
    kv_cache_detach: bool,
    temporal_causal_mask: bool,
) -> tuple[SparseTensor, dict[str, SparseTensor]]:
    """Run one decoder call with checkpointing disabled below a token bound."""
    if not self._should_disable_call_local_decoder_checkpoint(
        z,
        decoder_module,
        kv_cache_size=kv_cache_size,
        temporal_causal_mask=temporal_causal_mask,
    ):
        return self._call_main_decoder(
            z,
            decoder_module,
            kv_cache=kv_cache,
            kv_cache_size=kv_cache_size,
            kv_cache_detach=kv_cache_detach,
            temporal_causal_mask=temporal_causal_mask,
        )

    original_decoder_checkpoint = decoder_module.use_checkpoint
    original_block_checkpoints = tuple(block.use_checkpoint for block in decoder_module.blocks)
    try:
        decoder_module.use_checkpoint = False
        for block in decoder_module.blocks:
            block.use_checkpoint = False
        return self._call_main_decoder(
            z,
            decoder_module,
            kv_cache=kv_cache,
            kv_cache_size=kv_cache_size,
            kv_cache_detach=kv_cache_detach,
            temporal_causal_mask=temporal_causal_mask,
        )
    finally:
        decoder_module.use_checkpoint = original_decoder_checkpoint
        for block, use_checkpoint in zip(decoder_module.blocks, original_block_checkpoints, strict=True):
            block.use_checkpoint = use_checkpoint


def get_uniae_encode_frame_batch_size(self) -> int:
    """Resolve one encoder temporal-window size for the complete public encode call."""
    if self.training and self.random_num_sample_frames_batch_sizes is not None:
        num_sample_frames_batch_size = np.random.choice(self.random_num_sample_frames_batch_sizes)
    else:
        num_sample_frames_batch_size = self.num_sample_frames_batch_size
    return self._frame_count_to_latent_steps(
        int(num_sample_frames_batch_size),
        "num_sample_frames_batch_size",
    )


def encode_uniae_internal(
    self,
    x: SparseTensor,
    normalize: bool = False,
    compute_image_feat: bool = True,
    frame_batch_size: int | None = None,
) -> tuple[SparseTensor, torch.Tensor | None, SparseTensor]:
    """Internal encode method with temporal batching.

        Args:
            x: Input SparseTensor.
            normalize: Whether to normalize image features.
            compute_image_feat: Whether to compute image features via encoder.head.
                Set to False for reconstruction-only tasks to save computation.
            frame_batch_size: Optional pre-resolved temporal window in latent
                steps. Sliced execution passes one shared value for every sample.

        Returns:
            Tuple of (projected latent, image features or None, unprojected encoder output).
        """
    if frame_batch_size is None:
        frame_batch_size = self._get_encode_frame_batch_size()

    if self.training and self._can_fuse_encoder_temporal_batches(x):
        enc_full = self._encode_fused_temporal_batches(x, frame_batch_size)
    else:
        temporal_slices = x.split_by_temporal_batches(frame_batch_size, adjust_temporal=True)
        processed_slices = []

        for x_slice in temporal_slices:
            if x_slice.coords.shape[0] > 0:
                enc_slice, _ = self._run_main_encoder(x_slice)
                processed_slices.append(enc_slice)
            else:
                processed_slices.append(x_slice)

        enc_full = reconstruct_from_temporal_slices(
            processed_slices,
            target_coords=x.coords,
            use_cached_offsets=True,
        )

    # Only compute image features if needed (e.g., for image-text alignment tasks)
    # Skip for reconstruction-only tasks to save computation
    image_feat = None
    if compute_image_feat:
        image_feat = self.encoder.head(enc_full).feats
        if normalize:
            image_feat = F.normalize(image_feat, dim=-1)

    enc_proj = self.proj(enc_full)

    return enc_proj, image_feat, enc_full


def encode_uniae_sliced_batch(
    self,
    sparse_inputs: list[SparseTensor],
    *,
    normalize: bool,
    compute_image_feat: bool,
    frame_batch_size: int,
) -> tuple[SparseTensor, torch.Tensor | None, SparseTensor]:
    """Encode single-sample sparse inputs and merge them back into one batch."""
    encoded_slices = [
        self._encode(
            sparse_input,
            normalize=normalize,
            compute_image_feat=compute_image_feat,
            frame_batch_size=frame_batch_size,
        )
        for sparse_input in sparse_inputs
    ]  # tuple[[1,*S,2L], [1,D] | None, [1,*S,C]] per element
    encoded = sparse_cat([encoded_slice[0] for encoded_slice in encoded_slices], dim=0)  # [B,*S,2L]
    encoder_output = sparse_cat(
        [encoded_slice[2] for encoded_slice in encoded_slices],
        dim=0,
    )  # [B,*S,C]
    image_features: torch.Tensor | None = None
    if compute_image_feat:
        image_feature_slices = [
            encoded_slice[1] for encoded_slice in encoded_slices if encoded_slice[1] is not None
        ]  # [1,D] per element
        if len(image_feature_slices) != len(encoded_slices):
            raise RuntimeError("Sliced encoder did not return image features for every batch element.")
        image_features = cat_with_bounded_inputs(image_feature_slices, dim=0)  # [B,D]
    return encoded, image_features, encoder_output


def encode_uniae(
    self,
    x: SparseTensor | torch.Tensor,
    normalize: bool = False,
    return_dict: bool = False,
    compute_image_feat: bool = True,
) -> tuple[SparseTensor, torch.Tensor | None, SparseTensor]:
    """Encode input into latent representation.

        Args:
            x: Input tensor or SparseTensor.
            normalize: Whether to normalize image features.
            return_dict: Unused, kept for compatibility.
            compute_image_feat: Whether to compute image features via encoder.head.
                Set to False for reconstruction-only tasks to save computation.

        Returns:
            Tuple of (latent, image_features or None, encoder_output).
        """
    del return_dict
    if self.use_slicing and isinstance(x, torch.Tensor) and x.shape[0] > 1:
        frame_batch_size = self._get_encode_frame_batch_size()
        sparse_inputs: list[SparseTensor] = []
        for batch_index in range(x.shape[0]):
            batch_tensor = x[batch_index : batch_index + 1]  # [1,*S,C]
            sparse_input = batch_tensor_to_sparse(batch_tensor, self.patch_size)  # [1,*S,C]
            sparse_inputs.append(sparse_input)
        return self._encode_sliced_batch(
            sparse_inputs,
            normalize=normalize,
            compute_image_feat=compute_image_feat,
            frame_batch_size=frame_batch_size,
        )

    should_slice_sparse_batch = self.use_slicing and isinstance(x, SparseTensor) and x.shape[0] > 1
    has_empty_batch_elements = should_slice_sparse_batch and self._has_empty_batch_elements(x)
    if should_slice_sparse_batch and has_empty_batch_elements:
        logging.warning(
            "VAE slicing is enabled, but the sparse encode batch contains empty elements; "
            "falling back to whole-batch execution."
        )

    if should_slice_sparse_batch and not has_empty_batch_elements:
        frame_batch_size = self._get_encode_frame_batch_size()
        sparse_inputs = [x[batch_index] for batch_index in range(x.shape[0])]  # [1,*S,C] per element
        return self._encode_sliced_batch(
            sparse_inputs,
            normalize=normalize,
            compute_image_feat=compute_image_feat,
            frame_batch_size=frame_batch_size,
        )

    sparse_input = batch_tensor_to_sparse(x, self.patch_size) if isinstance(x, torch.Tensor) else x  # [B,*S,C]

    encoded, image_features, encoder_output = self._encode(
        sparse_input,
        normalize=normalize,
        compute_image_feat=compute_image_feat,
    )
    return encoded, image_features, encoder_output


def decode_uniae_internal(
    self,
    z: SparseTensor,
    training: bool = True,
    discrete_decoder: bool = False,
    temporal_plan: tuple[int, int, int, bool] | None = None,
) -> DecoderOutput:
    """Internal decode method with temporal batching or causal-mask decoding.

        Args:
            z: Latent SparseTensor.
            training: Whether in training mode.
            discrete_decoder: Whether to use discrete decoder.
            temporal_plan: Optional pre-resolved temporal scheduling shared by
                every sample in a sliced public decode call.

        Returns:
            Decoded output.
        """
    decoder_temporal_mode = "causal_mask" if self.decoder_temporal_mode == "causal" else self.decoder_temporal_mode
    decoder_module = self.discrete_decoder if discrete_decoder else self.decoder

    if decoder_temporal_mode == "causal_mask" and training:
        if not self._logged_decoder_temporal_plan:
            logging.info(
                "Decoder temporal plan: mode=causal_mask, full-clip masked training, inference uses KV cache."
            )
            self._logged_decoder_temporal_plan = True

        dec, _ = self._run_main_decoder(
            z,
            decoder_module,
            kv_cache=None,
            kv_cache_size=None,
            kv_cache_detach=True,
            temporal_causal_mask=True,
        )

        return DecoderOutput(sample=dec)

    if temporal_plan is None:
        temporal_plan = self._get_decode_temporal_plan(
            z=z,
            training=training,
        )
    frame_batch_size, frame_batch_strides, kv_cache_size, kv_cache_detach = temporal_plan

    if self._can_fuse_decoder_temporal_batches(
        z,
        decoder_module,
        training=training,
        frame_batch_size=frame_batch_size,
        frame_batch_strides=frame_batch_strides,
        kv_cache_size=kv_cache_size,
        discrete_decoder=discrete_decoder,
    ):
        dec = self._decode_fused_temporal_batches(
            z,
            decoder_module,
            frame_batch_size,
            kv_cache_detach,
        )
    else:
        decoder_kv_cache_size: int | None = None if kv_cache_size == 0 else kv_cache_size
        kv_cache = None

        temporal_slices = z.split_by_temporal_batches(
            frame_batch_size,
            frame_batch_strides,
            adjust_temporal=True,
            offset=kv_cache_size,
        )

        processed_slices = []
        for z_slice in temporal_slices:
            if z_slice.coords.shape[0] > 0:
                dec_slice, updated_kv_cache = self._run_main_decoder(
                    z_slice,
                    decoder_module,
                    kv_cache=kv_cache if decoder_kv_cache_size is not None else None,
                    kv_cache_size=decoder_kv_cache_size,
                    kv_cache_detach=kv_cache_detach,
                    temporal_causal_mask=False,
                )
                if decoder_kv_cache_size is not None:
                    kv_cache = updated_kv_cache
                processed_slices.append(dec_slice)
            else:
                processed_slices.append(z_slice)

        if not training and frame_batch_size > frame_batch_strides:
            processed_slices = _crop_temporal_slices_to_ownership(
                processed_slices,
                frame_batch_size=frame_batch_size,
                frame_batch_strides=frame_batch_strides,
            )

        dec = reconstruct_from_temporal_slices(
            processed_slices,
            target_coords=z.coords,
            use_cached_offsets=True,
        )

    return DecoderOutput(sample=dec)


def get_uniae_decode_temporal_plan(
    self,
    z: SparseTensor,
    training: bool,
) -> tuple[int, int, int, bool]:
    """Resolve temporal decode scheduling.

        Returns:
            Tuple of (query_latent_steps, stride_latent_steps, cache_latent_steps, detach_cache).
        """
    decoder_temporal_mode = "causal_mask" if self.decoder_temporal_mode == "causal" else self.decoder_temporal_mode

    if decoder_temporal_mode == "causal_mask":
        query_latent_steps = self.decoder_temporal_query_latent_steps
        if query_latent_steps != 1:
            raise ValueError(
                "Causal-mask decoder currently requires decoder_temporal_query_latent_steps=1; "
                f"got {query_latent_steps}. Multi-step causal windows are not implemented yet."
            )

        auto_cache_resolution = self.decoder_temporal_cache_latent_steps is None
        if self.decoder_temporal_cache_latent_steps is None:
            min_t, max_t = z.get_temporal_range()
            cache_latent_steps = 0 if min_t is None or max_t is None else max_t - min_t + 1
        else:
            cache_latent_steps = self.decoder_temporal_cache_latent_steps

        if cache_latent_steps < 0:
            raise ValueError(
                f"decoder_temporal_cache_latent_steps must be non-negative or None, got {cache_latent_steps}"
            )

        if not self._logged_decoder_temporal_plan:
            logging.info(
                "Decoder temporal plan: mode=causal_mask, "
                f"query_latent_steps={query_latent_steps}, "
                f"cache_latent_steps={cache_latent_steps}"
                f"{' (auto)' if auto_cache_resolution else ''}, "
                f"detach_cache={self.decoder_temporal_detach_cache}"
            )
            self._logged_decoder_temporal_plan = True

        return (
            query_latent_steps,
            query_latent_steps,
            cache_latent_steps,
            self.decoder_temporal_detach_cache,
        )

    if training and self.random_num_sample_frames_batch_sizes is not None:
        num_sample_frames_batch_size = np.random.choice(self.random_num_sample_frames_batch_sizes)
    else:
        num_sample_frames_batch_size = self.num_sample_frames_batch_size

    if training:
        frame_batch_size = self._frame_count_to_latent_steps(
            int(num_sample_frames_batch_size),
            "num_sample_frames_batch_size",
        )
        frame_batch_strides = frame_batch_size
        kv_cache_size = 0
    else:
        frame_batch_size = self._frame_count_to_latent_steps(
            self.inference_num_sample_frames_batch_size,
            "inference_num_sample_frames_batch_size",
        )
        frame_batch_strides = self._frame_count_to_latent_steps(
            self.inference_num_sample_frames_stride,
            "inference_num_sample_frames_stride",
        )
        kv_cache_size = self._frame_count_to_latent_steps(
            self.inference_kv_cache_size,
            "inference_kv_cache_size",
            allow_zero=True,
        )
        if frame_batch_size < frame_batch_strides:
            raise ValueError(
                "Non-causal inference requires inference_num_sample_frames_batch_size >= "
                "inference_num_sample_frames_stride; "
                f"got batch={self.inference_num_sample_frames_batch_size}, "
                f"stride={self.inference_num_sample_frames_stride}."
            )

    return frame_batch_size, frame_batch_strides, kv_cache_size, True


def decode_uniae(
    self,
    z: SparseTensor | torch.Tensor,
    return_dict: bool = True,
    return_batched_tensor: bool = False,
    training: bool = True,
    discrete_decoder: bool = False,
) -> DecoderOutput | tuple[SparseTensor | torch.Tensor | list[torch.Tensor]]:
    """Decode latent representation.

        Args:
            z: Latent SparseTensor. Dense tensors are rejected with an actionable error.
            return_dict: Whether to return DecoderOutput.
            return_batched_tensor: Whether to convert sparse output to a dense tensor,
                or a list when batch element shapes differ.
            training: Whether in training mode.
            discrete_decoder: Whether to use discrete decoder.

        Returns:
            Decoded output.
        """
    if isinstance(z, torch.Tensor):
        raise ValueError(
            "Dense tensor latent decoding is not supported. Convert the latent grid to a SparseTensor first."
        )

    should_slice_batch = self.use_slicing and z.shape[0] > 1
    has_empty_batch_elements = should_slice_batch and self._has_empty_batch_elements(z)
    if should_slice_batch and has_empty_batch_elements:
        logging.warning(
            "VAE slicing is enabled, but the sparse decode batch contains empty elements; "
            "falling back to whole-batch execution."
        )

    if should_slice_batch and not has_empty_batch_elements:
        decoder_temporal_mode = (
            "causal_mask" if self.decoder_temporal_mode == "causal" else self.decoder_temporal_mode
        )
        temporal_plan = (
            None
            if decoder_temporal_mode == "causal_mask" and training
            else self._get_decode_temporal_plan(z=z, training=training)
        )
        decoded_slices: list[SparseTensor] = []
        for batch_index in range(z.shape[0]):
            latent_slice = z[batch_index]  # [1,*S,C]
            decoded_output = self._decode(
                latent_slice,
                training=training,
                discrete_decoder=discrete_decoder,
                temporal_plan=temporal_plan,
            )
            if not isinstance(decoded_output, DecoderOutput):
                raise TypeError("Internal sliced decoding must return DecoderOutput.")
            decoded_slice = decoded_output.sample  # [1,*S,Cout]
            if not isinstance(decoded_slice, SparseTensor):
                raise TypeError(
                    f"Sliced sparse decoding must return a SparseTensor, got {type(decoded_slice).__name__}."
                )
            decoded_slices.append(decoded_slice)
        decoded = sparse_cat(decoded_slices, dim=0)  # [B,*S,Cout]
    else:
        decoded_output = self._decode(
            z,
            training=training,
            discrete_decoder=discrete_decoder,
        )
        if not isinstance(decoded_output, DecoderOutput):
            raise TypeError("Internal decoding must return DecoderOutput.")
        decoded = decoded_output.sample  # [B,*S,Cout]

    if return_batched_tensor and isinstance(decoded, SparseTensor):
        patch_volume = int(np.prod(self.patch_size))
        channels = self.out_channels // patch_volume if self.out_channels % patch_volume == 0 else 3
        decoded_batched = sparse_to_batched_tensor(decoded, self.patch_size, channels=channels)
        if decoded_batched is not None:
            decoded = rearrange(decoded_batched, "b t c h w -> b t h w c")
            if decoded.shape[1] == 1:
                decoded = decoded.squeeze(1)
        else:
            decoded_list = sparse_to_img_list(decoded, self.patch_size, channels=channels)
            if len(set(x.shape for x in decoded_list)) > 1:
                logging.warning(f"Decoded shapes are not the same: {[x.shape for x in decoded_list]}")
                decoded = decoded_list
            else:
                decoded = stack_with_bounded_inputs(decoded_list, dim=0)  # [B,T,C,H,W]
                decoded = rearrange(decoded, "b t c h w -> b t h w c")
                if decoded.shape[1] == 1:
                    decoded = decoded.squeeze(1)

    if not return_dict:
        return (decoded,)

    return DecoderOutput(sample=decoded)
# fmt: on

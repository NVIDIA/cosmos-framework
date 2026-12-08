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

"""Public Diffusers surface of the UniAE ``AutoencoderKL`` (RF-021 U3, SPEC CP-2 finite correction).

The class keeps the source bases, class attributes, ``@register_to_config`` constructor
signature and every method header. The constructor runs the original ``super().__init__()`` and
then the source-shaped runtime initializer; every other method is one same-receiver delegate.
"""

from typing import Any, Literal

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders.single_file_model import FromOriginalModelMixin
from diffusers.models.autoencoders.vae import DecoderOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils.accelerate_utils import apply_forward_hook

from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor
from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
    Decoder,
    _call_main_decoder,
    _call_main_encoder,
    _can_fuse_decoder_temporal_batches,
    _can_fuse_encoder_temporal_batches,
    _frame_count_to_latent_steps,
    _has_empty_batch_elements,
    _pack_independent_temporal_batches,
    decode_text,
    encode_text,
)
from cosmos_framework.runtime.manifests.tokenizer_uniae import (
    decode_uniae,
    decode_uniae_fused_temporal_batches,
    decode_uniae_internal,
    disable_uniae_slicing,
    enable_uniae_slicing,
    encode_uniae,
    encode_uniae_fused_temporal_batches,
    encode_uniae_internal,
    encode_uniae_sliced_batch,
    get_uniae_decode_temporal_plan,
    get_uniae_encode_frame_batch_size,
    initialize_uniae_autoencoder,
    run_uniae_decoder,
    run_uniae_encoder,
    set_uniae_gradient_checkpointing,
    should_disable_uniae_decoder_checkpoint,
    should_use_uniae_encoder_mlp_checkpoint,
)


class AutoencoderKL(ModelMixin, ConfigMixin, FromOriginalModelMixin):
    """Sparse Autoencoder with KL loss for image/video encoding.

    This model encodes images/videos into latent representations using
    a sparse transformer architecture with SigLIP2 pretrained features.

    Args:
        patch_size: Patch size for tokenization (T, H, W).
        in_channels: Number of input channels per patch.
        out_channels: Number of output channels per patch.
        latent_channels: Number of latent channels.
        encoder_*: Encoder configuration parameters.
        decoder_*: Decoder configuration parameters.
        use_quantizer: Whether to use quantization.
        quantizer_type: Type of quantizer ("fsq", "lfq", "rq").
        use_text_alignment: Whether to enable text alignment.
        pretrained_model_name: HuggingFace model name for SigLIP2.
    """

    _supports_gradient_checkpointing = True

    _no_split_modules = ["BasicTransformerBlock", "ResnetBlock2D"]

    @register_to_config
    def __init__(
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
        super().__init__()
        initialize_uniae_autoencoder(
            self,
            patch_size=patch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            latent_channels=latent_channels,
            encoder_model_channels=encoder_model_channels,
            encoder_num_blocks=encoder_num_blocks,
            encoder_num_heads=encoder_num_heads,
            encoder_mlp_channels=encoder_mlp_channels,
            encoder_pe_mode=encoder_pe_mode,
            encoder_position_embedding_scale=encoder_position_embedding_scale,
            encoder_qk_rms_norm=encoder_qk_rms_norm,
            encoder_use_bias=encoder_use_bias,
            encoder_use_rms_norm=encoder_use_rms_norm,
            encoder_num_learned_register_tokens=encoder_num_learned_register_tokens,
            encoder_use_zero_input_register_token=encoder_use_zero_input_register_token,
            encoder_register_token_init_std=encoder_register_token_init_std,
            decoder_model_channels=decoder_model_channels,
            decoder_num_blocks=decoder_num_blocks,
            decoder_num_heads=decoder_num_heads,
            decoder_mlp_channels=decoder_mlp_channels,
            decoder_pe_mode=decoder_pe_mode,
            decoder_position_embedding_scale=decoder_position_embedding_scale,
            decoder_qk_rms_norm=decoder_qk_rms_norm,
            decoder_use_bias=decoder_use_bias,
            decoder_use_rms_norm=decoder_use_rms_norm,
            decoder_num_learned_register_tokens=decoder_num_learned_register_tokens,
            decoder_use_zero_input_register_token=decoder_use_zero_input_register_token,
            decoder_register_token_init_std=decoder_register_token_init_std,
            decoder_multiscale=decoder_multiscale,
            decoder_multiscale_outputs=decoder_multiscale_outputs,
            use_decoder=use_decoder,
            use_quantizer=use_quantizer,
            quantizer_type=quantizer_type,
            quantizer_codebook_size=quantizer_codebook_size,
            quantizer_num_codebooks=quantizer_num_codebooks,
            quantizer_feature_dim=quantizer_feature_dim,
            quantizer_chunk_size=quantizer_chunk_size,
            use_text_alignment=use_text_alignment,
            use_post_text_alignment=use_post_text_alignment,
            use_text_decoder=use_text_decoder,
            spatial_pool_size=spatial_pool_size,
            text_decoder_model_name=text_decoder_model_name,
            text_decoder_family=text_decoder_family,
            text_decoder_gradient_checkpointing=text_decoder_gradient_checkpointing,
            text_decoder_packed_attention_backend=text_decoder_packed_attention_backend,
            text_decoder_natten_native_rms_norm=text_decoder_natten_native_rms_norm,
            text_decoder_gradient_checkpoint_scope=text_decoder_gradient_checkpoint_scope,
            encoder_use_checkpoint=encoder_use_checkpoint,
            encoder_gradient_checkpoint_scope=encoder_gradient_checkpoint_scope,
            encoder_mlp_only_checkpoint_max_tokens=encoder_mlp_only_checkpoint_max_tokens,
            encoder_fused_max_padded_tokens=encoder_fused_max_padded_tokens,
            decoder_use_checkpoint=decoder_use_checkpoint,
            decoder_no_checkpoint_max_tokens=decoder_no_checkpoint_max_tokens,
            encoder_checkpoint_group_size=encoder_checkpoint_group_size,
            decoder_checkpoint_group_size=decoder_checkpoint_group_size,
            fast_position_embedding_upsample_backward=fast_position_embedding_upsample_backward,
            encoder_dense_train_backend=encoder_dense_train_backend,
            decoder_dense_train_backend=decoder_dense_train_backend,
            decoder_temporal_mode=decoder_temporal_mode,
            decoder_temporal_query_latent_steps=decoder_temporal_query_latent_steps,
            decoder_temporal_cache_latent_steps=decoder_temporal_cache_latent_steps,
            decoder_temporal_detach_cache=decoder_temporal_detach_cache,
            inference_num_sample_frames_batch_size=inference_num_sample_frames_batch_size,
            inference_num_sample_frames_stride=inference_num_sample_frames_stride,
            inference_kv_cache_size=inference_kv_cache_size,
            task_decode_runtime_settings=task_decode_runtime_settings,
            freeze_encoder=freeze_encoder,
            pretrained_model_name=pretrained_model_name,
            concat_latent=concat_latent,
            random_num_sample_frames_batch_sizes=random_num_sample_frames_batch_sizes,
            task_random_num_sample_frames_batch_sizes=task_random_num_sample_frames_batch_sizes,
            fuse_encoder_temporal_batches=fuse_encoder_temporal_batches,
            fuse_decoder_temporal_batches=fuse_decoder_temporal_batches,
            use_dual_latent=use_dual_latent,
            use_checkpoint=use_checkpoint,
            use_ragged_varlen_train_path=use_ragged_varlen_train_path,
            text_decoder_projector_intermediate_size=text_decoder_projector_intermediate_size,
            text_decoder_position_embedding_mode=text_decoder_position_embedding_mode,
            text_decoder_use_image_position_embeddings=text_decoder_use_image_position_embeddings,
            text_decoder_use_distinct_media_tokens=text_decoder_use_distinct_media_tokens,
            text_decoder_model_revision=text_decoder_model_revision,
            encoder_qk_rms_norm_eps=encoder_qk_rms_norm_eps,
            decoder_qk_rms_norm_eps=decoder_qk_rms_norm_eps,
        )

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
        return decode_text(
            self,
            input_ids=input_ids,
            image_feats=image_feats,
            image_patch_indices=image_patch_indices,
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
        return encode_text(self, text=text, normalize=normalize)

    def _set_gradient_checkpointing(self, module: nn.Module, value: bool = False) -> None:
        return set_uniae_gradient_checkpointing(self, module=module, value=value)

    def enable_slicing(self) -> None:
        """Enable per-sample VAE encoding and decoding for memory efficiency."""
        return enable_uniae_slicing(self)

    def disable_slicing(self) -> None:
        """Disable sliced VAE decoding."""
        return disable_uniae_slicing(self)

    @staticmethod
    def _has_empty_batch_elements(value: SparseTensor) -> bool:
        """Return whether a sparse batch contains an element with no rows."""
        return _has_empty_batch_elements(value=value)

    def _frame_count_to_latent_steps(self, frame_count: int, name: str, *, allow_zero: bool = False) -> int:
        """Convert a raw frame count to latent temporal steps with strict divisibility checks."""
        return _frame_count_to_latent_steps(self, frame_count=frame_count, name=name, allow_zero=allow_zero)

    def _can_fuse_encoder_temporal_batches(self, x: SparseTensor) -> bool:
        """Return whether temporal chunks can be encoded as independent packed segments."""
        return _can_fuse_encoder_temporal_batches(self, x=x)

    def _call_main_encoder(
        self,
        x: SparseTensor,  # [B,*S,C]
    ) -> tuple[SparseTensor, dict[str, SparseTensor]]:
        """Call the non-pooling encoder while honoring the frozen-encoder mode."""
        return _call_main_encoder(self, x=x)

    def _should_use_call_local_encoder_mlp_checkpoint(self, x: SparseTensor) -> bool:  # x: [B,*S,C]
        """Return whether this physical encoder call fits the configured token bound."""
        return should_use_uniae_encoder_mlp_checkpoint(self, x=x)

    def _run_main_encoder(
        self,
        x: SparseTensor,  # [B,*S,C]
    ) -> tuple[SparseTensor, dict[str, SparseTensor]]:
        """Run one physical encoder call with a temporary token-gated checkpoint scope."""
        return run_uniae_encoder(self, x=x)

    @staticmethod
    def _pack_independent_temporal_batches(x: SparseTensor, frame_batch_size: int) -> SparseTensor:
        """Remap ordered ``[B,T,...]`` rows to independent temporal segments without reordering."""
        return _pack_independent_temporal_batches(x=x, frame_batch_size=frame_batch_size)

    def _encode_fused_temporal_batches(self, x: SparseTensor, frame_batch_size: int) -> SparseTensor:
        """Encode independent temporal chunks once and restore the original sparse metadata."""
        return encode_uniae_fused_temporal_batches(self, x=x, frame_batch_size=frame_batch_size)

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
        return _can_fuse_decoder_temporal_batches(
            self,
            z=z,
            decoder_module=decoder_module,
            training=training,
            frame_batch_size=frame_batch_size,
            frame_batch_strides=frame_batch_strides,
            kv_cache_size=kv_cache_size,
            discrete_decoder=discrete_decoder,
        )

    def _decode_fused_temporal_batches(
        self,
        z: SparseTensor,
        decoder_module: Decoder,
        frame_batch_size: int,
        kv_cache_detach: bool,
    ) -> SparseTensor:
        """Decode independent temporal chunks once and restore the original sparse metadata."""
        return decode_uniae_fused_temporal_batches(
            self, z=z, decoder_module=decoder_module, frame_batch_size=frame_batch_size, kv_cache_detach=kv_cache_detach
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
        return _call_main_decoder(
            z=z,
            decoder_module=decoder_module,
            kv_cache=kv_cache,
            kv_cache_size=kv_cache_size,
            kv_cache_detach=kv_cache_detach,
            temporal_causal_mask=temporal_causal_mask,
        )

    def _should_disable_call_local_decoder_checkpoint(
        self,
        z: SparseTensor,  # [B,*S,L]
        decoder_module: Decoder,
        *,
        kv_cache_size: int | None,
        temporal_causal_mask: bool,
    ) -> bool:
        """Return whether this physical decoder call fits the uncheckpointed token bound."""
        return should_disable_uniae_decoder_checkpoint(
            self,
            z=z,
            decoder_module=decoder_module,
            kv_cache_size=kv_cache_size,
            temporal_causal_mask=temporal_causal_mask,
        )

    def _run_main_decoder(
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
        return run_uniae_decoder(
            self,
            z=z,
            decoder_module=decoder_module,
            kv_cache=kv_cache,
            kv_cache_size=kv_cache_size,
            kv_cache_detach=kv_cache_detach,
            temporal_causal_mask=temporal_causal_mask,
        )

    def _get_encode_frame_batch_size(self) -> int:
        """Resolve one encoder temporal-window size for the complete public encode call."""
        return get_uniae_encode_frame_batch_size(self)

    def _encode(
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
        return encode_uniae_internal(
            self, x=x, normalize=normalize, compute_image_feat=compute_image_feat, frame_batch_size=frame_batch_size
        )

    def _encode_sliced_batch(
        self,
        sparse_inputs: list[SparseTensor],
        *,
        normalize: bool,
        compute_image_feat: bool,
        frame_batch_size: int,
    ) -> tuple[SparseTensor, torch.Tensor | None, SparseTensor]:
        """Encode single-sample sparse inputs and merge them back into one batch."""
        return encode_uniae_sliced_batch(
            self,
            sparse_inputs=sparse_inputs,
            normalize=normalize,
            compute_image_feat=compute_image_feat,
            frame_batch_size=frame_batch_size,
        )

    @apply_forward_hook
    def encode(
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
        return encode_uniae(
            self, x=x, normalize=normalize, return_dict=return_dict, compute_image_feat=compute_image_feat
        )

    def _decode(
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
        return decode_uniae_internal(
            self, z=z, training=training, discrete_decoder=discrete_decoder, temporal_plan=temporal_plan
        )

    def _get_decode_temporal_plan(
        self,
        z: SparseTensor,
        training: bool,
    ) -> tuple[int, int, int, bool]:
        """Resolve temporal decode scheduling.

        Returns:
            Tuple of (query_latent_steps, stride_latent_steps, cache_latent_steps, detach_cache).
        """
        return get_uniae_decode_temporal_plan(self, z=z, training=training)

    @apply_forward_hook
    def decode(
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
        return decode_uniae(
            self,
            z=z,
            return_dict=return_dict,
            return_batched_tensor=return_batched_tensor,
            training=training,
            discrete_decoder=discrete_decoder,
        )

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

"""Library functions for loading and using trained tokenizers.

This module provides:
    - load_tokenizer: Load a trained tokenizer from checkpoint
    - Tokenizer: High-level interface for tokenization/detokenization
"""

from __future__ import annotations  # noqa: I001

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cosmos_framework.checkpoint.uniae.checkpoint_io import (
    load_dcp_model_checkpoint,
    load_torch_checkpoint,
)
from cosmos_framework.checkpoint.uniae.inference import (
    _resolve_tokenizer_checkpoint,
    _restore_tokenizer_checkpoint,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
    RQBottleneck,
)
from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import stack_with_bounded_inputs
from cosmos_framework.runtime.manifests.tokenizer_visual_inference import (
    _build_tokenizer_inference_model,
)


def _lookup_quantizer_codes(quantizer: nn.Module, indices: torch.Tensor) -> torch.Tensor:
    """Return quantized feature vectors for codebook indices."""
    indices = indices.long()  # [...,K] or [...]

    if hasattr(quantizer, "get_codes_from_indices"):
        codes = quantizer.get_codes_from_indices(indices)  # [...,C]
        return codes

    if hasattr(quantizer, "indices_to_codes"):
        codes = quantizer.indices_to_codes(indices)  # [...,C]
        return codes

    if hasattr(quantizer, "decode"):
        decode_indices = indices  # [...,K] or [...]
        if getattr(quantizer, "num_codebooks", 1) == 1 and indices.ndim == 1:
            decode_indices = indices.unsqueeze(-1)  # [N,1]
        codes = quantizer.decode(decode_indices)  # [...,C]
        return codes

    if hasattr(quantizer, "embed_code"):
        codes = quantizer.embed_code(indices)  # [...,C]
        return codes

    raise AttributeError(
        f"Unsupported quantizer type {type(quantizer).__name__}: no known index-to-code lookup method."
    )


class Tokenizer:
    """High-level interface for tokenization and detokenization.

    Provides easy-to-use methods for:
        - Encoding images to latent representations
        - Decoding latent representations to images
        - Quantizing continuous latents to discrete codes
        - Extracting semantic features for downstream tasks

    Args:
        model: TokenizerModel instance (or just the network).
        device: Device for computation.
        dtype: Data type for computation.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.model = model if hasattr(model, "network") else None
        self._text_tokenizer: Any | None = None

        # Handle both TokenizerModel and raw network
        if hasattr(model, "network"):
            self.network = model.network
        else:
            self.network = model

        self.network.eval()
        self.network.to(device)
        if dtype != torch.float32:
            quantizer = getattr(self.network, "quantizer", None)
            if isinstance(quantizer, RQBottleneck) and self.network._modules.get("quantizer") is quantizer:
                # Keep checkpointed RQ centroids and EMA statistics in FP32.
                # Temporarily hiding the registered child prevents the
                # network-wide conversion from irreversibly rounding them.
                self.network._modules["quantizer"] = None
                try:
                    self.network.to(dtype)
                finally:
                    self.network._modules["quantizer"] = quantizer
                quantizer.to(device=device, dtype=torch.float32)
            else:
                self.network.to(dtype)

        # Get model properties
        self.patch_size = getattr(self.network, "patch_size", (1, 16, 16))
        self.latent_channels = getattr(self.network, "latent_channels", 32)
        self.use_quantizer = getattr(self.network, "use_quantizer", False)
        self.out_channels = getattr(self.network, "out_channels", None)
        patch_volume = math.prod(self.patch_size)
        self.image_channels = (
            self.out_channels // patch_volume
            if isinstance(self.out_channels, int) and self.out_channels % patch_volume == 0
            else 3
        )

    def _sparse_reconstruction_to_tensor(self, rec: Any) -> torch.Tensor:
        """Convert a sparse reconstruction to a dense batched tensor."""
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            sparse_to_batched_tensor,
            sparse_to_img_list,
        )

        patch_volume = math.prod(self.patch_size)
        decoded_channels = self.image_channels
        if rec.feats.shape[1] % patch_volume == 0:
            decoded_channels = rec.feats.shape[1] // patch_volume

        rec_batched = sparse_to_batched_tensor(rec, self.patch_size, channels=decoded_channels)  # [B,T,C,H,W] | None
        if rec_batched is not None:
            return rec_batched  # [B,T,C,H,W]

        rec_list = sparse_to_img_list(rec, self.patch_size, channels=decoded_channels)  # list[[T,C,H,W]]
        if rec_list:
            first_shape = rec_list[0].shape
            if all(image.shape == first_shape for image in rec_list):
                return stack_with_bounded_inputs(rec_list, dim=0)  # [B,T,C,H,W]
            shapes = [tuple(image.shape) for image in rec_list]
            raise ValueError(
                f"Unable to convert sparse reconstruction with non-uniform output shapes to a dense tensor: {shapes}."
            )
        raise ValueError(
            "Unable to convert sparse reconstruction to a dense tensor; reconstruction produced no images."
        )

    def _normalize_image_tensor_layout(self, images: torch.Tensor) -> torch.Tensor:
        """Normalize public image/video tensor layouts to the sparse utility layout."""
        channels = self.image_channels
        if images.dim() == 4:
            is_channels_last = images.shape[-1] == channels
            is_channels_first = images.shape[1] == channels
            if is_channels_last and is_channels_first:
                raise ValueError(f"Ambiguous 4D image layout for shape {tuple(images.shape)} and channels={channels}.")
            if is_channels_last:
                return images  # [B,H,W,C]
            if is_channels_first:
                return images.permute(0, 2, 3, 1).contiguous()  # [B,H,W,C]
        elif images.dim() == 5:
            is_channels_last = images.shape[-1] == channels
            is_channels_first = images.shape[1] == channels
            if is_channels_last and is_channels_first:
                raise ValueError(f"Ambiguous 5D video layout for shape {tuple(images.shape)} and channels={channels}.")
            if is_channels_last:
                return images  # [B,T,H,W,C]
            if is_channels_first:
                return images.permute(0, 2, 3, 4, 1).contiguous()  # [B,T,H,W,C]

        raise ValueError(
            "images must have shape (B,C,H,W), (B,H,W,C), (B,C,T,H,W), or (B,T,H,W,C); "
            f"got {tuple(images.shape)} with expected channel count {channels}."
        )

    def _infer_text_tokenizer_name(self) -> str:
        text_decoder_family = getattr(self.network, "text_decoder_family", None)
        if isinstance(text_decoder_family, str):
            family_name = text_decoder_family.lower()
            if "nemotron" in family_name:
                return "nemotron_2b"
            if "qwen3" in family_name:
                return "qwen3"

        text_decoder_model_name = getattr(self.network, "text_decoder_model_name", None)
        if isinstance(text_decoder_model_name, str):
            model_name = text_decoder_model_name.lower()
            if "nemotron" in model_name:
                return "nemotron_2b"
            if "qwen3" in model_name:
                return "qwen3"
            if "gemma" in model_name:
                raise ValueError("Supply a tokenizer for Gemma-based visual checkpoints.")

        pretrained_model_name = getattr(self.network, "pretrained_model_name", None)
        if isinstance(pretrained_model_name, str):
            model_name = pretrained_model_name.lower()
            if "gemma" in model_name:
                raise ValueError("Supply a tokenizer for Gemma-based visual checkpoints.")
        return "siglip2"

    def _get_text_tokenizer(self) -> Any:
        model_tokenizer = getattr(self.model, "tokenizer", None) if self.model is not None else None
        if model_tokenizer is not None:
            return model_tokenizer

        network_tokenizer = getattr(self.network, "tokenizer", None)
        if network_tokenizer is not None:
            return network_tokenizer

        if self._text_tokenizer is not None:
            return self._text_tokenizer

        if not hasattr(self.network, "text_encoder"):
            raise AttributeError("Network does not have a tokenizer or text encoder")

        from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import TextTokenizer

        self._text_tokenizer = TextTokenizer(tokenizer_name=self._infer_text_tokenizer_name())
        return self._text_tokenizer

    def _tokenize_text_inputs(self, text: list[str]) -> torch.Tensor:
        tokenizer = self._get_text_tokenizer()
        tokenized = tokenizer(text)
        tokens = tokenized.input_ids if hasattr(tokenized, "input_ids") else tokenized

        if not isinstance(tokens, torch.Tensor):
            tokenized = tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            tokens = tokenized.input_ids if hasattr(tokenized, "input_ids") else tokenized

        if not isinstance(tokens, torch.Tensor):
            raise TypeError("Tokenizer must return a tensor or an object with tensor input_ids")

        return tokens.to(self.device)

    @torch.inference_mode()
    def encode(
        self,
        images: torch.Tensor,
        return_features: bool = False,
    ) -> dict[str, Any]:
        """Encode images to latent representations.

        Args:
            images: Input images/videos in [-1, 1] range, shape (B, C, H, W), (B, H, W, C),
                (B, C, T, H, W), or (B, T, H, W, C).
            return_features: Whether to return semantic features.

        Returns:
            Dictionary with:
                - latent: Continuous latent representation
                - original_temporal_length: Original temporal extent for image inputs
                - indices: Discrete code indices (if quantizer enabled)
                - image_feat: Semantic features (if return_features=True)
        """
        # Preprocess images to sparse tensor format
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            batch_tensor_to_sparse as img_to_sparse,
        )

        # Ensure correct dtype and device
        is_image_input = images.dim() == 4
        images = images.to(device=self.device, dtype=self.dtype)  # [B,C,H,W] | [B,H,W,C] | [B,C,T,H,W] | [B,T,H,W,C]
        images = self._normalize_image_tensor_layout(images)  # [B,H,W,C] | [B,T,H,W,C]

        # Convert to sparse format
        x = img_to_sparse(images, self.patch_size)

        # Encode
        z, image_feat, _ = self.network.encode(
            x,
            normalize=True,
            compute_image_feat=return_features,
        )

        result: dict[str, Any] = {"latent": z}
        if is_image_input:
            result["original_temporal_length"] = 1

        # Quantize if enabled
        if self.use_quantizer:
            quantizer = self.network.quantizer
            quantizer_dim = getattr(self.network, "quantizer_feature_dim", 32)
            quantized, indices, _ = quantizer(z.feats[:, :quantizer_dim])  # [N,Cq], [N,...], []
            result["quantized"] = quantized
            result["indices"] = indices

        if return_features:
            result["image_feat"] = F.normalize(image_feat, dim=-1)

        return result

    @torch.inference_mode()
    def decode(
        self,
        latent: Any,
        use_discrete: bool = False,
    ) -> torch.Tensor:
        """Decode latent representations to images.

        Args:
            latent: Latent SparseTensor or the full mapping returned by :meth:`encode`. Passing the full
                mapping restores an image input to its original one-frame temporal extent.
            use_discrete: Whether to use discrete decoder for quantized latents.

        Returns:
            Reconstructed images in [-1, 1] range.
        """
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            DiagonalGaussianDistribution,
        )

        original_temporal_length: int | None = None
        if isinstance(latent, Mapping):
            if "latent" not in latent:
                raise ValueError("Encoded tokenizer mapping must contain a 'latent' value.")
            original_temporal_length = latent.get("original_temporal_length")
            if original_temporal_length is not None and (
                isinstance(original_temporal_length, bool)
                or not isinstance(original_temporal_length, int)
                or original_temporal_length <= 0
            ):
                raise ValueError(
                    "Encoded tokenizer mapping field 'original_temporal_length' must be a positive integer."
                )
            latent = latent["latent"]

        # Handle raw tensor input
        if isinstance(latent, torch.Tensor):
            # Assume it's feature tensor, need coords
            raise ValueError(
                'Raw tensor latent decoding is not supported. Pass encoded["latent"], which is a SparseTensor, '
                "or pass the full encode result."
            )

        # Sample from distribution
        pos = DiagonalGaussianDistribution(latent)
        latent_sample = latent.replace(pos.mode())  # [N,C]

        if use_discrete:
            if not self.use_quantizer:
                raise RuntimeError("Discrete decoding requires a quantizer-enabled tokenizer.")
            if not getattr(self.network, "use_dual_latent", False) or not hasattr(
                self.network,
                "discrete_decoder",
            ):
                raise RuntimeError("Discrete decoding requires a dual-latent tokenizer with a discrete decoder.")
            quantizer_dim = getattr(self.network, "quantizer_feature_dim", self.latent_channels)
            quantized, _, _ = self.network.quantizer(latent_sample.feats[:, :quantizer_dim])  # [N,Cq], [N,...], []
            latent_sample = latent_sample.replace(quantized)  # [N,Cq]

        # Decode
        rec = self.network.decode(
            latent_sample,
            training=False,
            discrete_decoder=use_discrete,
        ).sample

        reconstruction = self._sparse_reconstruction_to_tensor(rec)  # [B,T,C,H,W]
        if original_temporal_length is not None:
            if reconstruction.shape[1] < original_temporal_length:
                raise ValueError(
                    "Decoded temporal extent is shorter than the original input: "
                    f"decoded {reconstruction.shape[1]} frames, expected at least {original_temporal_length}."
                )
            reconstruction = reconstruction[:, :original_temporal_length]  # [B,T0,C,H,W]
        return reconstruction

    @torch.inference_mode()
    def encode_text(
        self,
        text: str | list[str],
        normalize: bool = True,
    ) -> torch.Tensor:
        """Encode text to feature vectors.

        Args:
            text: Text string(s) to encode.
            normalize: Whether to L2-normalize features.

        Returns:
            Text features of shape (N, D).
        """
        if not hasattr(self.network, "encode_text"):
            raise AttributeError("Network does not support text encoding")

        if isinstance(text, str):
            text = [text]

        tokens = self._tokenize_text_inputs(text)
        text_feat = self.network.encode_text(tokens.int(), normalize=normalize)

        return text_feat

    @torch.inference_mode()
    def tokenize(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """Tokenize images to discrete codes.

        Convenience method that returns just the discrete indices.

        Args:
            images: Input images in [-1, 1] range.

        Returns:
            Discrete code indices.
        """
        if not self.use_quantizer:
            raise RuntimeError("Quantizer not enabled for this tokenizer")

        result = self.encode(images)
        return result["indices"]

    @torch.inference_mode()
    def detokenize(
        self,
        indices: torch.Tensor,
        coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Detokenize discrete codes to images.

        Args:
            indices: Discrete code indices.
            coords: Coordinate tensor (required for spatial reconstruction).

        Returns:
            Reconstructed images in [-1, 1] range.
        """
        if not self.use_quantizer:
            raise RuntimeError("Quantizer not enabled for this tokenizer")

        if coords is None:
            raise ValueError("coords required for detokenization")

        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        # Lookup quantized vectors
        quantizer = self.network.quantizer
        indices = indices.to(device=self.device)  # [...,K] or [...]
        coords = coords.to(device=self.device)  # [N,D]
        quantized = _lookup_quantizer_codes(quantizer, indices)  # [N,C]
        quantized = quantized.to(device=self.device, dtype=self.dtype)  # [N,C]

        # Create sparse tensor
        latent = SparseTensor(feats=quantized, coords=coords)  # [N,C]

        use_discrete_decoder = bool(
            getattr(self.network, "use_dual_latent", False) and hasattr(self.network, "discrete_decoder")
        )
        rec = self.network.decode(
            latent,
            training=False,
            discrete_decoder=use_discrete_decoder,
        ).sample  # [N,Cout]

        # Decode
        return self._sparse_reconstruction_to_tensor(rec)

    def get_feature_dim(self) -> int:
        """Get the semantic feature dimension."""
        if hasattr(self.network, "encoder_model_channels"):
            return self.network.encoder_model_channels
        return 1152  # Default SigLIP2 SO400M

    def get_codebook_size(self) -> int:
        """Get the codebook size for discrete tokenization."""
        return getattr(self.network, "quantizer_codebook_size", 65536)


def load_tokenizer(
    checkpoint_path: str | Path,
    config_path: str | Path | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    s3_credential: str | None = None,
    strict_checkpoint: bool = True,
) -> Tokenizer:
    """Load a trained tokenizer from checkpoint.

    Args:
        checkpoint_path: Path to model checkpoint.
        config_path: Path to config file (optional, will try to auto-detect).
        device: Device for computation.
        dtype: Data type for computation.
        s3_credential: Credential file for remote legacy or DCP checkpoints.
        strict_checkpoint: Reject missing or shape-mismatched model tensors.

    Returns:
        Tokenizer instance ready for use.
    """
    checkpoint_path_str, checkpoint_path_obj, is_remote_checkpoint = _resolve_tokenizer_checkpoint(checkpoint_path)

    # Try to find config
    model = _build_tokenizer_inference_model(config_path, is_remote_checkpoint, checkpoint_path_obj)

    _restore_tokenizer_checkpoint(
        model,
        checkpoint_path_str,
        checkpoint_path_obj,
        is_remote_checkpoint,
        strict_checkpoint,
        s3_credential,
        load_dcp_model_checkpoint,
        load_torch_checkpoint,
    )

    return Tokenizer(model, device=device, dtype=dtype)


__all__ = [
    "Tokenizer",
    "load_tokenizer",
]

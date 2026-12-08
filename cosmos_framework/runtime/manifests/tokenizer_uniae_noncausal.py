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

"""UniAE S3 tokenizer wrapper for diffusion training (4x16x16 compression).

Wraps the UniAE sparse autoencoder with DenseAutoencoderRuntime (batched backend)
to provide a VideoTokenizerInterface compatible with diffusion model training.

Usage:
    from cosmos_framework.runtime.manifests.tokenizer_uniae_noncausal import UniAEVAE

    vae = UniAEVAE(
        vae_pth="s3://bucket/pretrained/tokenizers/video/cosmos/...",
        object_store_credential_path_pretrained="credentials/gcp_checkpoint.secret",
    )
    latents = vae.encode(video)   # [B, 3, T, H, W] -> [B, 48, ceil(T/4), H//16, W//16]
    recon = vae.decode(latents)   # [B, 48, T_p, H//16, W//16] -> [B, 3, 4*T_p, H, W]
"""

from collections.abc import Mapping, Sequence

import torch

from cosmos_framework.checkpoint.tokenizer_uniae import (
    _IGNORED_LEGACY_CHECKPOINT_PREFIXES as _IGNORED_LEGACY_CHECKPOINT_PREFIXES,
)
from cosmos_framework.checkpoint.tokenizer_uniae import (
    _LEGACY_CHECKPOINT_SUFFIXES as _LEGACY_CHECKPOINT_SUFFIXES,
)
from cosmos_framework.checkpoint.tokenizer_uniae import (
    _coerce_latent_norm_vector as _coerce_latent_norm_vector,
)
from cosmos_framework.checkpoint.tokenizer_uniae import (
    _derive_legacy_latent_norm_path as _derive_legacy_latent_norm_path,
)
from cosmos_framework.checkpoint.tokenizer_uniae import (
    _extract_visual_tokenizer_state_dict as _extract_visual_tokenizer_state_dict,
)
from cosmos_framework.checkpoint.tokenizer_uniae import (
    _get_dcp_unexpected_visual_keys as _get_dcp_unexpected_visual_keys,
)
from cosmos_framework.checkpoint.tokenizer_uniae import (
    _is_legacy_checkpoint_file as _is_legacy_checkpoint_file,
)
from cosmos_framework.checkpoint.tokenizer_uniae import (
    _load_latent_norm_stats as _load_latent_norm_stats,
)
from cosmos_framework.checkpoint.tokenizer_uniae import (
    _resolve_checkpoint_identity_distributed as _resolve_checkpoint_identity_distributed,
)
from cosmos_framework.checkpoint.tokenizer_uniae import (
    _validate_uniae_checkpoint_keys as _validate_uniae_checkpoint_keys,
)
from cosmos_framework.checkpoint.tokenizer_uniae import (
    load_noncausal_latent_stats,
    load_noncausal_visual_checkpoint,
)
from cosmos_framework.compatibility.diffusers.uniae import AutoencoderKL
from cosmos_framework.data.generator.processors.image_resize import get_vision_data_resolution
from cosmos_framework.inference.optimization.tokenizer.dense_runtime import DenseAutoencoderRuntime
from cosmos_framework.model.tokenizer.visual.uniae.codec import (
    count_param,
    finish_noncausal_decode,
    get_latent_num_frames,
    get_latent_temporal_positions,
    get_pixel_num_frames,
    initialize_noncausal_interface_metadata,
    initialize_noncausal_metadata,
    interface_decode,
    interface_encode,
    interface_get_latent_num_frames,
    interface_get_latent_temporal_positions,
    interface_get_pixel_num_frames,
    interface_latent_ch,
    interface_latent_chunk_duration,
    interface_pad_frames,
    interface_pixel_chunk_duration,
    interface_reset_dtype,
    interface_spatial_compression_factor,
    interface_spatial_resolution,
    interface_temporal_compression_factor,
    normalize_noncausal_moments,
    prepare_noncausal_latent,
    set_noncausal_latent_stats,
    validate_noncausal_compression,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.architecture import (
    get_siglip2_so400m_common_arch,
)
from cosmos_framework.parallelism.context import get_rank, sync_model_states
from cosmos_framework.runtime.io import easy_io as easy_io
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.manifests.tokenizer_compile import (
    compile_uniae_encode,
    compile_uniae_encode_for_cudagraphs,
)
from cosmos_framework.runtime.manifests.tokenizer_interfaces import VideoTokenizerInterface

_S3_ARCH = dict(
    **get_siglip2_so400m_common_arch(),
    use_quantizer=False,
    use_dual_latent=False,
    use_text_alignment=False,
    use_post_text_alignment=False,
)


class UniAEVAE:
    """UniAE S3 VAE wrapper for diffusion training.

    Loads the UniAE sparse autoencoder checkpoint, wraps it with
    DenseAutoencoderRuntime (batched backend for compile-friendly inference),
    and provides encode/decode in the standard [B, C, T, H, W] format.

    Latents are normalized per-channel using statistics computed from 10K images
    and 10K videos: ``normalized = (latent - mean) / std``.
    """

    def __init__(
        self,
        z_dim: int = 48,
        vae_pth: str = "",
        object_store_credential_path_pretrained: str = "",
        latent_norm_path: str = "",
        require_latent_norm_checkpoint_match: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        backend: str = "batched",
        pad_frames: int = 1,
        pixel_trim: bool = True,
        chunk_size: int | Mapping[str, int] = 16,
        encode_chunk_batch_size: int | Mapping[str, int] = 1,
    ) -> None:
        chunk_size = initialize_noncausal_metadata(
            self,
            device=device,
            chunk_size=chunk_size,
            pad_frames=pad_frames,
            encode_chunk_batch_size=encode_chunk_batch_size,
            dtype=dtype,
            z_dim=z_dim,
            pixel_trim=pixel_trim,
        )

        mean, inv_std, is_legacy_checkpoint = load_noncausal_latent_stats(
            vae_pth=vae_pth,
            latent_norm_path=latent_norm_path,
            object_store_credential_path_pretrained=object_store_credential_path_pretrained,
            z_dim=z_dim,
            dtype=dtype,
            device=device,
            require_latent_norm_checkpoint_match=require_latent_norm_checkpoint_match,
        )
        set_noncausal_latent_stats(self, mean=mean, inv_std=inv_std, z_dim=z_dim)

        # Construct the autoencoder on the requested concrete device.
        autoencoder = AutoencoderKL(
            **_S3_ARCH,
            latent_channels=z_dim,
            quantizer_feature_dim=z_dim,
        )
        autoencoder.eval()
        autoencoder.to(device=device, dtype=dtype)

        # Load checkpoint
        if vae_pth and get_rank() == 0:
            load_noncausal_visual_checkpoint(
                autoencoder=autoencoder,
                vae_pth=vae_pth,
                is_legacy_checkpoint=is_legacy_checkpoint,
                object_store_credential_path_pretrained=object_store_credential_path_pretrained,
            )
        elif vae_pth:
            autoencoder.to_empty(device=device)
        if vae_pth:
            sync_model_states(autoencoder)

        # Wrap with dense runtime for fast inference
        self.dense_runtime = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend=backend,
            pad_frames=self._pad_frames,
            pixel_trim=self._pixel_trim,
            # passing of min value makes sense in order to verify padding is not bigger than smallest chunk size
            chunk_size=min(chunk_size.values()),
        )
        self.dense_runtime.eval()

        # Freeze all parameters
        for param in self.dense_runtime.parameters():
            param.requires_grad = False

        log.info(
            f"UniAE loaded: {self.count_param() / 1e6:.1f}M params, backend={backend}, dtype={dtype}, device={device}"
        )

    def count_param(self) -> int:
        return count_param(self)

    @torch.inference_mode()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """Encode image or video to latent space.

        Boundary padding and latent trimming are handled by DenseAutoencoderRuntime
        via pad_frames and pixel_trim. Non-image inputs use UniAE's noncausal
        first-frame-alone chunking: the first source frame forms its own latent
        and the remaining frames are encoded in resolution-specific chunks with
        pad_frames replicated on both sides.

        Args:
            video: [B, 3, T, H, W] or [B, 3, H, W] (image) in range [-1, 1].
                   For videos, (T - 1) must either fill whole content chunks or
                   leave a tail whose frame count plus 2 * pad_frames is divisible
                   by the temporal compression factor.

        Returns:
            latent: [B, z_dim, ceil(T/4), H//16, W//16]
                    For single-image input, ceil(T/4) = 1.
        """
        # Handle image input: [B, C, H, W] -> [B, C, 1, H, W].
        # Do NOT expand here — pass 1 frame so encode_moments detects is_image=True
        # and handles the temporal padding internally without noncausal chunking.
        if video.ndim == 4:
            video = video.unsqueeze(2)

        B, C, T, H, W = video.shape

        res_key = get_vision_data_resolution((H, W))
        if res_key not in self.chunk_size:
            raise ValueError(
                f"Unsupported resolution key '{res_key}' for input shape ({H}, {W}). "
                f"Supported keys: {list(self.chunk_size.keys())}"
            )
        full_chunk_size = self.chunk_size[res_key]
        chunk_size = full_chunk_size - 2 * self._pad_frames
        encode_chunk_batch_size = self.encode_chunk_batch_size[res_key]
        # Convert to channels-last [B, T, H, W, C] for dense runtime
        video_cl = video.permute(0, 2, 3, 4, 1).contiguous().to(dtype=self.dtype)

        # Encode with UniAE's content chunk size; dense_runtime adds pad_frames at
        # noncausal chunk boundaries and trims boundary latents internally.
        # Returns [B, T_p, H_p, W_p, 2*z_dim].
        moments = self.dense_runtime.encode(
            video_cl,
            sample_posterior=False,
            chunk_raw_frames=chunk_size,
            encode_chunk_batch_size=encode_chunk_batch_size,
        )

        return normalize_noncausal_moments(self, moments=moments)

    @torch.inference_mode()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent to image or video.

        Args:
            latent: [B, z_dim, T_p, H_p, W_p]

        Returns:
            video: [B, 3, T, H, W] in range [-1, 1]
        """
        latent, latent_cl = prepare_noncausal_latent(self, latent=latent)

        # Use the resolution-specific encoder chunk size so each chunk is decoded
        # independently with correct boundary trimming.  Decoding all latents at once
        # would apply trim only at the outer edges, producing wrong pixel counts for
        # multi-chunk videos.  Derive resolution from latent spatial dims.
        _, _, H_p, W_p = latent.shape[1:]
        res_key = get_vision_data_resolution(
            (H_p * self._spatial_compression_factor, W_p * self._spatial_compression_factor)
        )
        if res_key not in self.chunk_size:
            raise ValueError(
                f"Unsupported resolution key '{res_key}' for latent shape ({H_p}, {W_p}). "
                f"Supported keys: {list(self.chunk_size.keys())}"
            )
        chunk_raw_frames = self.chunk_size[res_key]
        decoded = self.dense_runtime.decode(latent_cl, chunk_raw_frames=chunk_raw_frames)

        return finish_noncausal_decode(decoded=decoded)

    def get_latent_num_frames(self, num_pixel_frames: int, resolution: str | None = None) -> int:
        return get_latent_num_frames(self, num_pixel_frames=num_pixel_frames, resolution=resolution)

    def get_pixel_num_frames(self, num_latent_frames: int, resolution: str | None = None) -> int:
        return get_pixel_num_frames(self, num_latent_frames=num_latent_frames, resolution=resolution)

    def get_latent_temporal_positions(
        self,
        num_pixel_frames: int,
        resolution: str | None = None,
        num_latent_frames: int | None = None,
    ) -> torch.Tensor:
        """Return UniAE latent temporal coordinates in source-frame / tcf units.

        UniAE keeps noncausal padded boundary latents. Those latents should not be
        assigned uniformly increasing temporal IDs, because each latent summarizes
        the right edge of its padded temporal patch.
        """
        return get_latent_temporal_positions(
            self, num_pixel_frames=num_pixel_frames, resolution=resolution, num_latent_frames=num_latent_frames
        )


class UniAEVAEInterface(VideoTokenizerInterface):
    """Full VideoTokenizerInterface wrapper for diffusion training config integration."""

    def __init__(
        self,
        bucket_name: str = "",
        object_store_credential_path_pretrained: str = "",
        vae_path: str = "",
        latent_norm_path: str = "",
        require_latent_norm_checkpoint_match: bool = False,
        encode_chunk_frames: int | Mapping[str, int] = 16,
        encode_chunk_batch_size: int | Mapping[str, int] = 1,
        spatial_compression_factor: int = 16,
        temporal_compression_factor: int = 4,
        pad_frames: int = 1,
        pixel_trim: bool = True,
        backend: str = "batched_with_padding",
        causal: bool = False,
    ) -> None:
        validate_noncausal_compression(
            spatial_compression_factor=spatial_compression_factor,
            temporal_compression_factor=temporal_compression_factor,
        )
        super().__init__(object_store_credential_path_pretrained or None)
        initialize_noncausal_interface_metadata(
            self,
            causal=causal,
            spatial_compression_factor=spatial_compression_factor,
            temporal_compression_factor=temporal_compression_factor,
            encode_chunk_frames=encode_chunk_frames,
            pad_frames=pad_frames,
            encode_chunk_batch_size=encode_chunk_batch_size,
        )

        vae_full_path = vae_path
        latent_norm_full_path = latent_norm_path
        if bucket_name and not vae_path.startswith("s3://"):
            vae_full_path = f"s3://{bucket_name}/{vae_path}"
        if bucket_name and latent_norm_path and not latent_norm_path.startswith("s3://"):
            latent_norm_full_path = f"s3://{bucket_name}/{latent_norm_path}"

        self.vae = UniAEVAE(
            vae_pth=vae_full_path,
            object_store_credential_path_pretrained=object_store_credential_path_pretrained,
            latent_norm_path=latent_norm_full_path,
            require_latent_norm_checkpoint_match=require_latent_norm_checkpoint_match,
            pad_frames=pad_frames,
            pixel_trim=pixel_trim,
            backend=backend,
            chunk_size=self.encode_chunk_frames,
            encode_chunk_batch_size=self.encode_chunk_batch_size,
        )
        self.is_compiled = False

    def reset_dtype(self) -> None:
        interface_reset_dtype(self)

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        return interface_encode(self, state=state)

    def compile_encode_for_cudagraphs(
        self,
        *,
        mode: str = "reduce-overhead",
        fullgraph: bool = False,
        dynamic: bool = False,
        backend: str = "inductor",
    ) -> None:
        """Compile the encode function for CUDA graphs."""
        compile_uniae_encode_for_cudagraphs(self, mode=mode, fullgraph=fullgraph, dynamic=dynamic, backend=backend)

    @torch.inference_mode()
    def compile_encode(
        self,
        warmup_resolutions: Sequence[str],
        output_dir: str | None = None,
        aspect_ratio: str | None = None,
        backend: str | None = "inductor",
        mode: str | None = "reduce-overhead",
        fullgraph: bool = False,
        dynamic: bool = False,
    ) -> None:
        """Compile the encode function for the given resolutions."""
        return compile_uniae_encode(
            self,
            warmup_resolutions=warmup_resolutions,
            output_dir=output_dir,
            aspect_ratio=aspect_ratio,
            backend=backend,
            mode=mode,
            fullgraph=fullgraph,
            dynamic=dynamic,
        )

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return interface_decode(self, latent=latent)

    def get_latent_num_frames(self, num_pixel_frames: int, resolution: str | None = None) -> int:
        return interface_get_latent_num_frames(self, num_pixel_frames=num_pixel_frames, resolution=resolution)

    def get_pixel_num_frames(self, num_latent_frames: int, resolution: str | None = None) -> int:
        return interface_get_pixel_num_frames(self, num_latent_frames=num_latent_frames, resolution=resolution)

    def get_latent_temporal_positions(
        self,
        num_pixel_frames: int,
        resolution: str | None = None,
        num_latent_frames: int | None = None,
    ) -> torch.Tensor:
        return interface_get_latent_temporal_positions(
            self, num_pixel_frames=num_pixel_frames, resolution=resolution, num_latent_frames=num_latent_frames
        )

    @property
    def spatial_compression_factor(self) -> int:
        return interface_spatial_compression_factor(self)

    @property
    def temporal_compression_factor(self) -> int:
        return interface_temporal_compression_factor(self)

    @property
    def spatial_resolution(self):
        interface_spatial_resolution(self)

    @property
    def pixel_chunk_duration(self):
        interface_pixel_chunk_duration(self)

    @property
    def latent_chunk_duration(self):
        interface_latent_chunk_duration(self)

    @property
    def pad_frames(self) -> int:
        return interface_pad_frames(self)

    @property
    def latent_ch(self) -> int:
        return interface_latent_ch(self)

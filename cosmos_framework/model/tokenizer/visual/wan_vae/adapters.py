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

from collections.abc import Generator
from contextlib import contextmanager

import torch
import torch.nn as nn


class Wan2pt1VAEAdapter:
    @property
    def dtype(self):
        return self.model.dtype

    def reset_dtype(self):
        pass

    def clear_cache(self):
        """Clear the feature cache for both encoder and decoder."""
        self.model.model.clear_cache()

    def encode(self, state: torch.Tensor) -> torch.Tensor:  # state: [B,3,T,H,W] -> [B,C,T//4,H//8,W//8]
        latents = self.model.encode(state, clear_encoder_cache=not self.keep_encoder_cache)  # [B,C,T//4,H//8,W//8]
        num_frames = latents.shape[2]
        if num_frames == 1:
            return (latents - self.model.img_mean.type_as(latents)) / self.model.img_std.type_as(
                latents
            )  # [B,C,1,H//8,W//8]
        else:
            return (latents - self.model.video_mean[:, :, :num_frames].type_as(latents)) / self.model.video_std[
                :, :, :num_frames
            ].type_as(latents)  # [B,C,T//4,H//8,W//8]

    def decode(self, latent: torch.Tensor) -> torch.Tensor:  # latent: [B,C,T_latent,H_latent,W_latent] -> [B,3,T,H,W]
        num_frames = latent.shape[2]
        if num_frames == 1:
            return self.model.decode(
                (latent * self.model.img_std.type_as(latent)) + self.model.img_mean.type_as(latent),
                clear_decoder_cache=not self.keep_decoder_cache,
            )  # [B,3,1,H,W]
        else:
            return self.model.decode(
                (latent * self.model.video_std[:, :, :num_frames].type_as(latent))
                + self.model.video_mean[:, :, :num_frames].type_as(latent),
                clear_decoder_cache=not self.keep_decoder_cache,
            )  # [B,3,T,H,W]

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return 1 + (num_pixel_frames - 1) // 4

    def get_pixel_num_frames(self, num_latent_frames: int, **kwargs) -> int:
        return (num_latent_frames - 1) * 4 + 1

    @property
    def spatial_compression_factor(self):
        return 8

    @property
    def temporal_compression_factor(self):
        return 4

    @property
    def pixel_chunk_duration(self):
        return self.chunk_duration

    @property
    def latent_chunk_duration(self):
        return self.get_latent_num_frames(self.chunk_duration)

    @property
    def latent_ch(self):
        return 16

    @property
    def spatial_resolution(self):
        return 512

    @property
    def name(self):
        return "wan2pt1_tokenizer"


class Wan2pt2VAEAdapter:
    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype

    def reset_dtype(self) -> None:
        pass

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return 1 + (num_pixel_frames - 1) // 4

    def get_pixel_num_frames(self, num_latent_frames: int, **kwargs) -> int:
        return (num_latent_frames - 1) * 4 + 1

    @property
    def spatial_compression_factor(self) -> int:
        return self._spatial_compression_factor

    @property
    def temporal_compression_factor(self) -> int:
        return self._temporal_compression_factor

    @property
    def pixel_chunk_duration(self) -> int:
        return self.chunk_duration

    @property
    def latent_chunk_duration(self) -> int:
        return self.get_latent_num_frames(self.chunk_duration)

    @property
    def latent_ch(self) -> int:
        return 48

    @property
    def spatial_resolution(self) -> int:
        return 512

    @property
    def name(self) -> str:
        return "wan2pt2_tokenizer"


class Wan2pt1Codec:
    def count_param(self):
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def encode(self, videos, clear_encoder_cache=True):  # videos: [B,3,T,H,W] -> [B,z_dim,T//4,H//8,W//8]
        """
        videos: A list of videos each with shape [C, T, H, W].
        """
        in_dtype = videos.dtype
        with self.context:
            if not self.is_amp:
                videos = videos.to(self.dtype)
            latent = self.model.encode(videos, self.scale, clear_encoder_cache)  # [B,z_dim,T//4,H//8,W//8]
        latent = latent.to(in_dtype)
        return latent.contiguous()  # [B,z_dim,T//4,H//8,W//8]

    @torch.no_grad()
    def decode(self, zs, clear_decoder_cache=True):  # zs: [B,z_dim,T_latent,H_latent,W_latent] -> [B,3,T,H,W]
        in_dtype = zs.dtype
        with self.context:
            if not self.is_amp:
                zs = zs.to(self.dtype)
            video_recon = self.model.decode(zs, self.scale, clear_decoder_cache)  # [B,3,T,H,W]
        video_recon = video_recon.to(in_dtype)
        return video_recon  # [B,3,T,H,W]


class Wan2pt2Codec:
    def count_param(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def encode(self, videos: torch.Tensor) -> torch.Tensor:
        """Encode a batch of videos.

        AOT-compiled chunk functions (if installed on ``self.model`` via
        :meth:`Wan2pt2VAEInterface.compile_encode`)
        are dispatched from inside ``WanVAE_.encode`` at the per-chunk level,
        preserving the chunked encoding loop and temporal padding logic.

        Args:
            videos: Tensor of shape ``[B, C, T, H, W]``.

        Returns:
            Tensor of shape ``[B, z_dim, T//4, H//16, W//16]``.
        """
        in_dtype = videos.dtype
        videos = videos.to(self.dtype)
        latent = self.model.encode(videos, self.scale)
        latent = latent.to(in_dtype)
        return latent

    @torch.no_grad()
    def encode_streaming(
        self,
        videos: torch.Tensor,  # [B,3,T,H,W]
    ) -> torch.Tensor:  # [B,z_dim,T_latent,H//16,W//16]
        """Encode the next chunk in the current causal encoder session.

        Args:
            videos: Tensor of shape ``[B, C, T, H, W]``. The first call must
                contain one frame; later calls must contain ``4 * N`` frames.

        Returns:
            Tensor of shape ``[B, z_dim, T_latent, H//16, W//16]``.
        """
        in_dtype = videos.dtype
        videos = videos.to(self.dtype)  # [B,3,T,H,W]
        latent = self.model.encode_streaming(videos, self.scale)  # [B,z_dim,T_latent,H//16,W//16]
        latent = latent.to(in_dtype)  # [B,z_dim,T_latent,H//16,W//16]
        return latent  # [B,z_dim,T_latent,H//16,W//16]

    def clear_encoder_cache(self) -> None:
        """Clear retained causal encoder state."""
        self.model.clear_encoder_cache()

    @torch.no_grad()
    def decode(self, zs: torch.Tensor, clear_decoder_cache: bool = True) -> torch.Tensor:
        """Decode a batch of latent tensors.

        Args:
            zs: Tensor of shape ``[B, z_dim, T, H, W]``.
            clear_decoder_cache: Whether to clear the decoder cache between decode calls.

        Returns:
            Tensor of shape ``[B, C, T, H, W]``.
        """
        in_dtype = zs.dtype
        zs = zs.to(self.dtype)
        video_recon = self.model.decode(zs, self.scale, clear_decoder_cache)
        video_recon = video_recon.to(in_dtype)
        return video_recon


class Wan2pt2Decoder:
    @property
    def encoder_cache_enabled(self) -> bool:
        """Whether causal encoder history is retained between encode calls."""
        return getattr(self, "_keep_encoder_cache", False)

    @property
    def decoder_cache_enabled(self) -> bool:
        """Whether causal decoder history is retained between decode calls."""
        return getattr(self, "_keep_decoder_cache", False)

    @property
    def active_decoder(self) -> nn.Module:
        """Return the decoder selected for model latents.

        The default is the inner Wan decoder. ``set_decoder`` replaces only
        this decode half; the Wan encoder remains available through ``encode``.
        """
        decoder_override = getattr(self, "_decoder_override", None)
        if decoder_override is not None:
            return decoder_override
        return self.model.model

    def get_output_range(self) -> str:
        """Return the active decoder's pixel-output range contract.

        An installed decoder reports its own range here, unlike
        ``WanVideoCodec``, which maps a ``"[0,1]"`` decoder onto Wan's ``"[-1,1]"``.
        """
        return self.active_decoder.get_output_range()

    def set_decoder(self, decoder: nn.Module) -> None:
        """Install a model-latent decoder while retaining the Wan encoder."""
        if self.decoder_scope_active:
            raise RuntimeError("Cannot replace the decoder while a cached decode scope is active.")
        clear_decoder_cache = getattr(decoder, "clear_decoder_cache", None)
        if not callable(clear_decoder_cache):
            raise ValueError("A Wan decoder override must provide clear_decoder_cache().")
        get_output_range = getattr(decoder, "get_output_range", None)
        output_range = get_output_range() if callable(get_output_range) else None
        if output_range not in {"[-1,1]", "[0,1]"}:
            raise ValueError("Decoder override must provide get_output_range() returning '[-1,1]' or '[0,1]'.")
        self._decoder_override = decoder
        clear_decoder_cache()

    @property
    def decoder_scope_active(self) -> bool:
        """Whether a cached-decoder scope currently owns the decoder history."""
        return getattr(self, "_decoder_scope_active", False)

    @contextmanager
    def use_cached_decoder(self) -> Generator[None, None, None]:
        """Enable decoder-cache reuse for sequential decode calls.

        A cached scope represents one generation and keeps one decoder active
        for its complete cache lifecycle. ``set_decoder`` rejects replacements
        until the scope exits. Only one cached decoder scope may be active.
        Entry and exit clear history; exit restores the prior caching setting.
        """
        if self.decoder_scope_active:
            raise RuntimeError("A cached decoder scope is already active.")
        previous_setting = self.decoder_cache_enabled
        decoder = self.active_decoder
        decoder.clear_decoder_cache()
        self._decoder_scope_active = True
        self._keep_decoder_cache = True
        try:
            yield
        finally:
            try:
                decoder.clear_decoder_cache()
            finally:
                self._keep_decoder_cache = previous_setting
                self._decoder_scope_active = False

    @contextmanager
    def use_cached_encoder(self) -> Generator[None, None, None]:
        """Retain causal encoder state across condition-chunk encode calls.

        The scope owns the complete cache lifecycle, so state cannot leak from
        one inference request to another, including when generation raises.
        """
        if getattr(self, "_keep_encoder_cache", False):
            raise RuntimeError("A cached encoder scope is already active.")
        self.model.clear_encoder_cache()
        self._keep_encoder_cache = True
        try:
            yield
        finally:
            self.model.clear_encoder_cache()
            self._keep_encoder_cache = False

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        """Encode a batch of videos.

        Args:
            state: Tensor of shape ``[B, C, T, H, W]``.

        Returns:
            Tensor of shape ``[B, z_dim, T//4, H//16, W//16]``.
        """
        if getattr(self, "_keep_encoder_cache", False):
            return self.model.encode_streaming(state)  # [B,z_dim,T_latent,H//16,W//16]
        return self.model.encode(state)  # [B,z_dim,T_latent,H//16,W//16]

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode a batch of latent tensors.

        Args:
            latent: Tensor of shape ``[B, z_dim, T, H, W]``.

        Returns:
            Tensor of shape ``[B, C, T, H, W]``.
        """
        decoder_override = getattr(self, "_decoder_override", None)
        if decoder_override is not None:
            return decoder_override(
                latent,
                clear_decoder_cache=not self._keep_decoder_cache,
            )  # [B,3,T,H,W]
        return self.model.decode(latent, clear_decoder_cache=not self._keep_decoder_cache)  # [B,3,T,H,W]

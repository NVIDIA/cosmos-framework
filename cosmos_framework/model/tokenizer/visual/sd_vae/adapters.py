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

"""Stable Diffusion codec methods; construction belongs to the runtime manifest."""

import torch


class StableDiffusionVAEAdapter:
    """Stable Diffusion AutoencoderKL adapter using the shared video tokenizer interface."""

    @property
    def dtype(self) -> torch.dtype:
        """Model compute dtype."""
        return self._dtype

    def reset_dtype(self) -> None:
        """Reset the dtype of the model."""
        self.model.to(device=self.device, dtype=self._dtype)

    @torch.no_grad()
    def encode(self, state: torch.Tensor) -> torch.Tensor:
        """Encode normalized pixels in [-1, 1] to scaled SD VAE latents."""
        if state.dim() != 5:
            raise ValueError(f"Expected state tensor [B,3,T,H,W], got shape {tuple(state.shape)}.")
        batch_size, channels, num_frames, height, width = state.shape
        if channels != 3:
            raise ValueError(f"Expected 3 input channels, got {channels}.")

        frames = state.permute(0, 2, 1, 3, 4).contiguous()  # [B,T,3,H,W]
        frames = frames.view(batch_size * num_frames, channels, height, width)  # [B*T,3,H,W]
        frames = frames.to(device=self.device, dtype=self._dtype)  # [B*T,3,H,W]

        posterior = self.model.encode(frames).latent_dist
        if self.sample_posterior:
            latents_2d = posterior.sample()  # [B*T,4,H//8,W//8]
        else:
            latents_2d = posterior.mode()  # [B*T,4,H//8,W//8]
        latents_2d = latents_2d * self.scaling_factor  # [B*T,4,H//8,W//8]

        latent_channels = latents_2d.shape[1]
        latent_height = latents_2d.shape[2]
        latent_width = latents_2d.shape[3]
        latents = latents_2d.view(
            batch_size, num_frames, latent_channels, latent_height, latent_width
        )  # [B,T,4,H//8,W//8]
        latents = latents.permute(0, 2, 1, 3, 4).contiguous()  # [B,4,T,H//8,W//8]
        return latents

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode scaled SD VAE latents to normalized pixels in [-1, 1]."""
        if latent.dim() != 5:
            raise ValueError(f"Expected latent tensor [B,4,T,H,W], got shape {tuple(latent.shape)}.")
        batch_size, channels, num_frames, height, width = latent.shape
        if channels != self._latent_ch:
            raise ValueError(f"Expected {self._latent_ch} latent channels, got {channels}.")

        latents_2d = latent.permute(0, 2, 1, 3, 4).contiguous()  # [B,T,4,H,W]
        latents_2d = latents_2d.view(batch_size * num_frames, channels, height, width)  # [B*T,4,H,W]
        latents_2d = latents_2d.to(device=self.device, dtype=self._dtype) / self.scaling_factor  # [B*T,4,H,W]

        decoded_2d = self.model.decode(latents_2d).sample  # [B*T,3,H*8,W*8]
        decoded_height = decoded_2d.shape[2]
        decoded_width = decoded_2d.shape[3]
        decoded = decoded_2d.view(batch_size, num_frames, 3, decoded_height, decoded_width)  # [B,T,3,H*8,W*8]
        decoded = decoded.permute(0, 2, 1, 3, 4).contiguous()  # [B,3,T,H*8,W*8]
        return decoded

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        """Get number of latent frames from pixel frames."""
        return num_pixel_frames

    def get_pixel_num_frames(self, num_latent_frames: int) -> int:
        """Get number of pixel frames from latent frames."""
        return num_latent_frames

    @property
    def spatial_compression_factor(self) -> int:
        """Spatial compression factor."""
        return self.spatial_compression

    @property
    def temporal_compression_factor(self) -> int:
        """Temporal compression factor."""
        return self.temporal_compression

    @property
    def spatial_resolution(self) -> int:
        """Spatial resolution."""
        return self._spatial_resolution

    @property
    def pixel_chunk_duration(self) -> int:
        """Pixel chunk duration."""
        return self.chunk_duration

    @property
    def latent_chunk_duration(self) -> int:
        """Latent chunk duration."""
        return self.get_latent_num_frames(self.chunk_duration)

    @property
    def latent_ch(self) -> int:
        """Number of latent channels."""
        return self._latent_ch

    @property
    def name(self) -> str:
        """Name of the tokenizer."""
        return "sd_vae_tokenizer"

    def count_param(self) -> int:
        """Count the number of parameters in the model."""
        return sum(parameter.numel() for parameter in self.model.parameters())


class FluxVAEAdapter:
    """Flux VAE interface for image tokenization."""

    @property
    def dtype(self):
        return self._dtype

    def reset_dtype(self):
        """Reset the dtype of the model."""
        self.model = self.model.to(self._dtype)

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        """Encode input tensor to latent space."""
        with torch.no_grad():
            # Ensure input is in the right format (B, C, H, W)
            if state.dim() == 5:  # Video input (B, C, T, H, W)
                # For video, we'll process frame by frame
                batch_size, channels, time, height, width = state.shape
                state = state.permute(0, 2, 1, 3, 4).contiguous().view(-1, channels, height, width)  # [B*T,C,H,W]
                latents = self.model.encode(state)  # [B*T,C,H//8,W//8]
                # Reshape back to video format
                latent_channels = latents.shape[1]
                latent_height = latents.shape[2]
                latent_width = latents.shape[3]
                latents = latents.view(
                    batch_size, time, latent_channels, latent_height, latent_width
                )  # [B,T,C,H//8,W//8]
                latents = latents.permute(0, 2, 1, 3, 4).contiguous()  # [B,C,T,H//8,W//8]
            else:  # Image input (B, C, H, W)
                latents = self.model.encode(state)  # [B,C,H//8,W//8]

            return latents

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent tensor to pixel space."""
        with torch.no_grad():
            if latent.dim() == 5:  # Video latent (B, C, T, H, W)
                batch_size, channels, time, height, width = latent.shape
                latent = latent.permute(0, 2, 1, 3, 4).contiguous().view(-1, channels, height, width)  # [B*T,C,H,W]
                decoded = self.model.decode(latent)  # [B*T,3,H*8,W*8]
                # Reshape back to video format
                pixel_channels = decoded.shape[1]
                pixel_height = decoded.shape[2]
                pixel_width = decoded.shape[3]
                decoded = decoded.view(batch_size, time, pixel_channels, pixel_height, pixel_width)  # [B,T,3,H*8,W*8]
                decoded = decoded.permute(0, 2, 1, 3, 4).contiguous()  # [B,3,T,H*8,W*8]
            else:  # Image latent (B, C, H, W)
                decoded = self.model.decode(latent)  # [B,3,H*8,W*8]

            return decoded

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        """Get number of latent frames from pixel frames."""
        return num_pixel_frames  # Flux VAE doesn't compress temporally

    def get_pixel_num_frames(self, num_latent_frames: int, **kwargs) -> int:
        """Get number of pixel frames from latent frames."""
        return num_latent_frames  # Flux VAE doesn't compress temporally

    @property
    def spatial_compression_factor(self):
        """Spatial compression factor."""
        return self.spatial_compression

    @property
    def temporal_compression_factor(self):
        """Temporal compression factor."""
        return self.temporal_compression

    @property
    def spatial_resolution(self):
        """Spatial resolution."""
        return 256  # Flux VAE default resolution

    @property
    def pixel_chunk_duration(self):
        """Pixel chunk duration."""
        return self.chunk_duration

    @property
    def latent_chunk_duration(self):
        """Latent chunk duration."""
        return self.get_latent_num_frames(self.chunk_duration)

    @property
    def latent_ch(self):
        """Number of latent channels."""
        return 16  # From FluxAEParams.z_channels

    @property
    def name(self):
        """Name of the tokenizer."""
        return "flux_tokenizer"

    def count_param(self):
        """Count the number of parameters in the model."""
        return sum(p.numel() for p in self.model.parameters())

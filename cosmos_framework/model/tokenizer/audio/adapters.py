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

"""AVAE public tokenizer methods: latent normalization, sample bookkeeping and properties."""

import torch


class AVAEAdapter:
    @property
    def dtype(self) -> torch.dtype:
        """Current dtype of the model."""
        return self.model.dtype

    def reset_dtype(self) -> None:
        """Reset the dtype of the model."""
        self.model.model = self.model.model.to(self.model.dtype)

    def encode(self, audio: torch.Tensor, force_pad: bool = False) -> torch.Tensor:
        """Encode audio to latent representation.

        Args:
            audio: [B,C,T_audio]

        Returns:
            [B,io_channels,T_latent]

        Normalization depends on normalization_type:
        - "none": No normalization
        - "tanh": latent = tanh(raw_latent / tanh_input_scale) * tanh_output_scale
        - "mean_std": latent = (raw_latent - latent_mean) / latent_std
        """
        latent = self.model.encode(audio, force_pad=force_pad)  # [B,io_channels,T_latent]

        # Apply normalization based on type
        if self._normalization_type == "tanh":
            in_dtype = latent.dtype
            latent = latent.float()  # [B,io_channels,T_latent]
            latent = torch.tanh(latent / self._tanh_input_scale) * self._tanh_output_scale  # [B,io_channels,T_latent]
            latent = latent.to(in_dtype)  # [B,io_channels,T_latent]
        elif self._normalization_type == "mean_std":
            in_dtype = latent.dtype
            latent = latent.float()  # [B,io_channels,T_latent]
            # Handle both scalar and tensor (per-channel) mean/std
            mean = self._latent_mean
            std = self._latent_std
            if isinstance(mean, torch.Tensor):
                mean = mean.to(latent.device)  # [1,io_channels,1]
            if isinstance(std, torch.Tensor):
                std = std.to(latent.device)  # [1,io_channels,1]
            latent = (latent - mean) / std  # [B,io_channels,T_latent]
            latent = latent.to(in_dtype)  # [B,io_channels,T_latent]

        return latent  # [B,io_channels,T_latent]

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to audio.

        Args:
            latent: [B,io_channels,T_latent]

        Returns:
            [B,C,T_audio]

        Denormalization depends on normalization_type:
        - "none": No denormalization
        - "tanh": raw_latent = atanh(clamp(latent / tanh_output_scale)) * tanh_input_scale
        - "mean_std": raw_latent = latent * latent_std + latent_mean
        """
        # Apply denormalization based on type
        if self._normalization_type == "tanh":
            in_dtype = latent.dtype
            latent = latent.float()  # [B,io_channels,T_latent]
            # Clamp to valid atanh range to avoid inf
            latent = torch.clamp(
                latent / self._tanh_output_scale,
                -self._tanh_clamp,
                self._tanh_clamp,
            )  # [B,io_channels,T_latent]
            latent = torch.atanh(latent) * self._tanh_input_scale  # [B,io_channels,T_latent]
            latent = latent.to(in_dtype)  # [B,io_channels,T_latent]
        elif self._normalization_type == "mean_std":
            in_dtype = latent.dtype
            latent = latent.float()  # [B,io_channels,T_latent]
            # Handle both scalar and tensor (per-channel) mean/std
            mean = self._latent_mean
            std = self._latent_std
            if isinstance(mean, torch.Tensor):
                mean = mean.to(latent.device)  # [1,io_channels,1]
            if isinstance(std, torch.Tensor):
                std = std.to(latent.device)  # [1,io_channels,1]
            latent = latent * std + mean  # [B,io_channels,T_latent]
            latent = latent.to(in_dtype)  # [B,io_channels,T_latent]

        return self.model.decode(latent)  # [B,C,T_audio]

    def get_latent_num_samples(self, num_audio_samples: int) -> int:
        """Calculate number of latent samples from audio samples."""
        return num_audio_samples // self.temporal_compression_factor

    def get_audio_num_samples(self, num_latent_samples: int) -> int:
        """Calculate number of audio samples from latent samples."""
        return num_latent_samples * self.temporal_compression_factor

    @property
    def temporal_compression_factor(self) -> int:
        """Temporal compression factor (hop size)."""
        return self._hop_size

    @property
    def sample_rate(self) -> int:
        """Audio sample rate in Hz."""
        return self._sample_rate

    @property
    def audio_channels(self) -> int:
        """Number of audio channels."""
        return self._audio_channels

    @property
    def latent_ch(self) -> int:
        """Number of latent channels."""
        return self._io_channels

    @property
    def name(self) -> str:
        """Name of the tokenizer."""
        return "avae_tokenizer"

    def count_param(self) -> int:
        """Count the number of parameters in the model."""
        return self.model.count_param()

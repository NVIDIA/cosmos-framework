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

"""AVAE plain-holder codec math: parameter count, encode and decode over ``self.model``."""

import torch


class AVAECodec:
    def count_param(self) -> int:
        """Count model parameters."""
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def encode(self, audio: torch.Tensor, force_pad: bool = False) -> torch.Tensor:
        """
        Encode audio to latent representation.

        Args:
            audio: Audio tensor of shape [B,C,T_audio]
            force_pad: Whether to force padding to hop_size alignment

        Returns:
            Latent tensor of shape [B,io_channels,T_latent]
        """
        in_dtype = audio.dtype
        x = audio.clone().to(self.device)  # [B,C,T_audio]

        # Normalize volume (in original dtype for precision)
        if self.normalize_volume:
            x = x / (x.abs().max() + 1e-5) * 0.95  # [B,C,T_audio]

        # Padding logic
        # Note: AVAEModel is always in eval mode, so we always pad unless explicitly disabled
        # This matches the intended behavior where models in eval mode should pad for inference
        if force_pad or not self.model.training:
            x_len = x.shape[-1]
            pad_amount = (self.hop_size - (x_len % self.hop_size)) % self.hop_size
            if pad_amount > 0:
                x = torch.nn.functional.pad(x, (0, pad_amount), mode="constant", value=0)  # [B,C,T_audio_padded]

        # Convert to model dtype AFTER normalization and padding (matches avae.py behavior)
        x = x.to(self.dtype)  # [B,C,T_audio_padded]

        # Encode
        # Audio clip lengths vary continuously (not bucketed), so cudnn.benchmark's
        # shape-keyed algorithm cache never stabilizes here and instead re-runs a full
        # algorithm search on nearly every call. Disable it locally for this conv1d
        # stack; the actual GPU compute per call is small enough that the heuristic
        # algorithm choice is negligible next to the cost of the repeated search.
        with torch.backends.cudnn.flags(benchmark=False, deterministic=True):
            enc_return_dict = self.model.encode(x)
        if isinstance(enc_return_dict, dict) and "latent" in enc_return_dict:
            latent = enc_return_dict["latent"]  # [B,io_channels,T_latent]
        else:
            latent = enc_return_dict  # [B,io_channels,T_latent]

        return latent.to(in_dtype)  # [B,io_channels,T_latent]

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Decode latent representation to audio.

        Args:
            latent: Latent tensor of shape [B,io_channels,T_latent]

        Returns:
            Audio tensor of shape [B,C,T_audio]
        """
        in_dtype = latent.dtype
        # Convert to device first, then to model dtype (matches avae.py behavior)
        z = latent.to(self.device)  # [B,io_channels,T_latent]
        z = z.to(self.dtype)  # [B,io_channels,T_latent]

        # Decode
        # See the matching note in encode(): variable-length latents defeat cudnn.benchmark's
        # algorithm cache for this conv1d stack, so disable it locally to avoid repeated searches.
        with torch.backends.cudnn.flags(benchmark=False, deterministic=True):
            if hasattr(self.model, "decode"):
                dec_return_dict = self.model.decode(z)
                audio_out = dec_return_dict["decoder_out"]  # [B,C,T_audio]
            else:
                audio_out = self.model.decoder(z)  # [B,C,T_audio]

        # Clamp to valid audio range
        audio_out = torch.clamp(audio_out, min=-1.0, max=1.0)  # [B,C,T_audio]

        return audio_out.to(in_dtype)  # [B,C,T_audio]

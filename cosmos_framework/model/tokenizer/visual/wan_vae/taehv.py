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

"""TAEHV Super-to-Wan 2.2 decoder adapter.

The decoder architecture and checkpoint format are compatible with upstream
TAEHV (MIT, https://github.com/madebyollin/taehv). This module intentionally
contains only the decoder: Cosmos3 continues to generate standard Wan 2.2
latents and uses this module as a drop-in replacement for Wan's VAE decoder.

It adapts TAEHV's decoder, tensor layout, pixel range, and streaming state to
satisfy the interface expected by Wan/Cosmos3:

    Wan model latent -> TAEHV decoder adapter -> Cosmos3/Wan-compatible video output

Checkpoint ownership
--------------------
The public TAEHV checkpoint is an autoencoder state dictionary with two
namespaces:

    encoder.*: video pixels -> latent
    decoder.*: latent -> video pixels

Cosmos already owns the encoder and the diffusion model that generates Wan
latents, so this module constructs and loads the complete TAEHV *decoder* only.
It intentionally discards ``encoder.*`` checkpoint tensors as unused, extracts
every ``decoder.*`` tensor, and loads those tensors.

Data flow during one generated video
------------------------------------
``model.decode`` is replaced with this adapter. The same decoder supports both
normal/bidirectional generation and autoregressive streaming:

    1. Wan diffusion model emits standard model latents [B,48,T,H,W].
    2. Normal/bidirectional generation passes the complete latent video in one
       decode call. Autoregressive generation passes successive latent chunks
       while ``use_cached_decoder`` scopes the state for one video.
    3. The adapter receives each latent tensor directly. It does not apply Wan VAE
       latent mean/std normalization because TAEHV was trained to decode the
       model latents themselves.
    4. The adapter folds time into batch, [B,48,T,H,W] -> [B*T,48,H,W], and
       applies the TAEHV decoder's mostly-2D spatial layers.
    5. Every temporal memory block combines the current feature with the
       preceding feature. For one complete decode, that predecessor comes from
       an earlier timestep in the same input. For streaming, the adapter saves
       the final feature from a chunk and uses it as the predecessor for the
       next chunk. The cache is reset at each video boundary.
    6. The decoder spatially upsamples 16x and temporally upsamples 4x. Its
       final PixelShuffle produces [B,3,T_out,16H,16W] pixels in [0,1].
    7. The first decode of every video drops initial causal warm-up frames.

The two I4-specific adaptations from the small upstream reference module are:

* I4 represents videos as ``[B,C,T,H,W]`` whereas the 2D TAEHV layers operate
  on ``[B*T,C,H,W]``. ``forward`` performs that flatten/unflatten conversion.
* Cosmos3 decodes autoregressive samples in temporal chunks. Upstream TAEHV
  decodes one complete latent video at a time, so this adapter explicitly
  carries the causal state of each temporal memory block across chunks. Without
  that state, every chunk would be treated as a new video and would lose three
  output frames at its temporal boundary.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from cosmos_framework.contracts.tokenizer import DecoderCache


def _conv(in_channels: int, out_channels: int, **kwargs: object) -> nn.Conv2d:
    """Construct an upstream-compatible 3x3 convolution."""
    return nn.Conv2d(in_channels, out_channels, 3, padding=1, **kwargs)


class _SuperMemBlock(nn.Module):
    """TAEHV Super's causal temporal residual block.

    ``x`` and ``past`` each have ``C=channels`` feature channels. They are
    concatenated to make ``2C`` inputs, then transformed as follows:

    1. A 7x7 *depthwise* convolution (``groups=2C``) filters every channel
       independently. Kernel 7 and padding 3 preserve spatial height and
       width; they are checkpoint-defined architectural constants.
    2. A 1x1 convolution mixes channels and expands ``2C`` to ``4C``. This is
       the inverted bottleneck that gives the TAEHV Super variant more capacity.
    3. ReLU supplies the nonlinearity.
    4. A final 1x1 convolution mixes and projects ``4C`` back to ``C`` so its
       result can be added to the current-frame residual ``x``.

    ``bias=False`` is also part of the trained checkpoint's parameter layout.
    These constants cannot be changed without making the public Super weights
    incompatible.
    """

    spatial_kernel_size: int = 7
    spatial_padding: int = 3
    joined_channel_multiplier: int = 2
    bottleneck_channel_multiplier: int = 4

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv: nn.Sequential = nn.Sequential(
            # Input is cat([x, past]) = [BT,2C,H,W]. ``groups=2C`` makes this
            # depthwise: one independent 7x7 spatial filter per input channel.
            nn.Conv2d(
                channels * self.joined_channel_multiplier,
                channels * self.joined_channel_multiplier,
                self.spatial_kernel_size,
                padding=self.spatial_padding,
                groups=channels * self.joined_channel_multiplier,
                bias=False,
            ),
            # Pointwise channel mixing and inverted-bottleneck expansion: 2C -> 4C.
            nn.Conv2d(channels * self.joined_channel_multiplier, channels * self.bottleneck_channel_multiplier, 1),
            nn.ReLU(inplace=True),
            # Pointwise projection back to C, compatible with the residual + x.
            nn.Conv2d(channels * self.bottleneck_channel_multiplier, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> torch.Tensor:  # x,past: [BT,C,H,W], returns [BT,C,H,W]
        joined = torch.cat([x, past], dim=1)  # [BT,2C,H,W]
        return self.conv(joined) + x  # [BT,C,H,W]


class _TGrow(nn.Module):
    """Increase temporal resolution by reshaping channels into frames.

    The 1x1 convolution creates ``stride`` groups of channels for every input
    frame. Reshaping the flattened ``B*T`` dimension then turns those groups
    into additional time steps without using a 3D convolution. Therefore the
    temporal dimension grows by ``stride``: stride one leaves it unchanged,
    while the two stride-two stages produce four decoded frames per Wan latent
    frame.
    """

    def __init__(self, channels: int, stride: int) -> None:
        super().__init__()
        self.stride: int = stride
        self.conv: nn.Conv2d = nn.Conv2d(channels, channels * stride, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [BT,C,H,W], returns [BT*stride,C,H,W]
        x = self.conv(x)  # [BT,C*stride,H,W]
        return x.reshape(-1, x.shape[1] // self.stride, x.shape[2], x.shape[3])  # [BT*stride,C,H,W]


def initialize_taehv_decoder(self: nn.Module) -> None:
    self.decoder_output_channels: int = self.image_channels * self.patch_size**2
    self.temporal_upsample_factor: int = (
        self.temporal_upsample_factors[0] * self.temporal_upsample_factors[1] * self.temporal_upsample_factors[2]
    )
    # A causal decoder starts with empty temporal memory. Discard exactly
    # the corresponding startup frames once per independent video.
    self.frames_to_trim: int = self.temporal_upsample_factor - 1
    self.register_buffer("_dtype_reference", torch.empty(0))
    self.decoder: nn.Sequential = self._build_decoder()
    # Each memory block consumes the previous *input to that block*, not the
    # previous final output of the full decoder. Keep a separate cache entry
    # for every memory block so a streamed chunk has the same causal context
    # it would have had inside a single full-video TAEHV forward pass.
    self._decoder_cache: DecoderCache | None = None


def initialize_taehv_prefix(self: nn.Module) -> None:
    self._has_decoded_prefix: bool = False


# Preserve the original method docstring literals during relocation.
# fmt: off
def get_taehv_output_range(self) -> str:
    """Return the pixel-output range produced by this decoder."""
    return self.output_range


def clear_taehv_decoder_cache(self) -> None:
    """Reset state at an independent-video boundary.

        The explicit reset avoids temporal context leaking from one prompt/video to
        the next while allowing chunks of the same video to remain causal.
        """
    self._decoder_cache = None
    self._has_decoded_prefix = False


def append_taehv_decoder_stage(
    self,
    layers: list[nn.Module],
    in_channels: int,
    out_channels: int,
    temporal_upsample_factor: int,
) -> None:
    """Append one Super decoder stage in the same module order as upstream.

        ``nn.Sequential`` assigns parameter names from module position, such as
        ``decoder.1`` and ``decoder.2``. Keeping this order identical to the
        upstream decoder ensures every checkpoint tensor loads into its trained
        layer when ``load_state_dict(..., strict=True)`` runs.
        """
    layers.extend(_SuperMemBlock(in_channels) for _ in range(self.memory_blocks_per_stage))
    spatial_shuffle_channels = out_channels * self.spatial_upsample_factor_per_stage**2
    layers.extend(
        [
            _conv(in_channels, spatial_shuffle_channels),
            nn.ReLU(inplace=True),
            nn.PixelShuffle(self.spatial_upsample_factor_per_stage),
            _TGrow(out_channels, temporal_upsample_factor),
        ]
    )


def build_taehv_decoder(self) -> nn.Sequential:
    """Build the exact upstream TAEHV Super decoder topology.

        It uses 2D spatial operators after time is folded into batch. Temporal
        behavior comes from memory blocks and ``_TGrow`` layers. The final 12
        channels encode four RGB frames through PixelShuffle: four temporal
        groups times three output color channels.
        """
    stage_transitions = zip(
        self.stage_channels[:-1],
        self.stage_channels[1:],
        self.temporal_upsample_factors,
        strict=True,
    )
    layers: list[nn.Module] = [nn.Conv2d(self.latent_channels, self.stage_channels[0], 1, bias=False)]
    for in_channels, out_channels, temporal_upsample_factor in stage_transitions:
        self._append_decoder_stage(layers, in_channels, out_channels, temporal_upsample_factor)
    layers.append(_conv(self.stage_channels[-1], self.decoder_output_channels))
    return nn.Sequential(*layers)


def decode_taehv_chunk(
    self,
    latent: torch.Tensor,
    decoder_cache: DecoderCache | None,
) -> tuple[
    torch.Tensor, DecoderCache
]:  # latent: [B,48,T,H,W], returns pixels: [B,3,4T,16H,16W], cache: [M][B,1,C,H,W]
    """Decode a chunk as a functional cache-in/cache-out operation.

        ``decoder_cache`` is ``None`` only for a new video. Passing a tensor
        tuple makes every temporal dependency visible to ``torch.compile`` and
        prevents Python cache mutation from becoming part of the compiled graph.
        """
    batch, _, frames, height, width = latent.shape
    # TAEHV's convolutional layers are 2D. Fold time into batch for spatial
    # operations, then temporarily restore it around each temporal block.
    x = latent.permute(0, 2, 1, 3, 4).reshape(batch * frames, self.latent_channels, height, width)  # [BT,48,H,W]
    cache_index = 0
    next_cache: list[torch.Tensor] = []
    for layer in self.decoder:
        if isinstance(layer, _SuperMemBlock):
            x_sequence = x.reshape(batch, -1, x.shape[1], x.shape[2], x.shape[3])  # [B,T,C,H,W]
            if decoder_cache is None:
                # Zero padding is used exactly once, at the beginning of an
                # independent video. Subsequent chunks use the previous
                # chunk's last pre-block frame instead.
                cached_frame = torch.zeros_like(x_sequence[:, :1])  # [B,1,C,H,W]
            else:
                cached_frame = decoder_cache[cache_index]  # [B,1,C,H,W]
            past = torch.cat([cached_frame, x_sequence], dim=1)[:, :-1].reshape_as(x)  # [BT,C,H,W]
            next_cache.append(x_sequence[:, -1:].detach())  # [M][B,1,C,H,W]
            cache_index += 1
            x = layer(x, past)  # [BT,C,H,W]
        else:
            x = layer(x)  # [BT,C,H,W]
    x = x.reshape(batch, -1, self.decoder_output_channels, x.shape[2], x.shape[3])  # [B,4T,12,8H,8W]
    # The final PixelShuffle converts each 12-channel frame into RGB and
    # completes the last 2x spatial upsample, yielding 16x latent spatial
    # resolution. The preceding temporal-growth stages supplied four frames
    # per latent frame.
    x = F.pixel_shuffle(x.flatten(0, 1), self.patch_size)  # [B*4T,3,16H,16W]
    x = x.reshape(batch, -1, 3, x.shape[2], x.shape[3])  # [B,4T,3,16H,16W]
    return x.permute(0, 2, 1, 3, 4), tuple(next_cache)  # pixels: [B,3,4T,16H,16W], cache: [M][B,1,C,H,W]


def forward_taehv_decoder(
    self,
    latent: torch.Tensor,
    clear_decoder_cache: bool = True,
) -> torch.Tensor:  # latent: [B,48,T,H,W], returns [B,3,T_out,16H,16W]
    """Decode one full latent video or the next compiled streamed chunk."""
    if latent.ndim != 5 or latent.shape[1] != self.latent_channels:
        raise ValueError(f"Expected latent [B,48,T,H,W], got {tuple(latent.shape)}")
    if clear_decoder_cache:
        self.clear_decoder_cache()
    output_dtype = latent.dtype
    # Parameters are loaded in the decoder module's dtype (normally bf16).
    # Preserve the caller's dtype at the public interface after decoding.
    latent = latent.to(dtype=self._dtype_reference.dtype)  # [B,48,T,H,W]
    if self._decoder_cache is None or self._compiled_decode_chunk is None:
        x, self._decoder_cache = self._decode_chunk(
            latent, self._decoder_cache
        )  # x: [B,3,4T,16H,16W], cache: [M][B,1,C,H,W]
    else:
        x, self._decoder_cache = self._compiled_decode_chunk(
            latent, self._decoder_cache
        )  # x: [B,3,4T,16H,16W], cache: [M][B,1,C,H,W]
    trim = self.frames_to_trim if not self._has_decoded_prefix else 0
    self._has_decoded_prefix = True
    # TAEHV already emits display-space pixels. Clamp numerical overshoot,
    # restore the input dtype, and deliberately do not apply Wan's [-1,1] to
    # [0,1] output transform here.
    return x[:, :, trim:].clamp_(0, 1).to(output_dtype)  # [B,3,T_out,16H,16W]
# fmt: on

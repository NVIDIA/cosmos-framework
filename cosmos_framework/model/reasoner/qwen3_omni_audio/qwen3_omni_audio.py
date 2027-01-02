# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Source Repository: https://github.com/huggingface/transformers
# This is adapted from src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py.
# Transformers Version: v4.57.1
# Commit Hash: 8cb5963cc22174954e7dca2c0a3320b7dc2f4edc
"""Qwen3-Omni Thinking audio tower adapted to the Cosmos audio ABI."""

import math
from itertools import accumulate

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

from cosmos_framework.model.reasoner.audio.projector import AudioProjector
from cosmos_framework.model.reasoner.qwen3_omni_audio.configuration_qwen3_omni_audio import (
    Qwen3OmniAudioConfig,
    get_qwen3_omni_thinking_audio_encoder_config,
)
from cosmos_framework.utils.audio.qwen3_omni_lengths import get_qwen3_omni_audio_output_lengths


def _build_sinusoidal_positions(
    length: int,
    channels: int,
    *,
    device: torch.device | None,
) -> torch.Tensor:
    """Rebuild the native nonpersistent sinusoidal position buffer."""
    log_timescale_increment = math.log(10_000.0) / (channels // 2 - 1)
    inv_timescales = torch.exp(
        -log_timescale_increment * torch.arange(channels // 2, dtype=torch.float32, device=device)
    )
    scaled_time = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1) * inv_timescales.unsqueeze(0)
    return torch.cat((torch.sin(scaled_time), torch.cos(scaled_time)), dim=1)


def _to_device(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Copy a small host-built tensor to ``device`` without waiting for queued device work."""
    if device.type != "cuda":
        return host.to(device)
    return host.pin_memory().to(device, non_blocking=True)


# Replaces transformers 4.57.1 Qwen3OmniMoeAudioEncoder.forward (modeling_qwen3_omni_moe.py) for padded inputs whose
# lengths are known on the host. The stock forward rebuilds its chunk layout from CUDA lengths one value at a time,
# reading the GPU back (and waiting for it) about once per 100-frame chunk, hundreds of times per step. This lays out
# the same chunks from Python integers, without waiting, and calls the same submodules in the same order with the same
# layouts, so results match the stock forward exactly. Recheck this copy when transformers changes that forward.
def _encode_with_host_lengths(
    encoder: Qwen3OmniMoeAudioEncoder,
    input_features: torch.Tensor,  # [B,T,M]
    lengths: list[int],
    *,
    full_audio_max_length: int | None = None,
    pre_projection: bool,
) -> tuple[torch.Tensor, list[int]]:  # [N,D] encoded frames of all clips in order, and each clip's share of N
    """Run the native audio tower on padded log-mels; ``D`` is ``d_model`` before the projection, else ``output_dim``."""
    mel_bins = input_features.shape[-1]
    chunk_size = encoder.n_window * 2
    # The convolutions see each clip cut into chunk_size-frame chunks plus a shorter tail, one chunk per row of
    # chunk_frames frames, which they encode into token_width frames. Only a clip's last chunk is short, so the clip's
    # frames fill its rows from the first, and its clip_tokens encoded frames fill their encodings from the first.
    # Shortening the padded rows after CP selection changes the last valid token's convolution
    # receptive field. Use the same width as the complete pack, including when all clips are short.
    chunk_frames = min(chunk_size, max(lengths) if full_audio_max_length is None else full_audio_max_length)
    token_width, *clip_tokens = get_qwen3_omni_audio_output_lengths(torch.tensor([chunk_frames, *lengths])).tolist()
    first_rows = list(accumulate((-(-length // chunk_size) for length in lengths), initial=0))  # [B+1]
    num_chunks = first_rows[-1]
    # Attention stays within windows of n_window_infer input frames of one clip, window_tokens encoded frames each.
    window_tokens = token_width * (encoder.n_window_infer // chunk_size)
    window_lengths: list[int] = []
    for tokens in clip_tokens:
        full_windows, remainder = divmod(tokens, window_tokens)
        window_lengths += [window_tokens] * full_windows + ([remainder] if remainder != 0 else [])
    cu_seqlens = _to_device(  # [S+1]
        torch.tensor(list(accumulate(window_lengths, initial=0)), dtype=torch.int32), input_features.device
    )

    padded_feature = input_features.new_zeros(num_chunks * chunk_frames, mel_bins)  # [C*F,M]
    for clip, (row, length) in enumerate(zip(first_rows[:-1], lengths, strict=True)):
        padded_feature[row * chunk_frames : row * chunk_frames + length] = input_features[clip, :length]
    padded_feature = padded_feature.view(num_chunks, chunk_frames, mel_bins).transpose(1, 2)  # [C,M,F]
    padded_feature = padded_feature.unsqueeze(1)  # [C,1,M,F]
    # Split to chunk to avoid OOM during convolution
    padded_embeds = []
    for chunk in padded_feature.split(encoder.conv_chunksize, dim=0):
        padded_embed = F.gelu(encoder.conv2d1(chunk))
        padded_embed = F.gelu(encoder.conv2d2(padded_embed))
        padded_embed = F.gelu(encoder.conv2d3(padded_embed))
        padded_embeds.append(padded_embed)
    padded_embed = torch.cat(padded_embeds, dim=0)  # [C,c,f,W]
    b, c, f, t = padded_embed.size()
    if t != token_width:
        raise RuntimeError(f"Qwen3-Omni convolutions produced {t} frames per chunk, expected {token_width}")
    padded_embed = encoder.conv_out(padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))  # [C,W,d_model]

    positional_embedding = (
        encoder.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
        .unsqueeze(0)
        .to(padded_embed.dtype)
    )  # [1,W,d_model]
    padded_embed = (padded_embed + positional_embedding).reshape(b * t, -1)  # [C*W,d_model]
    hidden_states = torch.cat(
        [padded_embed[row * t : row * t + tokens] for row, tokens in zip(first_rows[:-1], clip_tokens, strict=True)]
    )  # [N,d_model]
    for encoder_layer in encoder.layers:
        hidden_states = encoder_layer(hidden_states, cu_seqlens)[0]  # [N,d_model]
    hidden_states = encoder.ln_post(hidden_states)  # [N,d_model]
    if pre_projection:
        # The native projection is unused here, so it is not run.
        return hidden_states, clip_tokens
    hidden_states = encoder.proj2(encoder.act(encoder.proj1(hidden_states)))  # [N,output_dim]
    return hidden_states, clip_tokens


class Qwen3OmniThinkingAudioEncoder(nn.Module):
    """Adapt the native packed audio tower to padded ``[batch, time, 128]`` inputs."""

    config: Qwen3OmniMoeAudioEncoderConfig
    encoder: Qwen3OmniMoeAudioEncoder

    def __init__(
        self,
        config: Qwen3OmniMoeAudioEncoderConfig | None = None,
        encoder: Qwen3OmniMoeAudioEncoder | None = None,
        output_mode: str = "native",
    ) -> None:
        super().__init__()
        if output_mode not in ("native", "pre_projection"):
            raise ValueError(f"Unsupported Qwen3-Omni encoder output mode: {output_mode!r}")
        self.config = config if config is not None else get_qwen3_omni_thinking_audio_encoder_config()
        self.encoder = encoder if encoder is not None else Qwen3OmniMoeAudioEncoder(self.config)
        self.output_mode: str = output_mode

    def get_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Return the native encoded length for each input feature sequence."""
        return get_qwen3_omni_audio_output_lengths(input_lengths)

    def reset_nonpersistent_buffers(self, buffer_device: torch.device | None = None) -> None:
        """Rebuild the sinusoidal position buffer after meta materialization."""
        positional_embedding = _build_sinusoidal_positions(
            self.config.max_source_positions,
            self.config.d_model,
            device=buffer_device,
        )
        self.encoder.positional_embedding.register_buffer(
            "positional_embedding",
            positional_embedding,
            persistent=False,
        )

    def forward(
        self,
        input_features: torch.Tensor,
        input_lengths: torch.Tensor,
        host_input_lengths: list[int] | None = None,
        *,
        full_audio_max_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:  # input_features: [B,T,128], input_lengths: [B], returns [B,T',D], [B]
        """Encode padded log-mels and return padded native audio features.

        ``host_input_lengths`` repeats ``input_lengths`` as Python integers when the caller already holds them;
        otherwise they are read back here, the encoder's only host synchronization. The native projection is
        skipped in ``pre_projection`` mode, whose output is that projection's input.
        ``full_audio_max_length`` is the longest valid feature length before CP clip selection.
        """
        lengths = input_lengths.tolist() if host_input_lengths is None else list(host_input_lengths)
        batch, frames = input_features.shape[:2]
        if len(lengths) != batch or any(not 0 < length <= frames for length in lengths):
            raise ValueError(f"Qwen3-Omni audio lengths must be in [1, {frames}] for each of {batch} clips: {lengths}")
        output_lengths = self.get_output_lengths(input_lengths)  # [B]
        use_bf16_autocast = (
            self.config._attn_implementation == "flash_attention_2" and input_features.device.type == "cuda"
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_autocast):
            flat_features, clip_tokens = _encode_with_host_lengths(
                self.encoder,
                input_features,
                lengths,
                full_audio_max_length=full_audio_max_length,
                pre_projection=self.output_mode == "pre_projection",
            )  # [N,D] with D=d_model in pre_projection mode, otherwise output_dim
        padded_features = nn.utils.rnn.pad_sequence(
            list(flat_features.split(clip_tokens)),
            batch_first=True,
        )  # [B,T',D]
        return padded_features, output_lengths


class Qwen3OmniAudioProjector(AudioProjector):
    """Project native Qwen audio features into a reasoner's hidden space."""

    def __init__(self, config: Qwen3OmniAudioConfig) -> None:
        super().__init__(
            input_hidden_size=config.encoder_output_size,
            projection_hidden_size=config.projection_hidden_size,
            out_hidden_size=config.out_hidden_size,
        )


class Qwen3OmniAudioModel(nn.Module):
    """Composable Qwen3-Omni Thinking encoder and Cosmos projector."""

    requires_full_audio_max_length: bool = True

    @property
    def supports_span_local_audio(self) -> bool:
        # Convolution chunks stay within clips. Only FA2 honors the packed attention
        # windows here. Eager attention can mix clips even with cu_seqlens supplied.
        return self.encoder.encoder.config._attn_implementation == "flash_attention_2"

    def __init__(
        self,
        config: Qwen3OmniAudioConfig | None = None,
        encoder: Qwen3OmniThinkingAudioEncoder | None = None,
        projector: Qwen3OmniAudioProjector | None = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else Qwen3OmniAudioConfig()
        self.encoder = (
            encoder
            if encoder is not None
            else Qwen3OmniThinkingAudioEncoder(
                self.config.encoder_config,
                output_mode=self.config.encoder_output_mode,
            )
        )
        self.projector = projector if projector is not None else Qwen3OmniAudioProjector(self.config)

    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        """Restore nonpersistent buffers and initialize the fresh projector."""
        self.encoder.reset_nonpersistent_buffers(buffer_device)
        self.projector.reset_parameters()

    def configure_encoder_trainability(self, *, train_encoder: bool) -> None:
        """Train the effective trunk; keep unused native proj1/proj2 parameters frozen."""
        self.encoder.requires_grad_(train_encoder)
        if self.config.encoder_output_mode == "pre_projection":
            self.encoder.encoder.proj1.requires_grad_(False)
            self.encoder.encoder.proj2.requires_grad_(False)

    def forward(
        self,
        audio_features: torch.Tensor,
        audio_feature_lengths: torch.Tensor,
        audio_token_lengths: torch.Tensor,
        *,
        full_audio_max_length: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Consume the common audio processor ABI and return projected features."""
        # Read both length vectors and the optional pre-selection maximum in one transfer, the
        # audio tower's only host synchronization, and check them before any encoder work is queued.
        lengths = [audio_feature_lengths, audio_token_lengths.to(audio_feature_lengths)]
        if full_audio_max_length is not None:
            lengths.append(full_audio_max_length.reshape(1))
        all_lengths: list[int] = torch.cat(lengths).tolist()
        full_max = all_lengths.pop() if full_audio_max_length is not None else None
        feature_lengths = all_lengths[: audio_feature_lengths.numel()]  # [B]
        processor_lengths = all_lengths[audio_feature_lengths.numel() :]  # [B']
        encoder_lengths = get_qwen3_omni_audio_output_lengths(torch.tensor(feature_lengths)).tolist()  # [B]
        if processor_lengths != encoder_lengths:
            raise ValueError(
                "audio_token_lengths do not match Qwen3-Omni encoder output lengths: "
                f"processor={processor_lengths}, encoder={encoder_lengths}"
            )
        encoded_features, output_lengths = self.encoder(
            audio_features,
            audio_feature_lengths,
            host_input_lengths=feature_lengths,
            full_audio_max_length=full_max,
        )  # [B,T',D], [B]
        encoded_features = encoded_features.to(dtype=self.projector.linear_fc1.weight.dtype)
        return self.projector(encoded_features), output_lengths


__all__ = [
    "Qwen3OmniAudioModel",
    "Qwen3OmniAudioProjector",
    "Qwen3OmniThinkingAudioEncoder",
    "get_qwen3_omni_audio_output_lengths",
]

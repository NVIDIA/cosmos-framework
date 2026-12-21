# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


from transformers import ParakeetEncoderConfig


def get_nemotron_parakeet_config() -> ParakeetEncoderConfig:
    """Return the audio-encoder configuration used by Nemotron 3 Nano Omni."""
    return ParakeetEncoderConfig(
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=8,
        intermediate_size=4096,
        hidden_act="silu",
        attention_bias=False,
        conv_kernel_size=9,
        convolution_bias=False,
        subsampling_factor=8,
        subsampling_conv_channels=256,
        num_mel_bins=128,
        subsampling_conv_kernel_size=3,
        subsampling_conv_stride=2,
        dropout=0.1,
        dropout_positions=0.0,
        layerdrop=0.1,
        activation_dropout=0.1,
        attention_dropout=0.1,
        max_position_embeddings=5000,
        scale_input=False,
        initializer_range=0.02,
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from cosmos_framework.configs.core import PLACEHOLDER, LazyDict
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.runtime.manifests.tokenizer_avae import AVAEInterface

PRETRAINED_TOKENIZER_AVAE_48K_25HZ = "pretrained/tokenizers/audio/avae/avae_48k_noncausal_25hz_64ch.ckpt"


# 48kHz 25Hz (higher quality audio)
# Latent rate: 48000 / 1920 = 25Hz
AVAE_48k_25hzConfig: LazyDict = L(AVAEInterface)(
    bucket_name=PLACEHOLDER,
    object_store_credential_path_pretrained=PLACEHOLDER,
    avae_path=PRETRAINED_TOKENIZER_AVAE_48K_25HZ,
    sample_rate=48000,
    audio_channels=2,
    io_channels=64,
    hop_size=1920,
    normalize_latents=True,
    tanh_input_scale=1.5,
    tanh_output_scale=3.5,
)

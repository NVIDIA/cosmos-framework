# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tokenizer entries of the checkpoint registry that the public training configs resolve by path."""

import pytest

from cosmos_framework.checkpoint.loading import CheckpointConfig
from cosmos_framework.checkpoint.registrations import register_checkpoints
from cosmos_framework.checkpoint.tokenizer_avae import materialize_avae_checkpoint

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_the_avae_entry_writes_the_loader_checkpoint_after_download() -> None:
    register_checkpoints()

    entry = CheckpointConfig.maybe_from_uri("s3://bucket/pretrained/tokenizers/audio/avae")

    assert entry is not None and entry.name == "AVAE"
    assert entry.post_download is materialize_avae_checkpoint


def test_the_public_lidar_vae_path_resolves_to_the_transfer_auto_repository() -> None:
    register_checkpoints()

    entry = CheckpointConfig.maybe_from_uri(
        "s3://bucket/pretrained/tokenizers/lidar/diffusion_pytorch_model.safetensors"
    )

    assert entry is not None and entry.name == "LiDAR/vae"
    assert entry.hf.repository == "nvidia/Cosmos3-Nano-Transfer-Auto"
    assert entry.hf.filename == "lidar_vae/diffusion_pytorch_model.safetensors"

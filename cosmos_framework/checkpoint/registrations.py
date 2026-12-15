# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Preserve the original eager import order after canonical path rewrites.
# isort: off
import functools
from uuid import uuid4

import pydantic

from cosmos_framework.configs.core.serialization import CONFIG_DIR
from cosmos_framework.configs.core.flags import TRAINING
from cosmos_framework.checkpoint.tokenizer_avae import materialize_avae_checkpoint
from cosmos_framework.checkpoint.loading import (
    CheckpointConfig,
    CheckpointDirHf,
    CheckpointDirS3,
    CheckpointFileHf,
    CheckpointFileS3,
    RepositoryType,
    register_checkpoint,
)

# isort: on


@functools.cache
def register_checkpoints():
    """Register checkpoints used in hydra configs (tokenizers, VLM)."""
    # The public registry populates both the compatibility and pipeline tables in a single cached call.
    from importlib.util import find_spec
    if find_spec("cosmos_framework.utils.checkpoint_db") is not None:
        from cosmos_framework.inference.common.checkpoints import register_checkpoints as register_public_checkpoints
        return register_public_checkpoints()

    for repository, revision in [
        ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
        ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
        ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
        ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
        ("Qwen/Qwen3-VL-30B-A3B-Instruct", "9c4b90e1e4ba969fd3b5378b57d966d725f1b86c"),
        ("Qwen/Qwen3-VL-32B-Instruct", "0cfaf48183f594c314753d30a4c4974bc75f3ccb"),
        ("Qwen/Qwen3-VL-235B-A22B-Instruct", "710c13861be6c466e66de3f484069440b8f31389"),
        ("nvidia/Cosmos-Reason2-2B", "9ce19a195e423419c349abfc86fd07178b230561"),
    ]:
        for s3_prefix in [
            # 'projects.cosmos3.cosmos3.configs.base.defaults.reasoner.download_tokenizer_files'
            "cosmos3/pretrained/huggingface",
            # 'projects.cosmos3.cosmos3.utils.reasoner.pretrained_models_downloader.maybe_download_hf_model_from_s3'
            "cosmos_reason2/hf_models",
        ]:
            register_checkpoint(
                CheckpointConfig(
                    uuid=uuid4().hex,
                    name=repository,
                    s3=CheckpointDirS3(
                        uri=f"s3://bucket/{s3_prefix}/{repository}",
                    ),
                    hf=CheckpointDirHf(
                        repository=repository,
                        revision=revision,
                        include=() if TRAINING else ("*.json", "*.txt"),
                    ),
                ),
            )


    # Public release: the commit-pinned reasoner alias is internal (Liang Feng, 2026-11-13).

    # Public release: the commit-pinned reasoner alias is internal (Liang Feng, 2026-11-13).

    register_checkpoint(
        CheckpointConfig(
            uuid=uuid4().hex,
            name="Wan2.1/vae",
            s3=CheckpointFileS3(
                uri="s3://bucket/pretrained/tokenizers/video/wan2pt1/Wan2.1_VAE.pth",
            ),
            hf=CheckpointFileHf(
                repository="Wan-AI/Wan2.1-T2V-14B",
                revision="a064a6c71f5be440641209c07bf2a5ce7a2ff5e4",
                filename="Wan2.1_VAE.pth",
            ),
        ),
    )

    register_checkpoint(
        CheckpointConfig(
            uuid=uuid4().hex,
            name="Wan2.2/vae",
            s3=CheckpointFileS3(
                uri="s3://bucket/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth",
            ),
            hf=CheckpointFileHf(
                repository="Wan-AI/Wan2.2-TI2V-5B",
                revision="921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
                filename="Wan2.2_VAE.pth",
            ),
        ),
    )

    register_checkpoint(
        CheckpointConfig(
            uuid=uuid4().hex,
            name="AVAE",
            s3=CheckpointDirS3(
                uri="s3://bucket/pretrained/tokenizers/audio/avae",
            ),
            # Internally the entry reads the staging repository, which holds the checkpoint as the loader reads it. The
            # public release reads the published ``sound_tokenizer/`` of Cosmos3-Nano instead; ``post_download`` writes
            # the loader's checkpoint next to it and leaves a directory that already holds one alone.
            hf=CheckpointDirHf(
                repository="nvidia/Cosmos3-Nano",
                revision="main",
                subdirectory="sound_tokenizer",
            ),
            post_download=materialize_avae_checkpoint,
        ),
    )

    # The public Sim-Auto configs name the LiDAR VAE by this path; it ships inside the Transfer-Auto repository.
    register_checkpoint(
        CheckpointConfig(
            uuid=uuid4().hex,
            name="LiDAR/vae",
            s3=CheckpointFileS3(
                uri="s3://bucket/pretrained/tokenizers/lidar/diffusion_pytorch_model.safetensors",
            ),
            hf=CheckpointFileHf(
                repository="nvidia/Cosmos3-Nano-Transfer-Auto",
                revision="main",
                filename="lidar_vae/diffusion_pytorch_model.safetensors",
            ),
        ),
    )


CHECKPOINTS: dict[str, CheckpointConfig] = {
}
"""Checkpoints used by tests."""


class DatasetConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    hf: CheckpointDirHf
    """Config for dataset on Hugging Face."""


DATASETS = {
    "nvidia/bridge-v2-subset-synthetic-captions": DatasetConfig(
        hf=CheckpointDirHf(
            repository_type=RepositoryType.DATASET,
            repository="nvidia/bridge-v2-subset-synthetic-captions",
            revision="46468e12ac0dd36901e9e3240d4fc7620942b5d7",
            subdirectory="sft_dataset_bridge",
        ),
    ),
    "nvidia/LIBERO_LeRobot_v3": DatasetConfig(
        hf=CheckpointDirHf(
            repository_type=RepositoryType.DATASET,
            repository="nvidia/LIBERO_LeRobot_v3",
            revision="ddc1edeb6e51e2b7d4d2ba7a1433daaecd37aa64",
        ),
    ),
    "nvidia/bridge_lerobot_v3": DatasetConfig(
        hf=CheckpointDirHf(
            repository_type=RepositoryType.DATASET,
            repository="nvidia/bridge_lerobot_v3",
            revision="b887e193b141f2fe5b6e3d567577aa51c475693b",
        ),
    ),
}
"""Datasets used by tests."""

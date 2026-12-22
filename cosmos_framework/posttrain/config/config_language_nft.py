# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Typed root for language NFT (not diffusion NFT)."""

import attrs

from cosmos_framework.posttrain.config.config import build_root
from cosmos_framework.posttrain.config.config_grpo import PosttrainGRPOConfig
from cosmos_framework.posttrain.config.language_nft import LanguageNFTConfig
from cosmos_framework.posttrain.config.rl import GridConfig, RolloutConfig


@attrs.define(slots=False)
class PosttrainLanguageNFTConfig(PosttrainGRPOConfig):
    algorithm: str = "language_nft"
    grid: GridConfig = attrs.field(factory=GridConfig)
    rl: LanguageNFTConfig = attrs.field(factory=LanguageNFTConfig)
    # Keep the existing language-NFT runtime independent of GRPO's image upgrade.
    rollout: RolloutConfig = attrs.field(factory=RolloutConfig)


def make_config() -> PosttrainLanguageNFTConfig:
    return build_root(PosttrainLanguageNFTConfig, "posttrain_language_nft", register_experiment_configs=False)

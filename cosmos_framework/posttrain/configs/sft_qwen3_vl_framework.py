# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native Qwen SFT recipe using framework Reasoner, Trainer and DCP ownership."""

from cosmos_framework.posttrain.config.config_sft import PosttrainSFTConfig
from cosmos_framework.posttrain.configs.sft_qwen3_vl_moe_native import build_config


def make_config() -> PosttrainSFTConfig:
    config = build_config()
    config.job.group = "qwen3_vl_framework_sft"
    config.rl.checkpoint_format = "dcp"
    config.rl.save_async = False
    return config

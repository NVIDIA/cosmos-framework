# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Full Qwen3-VL-30B-A3B MoE instruction SFT through framework Reasoner/Trainer."""

from cosmos_framework.posttrain.config.config_sft import PosttrainSFTConfig
from cosmos_framework.posttrain.configs.sft_qwen3_vl_framework import make_config as make_framework_config


def make_config() -> PosttrainSFTConfig:
    config = make_framework_config()
    config.job.name = "qwen3_vl_30b_moe_llava_seed42"
    config.rl.max_length = 4096
    config.rl.max_steps = 100
    config.rl.grad_accum = 4
    config.rl.optimizer.warmup_steps = 10
    config.rl.save_every = 25
    config.rl.validation.every_steps = 25
    config.rl.processor_kwargs["images_kwargs"]["size"]["longest_edge"] = 1048576
    return config

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Token CISPO on the Qwen2.5-3B GSM8K recipe, using the shared GRPO entrypoint."""

from __future__ import annotations

from cosmos_framework.posttrain.config.config_grpo import PosttrainGRPOConfig
from cosmos_framework.posttrain.config.rl import GRPOConfig
from cosmos_framework.posttrain.configs.grpo_qwen3b_gsm8k import build_config as _build_grpo_config


def apply_cispo_knobs(rl: GRPOConfig) -> None:
    """Use the sampled policy as the anchor and clip detached importance weights to [0, 6]."""
    rl.grpo_surrogate = "cispo"
    rl.importance_sampling_level = "token"
    rl.lower_bound_ratio = 0.0
    rl.epsilon_low = 1.0
    rl.epsilon_high = 5.0
    rl.use_rollout_logprobs_for_loss = True


def build_config() -> PosttrainGRPOConfig:
    """Match both temperatures to the raw logprobs returned by single-turn vLLM."""
    cfg = _build_grpo_config()
    cfg.algorithm = "cispo"
    cfg.job.name = "qwen3b_bf16_cispo_seed42"
    apply_cispo_knobs(cfg.rl)
    cfg.rl.temperature = cfg.rollout.temperature = 1.0
    cfg.rl.loss_type = "token-mean"
    return cfg


def make_config() -> PosttrainGRPOConfig:
    """Return the config consumed by the shared GRPO entrypoint."""
    return build_config()

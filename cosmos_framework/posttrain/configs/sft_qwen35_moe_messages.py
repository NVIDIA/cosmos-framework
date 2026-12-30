# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Qwen3.5-MoE RFT over pure messages+tools JSONL with qwen3.6.jinja and <think>\n prefill masking."""

from __future__ import annotations

import math
import os
from pathlib import Path

from cosmos_framework.posttrain.config.config_sft import PosttrainSFTConfig
from cosmos_framework.posttrain.config.config_sft import make_config as make_root_config
from cosmos_framework.posttrain.config.rl import OptimizerConfig
from cosmos_framework.posttrain.config.sft import SFTDatasetConfig, SFTLRScheduleConfig

DEFAULT_CHAT_TEMPLATE = "cosmos_framework/posttrain/roles/rollout/serving/templates/qwen3.6.jinja"


def _count_jsonl_rows(path: Path) -> int:
    with path.open(encoding="utf-8") as stream:
        return sum(1 for line in stream if line.strip())


def make_config() -> PosttrainSFTConfig:
    jsonl_path = Path(os.environ["SFT_MESSAGES_JSONL"])
    world = int(os.environ["WORLD_SIZE"])
    global_batch = int(os.environ.get("SFT_GLOBAL_BATCH", "512"))
    max_length = int(os.environ.get("SFT_MAX_LENGTH", "200000"))
    chat_template = os.environ.get("SFT_CHAT_TEMPLATE", DEFAULT_CHAT_TEMPLATE)
    if world < 1 or global_batch < world or global_batch % world:
        raise ValueError(f"SFT_GLOBAL_BATCH ({global_batch}) must be a positive multiple of WORLD_SIZE ({world})")
    rows = _count_jsonl_rows(jsonl_path)
    if rows == 0 or rows % world:
        raise ValueError(f"SFT messages JSONL rows ({rows}) must be nonempty and divisible by WORLD_SIZE ({world})")

    config = make_root_config()
    config.job.project = "cosmos3_reasoner"
    config.job.group = "qwen35_coding_rft"
    config.job.name = f"messages_{max_length // 1000}k_b{global_batch}_lr2e6_seed42"
    config.job.wandb_mode = "disabled"
    config.model_hf.name_or_path = os.environ["SFT_MODEL_PATH"]
    config.model_hf.attn_impl = "sdpa"
    config.model_hf.grad_ckpt = True
    config.model_hf.parallelism.dp_replicate = 1
    config.model_hf.parallelism.dp_shard = -1
    config.rl.seed = 42
    config.rl.master_dtype = "float32"
    config.rl.param_dtype = "bfloat16"
    config.rl.reduce_dtype = "float32"
    config.rl.mixed_precision_mode = "fsdp_autocast"
    config.rl.micro_batch_size = 1
    config.rl.grad_accum = global_batch // world
    config.rl.max_length = max_length
    config.rl.max_steps = math.ceil(rows / global_batch)
    config.rl.single_epoch = True
    config.rl.optimizer = OptimizerConfig(
        name="adamw",
        lr=2e-6,
        weight_decay=0.01,
        betas=[0.9, 0.95],
        eps=1e-8,
        grad_clip_norm=1.0,
        warmup_steps=max(1, math.ceil(config.rl.max_steps * 0.03)),
    )
    config.rl.lr_schedule = SFTLRScheduleConfig(kind="cosine", f_min=0.1)
    config.rl.ce_backend = "fused"
    config.rl.fused_ce_chunk_size = 1024
    config.rl.ce_exponent = 0.5
    config.rl.moe_lbl_coeff = 0.0
    config.rl.mask_think_opener = False
    config.rl.mask_inserted_reasoning_prefix = True
    config.rl.serve_contract = "prefills_opener"
    config.rl.chat_template = chat_template
    config.rl.data = SFTDatasetConfig(
        path=str(jsonl_path),
        media_root=str(jsonl_path.parent),
    )
    config.rl.validation.enabled = False
    config.rl.checkpoint_format = "dcp"
    config.rl.save_async = False
    config.rl.save_every = int(os.environ.get("SFT_SAVE_EVERY", "10"))
    config.rl.keep_model_last = 3
    config.rl.keep_optim_last = 2
    config.rl.checkpoint_store.backend = "local"
    config.rl.upload.enabled = False
    return config

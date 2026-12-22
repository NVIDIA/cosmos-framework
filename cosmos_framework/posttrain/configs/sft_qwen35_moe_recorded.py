# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Qwen3.5-MoE RFT over complete recorded segments: 200k context, batch 512, resumable SFT."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from cosmos_framework.posttrain.config.config_sft import PosttrainSFTConfig
from cosmos_framework.posttrain.config.config_sft import make_config as make_root_config
from cosmos_framework.posttrain.config.rl import OptimizerConfig
from cosmos_framework.posttrain.config.sft import SFTDatasetConfig, SFTLRScheduleConfig


def make_config() -> PosttrainSFTConfig:
    manifest = os.environ["SFT_RECORDED_MANIFEST"]
    world = int(os.environ["WORLD_SIZE"])
    global_batch = int(os.environ.get("SFT_GLOBAL_BATCH", "512"))
    if world < 1 or global_batch < world or global_batch % world:
        raise ValueError(f"SFT_GLOBAL_BATCH ({global_batch}) must be a positive multiple of WORLD_SIZE ({world})")
    document = json.loads(Path(manifest).read_text())
    if document["max_length"] != 200000:
        raise ValueError("recorded SFT manifest must declare max_length=200000")
    rows = len(document["rows"])
    if rows == 0 or rows % world:
        raise ValueError("recorded SFT rows must be nonempty and divisible by WORLD_SIZE")
    config = make_root_config()
    config.job.project = "cosmos3_reasoner"
    config.job.group = "qwen35_coding_rft"
    config.job.name = "complete_200k_b512_lr2e6_seed42"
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
    config.rl.max_length = 200000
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
    config.rl.serve_contract = "prefills_opener"
    config.rl.data = SFTDatasetConfig(
        factory="cosmos_framework.posttrain.data.datasets.recorded_sft.RecordedSFTDataset",
        factory_kwargs={"manifest_path": manifest},
        media_root=str(Path(manifest).parent),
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

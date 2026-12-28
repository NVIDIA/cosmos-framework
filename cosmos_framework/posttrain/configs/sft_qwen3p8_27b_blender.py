# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Whole-episode Blender SFT: 64k, three DP16 epochs, warmup then constant LR.

Data preparation is external; see docs/guides/sft-blender.md. SFT_DATA_ROOT must select a
new, processor-qualified whole-episode version, never the legacy prefix dataset. SFT_TRAIN_ROWS
is its verified DP/batch-compatible training count; the recipe cannot infer it from old prefix
counts. Relative media defaults to the new dataset prefix; SFT_MEDIA_ROOT overrides that root.
SFT_S3_CREDENTIALS selects data credentials; checkpoints stay on local/shared storage by default.
Use SFT_MODEL_PATH for a complete immutable official HF snapshot, never Obj1k-trained weights.
It launches directly on Slurm + Pyxis with the Liger image (four four-GPU nodes); see the guide.
"""

from __future__ import annotations

import os

from cosmos_framework.posttrain.config.config_sft import PosttrainSFTConfig
from cosmos_framework.posttrain.config.sft import SFTLRScheduleConfig
from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import build_config as build_base_config


def build_config() -> PosttrainSFTConfig:
    config = build_base_config()
    config.job.project = "cosmos3_reasoner"
    config.job.group = "qwen3p8_sft_blender_batch1"
    config.job.name = "whole_episode_dp16_seed42_3epoch_64k_constant_v001"
    config.job.wandb_mode = "online"
    data_root = os.environ.get("SFT_DATA_ROOT", "")
    train_rows = os.environ.get("SFT_TRAIN_ROWS", "")
    if not data_root or not train_rows.isdecimal() or int(train_rows) < 64 or int(train_rows) % 64:
        raise ValueError(
            "Blender whole-episode training requires SFT_DATA_ROOT for a newly qualified dataset and "
            "SFT_TRAIN_ROWS for its verified training count (positive and divisible by DP16 * accumulation4 = 64); "
            "do not reuse the legacy prefix dataset or its 2,248-update schedule"
        )
    media_root = os.environ.get("SFT_MEDIA_ROOT", "")
    credentials = os.environ.get("SFT_S3_CREDENTIALS", "credentials/<credential>.secret")
    config.rl.data.path = os.path.join(data_root, "train.jsonl")
    config.rl.data.media_root = media_root
    config.rl.data.credentials = credentials
    config.rl.validation.data.path = os.path.join(data_root, "validation.jsonl")
    config.rl.validation.data.media_root = media_root
    config.rl.validation.data.credentials = credentials
    config.rl.max_length = 65536
    # Use the snapshot's processor defaults; whole episodes need a fresh qualification pass.
    config.rl.processor_kwargs = {}
    config.rl.mask_think_opener = False
    config.rl.serve_contract = "tools_no_prefill"
    # Fused CE avoids the [B,L,V] logits and their gradient (about 25 GiB/rank peak at 64k); 500 DP16 updates
    # matched the logits run (full validation 0.7613 vs 0.7611). Needs a Liger image; see docs/guides/sft-blender.md.
    config.rl.ce_backend = "fused"
    # One row is a complete episode. Require exact batches within each of three complete shuffled epochs.
    config.rl.max_steps = 3 * (int(train_rows) // 64)
    config.rl.optimizer.warmup_steps = max(1, (config.rl.max_steps * 3 + 99) // 100)
    # Keep the production warmup even when a smoke run overrides max_steps to a shorter duration.
    config.rl.lr_schedule = SFTLRScheduleConfig(kind="constant")
    config.rl.validation.every_steps = 500
    config.rl.save_every = 500
    # Async can overlap ordinary model-file writes, not gathering, sharded optimizer writes or
    # validation-transaction saves. Local-only checkpoints avoid blocking validation on S3 upload.
    config.rl.checkpoint_format = "consolidated"
    config.rl.save_async = True
    config.rl.checkpoint_store.backend = "local"
    config.rl.upload.enabled = False
    config.rl.upload.bucket = "bucket"
    config.rl.upload.credentials = credentials
    # Keep every local model checkpoint; with upload disabled these are the only copies. Optimizer state
    # (about twice the FP32 model) is kept only for the newest save, which is all exact resume needs.
    # If retention is explicitly bounded later, upload-backed pruning requires its archive receipt.
    config.rl.keep_model_last = 0
    config.rl.keep_optim_last = 1
    return config


def make_config() -> PosttrainSFTConfig:
    """The imaginaire.config.load_config entry point."""
    return build_config()

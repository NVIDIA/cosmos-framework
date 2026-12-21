# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""MOPD with a Hugging Face student: the part of a run that does not depend on its task.

A run supplies the rest, through dotlist overrides or a recipe of its own that starts from ``make_config``:

* the student: ``model_hf.name_or_path`` and ``rollout.name_or_path``;
* for single-turn prompts: ``rl.data``, ``rl.reward_provider_catalog`` and ``rl.reward`` (a metric only);
* the teachers, ``+rl.distillation.teachers.<id>.name_or_path=<HF checkpoint>``, their ``rl.distillation.routing``
  and the ``rl.distillation.objective``;
* the placement (``grid``, ``rollout.tensor_parallel_size``), the sampling and the schedule.

.. code-block:: bash

    python -m cosmos_framework.posttrain.entrypoints.mopd \\
        --config cosmos_framework/posttrain/configs/mopd_hf.py -- \\
        model_hf.name_or_path=<student> rollout.name_or_path=<student> \\
        +rl.distillation.teachers.math.name_or_path=<teacher> \\
        rl.distillation.routing.teacher=math rl.distillation.objective.name=sampled_token_pg ...
"""

from __future__ import annotations

from cosmos_framework.posttrain.config.config import build_root
from cosmos_framework.posttrain.config.config_mopd import PosttrainMOPDConfig
from cosmos_framework.posttrain.config.model import HF
from cosmos_framework.posttrain.config.mopd import DistillationConfig, ObjectiveConfig


def make_config() -> PosttrainMOPDConfig:
    # A self-contained HF root: the inherited cosmos3 model catalogs replace Transformers' default RoPE
    # initializer with one Qwen3.5-family configs cannot use.
    cfg = build_root(
        PosttrainMOPDConfig, "posttrain_mopd", register_experiment_configs=False, register_base_configs=False
    )
    cfg.job.project = "cosmos3_mopd"
    cfg.job.name = "mopd_hf"
    cfg.job.wandb_mode = "disabled"
    cfg.model_backend = HF
    cfg.model = None
    cfg.model_hf.attn_impl = "sdpa"
    cfg.model_hf.grad_ckpt = True
    cfg.model_hf.parallelism.dp_replicate = 1
    cfg.model_hf.parallelism.dp_shard = -1

    # fp32 parameters and Adam moments, bf16 compute, bf16 to the engines.
    cfg.rl.master_dtype = "float32"
    cfg.rl.param_dtype = "bfloat16"
    cfg.rl.reduce_dtype = "float32"
    cfg.rl.transfer_dtype = "bfloat16"
    cfg.rl.mixed_precision_mode = "fsdp_autocast"
    cfg.rl.checkpoint_format = "dcp"
    cfg.rl.save_async = False
    cfg.rl.keep_optim_last = 1
    # Frozen FSDP teachers on the student's cards, each taking them in turn (``rl.distillation.backend``).
    cfg.rl.distillation = DistillationConfig(backend="fsdp", objective=ObjectiveConfig(name="sampled_token_pg"))
    return cfg

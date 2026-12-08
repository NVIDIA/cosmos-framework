# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LiDAR TransformerVAE training recipe (H/8 × W/16).

Launch (example, 4 GPUs on one node):

    torchrun --nproc_per_node=4 --master_port=12341 -m scripts.train \\
      --config=projects/cosmos3/tokenizer/lidar_tokenizer/configs/experiment/lidar_transformer_vae.py

Default data is MADS v1 (``LIDAR_TOKENIZER_DATA_SOURCE=mads``): nested
``lidar/lidar_rangemap`` tars → ``prepare_lidar_video_3ch`` at raw
``128×3600`` with model-owned range bounds. Alternative: ``lidargen``.
Spatial compression is 8×16 (latent ``16×225``).

Defaults target ~2 epochs on 16 GPUs (4×4) with ~1M MADS clips
(``max_iter=125000``, ``batch_size=1``). Override via ``LIDAR_TOKENIZER_*`` env vars.
"""

from __future__ import annotations

import os

import attrs
import torch

from cosmos_framework.callbacks.progress_bar import ProgressBarCallback
from cosmos_framework.callbacks.tokenizer.lidar import (
    LidarMetricsLoggingCallback,
    LidarSampleVisualizationCallback,
)
from cosmos_framework.callbacks.tokenizer.uniae import (
    GradientClippingCallback,
    TokenizerWandBCallback,
)
from cosmos_framework.configs.base.config import Config, TrainingConfig
from cosmos_framework.configs.base.experiment.tokenizer.imaginaire_config import (
    build_imaginaire_config,
)
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core.config import PowerEMAConfig
from cosmos_framework.data.tokenizer.lidar.dataset import build_lidar_dataloader
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.runtime.io.tokenizer.lidar_paths import DEFAULT_DATA_ROOT
from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import DEFAULT_NETWORK_CONFIG
from cosmos_framework.trainer.pipelines.tokenizer.lidar.config import LidarTokenizerModelConfig
from cosmos_framework.trainer.pipelines.tokenizer.lidar.executor import LidarTokenizerExecutor
from cosmos_framework.trainer.pipelines.tokenizer.lidar.loss import LidarVAELoss
from cosmos_framework.trainer.pipelines.tokenizer.lidar.pipeline import LidarTokenizerPipeline

# =============================================================================
# Model
# =============================================================================

NETWORK_CONFIG = dict(DEFAULT_NETWORK_CONFIG)
NETWORK_CONFIG["gradient_checkpointing"] = True
# Built lazily rather than eagerly: the config is a frozen attrs class, and an
# instance embedded here becomes a read-only OmegaConf node that
# ``LazyConfig.save_yaml`` cannot rewrite when it stringifies values.
RANGE_PROJECTION = L(LidarRangeProjectionConfig)()

model = L(LidarTokenizerPipeline)(
    config=L(LidarTokenizerModelConfig)(
        range_projection=RANGE_PROJECTION,
        network=NETWORK_CONFIG,
        loss=L(LidarVAELoss)(
            recon_weight=1.0,
            range_weight=1.0,
            intensity_weight=1.0,
            kl_weight=1e-6,
            validity_weight=0.1,
            recon_reduction="masked_mean",
        ),
        freeze_encoder=False,
        latent_stats_ema_momentum=0.999,
        precision="float16",
        ema=L(PowerEMAConfig)(enabled=False),
    )
)


# =============================================================================
# Data
# =============================================================================

DATA_SOURCE = os.environ.get("LIDAR_TOKENIZER_DATA_SOURCE", "mads").lower()
DATA_ROOT = os.environ.get("LIDAR_TOKENIZER_DATA_ROOT", DEFAULT_DATA_ROOT)
NUM_WORKERS = int(os.environ.get("LIDAR_TOKENIZER_NUM_WORKERS", "4"))
TRAIN_BATCH_SIZE = int(os.environ.get("LIDAR_TOKENIZER_BATCH_SIZE", "1"))
NUM_SOURCE_FRAMES = int(os.environ.get("LIDAR_TOKENIZER_NUM_SOURCE_FRAMES", "8"))

dataloader_train = L(build_lidar_dataloader)(
    data_root=DATA_ROOT,
    batch_size=TRAIN_BATCH_SIZE,
    num_workers=NUM_WORKERS,
    num_source_frames=NUM_SOURCE_FRAMES,
    credential_path=os.environ.get("LIDAR_TOKENIZER_CREDENTIAL_PATH"),
    shuffle=True,
    drop_last=True,
    data_source=DATA_SOURCE,
    is_train=True,
    range_projection=RANGE_PROJECTION,
)

dataloader_val = L(build_lidar_dataloader)(
    data_root=DATA_ROOT,
    batch_size=1,
    num_workers=NUM_WORKERS,
    num_source_frames=NUM_SOURCE_FRAMES,
    credential_path=os.environ.get("LIDAR_TOKENIZER_CREDENTIAL_PATH"),
    max_samples=32,
    shuffle=False,
    drop_last=False,
    data_source=DATA_SOURCE,
    is_train=False,
    range_projection=RANGE_PROJECTION,
)


# =============================================================================
# Optimization / runtime
# =============================================================================

# ~1 epoch on 16 GPUs (4 nodes × 4) at batch_size=1 is 62_500 iters for 1M samples.
MAX_ITER = int(os.environ.get("LIDAR_TOKENIZER_MAX_ITER", "125000"))  # 2 epochs @ 16 GPUs
VIS_INTERVAL = int(os.environ.get("LIDAR_TOKENIZER_VIS_INTERVAL", "1000"))

optimizer = {
    "lr": 1e-4,
    "betas": (0.9, 0.999),
    "weight_decay": 0.0,
    "eps": 1e-8,
}

scheduler = {
    "warmup_steps": 1_000,
    "total_steps": MAX_ITER,
    "end_lr": 1e-5,
}

_callbacks = {
    "wandb": L(TokenizerWandBCallback)(),
    "progress_bar": L(ProgressBarCallback)(),
    "metrics_logging": L(LidarMetricsLoggingCallback)(
        log_interval=50,
        log_to_wandb=True,
    ),
    "grad_clip": L(GradientClippingCallback)(max_grad_norm=1.0),
    "sample_vis": L(LidarSampleVisualizationCallback)(
        vis_interval=VIS_INTERVAL,
        max_samples=1,
        log_to_wandb=True,
    ),
}

trainer = {
    "max_iter": MAX_ITER,
    "seed": 42,
    "cudnn": {"deterministic": False, "benchmark": True},
    "memory_format": torch.preserve_format,
    "distributed_parallelism": "ddp",
    "ddp": {
        "find_unused_parameters": False,
        "static_graph": True,
        "broadcast_buffers": True,
    },
    "grad_accum_iter": 1,
    "grad_scaler_args": {"enabled": False},
    "run_validation": False,
    "run_validation_on_start": False,
    "validation_iter": 1_000,
    "max_val_iter": 32,
    "logging_iter": 50,
    "timeout_period": 3_600,
    "straggler_detection": {"enabled": False},
    "profiling": {
        "torch": {
            "enabled": False,
            "target_ranks": [0, 1, 2, 3],
        },
        "gpu_memory": {
            "enabled": False,
            "target_ranks": [0, 1, 2, 3],
        },
    },
    "callbacks": _callbacks,
}

checkpoint = {
    "type": None,
    "dcp_async_mode_enabled": False,
    "save_enabled": True,
    "save_at_train_end": True,
    "save_iter": 10_000,
    "load_path": os.environ.get("LIDAR_TOKENIZER_LOAD_PATH"),
    "load_training_state": False,
    "strict_resume": True,
    "verbose": True,
    "keys_not_to_resume": [],
    "broadcast_via_filesystem": True,
    "save_to_object_store": {"enabled": False},
    "load_from_object_store": {"enabled": False},
    "jit": {"enabled": False, "input_shape": None, "device": "cuda", "dtype": "bfloat16", "strict": True},
}

model_parallel = {
    "pipeline_model_parallel_size": 1,
    "tensor_model_parallel_size": 1,
    "context_parallel_size": 1,
    "sequence_parallel": False,
}

job = {
    "project": "cosmos3_tokenizer",
    "group": "lidar",
    "name": os.environ.get("LIDAR_TOKENIZER_JOB_NAME", "lidar_transformer_vae"),
    "wandb_mode": "online",
}


def make_config() -> Config:
    """Build the native Imaginaire config consumed by ``scripts.train``."""
    config = build_imaginaire_config(
        model=model,
        dataloader_train=dataloader_train,
        dataloader_val=dataloader_val,
        trainer=trainer,
        checkpoint=checkpoint,
        job=job,
        optimizer=optimizer,
        scheduler=scheduler,
        model_parallel=model_parallel,
    )
    # RF-024T P2: the refactor Trainer builds the executor around the pipeline from config.executor, a field of
    # TrainingConfig; an attribute set on the built Config would not survive override() or LazyConfig.save_yaml.
    return TrainingConfig(
        **{field.name: getattr(config, field.name) for field in attrs.fields(type(config)) if field.init},
        executor=L(LidarTokenizerExecutor)(),
    )

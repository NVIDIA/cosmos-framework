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

"""Shared builder for controlled LiDAR range/bin ablations."""

from __future__ import annotations

import os

import attrs
import torch

from cosmos_framework.callbacks.ema import EMAModelCallback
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


def build_lidar_range_bin_config(
    *,
    semantic_width: int,
    model_width: int,
    max_range: float,
    job_name: str,
    window_width: int,
    patch_size: tuple[int, int] = (2, 4),
    depths: tuple[int, ...] = tuple(DEFAULT_NETWORK_CONFIG["depths"]),
    num_heads: tuple[int, ...] = tuple(DEFAULT_NETWORK_CONFIG["num_heads"]),
    point_weight: float = 0.0,
    gradient_weight: float = 0.0,
    recon_weight: float = 1.0,
    validity_weight: float = 0.1,
    recon_reduction: str = "masked_mean",
    batch_size: int = 1,
    init_from_checkpoint: str | None = None,
    precision: str = "float16",
    ema_enabled: bool = False,
    ema_rate: float = 0.1,
    max_iter: int = 300_000,
    save_iter: int = 10_000,
    learning_rate: float = 1e-4,
    end_lr: float = 1e-5,
    group: str = "lidar_range_bin_ablation",
) -> Config:
    """Build one LiDAR V1 range/bin experiment.

    Spatial compression is ``patch_size * 2 ** (len(depths) - 1)`` per axis, so
    ``depths`` is how a recipe buys compression without coarsening the patch
    embedding. V1.2 adds a fourth level to reach a symmetric 16x16.

    Recipes train from scratch unless ``init_from_checkpoint`` names a published
    tokenizer to start the network from.

    ``precision`` is the autocast dtype for the forward pass, the loss
    included; anything other than ``bf16``/``float16`` disables autocast. Note
    that the trainer runs with no gradient scaler, so under float16 there is
    nothing to detect a non-finite gradient and skip the step -- one overflow
    writes NaN into the weights and every later iteration inherits it.

    ``max_iter`` is also the LR decay horizon, so a shorter schedule compresses
    the ramp down to ``end_lr`` rather than truncating it partway. The warmup
    (1k) stays absolute, so it claims a larger share of a short run. Cut
    ``save_iter`` alongside a shortened schedule: which iterate gets published
    is decided by measuring the candidates, so the interval sets how finely a
    run can be picked from.

    ``learning_rate`` and ``end_lr`` default to what the V1 ablations tuned at
    global batch 16 (4 nodes, batch 1). Resist scaling them with node count:
    ``max_grad_norm`` 1.0 saturates on this objective, so the update is a
    unit-norm step times the rate and the usual noise argument for a larger
    batch does not apply. V1.2 tried square-root scaling for a 16-node launch
    and diverged past a loss that had already reached 0.35. Cut them instead
    when ``init_from_checkpoint`` names a converged network: the same 1e-4 that
    trains one from scratch walks a finished one off its minimum.

    ``ema_enabled`` tracks a second, exponentially averaged copy of the
    trainable weights, costing one extra float32 copy of the network per rank.
    It also registers ``EMAModelCallback``, which is what performs the update,
    so the two cannot be set independently. ``ema_rate`` is the EDM2 power-EMA
    relative width: the averaging window is that fraction of the steps taken,
    so it stays proportionate on any ``max_iter``. Prefer it over a fixed decay
    rate, which V1.2 shipped with and which averaged worse than the live
    weights for its whole 64k run.

    The loss defaults are the range/bin ablation objective: per-valid-ray masked
    L1 plus KL plus a lightly weighted validity BCE, with no geometric terms.
    The V1.2 recipes move all of these onto LiDARGen's own settings.
    """
    if len(num_heads) != len(depths):
        raise ValueError(f"num_heads must have one entry per level, got {num_heads} for depths {depths}")
    min_range = 5.0
    data_source = os.environ.get("LIDAR_TOKENIZER_DATA_SOURCE", "mads").lower()
    data_root = os.environ.get("LIDAR_TOKENIZER_DATA_ROOT", DEFAULT_DATA_ROOT)
    num_workers = int(os.environ.get("LIDAR_TOKENIZER_NUM_WORKERS", "4"))
    # Per GPU: the sampler shards the dataset across ranks rather than
    # splitting the batch. LIDAR_TOKENIZER_BATCH_SIZE still wins, so a node
    # that cannot hold the recipe's default does not need a config edit.
    train_batch_size = int(os.environ.get("LIDAR_TOKENIZER_BATCH_SIZE", str(batch_size)))
    num_source_frames = int(os.environ.get("LIDAR_TOKENIZER_NUM_SOURCE_FRAMES", "8"))
    vis_interval = int(os.environ.get("LIDAR_TOKENIZER_VIS_INTERVAL", "1000"))

    network_config = dict(DEFAULT_NETWORK_CONFIG)
    network_config.update(
        {
            "resolution": [128, model_width],
            "patch_size": list(patch_size),
            "window_size": [5, window_width],
            "depths": list(depths),
            "num_heads": list(num_heads),
            # Derived from the level count rather than passed in: the network
            # wants one dilation per level and one temporal flag per merge, and
            # a mismatch there is only caught once the model is built.
            "dilation": [1] * len(depths),
            "temporal_downsample": [False] * (len(depths) - 1),
            "temporal_upsample": [False] * (len(depths) - 1),
            "gradient_checkpointing": True,
        }
    )
    # Built lazily rather than eagerly: the config is a frozen attrs class, and
    # an instance embedded here becomes a read-only OmegaConf node that
    # ``LazyConfig.save_yaml`` cannot rewrite when it stringifies values.
    range_projection = L(LidarRangeProjectionConfig)(
        semantic_width=semantic_width,
        model_width=model_width,
        min_range_m=min_range,
        max_range_m=max_range,
    )
    model = L(LidarTokenizerPipeline)(
        config=L(LidarTokenizerModelConfig)(
            range_projection=range_projection,
            network=network_config,
            loss=L(LidarVAELoss)(
                recon_weight=recon_weight,
                range_weight=1.0,
                intensity_weight=1.0,
                kl_weight=1e-6,
                validity_weight=validity_weight,
                point_weight=point_weight,
                gradient_weight=gradient_weight,
                recon_reduction=recon_reduction,
            ),
            freeze_encoder=False,
            init_from_checkpoint=init_from_checkpoint,
            latent_stats_ema_momentum=0.999,
            precision=precision,
            ema=L(PowerEMAConfig)(enabled=ema_enabled, s=ema_rate),
        )
    )

    common_data = {
        "data_root": data_root,
        "num_workers": num_workers,
        "num_source_frames": num_source_frames,
        "credential_path": os.environ.get("LIDAR_TOKENIZER_CREDENTIAL_PATH"),
        "data_source": data_source,
        "range_projection": range_projection,
    }
    dataloader_train = L(build_lidar_dataloader)(
        **common_data,
        batch_size=train_batch_size,
        shuffle=True,
        drop_last=True,
        is_train=True,
    )
    dataloader_val = L(build_lidar_dataloader)(
        **common_data,
        batch_size=1,
        max_samples=32,
        shuffle=False,
        drop_last=False,
        is_train=False,
    )

    callbacks = {
        "wandb": L(TokenizerWandBCallback)(),
        "progress_bar": L(ProgressBarCallback)(),
        "metrics_logging": L(LidarMetricsLoggingCallback)(log_interval=50, log_to_wandb=True),
        "grad_clip": L(GradientClippingCallback)(max_grad_norm=1.0),
        "sample_vis": L(LidarSampleVisualizationCallback)(
            vis_interval=vis_interval,
            max_samples=1,
            log_to_wandb=True,
        ),
    }
    if ema_enabled:
        # Registered only when enabled, because the callback asserts the model
        # has no ``ema`` attribute in the disabled case and this model always
        # defines one (as ``None``). Without it the tracker would be built and
        # checkpointed but never updated, leaving the average pinned to the
        # weights at step 0.
        callbacks["ema"] = L(EMAModelCallback)()
    trainer = {
        "max_iter": max_iter,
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
        "callbacks": callbacks,
    }
    checkpoint = {
        "type": None,
        "dcp_async_mode_enabled": False,
        "save_enabled": True,
        "save_at_train_end": True,
        "save_iter": save_iter,
        "load_path": None,
        "load_training_state": False,
        "strict_resume": True,
        "verbose": True,
        "keys_not_to_resume": [],
        "broadcast_via_filesystem": True,
        "save_to_object_store": {"enabled": False},
        "load_from_object_store": {"enabled": False},
        "jit": {
            "enabled": False,
            "input_shape": None,
            "device": "cuda",
            "dtype": "bfloat16",
            "strict": True,
        },
    }
    optimizer = {
        "lr": learning_rate,
        "betas": (0.9, 0.999),
        "weight_decay": 0.0,
        "eps": 1e-8,
    }
    scheduler = {
        "warmup_steps": 1_000,
        "total_steps": max_iter,
        "end_lr": end_lr,
    }
    job = {
        "project": "cosmos3_tokenizer",
        "group": group,
        "name": job_name,
        "wandb_mode": "online",
    }
    model_parallel = {
        "pipeline_model_parallel_size": 1,
        "tensor_model_parallel_size": 1,
        "context_parallel_size": 1,
        "sequence_parallel": False,
    }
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

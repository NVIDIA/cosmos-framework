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

"""Tokenizer helpers for building native imaginaire training configs."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import attrs
from omegaconf import DictConfig, ListConfig, OmegaConf

from cosmos_framework.configs.base.config import (
    CheckpointConfig,
    CompileConfig,
    Config,
    CpuMemoryProfilerConfig,
    CuDNNConfig,
    DDPConfig,
    GpuAllocatorProfilerConfig,
    GpuMemoryProfilerConfig,
    JITConfig,
    JobConfig,
    NsysProfilerConfig,
    ObjectStoreConfig,
    Profiling,
    StragglerDetectionConfig,
    TorchProfilerConfig,
    TrainerConfig,
    TrainingConfig,
    make_freezable,
)
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core.registry import locate
from cosmos_framework.runtime.io.tokenizer.uniae_paths import configure_hf_cache_env
from cosmos_framework.trainer.pipelines.tokenizer.visual.trainer import TokenizerTrainer

try:
    from megatron.core import ModelParallelConfig
except ImportError:
    ModelParallelConfig = None


def setup_hf_cache(user: str | None = None) -> None:
    """Set default HuggingFace cache env vars for tokenizer jobs if unset."""
    cache_dir = configure_hf_cache_env(user)
    os.makedirs(cache_dir, exist_ok=True)


def _env_flag_enabled(name: str) -> bool:
    """Return whether a boolean environment flag is enabled."""
    return os.environ.get(name, "").lower() in {"1", "true", "yes", "on"}


def deep_instantiate(cfg: Any) -> Any:
    """Recursively instantiate nested LazyCall objects inside plain dicts.

    This helper assumes the config graph is acyclic.
    """
    if isinstance(cfg, (DictConfig, dict)):
        if "_target_" in cfg:
            processed: dict[str, Any] = {}
            for key, value in cfg.items():
                if key == "_target_":
                    processed[key] = value
                else:
                    processed[key] = deep_instantiate(value)

            cls = processed.pop("_target_")
            if isinstance(cls, str):
                cls = locate(cls)
            return cls(**processed)
        return {key: deep_instantiate(value) for key, value in cfg.items()}

    if isinstance(cfg, (ListConfig, list)):
        return [deep_instantiate(value) for value in cfg]

    return cfg


class DeferredDataloader:
    """Instantiate a validation dataloader lazily on first use."""

    def __init__(self, dataloader_cfg: Any) -> None:
        self._dataloader_cfg = dataloader_cfg
        self._dataloader: Any | None = None

    def _get_dataloader(self) -> Any:
        if self._dataloader is None:
            self._dataloader = deep_instantiate(self._dataloader_cfg)
        return self._dataloader

    def __iter__(self) -> Any:
        return iter(self._get_dataloader())

    def __len__(self) -> int:
        return len(self._get_dataloader())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_dataloader(), name)


def instantiate_recursive_cfg(dataloader_cfg: Any) -> Any:
    """Instantiate tokenizer dataloader configs with nested LazyCalls."""
    return deep_instantiate(dataloader_cfg)


def instantiate_deferred_cfg(dataloader_cfg: Any) -> DeferredDataloader:
    """Wrap a tokenizer validation dataloader config for lazy instantiation."""
    return DeferredDataloader(dataloader_cfg)


@make_freezable
@attrs.define(slots=False)
class TokenizerCheckpointConfig(CheckpointConfig):
    """Checkpoint config with tokenizer-specific resume flags."""

    load_path_overrides_resume: bool = False
    dcp_allow_mismatched_size: bool = False
    required_shape_compatible_model_key_patterns: list[str] = attrs.field(factory=list)
    require_complete_u0: bool = False
    required_u0_checkpoint_sha256: str = ""
    required_u0_metadata: dict[str, Any] = attrs.field(factory=dict)
    require_tokenizer_acceptance_marker: bool = False
    save_enabled: bool = True
    save_at_train_end: bool = True


def _to_plain_dict(data: Any) -> dict[str, Any]:
    """Convert OmegaConf-backed mappings to plain Python dicts."""
    if data is None:
        return {}
    if isinstance(data, DictConfig):
        container = OmegaConf.to_container(data, resolve=False)
        assert isinstance(container, dict)
        return container
    return dict(data)


def _wrap_recursive_dataloader(dataloader_cfg: Any) -> Any:
    """Return a LazyCall that defers tokenizer recursive dataloader instantiation."""
    return L(instantiate_recursive_cfg)(_recursive_=False, dataloader_cfg=dataloader_cfg)


def _wrap_deferred_dataloader(dataloader_cfg: Any) -> Any:
    """Return a LazyCall that defers tokenizer validation dataloader instantiation."""
    return L(instantiate_deferred_cfg)(_recursive_=False, dataloader_cfg=dataloader_cfg)


def _build_job_config(job: Any) -> JobConfig:
    """Build a standard imaginaire job config."""
    job_config = JobConfig(**_to_plain_dict(job))
    if _env_flag_enabled("TOKENIZER_APPEND_JOB_NAME_TIMESTAMP"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_config.name = f"{job_config.name}_{timestamp}"
    return job_config


def _build_checkpoint_config(checkpoint: Any) -> TokenizerCheckpointConfig:
    """Build a tokenizer checkpoint config compatible with scripts.train."""
    checkpoint_dict = _to_plain_dict(checkpoint)
    save_to_object_store = ObjectStoreConfig(**_to_plain_dict(checkpoint_dict.pop("save_to_object_store", None)))
    load_from_object_store = ObjectStoreConfig(**_to_plain_dict(checkpoint_dict.pop("load_from_object_store", None)))
    jit = JITConfig(**_to_plain_dict(checkpoint_dict.pop("jit", None)))
    return TokenizerCheckpointConfig(
        save_to_object_store=save_to_object_store,
        load_from_object_store=load_from_object_store,
        jit=jit,
        **checkpoint_dict,
    )


def _build_profiling_config(profiling: Any) -> Profiling:
    """Build native profiler sections from tokenizer recipe dictionaries."""
    profiling_dict = _to_plain_dict(profiling)
    return Profiling(
        torch=TorchProfilerConfig(**_to_plain_dict(profiling_dict.pop("torch", None))),
        nsys=NsysProfilerConfig(**_to_plain_dict(profiling_dict.pop("nsys", None))),
        cpu_memory=CpuMemoryProfilerConfig(**_to_plain_dict(profiling_dict.pop("cpu_memory", None))),
        gpu_memory=GpuMemoryProfilerConfig(**_to_plain_dict(profiling_dict.pop("gpu_memory", None))),
        gpu_allocator=GpuAllocatorProfilerConfig(**_to_plain_dict(profiling_dict.pop("gpu_allocator", None))),
        **profiling_dict,
    )


def _build_trainer_config(trainer: Any) -> TrainerConfig:
    """Build a standard imaginaire trainer config with tokenizer trainer type."""
    trainer_dict = _to_plain_dict(trainer)
    trainer_config = TrainerConfig()
    trainer_config.type = TokenizerTrainer

    trainer_field_names = {field.name for field in attrs.fields(TrainerConfig)}
    structured_builders = {
        "ddp": lambda value: DDPConfig(**_to_plain_dict(value)),
        "cudnn": lambda value: CuDNNConfig(**_to_plain_dict(value)),
        "straggler_detection": lambda value: StragglerDetectionConfig(**_to_plain_dict(value)),
        "profiling": _build_profiling_config,
        "compile_config": lambda value: CompileConfig(**_to_plain_dict(value)),
    }

    for key, value in trainer_dict.items():
        if key == "type":
            continue
        if key == "callbacks":
            trainer_config.callbacks = _to_plain_dict(value) or trainer_config.callbacks
            continue
        if key == "grad_scaler_args":
            trainer_config.grad_scaler_args = _to_plain_dict(value) or dict(trainer_config.grad_scaler_args)
            continue
        if key in structured_builders:
            setattr(trainer_config, key, structured_builders[key](value))
            continue
        if key in trainer_field_names:
            setattr(trainer_config, key, value)

    return trainer_config


def _build_model_parallel_config(model_parallel: Any) -> Any:
    """Build a Megatron model parallel config when Megatron is available."""
    if ModelParallelConfig is None:
        return None
    return ModelParallelConfig(**_to_plain_dict(model_parallel))


def _build_optimizer_config(optimizer: Any) -> dict[str, Any]:
    """Normalize tokenizer optimizer config to the runtime dictionary format."""
    optimizer_dict = _to_plain_dict(optimizer)
    # Preserve the optimizer defaults used by tokenizer experiments that omit
    # individual fields when running under scripts.train.
    normalized = {
        "lr": 3e-4,
        "betas": (0.9, 0.95),
        "weight_decay": 0.1,
        "encoder_lr_multiplier": 0.1,
        "decoder_lr_multiplier": 1.0,
        "text_decoder_lr_multiplier": 1.0,
        "eps": 1e-8,
    }
    normalized.update(optimizer_dict)
    return normalized


def _build_scheduler_config(scheduler: Any, trainer: Any) -> dict[str, Any]:
    """Normalize tokenizer scheduler config to the runtime dictionary format."""
    scheduler_dict = _to_plain_dict(scheduler)
    trainer_dict = _to_plain_dict(trainer)
    total_steps = scheduler_dict.get("total_steps") or trainer_dict.get("max_iter", 200000)
    return {
        "warmup_steps": scheduler_dict.get("warmup_steps", 2000),
        "total_steps": total_steps,
        "end_lr": scheduler_dict.get("end_lr", 3e-5),
    }


def build_imaginaire_config(
    *,
    model: Any,
    dataloader_train: Any,
    dataloader_val: Any,
    trainer: Any,
    checkpoint: Any,
    job: Any,
    optimizer: Any,
    scheduler: Any,
    model_parallel: Any,
    executor: Any = None,
) -> Config:
    """Build a native imaginaire ``Config`` for tokenizer training."""
    setup_hf_cache()

    # RF-024T P3 U2 decision D-U2-4: the refactor Trainer builds the executor from ``TrainingConfig.executor``. A recipe
    # that passes an executor gets a ``TrainingConfig`` with the same fields; without one the builder returns the plain
    # ``Config``, around which the LiDAR recipes bind their own executor (RF-024T P2 decision D-P2-4).
    config_cls = Config if executor is None else TrainingConfig
    executor_kwargs = {} if executor is None else {"executor": executor}
    return config_cls(
        **executor_kwargs,
        model=model,
        optimizer=_build_optimizer_config(optimizer),
        scheduler=_build_scheduler_config(scheduler, trainer),
        dataloader_train=_wrap_recursive_dataloader(dataloader_train),
        dataloader_val=_wrap_deferred_dataloader(dataloader_val) if dataloader_val is not None else None,
        job=_build_job_config(job),
        trainer=_build_trainer_config(trainer),
        model_parallel=_build_model_parallel_config(model_parallel),
        checkpoint=_build_checkpoint_config(checkpoint),
    )

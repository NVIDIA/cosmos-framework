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

# isort: off
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import attrs
import wandb
from omegaconf import DictConfig
from wandb.sdk.lib.runid import generate_id

from cosmos_framework.configs.core.lazy import LazyConfig
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import object_store
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.launch.tokenizer_defaults import (
    TOKENIZER_RESUME_WANDB_WITHOUT_CHECKPOINT_ENV,
    get_tokenizer_wandb_entity,
    get_tokenizer_wandb_project,
)

# isort: on

if TYPE_CHECKING:
    from cosmos_framework.configs.base.config import Config
    from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig
    from cosmos_framework.trainer.pipelines.base import PipelineBase

WANDB_HEALTH_FILENAME = "wandb_health.json"


@distributed.rank0_only
def init_wandb(config: Config, model: PipelineBase) -> None:
    """Initialize W&B for tokenizer runs.

    Tokenizer canaries frequently reuse the same checkpoint directory while
    intentionally starting training from iteration 0. In that case, we must not
    resume the previous W&B run just because ``wandb_id.txt`` exists.
    """
    del model

    config_job = _resolve_job_config(config)
    wandb_project = get_tokenizer_wandb_project(config_job.project)

    config_checkpoint = config.checkpoint
    resume_wandb = _should_resume_wandb(config_job, config_checkpoint)
    wandb_id = _read_wandb_id(config_job, config_checkpoint) if resume_wandb else None
    if wandb_id is None:
        wandb_id = generate_id()
        _write_wandb_id(config_job, config_checkpoint, wandb_id=wandb_id)
        log.info(f"Generating new wandb ID: {wandb_id}")
    else:
        log.info(f"Resuming with existing wandb ID: {wandb_id}")

    local_safe_yaml_fp = LazyConfig.save_yaml(config, os.path.join(config_job.path_local, "config.yaml"))
    if os.path.exists(local_safe_yaml_fp):
        config_resolved = easy_io.load(local_safe_yaml_fp)
    else:
        config_resolved = attrs.asdict(config)

    run = wandb.init(
        force=True,
        entity=get_tokenizer_wandb_entity(),
        id=wandb_id,
        project=wandb_project,
        group=config_job.group,
        name=config_job.name,
        config=config_resolved,
        dir=config_job.path_local,
        resume="allow" if resume_wandb else "never",
        mode=config_job.wandb_mode,
    )
    run_url = _resolve_run_url(run=run, config_job=config_job, run_id=wandb_id)
    _write_wandb_health(
        config_job,
        native_status="initialized",
        run_id=wandb_id,
        run_url=run_url,
        resume_enabled=resume_wandb,
        mode=config_job.wandb_mode,
    )
    if run_url is not None:
        log.info(f"W&B run initialized: {run_url}")


@distributed.rank0_only
def record_wandb_log_heartbeat(config: Config, iteration: int) -> None:
    """Persist a local heartbeat that rank 0 is still attempting native W&B logging."""
    from cosmos_framework.configs.core.config import JobConfig

    if not isinstance(config, (DictConfig, JobConfig)) and not hasattr(config, "job"):
        return
    config_job = _resolve_job_config(config)
    try:
        _write_wandb_health(
            config_job,
            native_status="logging",
            last_native_log_step=iteration,
        )
    except OSError:
        log.warning("Skipping tokenizer W&B heartbeat write because the target path is unavailable.")


def _should_resume_wandb(config_job: JobConfig, config_checkpoint: CheckpointConfig) -> bool:
    """Return whether the tokenizer W&B run should resume."""
    explicit_retry = os.environ.get(TOKENIZER_RESUME_WANDB_WITHOUT_CHECKPOINT_ENV, "").strip().lower()
    if explicit_retry in {"1", "true"}:
        return True
    if explicit_retry not in {"", "0", "false"}:
        raise ValueError(f"{TOKENIZER_RESUME_WANDB_WITHOUT_CHECKPOINT_ENV} must be one of 1, true, 0, or false.")

    load_path = _checkpoint_value(config_checkpoint, "load_path", "")
    load_path_overrides_resume = _checkpoint_value(config_checkpoint, "load_path_overrides_resume", False)
    load_training_state = _checkpoint_value(config_checkpoint, "load_training_state", False)
    if load_path and load_path_overrides_resume:
        return bool(load_training_state)

    latest_checkpoint_file, _ = _read_latest_checkpoint_reference(config_job, config_checkpoint)
    return latest_checkpoint_file is not None


def _read_latest_checkpoint_reference(
    config_job: JobConfig,
    config_checkpoint: CheckpointConfig,
) -> tuple[str | None, str | None]:
    """Find the latest same-run checkpoint marker and backend."""
    checkpoint_dir_local = f"{config_job.path_local}/checkpoints"
    checkpoint_dir_object_store = f"{config_job.path}/checkpoints"

    candidates: list[tuple[str, str]] = []
    if config_checkpoint.load_from_object_store.enabled:
        candidates.append(("object_store", checkpoint_dir_object_store))
    candidates.append(("local", checkpoint_dir_local))
    if not config_checkpoint.load_from_object_store.enabled and config_checkpoint.save_to_object_store.enabled:
        candidates.append(("object_store", checkpoint_dir_object_store))

    object_store_client = _get_resume_object_store_client(config_checkpoint)
    seen_backends: set[str] = set()
    for backend, checkpoint_dir in candidates:
        if backend in seen_backends:
            continue
        seen_backends.add(backend)
        latest_path = f"{checkpoint_dir}/latest_checkpoint.txt"
        if backend == "local":
            if os.path.isfile(latest_path):
                with open(latest_path) as file:
                    return file.read().strip(), backend
            continue
        if object_store_client is not None and object_store_client.object_exists(key=latest_path):
            return object_store_client.load_object(key=latest_path, type="text").strip(), backend
    return None, None


def _get_resume_object_store_client(config_checkpoint: CheckpointConfig) -> object_store.ObjectStore | None:
    """Return the object-store client used for tokenizer auto-resume checks."""
    if config_checkpoint.load_from_object_store.enabled:
        return object_store.ObjectStore(config_checkpoint.load_from_object_store)
    if config_checkpoint.save_to_object_store.enabled:
        return object_store.ObjectStore(config_checkpoint.save_to_object_store)
    return None


def _read_wandb_id(config_job: JobConfig, config_checkpoint: CheckpointConfig) -> str | None:
    """Read the tokenizer W&B job ID, if present."""
    object_store_loader = _get_resume_object_store_client(config_checkpoint)
    if object_store_loader is not None:
        wandb_id_path = f"{config_job.path}/wandb_id.txt"
        if object_store_loader.object_exists(key=wandb_id_path):
            return object_store_loader.load_object(key=wandb_id_path, type="text").strip()

    wandb_id_path = f"{config_job.path_local}/wandb_id.txt"
    if os.path.isfile(wandb_id_path):
        with open(wandb_id_path) as file:
            return file.read().strip()
    return None


def _write_wandb_id(config_job: JobConfig, config_checkpoint: CheckpointConfig, wandb_id: str) -> None:
    """Write the tokenizer W&B job ID."""
    content = f"{wandb_id}\n"
    if config_checkpoint.save_to_object_store.enabled:
        object_store_saver = object_store.ObjectStore(config_checkpoint.save_to_object_store)
        wandb_id_path = f"{config_job.path}/wandb_id.txt"
        object_store_saver.save_object(content, key=wandb_id_path, type="text")
    else:
        wandb_id_path = f"{config_job.path_local}/wandb_id.txt"
        with open(wandb_id_path, "w") as file:
            file.write(content)


def _checkpoint_value(config_checkpoint: CheckpointConfig, key: str, default: object) -> object:
    """Read a checkpoint config field with a default for partial DictConfigs."""
    if isinstance(config_checkpoint, DictConfig):
        return config_checkpoint.get(key, default)
    return getattr(config_checkpoint, key, default)


def _resolve_job_config(config: Config | JobConfig | DictConfig) -> JobConfig:
    """Resolve a concrete tokenizer job config from config-like inputs."""
    from cosmos_framework.configs.core.config import JobConfig

    if isinstance(config, JobConfig):
        return config
    if isinstance(config, DictConfig):
        return JobConfig(**config)

    job_config = getattr(config, "job", None)
    if job_config is None:
        # Lightweight test stubs often only provide the trainer subsection.
        # Fall back to a default JobConfig so heartbeat helpers remain best-effort.
        return JobConfig()
    if isinstance(job_config, DictConfig):
        return JobConfig(**job_config)
    return job_config


def _write_wandb_health(
    config_job: JobConfig,
    *,
    native_status: str,
    run_id: str | None = None,
    run_url: str | None = None,
    resume_enabled: bool | None = None,
    mode: str | None = None,
    last_native_log_step: int | None = None,
) -> None:
    """Write the local tokenizer W&B health snapshot."""
    health_path = Path(config_job.path_local) / WANDB_HEALTH_FILENAME
    payload = _read_wandb_health(health_path)
    payload.update(
        {
            "group": config_job.group,
            "name": config_job.name,
            "native_status": native_status,
            "project": get_tokenizer_wandb_project(config_job.project),
            "updated_at_utc": _utc_now_isoformat(),
        }
    )
    if run_id is not None:
        payload["run_id"] = run_id
    if run_url is not None:
        payload["run_url"] = run_url
    if resume_enabled is not None:
        payload["resume_enabled"] = resume_enabled
    if mode is not None:
        payload["mode"] = mode
    if last_native_log_step is not None:
        payload["last_native_log_step"] = last_native_log_step
        payload["last_native_log_at_utc"] = payload["updated_at_utc"]

    sync_interval_seconds = _read_sync_interval_seconds()
    if sync_interval_seconds is not None:
        payload["fallback_sync_interval_seconds"] = sync_interval_seconds

    sync_log_path = os.environ.get("TOKENIZER_WANDB_SYNC_LOG")
    if sync_log_path:
        payload["fallback_sync_log"] = sync_log_path

    health_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = health_path.with_suffix(health_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(health_path)


def _read_wandb_health(health_path: Path) -> dict[str, object]:
    """Load the local tokenizer W&B health snapshot when present."""
    if not health_path.is_file():
        return {}
    try:
        content = json.loads(health_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return content if isinstance(content, dict) else {}


def _read_sync_interval_seconds() -> int | None:
    """Read the fallback sync interval from the environment when available."""
    raw_value = os.environ.get("TOKENIZER_WANDB_SYNC_INTERVAL_SECONDS")
    if raw_value is None or raw_value == "":
        return None
    try:
        return int(raw_value)
    except ValueError:
        return None


def _resolve_run_url(run: object, config_job: JobConfig, run_id: str) -> str | None:
    """Resolve a W&B run URL from the SDK run object or environment."""
    run_url = getattr(run, "url", None)
    if isinstance(run_url, str) and run_url:
        return run_url

    entity = getattr(run, "entity", None) or get_tokenizer_wandb_entity()
    if isinstance(entity, str) and entity:
        wandb_project = get_tokenizer_wandb_project(config_job.project)
        return f"https://wandb.ai/{entity}/{wandb_project}/runs/{run_id}"
    return None


def _utc_now_isoformat() -> str:
    """Return a compact UTC timestamp for local W&B health snapshots."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

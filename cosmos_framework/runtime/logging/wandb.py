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

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Literal, cast

import attrs
import wandb
from omegaconf import DictConfig
from wandb.sdk.lib.runid import generate_id

from cosmos_framework.configs.core.lazy import LazyConfig
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io, object_store
from cosmos_framework.runtime.launch.defaults import get_wandb_entity, get_wandb_project
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from cosmos_framework.configs.base.config import Config
    from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig
    from cosmos_framework.trainer.pipelines.base import PipelineBase

JOB_INFO = {}


def set_wandb_job_info(job_info: dict) -> None:
    """Set the job info for the W&B logger.

    Args:
        job_info (dict): The job info.
    """
    JOB_INFO.update(job_info)


@distributed.rank0_only
def init_wandb(config: Config, model: PipelineBase) -> None:
    """Initialize Weights & Biases (wandb) logger.

    Args:
        config (Config): The config object for the Imaginaire codebase.
        model (PipelineBase): The PyTorch model.
    """
    if isinstance(config.job, DictConfig):
        from cosmos_framework.configs.core.config import JobConfig

        # `job.path` / `job.path_local` are JobConfig @property values, not attrs fields;
        # some experiment configs stash resolved copies of them onto the DictConfig
        # (e.g. `config.job.path = ...`), so filter to fields JobConfig actually accepts.
        job_fields = {f.name for f in attrs.fields(JobConfig)}
        config_job = JobConfig(**{str(k): v for k, v in config.job.items() if k in job_fields})
    else:
        config_job = config.job
    config_checkpoint = config.checkpoint
    wandb_project = get_wandb_project(config_job.project)
    wandb_force_new_id = config_job.wandb_mode == "online_force_new_id"
    wandb_mode = cast(
        Literal["online", "offline", "disabled", "shared"],
        "online" if wandb_force_new_id else config_job.wandb_mode,
    )
    # Try to fetch the W&B job ID for resuming training, unless a fresh run was requested.
    wandb_id = None if wandb_force_new_id else _read_wandb_id(config_job, config_checkpoint)
    if wandb_id is None:
        # Generate a new W&B job ID.
        wandb_id = generate_id()
        _write_wandb_id(config_job, config_checkpoint, wandb_id=wandb_id)
        log.info(f"Generating new wandb ID: {wandb_id}")
    else:
        log.info(f"Resuming with existing wandb ID: {wandb_id}")
    # refactor config so that wandb better understands it
    local_safe_yaml_fp = LazyConfig.save_yaml(config, os.path.join(config_job.path_local, "config.yaml"))
    if os.path.exists(local_safe_yaml_fp):
        config_resolved = easy_io.load(local_safe_yaml_fp)
    else:
        config_resolved = attrs.asdict(config)
    # Initialize the wandb library. If we attempt to resume an existing run
    # but the current user does not have permission to update that run
    # (common when re-using an ID created by someone else), fall back to
    # creating a fresh run ID and re-initializing.
    try:
        wandb.init(
            force=True,
            entity=get_wandb_entity(),
            id=wandb_id,
            project=wandb_project,
            group=config_job.group,
            name=config_job.name,
            config=config_resolved,
            dir=config_job.path_local,
            resume="allow",
            mode=wandb_mode,
        )
    except Exception as e:
        # Detect common permission / upload errors from wandb and recover
        msg = str(e)
        if (
            "member role does not have Update Run permission" in msg
            or "Error uploading run" in msg
            or "returned error 403" in msg
        ):
            log.warning("W&B run exists but current user lacks update permission; starting a new run instead.")
            # Generate and persist a new wandb id, then create a fresh run.
            wandb_id = generate_id()
            _write_wandb_id(config_job, config_checkpoint, wandb_id=wandb_id)
            wandb.init(
                force=True,
                entity=get_wandb_entity(),
                id=wandb_id,
                project=wandb_project,
                group=config_job.group,
                name=config_job.name,
                config=config_resolved,
                dir=config_job.path_local,
                mode=wandb_mode,
            )
        elif "returned error 401" in msg or "user is not logged in" in msg:
            log.warning("W&B authentication failed (401); falling back to offline mode. Error: %s", msg)
            wandb.init(
                force=True,
                entity=get_wandb_entity(),
                id=wandb_id,
                project=wandb_project,
                group=config_job.group,
                name=config_job.name,
                config=config_resolved,
                dir=config_job.path_local,
                mode="offline",
            )
        else:
            raise

    if wandb.run:
        wandb.run.config.update({f"JOB_INFO/{k}": v for k, v in JOB_INFO.items()}, allow_val_change=True)
        # Reproducibility: record the resolved layout / packing env flags (e.g. COSMOS_PACK_TRUE_PACKING,
        # COSMOS_PACK_FLAT_BUDGET, COSMOS_PACK_SEED) in the run config so every run's packing knobs are
        # queryable in W&B. Prefix-scanned rather than hardcoded, so new flags are captured automatically;
        # a no-op for runs/projects that do not set any of them.
        pack_env = {
            f"packing_env/{k}": v for k, v in sorted(os.environ.items()) if k.startswith(("COSMOS_PACK", "COSMOS_VLM"))
        }
        if pack_env:
            wandb.run.config.update(pack_env, allow_val_change=True)


def _read_wandb_id(config_job: JobConfig, config_checkpoint: CheckpointConfig) -> str | None:
    """Read the W&B job ID. If it doesn't exist, return None.

    Reads from the same location as ``_write_wandb_id`` (save object store / local),
    so resume works when load and save buckets differ.

    Args:
        config_wandb (JobConfig): The config object for the W&B logger.
        config_checkpoint (CheckpointConfig): The config object for the checkpointer.

    Returns:
        wandb_id (str | None): W&B job ID.
    """
    wandb_id = None
    if config_checkpoint.save_to_object_store.enabled:
        object_store_loader = object_store.ObjectStore(config_checkpoint.save_to_object_store)
        wandb_id_path = f"{config_job.path}/wandb_id.txt"
        if object_store_loader.object_exists(key=wandb_id_path):
            wandb_id = object_store_loader.load_object(key=wandb_id_path, type="text").strip()
    else:
        wandb_id_path = f"{config_job.path_local}/wandb_id.txt"
        if os.path.isfile(wandb_id_path):
            wandb_id = open(wandb_id_path).read().strip()
    return wandb_id


def _write_wandb_id(config_job: JobConfig, config_checkpoint: CheckpointConfig, wandb_id: str) -> None:
    """Write the generated W&B job ID.

    Args:
        config_wandb (JobConfig): The config object for the W&B logger.
        config_checkpoint (CheckpointConfig): The config object for the checkpointer.
        wandb_id (str): The W&B job ID.
    """
    content = f"{wandb_id}\n"
    if config_checkpoint.save_to_object_store.enabled:
        object_store_saver = object_store.ObjectStore(config_checkpoint.save_to_object_store)
        wandb_id_path = f"{config_job.path}/wandb_id.txt"
        object_store_saver.save_object(content, key=wandb_id_path, type="text")
    else:
        wandb_id_path = f"{config_job.path_local}/wandb_id.txt"
        with open(wandb_id_path, "w") as file:
            file.write(content)

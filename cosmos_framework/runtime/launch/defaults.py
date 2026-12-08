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

"""Team-wide defaults shared by launchers and runtime integrations.

Set environment variables before starting a launcher to override the defaults:

- ``WANDB_ENTITY`` overrides ``DEFAULT_WANDB_ENTITY``.
- ``WANDB_PROJECT`` overrides the W&B-only project selected by
  ``get_wandb_project()``.
- ``I4_DOCKER_IMAGE`` overrides ``DEFAULT_DOCKER_SQSH_IMAGE`` and
  ``DEV_DOCKER_SQSH_IMAGE``.
- ``I4_SHARED_HF_CACHE`` overrides ``DEFAULT_SHARED_HF_CACHE``.
- ``PYTORCH_CUDA_ALLOC_CONF`` overrides ``DEFAULT_PYTORCH_CUDA_ALLOC_CONF``.

``get_common_training_env()`` also honors ``TORCH_NCCL_ENABLE_MONITORING``,
``TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC``, and, when requested,
``TORCH_NCCL_AVOID_RECORD_STREAMS``. Unset or empty variables use the team
defaults. For example::

    I4_DOCKER_IMAGE=/path/to/custom.sqsh WANDB_ENTITY=my-team python launch.py
"""

import os
import shlex

DEFAULT_WANDB_ENTITY = ""
APPROVED_WANDB_PROJECTS: tuple[str, ...] = (
    "cosmos3_generator",
    "cosmos3_reasoner",
    "cosmos3_transformer",
    "cosmos3_tokenizer",
    "cosmos3_action",
    "cosmos3_interactive",
)
WANDB_NAMING_CONVENTION_DOC = ".agents/skills/wandb/SKILL.md"
DEFAULT_SHARED_HF_CACHE = os.path.expanduser("~/.cache/huggingface")
DEFAULT_PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"


def get_wandb_entity() -> str:
    """Return the explicitly configured W&B entity or the team default."""
    return os.environ.get("WANDB_ENTITY") or DEFAULT_WANDB_ENTITY or None


def validate_wandb_project(project: str) -> str:
    """Return an approved Cosmos Lab W&B project or raise an actionable error."""
    if project not in APPROVED_WANDB_PROJECTS:
        approved_projects = ", ".join(APPROVED_WANDB_PROJECTS)
        raise ValueError(
            f"Invalid W&B project {project!r}. Approved projects: {approved_projects}. "
            f"See {WANDB_NAMING_CONVENTION_DOC} for the Cosmos Lab W&B naming convention."
        )
    return project


def get_wandb_project(config_project: str) -> str:
    """Return the W&B project without changing the job's output namespace.

    ``WANDB_PROJECT`` takes precedence over the default mapping. Otherwise, the
    legacy storage projects map to their new W&B projects and all other runtime
    projects retain their existing W&B destination. Launchers must validate new
    project selections before distributed training starts.
    """
    project = os.environ.get("WANDB_PROJECT")
    if not project:
        project = {
            "cosmos3_vfm": "cosmos3_generator",
            "cosmos_reason2": "cosmos3_reasoner",
            "cosmos_transformer": "cosmos3_transformer",
        }.get(config_project, config_project)
    return project




def get_shared_hf_cache() -> str:
    """Return the shared HuggingFace cache root, honoring an explicit override."""
    return os.environ.get("I4_SHARED_HF_CACHE") or DEFAULT_SHARED_HF_CACHE


def get_common_training_env(
    *,
    include_wandb_entity: bool = True,
    avoid_record_streams: bool = False,
    expandable_segments: bool = False,
) -> dict[str, str]:
    """Return common, environment-overridable settings for training jobs."""
    env_vars = {
        "TORCH_NCCL_ENABLE_MONITORING": os.environ.get("TORCH_NCCL_ENABLE_MONITORING") or "0",
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": os.environ.get("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC") or "1800",
    }
    if include_wandb_entity:
        env_vars["WANDB_ENTITY"] = get_wandb_entity()
        if wandb_project := os.environ.get("WANDB_PROJECT"):
            env_vars["WANDB_PROJECT"] = validate_wandb_project(wandb_project)
    if avoid_record_streams:
        env_vars["TORCH_NCCL_AVOID_RECORD_STREAMS"] = os.environ.get("TORCH_NCCL_AVOID_RECORD_STREAMS") or "1"
    if expandable_segments:
        allocator_config = os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or DEFAULT_PYTORCH_CUDA_ALLOC_CONF
        env_vars["PYTORCH_CUDA_ALLOC_CONF"] = allocator_config
    return env_vars


def format_shell_exports(env_vars: dict[str, str]) -> str:
    """Format environment values as shell-safe ``export`` statements."""
    return " ".join(f"export {name}={shlex.quote(value)};" for name, value in env_vars.items())

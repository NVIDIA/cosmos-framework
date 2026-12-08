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

"""Tokenizer-specific launch and W&B routing defaults."""

import os

from cosmos_framework.runtime.launch.defaults import get_common_training_env

DEFAULT_TOKENIZER_WANDB_ENTITY: str = "cosmos-lab"
TOKENIZER_RESUME_WANDB_WITHOUT_CHECKPOINT_ENV: str = "TOKENIZER_RESUME_WANDB_WITHOUT_CHECKPOINT"


def get_tokenizer_wandb_entity() -> str:
    """Return the tokenizer W&B entity without relying on shared runtime defaults."""
    return os.environ.get("TOKENIZER_WANDB_ENTITY") or os.environ.get("WANDB_ENTITY") or DEFAULT_TOKENIZER_WANDB_ENTITY


def get_tokenizer_wandb_project(config_project: str) -> str:
    """Return the runtime W&B project while preserving legacy destinations."""
    project = os.environ.get("TOKENIZER_WANDB_PROJECT") or os.environ.get("WANDB_PROJECT")
    if not project:
        project = {
            "uniae": "cosmos3_tokenizer",
            "cosmos3_vfm": "cosmos3_generator",
        }.get(config_project, config_project)
    return project


def get_tokenizer_training_env(
    *,
    avoid_record_streams: bool = False,
    expandable_segments: bool = False,
) -> dict[str, str]:
    """Return shared training settings with new tokenizer runs pinned to Cosmos Lab."""
    env_vars = get_common_training_env(
        include_wandb_entity=False,
        avoid_record_streams=avoid_record_streams,
        expandable_segments=expandable_segments,
    )
    env_vars["WANDB_ENTITY"] = DEFAULT_TOKENIZER_WANDB_ENTITY
    env_vars["WANDB_PROJECT"] = "cosmos3_tokenizer"
    # Login-shell profiles and framework callbacks may rewrite the generic W&B
    # variables after Slurm starts. Keep tokenizer-owned copies as the runtime
    # source of truth for native logging and fallback sync.
    env_vars["TOKENIZER_WANDB_ENTITY"] = DEFAULT_TOKENIZER_WANDB_ENTITY
    env_vars["TOKENIZER_WANDB_PROJECT"] = "cosmos3_tokenizer"
    return env_vars

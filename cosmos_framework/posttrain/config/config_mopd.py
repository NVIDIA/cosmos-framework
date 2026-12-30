# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Root config for the MOPD entrypoint: GRPO's root with ``rl: MOPDConfig`` and an experience source.

The teachers live under ``rl.distillation`` for the reason OPD keeps its teacher under ``rl``: they
exist only because the algorithm asks for them. ``experience`` is top-level because it selects the
launch path of the one entry (``entrypoints/mopd.py``), not an algorithm knob.
"""

from __future__ import annotations

import attrs

from cosmos_framework.posttrain.config.config import build_root
from cosmos_framework.posttrain.config.config_grpo import PosttrainGRPOConfig
from cosmos_framework.posttrain.config.model import NativePolicyBuildSpec
from cosmos_framework.posttrain.config.mopd import ExperienceConfig, MOPDConfig


@attrs.define(slots=False)
class PosttrainMOPDConfig(PosttrainGRPOConfig):
    algorithm: str = "mopd"
    model_backend: str = "hf"
    model: NativePolicyBuildSpec | None = attrs.field(default=None, kw_only=True)
    rl: MOPDConfig = attrs.field(factory=MOPDConfig)
    experience: ExperienceConfig = attrs.field(factory=ExperienceConfig)


def make_config(*, register_experiment_configs: bool = True) -> PosttrainMOPDConfig:
    """Build the root, optionally omitting experiment catalogs for a concrete recipe."""
    return build_root(PosttrainMOPDConfig, "posttrain_mopd", register_experiment_configs=register_experiment_configs)

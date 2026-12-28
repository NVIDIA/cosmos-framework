# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Root config for the GRPO entrypoint: `PosttrainConfig` with `rl: GRPOConfig`.

The default `--config` for `entrypoints/grpo.py`. Registration + job/trainer defaults come from
`config.build_root`; this module pins the typed `rl` section and keeps the generic native backend as the
default. HF recipes must select ``model_backend="hf"`` explicitly.
"""

from __future__ import annotations

import attrs

from cosmos_framework.posttrain.config.config import PosttrainConfig, build_root
from cosmos_framework.posttrain.config.model import DataPackerConfig
from cosmos_framework.posttrain.config.rl import GridConfig, GRPOConfig, GRPORolloutConfig


@attrs.define(slots=False)
class PosttrainGRPOConfig(PosttrainConfig):
    algorithm: str = "grpo"
    # Opt in only for synchronous, colocated single-replica training.
    inprocess_rollout: bool = False
    model_backend: str = "native"
    grid: GridConfig = attrs.field(factory=lambda: GridConfig(backend="ray"))
    # The arithmetic quick-start deliberately demonstrates the minimal policy-gradient objective.
    # GRPOConfig itself defaults to the production clipped surrogate.
    rl: GRPOConfig = attrs.field(
        factory=lambda: GRPOConfig(
            grpo_surrogate="legacy_pg",
            weight_sync_overlap=True,
            manual_gc_every=5,
            manual_gc_warm_up=10,
            manual_gc_generation=1,
        )
    )
    # The i4/HF policy owns the trainer weights. Rollout settings configure its vLLM service and
    # sampling independently of the RL objective. Placement selects the transport to each receiver.
    rollout: GRPORolloutConfig = attrs.field(factory=GRPORolloutConfig)
    data_packer: DataPackerConfig = attrs.field(factory=DataPackerConfig)


def make_config(*, register_experiment_configs: bool = True) -> PosttrainGRPOConfig:
    """Build the GRPO root, optionally omitting experiment catalogs for a concrete recipe."""
    return build_root(
        PosttrainGRPOConfig,
        "posttrain_grpo",
        register_experiment_configs=register_experiment_configs,
    )

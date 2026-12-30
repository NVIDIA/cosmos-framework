# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Root config for the colocated Cosmos3 online Signed-RF entrypoint."""

from __future__ import annotations

import attrs

from cosmos_framework.posttrain.config.config import PosttrainConfig, build_root
from cosmos_framework.posttrain.config.signed_rf import SignedRFConfig


@attrs.define(slots=False)
class PosttrainSignedRFConfig(PosttrainConfig):
    algorithm: str = "signed_rf"
    rl: SignedRFConfig = attrs.field(factory=SignedRFConfig)


def make_config(*, register_experiment_configs: bool = True) -> PosttrainSignedRFConfig:
    """Build the root, optionally omitting experiment catalogs for a concrete recipe."""
    return build_root(
        PosttrainSignedRFConfig, "posttrain_signed_rf", register_experiment_configs=register_experiment_configs
    )

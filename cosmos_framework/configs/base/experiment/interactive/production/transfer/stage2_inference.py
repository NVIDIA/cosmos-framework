# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Scoped config entry point for direct-resize Stage 2 Transfer TF-dCM inference.

The normal Cosmos3 inference CLI loads the selected Stage 2 checkpoint's EMA
weights and skips constructing the frozen training teacher in inference mode.
Keep the trained causal replay policy and fixed-step sampler unchanged.
"""

from cosmos_framework.configs.base.config import Config
from cosmos_framework.configs.base.experiment.interactive.config import (
    make_config as make_interactive_config,
)


def make_config() -> Config:
    """Register the Stage 2 recipe for the native checkpoint loader."""
    return make_interactive_config(
        experiment_module="cosmos_framework.configs.base.experiment.interactive.production.transfer.stage2_tfdcm"
    )

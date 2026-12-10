# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Scoped config entry point for direct-resize Stage 1 Transfer inference.

The normal Cosmos3 inference CLI loads the saved TF checkpoint's EMA weights.
This entry point registers its causal training recipe without importing unrelated
experiment families or replacing the model with a bidirectional configuration.
"""

from cosmos_framework.configs.base.config import Config
from cosmos_framework.configs.base.experiment.interactive.config import (
    make_config as make_interactive_config,
)


def make_config() -> Config:
    """Construct the unchanged Stage 1 recipe for the native checkpoint loader."""
    return make_interactive_config(
        experiment_module="cosmos_framework.configs.base.experiment.interactive.production.transfer.stage1_tf"
    )

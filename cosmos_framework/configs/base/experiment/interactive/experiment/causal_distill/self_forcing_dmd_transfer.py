# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Historical registration using shared unregistered simulation builders."""

import importlib

from hydra.core.config_store import ConfigStore

import cosmos_framework.configs.base.experiment.interactive.shared.transfer_self_forcing as _builders

# Historical internal experiments; the public stage 3 composes on shared/transfer_stage3_profiles.

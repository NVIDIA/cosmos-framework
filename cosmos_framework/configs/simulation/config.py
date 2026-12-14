# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public configuration entry point for simulation training recipes."""

from cosmos_framework.configs.base.experiment.interactive.config import make_config

__all__ = ["make_config"]

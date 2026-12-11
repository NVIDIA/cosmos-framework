# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Compatibility entry point for existing YAML training commands."""

from cosmos_framework.runtime.launch.script_init import init_cli_console
from cosmos_framework.scripts.training.train_yaml import Args, ConfigFilePath, main, train

__all__ = ["Args", "ConfigFilePath", "main", "train"]

if __name__ == "__main__":
    init_cli_console()
    main()

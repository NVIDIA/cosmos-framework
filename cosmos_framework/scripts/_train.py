# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Compatibility entry point for existing YAML training commands."""

import runpy

if __name__ == "__main__":
    runpy.run_module("cosmos_framework.scripts.training.train_yaml", run_name="__main__", alter_sys=True)
else:
    from cosmos_framework.scripts.training.train_yaml import Args, ConfigFilePath, main, train

    __all__ = ["Args", "ConfigFilePath", "main", "train"]

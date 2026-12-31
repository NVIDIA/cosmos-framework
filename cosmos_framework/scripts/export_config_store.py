# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Export all nodes from the config store to yaml files."""

import runpy

if __name__ == "__main__":
    runpy.run_module("cosmos_framework.tools.export.export_config_store", run_name="__main__", alter_sys=True)
else:
    from cosmos_framework.tools.export.export_config_store import Args, export_config_store, main

    __all__ = ["Args", "export_config_store", "main"]

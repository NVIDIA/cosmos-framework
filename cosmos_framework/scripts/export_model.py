# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public entry point kept at its documented name: forwards to tools.export.export_model.

The public repository documents python -m cosmos_framework.scripts.export_model; the implementation lives in
cosmos_framework.tools.export.
"""

import runpy

if __name__ == "__main__":
    runpy.run_module("cosmos_framework.tools.export.export_model", run_name="__main__", alter_sys=True)
else:
    from cosmos_framework.tools.export.export_model import main

    __all__ = ["main"]

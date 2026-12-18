# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public entry point kept at its documented name: forwards to tools.export.convert_model_to_dcp.

The public repository documents python -m cosmos_framework.scripts.convert_model_to_dcp; the implementation lives in
cosmos_framework.tools.export.
"""

import runpy

if __name__ == "__main__":
    runpy.run_module("cosmos_framework.tools.export.convert_model_to_dcp", run_name="__main__", alter_sys=True)
else:
    from cosmos_framework.tools.export.convert_model_to_dcp import main

    __all__ = ["main"]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public entry point kept at its documented name: forwards to inference.services.upsample_prompts.

The public repository documents python -m cosmos_framework.scripts.upsample_prompts; the implementation lives in
cosmos_framework.inference.services.upsample_prompts.
"""

import runpy

if __name__ == "__main__":
    runpy.run_module(
        "cosmos_framework.inference.services.upsample_prompts", run_name="__main__", alter_sys=True
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public entry point kept at its documented name: forwards to tools.multiview_auto.multiview_collage.

The public repository documents python -m cosmos_framework.scripts.multiview_collage; the implementation lives in
cosmos_framework.tools.multiview_auto.multiview_collage.
"""

import runpy

if __name__ == "__main__":
    runpy.run_module(
        "cosmos_framework.tools.multiview_auto.multiview_collage", run_name="__main__", alter_sys=True
    )

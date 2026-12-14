# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public entry point kept at its documented name: forwards to tools.data.sft.caption_from_video.

The public repository documents python -m cosmos_framework.scripts.caption_from_video; the implementation lives in
cosmos_framework.tools.data.sft.caption_from_video.
"""

import runpy

if __name__ == "__main__":
    runpy.run_module(
        "cosmos_framework.tools.data.sft.caption_from_video", run_name="__main__", alter_sys=True
    )

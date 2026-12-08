# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public entry point kept at its documented name: forwards to tools.data.sft.captions_to_sft_jsonl.

The public repository documents python -m cosmos_framework.scripts.captions_to_sft_jsonl; the implementation lives in
cosmos_framework.tools.data.sft.captions_to_sft_jsonl.
"""

import runpy

if __name__ == "__main__":
    runpy.run_module(
        "cosmos_framework.tools.data.sft.captions_to_sft_jsonl", run_name="__main__", alter_sys=True
    )

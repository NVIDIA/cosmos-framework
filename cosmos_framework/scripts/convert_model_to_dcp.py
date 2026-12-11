# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public entry point kept at its documented name: forwards to tools.export.convert_model_to_dcp.

The public repository documents python -m cosmos_framework.scripts.convert_model_to_dcp; the implementation lives in
cosmos_framework.tools.export.
"""

from cosmos_framework.runtime.launch.script_init import init_cli_console
from cosmos_framework.tools.export.convert_model_to_dcp import main

if __name__ == "__main__":
    init_cli_console()
    main()

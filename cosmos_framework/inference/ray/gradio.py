# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Compatibility entry point for the published CLI."""

if __name__ == "__main__":
    from cosmos_framework.inference.services.gradio_ui import main

    main()

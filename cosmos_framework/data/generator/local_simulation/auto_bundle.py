# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Compatibility entry point for the published CLI."""

if __name__ == "__main__":
    from cosmos_framework.datasets.generator.local_simulation.auto_bundle import main

    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Compatibility entry point for the published CLI."""


def router_app_builder(router_args_dict: dict):
    """Build the deployment referenced by historical Ray Serve YAML files."""
    from cosmos_framework.inference.services.ray_serve import router_app_builder as build

    return build(router_args_dict)


if __name__ == "__main__":
    from cosmos_framework.inference.services.ray_serve import main

    main()

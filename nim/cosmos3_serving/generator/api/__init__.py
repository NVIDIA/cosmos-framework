# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""The Generator HTTP API process: validates requests and forwards them to the runtime.

Run by ``GeneratorCommand``: python -m cosmos3_serving.generator.api
"""

from .app import TritonBackend, create_app, install_routes, readiness

__all__ = ["TritonBackend", "create_app", "install_routes", "readiness"]

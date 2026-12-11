# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


def __getattr__(name: str):
    if name == "log":
        # Public callers import the logger here. Load it only when requested because it configures stdout.
        from cosmos_framework.runtime.logging import log

        return log
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

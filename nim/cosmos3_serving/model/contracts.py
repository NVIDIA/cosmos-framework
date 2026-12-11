# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Reasoner engine contracts."""

from typing import Any


def reasoner_compilation_config(
    precision: str,
    compilation_config: dict[str, Any] | None,
) -> dict[str, Any]:
    config = dict(compilation_config or {})
    custom_ops = config.get("custom_ops")
    if custom_ops is None:
        custom_ops = []
    if not isinstance(custom_ops, list):
        raise ValueError("COSMOS3_ACCELERATION__COMPILATION_CONFIG.custom_ops must be a list")
    custom_ops = list(custom_ops)
    required_ops = ["rotary_embedding"]
    if precision == "nvfp4":
        required_ops.append("silu_and_mul")
    for op in required_ops:
        enabled = f"+{op}"
        disabled = f"-{op}"
        if (
            enabled not in custom_ops
            and disabled not in custom_ops
            and "all" not in custom_ops
        ):
            custom_ops.append(enabled)
    config["custom_ops"] = custom_ops
    return config

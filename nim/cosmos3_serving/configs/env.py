# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import os

from pydantic import TypeAdapter


def read_env(name: str, value_type=str, default=None):
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        return TypeAdapter(value_type).validate_python(value.strip())
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error

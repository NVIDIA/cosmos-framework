# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strict validators shared by tokenizer dataloader resume paths."""

from __future__ import annotations

from typing import Any


def require_nonnegative_int(value: Any, *, field_name: str, context: str) -> int:
    """Return one canonical nonnegative integer without lossy coercion."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeError(f"Invalid nonnegative integer {field_name} for {context}: {value!r}.")
    return value


def require_nonempty_string(value: Any, *, field_name: str, context: str) -> str:
    """Return one non-empty string without type coercion."""
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"Invalid non-empty string {field_name} for {context}: {value!r}.")
    return value


def require_topology_fingerprint(value: Any, *, context: str, required: bool) -> str:
    """Validate one optional lowercase SHA-256 topology fingerprint."""
    if not isinstance(value, str):
        raise RuntimeError(f"Invalid topology fingerprint for {context}: {value!r}.")
    if not value:
        if required:
            raise RuntimeError(f"Positive exact resume state for {context} is missing its topology fingerprint.")
        return value
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise RuntimeError(f"Invalid topology fingerprint for {context}: {value!r}.")
    return value


__all__ = [
    "require_nonempty_string",
    "require_nonnegative_int",
    "require_topology_fingerprint",
]

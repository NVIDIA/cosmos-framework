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

"""Restricted pickle decoding for legacy tokenizer dataset payloads."""

from __future__ import annotations

import io
import pickle
from collections import OrderedDict
from typing import Any

from PIL import Image


class _RestrictedPILImage(Image.Image):
    """Rebuild a legacy PIL image only after validating its serialized state."""

    def __setstate__(self, state: Any) -> None:
        if not isinstance(state, list) or len(state) != 5:
            raise pickle.UnpicklingError("Invalid PIL image state in restricted pickle.")
        info, mode, size, palette, data = state[:5]
        _validate_passive_value(info, set())
        if not isinstance(mode, str):
            raise pickle.UnpicklingError("Invalid PIL image mode in restricted pickle.")
        if (
            not isinstance(size, tuple)
            or len(size) != 2
            or any(isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 0 for dimension in size)
        ):
            raise pickle.UnpicklingError("Invalid PIL image size in restricted pickle.")
        if palette is not None:
            _validate_passive_value(palette, set())
        if not isinstance(data, bytes):
            raise pickle.UnpicklingError("Invalid PIL image bytes in restricted pickle.")
        try:
            super().__setstate__(state)
        except (MemoryError, OSError, TypeError, ValueError) as error:
            raise pickle.UnpicklingError("Invalid PIL image state in restricted pickle.") from error


class _RestrictedMediaUnpickler(pickle.Unpickler):
    """Unpickle passive media containers without permitting arbitrary globals."""

    _ALLOWED_GLOBALS: dict[tuple[str, str], Any] = {
        ("builtins", "bytearray"): bytearray,
        ("collections", "OrderedDict"): OrderedDict,
        ("PIL.Image", "Image"): _RestrictedPILImage,
    }

    def find_class(self, module: str, name: str) -> Any:
        """Resolve the small set of inert globals supported by legacy media payloads."""
        allowed_global = self._ALLOWED_GLOBALS.get((module, name))
        if allowed_global is None:
            raise pickle.UnpicklingError(f"Unsafe pickle global is not allowed: {module}.{name}")
        return allowed_global


def _validate_passive_value(value: Any, seen_container_ids: set[int]) -> None:
    """Reject decoded values outside passive built-in scalar and container types."""
    if value is None or isinstance(value, (bool, int, float, str, bytes, bytearray, Image.Image)):
        return

    if not isinstance(value, (dict, list, tuple, set, frozenset)):
        raise pickle.UnpicklingError(f"Unsupported value type in restricted pickle: {type(value)!r}")

    value_id = id(value)
    if value_id in seen_container_ids:
        return
    seen_container_ids.add(value_id)

    if isinstance(value, dict):
        for key, item in value.items():
            _validate_passive_value(key, seen_container_ids)
            _validate_passive_value(item, seen_container_ids)
        return

    for item in value:
        _validate_passive_value(item, seen_container_ids)


def load_restricted_pickle(payload: bytes | bytearray | memoryview) -> Any:
    """Decode one legacy pickle containing only passive media data.

    Arbitrary class/function lookup is disabled. The decoded graph is then
    checked recursively so callers never receive active or unexpected object
    types, even when the pickle protocol can construct them without a global.
    """
    with io.BytesIO(bytes(payload)) as buffer:
        value = _RestrictedMediaUnpickler(buffer).load()
        if buffer.read(1):
            raise pickle.UnpicklingError("Restricted pickle contains trailing data.")
    _validate_passive_value(value, set())
    return value

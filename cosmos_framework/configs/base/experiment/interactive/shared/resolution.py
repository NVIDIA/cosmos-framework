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

"""Shared resolution-keyed constants for interactive configs."""

from collections.abc import Iterable, Mapping
from typing import TypeVar

MAX_480P_RESOLUTIONS: tuple[str, ...] = ("256", "480")
RECTIFIED_FLOW_SHIFT: dict[str, int] = {"256": 3, "480": 5, "720": 10}
TOKENIZER_ENCODE_CHUNK_FRAMES: dict[str, int] = {"256": 68, "480": 24, "720": 8}

_T = TypeVar("_T")


def select_resolution_map(values: Mapping[str, _T], resolutions: Iterable[str]) -> dict[str, _T]:
    """Return a resolution-keyed subset while preserving the requested order."""
    return {resolution: values[resolution] for resolution in resolutions}

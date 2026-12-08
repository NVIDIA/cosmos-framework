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

"""LiDAR range-map tokenizer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import LidarTokenizerV1Interface
__all__ = [
    "LidarTokenizerV1Interface",  # noqa: F822 - lazily exported by __getattr__ below
]


def __getattr__(name: str) -> Any:
    if name == "LidarTokenizerV1Interface":
        from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import (
            LidarTokenizerV1Interface,
        )

        return LidarTokenizerV1Interface
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

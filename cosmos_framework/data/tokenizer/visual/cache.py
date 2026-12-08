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

"""Shared cache path handling for tokenizer datasets."""

from __future__ import annotations

import os


def resolve_tokenizer_cache_dir(subdirectory: str, default: str) -> str:
    """Resolve a dataset cache beneath TOKENIZER_CACHE_DIR when configured."""
    cache_root = os.environ.get("TOKENIZER_CACHE_DIR")
    if cache_root:
        return os.path.join(cache_root, subdirectory)
    return default


__all__ = ["resolve_tokenizer_cache_dir"]

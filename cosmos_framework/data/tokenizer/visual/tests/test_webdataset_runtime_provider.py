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

"""Regression tests for tokenizer-local WebDataset runtime wrappers."""

from __future__ import annotations

import pytest

from cosmos_framework.data.tokenizer.visual.dataset_provider import _resolve_shuffle_seed_offset
from cosmos_framework.data.tokenizer.visual.tests.test_webdataset_runtime import (  # the legacy module's autouse fixtures
    restore_env,  # noqa: F401
    restore_parsed_wdinfo_cache,  # noqa: F401
)

pytestmark = [pytest.mark.L1]


def test_shuffle_seed_key_resolves_to_stable_offset() -> None:
    """Semantic shuffle seed keys should resolve deterministically without magic config numbers."""
    first = _resolve_shuffle_seed_offset(0, "video_rec_480_p16")
    repeated = _resolve_shuffle_seed_offset(0, "video_rec_480_p16")
    decorrelated = _resolve_shuffle_seed_offset(0, "video_rec_720_p16")

    assert repeated == first
    assert decorrelated != first
    assert first > 0
    assert _resolve_shuffle_seed_offset(211, None) == 211
    with pytest.raises(ValueError, match="non-empty"):
        _resolve_shuffle_seed_offset(0, "")
    with pytest.raises(ValueError, match="must match"):
        _resolve_shuffle_seed_offset(0, "Video_Rec_480_P16")
    with pytest.raises(ValueError, match="either shuffle_seed_key or shuffle_seed_offset"):
        _resolve_shuffle_seed_offset(211, "video_rec_480_p16")

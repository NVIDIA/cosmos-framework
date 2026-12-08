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

"""The runtime high-resolution route and packed-token checks the inferencer runs against the loaded pipeline.

Ported from the legacy ``inference_test.py`` explicit-route preflight cases (a51298a600c), which reached these helpers
through ``_iter_packed_batches``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.inference.preprocessing.high_resolution_runtime import (
    validate_high_resolution_runtime,
    validate_high_resolution_tokenizer_route,
)
from cosmos_framework.runtime.manifests.wan2pt2 import Wan2pt2VAEInterface

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _VisionTokenizer(Wan2pt2VAEInterface):
    """Wan2.2 VAE geometry without weights; the checks read only its routes."""

    spatial_compression_factor: int = 16
    temporal_compression_factor: int = 4

    def __init__(self, encode_chunk_frames: dict[str, int]) -> None:
        self.encode_chunk_frames = encode_chunk_frames


def _model(*, tokenizer: Any = None, max_num_tokens: int = 13_312) -> SimpleNamespace:
    return SimpleNamespace(
        tokenizer_vision_gen=_VisionTokenizer({"1080": 8}) if tokenizer is None else tokenizer,
        llm_special_tokens={"eos_token_id": 0, "start_of_generation": 1},
        _derive_include_end_of_generation_token=lambda: False,
        config=SimpleNamespace(max_num_tokens_after_packing=max_num_tokens),
    )


def test_tokenizer_route_returns_the_loaded_wan_tokenizer() -> None:
    model = _model()

    assert validate_high_resolution_tokenizer_route(model, tokenizer_resolution="1080") is model.tokenizer_vision_gen


@pytest.mark.parametrize(
    ("tokenizer", "message"),
    [
        (SimpleNamespace(encode_chunk_frames={"1080": 8}), "requires the Wan2.2 vision tokenizer"),
        (_VisionTokenizer({"480": 24}), "route '1080' is not available at runtime"),
    ],
)
def test_tokenizer_route_rejects_a_non_wan_tokenizer_or_a_missing_route(tokenizer: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_high_resolution_tokenizer_route(_model(tokenizer=tokenizer), tokenizer_resolution="1080")


@pytest.mark.parametrize("max_num_tokens", [10_202, -1])
def test_runtime_check_accepts_an_exact_or_unlimited_packed_token_limit(max_num_tokens: int) -> None:
    # 1920x1088x17 under a 16x16 VAE and 2x2 patches is 10200 vision tokens; the empty caption adds EOS and BOV.
    assert (
        validate_high_resolution_runtime(
            _model(max_num_tokens=max_num_tokens), tokenizer_resolution="1080", num_vision_tokens=10_200
        )
        == 10_202
    )


def test_runtime_check_rejects_a_packed_token_overflow() -> None:
    with pytest.raises(ValueError, match="requires at least 10202 packed tokens"):
        validate_high_resolution_runtime(
            _model(max_num_tokens=10_201), tokenizer_resolution="1080", num_vision_tokens=10_200
        )

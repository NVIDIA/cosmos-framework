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

"""Tests for tokenizer-local VLMEvalKit online integration."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.CPU, pytest.mark.L1]


def test_tokenizer_online_vlmeval_benchmarks_declare_percent_score_contract() -> None:
    """The production online suite should fail closed when its required percent score is impossible."""
    from cosmos_framework.configs.base.experiment.tokenizer.visual.base.online_eval import (
        VLMEVAL_ONLINE_GENERAL_BENCHMARKS,
        VLMEVAL_ONLINE_TRACKING_IMAGE_BENCHMARKS,
    )

    assert VLMEVAL_ONLINE_GENERAL_BENCHMARKS
    for benchmark in VLMEVAL_ONLINE_GENERAL_BENCHMARKS + VLMEVAL_ONLINE_TRACKING_IMAGE_BENCHMARKS:
        assert benchmark["require_overall_score"] is True
        assert tuple(benchmark["overall_score_range"]) == (0.0, 100.0)


def test_vlmeval_subset_sampling_does_not_inject_score_contract() -> None:
    """Subset sampling must not force percent bounds onto captioning-style benchmarks."""
    from cosmos_framework.configs.base.experiment.tokenizer.visual.base.online_eval import (
        _with_vlmeval_subset_sampling,
    )

    benchmarks = _with_vlmeval_subset_sampling([{"name": "CaptionBench"}])

    assert benchmarks == [
        {
            "name": "CaptionBench",
            "sample_strategy": "random",
            "sample_seed": 0,
        }
    ]

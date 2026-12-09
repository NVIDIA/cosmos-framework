# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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

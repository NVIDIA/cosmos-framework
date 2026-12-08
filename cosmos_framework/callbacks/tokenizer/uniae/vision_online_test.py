# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Bounded online vision-canary configuration and aggregation regressions."""

from __future__ import annotations

import pytest

from cosmos_framework.callbacks.tokenizer.uniae.validation import ValidationMetricsCallback

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_online_canary_schedule_skips_startup_and_runs_every_ten_thousand() -> None:
    callback = ValidationMetricsCallback(
        validation_vision_online_enabled=True,
        validation_vision_online_run_at_start=False,
        validation_vision_online_interval=10_000,
    )

    callback._validation_is_startup = True
    assert callback._should_run_vision_online_probe(0) is False
    callback._validation_is_startup = False
    assert callback._should_run_vision_online_probe(2_000) is False
    assert callback._should_run_vision_online_probe(10_000) is True
    assert callback._should_run_vision_online_probe(20_000) is True

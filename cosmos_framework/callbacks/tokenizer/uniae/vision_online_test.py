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

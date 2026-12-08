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

"""Tests for the per-shape cost table's row order.

Run with::

    PYTHONPATH=. pytest -v projects/cosmos3/cosmos3/cost_model/report_test.py
"""

from __future__ import annotations  # noqa: I001

import pytest
from cosmos_framework.data.generator.cost_model.estimator import estimate
from cosmos_framework.data.generator.cost_model.estimator_test import (
    calibration_from,
    full_sweep,
    video_spec,
)
from cosmos_framework.tools.cost_model.report import format_table


class TestTableOrder:
    @pytest.mark.L0
    @pytest.mark.CPU
    def test_rows_are_grouped_by_resolution_then_ascending_frames(self) -> None:
        """Cost order (cheapest first) is not the same order, so the two must not be conflated."""
        calibration = calibration_from(full_sweep())
        shapes = [
            video_spec(297, resolution="256"),
            video_spec(5, resolution="720"),
            video_spec(121, resolution="256"),
            video_spec(5, resolution="256"),
            video_spec(297, resolution="480"),
        ]
        estimates = [estimate(spec, calibration) for spec in shapes]

        table = format_table(estimates)
        rows = [line for line in table.splitlines() if line.startswith("video_")]

        # Bucket names are "video_{resolution}_{frames}f", e.g. "video_256_5f".
        resolutions_and_frames = [
            (parts[1], int(parts[2].rstrip("f"))) for parts in (row.split()[0].split("_") for row in rows)
        ]
        assert resolutions_and_frames == [
            ("256", 5),
            ("256", 121),
            ("256", 297),
            ("480", 297),
            ("720", 5),
        ]

    @pytest.mark.L0
    @pytest.mark.CPU
    def test_within_one_shape_rows_are_ordered_by_ascending_caption_length(self) -> None:
        """Resolution and frames alone are not enough: a caption sweep repeats both."""
        calibration = calibration_from(full_sweep())
        shapes = [
            video_spec(17, text_tokens=2050),
            video_spec(17, text_tokens=66),
            video_spec(17, text_tokens=514),
        ]
        estimates = [estimate(spec, calibration) for spec in shapes]

        table = format_table(estimates)
        rows = [line for line in table.splitlines() if line.startswith("video_")]

        text_tokens = [int(row.split("@txt")[1].split()[0]) for row in rows]
        assert text_tokens == [66, 514, 2050]

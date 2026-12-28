# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import math

import pytest

from cosmos_framework.runtime.profiling import ofu_counters

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("arch_tag", "name", "max_pclk_mhz"), [(103, "GB300", 2070.0), (100, "GB200", 2062.0), (90, "H100", 1980.0)]
)
def test_hardware_target_follows_the_compute_capability(arch_tag: int, name: str, max_pclk_mhz: float) -> None:
    target = ofu_counters.hardware_target(arch_tag)
    assert (target.name, target.max_pclk_mhz) == (name, max_pclk_mhz)


def test_header_and_rows_parse_the_ofu_columns() -> None:
    columns = ofu_counters.parse_dmon_header("# gpu    pwr  gtemp  mmaact   pclk")
    assert columns == {"gpu": 0, "mmaact": 3, "pclk": 4}
    # The units line names none of the columns.
    assert ofu_counters.parse_dmon_header("# Idx      W      C       %    MHz") == {}
    ordered = tuple(columns[name] for name in ofu_counters.DMON_COLUMNS)
    assert ofu_counters.parse_dmon_row("    3    410     55   61.5   1980", ordered) == (3, 61.5, 1980.0)
    # GPM metrics not read yet, and a truncated line.
    assert ofu_counters.parse_dmon_row("    3    410     55      -   1980", ordered) is None
    assert ofu_counters.parse_dmon_row("    3    410", ordered) is None


@pytest.mark.parametrize(
    ("mmaact", "pclk", "plausible"),
    [
        (61.5, 1980.0, True),
        (0.0, 1.0, True),
        (100.0, 2062.0, True),
        (-172097.0, 1980.0, False),
        (100.5, 1980.0, False),
        (math.nan, 1980.0, False),
        (61.5, 0.0, False),
        (61.5, math.nan, False),
        (61.5, math.inf, False),
    ],
)
def test_only_plausible_rows_are_kept(mmaact: float, pclk: float, plausible: bool) -> None:
    assert ofu_counters.plausible_dmon_row(mmaact, pclk) is plausible


def test_ofu_scales_tensor_core_activity_by_the_clock_share() -> None:
    assert ofu_counters.ofu_percent(50.0, 1031.0, 2062.0) == pytest.approx(25.0)
    assert ofu_counters.dmon_command(5) == ["nvidia-smi", "dmon", "--gpm-metrics", "5", "-d", "5"]

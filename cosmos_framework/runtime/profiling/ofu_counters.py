# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Reading OFU (Operational FLOPs Utilization) from ``nvidia-smi dmon``.

The shared parts of the training ``OFUCallback`` (``callbacks/ofu.py``) and the cost-model
benchmark's hardware-counter sampler (``tools/cost_model/tensor_activity.py``): the dmon
command, header and row parsing, the plausibility check, the per-GPU clock targets and the
OFU formula::

    OFU = mmaact * (pclk / max_pclk)

where ``max_pclk`` is the max boost clock for the detected hardware (e.g. 1980 MHz for H100,
2062 MHz for GB200, 2070 MHz for GB300). The result is in the 0-100 range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class HardwareTarget:
    """Hardware-specific constants for OFU normalisation.

    Attributes:
        name: Human-readable name (used as W&B tag, e.g. "H100").
        max_pclk_mhz: Max boost SM clock in MHz used to normalise OFU.
    """

    name: str
    max_pclk_mhz: float


# Pre-defined hardware targets
H100 = HardwareTarget(name="H100", max_pclk_mhz=1980.0)
GB200 = HardwareTarget(name="GB200", max_pclk_mhz=2062.0)
# nvidia-smi --query-gpu=clocks.max.sm on GB300 nodes.
GB300 = HardwareTarget(name="GB300", max_pclk_mhz=2070.0)


def hardware_target(arch_tag: int) -> HardwareTarget:
    """The OFU target for a compute capability (SmXXX): sm_103 is GB300, sm_100 GB200, anything else H100."""
    return {103: GB300, 100: GB200}.get(arch_tag, H100)


# The dmon columns OFU reads: GPU index, Tensor Core activity (%) and SM clock (MHz).
DMON_COLUMNS: tuple[str, str, str] = ("gpu", "mmaact", "pclk")


def dmon_command(interval_sec: int) -> list[str]:
    """``nvidia-smi dmon`` reporting GPM metric group 5 (Tensor Core activity, ``mmaact``) every ``interval_sec``."""
    return ["nvidia-smi", "dmon", "--gpm-metrics", "5", "-d", str(interval_sec)]


def parse_dmon_header(line: str) -> dict[str, int]:
    """Index of each of ``DMON_COLUMNS`` found in a dmon ``#`` header line.

    dmon reprints its header every few seconds, so readers call this on every ``#`` line.
    The units line (``# Idx  W  C ...``) has none of the columns.
    """
    col_map = {name.lower(): idx for idx, name in enumerate(line.lstrip("#").strip().split())}
    return {name: col_map[name] for name in DMON_COLUMNS if name in col_map}


def parse_dmon_row(line: str, columns: tuple[int, int, int]) -> tuple[int, float, float] | None:
    """``(gpu, mmaact, pclk)`` of a dmon data line, or ``None`` when a field is missing or ``-`` (GPM unread)."""
    parts = line.split()
    gpu_col, mmaact_col, pclk_col = columns
    try:
        return int(parts[gpu_col]), float(parts[mmaact_col]), float(parts[pclk_col])
    except (ValueError, IndexError):
        return None


def plausible_dmon_row(mmaact: float, pclk: float) -> bool:
    """Whether ``mmaact`` is a percentage and ``pclk`` a finite positive clock. NaN fails both checks.

    Anything else is a corrupt GPM reading: one such row made a GB200 interval mean of about
    5200 rows log mmaact -172097.
    """
    return 0.0 <= mmaact <= 100.0 and 0.0 < pclk < math.inf


def ofu_percent(mmaact: float, pclk: float, max_pclk_mhz: float) -> float:
    """OFU of one reading in percent: Tensor Core activity scaled by the SM clock's share of its maximum."""
    return mmaact * (pclk / max_pclk_mhz)

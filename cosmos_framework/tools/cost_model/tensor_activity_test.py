# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for the benchmark's hardware-counter reader: dmon parsing, the timed window and the OFU arithmetic.

dmon itself needs a GPU; these feed its text output to the reader directly.

Run with::

    PYTHONPATH=. pytest -v cosmos_framework/tools/cost_model/tensor_activity_test.py
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import pytest

from cosmos_framework.tools.cost_model import tensor_activity
from cosmos_framework.tools.cost_model.tensor_activity import TensorActivitySampler

# The header ``nvidia-smi dmon --gpm-metrics 5`` prints (names, then units), reprinted periodically.
HEADER = [
    "# gpu    pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk  mmaact",
    "# Idx      W      C      C      %      %      %      %      %      %    MHz    MHz       %",
]
GB200_MAX_PCLK = 2062.0
PEAK = 2250.0


def _row(gpu: int, pclk: str, mmaact: str) -> str:
    return f"    {gpu}    800     60      -     90     40      0      0      0      0   3996   {pclk}  {mmaact}"


def _sampler(monkeypatch: pytest.MonkeyPatch, lines: list[str], *, window_age_sec: float) -> TensorActivitySampler:
    """A GB200 sampler whose window opened ``window_age_sec`` ago, fed ``lines`` as dmon output."""
    monkeypatch.setattr(tensor_activity, "get_arch_tag", lambda: 100)
    sampler = TensorActivitySampler(local_rank=0)
    sampler.begin_window()
    sampler._window_open_time = time.monotonic() - window_age_sec
    sampler._process = SimpleNamespace(stdout=iter(line + "\n" for line in lines))  # type: ignore[assignment]
    sampler._read()
    return sampler


@pytest.mark.L0
@pytest.mark.CPU
def test_reduce_is_the_ofu_callback_formula_averaged_per_gpu_then_over_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [
        *HEADER,
        _row(0, "2062", "40"),
        _row(0, "1031", "40"),
        _row(1, "2062", "10"),
        *HEADER,  # dmon reprints its header mid-stream
        _row(1, "2062", "30"),
    ]
    counters = _sampler(monkeypatch, lines, window_age_sec=10.0).reduce(PEAK)
    assert counters is not None
    gpu0 = (40 * 2062 / GB200_MAX_PCLK + 40 * 1031 / GB200_MAX_PCLK) / 2  # 30
    gpu1 = (10 + 30) / 2  # 20
    assert counters["ofu"] == pytest.approx((gpu0 + gpu1) / 2 / 100)
    assert counters["ofu_min"] == pytest.approx(gpu1 / 100)
    assert counters["ofu_max"] == pytest.approx(gpu0 / 100)
    assert counters["mmaact"] == pytest.approx(((40 + 40) / 2 + (10 + 30) / 2) / 2 / 100)
    assert counters["hardware_tflops_per_gpu"] == pytest.approx(counters["ofu"] * PEAK)
    assert counters["gpus"] == 2
    assert counters["rows"] == 4
    assert counters["hardware"] == "GB200"


@pytest.mark.L0
@pytest.mark.CPU
def test_unreadable_and_impossible_rows_are_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [
        _row(0, "2062", "50"),  # before any header: column positions unknown
        *HEADER,
        _row(0, "2062", "-"),  # GPM could not read this interval
        _row(0, "2062", "250"),  # impossible activity
        _row(0, "0", "50"),  # impossible clock
        _row(0, "nan", "50"),  # non-finite clocks would make OFU non-finite
        _row(0, "inf", "50"),
        _row(0, "2062", "50"),
    ]
    counters = _sampler(monkeypatch, lines, window_age_sec=10.0).reduce(PEAK)
    assert counters is not None
    assert counters["rows"] == 1
    assert counters["rejected_rows"] == 4
    assert counters["ofu"] == pytest.approx(0.5)
    assert math.isfinite(counters["hardware_tflops_per_gpu"])


@pytest.mark.L0
@pytest.mark.CPU
def test_unknown_peak_keeps_ofu_and_reports_no_hardware_tflops(monkeypatch: pytest.MonkeyPatch) -> None:
    counters = _sampler(monkeypatch, [*HEADER, _row(0, "2062", "50")], window_age_sec=10.0).reduce(None)
    assert counters is not None
    assert counters["ofu"] == pytest.approx(0.5)
    assert counters["hardware_tflops_per_gpu"] is None


@pytest.mark.L0
@pytest.mark.CPU
def test_first_interval_and_closed_window_rows_are_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    # The window opened just now, so a row arriving now still averages time from before it.
    fresh = _sampler(monkeypatch, [*HEADER, _row(0, "2062", "50")], window_age_sec=0.0)
    assert fresh.reduce(PEAK) is None

    closed = _sampler(monkeypatch, [], window_age_sec=10.0)
    closed.end_window()
    closed._process = SimpleNamespace(stdout=iter([*(h + "\n" for h in HEADER), _row(0, "2062", "50") + "\n"]))  # type: ignore[assignment]
    closed._read()
    assert closed.reduce(PEAK) is None


@pytest.mark.L0
@pytest.mark.CPU
def test_only_local_rank_zero_launches_dmon(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tensor_activity, "get_arch_tag", lambda: 100)
    launched: list[list[str]] = []
    monkeypatch.setattr(tensor_activity.subprocess, "Popen", lambda cmd, **_: launched.append(cmd))
    other = TensorActivitySampler(local_rank=1)
    other.start()
    assert launched == []
    assert other.reduce(PEAK) is None

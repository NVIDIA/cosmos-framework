# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""`utils/profile.py::GpuSpan`: a CUDA-event span that never blocks and reads None until it can answer."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.posttrain.utils import profile
from cosmos_framework.posttrain.utils.profile import GpuSpan, ProfileRecord


@pytest.mark.L0
@pytest.mark.CPU
def test_timing_only_record_skips_memory_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_memory_query() -> None:
        pytest.fail("timing-only records must not query GPU memory")

    monkeypatch.setattr(profile, "gpu_memory_used_mib", unexpected_memory_query)
    monkeypatch.setattr(profile, "torch_memory_mib", unexpected_memory_query)
    ticks = iter([10.0, 11.0, 12.0, 13.0, 14.0])
    record = ProfileRecord("copy", enabled=True, memory=False, clock=lambda: next(ticks))
    with record.phase("allocate"):
        pass
    record.checkpoint("submit")
    message = record.emit(moved_mib=8.0)
    assert message is not None
    assert "allocate_s=1.000000" in message
    assert "submit_s=3.000000" in message
    assert "total_s=4.000000" in message
    assert "moved_mib=8.000000" in message


@pytest.mark.L0
@pytest.mark.CPU
def test_disabled_record_never_reads_clock() -> None:
    def unexpected_clock() -> float:
        pytest.fail("disabled profiling must not read the clock")

    record = ProfileRecord("copy", enabled=False, memory=False, clock=unexpected_clock)
    with record.phase("allocate"):
        pass
    record.checkpoint("submit")
    assert record.emit() is None


@pytest.mark.L0
@pytest.mark.CPU
def test_gpu_span_reads_none_until_both_events_completed() -> None:
    span = GpuSpan()
    assert span.seconds() is None, "never entered: nothing to measure"
    with span:
        pass
    if not torch.cuda.is_available():
        assert span.seconds() is None, "no CUDA: no events, no number"
        return
    torch.cuda.synchronize()  # the caller's own sync point; the span itself never synchronizes
    elapsed = span.seconds()
    assert isinstance(elapsed, float) and elapsed >= 0.0

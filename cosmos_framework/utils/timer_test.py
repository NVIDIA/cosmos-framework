# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest

from cosmos_framework.utils.progress_bar import progress_bar
from cosmos_framework.utils.timer import Timer, in_timer_region

pytestmark = [pytest.mark.level(0), pytest.mark.gpus(0)]


def _cpu_timer() -> Timer:
    return Timer(tag="test", measure_cpu=True, measure_cuda=False, unit="s")


def test_context_manager_marks_timer_region() -> None:
    assert not in_timer_region()
    with _cpu_timer():
        assert in_timer_region()
    assert not in_timer_region()


def test_decorator_marks_timer_region() -> None:
    @_cpu_timer()
    def timed() -> bool:
        return in_timer_region()

    assert not in_timer_region()
    assert timed()
    assert not in_timer_region()


def test_decorator_disables_progress_bar() -> None:
    items = [1, 2, 3]

    @_cpu_timer()
    def timed():
        return progress_bar(items, desc="timed")

    # Inside a Timer region progress_bar() returns the iterable unwrapped.
    assert timed() is items


def test_decorator_clears_timer_region_on_error() -> None:
    @_cpu_timer()
    def failing() -> None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        failing()
    assert not in_timer_region()

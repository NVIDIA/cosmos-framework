# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for timing utilities."""

import pytest

from cosmos_framework.runtime.profiling.progress_bar import progress_bar
from cosmos_framework.runtime.profiling.timers import Timer, in_timer_region

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_timer_decorator_can_be_reused_after_wrapped_function_raises() -> None:
    """A wrapped exception must not leave the shared decorator timer busy."""

    @Timer(measure_cpu=True, measure_cuda=False)
    def fail() -> None:
        raise ValueError("expected failure")

    with pytest.raises(ValueError, match="expected failure"):
        fail()
    with pytest.raises(ValueError, match="expected failure"):
        fail()


def test_timer_decorator_marks_timer_region() -> None:
    """The decorator form marks the Timer region, as the context manager does."""

    @Timer(measure_cpu=True, measure_cuda=False)
    def timed() -> bool:
        return in_timer_region()

    assert not in_timer_region()
    assert timed()
    assert not in_timer_region()


def test_timer_decorator_disables_progress_bar() -> None:
    """progress_bar() returns the iterable unwrapped inside a decorated function."""
    items = [1, 2, 3]

    @Timer(measure_cpu=True, measure_cuda=False)
    def timed() -> object:
        return progress_bar(items, desc="timed")

    assert timed() is items


def test_timer_decorator_clears_timer_region_when_wrapped_function_raises() -> None:
    @Timer(measure_cpu=True, measure_cuda=False)
    def fail() -> None:
        raise ValueError("expected failure")

    with pytest.raises(ValueError, match="expected failure"):
        fail()
    assert not in_timer_region()

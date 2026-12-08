# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for timing utilities."""

import pytest

from cosmos_framework.runtime.profiling.timers import Timer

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

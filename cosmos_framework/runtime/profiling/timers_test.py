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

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

from unittest.mock import Mock

import pytest

from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.device import Device


@pytest.mark.L1
def test_gpu_cpu_affinity_uses_only_allocated_preferred_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(distributed.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    setter = Mock()
    monkeypatch.setattr(distributed.os, "sched_setaffinity", setter)
    device = Device.__new__(Device)
    monkeypatch.setattr(device, "get_cpu_affinity", lambda: [2, 3, 4, 5])

    distributed._set_gpu_cpu_affinity(device)

    setter.assert_called_once_with(0, {2, 3})


@pytest.mark.L1
@pytest.mark.parametrize("preferred", [[4, 5], []])
def test_gpu_cpu_affinity_retains_allocation_without_overlap(
    monkeypatch: pytest.MonkeyPatch, preferred: list[int]
) -> None:
    monkeypatch.setattr(distributed.os, "sched_getaffinity", lambda pid: {0, 1})
    setter = Mock()
    monkeypatch.setattr(distributed.os, "sched_setaffinity", setter)
    device = Device.__new__(Device)
    monkeypatch.setattr(device, "get_cpu_affinity", lambda: preferred)

    distributed._set_gpu_cpu_affinity(device)

    setter.assert_not_called()

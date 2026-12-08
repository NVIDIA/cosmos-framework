# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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

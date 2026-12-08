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

"""Tests for the per-rank host CPU thread budget."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.runtime import device as host_threads


def _node(monkeypatch: pytest.MonkeyPatch, *, cpus: int, allowed: int, local_world_size: str | None, gpus: int) -> None:
    monkeypatch.setattr(host_threads.os, "cpu_count", lambda: cpus)
    monkeypatch.setattr(host_threads.os, "sched_getaffinity", lambda _pid: set(range(allowed)))
    if local_world_size is None:
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    else:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", local_world_size)
    monkeypatch.setattr(host_threads.pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(host_threads.pynvml, "nvmlDeviceGetCount", lambda: gpus)
    host_threads._ranks_per_node.cache_clear()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("allowed", "local_world_size", "gpus", "expected"),
    [
        (140, "4", 4, 35),  # torchrun, ranks not pinned: every rank sees the whole node
        (70, "4", 4, 35),  # pinned to the GPU's local CPUs, shared by two ranks
        (70, "1", 4, 35),  # Ray: one single-GPU worker per GPU, each told LOCAL_WORLD_SIZE=1
        (140, None, 1, 140),  # a single process on a single-GPU node
    ],
)
def test_share_of_the_node(
    monkeypatch: pytest.MonkeyPatch, allowed: int, local_world_size: str | None, gpus: int, expected: int
) -> None:
    _node(monkeypatch, cpus=140, allowed=allowed, local_world_size=local_world_size, gpus=gpus)
    assert host_threads.host_threads_per_local_rank() == expected


@pytest.mark.L0
@pytest.mark.CPU
def test_torch_host_threads_restores_the_previous_setting() -> None:
    previous = torch.get_num_threads()
    with host_threads.torch_host_threads(3):
        assert torch.get_num_threads() == 3
    assert torch.get_num_threads() == previous

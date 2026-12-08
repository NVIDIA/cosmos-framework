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

"""Standalone distributed initialization retains its env:// setup and idempotence."""

from __future__ import annotations

from typing import Any

import pytest

from cosmos_framework.parallelism import context

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("launched", [False, True])
def test_standalone_distributed_initializer(monkeypatch: pytest.MonkeyPatch, launched: bool) -> None:
    for name in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    if launched:
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")
    initialized = False
    calls: list[dict[str, Any]] = []

    def initialize(**kwargs: Any) -> None:
        nonlocal initialized
        initialized = True
        calls.append(kwargs)

    monkeypatch.setattr(context.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(context.torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(context.torch.distributed, "is_initialized", lambda: initialized)
    monkeypatch.setattr(context.torch.distributed, "init_process_group", initialize)
    context._maybe_init_distributed()
    context._maybe_init_distributed()
    expected: dict[str, Any] = {"backend": "gloo", "init_method": "env://"}
    if not launched:
        expected.update(rank=0, world_size=1)
    assert calls == [expected]

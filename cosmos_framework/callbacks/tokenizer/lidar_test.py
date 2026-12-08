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

import pytest
import torch

from cosmos_framework.callbacks.tokenizer.lidar import LidarMetricsLoggingCallback

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_lidar_metric_key_codec_round_trip() -> None:
    keys = {"loss/range", "loss/intensity", "throughput/step"}

    payload = LidarMetricsLoggingCallback._encode_string_set(keys)

    assert LidarMetricsLoggingCallback._decode_string_set(payload) == keys


def test_lidar_metric_key_resolution_uses_pickle_free_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    gathered: list[set[str]] = []

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def fake_gather(local_keys: set[str]) -> set[str]:
        gathered.append(local_keys)
        return local_keys | {"loss/remote"}

    monkeypatch.setattr(LidarMetricsLoggingCallback, "_all_gather_string_set", staticmethod(fake_gather))

    keys = LidarMetricsLoggingCallback._resolve_batched_reduce_keys([{"loss/local": torch.tensor(1.0)}])

    assert gathered == [{"loss/local"}]
    assert keys == ["loss/local", "loss/remote"]

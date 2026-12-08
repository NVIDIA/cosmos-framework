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

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.data.tokenizer.lidar import dataset as dataset_module
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig


class _StubWebDataset:
    def build_dataset(self):
        yield from range(100)


@pytest.mark.L0
@pytest.mark.CPU
def test_mads_max_samples_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    received: dict[str, Any] = {}

    def fake_builder(**kwargs: Any) -> object:
        received.update(kwargs)
        return object()

    monkeypatch.setattr(dataset_module, "build_mads_lidar_dataloader", fake_builder)

    result = dataset_module.build_lidar_dataloader(data_source="mads", max_samples=32)

    assert result is not None
    assert received["max_samples"] == 32


@pytest.mark.L0
@pytest.mark.CPU
def test_mads_max_samples_is_global_across_ranks_and_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dataset_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(dataset_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataset_module.dist, "get_world_size", lambda: 2)

    counts: list[int] = []
    for rank in range(2):
        monkeypatch.setattr(dataset_module.dist, "get_rank", lambda rank=rank: rank)
        iterable = dataset_module._WebDatasetIterable(_StubWebDataset(), max_samples=10)
        for worker_id in range(2):
            worker = SimpleNamespace(id=worker_id, num_workers=2)
            monkeypatch.setattr(dataset_module, "get_worker_info", lambda worker=worker: worker)
            counts.append(len(list(iterable)))

    assert counts == [3, 3, 2, 2]
    assert sum(counts) == 10


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_targets_exclude_model_padding() -> None:
    video = torch.zeros(3, 2, 128, 1808)
    video[..., :4] = -1.0
    video[..., -4:] = 1.0

    sample = dataset_module._sample_dict_from_video(
        video,
        [0],
        "sample",
        range_projection=LidarRangeProjectionConfig(semantic_width=1800, model_width=1808),
    )
    batch = dataset_module.collate_lidar_batch([sample])

    assert sample["video"].shape == (3, 2, 128, 1808)
    assert sample["target"].shape == (2, 2, 128, 1800)
    assert sample["valid_mask"].shape == (1, 2, 128, 1800)
    assert batch["video"].shape == (1, 3, 2, 128, 1808)
    assert batch["target"].shape == (1, 2, 2, 128, 1800)
    assert batch["valid_mask"].shape == (1, 1, 2, 128, 1800)

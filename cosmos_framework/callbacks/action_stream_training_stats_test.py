# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest
import torch

from cosmos_framework.callbacks.action_stream_training_stats import (
    ACTION_STREAM_EMBODIMENT,
    ActionStreamTrainingStatsCallback,
)
from cosmos_framework.callbacks.training_stats import TrainingStatsCallback

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_an_action_stream_batch_is_one_embodiment_per_sample() -> None:
    callback = ActionStreamTrainingStatsCallback()
    batch = {
        "action_stream_view_index": [torch.tensor([0, 0]), torch.tensor([1, 1, 2])],
        "domain_id": [torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 1])],  # per-row stream types, not embodiments
    }
    callback._accumulate_embodiment_counts(batch)
    assert callback._embodiment_total_count == 2
    assert callback._embodiment_counts == {ACTION_STREAM_EMBODIMENT: 2}
    assert callback._get_batch_embodiment(batch) == ACTION_STREAM_EMBODIMENT


def test_any_other_batch_is_the_base_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(
        TrainingStatsCallback, "_accumulate_embodiment_counts", lambda self, batch: seen.append("count")
    )
    monkeypatch.setattr(TrainingStatsCallback, "_get_batch_embodiment", lambda self, batch: "droid")
    callback = ActionStreamTrainingStatsCallback()
    callback._accumulate_embodiment_counts({"domain_id": torch.tensor([3])})
    assert seen == ["count"]
    assert callback._get_batch_embodiment({"domain_id": torch.tensor([3])}) == "droid"

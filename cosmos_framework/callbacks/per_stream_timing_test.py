# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from cosmos_framework.callbacks import per_stream_timing


@pytest.mark.L0
@pytest.mark.CPU
def test_accumulation_times_every_microbatch_and_each_update_once(monkeypatch: pytest.MonkeyPatch) -> None:
    callback = per_stream_timing.PerStreamTiming(log_freq=2, use_outer_row=True)
    results = {"forward": [], "backward": [], "optimizer_step": [99.0]}
    callback.trainer = SimpleNamespace(training_timer=SimpleNamespace(results=results))
    logger = Mock()
    monkeypatch.setattr(per_stream_timing.wandb, "run", object())
    monkeypatch.setattr(per_stream_timing.wandb, "log", logger)
    monkeypatch.setattr(per_stream_timing.distributed, "is_rank0", lambda: True)

    model, loss = Mock(), torch.tensor(0.0)
    for i, row in enumerate(("image", "video", "video", "video")):
        update = i // 2 + 1
        output = {"_outer_dataloader_row": row}
        callback.on_training_step_batch_start(model, {}, update - 1)
        results["forward"].append(float(i + 1))
        results["backward"].append(float(2 * (i + 1)))
        if i % 2:
            results["optimizer_step"].append(float(i))
        callback.on_training_step_batch_end(model, {}, output, loss, update - 1)
        if i % 2:
            callback.on_training_step_end(model, {}, output, loss, update)
    logger.assert_called_once_with(
        {
            "per_stream_iters/image": 1.0,
            "per_stream_timer/image/forward": 1.0,
            "per_stream_timer/image/backward": 2.0,
            "per_stream_iters/video": 3.0,
            "per_stream_timer/video/forward": 3.0,
            "per_stream_timer/video/backward": 6.0,
            "per_stream_timer/video/optimizer_step": 2.0,
        },
        step=2,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_default_timing_counts_optimizer_updates_under_the_final_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    callback = per_stream_timing.PerStreamTiming(log_freq=2)
    results = {"forward": [], "backward": [], "optimizer_step": [], "dataloader_train": []}
    callback.trainer = SimpleNamespace(training_timer=SimpleNamespace(results=results))
    logger = Mock()
    monkeypatch.setattr(per_stream_timing.wandb, "run", object())
    monkeypatch.setattr(per_stream_timing.wandb, "log", logger)
    monkeypatch.setattr(per_stream_timing.distributed, "is_rank0", lambda: True)

    model, loss = Mock(), torch.tensor(0.0)
    for update in (1, 2):
        for dataset, forward in (("image", 100.0), ("video", float(update))):
            batch = {"dataset_name": [dataset]}
            output = {"_outer_dataloader_row": "other"}
            callback.on_training_step_batch_start(model, batch, update - 1)
            results["forward"].append(forward)
            results["backward"].append(2 * forward)
            if dataset == "video":
                results["optimizer_step"].append(3 * forward)
            callback.on_training_step_batch_end(model, batch, output, loss, update - 1)
        # The target callback divides each phase sum by the number of updates,
        # including updates for which the timer had no observation.
        if update == 2:
            results["dataloader_train"].append(8.0)
        callback.on_training_step_end(model, batch, output, loss, update)

    logger.assert_called_once_with(
        {
            "per_stream_iters/video": 2.0,
            "per_stream_timer/video/forward": 1.5,
            "per_stream_timer/video/backward": 3.0,
            "per_stream_timer/video/optimizer_step": 4.5,
            "per_stream_timer/video/dataloader_train": 4.0,
        },
        step=2,
    )

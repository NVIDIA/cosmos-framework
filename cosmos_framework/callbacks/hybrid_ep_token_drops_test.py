# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The HybridEP token-drop callback logs the device counts per window and resets them."""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from cosmos_framework.callbacks import hybrid_ep_token_drops
from cosmos_framework.callbacks.hybrid_ep_token_drops import HybridEpTokenDropMonitor
from cosmos_framework.parallelism.strategies import ep_backends
from cosmos_framework.trainer.pipelines.base import PipelineBase


def _model(capacity_factor: float | None, ep: int = 16) -> PipelineBase:
    parallelism = SimpleNamespace(expert_parallel_shard_degree=ep, expert_parallel_capacity_factor=capacity_factor)
    return cast(PipelineBase, SimpleNamespace(config=SimpleNamespace(parallelism=parallelism)))


def _step(callback: HybridEpTokenDropMonitor, model: PipelineBase, iteration: int) -> None:
    callback.on_training_step_end(model, {}, {}, torch.zeros(()), iteration=iteration)


@pytest.fixture
def logged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[list[tuple[dict[str, Any], int]]]:
    """A one-process gloo group, so the callback's all-reduce runs, and the W&B rows it logs."""
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    rows: list[tuple[dict[str, Any], int]] = []
    logger = SimpleNamespace(run=object(), log=lambda data, step: rows.append((data, step)))
    monkeypatch.setattr(hybrid_ep_token_drops, "wandb", logger)
    monkeypatch.setattr(ep_backends, "_HYBRID_EP_TOKEN_DROPS", None)
    try:
        yield rows
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_logs_window_counts_and_resets(logged: list[tuple[dict[str, Any], int]]) -> None:
    callback = HybridEpTokenDropMonitor(every_n=10)
    model = _model(capacity_factor=4.0)
    callback.on_train_start(model)

    # Before any dispatch the counter does not exist: the window logs zeros.
    _step(callback, model, iteration=10)
    # 96 dispatches, 3 of which dropped rows; logged at the next multiple of every_n only.
    ep_backends._HYBRID_EP_TOKEN_DROPS = torch.tensor([96, 3], dtype=torch.int64)
    _step(callback, model, iteration=15)
    _step(callback, model, iteration=20)
    counter = ep_backends.hybrid_ep_token_drop_counts()
    assert counter is not None and counter.tolist() == [0, 0], "the logged window is not reset"
    _step(callback, model, iteration=30)

    assert [step for _, step in logged] == [10, 20, 30]
    assert logged[0][0]["moe_capacity/dispatches"] == 0
    assert logged[0][0]["moe_capacity/dropping_dispatch_fraction"] == 0.0
    assert logged[1][0] == {
        "moe_capacity/dispatches": 96,
        "moe_capacity/dropping_dispatches": 3,
        "moe_capacity/dropping_dispatch_fraction": 3 / 96,
        "moe_capacity/dropping_ranks": 1,
    }
    assert logged[2][0]["moe_capacity/dropping_dispatches"] == 0
    assert logged[2][0]["moe_capacity/dropping_ranks"] == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_without_capacity_factor_or_ep_is_a_no_op(logged: list[tuple[dict[str, Any], int]]) -> None:
    for model in (_model(capacity_factor=None), _model(capacity_factor=4.0, ep=1)):
        callback = HybridEpTokenDropMonitor(every_n=10)
        callback.on_train_start(model)
        _step(callback, model, iteration=10)
    assert logged == []


@pytest.mark.L0
@pytest.mark.CPU
def test_without_wandb_still_reduces_and_resets(
    logged: list[tuple[dict[str, Any], int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hybrid_ep_token_drops, "wandb", None)
    callback = HybridEpTokenDropMonitor(every_n=10)
    model = _model(capacity_factor=4.0)
    callback.on_train_start(model)
    ep_backends._HYBRID_EP_TOKEN_DROPS = torch.tensor([96, 3], dtype=torch.int64)
    with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce_counts:
        _step(callback, model, iteration=10)
    reduce_counts.assert_called_once()
    assert reduce_counts.call_args.args[0].tolist() == [96, 3, 1]
    counter = ep_backends.hybrid_ep_token_drop_counts()
    assert counter is not None and counter.tolist() == [0, 0]
    assert logged == []

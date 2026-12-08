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

import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from cosmos_framework.datasets.generator import joint_dataloader
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.trainer import ContextParallelDataWindow, Trainer

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _make_cp_trainer(cp_size: int) -> Trainer:
    trainer = object.__new__(Trainer)
    trainer._cp_data_window = ContextParallelDataWindow()
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(grad_accum_iter=1))
    cp_mesh = SimpleNamespace(size=lambda: cp_size)
    trainer.executor = SimpleNamespace(
        pipeline=SimpleNamespace(parallel_dims=SimpleNamespace(cp_enabled=True, cp_mesh=cp_mesh)),
        _cp_window_slot=0,
    )
    return trainer


def test_resume_uses_completed_context_parallel_raw_fetch_count() -> None:
    trainer = _make_cp_trainer(cp_size=8)

    assert trainer._resume_dataloader_fetch_count(iteration=256) == 32


def test_resume_discards_partial_context_parallel_window() -> None:
    trainer = _make_cp_trainer(cp_size=8)

    # Iteration 250 is two slots into raw-batch window 31. Resume starts from
    # raw batch 32, dropping the six unavailable cached slots without replay.
    assert trainer._resume_dataloader_fetch_count(iteration=250) == 32


@pytest.mark.parametrize(
    ("deterministic", "max_iterations", "cleanup_fails"),
    [(deterministic, limit, False) for deterministic in (False, True) for limit in (360959, 360960, 400000)]
    + [pytest.param(False, 400000, True, id="cleanup_failure")],
)
def test_checkpoint_overlap_uses_cp_resume_position_and_cleans_up_on_load_failure(
    monkeypatch: pytest.MonkeyPatch, deterministic: bool, max_iterations: int, cleanup_fails: bool
) -> None:
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: deterministic)
    trainer = _make_cp_trainer(cp_size=64)
    model = trainer.executor.pipeline
    trainer.executor.on_train_start = lambda *args: None
    trainer.executor.init_optimizer_scheduler = lambda *args: (None, None)
    model.parameters = lambda: iter(())
    trainer.config.trainer.memory_format = torch.contiguous_format
    trainer.config.trainer.grad_scaler_args = {"enabled": False}
    trainer.config.optimizer = None
    trainer.config.scheduler = None
    trainer.callbacks = Mock()
    trainer.max_iterations = max_iterations
    checkpoint_error = OSError("weight load failed")
    cleanup_log = Mock()
    monkeypatch.setattr(log, "exception", cleanup_log)
    events: list[tuple[str, int | None]] = []
    entered, release = threading.Event(), threading.Event()
    child = SimpleNamespace(close=Mock())
    owner = joint_dataloader.HybridJointDataLoader({"stream": {"dataloader": child, "ratio": 1}})

    def blocked_batches() -> Iterator[dict[str, Any]]:
        entered.set()
        assert release.wait(timeout=10)
        yield {}

    def start_prefetch() -> None:
        events.append(("prefetch", None))
        owner._async_batch_builder = joint_dataloader._AsyncBatchBuilder(blocked_batches(), timeout_s=0.01)
        owner._async_batch_builder.request_batch(0)
        assert entered.wait(timeout=10)

    def close() -> None:
        events.append(("close", None))
        owner.close()
        if cleanup_fails:
            raise RuntimeError("worker cleanup failed")

    loader = SimpleNamespace(
        overlap_checkpoint_loading=True,
        set_start_iteration=lambda index: events.append(("position", index)),
        start_prefetch=start_prefetch,
        close=close,
    )

    def load(*args: object, **kwargs: Any) -> int:
        if deterministic:
            assert "on_data_state_loaded" not in kwargs
        else:
            kwargs["on_data_state_loaded"](360960)
            expected = [("position", 5640)]
            if max_iterations > 360960:
                expected.append(("prefetch", None))
            assert events == expected
        raise checkpoint_error

    trainer.checkpointer = SimpleNamespace(supports_data_loading_overlap=True, load=load)
    try:
        with pytest.raises(OSError, match="weight load failed") as error:
            trainer.initialize(model, executor=trainer.executor, device=None, dataloader_train=loader)
        assert error.value is checkpoint_error
        if cleanup_fails:
            cleanup_log.assert_called_once()
            assert "worker cleanup failed" in cleanup_log.call_args.args[0]
            assert cleanup_log.call_args.kwargs == {"rank0_only": False}
        else:
            cleanup_log.assert_not_called()
        expected = [] if deterministic else [("position", 5640)]
        if not deterministic:
            if max_iterations > 360960:
                expected.append(("prefetch", None))
            expected.append(("close", None))
        assert events == expected
        if not deterministic and max_iterations > 360960:
            child.close.assert_not_called()
            release.set()
            builder = owner._async_batch_builder
            assert builder is not None and builder._cleanup_thread is not None
            builder._cleanup_thread.join(timeout=10)
            assert owner._cleanup_complete
            child.close.assert_called_once()
    finally:
        release.set()
        builder = owner._async_batch_builder
        if builder is not None:
            builder._thread.join(timeout=10)
        owner.close()

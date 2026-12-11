# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Public execution sessions retain the native update and standalone loop owners."""

import copy
import signal

import pytest
import torch

from cosmos_framework.checkpoint.dcp import DummyCheckpointer
from cosmos_framework.configs.base.config import TrainingConfig
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core import LazyDict
from cosmos_framework.trainer.executor import Executor
from cosmos_framework.trainer.trainer import Trainer


class _ToyExecutor(Executor):
    def __init__(self, pipeline: torch.nn.Module) -> None:
        super().__init__(pipeline, config=None)

    def training_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        del iteration
        prediction = self.pipeline(data_batch["x"])  # [B,1]
        loss = prediction.square().mean()  # []
        return {"prediction": prediction}, loss


def _constant_schedule(_step: int) -> float:
    return 1.0


def _config() -> TrainingConfig:
    config = TrainingConfig(
        model=LazyDict({}),
        optimizer=L(torch.optim.SGD)(lr=0.1),
        scheduler=L(torch.optim.lr_scheduler.LambdaLR)(lr_lambda=_constant_schedule),
        executor=L(_ToyExecutor)(),
        dataloader_train=None,
        dataloader_val=None,
    )
    config.trainer.callbacks = LazyDict({})
    config.trainer.distributed_parallelism = "fsdp"
    config.trainer.grad_scaler_args = {"enabled": False}
    config.trainer.straggler_detection.enabled = False
    config.trainer.run_validation = False
    config.trainer.timeout_period = 0
    config.checkpoint.type = {"_target_": DummyCheckpointer}
    config.checkpoint.load_from_object_store.enabled = False
    config.checkpoint.save_to_object_store.enabled = False
    return config


def _session() -> tuple[Trainer, _ToyExecutor]:
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.ones_(model.weight)  # [1,1]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _constant_schedule)
    executor = _ToyExecutor(model)
    trainer = Trainer(_config(), embedded=True)
    trainer.initialize(model, executor=executor, optimizer=optimizer, scheduler=scheduler, device="cpu", restore=False)
    assert trainer.optimizer is optimizer and trainer.scheduler is scheduler
    return trainer, executor


def _batch(value: float = 1.0) -> dict[str, torch.Tensor]:
    return {"x": torch.tensor([[value]])}  # [1,1]


@pytest.mark.L0
@pytest.mark.CPU
def test_public_window_uses_native_backward_and_dynamic_accumulation() -> None:
    previous_handler = signal.getsignal(signal.SIGALRM)
    trainer, executor = _session()
    assert signal.getsignal(signal.SIGALRM) is previous_handler
    trainer.set_accumulation_window(2)
    first = trainer.run_microbatch(_batch())
    assert first.outcome == "accumulating" and (first.iteration, first.optimizer_steps) == (0, 0)
    with pytest.raises(RuntimeError, match="complete accumulation"):
        trainer.capture_training_state()
    second = trainer.run_microbatch(_batch(2.0))
    assert second.outcome == "applied" and (second.iteration, second.optimizer_steps) == (1, 1)
    torch.testing.assert_close(executor.pipeline.weight, torch.tensor([[0.5]]))  # [1,1]
    assert trainer.config.trainer.grad_accum_iter == 1
    assert trainer.run_window([_batch()]).outcome == "applied"
    trainer.finalize()
    trainer.finalize()


@pytest.mark.L0
@pytest.mark.CPU
def test_session_state_restores_optimizer_schedule_rng_and_next_update() -> None:
    trainer, executor = _session()
    trainer.run_window([_batch()])
    state = copy.deepcopy(trainer.capture_training_state())
    expected_random = torch.rand(3)  # [3]
    trainer.run_window([_batch(2.0)])
    expected_weight = executor.pipeline.weight.detach().clone()  # [1,1]
    restored, restored_executor = _session()
    restored.restore_training_state(state)
    torch.testing.assert_close(torch.rand(3), expected_random, rtol=0, atol=0)  # [3]
    assert (restored.iteration, restored.optimizer_steps) == (1, 1)
    restored.run_window([_batch(2.0)])
    torch.testing.assert_close(restored_executor.pipeline.weight, expected_weight, rtol=0, atol=0)
    assert restored.scheduler.state_dict() == trainer.scheduler.state_dict()
    trainer.finalize()
    restored.finalize()

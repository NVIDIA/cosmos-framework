# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Inputs an executor keeps on the host move out of the fetched batch, so they are freed with the executor's batch."""

import gc
import weakref
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.trainer import trainer as trainer_module
from cosmos_framework.trainer.trainer import ContextParallelDataWindow, Trainer


@pytest.mark.L0
@pytest.mark.CPU
def test_host_inputs_move_out_of_the_fetched_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer_module.device, "to", lambda batch, device: dict(batch))
    trainer = Trainer.__new__(Trainer)
    trainer.executor = SimpleNamespace(host_resident_batch_keys=lambda batch: ("pixel_values",))
    fetched: dict[str, Any] = {"pixel_values": torch.zeros(4, 6, dtype=torch.uint8), "input_ids": torch.arange(3)}
    pixels = weakref.ref(fetched["pixel_values"])
    moved = trainer._to_device_keeping_host_inputs(fetched)
    assert moved["pixel_values"] is pixels() and "input_ids" in moved
    # The loader keeps the fetched batch until its next fetch; it no longer holds the pixels.
    assert "pixel_values" not in fetched
    del moved
    gc.collect()
    assert pixels() is None


@pytest.mark.L0
@pytest.mark.CPU
def test_the_executor_completes_each_fetched_batch_before_the_step(monkeypatch: pytest.MonkeyPatch) -> None:
    # Before any callback sees it: under CP pack ownership this is where every rank receives the step's pack.
    monkeypatch.setattr(trainer_module.device, "to", lambda batch, device: dict(batch))
    prepared: list[dict[str, Any]] = []
    trainer = Trainer.__new__(Trainer)
    trainer.executor = SimpleNamespace(
        pipeline=SimpleNamespace(parallel_dims=None),
        host_resident_batch_keys=lambda batch: (),
        prepare_fetched_batch=lambda batch, phase="Training": prepared.append(batch),
    )
    trainer._cp_data_window = ContextParallelDataWindow()
    monkeypatch.setattr(trainer, "_fetch_data_batch", lambda iterator: ({"input_ids": torch.arange(3)}, False))
    step, stop = trainer._next_step_batch(None)
    assert not stop and prepared == [step.training]

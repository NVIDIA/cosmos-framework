# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Check the skill's validation method using one visible CUDA GPU and the Framework training environment."""

import inspect
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(ema=SimpleNamespace(enabled=False))

    def training_step(self, batch, iteration):
        if self.training or torch.is_grad_enabled() or not batch["x"].is_cuda:
            raise AssertionError("Validation must evaluate the model on CUDA with gradients disabled.")
        # Sample from every RNG that validation promises to isolate.
        loss = batch["x"] + torch.rand((), device="cuda") + torch.rand(()) + random.random() + np.random.random()
        return {}, loss


class RecordLosses:
    def on_validation_start(self, model, dataloader, iteration):
        self.losses = []

    def on_validation_step_start(self, model, batch, iteration):
        pass

    def on_validation_step_end(self, model, batch, outputs, loss, iteration):
        self.losses.append(loss.item())

    def on_validation_end(self, model, iteration):
        pass


def rng_state():
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    return (
        random.getstate(),
        (algorithm, keys.tobytes(), pos, has_gauss, cached),
        torch.get_rng_state().numpy().tobytes(),
        torch.cuda.get_rng_state().numpy().tobytes(),
    )


def main():
    if torch.cuda.device_count() != 1:
        raise SystemExit("Select one GPU with CUDA_VISIBLE_DEVICES before running this check.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from bonsai_vineyard_trainer import VineyardTrainer

    # Exercise validate() directly without initializing the distributed training job.
    trainer = object.__new__(VineyardTrainer)
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(max_val_iter=12))
    trainer.callbacks = RecordLosses()
    model = ToyModel()
    # Match the installed base trainer's call site, independently of the
    # vineyard override. In the new API only the executor owns training_step.
    base_validate = VineyardTrainer.__base__.validate
    uses_executor = "model" not in inspect.signature(base_validate).parameters
    if uses_executor:
        trainer.executor = SimpleNamespace(pipeline=model, training_step=model.training_step)
        model.training_step = None
    batches = [{"x": torch.tensor(float(i))} for i in range(20)]
    runs = []
    for _ in range(2):
        model.train()
        before = rng_state()
        if uses_executor:
            trainer.validate(batches, iteration=50)
            if trainer.last_validation_iteration != 50:
                raise AssertionError("The trainer did not record the completed validation.")
        else:
            trainer.validate(model, batches, iteration=50)
        if rng_state() != before:
            raise AssertionError("Validation changed the caller's RNG state.")
        if len(trainer.callbacks.losses) != 12:
            raise AssertionError(f"Expected 12 validation losses, got {len(trainer.callbacks.losses)}.")
        runs.append(trainer.callbacks.losses)
        # Emulate draws between validation calls so a missing fixed seed is observable.
        random.random()
        np.random.random()
        torch.rand(())
        torch.rand((), device="cuda")

    if runs[0] != runs[1]:
        raise AssertionError("Repeated validation produced different losses.")
    print(
        "PASS: 12 reproducible validation losses, eval mode, no gradients, Python/NumPy/Torch CPU and CUDA RNG restored."
    )


if __name__ == "__main__":
    main()

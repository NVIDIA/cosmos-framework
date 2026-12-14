# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Recipe-local validation for the three-stream vineyard experiment (Framework PR #424)."""

import os
import random
from contextlib import contextmanager

import numpy as np
import torch

try:
    from cosmos_framework.parallelism import context as distributed
    from cosmos_framework.runtime import device as misc
    from cosmos_framework.trainer.optimization import ema
    from cosmos_framework.trainer.trainer import Trainer as ImaginaireTrainer
except ImportError:
    from cosmos_framework.trainer import ImaginaireTrainer
    from cosmos_framework.utils import distributed, ema, misc


@contextmanager
def _validation_rng(seed):
    """Evaluate the same minibatches and noise without advancing the training RNG."""
    if seed is None:
        yield
        return
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        # fork_rng restores CPU and all visible CUDA device states, including on error.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            seed += distributed.get_rank()
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class VineyardTrainer(ImaginaireTrainer):
    @torch.no_grad()
    def validate(self, model, dataloader_val, iteration: int = 0) -> None:
        """Run the stock objective and report validation losses through the Framework callbacks."""
        configured_seed = os.environ.get("BONSAI_VALIDATION_SEED", "2026")
        seed = None if configured_seed == "null" else int(configured_seed)
        with _validation_rng(seed):
            self.callbacks.on_validation_start(model, dataloader_val, iteration=iteration)
            model.eval()
            maximum = self.config.trainer.max_val_iter
            reuse = getattr(self.config.trainer, "prefetch_validation", False) and maximum is not None
            # Mirror the stock trainer's iterator lifecycle, including its single
            # restart when a cached iterator is already exhausted on entry.
            batches = self._validation_iterator if reuse else None
            if batches is None:
                batches = iter(dataloader_val)
                if reuse:
                    self._validation_iterator = batches
            completed = 0
            restarted = False
            with ema.ema_scope(model, enabled=model.config.ema.enabled):
                while maximum is None or completed < maximum:
                    try:
                        batch = next(batches)
                    except StopIteration:
                        if reuse:
                            self._validation_iterator = None
                            if completed == 0 and not restarted:
                                batches = self._validation_iterator = iter(dataloader_val)
                                restarted = True
                                continue
                        break
                    batch = misc.to(batch, device="cuda")
                    self.callbacks.on_validation_step_start(model, batch, iteration=iteration)
                    outputs, loss = model.training_step(batch, iteration)
                    self.callbacks.on_validation_step_end(model, batch, outputs, loss, iteration=iteration)
                    completed += 1
            self.callbacks.on_validation_end(model, iteration=iteration)

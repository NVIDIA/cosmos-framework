# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Recipe-local validation for the three-stream vineyard experiment (Framework PR #424)."""

import random
from contextlib import contextmanager
from itertools import islice

import numpy as np
import torch

from cosmos_framework.trainer import ImaginaireTrainer
from cosmos_framework.utils import distributed, ema, misc


@contextmanager
def _validation_rng():
    """Evaluate the same minibatches and noise without advancing the training RNG."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        # fork_rng restores CPU and all visible CUDA device states, including on error.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            seed = 2026 + distributed.get_rank()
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
        """Run the stock model's training objective in eval mode on 12 fresh batches."""
        with _validation_rng():
            self.callbacks.on_validation_start(model, dataloader_val, iteration=iteration)
            model.eval()
            batches = islice(dataloader_val, self.config.trainer.max_val_iter)
            with ema.ema_scope(model, enabled=model.config.ema.enabled):
                for batch in batches:
                    batch = misc.to(batch, device="cuda")
                    self.callbacks.on_validation_step_start(model, batch, iteration=iteration)
                    outputs, loss = model.training_step(batch, iteration)
                    self.callbacks.on_validation_step_end(model, batch, outputs, loss, iteration=iteration)
            self.callbacks.on_validation_end(model, iteration=iteration)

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

from typing import Optional

import numpy as np

from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.logging import log


class TeroPolyScheduler:
    def __init__(
        self,
        total_Mimg: int,
        batch_size: int,
        ref_Mimg: Optional[int] = None,
        ref_batches: float = 70e3 / 1024,
        max_lr_ratio: Optional[float] = 1.0,
        min_lr_ratio: Optional[float] = None,
        rampup_Mimg: float = 0,
        rampdown_Mimg: int = 0,
        verbosity_interval: int = 0,
        formula: str = "poly",
        poly_exp: float = 0.5,
    ):
        self.total_Mimg = total_Mimg
        self.batch_size = batch_size * distributed.get_world_size()
        self.ref_Mimg = ref_Mimg or ref_batches * batch_size / 1e6
        self.ref_batches = ref_batches
        self.max_lr_ratio = max_lr_ratio
        self.min_lr_ratio = min_lr_ratio
        self.rampup_Mimg = rampup_Mimg
        self.rampdown_Mimg = rampdown_Mimg
        self.verbosity_interval = verbosity_interval
        self.formula = formula
        self.poly_exp = poly_exp

        self._model = None

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model):
        self._model = model

    def schedule(self, n, **kwargs):
        cur_Mimg = getattr(self.model, "sample_counter", 0) / 1e6

        if self.formula == "constant":
            lr = 1.0
        elif self.formula == "poly":
            lr = max(cur_Mimg / self.ref_Mimg, 1e-8) ** -self.poly_exp
        else:
            raise ValueError(f'Invalid learning rate formula "{self.formula}"')

        if self.max_lr_ratio is not None:
            lr = min(lr, self.max_lr_ratio)
        if self.min_lr_ratio is not None:
            lr = max(lr, self.min_lr_ratio)

        if self.rampup_Mimg > 0 and cur_Mimg < self.rampup_Mimg:
            lr *= cur_Mimg / self.rampup_Mimg
        if self.rampdown_Mimg > 0 and cur_Mimg > self.total_Mimg - self.rampdown_Mimg:
            lr *= (self.total_Mimg - cur_Mimg) / self.rampdown_Mimg

        return lr

    def __call__(self, n, **kwargs):
        return self.schedule(n, **kwargs)


class LambdaWarmUpCosineScheduler:
    """
    A learning rate scheduler that combines warm-up with a cosine decay schedule for multiple cycles.
    It supports different configurations for each cycle, including the number of warm-up steps, minimum
    and maximum scaling factors for the learning rate.

    The scheduler is intended to be used with a base learning rate of 1.0, where the actual learning
    rate at any step is the base learning rate multiplied by the scaling factor computed by the scheduler.

    Parameters:
        warm_up_steps (list[int]): List of integers where each element represents the number of warm-up
                                   steps for the corresponding cycle.
        f_min (list[float]): List of the minimum scaling factors for each cycle after warm-up.
        f_max (list[float]): List of the maximum scaling factors at the start and end of each cosine cycle.
        f_start (list[float]): List of starting scaling factors for each warm-up phase.
        cycle_lengths (list[int]): List of the total lengths of each cycle, including warm-up steps.
        verbosity_interval (int, optional): Interval of training steps at which to print current step and
                                            scaling factor information. Set to 0 by default to disable verbosity.
        hold_after_last_cycle (bool, optional): Past ``sum(cycle_lengths)``, hold the multiplier at its value at the
                                                end of the last cycle instead of raising. Off by default: a
                                                step past the last cycle raises a ``ValueError``, and the Trainer
                                                warns at start (or refuses, with ``trainer.strict_lr_schedule_horizon``)
                                                when the run would get there.

    Examples:
        >>> scheduler = LambdaWarmUpCosineScheduler2(
                warm_up_steps=[10, 10],
                f_min=[0.1, 0.1],
                f_max=[1.0, 1.0],
                f_start=[0.01, 0.01],
                cycle_lengths=[50, 50],
                verbosity_interval=10)
        >>> for step in range(100):
        >>>     lr_multiplier = scheduler(step)
        >>>     print(f"Step {step}: LR Multiplier = {lr_multiplier}")
    """

    def __init__(
        self, warm_up_steps, f_min, f_max, f_start, cycle_lengths, verbosity_interval=0, hold_after_last_cycle=False
    ):
        assert len(warm_up_steps) == len(f_min) == len(f_max) == len(f_start) == len(cycle_lengths)
        self.lr_warm_up_steps = warm_up_steps
        self.f_start = f_start
        self.f_min = f_min
        self.f_max = f_max
        self.cycle_lengths = cycle_lengths
        self.cum_cycles = np.cumsum([0] + list(self.cycle_lengths))
        self.last_f = 0.0
        self.verbosity_interval = verbosity_interval
        self.hold_after_last_cycle = hold_after_last_cycle

    def find_in_interval(self, n):
        interval = 0
        for cl in self.cum_cycles[1:]:
            if n <= cl:
                return interval
            interval += 1

    def _cycle_and_offset(self, n: int) -> tuple[int, int]:
        """Return ``(cycle, step within the cycle)`` for step ``n``.

        Past the last cycle the step is clamped to the end of the last cycle when ``hold_after_last_cycle`` is set
        (the multiplier then holds its final value), else this raises a ``ValueError`` naming the fix rather than
        letting the ``None`` cycle of ``find_in_interval`` fail in the arithmetic below with a ``TypeError``.
        """
        cycle = self.find_in_interval(n)
        if cycle is None:
            total = int(self.cum_cycles[-1])
            if not self.hold_after_last_cycle:
                raise ValueError(
                    f"LR schedule step {n} is past the end of the last cycle (sum(cycle_lengths)={total}); "
                    "extend scheduler.cycle_lengths to cover the run (preferred), or set "
                    "scheduler.hold_after_last_cycle=True to keep the multiplier at the last cycle's end value "
                    f"f_min={self.f_min[-1]} for the rest of the run"
                )
            n = total
            cycle = len(self.cycle_lengths) - 1
        return cycle, int(n - self.cum_cycles[cycle])

    def schedule(self, n, **kwargs):
        cycle, n = self._cycle_and_offset(n)
        if self.verbosity_interval > 0:
            if n % self.verbosity_interval == 0:
                log.info(f"current step: {n}, recent lr-multiplier: {self.last_f}, current cycle {cycle}")
        if n < self.lr_warm_up_steps[cycle]:
            f = (self.f_max[cycle] - self.f_start[cycle]) / self.lr_warm_up_steps[cycle] * n + self.f_start[cycle]
            self.last_f = f
            return f
        else:
            t = (n - self.lr_warm_up_steps[cycle]) / (self.cycle_lengths[cycle] - self.lr_warm_up_steps[cycle])
            t = min(t, 1.0)
            f = self.f_min[cycle] + 0.5 * (self.f_max[cycle] - self.f_min[cycle]) * (1 + np.cos(t * np.pi))
            self.last_f = f
            return f

    def __call__(self, n, **kwargs):
        return self.schedule(n, **kwargs)


class LambdaLinearScheduler(LambdaWarmUpCosineScheduler):
    """
    Linear instead of cosine decay for the main part of the cycle.
    """

    def schedule(self, n, **kwargs):
        cycle, n = self._cycle_and_offset(n)
        if self.verbosity_interval > 0:
            if n % self.verbosity_interval == 0:
                log.info(f"current step: {n}, recent lr-multiplier: {self.last_f}, current cycle {cycle}")

        if n < self.lr_warm_up_steps[cycle]:
            f = (self.f_max[cycle] - self.f_start[cycle]) / self.lr_warm_up_steps[cycle] * n + self.f_start[cycle]
            self.last_f = f
            return f
        else:
            f = self.f_min[cycle] + (self.f_max[cycle] - self.f_min[cycle]) * (self.cycle_lengths[cycle] - n) / (
                self.cycle_lengths[cycle] - self.lr_warm_up_steps[cycle]
            )
            self.last_f = f
            return f


class ConstantScheduler:
    """Learning rate scheduler that always returns a multiplier of 1 (no-op).

    The optimizer's configured ``lr`` is used unchanged for the entire run.

    Examples:
        >>> scheduler = ConstantScheduler()
        >>> for step in range(50000):
        >>>     lr_multiplier = scheduler(step)  # always 1.0
    """

    def __init__(self):
        self.last_f = 1.0
        self._model = None

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model):
        self._model = model

    def schedule(self, n, **kwargs):
        return 1.0

    def __call__(self, n, **kwargs):
        return self.schedule(n, **kwargs)


class WSDScheduler:
    """Warmup-Stable-Decay (WSD) learning rate scheduler for LLM pretraining.

    Three phases:
        1. **Warmup** (steps 0 .. warm_up_steps-1):
           Linear ramp from ``f_start`` to ``f_max``.
        2. **Stable** (steps warm_up_steps .. total_steps - decay_steps - 1):
           Constant at ``f_max``.
        3. **Decay** (last ``decay_steps`` steps):
           Anneal from ``f_max`` to ``f_min`` using ``decay_type``.

    After ``total_steps`` the multiplier holds at ``f_min`` indefinitely,
    so training can safely overshoot ``max_iter`` without crashing.

    Reference: MiniCPM / Warmup-Stable-Decay schedule
    (https://arxiv.org/abs/2404.06395)

    Parameters:
        warm_up_steps: Number of linear warmup steps.
        total_steps: Total training steps (warmup + stable + decay).
        decay_steps: Number of decay steps at the end.
        decay_type: Decay curve shape — ``"cosine"``, ``"linear"``, or
            ``"one_minus_sqrt"`` for :math:`1-\\sqrt{x}`.
        f_start: LR multiplier at step 0.
        f_max: LR multiplier during the stable phase.
        f_min: LR multiplier after decay completes.
        verbosity_interval: Log every N steps (0 = silent).

    Examples:
        >>> scheduler = WSDScheduler(
                warm_up_steps=2000, total_steps=50000, decay_steps=5000,
                decay_type="cosine", f_start=0.01, f_max=1.0, f_min=0.1)
        >>> for step in range(55000):
        >>>     lr_multiplier = scheduler(step)
    """

    def __init__(
        self,
        warm_up_steps: int,
        total_steps: int,
        decay_steps: int,
        f_start: float,
        f_max: float,
        f_min: float,
        decay_type: str = "cosine",
        verbosity_interval: int = 0,
    ):
        if decay_type not in ("cosine", "linear", "one_minus_sqrt"):
            raise ValueError(f"decay_type must be 'cosine', 'linear', or 'one_minus_sqrt', got '{decay_type}'")
        self.warm_up_steps = warm_up_steps
        self.total_steps = total_steps
        self.decay_steps = decay_steps
        self.decay_type = decay_type
        self.stable_end = total_steps - decay_steps
        self.f_start = f_start
        self.f_max = f_max
        self.f_min = f_min
        self.verbosity_interval = verbosity_interval
        self.last_f = 0.0
        self._model = None

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model):
        self._model = model

    def schedule(self, n, **kwargs):
        if n < self.warm_up_steps:
            # Warmup: linear ramp
            f = self.f_start + (self.f_max - self.f_start) * n / self.warm_up_steps
        elif n < self.stable_end:
            # Stable: constant
            f = self.f_max
        elif n < self.total_steps:
            # Decay
            t = (n - self.stable_end) / self.decay_steps
            if self.decay_type == "cosine":
                f = self.f_min + 0.5 * (self.f_max - self.f_min) * (1 + np.cos(t * np.pi))
            elif self.decay_type == "linear":
                f = self.f_max + (self.f_min - self.f_max) * t
            else:  # one_minus_sqrt
                f = self.f_min + (self.f_max - self.f_min) * (1 - np.sqrt(t))
        else:
            # Past total_steps: hold at f_min
            f = self.f_min

        self.last_f = f
        if self.verbosity_interval > 0 and n % self.verbosity_interval == 0:
            log.info(f"current step: {n}, lr-multiplier: {f:.6f}")
        return f

    def __call__(self, n, **kwargs):
        return self.schedule(n, **kwargs)


class WSFDScheduler:
    """Warmup-SlowDecay-FastDecay learning rate scheduler.

    The learning-rate multiplier warms up linearly from ``f_start`` to
    ``f_max``, decays linearly to ``f_cooldown_start``, and then decays quickly
    to ``f_min`` using either a linear or cosine curve.
    """

    def __init__(
        self,
        warm_up_steps: int,
        total_steps: int,
        decay_steps: int,
        f_start: float,
        f_max: float,
        f_cooldown_start: float,
        f_min: float,
        decay_type: str = "cosine",
        verbosity_interval: int = 0,
    ) -> None:
        if decay_type not in ("cosine", "linear"):
            raise ValueError(f"decay_type must be 'cosine' or 'linear', got '{decay_type}'")
        if warm_up_steps <= 0:
            raise ValueError(f"warm_up_steps must be positive, got {warm_up_steps}")
        if decay_steps <= 0:
            raise ValueError(f"decay_steps must be positive, got {decay_steps}")
        if warm_up_steps + decay_steps >= total_steps:
            raise ValueError("total_steps must leave at least one step for slow decay")

        self.warm_up_steps = warm_up_steps
        self.total_steps = total_steps
        self.decay_steps = decay_steps
        self.decay_type = decay_type
        self.fast_decay_start = total_steps - decay_steps
        self.f_start = f_start
        self.f_max = f_max
        self.f_cooldown_start = f_cooldown_start
        self.f_min = f_min
        self.verbosity_interval = verbosity_interval
        self.last_f = 0.0
        self._model: object | None = None

    @property
    def model(self) -> object | None:
        return self._model

    @model.setter
    def model(self, model: object | None) -> None:
        self._model = model

    def schedule(self, n: int, **kwargs: object) -> float:
        if n < self.warm_up_steps:
            f = self.f_start + (self.f_max - self.f_start) * n / self.warm_up_steps
        elif n < self.fast_decay_start:
            slow_decay_steps = self.fast_decay_start - self.warm_up_steps
            t = (n - self.warm_up_steps) / slow_decay_steps
            f = self.f_max + (self.f_cooldown_start - self.f_max) * t
        elif n < self.total_steps:
            t = (n - self.fast_decay_start) / self.decay_steps
            if self.decay_type == "cosine":
                f = self.f_min + 0.5 * (self.f_cooldown_start - self.f_min) * (1 + np.cos(t * np.pi))
            else:
                f = self.f_cooldown_start + (self.f_min - self.f_cooldown_start) * t
        else:
            f = self.f_min

        self.last_f = f
        if self.verbosity_interval > 0 and n % self.verbosity_interval == 0:
            log.info(f"current step: {n}, lr-multiplier: {f:.6f}")
        return f

    def __call__(self, n: int, **kwargs: object) -> float:
        return self.schedule(n, **kwargs)

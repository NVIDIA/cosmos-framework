# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Preemption/timeout-aware termination watch for training loops.

The detector itself is the framework's (:mod:`cosmos_framework.runtime.termination`): the Slurm
signal timeline, the batch-shell sentinel (``$SLURM_LOG_DIR/SIGUSR1_RECEIVED``, written by the trap in
``utils/launch_multinode.py``), the flag-only SIGUSR1/SIGTERM handlers and the all-reduce that makes every rank decide
identically at the same step boundary are documented there and shared with the framework's own trainer
(``callbacks/termination.py::StopOnTermination``). posttrain keeps what is its own: when the loop polls, what the
emergency save contains (``rl.emergency_checkpoint_components``), the validation-pending defer, the ``preempted``
summary and the Ray-grid caveats below.

On the Ray grid the handlers are installed in the driver AFTER ``ray.init`` (setup precedes the loop), so they replace
the ``sys.exit(signum)`` SIGTERM handler Ray installs on a driver and the loop survives to its step boundary. They
protect ONLY the driver: each Ray worker process hosting a role actor keeps Ray's own SIGTERM handler and the ``ray
start`` node process kills every Ray child on SIGTERM; actor code cannot replace those handlers (actor methods run on
executor threads, and Python accepts ``signal.signal`` only on the main thread), so a SIGTERM delivered to the tasks
ends the collective before the driver can run its save. The user-signal path (``--signal=B:SIGUSR1@N`` + sentinel) is
what makes the save possible; see docs/reference/checkpoint.md, "Preemption / timeout".
"""

from __future__ import annotations

import signal
from collections.abc import Sequence

from cosmos_framework.runtime.termination import TerminationWatch as _FrameworkTerminationWatch

__all__ = ["CollectionPreempted", "TerminationWatch"]


class CollectionPreempted(InterruptedError):
    """A rollout worker stopped collecting because it observed the job's termination trigger."""


class TerminationWatch(_FrameworkTerminationWatch):
    """The framework's watch with posttrain's signal set: SIGUSR1 AND SIGTERM, as posttrain's loops always trapped.

    The framework defaults to SIGUSR1 alone (a framework run does not expect ``scancel`` to turn into a save);
    posttrain's loops do, their emergency save is sized for the grace and the Ray-grid caveats above apply either way.
    """

    def __init__(self, sentinel: str | Sequence[str] | None = None):
        super().__init__(sentinel, signals=(signal.SIGUSR1, signal.SIGTERM))

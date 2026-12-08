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

"""Preemption/timeout-aware termination watch for training loops.

Slurm's signal timeline, which the design follows from:

- Timeout (the job hits ``--time``): SIGUSR1 to the batch shell N seconds early (N from ``--signal=B:SIGUSR1@N``),
  then SIGTERM to everything, then SIGKILL after KillWait.
- Preemption with a GraceTime: with ``PreemptParameters=send_user_signal`` AND a ``--signal=`` on the job, the job's
  own user signal (``B:SIGUSR1`` to the batch shell) arrives at selection time -- the same path as the timeout.
  Without ``--signal=`` the first thing the job hears is the SIGTERM that ends it.
- User cancel (``scancel``): SIGTERM only. SIGUSR1 is therefore precisely the signal that distinguishes "you are
  about to lose the nodes" from "a human stopped this run".

Load-bearing facts:

- Slurm delivers SIGUSR1 to the BATCH SHELL, not into the pyxis/enroot container, so the battle-tested detection
  mechanism is a SENTINEL FILE the batch script's trap writes on the shared filesystem
  (``$SLURM_LOG_DIR/SIGUSR1_RECEIVED`` by convention; ``trap 'touch "$SLURM_LOG_DIR/SIGUSR1_RECEIVED"' USR1``). The
  loop polls it at every step boundary.
- There are >= 300 s of grace (``--signal=B:SIGUSR1@600`` for the timeout, ``GraceTime=300`` for preemption): plenty
  for one save at a step boundary.
- SIGUSR1 is ALSO trapped directly (flag-only, async-signal-safe) for runs outside a container where the signal does
  reach the process. SIGTERM is opt-in (``signals=(SIGUSR1, SIGTERM)``): trapping it turns ``scancel`` and the SIGTERM
  torchrun sends to surviving workers into "finish the step and save", which a framework run does not expect by
  default (a dead peer would then hang the collective save); posttrain's loops opt in, as they always did. Installing
  handlers is only possible on the main thread; elsewhere (a Ray worker) the sentinel still works.

Multi-rank correctness: ranks can observe the sentinel or the flag at different step boundaries, and the save that
follows is a COLLECTIVE -- an inconsistent decision deadlocks. :meth:`TerminationWatch.should_stop` therefore
all-reduces (MAX) the local flag so every rank decides identically at the same step.
"""

from __future__ import annotations

import os
import signal
from collections.abc import Iterable, Sequence

SENTINEL_NAME = "SIGUSR1_RECEIVED"

#: Signals trapped by default: the user signal Slurm delivers on a timeout/preemption with ``--signal=``.
DEFAULT_SIGNALS: tuple[signal.Signals, ...] = (signal.SIGUSR1,)


def _as_signals(signals: Iterable[signal.Signals | int | str]) -> tuple[signal.Signals, ...]:
    """Normalize names (``"SIGTERM"``), numbers and :class:`signal.Signals` members to members."""
    resolved: list[signal.Signals] = []
    for item in signals:
        if isinstance(item, str):
            resolved.append(signal.Signals[item if item.startswith("SIG") else f"SIG{item}"])
        else:
            resolved.append(signal.Signals(item))
    return tuple(resolved)


SENTINEL_DIR_ENV_VAR = "SLURM_LOG_DIR"


def default_sentinel_path() -> str:
    """``$SLURM_LOG_DIR/SIGUSR1_RECEIVED`` when the environment names the directory, else an empty string (no
    sentinel; only direct signals can trigger)."""
    directory = os.environ.get(SENTINEL_DIR_ENV_VAR, "")
    return os.path.join(directory, SENTINEL_NAME) if directory else ""


def any_rank(local: bool) -> bool:
    """Whether ANY rank passed True (all-reduce MAX); ``local`` outside a process group.

    The device follows the backend so the reduction works for NCCL (CUDA tensor) and gloo (CPU tensor) alike.
    """
    import torch
    import torch.distributed as dist

    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return bool(local)
    backend = dist.get_backend()
    device = torch.device("cuda", torch.cuda.current_device()) if backend == "nccl" else torch.device("cpu")
    flag = torch.tensor(int(bool(local)), device=device, dtype=torch.int32)  # []
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


class TerminationWatch:
    """Poll-at-step-boundary termination detector: sentinel file (Slurm path) + direct signals (torchrun path).

    Install once before the loop (on the main thread, so the signal handlers take); call :meth:`should_stop` once per
    step -- it is collective-consistent across ranks (see the module docstring). The flag is sticky: once a trigger
    was seen, every later poll reports it, so a loop that cannot stop at this boundary stops at the next.

    Args:
        sentinel: One sentinel path, several (any of them triggers: a trainer with a stop request file of its own
            watches it beside the Slurm sentinel), or ``None`` for ``$SLURM_LOG_DIR/SIGUSR1_RECEIVED``. An empty
            string or sequence watches no file.
        signals: Signals trapped directly (flag-only handlers); :data:`DEFAULT_SIGNALS` is SIGUSR1 alone. Pass
            ``()`` to leave the process's handlers untouched (a trainer with handlers of its own).
    """

    def __init__(
        self,
        sentinel: str | Sequence[str] | None = None,
        *,
        signals: Iterable[signal.Signals | int | str] = DEFAULT_SIGNALS,
    ):
        if sentinel is None:
            sentinels: tuple[str, ...] = (default_sentinel_path(),)
        elif isinstance(sentinel, str):
            sentinels = (sentinel,)
        else:
            sentinels = tuple(sentinel)
        self._sentinels = tuple(path for path in sentinels if path)
        self._signals = _as_signals(signals)
        self._signaled: str | None = None
        self.handlers_installed = False
        for sig in self._signals:
            try:
                signal.signal(sig, self._on_signal)  # flag-only: async-signal-safe
                self.handlers_installed = True
            except (ValueError, OSError):
                pass  # not the main thread of the process (e.g. a Ray worker) -- the sentinel still works

    @property
    def sentinel(self) -> str:
        """The primary sentinel path (the first watched one), or an empty string when none is watched."""
        return self._sentinels[0] if self._sentinels else ""

    @property
    def sentinels(self) -> tuple[str, ...]:
        """Every sentinel path watched; any one of them triggers."""
        return self._sentinels

    @property
    def signals(self) -> tuple[signal.Signals, ...]:
        """The signals this watch trapped (or tried to trap)."""
        return self._signals

    def _on_signal(self, signum: int, frame: object) -> None:
        # Signal handlers must never touch CUDA, collectives, logging or storage.
        self._signaled = signal.Signals(signum).name
        print(f"[termination] received {self._signaled}", flush=True)

    def local_reason(self) -> str | None:
        """Inspect the direct signals and the shared sentinels without importing the training runtime."""
        for path in self._sentinels:
            if os.path.exists(path):
                return f"sentinel {path}"
        return f"signal {self._signaled}" if self._signaled else None

    def should_stop(self) -> str | None:
        """Reason string if ANY rank saw a termination trigger, else None -- identical on every rank of the process
        group (all-reduce MAX), so the caller's save stays a well-formed collective."""
        reason = self.local_reason()
        if not any_rank(bool(reason)):
            return None
        return reason or "peer rank signaled"

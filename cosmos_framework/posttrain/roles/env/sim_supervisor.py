# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Run the simulator, restart it when it crashes, and never leave its process tree on the card.

The simulator container's entrypoint. Under ``attach`` + ``rendezvous="connect"`` the simulator owns
the socket and the gateway dials it, so a restarted simulator can be re-dialled
(``SimGatewayBody.reattach``) and the gateway re-issues its claim loop up to its ``restart_budget``::

    python -m cosmos_framework.posttrain.roles.env.sim_supervisor --socket /dev/shm/sim-cell0.sock \\
        --sim-module cosmos_framework.posttrain.roles.env.sim_server --sim-listen --max-restarts 3

What it does:

- **Owns the session identity.** Every simulator it spawns reports one session id and an increasing
  generation (``embodied/wire.py::session_identity``).
- **Restarts a crashed simulator,** up to ``--max-restarts``. A clean exit (code 0, the gateway
  closed the session) is never restarted.
- **Stops restarting a card that cannot work.** A generation shorter than ``--unproductive-s`` did
  no useful work; ``--max-unproductive`` of them in a row end the supervisor, because each restart
  claims another unit and completes none.
- **Signals the whole process group** whenever a simulator exits, on SIGTERM/SIGINT, and when its
  own parent goes away, so helper processes the engine spawned do not keep holding the GPU.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from typing import Sequence

from cosmos_framework.posttrain.embodied.wire import GENERATION_ENV, PARENT_POLL_S, SESSION_ID_ENV, group_alive

#: Grace after each signal when tearing the simulator's group down.
TERM_GRACE_S = 30.0
#: Exit code when the supervisor's own parent went away, distinct from any simulator code.
EXIT_ORPHANED = 4
#: A healthy B1K generation lives ~600 s; a card that cannot start the renderer dies in ~30 s.
UNPRODUCTIVE_GENERATION_S = 120.0
MAX_UNPRODUCTIVE_GENERATIONS = 3


class SimSupervisor:
    """One simulator process at a time, across restarts, under one session."""

    def __init__(
        self,
        socket_path: str,
        sim_module: str,
        *,
        sim_python: str | None = None,
        sim_listen: bool = False,
        max_restarts: int = 0,
        session_id: str | None = None,
        unproductive_s: float = UNPRODUCTIVE_GENERATION_S,
        max_unproductive: int = MAX_UNPRODUCTIVE_GENERATIONS,
        term_grace_s: float = TERM_GRACE_S,
    ) -> None:
        self.socket_path = socket_path
        self.sim_module = sim_module
        self.sim_python = sim_python or sys.executable
        self.sim_listen = bool(sim_listen)
        self.max_restarts = int(max_restarts)
        self.unproductive_s = float(unproductive_s)
        self.max_unproductive = int(max_unproductive)
        self.term_grace_s = float(term_grace_s)
        self.session_id = session_id or os.environ.get(SESSION_ID_ENV, "").strip() or f"sess-{uuid.uuid4().hex[:12]}"
        self.generation = 0
        self._unproductive = 0
        self._proc: subprocess.Popen | None = None
        self._stopping = False

    def spawn(self) -> subprocess.Popen:
        """Start one simulator in its own process group, so the whole tree can be signalled."""
        argv = [self.sim_python, "-u", "-m", self.sim_module, "--socket", self.socket_path]
        if self.sim_listen:
            argv.append("--listen")
        env = {**os.environ, SESSION_ID_ENV: self.session_id, GENERATION_ENV: str(self.generation)}
        self._proc = subprocess.Popen(argv, env=env, start_new_session=True)
        print(
            f"[supervisor] simulator pid={self._proc.pid} session={self.session_id} generation={self.generation}",
            flush=True,
        )
        return self._proc

    def terminate_tree(self, sig: int = signal.SIGTERM) -> None:
        """Signal the simulator's process group, escalating to SIGKILL once. Safe to repeat.

        Reaps with ``waitpid`` rather than ``Popen.wait``: callers include a signal handler that
        interrupted ``Popen.wait`` on the main thread, whose lock is not reentrant, and an
        unreaped zombie would keep the group "alive" for the whole grace period.
        """
        if self._proc is None:
            return
        pgid = self._proc.pid
        for signum in (sig, signal.SIGKILL):
            try:
                os.killpg(pgid, signum)
            except (ProcessLookupError, PermissionError):
                return
            deadline = time.monotonic() + self.term_grace_s
            while time.monotonic() < deadline:
                try:
                    while os.waitpid(-pgid, os.WNOHANG)[0] != 0:
                        pass
                except ChildProcessError:
                    pass
                if not group_alive(pgid):
                    return
                time.sleep(0.05)

    def watch_parent(self, poll_s: float = PARENT_POLL_S) -> None:
        """Take the simulator's group down and exit when this process is orphaned."""
        original = os.getppid()

        def poll() -> None:
            while os.getppid() == original:
                time.sleep(poll_s)
            print(f"[supervisor] parent {original} is gone; stopping the simulator group", flush=True)
            self._stopping = True
            self.terminate_tree()
            os._exit(EXIT_ORPHANED)

        threading.Thread(target=poll, name="supervisor-orphan-watchdog", daemon=True).start()

    def install_signal_handlers(self) -> None:
        def handler(signum, _frame):
            self._stopping = True
            self.terminate_tree(signum)
            os._exit(128 + signum)

        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, handler)

    def run(self) -> int:
        """Spawn, wait and restart until a clean exit or a stop condition. Returns the last exit code."""
        while True:
            started = time.monotonic()
            code = self.spawn().wait()
            lived = time.monotonic() - started
            if self._stopping:  # the orphan watchdog's teardown dies with this process, so finish it here
                self.terminate_tree()
                return code
            # Waiting reaped only the leader; engine helpers in its group may still hold the card.
            if code == 0 or not self._may_restart(code, lived):
                self.terminate_tree()
                return code
            self.terminate_tree(signal.SIGKILL)
            self.generation += 1
            print(f"[supervisor] exit={code}; restarting as generation {self.generation}", flush=True)

    def _may_restart(self, code: int, lived: float) -> bool:
        # The exit code cannot tell a dead card from a long productive life; the lifetime can.
        self._unproductive = self._unproductive + 1 if lived < self.unproductive_s else 0
        if self._unproductive >= self.max_unproductive:
            print(
                f"[supervisor] exit={code} after {lived:.0f}s: {self._unproductive} generations in a row "
                f"lived under {self.unproductive_s:.0f}s; not restarting",
                flush=True,
            )
            return False
        if self.generation >= self.max_restarts:
            print(f"[supervisor] exit={code}; restart budget {self.max_restarts} spent", flush=True)
            return False
        return True


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--socket", required=True, help="AF_UNIX rendezvous path")
    ap.add_argument("--sim-module", required=True, help="module each generation runs as `python -m`")
    ap.add_argument("--sim-python", default=None, help="the simulator's interpreter; defaults to this one")
    ap.add_argument(
        "--sim-listen",
        action="store_true",
        help="the simulator binds the socket and the gateway dials it (gateway rendezvous='connect')",
    )
    ap.add_argument(
        "--max-restarts",
        type=int,
        default=0,
        help="raise together with the gateway's restart_budget: a restarted simulator nobody re-dials is idle",
    )
    ap.add_argument("--unproductive-s", type=float, default=UNPRODUCTIVE_GENERATION_S)
    ap.add_argument("--max-unproductive", type=int, default=MAX_UNPRODUCTIVE_GENERATIONS)
    ap.add_argument("--term-grace-s", type=float, default=TERM_GRACE_S)
    args = ap.parse_args(argv)

    sup = SimSupervisor(
        args.socket,
        args.sim_module,
        sim_python=args.sim_python,
        sim_listen=args.sim_listen,
        max_restarts=args.max_restarts,
        unproductive_s=args.unproductive_s,
        max_unproductive=args.max_unproductive,
        term_grace_s=args.term_grace_s,
    )
    sup.install_signal_handlers()
    sup.watch_parent()
    return sup.run()


if __name__ == "__main__":
    sys.exit(main())

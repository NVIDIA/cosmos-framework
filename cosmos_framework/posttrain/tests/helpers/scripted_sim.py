# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A stand-in simulator process for supervisor tests: logs its identity, then exits as scripted.

Environment: ``SCRIPTED_SIM_LOG`` (append ``<session> <generation>`` per start), ``SCRIPTED_SIM_EXITS``
(comma-separated exit codes, one per generation; the last repeats) and ``SCRIPTED_SIM_SLEEP_S``.
With ``SCRIPTED_SIM_GRANDCHILD`` set it first starts a long-sleeping child in its process group,
which ignores SIGTERM when ``SCRIPTED_SIM_GRANDCHILD_IGNORES_TERM`` is set.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

from cosmos_framework.posttrain.embodied.wire import GENERATION_ENV, SESSION_ID_ENV


def main() -> int:
    generation = int(os.environ[GENERATION_ENV])
    with open(os.environ["SCRIPTED_SIM_LOG"], "a") as log:
        log.write(f"{os.environ[SESSION_ID_ENV]} {generation} {os.getpid()}\n")
    if os.environ.get("SCRIPTED_SIM_GRANDCHILD"):
        ignore = (
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            if os.environ.get("SCRIPTED_SIM_GRANDCHILD_IGNORES_TERM")
            else ""
        )
        child = subprocess.Popen([sys.executable, "-c", f"import signal, time; {ignore}time.sleep(600)"])
        with open(os.environ["SCRIPTED_SIM_GRANDCHILD"], "w") as f:
            f.write(str(child.pid))
    time.sleep(float(os.environ.get("SCRIPTED_SIM_SLEEP_S", "0")))
    exits = [int(c) for c in os.environ["SCRIPTED_SIM_EXITS"].split(",")]
    return exits[min(generation, len(exits) - 1)]


if __name__ == "__main__":
    sys.exit(main())

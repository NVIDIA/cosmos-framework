# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import logging
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Command:
    executable: list[str]
    arguments: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    terminate_timeout_secs: float = 10
    _process: subprocess.Popen | None = field(default=None, init=False, repr=False)

    def __repr__(self) -> str:
        """Render the command as a readable, shell-quoted script."""
        argv = self._argv()
        lines = []
        if self.environment:
            lines.append(
                "env "
                + " ".join(shlex.quote(f"{key}={value}") for key, value in self.environment.items())
            )
        lines.append(shlex.join(argv[: len(self.executable)]))
        for token in argv[len(self.executable) :]:
            if token.startswith("--"):
                lines.append(shlex.quote(token))
            else:
                lines[-1] += " " + shlex.quote(token)
        return " \\\n    ".join(lines)

    def launch(self) -> None:
        """Start the process without waiting for it."""
        if self._process is not None and self._process.poll() is None:
            raise RuntimeError(
                f"Process {self._process.pid} is still running: {self._process.args}"
            )
        argv = self._argv()
        logger.info("Starting: %s", shlex.join(self.executable))
        # Keep buffered parent output ahead of the child's output.
        sys.stdout.flush()
        sys.stderr.flush()
        self._process = subprocess.Popen(argv, env={**os.environ, **self.environment})

    def poll(self) -> int | None:
        """The exit code once the process has exited, otherwise None."""
        if self._process is None:
            raise RuntimeError(f"Process was never launched: {self.executable}")
        return self._process.poll()

    def terminate(self) -> None:
        """Send SIGTERM if running, escalating to SIGKILL after a timeout."""
        if self._process is None or self._process.poll() is not None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=self.terminate_timeout_secs)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def _argv(self) -> list[str]:
        """Render boolean flags and JSON structures; omit unresolved optional values."""
        argv = list(self.executable)
        for name, value in self.arguments.items():
            if value is None:
                continue
            flag = name.replace("_", "-")
            if isinstance(value, bool):
                argv.append(f"--{flag}" if value else f"--no-{flag}")
            elif isinstance(value, (dict, list, tuple)):
                argv += [f"--{flag}", json.dumps(value, separators=(",", ":"))]
            else:
                argv += [f"--{flag}", str(value)]
        return argv

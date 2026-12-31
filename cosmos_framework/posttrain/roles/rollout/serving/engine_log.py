# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""vLLM writes to a private node-local file. Only the copier touches the shared log."""

from __future__ import annotations

import json
import os
import select
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from subprocess import Popen as Copier

_CHUNK = 512 * 1024
_INTERVAL = 3.0


def _mirror(local: Path, remote: Path, metadata: str) -> int:
    """Drain on stdin EOF. A stalled open, write, fsync or close can only block this process."""
    marker = remote.with_suffix(".log.local.json")
    base = None
    offset = 0
    stopping = False
    with local.open("rb", buffering=0) as src:
        while True:
            try:
                if metadata:
                    with suppress(OSError):
                        tmp = marker.with_suffix(f".{os.getpid()}.tmp")
                        tmp.write_text(metadata)
                        tmp.replace(marker)
                        metadata = ""
                size = os.fstat(src.fileno()).st_size
                if base is None or offset < size:
                    fd = os.open(remote, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
                    try:
                        if base is None:
                            base = os.fstat(fd).st_size
                        # Retry unacknowledged bytes at the same position, even after a partial write.
                        pos = offset
                        while pos < size:
                            data = os.pread(src.fileno(), min(size - pos, _CHUNK), pos)
                            if not data:
                                raise OSError("Local engine log truncated")
                            n = os.pwrite(fd, data, base + pos)
                            if n <= 0:
                                raise OSError("No progress copying engine log")
                            pos += n
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                    offset = size
                if stopping:
                    return 0
            except OSError:
                if stopping:
                    return 1
            # This pipe carries only a shutdown signal, never vLLM output.
            stopping = bool(select.select([0], [], [], _INTERVAL)[0])


class EngineLog:
    def __init__(self, remote: Path) -> None:
        self.remote = remote
        self.local = Path(tempfile.mkdtemp(prefix="posttrain-vllm-", dir="/var/tmp")) / remote.name
        self.copier: subprocess.Popen | None = None
        self.metadata: dict[str, object] = {}

    def spawn(self, command: list[str], env: dict[str, str]) -> subprocess.Popen:
        with self.local.open("xb", buffering=0) as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        self.metadata = dict(host=socket.gethostname(), pid=process.pid, local=str(self.local))
        for fd in (1, 2):
            with suppress(OSError):
                self.metadata[f"fd{fd}"] = os.readlink(f"/proc/{process.pid}/fd/{fd}")
        return process

    def start_copy(self) -> None:
        # A dedicated interpreter keeps shared-filesystem I/O out of the engine and its supervisor.
        self.copier = Copier(
            [sys.executable, "-I", "-S", "-B", __file__, str(self.local), str(self.remote), json.dumps(self.metadata)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def close_engine_logs(logs: list[EngineLog], grace: float = 3.0) -> None:
    """Signal all copiers after the engines stop. Retain unsynced logs on the node."""
    deadline = time.monotonic() + grace
    for log in logs:
        if log.copier is not None and log.copier.stdin is not None:
            log.copier.stdin.close()
    for log in logs:
        child = log.copier
        if child is None:
            continue
        try:
            rc = child.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            # A process in uninterruptible Lustre I/O cannot be reaped until the kernel returns.
            # Never follow kill with an unbounded wait or touch the remote log in this process.
            with suppress(ProcessLookupError):
                child.kill()
            child.poll()
            continue
        if rc == 0:
            with suppress(OSError):
                log.local.unlink()
                log.local.parent.rmdir()


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(_mirror(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local ports and simulated GPU discovery for simulator pool tests."""

import os
import socket
import sys
from pathlib import Path

import pytest

_handed_out = 0  # ports this test process has given out; each call moves on, so that two calls never overlap


def free_ports(count: int) -> int:
    """Return the first of `count` consecutive ports that are free now and that no other call was given."""
    global _handed_out
    base = 21000 + 1000 * int(os.environ.get("PYTEST_XDIST_WORKER", "gw0")[2:])  # a range of its own per process
    for _ in range(1000):
        first = base + _handed_out % 900
        _handed_out += count
        sockets = []
        try:
            for port in range(first, first + count):
                sockets.append(socket.socket())
                sockets[-1].bind(("0.0.0.0", port))
            return first
        except OSError:
            continue
        finally:
            for one in sockets:
                one.close()
    raise RuntimeError("no free ports")


def fake_nvidia_smi(directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Put an `nvidia-smi` on the path that reports two GPUs, the second without its numbers."""
    smi = directory / "nvidia-smi"
    # Some NVIDIA containers wrap /bin/sh and query nvidia-smi at startup.
    # Use this interpreter directly so starting the stub cannot invoke itself through the shell.
    smi.write_text(
        f"#!{sys.executable} -I\n"
        "import sys\n"
        "queries = {\n"
        "    '--query-gpu=index,uuid': '0, GPU-a\\n1, GPU-b',\n"
        "    '--query-gpu=index,memory.total': '0, 81920\\n1, [N/A]',\n"
        "    '--query-gpu=index,memory.used,utilization.gpu': '0, 9100, 64\\n1, [N/A], [N/A]',\n"
        "}\n"
        "if not sys.argv[1:] or sys.argv[1] not in queries:\n"
        "    sys.exit(1)\n"
        "print(queries[sys.argv[1]])\n"
    )
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(directory) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

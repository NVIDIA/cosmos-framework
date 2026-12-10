# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Install torchcodec when the training container image omits it."""

from __future__ import annotations

import fcntl
import importlib.util
import logging
import os
import socket
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

TORCHCODEC_PIP_ARGS = [
    "install",
    "--no-cache-dir",
    "--force-reinstall",
    "--no-deps",
    "torchcodec==0.10.0+cu129",
    "--index-url",
    "https://download.pytorch.org/whl/cu129",
]


def _torchcodec_installed() -> bool:
    return importlib.util.find_spec("torchcodec") is not None


def _node_lock_path() -> Path:
    node_id = os.environ.get("SLURM_NODEID") or socket.gethostname()
    return Path("/tmp") / f"torchcodec_install.{node_id}.lock"


def ensure_torchcodec() -> None:
    """Install torchcodec on this node if it is missing.

    Every distributed rank calls this before training starts. A per-node file lock
    ensures only one rank runs ``pip install`` while peers on the same node wait.
    """
    if _torchcodec_installed():
        return

    lock_path = _node_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if _torchcodec_installed():
                logger.info("torchcodec was installed by another rank on this node")
                return

            rank = os.environ.get("RANK", os.environ.get("SLURM_PROCID", "?"))
            logger.info("Installing torchcodec (rank=%s, node lock=%s)", rank, lock_path)
            subprocess.run(
                [sys.executable, "-m", "pip", *TORCHCODEC_PIP_ARGS],
                check=True,
            )
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    if not _torchcodec_installed():
        raise RuntimeError("torchcodec install completed but the package is still not importable")

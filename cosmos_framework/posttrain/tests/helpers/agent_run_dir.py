# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A writable agent run directory outside /tmp (test fixture).

An agent run directory may not live under /tmp (``AgentTrainingConfig`` refuses it), and pytest's ``tmp_path`` does on
CI. A test whose code writes into the run directory gets one under posttrain's git-ignored ``outputs/``.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "test-agent-runs"


@contextmanager
def agent_run_dir() -> Iterator[Path]:
    """A new empty directory, removed with everything in it on exit."""
    path = ROOT / uuid4().hex
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Where a scoring run can execute: this machine or the training cluster.

``local`` and ``training-cluster`` run the identical scoring steps (:mod:`phases`); only where they run differs.
``auto`` picks the training cluster when it reports free nodes, else local.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping, Sequence


class Backend(str, enum.Enum):
    LOCAL = "local"
    TRAINING_CLUSTER = "training-cluster"
    AUTO = "auto"


# What ``auto`` tries, in order.
AUTO_ORDER = (Backend.TRAINING_CLUSTER, Backend.LOCAL)


class BackendUnavailable(RuntimeError):
    """The requested backend cannot run this job (and ``auto`` found no other)."""


def select_backend(requested: Backend, free_nodes: Mapping[Backend, Callable[[], int]] | None = None) -> Backend:
    """The backend to run on.

    ``free_nodes`` maps a backend to a callable returning its free capacity (nodes). ``auto`` takes a remote backend only
    when its probe reports free nodes (no probe: it cannot know, so it moves on); local is always available. An explicit request is honoured or refused, never
    replaced.
    """
    probes = dict(free_nodes or {})
    if requested is not Backend.AUTO:
        return requested
    for backend in AUTO_ORDER:
        probe = probes.get(backend)
        if backend is Backend.LOCAL or (probe is not None and probe() > 0):
            return backend
    raise BackendUnavailable("no backend available")  # unreachable: local is always last


def parse_free_nodes_output(text: str) -> int:
    """A capacity command prints one integer (free nodes); anything else counts as no capacity."""
    words: Sequence[str] = text.split()
    return int(words[0]) if len(words) == 1 and words[0].isdigit() else 0

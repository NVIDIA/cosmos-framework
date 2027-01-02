# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Whether the code running now is the forward of a training step.

Per-step statistics (an expert-parallel dispatch's dropped rows) are counted on that forward and never again
when backward re-runs it. A module that runs its training forward without recording a graph says so with
:func:`training_forward_without_grad`.

Imports torch only: model code enters the scope, and must not import the transports that read it.
"""

import contextlib
from collections.abc import Iterator

import torch

# Whether a forward that records no graph counts as a training forward (set by the scope below).
_WITHOUT_GRAD: bool = False


@contextlib.contextmanager
def training_forward_without_grad() -> Iterator[None]:
    """Count the forward run inside as a training forward although it records no graph.

    For a training forward that runs without grad and is replayed with it in backward: it belongs to a training
    step, but neither the grad-enabled rule nor its replay (inside backward, never counted) would count it.
    """
    global _WITHOUT_GRAD
    previous, _WITHOUT_GRAD = _WITHOUT_GRAD, True
    try:
        yield
    finally:
        _WITHOUT_GRAD = previous


def is_training_forward() -> bool:
    """Whether the code running now belongs to the forward of a training step.

    It records a graph, or runs inside :func:`training_forward_without_grad`; and it is not inside backward, where
    an activation-checkpoint recompute or a replay re-runs the forward and would count it again. Validation and
    in-training sampling run without grad and belong to no training step.
    """
    return (torch.is_grad_enabled() or _WITHOUT_GRAD) and torch._C._current_graph_task_id() == -1

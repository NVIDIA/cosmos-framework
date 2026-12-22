# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Submission policy for fixed-allocation NVRX worker restarts."""

import shlex
from dataclasses import dataclass

NVRX_RUNTIME_MODULE: str = "cosmos_framework.runtime.launch.nvrx_runtime"


def validate_segment_size(nodes: int, segment_size: int) -> None:
    """Reject incomplete node segments before staging or starting NVRX."""
    if segment_size < 1:
        raise ValueError("NVRX segment size must be positive")
    if nodes % segment_size:
        raise ValueError(f"NVRX node count ({nodes}) must be divisible by segment size ({segment_size})")


@dataclass(frozen=True)
class NvrxConfig:
    """Worker-exit recovery only; no spares, hang monitoring, or outer resubmission."""

    max_restarts: int = 3
    rendezvous_port: int = 29400
    rendezvous_timeout: int = 1200

    def __post_init__(self) -> None:
        if self.max_restarts < 1:
            raise ValueError("NVRX max_restarts must be positive")
        if not 1 <= self.rendezvous_port <= 65535:
            raise ValueError("NVRX rendezvous_port must be between 1 and 65535")
        if self.rendezvous_timeout < 1:
            raise ValueError("NVRX rendezvous_timeout must be positive")

    def wrap_command(self, command: str, *, nodes: int, workers_per_node: int, segment_size: int = 1) -> str:
        """Wrap the worker argv once; Slurm runs this supervisor on each node."""
        if nodes < 1 or workers_per_node < 1:
            raise ValueError("NVRX requires positive node and worker counts")
        validate_segment_size(nodes, segment_size)
        worker_command = shlex.split(command)
        if not worker_command:
            raise ValueError("NVRX requires a training command")
        return shlex.join(
            [
                "python",
                "-m",
                NVRX_RUNTIME_MODULE,
                "--nodes",
                str(nodes),
                "--workers-per-node",
                str(workers_per_node),
                "--segment-size",
                str(segment_size),
                "--max-restarts",
                str(self.max_restarts),
                "--rendezvous-port",
                str(self.rendezvous_port),
                "--rendezvous-timeout",
                str(self.rendezvous_timeout),
                "--",
                *worker_command,
            ]
        )

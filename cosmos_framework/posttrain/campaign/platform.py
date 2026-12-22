# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The job platform a fleet runs collection workers on, as a protocol.

A fleet only lists, creates and stops one-GPU jobs by name. ``utils/lepton_platform.py`` implements
it for Lepton; tests use an in-memory platform.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, Sequence


class Phase(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    #: Finished, failed or stopped: the job no longer holds a GPU.
    ENDED = "ended"
    #: A state the adapter does not recognise. Counted as holding a GPU, because under-counting
    #: oversubscribes a shared reservation.
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Job:
    name: str
    phase: Phase
    #: Ended with a failure, so its log is worth classifying.
    failed: bool = False


class PlatformUnavailable(RuntimeError):
    """The platform could not be read completely. A fleet acts on nothing in that poll."""


class JobPlatform(Protocol):
    def list_jobs(self, prefix: str) -> list[Job]:
        """Every job whose name starts with ``prefix``. Complete, or raise :class:`PlatformUnavailable`."""

    def create_job(self, name: str, *, nodes: Sequence[str] | None = None) -> None:
        """Submit one worker named ``name``, on one of ``nodes`` when given. Raises when refused."""

    def cancel_job(self, name: str) -> None:
        """Stop ``name``. Its log stays readable."""

    def job_log(self, name: str) -> str | None:
        """The tail of ``name``'s log, or ``None`` when the platform no longer has it."""

    def list_nodes(self) -> list[str]:
        """The node ids a job can be placed on."""

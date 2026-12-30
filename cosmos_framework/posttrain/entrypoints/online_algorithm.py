# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Algorithm-owned seams in the shared synchronous online runner."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cosmos_framework.posttrain.control.loop.mopd import TeacherPool
    from cosmos_framework.posttrain.control.manifest import Manifest
    from cosmos_framework.posttrain.control.placement import DeviceGroup
    from cosmos_framework.posttrain.workers.worker_group import WorkerGroup


@dataclass(frozen=True)
class OnlineAlgorithmHooks:
    """Serializable module-level factories; no registry or second training loop.

    Collection continues to consume the existing stamped group-spread gate and
    typed bounded-refill config. These hooks only replace algorithm semantics,
    not placement, transports, checkpointing, or worker ownership.
    """

    build_reward_annotators: Callable[[Any, Any, str], tuple[Any, ...]]
    validate_backend: Callable[..., None]
    validate_run_config: Callable[[Any, Any], None] | None = None


@dataclass(frozen=True)
class OnlineTeacherStage:
    """Driver-only extension joining teacher signals and rewards before whole-batch replay.

    Independent teachers may score completed responses while the same draw is still running.
    ``attach`` adds the teacher groups to the student's declarations before binding. The online
    runner retains ownership of placement, service startup, weight publication and cleanup.
    """

    manifest: Callable[..., Manifest]
    attach: Callable[[Any, str, list[str], dict[str, WorkerGroup], list[DeviceGroup]], TeacherPool]
    replay_profile: str

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Module-scoped local Ray runtime helper for CPU integration tests.

Reusing one local Ray instance across compatible tests inside a module avoids paying 10-12s of
cluster bootstrap/teardown per test while keeping test-owned actors isolated via per-case cleanup.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import ray


def ensure_local_ray(*, num_cpus: int = 6, temp_dir: str = "/tmp/rcray") -> None:
    """Start a local CPU Ray runtime once if none is active."""
    if not ray.is_initialized():
        ray.init(
            address="local",
            ignore_reinit_error=True,
            num_cpus=num_cpus,
            include_dashboard=False,
            log_to_driver=False,
            _temp_dir=temp_dir,
        )


def kill_actors(actors: Iterable[Any]) -> None:
    """Best-effort termination of actors created by one test case."""
    for actor in actors:
        if actor is None:
            continue
        try:
            ray.kill(actor, no_restart=True)
        except Exception:
            pass


def kill_ray_resources(*items: Any) -> None:
    """Terminate Ray actors held by hosts, grid dicts, GridBackends, or bound WorkerGroups."""
    actors: list[Any] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, dict):
            for value in item.values():
                if isinstance(value, tuple) and len(value) == 2:
                    actors.append(value[1])
                else:
                    actors.append(value)
        elif hasattr(item, "actors") and isinstance(item.actors, dict):
            actors.extend(item.actors.values())
        elif hasattr(item, "_backend") and item._backend is not None and hasattr(item._backend, "actors"):
            actors.extend(item._backend.actors.values())
        else:
            actors.append(item)
    kill_actors(actors)


@contextmanager
def module_ray_runtime(*, num_cpus: int = 6, temp_dir: str = "/tmp/rcray") -> Iterator[None]:
    """Own a module-scoped local Ray runtime and shut it down cleanly on module exit."""
    if ray.is_initialized():
        ray.shutdown()
    ensure_local_ray(num_cpus=num_cpus, temp_dir=temp_dir)
    try:
        yield
    finally:
        if ray.is_initialized():
            ray.shutdown()

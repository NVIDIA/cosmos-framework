# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Planning a campaign: tasks x instances -> content-addressed :class:`WorkUnit` s.

``unit_id`` digests the unit's scenario and episodes, so every worker that plans from the same
config computes the same ids, and a shared work plane can use them as claim keys. Anything that
feeds the scenario -- ``max_steps`` in particular -- must therefore come from the config, never
from a file a worker may or may not be able to read.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from cosmos_framework.posttrain.embodied.unit import EpisodeKey, WorkUnit


def plan_units(
    *,
    suite: str,
    tasks: Iterable[str],
    instances: Sequence[int] | Mapping[str, Sequence[int]],
    seed: int,
    max_steps: int | Mapping[str, int],
    num_envs: int | Mapping[str, int] = 1,
    episodes_per_scene: int = 1,
    seconds_per_step: float = 0.06,
    scene_build_minutes: float = 1.5,
    scenario: Mapping[str, Any] | None = None,
) -> list[WorkUnit]:
    """One unit per ``num_envs * episodes_per_scene`` instances of a task, in the given order.

    A unit is one scene build: ``episodes_per_scene`` turns of ``num_envs`` lockstep lanes.
    ``instances``, ``max_steps`` and ``num_envs`` are either shared by every task or given per
    task; a task missing from a per-task mapping raises rather than planning nothing. ``scenario`` adds
    backend keys to every unit (and so to its id). ``est_minutes`` is a packing and wall-budget
    estimate: the scene build plus the longest lane of each turn.
    """
    if episodes_per_scene < 1:
        raise ValueError(f"episodes_per_scene must be >= 1, got {episodes_per_scene}")
    units = []
    for task in tasks:
        lanes = int(num_envs[task] if isinstance(num_envs, Mapping) else num_envs)
        if lanes < 1:
            raise ValueError(f"{task}: num_envs must be >= 1, got {lanes}")
        ids = [int(i) for i in (instances[task] if isinstance(instances, Mapping) else instances)]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{task}: duplicate instance ids in the plan")
        steps = int(max_steps[task] if isinstance(max_steps, Mapping) else max_steps)
        if steps < 1:
            raise ValueError(f"{task}: max_steps must be >= 1, got {steps}")
        per_unit = lanes * episodes_per_scene
        for start in range(0, len(ids), per_unit):
            chunk = ids[start : start + per_unit]
            units.append(
                WorkUnit.make(
                    suite=suite,
                    scenario={
                        **dict(scenario or {}),
                        "task": task,
                        "seed": seed,
                        "num_envs": min(lanes, len(chunk)),
                        "episodes_per_scene": episodes_per_scene,
                        "max_steps": steps,
                    },
                    episodes=tuple(EpisodeKey(suite=suite, task=task, instance=i, seed=seed) for i in chunk),
                    est_minutes=scene_build_minutes + episodes_per_scene * steps * seconds_per_step / 60.0,
                )
            )
    return units


def describe_plan(units: Sequence[WorkUnit], workers: int) -> str:
    """One line: plan size and the ideal makespan over ``workers`` pulling from one source."""
    episodes = sum(len(u.episodes) for u in units)
    minutes = sum(u.est_minutes for u in units)
    return (
        f"{len(units)} units / {episodes} episodes, {minutes:.0f} predicted min; "
        f"{workers} worker(s) -> ideal makespan {minutes / max(workers, 1):.0f} min"
    )

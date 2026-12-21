# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Lightweight case planning; does not import LIBERO, MuJoCo or model libraries."""

from __future__ import annotations

from collections import defaultdict
from typing import Literal, Sequence

from cosmos_framework.posttrain.embodied.sims.libero.protocol import LiberoCase, execution_protocol
from cosmos_framework.posttrain.embodied.unit import EpisodeKey, WorkUnit


def build_evaluation_cases(
    *, suite: str, tasks: Sequence[int] | Literal["all"], init_state_ids: Sequence[int]
) -> list[LiberoCase]:
    selected = range(10) if tasks == "all" else tasks
    return [LiberoCase(task, state, suite) for task in selected for state in init_state_ids]


def build_work_units(
    cases: Sequence[LiberoCase],
    *,
    seed: int,
    execution_profile: str,
    n_lanes: int = 1,
    episodes_per_unit: int | None = None,
) -> list[WorkUnit]:
    """Group cases by task so one worker can reuse a loaded scene across initial states.

    ``n_lanes`` limits concurrent environments; ``episodes_per_unit`` limits the total
    episodes assigned per work unit (None keeps each task together). ``execution_profile``
    selects the benchmark's step budget and action cadence; ``seed`` controls environment RNG.
    """
    if not cases or len(set(cases)) != len(cases) or n_lanes < 1:
        raise ValueError("LIBERO needs distinct cases and positive n_lanes")
    groups: dict[tuple[str, int], list[LiberoCase]] = defaultdict(list)
    for case in cases:
        groups[case.suite, case.task_id].append(case)
    if episodes_per_unit is not None and episodes_per_unit < 1:
        raise ValueError("episodes_per_unit must be positive")
    batches = [
        (group, cases[offset : offset + (episodes_per_unit or len(cases))])
        for group, cases in sorted(groups.items())
        for offset in range(0, len(cases), episodes_per_unit or len(cases))
    ]
    result = []
    for (suite, task_id), selected in batches:
        protocol = execution_protocol(suite, execution_profile)
        task = f"task_{task_id}"
        result.append(
            WorkUnit.make(
                suite=suite,
                scenario={
                    "task": task,
                    "task_id": task_id,
                    "max_steps": protocol.max_episode_steps,
                    "num_envs": n_lanes,
                    "action_horizon": protocol.execution_horizon,
                    "execution_profile": execution_profile,
                },
                episodes=[EpisodeKey(suite, task, case.init_state_id, seed) for case in selected],
                est_minutes=len(selected) * protocol.max_episode_steps / 1200,
            )
        )
    return result

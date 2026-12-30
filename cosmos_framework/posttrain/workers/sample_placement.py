# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Static sample placement for synchronous native GRPO, realized on the rollout generate edge.

``generate_spread`` is the ``Placement`` realizer of the ``("rollout", "generate", "prompts")`` edge
(``roles/core/dispatch.py``): the grid calls it with a ``ReplicaLanes`` view of the rollout group when the
call passes ``chunk_size``/``version``. The pure assignment policy is ``roles/rollout/chunks.py::plan_spread``.
"""

from __future__ import annotations

from typing import Any, cast

import ray

from cosmos_framework.posttrain.roles.rollout.chunks import plan_spread
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, Dispatched, ReplicaLanes


@ray.remote(num_cpus=0)
def _index_prompts(prompts: list[ObsBundle]) -> list[tuple[str, Any]]:
    # Only ids and object references go through the driver. The ordinary bulk codec has
    # already externalized the source's media. Each chunk/lane consumes its own reader.
    return [(obs.id, ray.put(obs)) for obs in prompts]


@ray.remote(num_cpus=0)
def _split_by_source(
    counts: list[int], rows: list[Trajectory], *tp_followers: list[Trajectory]
) -> list[list[Trajectory]]:
    # Ray resolves follower receipts before routing any rows. Only the TP leader emits payloads.
    if any(tp_followers) or len(rows) != sum(counts):
        raise RuntimeError("unexpected engine result for static rollout assignment")
    parts = []
    offset = 0
    for count in counts:
        parts.append(rows[offset : offset + count])
        offset += count
    return parts


@ray.remote(num_cpus=0)
def _assemble(ids: list[str], group: int, version: int, *parts: list[Trajectory]) -> list[Trajectory]:
    by_id = {row.id: row for part in parts for row in part}
    if sum(map(len, parts)) != len(ids) * group or len(by_id) != len(ids) * group:
        raise ValueError("incomplete or duplicate samples in static rollout")
    ordered = []
    for prompt_id in ids:
        for index in range(group):
            row = by_id[f"{prompt_id}_k{index}"]
            if row.group_id != prompt_id or row.transitions[0].policy_info["weight_version"] != version:
                raise ValueError(f"unexpected prompt group or policy version for {row.id}")
            ordered.append(row)
    return ordered


def generate_spread(
    lanes: ReplicaLanes,
    prompts: Any,
    group: int = 8,
    *,
    chunk_size: int | None = 0,
    version: int | None = None,
    **knobs: Any,
) -> CollectiveHandle | None:
    """Assign the entire draw, submit one batch per engine and restore source-cell order for scoring.

    Args:
        lanes: the rollout group's execution replicas (engines) and their TP rank lanes.
        prompts: the raw ``prompts`` call argument; spread needs an ``(engines, 1)`` producer handle.
        group: samples per prompt.
        chunk_size: ``None`` spreads each group evenly over the engines, ``> 0`` stripes it in ranges of
            that size, ``0`` keeps grouped generation.
        version: the policy weight version every engine must hold.
        **knobs: other ``generate`` kwargs; spread forwards none.

    Returns:
        A ``(engines, 1)`` handle of each source cell's rows in grouped order, or ``None`` when spread does
        not apply (single engine, ``group == 1``, ``chunk_size == 0`` or ``chunk_size >= group``) and the
        call keeps grouped ``generate`` on each cell.

    Raises:
        TypeError: ``knobs`` on a spread call, or ``prompts`` is not a ``CollectiveHandle``.
        ValueError: ``version`` is missing, the prompt cells are not one single-rank cell per engine, or a
            prompt id is empty or repeated.
    """
    engines, tp = lanes.shape
    if engines == 1 or group == 1 or chunk_size == 0 or (chunk_size is not None and chunk_size >= group):
        return None
    if knobs:
        raise TypeError(f"spread rollout placement forwards no generate knobs, got {sorted(knobs)}")
    if version is None:
        raise ValueError("spread rollout placement requires the policy weight version")
    if not isinstance(prompts, CollectiveHandle):
        raise TypeError(f"spread rollout placement needs per-cell prompt sources, got {type(prompts).__name__}")
    # A multi-rank producer is refused like grouped routing refuses it: spread reads rank 0 of each
    # engine's cell only, so it would silently miss the other ranks' data or failures.
    if tuple(prompts.shape) != (engines, 1):
        raise ValueError(
            "spread rollout placement needs one single-rank prompt source per engine: "
            f"prompt shape {tuple(prompts.shape)} != {(engines, 1)}"
        )
    sources = ray.get([_index_prompts.remote(prompts.ref_at(i, 0)) for i in range(engines)])
    plan = plan_spread(
        [[pid for pid, _ in indexed] for indexed in sources],
        group=group,
        engines=engines,
        chunk_size=chunk_size,
        version=version,
    )
    # Each range is one materialization on every TP lane.
    routed = [
        [Dispatched(refs=[ref], op="one", fn=None, index=0, n=1, readers=tp * len(plan.ranges)) for _, ref in indexed]
        for indexed in sources
    ]

    parts: list[list[Any]] = [[] for _ in sources]
    for engine, assigned in enumerate(plan.assignments):
        if assigned:
            refs = lanes.submit(
                engine,
                "generate_chunks",
                group,
                [chunk for *_, chunk in assigned],
                *[routed[source][position] for source, position, _ in assigned],
            )
            # The spread path runs only on multi-engine meshes. Each source gets its own Ray object.
            split = cast(
                list[ray.ObjectRef],
                _split_by_source.options(num_returns=engines).remote(list(plan.counts[engine]), *refs),
            )
            for source, count in enumerate(plan.counts[engine]):
                if count:
                    parts[source].append(split[source])
    results = {
        (source, 0): _assemble.remote([pid for pid, _ in indexed], group, version, *parts[source])
        for source, indexed in enumerate(sources)
    }
    return CollectiveHandle(results, (engines, 1), getter=ray.get)

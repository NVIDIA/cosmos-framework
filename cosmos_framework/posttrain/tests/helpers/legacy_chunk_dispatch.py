# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Frozen oracle of static sample placement for synchronous native GRPO (test-only).

Verbatim copy of ``a25a792ade5:cosmos_framework/posttrain/control/loop/chunk_dispatch.py`` and of the
``generate_draw`` gate in ``a25a792ade5:cosmos_framework/posttrain/entrypoints/grpo.py``, kept to pin the
rollout generate edge's spread placement to the behaviour it replaced. The one replica-local submit goes
through ``_submit_replica``, a verbatim copy of ``a25a792ade5``'s ``GridBackend.submit_replica`` body, so the
oracle depends on no API that spread placement changes.

FROZEN ORACLE: do not edit, except to track a test-only API it reads (``WorkerGroup`` / ``GridBackend``
attributes).
"""

from __future__ import annotations

from typing import Any, cast

import ray

from cosmos_framework.posttrain.roles.rollout.chunks import SampleChunk
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, Dispatched, WorkerGroup


@ray.remote(num_cpus=0)
def _index_prompts(prompts: list[ObsBundle]) -> list[tuple[str, Any]]:
    # Only ids and object references go through the driver. The ordinary bulk codec has
    # already externalized the source's media. Each chunk/lane consumes its own reader.
    return [(obs.id, ray.put(obs)) for obs in prompts]


def sample_ranges(group: int, engines: int, chunk_size: int | None) -> list[tuple[int, int]]:
    """Return (start, count) for each sibling range. Automatic placement uses every available engine."""
    if chunk_size is not None:
        return [(i, min(chunk_size, group - i)) for i in range(0, group, chunk_size)]
    lanes = min(group, engines)
    width, extra = divmod(group, lanes)
    return [(i * width + min(i, extra), width + int(i < extra)) for i in range(lanes)]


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


def _submit_replica(rollout: WorkerGroup, replica: int, method: str, args: tuple) -> list[Any]:
    """Run one call on all lanes of an engine and return the ordered Ray result references."""
    # Verbatim body of a25a792ade5's GridBackend.submit_replica (self -> backend, name -> rollout.name).
    backend: Any = rollout._backend
    name = rollout.name
    replicas, ranks = backend.wg_shapes.get(name, backend.shape)
    if not 0 <= replica < replicas:
        raise IndexError(f"replica {replica} outside {name} mesh of {replicas}")
    return [backend.actors[replica, k].invoke.remote(name, method, args, {}) for k in range(ranks)]


def generate_spread(
    rollout: WorkerGroup, prompts: CollectiveHandle, *, group: int, chunk_size: int | None, version: int
) -> CollectiveHandle:
    """Assign the entire draw, submit one batch per engine and restore source-cell order for scoring."""
    engines, tp = rollout.replicas, rollout.ranks
    sources = ray.get([_index_prompts.remote(prompts.ref_at(i, 0)) for i in range(engines)])
    ranges = sample_ranges(group, engines, chunk_size)
    chunks: list[list[SampleChunk]] = [[] for _ in range(engines)]
    inputs: list[list[Dispatched]] = [[] for _ in range(engines)]
    counts = [[0] * engines for _ in range(engines)]
    seen: set[str] = set()
    first = 0
    for source, indexed in enumerate(sources):
        for prompt_id, ref in indexed:
            if not prompt_id or prompt_id in seen:
                raise ValueError(f"expected a unique nonempty prompt id, got {prompt_id!r}")
            seen.add(prompt_id)
            routed = Dispatched(refs=[ref], op="one", fn=None, index=0, n=1, readers=tp * len(ranges))
            for i, (start, count) in enumerate(ranges):
                engine = (first + i) % engines
                chunks[engine].append(SampleChunk(prompt_id, start, count, version))
                inputs[engine].append(routed)
                counts[engine][source] += count
            # Rotate the larger/partial ranges as well when a prompt spans every engine.
            first = (first + (len(ranges) % engines or 1)) % engines

    parts: list[list[Any]] = [[] for _ in sources]
    for engine, batch in enumerate(chunks):
        if batch:
            refs = _submit_replica(rollout, engine, "generate_chunks", (group, batch, *inputs[engine]))
            # The spread path runs only on multi-engine meshes. Each source gets its own Ray object.
            split = cast(
                list[ray.ObjectRef], _split_by_source.options(num_returns=engines).remote(counts[engine], *refs)
            )
            for source, count in enumerate(counts[engine]):
                if count:
                    parts[source].append(split[source])
    results = {
        (source, 0): _assemble.remote([pid for pid, _ in indexed], group, version, *parts[source])
        for source, indexed in enumerate(sources)
    }
    return CollectiveHandle(results, (engines, 1), getter=ray.get)


def legacy_generate_draw(
    rollout: WorkerGroup,
    prompts: Any,
    *,
    group: int,
    chunk_size: int | None,
    version: int,
    data_replicas: int,
    backend: str = "ray",
    staleness: int = 0,
    algorithm: str = "grpo",
) -> Any:
    """``a25a792ade5`` ``grpo.py::generate_draw`` with its config reads turned into arguments."""
    # Grouped generation unless spread placement was opted into (None spreads evenly, >0 stripes);
    # rollout configs without the field keep the grouped default.
    size = chunk_size
    if (
        data_replicas == 1
        or group == 1
        or size == 0
        or (size is not None and size >= group)
        or backend != "ray"
        or staleness
        or algorithm != "grpo"
    ):
        return rollout.generate(prompts, group=group)

    return generate_spread(rollout, prompts, group=group, chunk_size=size, version=version)

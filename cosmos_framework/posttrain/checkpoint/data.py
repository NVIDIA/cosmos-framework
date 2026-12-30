# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Small per-data-replica snapshots, independent of the trainer's model-rank mesh."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from cosmos_framework.posttrain.utils.entry import replica_lead_values, resolve_all


def unpack_replica_states(component: Any) -> list[dict[str, Any]]:
    """Validate the existing multi-role data envelope before dispatching any restored state."""
    if not isinstance(component, dict) or type(component.get("version")) is not int or component["version"] != 1:
        raise RuntimeError("checkpoint is missing its versioned data component")
    count, states = component.get("replica_count"), component.get("states")
    if type(count) is not int or count < 1 or not isinstance(states, dict):
        raise RuntimeError("checkpoint has an invalid data component")
    if (
        any(type(key) is not int for key in states)
        or set(states) != set(range(count))
        or any(not isinstance(state, dict) for state in states.values())
    ):
        raise RuntimeError("checkpoint has invalid per-replica data states")
    return [states[index] for index in range(count)]


def snapshot_replica_states(data: Any, *, allow_unavailable: bool = False) -> dict[str, Any] | None:
    """Drain all source cells; retain one cursor per replica, including idle refill cells."""
    states = replica_lead_values(data.state_dict())
    if allow_unavailable and states and all(state is None for state in states):
        return None
    if not states or any(not isinstance(state, dict) for state in states):
        raise RuntimeError("checkpoint data role must return one state dictionary per replica")
    return {"version": 1, "replica_count": len(states), "states": dict(enumerate(states))}


def restore_replica_states(data: Any, component: Any) -> None:
    """Scatter a complete inventory, or restore the sole in-process body directly."""
    from cosmos_framework.posttrain.workers.worker_group import WorkerGroup, scatter

    ordered = unpack_replica_states(component)
    if not isinstance(data, WorkerGroup):
        if len(ordered) != 1:
            raise RuntimeError(
                f"checkpoint holds {len(ordered)} data replicas, but the data role is one in-process body"
            )
        resolve_all(data.load_state_dict(ordered[0]))
    else:
        resolve_all(data.load_state_dict(scatter(ordered)))


class ReplicaSourceCheckpoint:
    """Adapt source-replica metadata to the single-policy checkpoint coordinator.

    A concrete dictionary broadcasts to policy ranks. Passing the unresolved source handle instead
    would incorrectly align rollout replicas with model ranks, which need not have the same shape.

    An async streaming loop attaches ``with_pending`` so a save records any unconsumed ready and
    in-flight prompt groups alongside the source cursor.
    """

    def __init__(self, data: Any) -> None:
        self.data: Any = data
        self.with_pending: Callable[[dict[str, Any]], dict[str, Any]] | None = None

    def state_dict(self) -> dict[str, Any] | None:
        cursor = snapshot_replica_states(self.data)
        if cursor is not None and self.with_pending is not None:
            return self.with_pending(cursor)
        return cursor

    def loaded_checkpoint_provenance(self) -> Any:
        return self.data.loaded_checkpoint_provenance()


def prompt_source_checkpoint(data: Any, mode: str) -> ReplicaSourceCheckpoint | None:
    """Qualify the actual source bodies once; never probe capabilities on WorkerGroup proxies."""
    if mode == "off":
        return None
    snapshot = snapshot_replica_states(data, allow_unavailable=True)
    if snapshot is None:
        if mode == "strict":
            raise RuntimeError("strict prompt continuation requires a checkpointable source on every replica")
        return None
    return ReplicaSourceCheckpoint(data)


def require_saved_data(manager: Any, path: str, trainer_state: Any) -> bool:
    """A new checkpoint declaring source state cannot silently degrade to a legacy restart."""
    from cosmos_framework.posttrain.utils.dist import rank_identical, run_rank_converged

    def marker() -> bool:
        required = trainer_state.get("data_state_required", False)
        if type(required) is not bool:
            raise RuntimeError("checkpoint data_state_required must be a boolean")
        return required

    required = run_rank_converged(marker, "checkpoint data requirement validation")
    required = rank_identical(required, "checkpoint data requirement")
    if required:
        component = manager.load_component(path, "data")

        def validate() -> None:
            if not isinstance(component, dict):
                raise RuntimeError("checkpoint is missing required data state")

        run_rank_converged(validate, "checkpoint required data component")
    return required

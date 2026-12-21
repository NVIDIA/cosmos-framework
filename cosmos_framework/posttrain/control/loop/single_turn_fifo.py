# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Per-prompt streaming async single-turn controller on ``AsyncRolloutBuffer`` and ``QueuePolicy``.

Each prompt (1 prompt x ``group_size`` siblings) is tracked as an independent ``GroupEntry`` inside
``AsyncRolloutBuffer(groups_per_update=prompts_per_update)``. Prompts stream through ``SingleTurnProducer``
across ``weight_update_mode="retract"`` publications and enter ``replay`` only when selected by the active
``QueuePolicy`` (``FIFOPolicy`` in RL-05; zero-touch compatible with ``SlidingWindowPolicy`` in RL-06).
"""

from __future__ import annotations

import time
from dataclasses import KW_ONLY, dataclass, field
from typing import Any

from cosmos_framework.posttrain.checkpoint.data import ReplicaSourceCheckpoint
from cosmos_framework.posttrain.checkpoint.single_turn import (
    PENDING_BATCH,
    STREAM_SCHEMA_VERSION,
    check_restored_cursor,
)
from cosmos_framework.posttrain.control.loop.rollout_buffer import (
    AsyncRolloutBuffer,
    FIFOPolicy,
    GroupEntry,
    QueuePolicy,
)
from cosmos_framework.posttrain.control.termination import TerminationWatch
from cosmos_framework.posttrain.utils.batch_stats import RewardBatchStats, resolve_reward_report
from cosmos_framework.posttrain.utils.entry import replica_lead_values, resolve_all
from cosmos_framework.posttrain.workers.worker_group import WorkerGroup, release_result_handles, scatter


class FIFOHeadPreempted(InterruptedError):
    """The head can be resumed cleanly from its checkpointed stream state after preemption."""


def _scatter_or_single(target: Any, per_replica: list[Any]) -> Any:
    return scatter(per_replica) if isinstance(target, WorkerGroup) else per_replica[0]


@dataclass
class SingleTurnFIFO:
    """Per-prompt streaming single-turn async controller built on ``AsyncRolloutBuffer`` + ``QueuePolicy``."""

    producer: Any
    data: Any
    source: ReplicaSourceCheckpoint | None
    connection: Any
    watch: TerminationWatch
    _: KW_ONLY
    stride: int
    group: int
    prompts_per_replica: int
    data_replicas: int = 1
    max_weight_staleness: int = 1
    max_inflight_groups: int | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    policy: QueuePolicy | None = None
    poll_timeout_s: float = 0.05
    save_every: int = 0
    drain_for_uncheckpointable_save: bool = False
    buffer: AsyncRolloutBuffer = field(init=False)
    _next_replica: int = field(default=0, init=False)
    _next_seq: int = field(default=0, init=False)
    _pool_started: bool = field(default=False, init=False)
    _restored_inflight: dict[int, list[str]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.prompts_per_update = self.data_replicas * self.prompts_per_replica
        max_version_lag = -1 if self.max_weight_staleness < 0 else self.max_weight_staleness * self.stride
        self.buffer = AsyncRolloutBuffer(
            groups_per_update=self.prompts_per_update,
            max_weight_staleness=self.max_weight_staleness,
            max_inflight_groups=self.max_inflight_groups,
            policy=self.policy if self.policy is not None else FIFOPolicy(max_weight_staleness=max_version_lag),
        )

    def _min_allowed_version(self, current_version: int) -> int:
        if self.max_weight_staleness < 0:
            return 0
        return max(0, current_version - self.max_weight_staleness * self.stride)

    def _ensure_pool(self) -> None:
        if not self._pool_started:
            resolve_all(
                self.producer.start_pool(
                    self.connection,
                    group=self.group,
                    cancel_on_preemption=self.source is not None,
                )
            )
            self._pool_started = True

    def close(self) -> None:
        if not self._pool_started:
            return
        self._pool_started = False
        resolve_all(self.producer.stop_pool())

    def _boundary_groups_remaining(self, batch_step: int, max_steps: int) -> int:
        limit_step = max_steps
        if self.drain_for_uncheckpointable_save and self.source is None and self.save_every > 0:
            next_save = ((batch_step // self.save_every) + 1) * self.save_every
            limit_step = min(limit_step, next_save)
        return max(0, (limit_step - batch_step) * self.prompts_per_update)

    def has_unconsumed_work(self) -> bool:
        cap = self.buffer.capacity
        return (cap.in_flight + cap.ready) > 0

    def resume_draws(self, step_version: int) -> None:
        """Resubmit any in-flight prompt observations restored from a checkpoint."""
        if not any(self._restored_inflight.values()):
            return
        self._ensure_pool()
        per_replica = [self._restored_inflight.pop(r, []) for r in range(self.data_replicas)]
        min_allowed = self._min_allowed_version(step_version)
        for gids in per_replica:
            for gid in gids:
                if gid in self.buffer.groups:
                    self.buffer.groups[gid].launch_version = step_version
        resolve_all(
            self.producer.resubmit_inflight(
                _scatter_or_single(self.producer, per_replica),
                launch_version=step_version,
                min_weight_version=min_allowed,
            )
        )

    def refill(self, batch_step: int, *, current_version: int, max_steps: int) -> int:
        """Draw and stream individual prompt groups up to ``CapacityController.launch_budget``."""
        if self.watch.local_reason():
            return 0
        boundary = self._boundary_groups_remaining(batch_step, max_steps)
        budget = self.buffer.launch_budget(
            current_version=current_version,
            boundary_groups_remaining=boundary,
        )
        if budget <= 0:
            return 0
        self._ensure_pool()

        counts_per_replica = [0] * self.data_replicas
        gids_per_replica: list[list[str]] = [[] for _ in range(self.data_replicas)]
        for _ in range(budget):
            replica = self._next_replica
            self._next_replica = (self._next_replica + 1) % self.data_replicas
            gid = f"st-{self._next_seq}"
            self._next_seq += 1
            counts_per_replica[replica] += 1
            gids_per_replica[replica].append(gid)
            self.buffer.launch_group(
                gid,
                prompt_uid=gid,
                launch_version=current_version,
                target_size=1,
                trial_ids=[gid],
                metadata={"replica": replica},
            )

        prompts_handle = self.data.get_samples(_scatter_or_single(self.data, counts_per_replica))
        try:
            resolve_all(
                self.producer.submit_prompts(
                    prompts_handle,
                    _scatter_or_single(self.producer, gids_per_replica),
                    launch_version=current_version,
                    min_weight_version=self._min_allowed_version(current_version),
                )
            )
        finally:
            release_result_handles(prompts_handle)
        return budget

    def _discard_groups(self, groups: list[GroupEntry]) -> None:
        if not groups:
            return
        per_replica: list[list[str]] = [[] for _ in range(self.data_replicas)]
        for group in groups:
            replica = int(group.metadata["replica"])
            per_replica[replica].append(group.group_id)
        if any(per_replica):
            resolve_all(self.producer.discard_groups(_scatter_or_single(self.producer, per_replica)))

    def _poll_producer(self, step_version: int) -> None:
        per_replica_events = replica_lead_values(self.producer.poll_events(self.poll_timeout_s))
        for events in per_replica_events:
            for event in events:
                status = event.get("status")
                gid = str(event["group_id"])
                if status == "preempted":
                    raise FIFOHeadPreempted(str(event.get("preemption_reason") or "preempted"))
                if status == "failed":
                    raise RuntimeError(f"single-turn prompt group {gid} failed: {event.get('error')}")
                if status == "completed" and gid in self.buffer.groups:
                    self.buffer.on_trial_finished(
                        gid,
                        gid,
                        status="completed",
                        current_version=step_version,
                        oldest_version=event.get("oldest_version"),
                        newest_version=event.get("newest_version"),
                        admitted=True,
                    )

    def take(
        self,
        batch_step: int,
        *,
        step_version: int,
        max_steps: int,
        replay: Any,
    ) -> tuple[RewardBatchStats, float, tuple[int, int], list[GroupEntry]]:
        """Stream and select ``prompts_per_update`` prompt groups, transferring scored rows directly to ``replay``."""
        self.resume_draws(step_version)
        self.refill(batch_step, current_version=step_version, max_steps=max_steps)

        selected: list[GroupEntry] = []
        while not selected:
            if reason := self.watch.local_reason():
                raise FIFOHeadPreempted(reason)
            selected, dropped = self.buffer.try_take_batch(current_version=step_version)
            if dropped:
                self._discard_groups(dropped)
                self.refill(batch_step, current_version=step_version, max_steps=max_steps)
            if not selected:
                self._poll_producer(step_version)

        per_replica_ids: list[list[str]] = [[] for _ in range(self.data_replicas)]
        oldest: int | None = None
        newest: int | None = None
        for group in selected:
            replica = int(group.metadata["replica"])
            per_replica_ids[replica].append(group.group_id)
            if group.completed_oldest_version is not None:
                oldest = (
                    group.completed_oldest_version if oldest is None else min(oldest, group.completed_oldest_version)
                )
            if group.completed_newest_version is not None:
                newest = (
                    group.completed_newest_version if newest is None else max(newest, group.completed_newest_version)
                )

        min_allowed = self._min_allowed_version(step_version)
        taken = self.producer.take_groups(
            _scatter_or_single(self.producer, per_replica_ids),
            consume_version=step_version,
            min_weight_version=min_allowed,
        )
        report_handle = self.producer.last_report()
        try:
            report = resolve_reward_report(report_handle, taken)
            put_started = time.monotonic()
            resolve_all(replay.put_samples(taken))
            replay_seconds = time.monotonic() - put_started
        finally:
            release_result_handles(taken, report_handle)

        effective_oldest = step_version if oldest is None else oldest
        effective_newest = step_version if newest is None else newest
        lag = (step_version - effective_newest, step_version - effective_oldest)
        if lag[0] < 0 or lag[1] < lag[0]:
            raise RuntimeError(f"invalid served single-turn version lag {lag} at step {step_version}")
        return report, replay_seconds, lag, selected

    def commit_step(self, selected: list[GroupEntry], *, new_version: int) -> None:
        """Commit consumed prompt groups after weight publication and advance buffer version."""
        self.buffer.commit_consumed(selected, counted=True)
        self.buffer.on_version_published(new_version)

    def checkpoint(self, cursor: dict[str, Any]) -> dict[str, Any]:
        """Persist all unconsumed prompt groups (ready scored trajectories + in-flight observations) into ``data.pt``."""
        unconsumed = [
            group
            for group in sorted(self.buffer.groups.values(), key=lambda g: g.submit_seq)
            if group.state in ("in_flight", "ready")
        ]
        if not unconsumed:
            return cursor
        per_replica_ids: list[list[str]] = [[] for _ in range(self.data_replicas)]
        group_specs: list[dict[str, Any]] = []
        for group in unconsumed:
            replica = int(group.metadata["replica"])
            per_replica_ids[replica].append(group.group_id)
            group_specs.append(
                {
                    "group_id": group.group_id,
                    "prompt_uid": group.prompt_uid,
                    "replica": replica,
                    "launch_version": group.launch_version,
                }
            )
        shards_handle = self.producer.checkpoint_stream_state(
            _scatter_or_single(self.producer, per_replica_ids), group=self.group
        )
        try:
            shards = replica_lead_values(shards_handle)
        finally:
            release_result_handles(shards_handle)
        return cursor | {
            PENDING_BATCH: {
                "schema_version": STREAM_SCHEMA_VERSION,
                "steps_per_publication": self.stride,
                "settings": self.settings,
                "uid_state": self.buffer.uid_state(),
                "next_replica": self._next_replica,
                "next_seq": self._next_seq,
                "groups": group_specs,
                "shards": shards,
            }
        }

    def restore(self, component: dict[str, Any], step_version: int) -> None:
        """Restore unconsumed prompt groups and verify topology/sampling/cursor identity."""
        assert self.source is not None
        marker = component[PENDING_BATCH]
        check_restored_cursor(component, self.source.state_dict())
        schema = marker.get("schema_version")
        if schema != STREAM_SCHEMA_VERSION:
            raise ValueError(f"unsupported single-turn stream checkpoint schema {schema!r}")
        if marker.get("settings") != self.settings or marker.get("steps_per_publication") != self.stride:
            raise ValueError("checkpointed GRPO stream differs from the current batching, sampling or scorer settings")
        shards = marker.get("shards")
        if not isinstance(shards, list) or len(shards) != self.data_replicas:
            raise ValueError("checkpointed GRPO stream shard count differs from current replica count")
        if isinstance(marker.get("uid_state"), dict):
            self.buffer.load_uid_state(marker["uid_state"])
        self._next_replica = int(marker.get("next_replica", 0)) % self.data_replicas
        self._next_seq = int(marker.get("next_seq", 0))

        restored_per_replica = replica_lead_values(
            self.producer.restore_stream_state(_scatter_or_single(self.producer, shards))
        )
        ready_meta_by_replica: list[dict[str, tuple[int, int]]] = []
        inflight_by_replica: list[set[str]] = []
        for ready_meta, inflight_ids in restored_per_replica:
            ready_meta_by_replica.append(dict(ready_meta))
            inflight_by_replica.append(set(inflight_ids))

        min_allowed = self._min_allowed_version(step_version)
        self._restored_inflight = {r: [] for r in range(self.data_replicas)}
        for spec in marker.get("groups", ()):
            gid = str(spec["group_id"])
            prompt_uid = str(spec["prompt_uid"])
            replica = int(spec["replica"])
            launch = int(spec["launch_version"])
            if not 0 <= replica < self.data_replicas:
                raise ValueError(f"invalid replica {replica} in checkpointed GRPO stream")
            self.buffer.launch_group(
                gid,
                prompt_uid=prompt_uid,
                launch_version=launch,
                target_size=1,
                trial_ids=[gid],
                metadata={"replica": replica},
            )
            if gid in ready_meta_by_replica[replica]:
                oldest, newest = ready_meta_by_replica[replica][gid]
                if oldest < min_allowed or newest > step_version:
                    raise ValueError(
                        f"checkpointed prompt group {gid} versions [{oldest}, {newest}] "
                        f"outside allowed window [{min_allowed}, {step_version}]"
                    )
                self.buffer.on_trial_finished(
                    gid,
                    gid,
                    status="completed",
                    current_version=step_version,
                    oldest_version=oldest,
                    newest_version=newest,
                    admitted=True,
                )
            elif gid in inflight_by_replica[replica]:
                self._restored_inflight[replica].append(gid)
            else:
                raise ValueError(f"checkpointed prompt group {gid} missing from replica {replica} shard")

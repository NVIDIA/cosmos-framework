# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Per-prompt streaming async single-turn controller on ``AsyncRolloutBuffer`` and ``QueuePolicy``.

Each prompt (1 prompt x ``group_size`` siblings) is tracked as an independent ``GroupEntry`` inside
``AsyncRolloutBuffer(groups_per_update=prompts_per_update)``. Prompts stream through ``SingleTurnProducer``
across ``weight_update_mode="retract"`` publications and enter ``replay`` only when selected by the active
``QueuePolicy`` (``SubmissionOrderFIFOPolicy`` in RL-05; zero-touch compatible with ``SlidingWindowPolicy`` in
RL-06).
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
from cosmos_framework.posttrain.control.loop.queue_policies import (
    AsyncQueueConfig,
    policy_filters_rewards,
    policy_max_group_retries,
    policy_min_allowed_version,
    policy_unused_group_policy,
    resolve_queue_policy,
    summarize_batch_staleness,
)
from cosmos_framework.posttrain.control.loop.rollout_buffer import (
    AsyncRolloutBuffer,
    GroupEntry,
    QueuePolicy,
)
from cosmos_framework.posttrain.control.termination import TerminationWatch
from cosmos_framework.posttrain.roles.rollout.serving.versions import TokenVersionBounds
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
    async_queue: AsyncQueueConfig | None = None
    # rl.mask_truncated_completions: a masked truncated answer trains no token, so it adds no trained versions; its
    # sampled versions still age its group.
    mask_truncated_completions: bool = False
    poll_timeout_s: float = 0.05
    save_every: int = 0
    drain_for_uncheckpointable_save: bool = False
    max_extra_groups: int | None = None
    buffer: AsyncRolloutBuffer = field(init=False)
    _max_version_lag: int = field(default=0, init=False)
    _max_extra_groups: int = field(default=0, init=False)
    _consecutive_extra_groups: int = field(default=0, init=False)
    _next_replica: int = field(default=0, init=False)
    _next_seq: int = field(default=0, init=False)
    _pool_started: bool = field(default=False, init=False)
    _restored_inflight: dict[int, list[str]] = field(default_factory=dict, init=False)
    _restored_stale_to_requeue: list[GroupEntry] = field(default_factory=list, init=False)
    _restored_stale_dropped: int = field(default=0, init=False)
    _retry_counts: dict[str, int] = field(default_factory=dict, init=False)
    _last_staleness_metrics: dict[str, Any] = field(default_factory=dict, init=False)
    _poll_tie_offset: int = field(default=0, init=False)
    _wall_to_mono_offset: float = field(default=0.0, init=False)
    _last_untimed_ready_at: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self.prompts_per_update = self.data_replicas * self.prompts_per_replica
        self._max_version_lag = -1 if self.max_weight_staleness < 0 else self.max_weight_staleness * self.stride
        default_extra = max(1, 5 * self.prompts_per_update)
        if type(self.max_extra_groups) is bool:
            raise ValueError(f"max_extra_groups must be a positive integer, got {self.max_extra_groups!r}")
        resolved_extra = default_extra if self.max_extra_groups is None else int(self.max_extra_groups)
        if resolved_extra < 1:
            raise ValueError(f"max_extra_groups must be a positive integer, got {self.max_extra_groups!r}")
        self._max_extra_groups = resolved_extra
        self._wall_to_mono_offset = time.monotonic() - time.time()
        resolved_policy = (
            self.policy
            if self.policy is not None
            else resolve_queue_policy(
                self.async_queue,
                max_weight_staleness=self._max_version_lag,
                group_size=self.group,
                groups_per_update=self.prompts_per_update,
            )
        )
        self.buffer = AsyncRolloutBuffer(
            groups_per_update=self.prompts_per_update,
            max_weight_staleness=self.max_weight_staleness,
            max_inflight_groups=self.max_inflight_groups,
            policy=resolved_policy,
            max_version_lag=self._max_version_lag,
        )

    def _record_extra_groups(self, count: int) -> None:
        self._consecutive_extra_groups += count
        if self._consecutive_extra_groups > self._max_extra_groups:
            raise RuntimeError(
                f"SingleTurnFIFO exceeded max_extra_groups={self._max_extra_groups} consecutive "
                f"dropped groups ({self._consecutive_extra_groups}); aborting to prevent "
                "unbounded refill on saturated or stale prompts"
            )

    def _min_allowed_version(self, current_version: int) -> int:
        return policy_min_allowed_version(self.buffer.policy, current_version, default_staleness=self._max_version_lag)

    def last_staleness_metrics(self) -> dict[str, Any]:
        return dict(self._last_staleness_metrics)

    def _ensure_pool(self) -> None:
        if not self._pool_started:
            resolve_all(
                self.producer.start_pool(
                    self.connection,
                    group=self.group,
                    cancel_on_preemption=self.source is not None,
                    mask_truncated_completions=self.mask_truncated_completions,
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
        remaining = max(0, (limit_step - batch_step) * self.prompts_per_update)
        return remaining * 2 if policy_filters_rewards(self.buffer.policy) else remaining

    def has_unconsumed_work(self) -> bool:
        cap = self.buffer.capacity
        return (cap.in_flight + cap.ready) > 0

    def resume_draws(self, step_version: int) -> None:
        """Resubmit any in-flight or stale-requeued prompt observations restored from a checkpoint."""
        if self._restored_stale_to_requeue:
            stale_groups = list(self._restored_stale_to_requeue)
            self._restored_stale_to_requeue.clear()
            self._ensure_pool()
            self._handle_dropped_groups(stale_groups, step_version=step_version)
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

    def _handle_dropped_groups(self, dropped: list[GroupEntry], *, step_version: int) -> int:
        stale_count = sum(1 for g in dropped if g.metadata.get("drop_reason") == "stale")
        unused_policy = policy_unused_group_policy(self.buffer.policy)
        max_retries = policy_max_group_retries(self.buffer.policy)
        can_requeue = unused_policy == "retry" and hasattr(self.producer, "requeue_groups")
        to_discard: list[GroupEntry] = []
        per_replica_pairs: list[list[tuple[str, str]]] = [[] for _ in range(self.data_replicas)]
        requeue_specs: dict[str, tuple[int, str, GroupEntry]] = {}
        for group in dropped:
            # All matching filters reject one group and consume at most one retry for its UID.
            retries_so_far = self._retry_counts.get(group.prompt_uid, 0)
            within_retry_budget = max_retries is None or retries_so_far < max_retries
            if can_requeue and group.retryable_drop and within_retry_budget:
                replica = int(group.metadata["replica"])
                new_gid = f"st-{self._next_seq}"
                self._next_seq += 1
                self._retry_counts[group.prompt_uid] = retries_so_far + 1
                per_replica_pairs[replica].append((group.group_id, new_gid))
                requeue_specs[new_gid] = (replica, group.prompt_uid, group)
            else:
                self._retry_counts.pop(group.prompt_uid, None)
                self.buffer.dropped_uids.add(group.prompt_uid)
                to_discard.append(group)
        if any(per_replica_pairs):
            requeued_per_replica = replica_lead_values(
                self.producer.requeue_groups(
                    _scatter_or_single(self.producer, per_replica_pairs),
                    launch_version=step_version,
                    min_weight_version=self._min_allowed_version(step_version),
                )
            )
            actually_requeued: set[str] = set()
            for requeued_ids in requeued_per_replica:
                for new_gid in requeued_ids:
                    actually_requeued.add(new_gid)
                    replica, prompt_uid, _ = requeue_specs[new_gid]
                    self.buffer.launch_group(
                        new_gid,
                        prompt_uid=prompt_uid,
                        launch_version=step_version,
                        target_size=1,
                        trial_ids=[new_gid],
                        metadata={"replica": replica},
                    )
            for new_gid, (_replica, prompt_uid, orig_group) in requeue_specs.items():
                if new_gid not in actually_requeued:
                    # Producer had no retained ObsBundle (e.g. restored ready group); drop permanently.
                    self._retry_counts.pop(prompt_uid, None)
                    self.buffer.dropped_uids.add(prompt_uid)
                    to_discard.append(orig_group)
        if to_discard:
            self._discard_groups(to_discard)
        return stale_count

    def _poll_producer(self, step_version: int) -> None:
        per_replica_events = replica_lead_values(self.producer.poll_events(self.poll_timeout_s))
        completed: list[tuple[int, int, dict[str, Any]]] = []
        for replica_idx, events in enumerate(per_replica_events):
            for local_idx, event in enumerate(events):
                status = event.get("status")
                gid = str(event.get("group_id", ""))
                if status == "preempted":
                    raise FIFOHeadPreempted(str(event.get("preemption_reason") or "preempted"))
                if status == "failed":
                    raise RuntimeError(f"single-turn prompt group {gid} failed: {event.get('error')}")
                if status == "completed" and gid in self.buffer.groups:
                    completed.append((replica_idx, local_idx, event))
        if not completed:
            return
        num_replicas = max(1, len(per_replica_events))
        offset = self._poll_tie_offset
        self._poll_tie_offset = (self._poll_tie_offset + 1) % num_replicas

        def _completion_key(item: tuple[int, int, dict[str, Any]]) -> tuple[int, float, int, int]:
            replica_idx, local_idx, ev = item
            raw_ts = ev.get("completed_at")
            has_ts = isinstance(raw_ts, (int, float)) and type(raw_ts) is not bool
            rotated_replica = (replica_idx - offset) % num_replicas
            return (0 if has_ts else 1, float(raw_ts) if has_ts else 0.0, local_idx, rotated_replica)

        completed.sort(key=_completion_key)
        last_ts_raw: float | None = None
        same_ts_ties = 0
        for _replica_idx, _local_idx, event in completed:
            gid = str(event["group_id"])
            if isinstance(event.get("rewards"), list):
                self.buffer.groups[gid].metadata["rewards"] = event["rewards"]
            raw_counts = event.get("version_token_counts")
            token_counts = (
                {int(k): int(v) for k, v in raw_counts.items()} if isinstance(raw_counts, dict) and raw_counts else None
            )
            raw_ts = event.get("completed_at")
            if isinstance(raw_ts, (int, float)) and type(raw_ts) is not bool:
                ts_val = float(raw_ts)
                if last_ts_raw is not None and ts_val == last_ts_raw:
                    same_ts_ties += 1
                else:
                    last_ts_raw = ts_val
                    same_ts_ties = 0
                ready_at = self._wall_to_mono_offset + ts_val + same_ts_ties * 1e-9
            else:
                ready_at = max(time.monotonic(), self._last_untimed_ready_at + 1e-6)
                self._last_untimed_ready_at = ready_at
            self.buffer.on_trial_finished(
                gid,
                gid,
                status="completed",
                current_version=step_version,
                oldest_version=event.get("oldest_version"),
                newest_version=event.get("newest_version"),
                admitted=True,
                version_token_counts=token_counts,
                ready_at=ready_at,
                trained_versions=TokenVersionBounds.from_json(event.get("trained_versions")),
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
        stale_dropped = self._restored_stale_dropped
        while not selected:
            if reason := self.watch.local_reason():
                raise FIFOHeadPreempted(reason)
            selected, dropped = self.buffer.try_take_batch(current_version=step_version)
            if dropped:
                stale_dropped += self._handle_dropped_groups(dropped, step_version=step_version)
                self._record_extra_groups(len(dropped))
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

        # A non-FIFO policy may select no group from a replica; that replica returns an idle reward report.
        idle_cells = tuple(replica for replica, ids in enumerate(per_replica_ids) if not ids)
        min_allowed = self._min_allowed_version(step_version)
        taken = self.producer.take_groups(
            _scatter_or_single(self.producer, per_replica_ids),
            consume_version=step_version,
            min_weight_version=min_allowed,
        )
        report_handle = self.producer.last_report()
        try:
            report = resolve_reward_report(report_handle, taken, idle_cells=idle_cells)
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
        self._last_staleness_metrics = summarize_batch_staleness(
            selected,
            current_version=step_version,
            ready_queue_size=self.buffer.capacity.ready,
            stale_groups_dropped=stale_dropped,
        )
        self._restored_stale_dropped = 0
        return report, replay_seconds, lag, selected

    def commit_step(self, selected: list[GroupEntry], *, new_version: int) -> None:
        """Commit consumed prompt groups after weight publication and advance buffer version."""
        for group in selected:
            self._retry_counts.pop(group.prompt_uid, None)
        self._consecutive_extra_groups = 0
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
        now = time.monotonic()
        per_replica_ids: list[list[str]] = [[] for _ in range(self.data_replicas)]
        group_specs: list[dict[str, Any]] = []
        for group in unconsumed:
            replica = int(group.metadata["replica"])
            per_replica_ids[replica].append(group.group_id)
            spec: dict[str, Any] = {
                "group_id": group.group_id,
                "prompt_uid": group.prompt_uid,
                "replica": replica,
                "launch_version": group.launch_version,
            }
            if group.ready_at is not None:
                # Store age rather than raw monotonic timestamp so completion_order stays valid across reboots/hosts.
                spec["ready_age_s"] = max(0.0, now - group.ready_at)
            if isinstance(group.metadata.get("rewards"), list):
                spec["rewards"] = list(group.metadata["rewards"])
            group_specs.append(spec)
        shards_handle = self.producer.checkpoint_stream_state(
            _scatter_or_single(self.producer, per_replica_ids), group=self.group
        )
        try:
            shards = replica_lead_values(shards_handle)
        finally:
            release_result_handles(shards_handle)
        marker: dict[str, Any] = {
            "schema_version": STREAM_SCHEMA_VERSION,
            "steps_per_publication": self.stride,
            "settings": self.settings,
            "uid_state": self.buffer.uid_state(),
            "next_replica": self._next_replica,
            "next_seq": self._next_seq,
            "groups": group_specs,
            "shards": shards,
        }
        if self._retry_counts:
            marker["retry_counts"] = dict(sorted(self._retry_counts.items()))
        if callable(policy_state_fn := getattr(self.buffer.policy, "state_dict", None)):
            marker["policy_state"] = policy_state_fn()
        return cursor | {PENDING_BATCH: marker}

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
        if isinstance(marker.get("policy_state"), dict) and callable(
            load_policy_state := getattr(self.buffer.policy, "load_state_dict", None)
        ):
            load_policy_state(marker["policy_state"])
        self._retry_counts = {
            str(uid): int(cnt) for uid, cnt in (marker.get("retry_counts") or {}).items() if int(cnt) > 0
        }
        self._next_replica = int(marker.get("next_replica", 0)) % self.data_replicas
        self._next_seq = int(marker.get("next_seq", 0))

        restored_per_replica = replica_lead_values(
            self.producer.restore_stream_state(
                _scatter_or_single(self.producer, shards),
                mask_truncated_completions=self.mask_truncated_completions,
            )
        )
        ready_meta_by_replica: list[dict[str, tuple[Any, ...]]] = []
        inflight_by_replica: list[set[str]] = []
        for ready_meta, inflight_ids in restored_per_replica:
            ready_meta_by_replica.append(dict(ready_meta))
            inflight_by_replica.append(set(inflight_ids))

        min_allowed = self._min_allowed_version(step_version)
        now = time.monotonic()
        self._restored_inflight = {r: [] for r in range(self.data_replicas)}
        self._restored_stale_to_requeue = []
        self._restored_stale_dropped = 0
        unused_policy = policy_unused_group_policy(self.buffer.policy)
        can_requeue = unused_policy == "retry" and hasattr(self.producer, "requeue_groups")
        stale_to_discard: list[GroupEntry] = []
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
                entry_meta = ready_meta_by_replica[replica][gid]
                oldest, newest = int(entry_meta[0]), int(entry_meta[1])
                restored_rewards = entry_meta[2] if len(entry_meta) >= 3 and isinstance(entry_meta[2], list) else None
                trained_versions = TokenVersionBounds.from_json(entry_meta[3] if len(entry_meta) >= 4 else None)
                # Aged by its oldest sampled answer, as live selection ages it; a future version is corrupt.
                if not oldest <= newest <= step_version:
                    raise ValueError(
                        f"checkpointed prompt group {gid} versions [{oldest}, {newest}] "
                        f"outside allowed window [{min_allowed}, {step_version}]"
                    )
                if oldest < min_allowed:
                    # Under any policy a checkpoint may hold a ready group that became stale before the next take()
                    # pruned it (a drop can free a slot before publication); handle it like a selection-time drop.
                    self.buffer.on_trial_finished(
                        gid,
                        gid,
                        status="completed",
                        current_version=step_version,
                        oldest_version=oldest,
                        newest_version=newest,
                        admitted=True,
                        trained_versions=trained_versions,
                    )
                    stale_entry = self.buffer.groups[gid]
                    stale_entry.metadata["drop_reason"] = "stale"
                    self.buffer.drop_group(gid, record_dropped_uid=not can_requeue)
                    self._restored_stale_dropped += 1
                    if can_requeue:
                        self._restored_stale_to_requeue.append(stale_entry)
                    else:
                        stale_to_discard.append(stale_entry)
                    continue
                self.buffer.on_trial_finished(
                    gid,
                    gid,
                    status="completed",
                    current_version=step_version,
                    oldest_version=oldest,
                    newest_version=newest,
                    admitted=True,
                    trained_versions=trained_versions,
                )
                if gid in self.buffer.groups:
                    restored = self.buffer.groups[gid]
                    if isinstance(spec.get("ready_age_s"), (int, float)):
                        restored.ready_at = now - max(0.0, float(spec["ready_age_s"]))
                    elif isinstance(spec.get("ready_at"), (int, float)):
                        restored.ready_at = float(spec["ready_at"])
                    if restored_rewards:
                        restored.metadata["rewards"] = list(restored_rewards)
                    elif isinstance(spec.get("rewards"), list):
                        restored.metadata["rewards"] = list(spec["rewards"])
            elif gid in inflight_by_replica[replica]:
                self._restored_inflight[replica].append(gid)
            else:
                raise ValueError(f"checkpointed prompt group {gid} missing from replica {replica} shard")
        if stale_to_discard:
            self._discard_groups(stale_to_discard)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Unified prompt-group rollout buffer, bounded capacity backpressure, pluggable queue policies, and UID resume state.

Shared across Harbor multi-turn agent GRPO and served single-turn GRPO on disaggregated GPUs.
Defaults to strict ``FIFOPolicy`` while exposing ``QueuePolicy`` for alternative readiness and
selection strategies.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

TrialStatus = Literal["running", "completed", "failed", "aborted", "staleness_aborted"]
GroupState = Literal["in_flight", "ready", "taken", "consumed", "dropped"]
ActiveSlotState = Literal["in_flight", "ready", "taken"]

TERMINAL_TRIAL_STATUSES = frozenset({"completed", "failed", "aborted", "staleness_aborted"})


def trial_key(group_id: str, unit_id: str, attempt: int) -> str:
    """Unique per-attempt key isolating concurrent instances of the same task and surgical replacements."""
    return f"{group_id}:{unit_id}:a{attempt}"


def format_epoch_uid(epoch: int, prompt_uid: str) -> str:
    """Canonical epoch-qualified prompt UID (``e{epoch}:{prompt_uid}``)."""
    if type(epoch) is not int or epoch < 0:
        raise ValueError(f"epoch must be a non-negative integer, got {epoch!r}")
    return f"e{epoch}:{prompt_uid}"


def parse_epoch_uid(uid: str) -> tuple[int | None, str]:
    """Parse ``e{epoch}:{rest}`` into ``(epoch, rest)``, or ``(None, uid)`` for legacy flat UIDs."""
    if uid.startswith("e") and ":" in uid:
        prefix, rest = uid.split(":", 1)
        epoch_str = prefix[1:]
        if epoch_str.isdigit():
            return int(epoch_str), rest
    return None, uid


def compact_epoch_uids(
    consumed: set[str],
    dropped: set[str],
    watermark: int,
    *,
    epoch: int,
    epoch_size: int,
) -> tuple[int, bool]:
    """Compact contiguous completed ``epoch`` into ``watermark``, pruning its entries in place."""
    if type(epoch) is not int or epoch < 0:
        raise ValueError(f"epoch must be a non-negative integer, got {epoch!r}")
    if type(epoch_size) is not int or epoch_size < 1:
        raise ValueError(f"epoch_size must be a positive integer, got {epoch_size!r}")
    if epoch != watermark + 1:
        return watermark, False
    done_in_epoch = {uid for uid in (consumed | dropped) if parse_epoch_uid(uid)[0] == epoch}
    if len(done_in_epoch) < epoch_size:
        return watermark, False
    consumed.difference_update(done_in_epoch)
    dropped.difference_update(done_in_epoch)
    return epoch, True


def compact_all_completed_epochs(
    consumed: set[str],
    dropped: set[str],
    watermark: int,
    epoch_size: int,
) -> tuple[int, int]:
    """Advance ``watermark`` across every contiguous completed epoch; returns ``(new_watermark, count)``."""
    compacted = 0
    while True:
        watermark, advanced = compact_epoch_uids(
            consumed, dropped, watermark, epoch=watermark + 1, epoch_size=epoch_size
        )
        if not advanced:
            return watermark, compacted
        compacted += 1


@dataclass
class TrialRecord:
    """Live metadata and version bounds for one rollout trajectory belonging to a prompt group."""

    trial_id: str
    group_id: str
    status: TrialStatus = "running"
    oldest_version: int | None = None
    newest_version: int | None = None
    session_id: str | None = None
    reward: float | None = None
    payload_ref: Any = None
    abort_reason: str | None = None
    admitted: bool | None = None


@dataclass
class GroupEntry:
    """Centralized state for one prompt group (1 prompt x ``group_size`` trials)."""

    group_id: str
    prompt_uid: str
    submit_seq: int
    launch_version: int
    target_size: int
    trials: dict[str, TrialRecord] = field(default_factory=dict)
    replaced_trial_ids: set[str] = field(default_factory=set)
    state: GroupState = "in_flight"
    ready_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def completed_trials(self) -> list[TrialRecord]:
        return [trial for trial in self.trials.values() if trial.status == "completed"]

    @property
    def valid_trials(self) -> list[TrialRecord]:
        """Completed trials not rejected by admission (``admitted is True`` on Harbor, ``None`` on single-turn)."""
        return [t for t in self.trials.values() if t.status == "completed" and t.admitted is not False]

    @property
    def aborted_trials(self) -> list[TrialRecord]:
        return [t for t in self.trials.values() if t.status in ("aborted", "staleness_aborted")]

    @property
    def all_terminal(self) -> bool:
        return len(self.trials) >= self.target_size and all(
            trial.status in TERMINAL_TRIAL_STATUSES for trial in self.trials.values()
        )

    @property
    def oldest_version(self) -> int | None:
        """Live minimum ``oldest_version`` across all trials (including currently running trials)."""
        versions = [t.oldest_version for t in self.trials.values() if t.oldest_version is not None]
        return min(versions) if versions else None

    @property
    def completed_oldest_version(self) -> int | None:
        """Minimum ``oldest_version`` across completed trials."""
        versions = [t.oldest_version for t in self.completed_trials if t.oldest_version is not None]
        return min(versions) if versions else None

    @property
    def completed_newest_version(self) -> int | None:
        """Maximum ``newest_version`` across completed trials."""
        versions = [t.newest_version for t in self.completed_trials if t.newest_version is not None]
        return max(versions) if versions else None


class CapacityController:
    """Bounded group-capacity backpressure with drop-safe capacity-slot reclamation.

    Enforces ``in_flight + ready + pending_commit <= (max_weight_staleness + 1) * groups_per_update``
    when ``max_weight_staleness >= 0`` (or relies solely on explicit ``max_inflight_groups`` when
    ``max_weight_staleness == -1``), further bounded by any upcoming end-of-run fence.
    """

    def __init__(
        self,
        *,
        groups_per_update: int,
        max_weight_staleness: int,
        max_inflight_groups: int | None = None,
    ) -> None:
        if type(groups_per_update) is not int or groups_per_update < 1:
            raise ValueError(f"groups_per_update must be a positive integer, got {groups_per_update!r}")
        if type(max_weight_staleness) is not int or max_weight_staleness < -1:
            raise ValueError(
                f"max_weight_staleness must be -1 (unbounded) or a non-negative integer, got {max_weight_staleness!r}"
            )
        if max_weight_staleness == -1:
            if max_inflight_groups is None or type(max_inflight_groups) is not int or max_inflight_groups < 1:
                raise ValueError(
                    f"max_weight_staleness=-1 requires a positive integer max_inflight_groups, got {max_inflight_groups!r}"
                )
        elif max_inflight_groups is None:
            max_inflight_groups = (max_weight_staleness + 1) * groups_per_update
        elif type(max_inflight_groups) is not int or max_inflight_groups < 1:
            raise ValueError(f"max_inflight_groups must be a positive integer, got {max_inflight_groups!r}")
        self.groups_per_update = groups_per_update
        self.max_weight_staleness = max_weight_staleness
        self.max_inflight_groups = max_inflight_groups
        self.in_flight = 0
        self.ready = 0
        self.pending_commit = 0
        self.consumed_groups = 0
        self.dropped_groups = 0

    @property
    def max_unconsumed_groups(self) -> int | None:
        if self.max_weight_staleness < 0:
            return None
        return (self.max_weight_staleness + 1) * self.groups_per_update

    @property
    def unconsumed(self) -> int:
        return self.in_flight + self.ready + self.pending_commit

    def launch_budget(self, *, boundary_groups_remaining: int | None = None) -> int:
        """How many new prompt groups may be launched right now without exceeding staleness or boundary caps."""
        concurrency_headroom = self.max_inflight_groups - self.in_flight
        limit = self.max_unconsumed_groups
        if limit is None:
            budget = max(0, concurrency_headroom)
        else:
            staleness_headroom = limit - self.unconsumed
            budget = max(0, min(staleness_headroom, concurrency_headroom))
        if boundary_groups_remaining is not None:
            # Never launch more unconsumed groups than the steps remaining before end-of-run.
            boundary_headroom = max(0, boundary_groups_remaining - self.unconsumed)
            budget = min(budget, boundary_headroom)
        return budget

    def on_group_launched(self) -> None:
        self.in_flight += 1

    def on_group_ready(self) -> None:
        if self.in_flight <= 0:
            raise RuntimeError("CapacityController.on_group_ready called with in_flight == 0")
        self.in_flight -= 1
        self.ready += 1

    def on_group_taken(self, count: int) -> None:
        """Move ``count`` groups from ``ready`` to ``pending_commit`` while training + publication run."""
        if count < 0 or count > self.ready:
            raise RuntimeError(f"cannot take {count} ready groups when ready={self.ready}")
        self.ready -= count
        self.pending_commit += count

    def on_group_consumed(self, count: int) -> None:
        if count < 0 or count > self.pending_commit:
            raise RuntimeError(
                f"cannot consume {count} pending_commit groups when pending_commit={self.pending_commit}"
            )
        self.pending_commit -= count
        self.consumed_groups += count

    def on_group_dropped(self, *, from_state: ActiveSlotState = "ready") -> None:
        """Reclaim one capacity slot immediately when a group is dropped (zero-variance, over-stale, or uncounted)."""
        if from_state == "ready":
            if self.ready <= 0:
                raise RuntimeError("CapacityController.on_group_dropped called with ready == 0")
            self.ready -= 1
        elif from_state == "in_flight":
            if self.in_flight <= 0:
                raise RuntimeError("CapacityController.on_group_dropped called with in_flight == 0")
            self.in_flight -= 1
        elif from_state == "taken":
            if self.pending_commit <= 0:
                raise RuntimeError("CapacityController.on_group_dropped called with pending_commit == 0")
            self.pending_commit -= 1
        else:
            raise ValueError(f"invalid drop source state: {from_state!r}")
        self.dropped_groups += 1

    def reset_inflight(self) -> None:
        """Clear transient in-flight/ready/pending_commit counters on cold restart from committed checkpoint state."""
        self.in_flight = 0
        self.ready = 0
        self.pending_commit = 0


class QueuePolicy(Protocol):
    """Pluggable scheduling and staleness-control strategy for ``AsyncRolloutBuffer``."""

    def launch_budget(
        self,
        *,
        current_version: int,
        in_flight: int,
        ready: int,
        pending_commit: int,
        groups_per_update: int,
        capacity: CapacityController,
        boundary_groups_remaining: int | None = None,
    ) -> int: ...

    def is_group_ready(self, group: GroupEntry, *, current_version: int) -> bool: ...

    def select_batch(
        self,
        ready_groups: Sequence[GroupEntry],
        *,
        in_flight_groups: Sequence[GroupEntry],
        groups_per_update: int,
        current_version: int,
    ) -> tuple[list[GroupEntry], list[GroupEntry]]:
        """Return ``(selected_groups_for_step, dropped_groups)``."""
        ...

    def on_version_published(
        self,
        in_flight: Sequence[GroupEntry],
        ready: Sequence[GroupEntry],
        *,
        new_version: int,
    ) -> None: ...


class FIFOPolicy:
    """Deterministic v1 policy: strict dispatch-order consumption, full groups, publication-age bound."""

    def __init__(self, *, max_weight_staleness: int) -> None:
        if type(max_weight_staleness) is not int or max_weight_staleness < -1:
            raise ValueError(
                f"max_weight_staleness must be -1 (unbounded) or a non-negative integer, got {max_weight_staleness!r}"
            )
        self.max_weight_staleness = max_weight_staleness

    def launch_budget(
        self,
        *,
        current_version: int,
        in_flight: int,
        ready: int,
        pending_commit: int,
        groups_per_update: int,
        capacity: CapacityController,
        boundary_groups_remaining: int | None = None,
    ) -> int:
        del current_version, in_flight, ready, pending_commit, groups_per_update
        return capacity.launch_budget(boundary_groups_remaining=boundary_groups_remaining)

    def is_group_ready(self, group: GroupEntry, *, current_version: int) -> bool:
        """Promote once every trial is terminal so unreplaceable failures cannot permanently stall HoL FIFO.

        Callers that perform surgical 1-trial replacement on infra errors must call ``replace_trial``
        before reporting the failed attempt to ``on_trial_finished``.
        """
        del current_version
        return group.all_terminal

    def select_batch(
        self,
        ready_groups: Sequence[GroupEntry],
        *,
        in_flight_groups: Sequence[GroupEntry],
        groups_per_update: int,
        current_version: int,
        step_groups: int | None = None,
    ) -> tuple[list[GroupEntry], list[GroupEntry]]:
        all_active = sorted((*ready_groups, *in_flight_groups), key=lambda item: item.submit_seq)
        if len(all_active) < groups_per_update:
            return [], []
        head = all_active[:groups_per_update]
        if any(group.state != "ready" for group in head):
            return [], []
        bound = None if self.max_weight_staleness < 0 else self.max_weight_staleness
        batch_stride = groups_per_update if step_groups is None else step_groups
        for idx, group in enumerate(all_active):
            consume_version = (
                current_version
                if idx < groups_per_update
                else current_version + 1 + (idx - groups_per_update) // batch_stride
            )
            if group.launch_version > current_version or (
                bound is not None and consume_version - group.launch_version > bound
            ):
                raise ValueError(
                    f"FIFO group {group.group_id} (seq={group.submit_seq}) launched at version "
                    f"{group.launch_version}, trainer is at {current_version} and reaches {consume_version} "
                    f"(max_weight_staleness={bound})"
                )
        for group in head:
            oldest = group.completed_oldest_version
            newest = group.completed_newest_version
            if bound is not None and oldest is not None and current_version - oldest > bound:
                raise ValueError(
                    f"FIFO group {group.group_id} oldest sampled version {oldest} exceeds "
                    f"max_weight_staleness={bound} at trainer version {current_version}"
                )
            if newest is not None and newest > current_version:
                raise ValueError(
                    f"FIFO group {group.group_id} sampled version {newest} is ahead of trainer version "
                    f"{current_version}"
                )
        return list(head), []

    def on_version_published(
        self,
        in_flight: Sequence[GroupEntry],
        ready: Sequence[GroupEntry],
        *,
        new_version: int,
    ) -> None:
        del in_flight, ready, new_version


class AsyncRolloutBuffer:
    """Unified Group & Trial State manager shared by Harbor and single-turn async GRPO.

    ``groups_per_update`` is the update batch size in groups (``prompts_per_update`` on Harbor, or ``1``
    for whole-batch served single-turn GRPO). Each ``GroupEntry.trials`` dict is keyed by the caller's
    opaque ``trial_id`` (on Harbor, ``trial_key(group_id, unit_id, attempt)``); callers must pass the
    exact same ``trial_id`` strings to ``launch_group(trial_ids=...)``, ``on_trial_started``,
    ``replace_trial``, and ``on_trial_finished`` so ``GroupEntry.all_terminal`` tracks every slot.
    """

    def __init__(
        self,
        *,
        groups_per_update: int,
        max_weight_staleness: int,
        policy: QueuePolicy | None = None,
        max_inflight_groups: int | None = None,
    ) -> None:
        self.groups_per_update = groups_per_update
        self.max_weight_staleness = max_weight_staleness
        self.capacity = CapacityController(
            groups_per_update=groups_per_update,
            max_weight_staleness=max_weight_staleness,
            max_inflight_groups=max_inflight_groups,
        )
        self.policy: QueuePolicy = (
            policy if policy is not None else FIFOPolicy(max_weight_staleness=max_weight_staleness)
        )
        self.groups: dict[str, GroupEntry] = {}
        self._pending_commit: dict[str, GroupEntry] = {}
        self.consumed_uids: set[str] = set()
        self.dropped_uids: set[str] = set()
        self.completed_epoch_watermark: int = -1
        self.next_submit_seq: int = 0

    @property
    def in_flight_groups(self) -> list[GroupEntry]:
        return sorted(
            (g for g in self.groups.values() if g.state == "in_flight"),
            key=lambda g: g.submit_seq,
        )

    @property
    def ready_groups(self) -> list[GroupEntry]:
        return sorted(
            (g for g in self.groups.values() if g.state == "ready"),
            key=lambda g: g.submit_seq,
        )

    def launch_budget(
        self,
        *,
        current_version: int,
        boundary_groups_remaining: int | None = None,
    ) -> int:
        return self.policy.launch_budget(
            current_version=current_version,
            in_flight=self.capacity.in_flight,
            ready=self.capacity.ready,
            pending_commit=self.capacity.pending_commit,
            groups_per_update=self.groups_per_update,
            capacity=self.capacity,
            boundary_groups_remaining=boundary_groups_remaining,
        )

    def launch_group(
        self,
        group_id: str,
        *,
        prompt_uid: str,
        launch_version: int,
        target_size: int,
        trial_ids: Sequence[str] = (),
        metadata: dict[str, Any] | None = None,
        submit_seq: int | None = None,
    ) -> GroupEntry:
        """Register one newly launched prompt group in Group & Trial State."""
        if group_id in self.groups:
            raise ValueError(f"duplicate group_id in AsyncRolloutBuffer: {group_id!r}")
        seq = self.next_submit_seq if submit_seq is None else submit_seq
        if seq >= self.next_submit_seq:
            self.next_submit_seq = seq + 1
        trials = {tid: TrialRecord(trial_id=tid, group_id=group_id) for tid in trial_ids}
        entry = GroupEntry(
            group_id=group_id,
            prompt_uid=prompt_uid,
            submit_seq=seq,
            launch_version=launch_version,
            target_size=target_size,
            trials=trials,
            state="in_flight",
            metadata=dict(metadata) if metadata else {},
        )
        self.groups[group_id] = entry
        self.capacity.on_group_launched()
        return entry

    def on_trial_started(
        self,
        group_id: str,
        trial_id: str,
        *,
        session_id: str | None = None,
        admitted_version: int | None = None,
    ) -> GroupEntry | None:
        """Record live session identity and proxy-admitted weight version when an in-flight trial opens its session."""
        entry = self.groups.get(group_id)
        if entry is None or entry.state in ("taken", "consumed", "dropped") or trial_id in entry.replaced_trial_ids:
            return entry
        record = entry.trials.get(trial_id)
        if record is None:
            record = TrialRecord(trial_id=trial_id, group_id=group_id)
            entry.trials[trial_id] = record
        if session_id is not None:
            record.session_id = session_id
        if admitted_version is not None:
            record.oldest_version = (
                admitted_version if record.oldest_version is None else min(record.oldest_version, admitted_version)
            )
        return entry

    def replace_trial(self, group_id: str, failed_trial_id: str, new_trial_id: str) -> GroupEntry:
        """Surgically replace one failed trial inside an in-flight group without disturbing siblings.

        Must be called *before* reporting the failed attempt via ``on_trial_finished``: once the last
        trial is reported terminal, ``on_trial_finished`` promotes the group to ``ready`` and subsequent
        calls to ``replace_trial`` raise ``RuntimeError``. Late events for ``failed_trial_id`` are ignored.
        """
        entry = self.groups[group_id]
        if entry.state != "in_flight":
            raise RuntimeError(f"cannot surgically replace trial in group {group_id} with state={entry.state!r}")
        entry.trials.pop(failed_trial_id, None)
        entry.replaced_trial_ids.add(failed_trial_id)
        entry.replaced_trial_ids.discard(new_trial_id)
        entry.trials[new_trial_id] = TrialRecord(trial_id=new_trial_id, group_id=group_id)
        return entry

    def on_trial_finished(
        self,
        group_id: str,
        trial_id: str,
        *,
        status: TrialStatus,
        current_version: int,
        oldest_version: int | None = None,
        newest_version: int | None = None,
        session_id: str | None = None,
        reward: float | None = None,
        payload_ref: Any = None,
        abort_reason: str | None = None,
        admitted: bool | None = None,
    ) -> GroupEntry | None:
        """Record one terminal trial and promote its group to ``ready`` if ``policy.is_group_ready`` holds.

        Callers that surgically replace infra-failed trials must call ``replace_trial`` instead of
        reporting the replaceable failure here, so the group stays ``in_flight`` while the replacement runs.
        When ``oldest_version`` is omitted, any earliest version already recorded by ``on_trial_started`` is kept.
        """
        entry = self.groups.get(group_id)
        if entry is None or entry.state in ("taken", "consumed", "dropped") or trial_id in entry.replaced_trial_ids:
            return entry
        record = entry.trials.get(trial_id)
        if record is None:
            record = TrialRecord(trial_id=trial_id, group_id=group_id)
            entry.trials[trial_id] = record
        record.status = status
        if oldest_version is not None:
            record.oldest_version = (
                oldest_version if record.oldest_version is None else min(record.oldest_version, oldest_version)
            )
        if newest_version is not None:
            record.newest_version = (
                newest_version if record.newest_version is None else max(record.newest_version, newest_version)
            )
        if session_id is not None:
            record.session_id = session_id
        record.reward = reward
        record.payload_ref = payload_ref
        record.abort_reason = abort_reason
        record.admitted = admitted
        if entry.state == "in_flight" and self.policy.is_group_ready(entry, current_version=current_version):
            entry.state = "ready"
            entry.ready_at = time.monotonic()
            self.capacity.on_group_ready()
        return entry

    def mark_group_ready_from_receipt(
        self,
        group_id: str,
        *,
        trials: Sequence[TrialRecord],
        current_version: int,
        metadata: dict[str, Any] | None = None,
    ) -> GroupEntry:
        """Promote a launched group directly from a pre-existing completed receipt (e.g. cold restart).

        Callers must filter receipts to trials sampled at or below the restored checkpoint version
        (``newest_version <= current_version``, within ``[c - S, c]``); post-checkpoint receipts from
        ``v + 1`` or later are rejected with ``ValueError`` before mutating buffer state.
        """
        entry = self.groups[group_id]
        for record in trials:
            if record.newest_version is not None and record.newest_version > current_version:
                raise ValueError(
                    f"saved receipt for group {group_id} trial {record.trial_id} has newest_version="
                    f"{record.newest_version} ahead of current_version={current_version}"
                )
        if metadata:
            entry.metadata.update(metadata)
        for record in trials:
            entry.trials[record.trial_id] = record
        if entry.state == "in_flight":
            if not self.policy.is_group_ready(entry, current_version=current_version):
                raise ValueError(f"saved receipt for group {group_id} does not satisfy readiness rule")
            entry.state = "ready"
            entry.ready_at = time.monotonic()
            self.capacity.on_group_ready()
        return entry

    def drop_group(self, group_id: str, *, record_dropped_uid: bool = True) -> GroupEntry | None:
        """Drop a group and immediately reclaim its capacity slot."""
        entry = self.groups.get(group_id)
        if entry is None or entry.state in ("taken", "consumed", "dropped"):
            return entry
        from_state: ActiveSlotState = "ready" if entry.state == "ready" else "in_flight"
        entry.state = "dropped"
        self.capacity.on_group_dropped(from_state=from_state)
        if record_dropped_uid:
            self.dropped_uids.add(entry.prompt_uid)
        self.groups.pop(group_id, None)
        return entry

    def try_take_batch(
        self,
        *,
        current_version: int,
        groups_per_update: int | None = None,
    ) -> tuple[list[GroupEntry], list[GroupEntry]]:
        """Attempt to select ``groups_per_update`` ready groups for the current training step.

        Any groups returned as dropped by ``QueuePolicy.select_batch`` are removed immediately and
        their capacity slots are returned to ``CapacityController``. Selected groups move from ``ready``
        to ``taken`` (counting toward ``capacity.pending_commit``, not ``capacity.ready``) until
        ``commit_consumed`` transitions them to ``consumed`` or ``dropped`` after training + weight
        publication (preventing new groups from launching at the pre-publish weight version ``v``).
        """
        need = self.groups_per_update if groups_per_update is None else groups_per_update
        if type(self.policy) is FIFOPolicy:
            selected, dropped = self.policy.select_batch(
                self.ready_groups,
                in_flight_groups=self.in_flight_groups,
                groups_per_update=need,
                current_version=current_version,
                step_groups=self.groups_per_update,
            )
        else:
            selected, dropped = self.policy.select_batch(
                self.ready_groups,
                in_flight_groups=self.in_flight_groups,
                groups_per_update=need,
                current_version=current_version,
            )
        for group in dropped:
            self.drop_group(group.group_id, record_dropped_uid=True)
        if len(selected) < need:
            return [], dropped
        for group in selected:
            group.state = "taken"
            self.groups.pop(group.group_id, None)
            self._pending_commit[group.group_id] = group
        self.capacity.on_group_taken(len(selected))
        return selected, dropped

    def commit_consumed(self, groups: Sequence[GroupEntry], *, counted: bool = True) -> None:
        """Finalize taken groups and release ``pending_commit`` capacity slots after publish (or uncounted step)."""
        target = self.consumed_uids if counted else self.dropped_uids
        final_state: GroupState = "consumed" if counted else "dropped"
        released = 0
        for group in groups:
            target.add(group.prompt_uid)
            pending = self._pending_commit.pop(group.group_id, None)
            if pending is not None:
                pending.state = final_state
                released += 1
            elif group.state == "taken":
                group.state = final_state
        if released:
            if counted:
                self.capacity.on_group_consumed(released)
            else:
                for _ in range(released):
                    self.capacity.on_group_dropped(from_state="taken")

    def on_version_published(self, new_version: int) -> None:
        """Notify the active ``QueuePolicy`` of a published policy version."""
        self.policy.on_version_published(
            self.in_flight_groups,
            self.ready_groups,
            new_version=new_version,
        )

    def compact_epoch(self, epoch: int, epoch_size: int) -> bool:
        """Compact ``epoch`` into ``completed_epoch_watermark`` once all ``epoch_size`` UIDs are done."""
        self.completed_epoch_watermark, advanced = compact_epoch_uids(
            self.consumed_uids, self.dropped_uids, self.completed_epoch_watermark, epoch=epoch, epoch_size=epoch_size
        )
        return advanced

    def compact_completed_epochs(self, epoch_size: int) -> int:
        """Advance ``completed_epoch_watermark`` through all contiguous completed epochs."""
        self.completed_epoch_watermark, compacted = compact_all_completed_epochs(
            self.consumed_uids, self.dropped_uids, self.completed_epoch_watermark, epoch_size
        )
        return compacted

    def uid_state(self) -> dict[str, Any]:
        """Minimal order-agnostic checkpoint state for crash/preemption recovery."""
        return {
            "consumed_uids": sorted(self.consumed_uids),
            "dropped_uids": sorted(self.dropped_uids),
            "completed_epoch_watermark": self.completed_epoch_watermark,
            "next_submit_seq": self.next_submit_seq,
        }

    def load_uid_state(self, state: dict[str, Any]) -> None:
        self.consumed_uids = set(state.get("consumed_uids", ()))
        self.dropped_uids = set(state.get("dropped_uids", state.get("filtered_uids", ())))
        self.completed_epoch_watermark = int(state.get("completed_epoch_watermark", -1))
        self.next_submit_seq = int(state.get("next_submit_seq", 0))
        self.groups.clear()
        self._pending_commit.clear()
        self.capacity.reset_inflight()


class AsyncPromptSource:
    """Order-agnostic prompt-group source backed by ``consumed_uids``, ``dropped_uids``, and epoch watermark.

    Iterates deterministically over a prompt stream (or multi-epoch deterministic task deck) while
    skipping any prompt UID already committed, compacted below ``completed_epoch_watermark``, or
    permanently dropped, so cold restart never retrains committed groups even after out-of-order
    completion or drops.
    """

    def __init__(
        self,
        next_raw: Callable[[], tuple[str, Any] | None],
        *,
        consumed_uids: Iterable[str] = (),
        dropped_uids: Iterable[str] = (),
        completed_epoch_watermark: int = -1,
    ) -> None:
        self._next_raw = next_raw
        self.consumed_uids: set[str] = set(consumed_uids)
        self.dropped_uids: set[str] = set(dropped_uids)
        self.completed_epoch_watermark: int = completed_epoch_watermark
        self.outstanding_uids: set[str] = set()
        self._outstanding_payloads: dict[str, Any] = {}
        self._requeued: deque[tuple[str, Any]] = deque()

    def is_done(self, uid: str) -> bool:
        """Whether ``uid`` is already consumed, dropped, or belongs to a compacted epoch."""
        if uid in self.consumed_uids or uid in self.dropped_uids:
            return True
        epoch, _ = parse_epoch_uid(uid)
        return epoch is not None and epoch <= self.completed_epoch_watermark

    def next_group(self) -> tuple[str, Any] | None:
        """Return the next ``(prompt_uid, payload)`` not yet consumed, compacted, dropped, or outstanding."""
        while self._requeued:
            uid, payload = self._requeued.popleft()
            if uid in self.outstanding_uids or self.is_done(uid):
                continue
            self.outstanding_uids.add(uid)
            self._outstanding_payloads[uid] = payload
            return uid, payload
        while True:
            item = self._next_raw()
            if item is None:
                return None
            uid, payload = item
            if uid in self.outstanding_uids or self.is_done(uid):
                continue
            self.outstanding_uids.add(uid)
            self._outstanding_payloads[uid] = payload
            return uid, payload

    def mark_consumed(self, uids: Iterable[str]) -> None:
        for uid in uids:
            self.outstanding_uids.discard(uid)
            self._outstanding_payloads.pop(uid, None)
            self.consumed_uids.add(uid)

    def mark_dropped(self, uids: Iterable[str]) -> None:
        for uid in uids:
            self.outstanding_uids.discard(uid)
            self._outstanding_payloads.pop(uid, None)
            self.dropped_uids.add(uid)

    def release_outstanding(self, uids: Iterable[str], *, requeue: bool = True) -> None:
        for uid in uids:
            self.outstanding_uids.discard(uid)
            payload = self._outstanding_payloads.pop(uid, None)
            if requeue and payload is not None and not self.is_done(uid):
                self._requeued.append((uid, payload))

    def compact_epoch(self, epoch: int, epoch_size: int) -> bool:
        """Compact ``epoch`` into ``completed_epoch_watermark`` once all ``epoch_size`` UIDs are terminal."""
        self.completed_epoch_watermark, advanced = compact_epoch_uids(
            self.consumed_uids, self.dropped_uids, self.completed_epoch_watermark, epoch=epoch, epoch_size=epoch_size
        )
        return advanced

    def compact_completed_epochs(self, epoch_size: int) -> int:
        """Advance ``completed_epoch_watermark`` through all contiguous completed epochs."""
        self.completed_epoch_watermark, compacted = compact_all_completed_epochs(
            self.consumed_uids, self.dropped_uids, self.completed_epoch_watermark, epoch_size
        )
        return compacted

    def state_dict(self) -> dict[str, Any]:
        return {
            "consumed_uids": sorted(self.consumed_uids),
            "dropped_uids": sorted(self.dropped_uids),
            "completed_epoch_watermark": self.completed_epoch_watermark,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.consumed_uids = set(state.get("consumed_uids", ()))
        self.dropped_uids = set(state.get("dropped_uids", state.get("filtered_uids", ())))
        self.completed_epoch_watermark = int(state.get("completed_epoch_watermark", -1))
        self.outstanding_uids.clear()
        self._outstanding_payloads.clear()
        self._requeued.clear()

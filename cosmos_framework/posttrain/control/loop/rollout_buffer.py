# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Unified prompt-group rollout buffer, bounded capacity backpressure, pluggable queue policies, and UID resume state.

Shared across Harbor multi-turn agent GRPO and served single-turn GRPO on disaggregated GPUs.
Defaults to strict ``SubmissionOrderFIFOPolicy`` while exposing ``QueuePolicy`` for alternative readiness and selection
strategies.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from cosmos_framework.posttrain.roles.rollout.serving.versions import TokenVersionBounds

from cosmos_framework.posttrain.control.loop.group_filter import REWARD_DROP_REASONS
from cosmos_framework.posttrain.utils.log import logger

TrialStatus = Literal["running", "completed", "failed", "aborted", "staleness_aborted"]
GroupState = Literal["in_flight", "ready", "taken", "consumed", "dropped"]
ActiveSlotState = Literal["in_flight", "ready", "taken"]

TERMINAL_TRIAL_STATUSES = frozenset({"completed", "failed", "aborted", "staleness_aborted"})
# Common retry reasons. Agent admission handles reward filters and retry budgets separately.
RETRYABLE_DROP_REASONS = frozenset({"stale", "incomplete", "version_error"})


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
    # Sampled bounds: the oldest and newest weight versions over every output span the trial recorded (subagent and
    # context-only calls and masked answers included). Set once when it finishes; never merged with admission.
    oldest_version: int | None = None
    newest_version: int | None = None
    # The weight version its session was admitted under, used for integrity checks (no output before it) and, while
    # the trial is still running, as a provisional lower bound. Admission alone never makes a group stale.
    admitted_version: int | None = None
    session_id: str | None = None
    reward: float | None = None
    payload_ref: Any = None
    abort_reason: str | None = None
    admitted: bool | None = None
    exception_type: str | None = None
    filtered: str | None = None
    infra_error: bool = False
    version_token_counts: dict[int, int] | None = None
    # Versions of the tokens this trial trains on (its final loss mask); None when it trains none. Set once when it
    # finishes, never merged with launch or start versions.
    trained_versions: TokenVersionBounds | None = None
    # The training rows its admission gives it (``Admission.trained_rows``); None when the caller does not report
    # them (single-turn), which counts as trainable.
    trained_rows: int | None = None

    @property
    def is_unexpected_crash(self) -> bool:
        """True when a terminal trial failed from an unexpected infra/runtime crash rather than model or staleness error."""
        if self.status == "completed" and self.admitted is not False:
            return False
        if self.exception_type in {"AgentTimeoutError", "ContextLengthExceededError", "MaxTokensExceeded"}:
            return False
        if self.status == "staleness_aborted":
            return False
        if self.abort_reason in {"INVALID_VISION_TOKENS", "staleness_aborted", "shutdown", "proxy_aborted"}:
            return False
        if isinstance(self.abort_reason, str):
            lower = self.abort_reason.lower()
            if (
                "outside [" in self.abort_reason
                or "admitted under weight version" in self.abort_reason
                or "context length" in lower
                or "context_length" in lower
                or "maximum context" in lower
                or "max_tokens" in lower
            ):
                return False
        if self.infra_error:
            return True
        if self.abort_reason == "unscored":
            return False
        if self.status == "failed":
            return True
        return self.admitted is False and self.abort_reason in {"no stored trajectory", "attempt failed"}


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
    def admitted_trials(self) -> list[TrialRecord]:
        """Trials eligible for training (including filtered placeholders admitted by ``AgentEpisodeRole``): admitted
        Harbor trials whatever their status, so a scored failure such as a kept ``AgentTimeoutError`` counts, and
        completed single-turn trials (``admitted is None``). The staleness rule ages a group by these members."""
        return [
            t for t in self.trials.values() if t.admitted is True or (t.status == "completed" and t.admitted is None)
        ]

    @property
    def usable_trials(self) -> list[TrialRecord]:
        """Admitted trials that are not filtered out (i.e. contribute actual training rows)."""
        return [t for t in self.admitted_trials if t.filtered is None]

    @property
    def aborted_trials(self) -> list[TrialRecord]:
        return [t for t in self.trials.values() if t.status in ("aborted", "staleness_aborted")]

    @property
    def in_flight_trial_count(self) -> int:
        if self.metadata.get("pending_preflight"):
            # Sample-granularity admission must charge the whole reservation before trial IDs exist.
            return self.target_size
        return sum(1 for trial in self.trials.values() if trial.status not in TERMINAL_TRIAL_STATUSES)

    @property
    def all_terminal(self) -> bool:
        return len(self.trials) >= self.target_size and all(
            trial.status in TERMINAL_TRIAL_STATUSES for trial in self.trials.values()
        )

    def can_keep_partial(self, min_group_size: int, *, require_usable: bool = False) -> bool:
        """Usage-A fault-tolerant completeness: all trials terminal, >= ``min_group_size`` usable (unfiltered)
        admitted trials, and every missing trial failed from an unexpected infra/runtime crash or was stopped by the
        proxy for its weight version span (``staleness_aborted``), never ``AgentTimeoutError``. A stale gap leans the
        group toward shorter trajectories, which span fewer versions; ``min_group_size`` unset keeps full groups only."""
        if not self.all_terminal:
            return False
        admitted = self.admitted_trials
        usable = self.usable_trials
        if len(admitted) >= self.target_size:
            return len(usable) >= min_group_size if require_usable else True
        if len(usable) < min_group_size:
            return False
        admitted_ids = {trial.trial_id for trial in admitted}
        return all(
            trial.is_unexpected_crash or trial.status == "staleness_aborted"
            for trial in self.trials.values()
            if trial.trial_id not in admitted_ids
        )

    @property
    def retryable_drop(self) -> bool:
        """Only the built-in queue filter opts a reward rejection into prompt retry."""
        reason = self.metadata.get("drop_reason")
        return reason in RETRYABLE_DROP_REASONS or (
            not self.metadata.get("unified_admission")
            and reason in REWARD_DROP_REASONS
            and reason in self.metadata.get("drop_reasons", ())
        )

    def effective_rewards(self, *, timeout_policy: str | None = None) -> list[float]:
        """Training-effective rewards across valid members for group filtering."""
        if isinstance(raw_rewards := self.metadata.get("rewards"), Sequence) and not isinstance(
            raw_rewards, (str, bytes)
        ):
            return [float(value) for value in raw_rewards if value is not None]
        rewards: list[float] = []
        for trial in self.admitted_trials:
            if trial.filtered is not None:
                continue
            if timeout_policy == "zero" and trial.exception_type == "AgentTimeoutError":
                rewards.append(0.0)
            elif trial.reward is not None:
                rewards.append(float(trial.reward))
        return rewards

    @property
    def oldest_version(self) -> int | None:
        """Live minimum across all trials, running ones included: a finished trial's sampled ``oldest_version``, a
        running one's ``admitted_version`` (provisional; only a lower bound on what it will sample)."""
        versions = [
            t.oldest_version if t.oldest_version is not None else t.admitted_version
            for t in self.trials.values()
            if t.oldest_version is not None or t.admitted_version is not None
        ]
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

    @property
    def age_version(self) -> int | None:
        """The version a staleness check ages this group by: the oldest recorded output of its ``admitted_trials``.

        As in Miles (``group_weight_version_stats``), every recorded output span counts, before loss masking: a masked
        answer keeps its reward in the group baseline and a subagent's or context-only call shaped the trajectory, so
        either makes the group as old as its version. The admission version does not count. ``None`` without any
        versioned admitted trial.
        """
        sampled = [t.oldest_version for t in self.admitted_trials if t.oldest_version is not None]
        return min(sampled) if sampled else None

    @property
    def trained_age_version(self) -> int | None:
        """Diagnostic only: the version of the oldest token the ``admitted_trials`` train (their final loss masks)."""
        trained = [t.trained_versions.oldest_version for t in self.admitted_trials if t.trained_versions is not None]
        return min(trained) if trained else None


def version_drop_reason(group: GroupEntry, *, current_version: int, max_version_lag: int) -> tuple[str, str] | None:
    """Return ``(drop_reason, detail)`` when ``group`` may not train at ``current_version``, else ``None``.

    The one staleness rule for every ``QueuePolicy`` and path (live selection, binding, single-turn handover,
    checkpoint restore): ``"stale"`` when ``GroupEntry.age_version`` (the oldest recorded output of any admitted
    member, masked ones and scored failures included) lags ``current_version`` by more than ``max_version_lag`` weight versions (negative:
    unbounded), as Miles' async buffer drops a group at consumption. Neither ``launch_version`` nor a session's
    ``admitted_version`` ages a group: a session admitted at ``v`` whose first output is at ``v + 1`` is still
    eligible at trainer ``v + 3`` with a lag of 2. Missing or contradictory version data is a ``"version_error"`` so
    those samples stay out of training: an admitted trial without ``oldest_version``, ``newest < oldest``, output
    before its admission, trained versions outside the sampled ones, or any version ahead of the trainer. Only a
    rowless filtered placeholder (an unscored setup failure) may lack versions: it neither trains nor joins the
    group baseline.
    """
    if group.launch_version > current_version:
        return (
            "version_error",
            f"launched at version {group.launch_version}, ahead of trainer version {current_version}",
        )
    for trial in group.admitted_trials:
        oldest, newest = trial.oldest_version, trial.newest_version
        if oldest is None:
            if trial.trained_rows == 0 and trial.filtered is not None:
                continue
            return "version_error", f"trial {trial.trial_id} has no recorded sampled weight version"
        top = oldest if newest is None else newest
        if top < oldest or top > current_version:
            return "version_error", (
                f"trial {trial.trial_id} sampled versions [{oldest}, {newest}] are inconsistent with trainer "
                f"version {current_version}"
            )
        if trial.admitted_version is not None and oldest < trial.admitted_version:
            return "version_error", (
                f"trial {trial.trial_id} sampled version {oldest} predates its admission at {trial.admitted_version}"
            )
        if (trained := trial.trained_versions) is not None:
            upper = current_version if newest is None else newest
            if trained.oldest_version < oldest or trained.newest_version > upper:
                return "version_error", (
                    f"trial {trial.trial_id} trained versions [{trained.oldest_version}, {trained.newest_version}] "
                    f"fall outside its sampled versions [{oldest}, {newest}] at trainer version {current_version}"
                )
    age = group.age_version
    if age is not None and 0 <= max_version_lag < current_version - age:
        return "stale", f"age version {age} lags trainer version {current_version} by more than {max_version_lag}"
    return None


def window_candidates(
    ready_groups: Sequence[GroupEntry],
    in_flight_groups: Sequence[GroupEntry],
    *,
    groups_per_update: int,
    window: int | None,
) -> list[GroupEntry]:
    """Ready groups a policy may choose from, in submission order: all of them when ``window`` is ``None``, else
    those among the oldest ``groups_per_update + window`` active groups. In-flight groups keep their place, so with
    ``window=0`` a slow head group blocks the batch until it is ready or dropped."""
    if window is None:
        return sorted(ready_groups, key=lambda group: group.submit_seq)
    active = sorted((*ready_groups, *in_flight_groups), key=lambda group: group.submit_seq)
    return [group for group in active[: groups_per_update + window] if group.state == "ready"]


class CapacityController:
    """Bounded group- or sample-granularity backpressure with drop-safe capacity-slot reclamation.

    Under ``submission_granularity="group"`` (default), enforces
    ``in_flight + ready + pending_commit <= (max_weight_staleness + 1) * groups_per_update`` when
    ``max_weight_staleness >= 0`` (or relies on explicit ``max_inflight_groups`` when ``-1``). Under
    ``submission_granularity="sample"``, frees capacity as individual trials complete inside straggler
    groups while still bounding total trial-equivalent unconsumed work and the ready buffer.
    """

    def __init__(
        self,
        *,
        groups_per_update: int,
        max_weight_staleness: int,
        max_inflight_groups: int | None = None,
        submission_granularity: str = "group",
        max_ready_groups: int | None = None,
        group_size: int = 1,
    ) -> None:
        if type(groups_per_update) is not int or groups_per_update < 1:
            raise ValueError(f"groups_per_update must be a positive integer, got {groups_per_update!r}")
        if type(max_weight_staleness) is not int or max_weight_staleness < -1:
            raise ValueError(
                f"max_weight_staleness must be -1 (unbounded) or a non-negative integer, got {max_weight_staleness!r}"
            )
        if submission_granularity not in ("group", "sample"):
            raise ValueError(f"submission_granularity must be 'group' or 'sample', got {submission_granularity!r}")
        if max_ready_groups is not None and (type(max_ready_groups) is not int or max_ready_groups < 1):
            raise ValueError(f"max_ready_groups must be a positive integer, got {max_ready_groups!r}")
        if max_ready_groups is not None and max_ready_groups < groups_per_update:
            raise ValueError(
                f"max_ready_groups ({max_ready_groups}) must be >= groups_per_update ({groups_per_update})"
            )
        if type(group_size) is not int or group_size < 1:
            raise ValueError(f"group_size must be a positive integer, got {group_size!r}")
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
        self.submission_granularity = submission_granularity
        self.max_ready_groups = max_ready_groups
        self.group_size = group_size
        self.in_flight = 0
        self.in_flight_trials = 0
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
        if self.submission_granularity == "sample":
            stride = max(1, self.group_size)
            trial_cap = self.max_inflight_groups * stride
            concurrency_headroom = max(0, (trial_cap - self.in_flight_trials) // stride)
            ready_cap = (
                self.max_ready_groups
                if self.max_ready_groups is not None
                else (
                    self.max_unconsumed_groups
                    if self.max_unconsumed_groups is not None
                    else max(2 * self.groups_per_update, self.max_inflight_groups)
                )
            )
            ready_headroom = max(0, ready_cap - (self.ready + self.pending_commit))
            budget = min(concurrency_headroom, ready_headroom)
            limit = self.max_unconsumed_groups
            if limit is not None:
                unconsumed_trials = self.in_flight_trials + (self.ready + self.pending_commit) * stride
                staleness_headroom = max(0, (limit * stride - unconsumed_trials) // stride)
                budget = min(budget, staleness_headroom)
        else:
            concurrency_headroom = self.max_inflight_groups - self.in_flight
            limit = self.max_unconsumed_groups
            if limit is None:
                budget = max(0, concurrency_headroom)
            else:
                staleness_headroom = limit - self.unconsumed
                budget = max(0, min(staleness_headroom, concurrency_headroom))
            if self.max_ready_groups is not None:
                budget = min(budget, max(0, self.max_ready_groups - self.ready))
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
        self.in_flight_trials = 0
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
        """Return ``(selected_groups_for_step, dropped_groups)``.

        ``ready_groups`` holds only groups that passed ``version_drop_reason``; ``AsyncRolloutBuffer`` refuses a
        selection that includes any other group, so a policy never needs its own staleness check.
        """
        ...

    def on_version_published(
        self,
        in_flight: Sequence[GroupEntry],
        ready: Sequence[GroupEntry],
        *,
        new_version: int,
    ) -> None: ...


class SubmissionOrderFIFOPolicy:
    """``async_queue.policy="submission_order_fifo"`` (the sync default): full groups train in the order they were
    launched (``window_candidates`` with ``window=0``).

    A slow group keeps its place: the head waits for it unless the buffer drops it once it is ready. This is not
    miles' fifo, which trains groups in the order they finish; that is ``completion_order_fifo``. Staleness is
    judged by the buffer's shared ``version_drop_reason``; ``launch_budget`` only avoids launching groups that
    would wait too long to stay fresh.
    """

    def __init__(
        self,
        *,
        max_weight_staleness: int,
        submission_granularity: str = "group",
        unused_group_policy: str = "drop",
        min_group_size: int | None = None,
        max_ready_groups: int | None = None,
        max_group_retries: int = 3,
    ) -> None:
        if type(max_weight_staleness) is not int or max_weight_staleness < -1:
            raise ValueError(
                f"max_weight_staleness must be -1 (unbounded) or a non-negative integer, got {max_weight_staleness!r}"
            )
        if type(max_group_retries) is not int or max_group_retries < 1:
            raise ValueError(f"max_group_retries must be a positive integer, got {max_group_retries!r}")
        self.max_weight_staleness = max_weight_staleness
        self.submission_granularity = submission_granularity
        self.unused_group_policy = unused_group_policy
        self._min_group_size = min_group_size
        self.max_ready_groups = max_ready_groups
        self.max_group_retries = max_group_retries

    def min_allowed_version(self, current_version: int) -> int:
        return 0 if self.max_weight_staleness < 0 else max(0, current_version - self.max_weight_staleness)

    def min_group_size(self, target_size: int) -> int:
        return target_size if self._min_group_size is None else min(target_size, self._min_group_size)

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
        del current_version
        budget = capacity.launch_budget(boundary_groups_remaining=boundary_groups_remaining)
        if self.max_weight_staleness >= 0 and pending_commit > 0:
            # While a taken batch is uncommitted, the trainer may advance from v to v + 1 before any
            # active group behind it is consumed. A launch at v placed at index idx = in_flight + ready
            # reaches consume_version = (v + 1) + idx // groups_per_update, which stays within
            # max_weight_staleness iff idx < max_weight_staleness * groups_per_update.
            fifo_headroom = max(0, self.max_weight_staleness * groups_per_update - (in_flight + ready))
            budget = min(budget, fifo_headroom)
        return budget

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
    ) -> tuple[list[GroupEntry], list[GroupEntry]]:
        del current_version
        head = window_candidates(ready_groups, in_flight_groups, groups_per_update=groups_per_update, window=0)
        return (head if len(head) == groups_per_update else []), []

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

    ``max_weight_staleness`` counts updates and sizes capacity. ``max_version_lag`` is the same bound in weight
    versions for ``version_drop_reason``; it defaults to ``max_weight_staleness`` (one version per update) and
    single-turn GRPO passes ``max_weight_staleness * stride`` when one update advances the version by ``stride``.
    """

    def __init__(
        self,
        *,
        groups_per_update: int,
        max_weight_staleness: int,
        policy: QueuePolicy | None = None,
        max_inflight_groups: int | None = None,
        group_size: int = 1,
        submission_granularity: str | None = None,
        max_ready_groups: int | None = None,
        max_version_lag: int | None = None,
    ) -> None:
        self.groups_per_update = groups_per_update
        self.max_weight_staleness = max_weight_staleness
        self.max_version_lag = max_weight_staleness if max_version_lag is None else max_version_lag
        self.policy: QueuePolicy = (
            policy if policy is not None else SubmissionOrderFIFOPolicy(max_weight_staleness=max_weight_staleness)
        )
        resolved_granularity = (
            submission_granularity
            if submission_granularity is not None
            else str(getattr(self.policy, "submission_granularity", "group"))
        )
        resolved_max_ready = (
            max_ready_groups if max_ready_groups is not None else getattr(self.policy, "max_ready_groups", None)
        )
        self.capacity = CapacityController(
            groups_per_update=groups_per_update,
            max_weight_staleness=max_weight_staleness,
            max_inflight_groups=max_inflight_groups,
            submission_granularity=resolved_granularity,
            max_ready_groups=resolved_max_ready,
            group_size=group_size,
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
    def in_flight_trials(self) -> int:
        return sum(g.in_flight_trial_count for g in self.groups.values() if g.state == "in_flight")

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
        self.capacity.in_flight_trials = self.in_flight_trials
        return self.policy.launch_budget(
            current_version=current_version,
            in_flight=self.capacity.in_flight,
            ready=self.capacity.ready,
            # Restored discarded slots reserve capacity, but do not by themselves
            # mean the surviving batch was already taken by the trainer.
            pending_commit=len(self._pending_commit),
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
        if entry.metadata.get("unified_admission") and record.status in TERMINAL_TRIAL_STATUSES:
            return entry
        if session_id is not None:
            record.session_id = session_id
        if admitted_version is not None:
            record.admitted_version = admitted_version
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
        exception_type: str | None = None,
        filtered: str | None = None,
        infra_error: bool = False,
        version_token_counts: dict[int, int] | None = None,
        trained_versions: TokenVersionBounds | None = None,
        trained_rows: int | None = None,
        ready_at: float | None = None,
    ) -> GroupEntry | None:
        """Record one terminal trial and promote its group to ``ready`` if ``policy.is_group_ready`` holds.

        Callers that surgically replace infra-failed trials must call ``replace_trial`` instead of
        reporting the replaceable failure here, so the group stays ``in_flight`` while the replacement runs.
        ``oldest_version``/``newest_version`` are the trial's authoritative sampled bounds and replace any earlier
        value; the admission version recorded by ``on_trial_started`` stays separate (``TrialRecord.admitted_version``).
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
            record.oldest_version = oldest_version
        if newest_version is not None:
            record.newest_version = newest_version
        if session_id is not None:
            record.session_id = session_id
        record.reward = reward
        record.payload_ref = payload_ref
        record.abort_reason = abort_reason
        record.admitted = admitted
        record.exception_type = exception_type
        record.filtered = filtered
        record.infra_error = infra_error
        if version_token_counts is not None:
            record.version_token_counts = dict(version_token_counts)
        record.trained_versions = trained_versions
        record.trained_rows = trained_rows
        if entry.state == "in_flight" and (
            entry.all_terminal
            if entry.metadata.get("unified_admission")
            else self.policy.is_group_ready(entry, current_version=current_version)
        ):
            entry.state = "ready"
            entry.ready_at = time.monotonic() if ready_at is None else float(ready_at)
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

        Every ready group first passes the shared ``version_drop_reason`` check; the policy chooses only among the
        groups that pass, and its selection is checked again so no policy can train a group outside them. Groups
        that fail, and any the policy drops, are removed immediately and their capacity slots are returned to
        ``CapacityController``. Selected groups move from ``ready`` to ``taken`` (counting toward
        ``capacity.pending_commit``, not ``capacity.ready``) until ``commit_consumed`` transitions them to
        ``consumed`` or ``dropped`` after training + weight publication (preventing new groups from launching at
        the pre-publish weight version ``v``).
        """
        need = self.groups_per_update if groups_per_update is None else groups_per_update
        eligible: list[GroupEntry] = []
        dropped: list[GroupEntry] = []
        for group in self.ready_groups:
            (dropped if self._fails_version_check(group, current_version) else eligible).append(group)
        selected, policy_dropped = self.policy.select_batch(
            eligible,
            in_flight_groups=self.in_flight_groups,
            groups_per_update=need,
            current_version=current_version,
        )
        dropped.extend(policy_dropped)
        eligible_ids = {id(group) for group in eligible}
        checked: list[GroupEntry] = []
        for group in selected:
            if id(group) not in eligible_ids:
                raise ValueError(
                    f"{type(self.policy).__name__} selected group {group.group_id} (state={group.state!r}), which "
                    "is not one of the ready groups that passed the version check"
                )
            (dropped if self._fails_version_check(group, current_version) else checked).append(group)
        unused_policy = str(getattr(self.policy, "unused_group_policy", "drop"))
        for group in dropped:
            # Leave the UID available until the caller checks the shared per-prompt retry budget.
            requeue = unused_policy == "retry" and group.retryable_drop
            self.drop_group(group.group_id, record_dropped_uid=not requeue)
        selected = checked
        if len(selected) < need:
            return [], dropped
        self.take_ready(selected)
        return selected, dropped

    def take_ready(self, selected: Sequence[GroupEntry]) -> None:
        """Move a policy selection or its same-UID retries into the publication barrier."""
        if any(self.groups.get(g.group_id) is not g or g.state != "ready" for g in selected):
            raise ValueError("cannot take an inactive or incomplete prompt group")
        for group in selected:
            group.state = "taken"
            self.groups.pop(group.group_id, None)
            self._pending_commit[group.group_id] = group
        self.capacity.on_group_taken(len(selected))

    def _fails_version_check(self, group: GroupEntry, current_version: int) -> bool:
        if group.metadata.get("unified_admission"):
            # The Env cell filters stale siblings individually at binding, including on retry.
            return False
        verdict = version_drop_reason(group, current_version=current_version, max_version_lag=self.max_version_lag)
        if verdict is None:
            return False
        reason, detail = verdict
        group.metadata["drop_reason"] = reason
        group.metadata["drop_detail"] = detail
        if reason == "version_error":
            logger.warning(f"keeping group {group.group_id} (prompt {group.prompt_uid}) out of training: {detail}")
        return True

    def commit_consumed(
        self, groups: Sequence[GroupEntry], *, counted: bool = True, record_dropped_uid: bool = True
    ) -> None:
        """Finalize taken groups and release ``pending_commit`` capacity slots after publish (or uncounted step)."""
        target = self.consumed_uids if counted else self.dropped_uids
        final_state: GroupState = "consumed" if counted else "dropped"
        released = 0
        for group in groups:
            if counted or record_dropped_uid:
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
        max_retries: int | None = None,
    ) -> None:
        if max_retries is not None and (type(max_retries) is not int or max_retries < 1):
            raise ValueError(f"max_retries must be None or a positive integer, got {max_retries!r}")
        self._next_raw = next_raw
        self.consumed_uids: set[str] = set(consumed_uids)
        self.dropped_uids: set[str] = set(dropped_uids)
        self.completed_epoch_watermark: int = completed_epoch_watermark
        self.max_retries: int | None = max_retries
        self.outstanding_uids: set[str] = set()
        self._outstanding_payloads: dict[str, Any] = {}
        self._requeued: deque[tuple[str, Any]] = deque()
        self._retry_counts: dict[str, int] = {}

    def is_done(self, uid: str) -> bool:
        """Whether ``uid`` is already consumed, dropped, or belongs to a compacted epoch."""
        if uid in self.consumed_uids or uid in self.dropped_uids:
            return True
        epoch, _ = parse_epoch_uid(uid)
        return epoch is not None and epoch <= self.completed_epoch_watermark

    def can_retry(self, uid: str) -> bool:
        """Whether ``uid`` still has retry budget remaining under ``max_retries``."""
        if self.is_done(uid):
            return False
        if self.max_retries is None:
            return True
        return self._retry_counts.get(uid, 0) < self.max_retries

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
            self._retry_counts.pop(uid, None)
            self.consumed_uids.add(uid)

    def mark_dropped(self, uids: Iterable[str]) -> None:
        for uid in uids:
            self.outstanding_uids.discard(uid)
            self._outstanding_payloads.pop(uid, None)
            self._retry_counts.pop(uid, None)
            self.dropped_uids.add(uid)

    def requeue_pending(self, uid: str) -> None:
        """Return a reserved prompt whose retry budget is already charged in its receipt."""
        payload = self._outstanding_payloads.pop(uid)
        self.outstanding_uids.remove(uid)
        self._requeued.append((uid, payload))

    def release_outstanding(self, uids: Iterable[str], *, requeue: bool = True) -> None:
        for uid in uids:
            self.outstanding_uids.discard(uid)
            payload = self._outstanding_payloads.pop(uid, None)
            if requeue and payload is not None and not self.is_done(uid):
                if self.max_retries is not None and self._retry_counts.get(uid, 0) >= self.max_retries:
                    self._retry_counts.pop(uid, None)
                    self.dropped_uids.add(uid)
                    continue
                self._retry_counts[uid] = self._retry_counts.get(uid, 0) + 1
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
        state: dict[str, Any] = {
            "consumed_uids": sorted(self.consumed_uids),
            "dropped_uids": sorted(self.dropped_uids),
            "completed_epoch_watermark": self.completed_epoch_watermark,
        }
        if self._retry_counts:
            state["retry_counts"] = dict(sorted(self._retry_counts.items()))
        if self._requeued:
            state["requeued"] = [[uid, payload] for uid, payload in self._requeued]
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.consumed_uids = set(state.get("consumed_uids", ()))
        self.dropped_uids = set(state.get("dropped_uids", state.get("filtered_uids", ())))
        self.completed_epoch_watermark = int(state.get("completed_epoch_watermark", -1))
        self.outstanding_uids.clear()
        self._outstanding_payloads.clear()
        self._requeued.clear()
        self._retry_counts = {
            str(uid): int(count) for uid, count in (state.get("retry_counts") or {}).items() if int(count) > 0
        }
        for pair in state.get("requeued") or ():
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                uid = str(pair[0])
                if not self.is_done(uid):
                    self._requeued.append((uid, pair[1]))

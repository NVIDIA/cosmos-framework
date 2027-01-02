# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Configurable async queue policies, custom-policy loader, and staleness telemetry for ``AsyncRolloutBuffer``.

Provides ``AsyncQueueConfig`` (shared by single-turn ``GRPOConfig`` and multi-turn ``AgentGRPOConfig``),
``SlidingWindowPolicy`` (unbounded ready-first or bounded out-of-order windowing with sample-level
backfill, reward filtering, prompt retry, and fault-tolerant ``min_group_size``), a dynamic loader
for user-defined ``QueuePolicy`` implementations, and shared batch staleness metrics.

The two FIFO policies differ in what "first" means:

- ``submission_order_fifo`` (``SubmissionOrderFIFOPolicy``): groups train in the order they were
  launched, so one slow group holds back every group launched after it.
- ``completion_order_fifo``: groups train in the order they finished, from every finished group that is
  still fresh, so a slow group holds back nobody. This is what miles calls ``fifo``
  (``--async-data-buffer-selection fifo``). It is ``SlidingWindowPolicy`` with no window and
  ``selection="completion_order"``.

An unset ``policy`` resolves by mode (``AsyncQueueConfig.resolved_policy``): ``completion_order_fifo`` for async runs
(``max_weight_staleness != 0``), ``submission_order_fifo`` for sync runs. Async agent MOPD always uses
``submission_order_fifo`` (``MOPDAsyncController``).

The old name ``fifo`` is still accepted and means ``submission_order_fifo`` (launch order), NOT miles' ``fifo``
(finish order, our ``completion_order_fifo``). It is kept only so existing configs and registered runs load and resume
unchanged; loading it logs a warning.
"""

from __future__ import annotations

import importlib
import inspect
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from cosmos_framework.posttrain.control.loop.group_filter import GroupFilterConfig
from cosmos_framework.posttrain.control.loop.rollout_buffer import (
    CapacityController,
    GroupEntry,
    QueuePolicy,
    SubmissionOrderFIFOPolicy,
    window_candidates,
)
from cosmos_framework.posttrain.utils.log import logger

QUEUE_POLICIES: tuple[str, ...] = ("submission_order_fifo", "completion_order_fifo", "sliding_window")
# Our pre-rename name for ``submission_order_fifo`` (launch order). Unlike miles' ``fifo`` (finish order, our
# ``completion_order_fifo``). Accepted so existing configs and registered runs keep loading; never written by us.
LEGACY_FIFO_POLICY = "fifo"
BUFFER_SELECTIONS: tuple[str, ...] = ("oldest_first", "completion_order", "random")
SUBMISSION_GRANULARITIES: tuple[str, ...] = ("group", "sample")
UNUSED_GROUP_POLICIES: tuple[str, ...] = ("drop", "retry")

_REQUIRED_POLICY_METHODS: tuple[str, ...] = (
    "launch_budget",
    "is_group_ready",
    "select_batch",
    "on_version_published",
)


@dataclass
class AsyncQueueConfig:
    """Nested configuration for async rollout scheduling and staleness control.

    Uses plain ``str`` fields rather than ``Literal`` so Hydra / OmegaConf structured configs accept
    CLI overrides directly (e.g. ``rl.async_queue.policy=sliding_window``). ``policy=None`` means "not set": it
    resolves by mode (``resolved_policy``), so an explicit value always wins and a run can tell the two apart.
    """

    policy: str | None = None
    window: int | None = None
    selection: str = "oldest_first"
    submission_granularity: str = "group"
    unused_group_policy: str = "drop"
    group_filter: GroupFilterConfig = field(default_factory=GroupFilterConfig)
    min_group_size: int | None = None
    max_ready_groups: int | None = None
    max_group_retries: int = 3
    async_release_collections: bool = False
    seed: int = 0
    policy_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.policy is not None and (not isinstance(self.policy, str) or not self.policy.strip()):
            raise ValueError(f"async_queue.policy must be None or a non-empty string, got {self.policy!r}")
        if self.policy == LEGACY_FIFO_POLICY:
            # Kept verbatim (not rewritten) so a registered run's declaration stays the same on resume.
            logger.warning(
                "async_queue.policy='fifo' is the old name of 'submission_order_fifo': groups train in launch order, "
                "so a slow group holds back the ones behind it. This is NOT miles' fifo, which trains groups in the "
                "order they finish ('completion_order_fifo'). Please write 'submission_order_fifo'."
            )
        if (
            self.policy is not None
            and self.policy not in QUEUE_POLICIES
            and self.policy != LEGACY_FIFO_POLICY
            and ":" not in self.policy
        ):
            raise ValueError(
                f"async_queue.policy must be one of {QUEUE_POLICIES} or a 'module:symbol' path, got {self.policy!r}"
            )
        if self.window is not None and (type(self.window) is not int or self.window < 0):
            raise ValueError(f"async_queue.window must be None or a non-negative integer, got {self.window!r}")
        if self.selection not in BUFFER_SELECTIONS:
            raise ValueError(f"async_queue.selection must be one of {BUFFER_SELECTIONS}, got {self.selection!r}")
        if self.submission_granularity not in SUBMISSION_GRANULARITIES:
            raise ValueError(
                f"async_queue.submission_granularity must be one of {SUBMISSION_GRANULARITIES}, "
                f"got {self.submission_granularity!r}"
            )
        if self.unused_group_policy not in UNUSED_GROUP_POLICIES:
            raise ValueError(
                f"async_queue.unused_group_policy must be one of {UNUSED_GROUP_POLICIES}, "
                f"got {self.unused_group_policy!r}"
            )
        self.group_filter = GroupFilterConfig.from_mapping(self.group_filter)
        self.group_filter.resolve_minimum(self.min_group_size)
        if self.policy is not None and ":" in self.policy and self.group_filter.to_dict():
            raise ValueError("async_queue.group_filter is unsupported for custom policies")
        if self.max_ready_groups is not None and (type(self.max_ready_groups) is not int or self.max_ready_groups < 1):
            raise ValueError(
                f"async_queue.max_ready_groups must be None or a positive integer, got {self.max_ready_groups!r}"
            )
        if type(self.max_group_retries) is not int or self.max_group_retries < 1:
            raise ValueError(
                f"async_queue.max_group_retries must be a positive integer, got {self.max_group_retries!r}"
            )
        if not isinstance(self.async_release_collections, bool):
            raise TypeError(
                f"async_queue.async_release_collections must be a bool, got {self.async_release_collections!r}"
            )
        if type(self.seed) is not int:
            raise TypeError(f"async_queue.seed must be an int, got {self.seed!r}")
        if not isinstance(self.policy_kwargs, Mapping):
            raise TypeError(f"async_queue.policy_kwargs must be a mapping, got {type(self.policy_kwargs).__name__}")
        self.policy_kwargs = dict(self.policy_kwargs)
        if self.canonical_policy in (None, "submission_order_fifo", "completion_order_fifo"):
            # Both FIFO policies fix the window and the order; only sliding_window and custom policies take them. An
            # unset policy is one of them in either mode.
            if self.window is not None:
                raise ValueError("async_queue.window requires async_queue.policy='sliding_window' (or a custom policy)")
            if self.selection != "oldest_first":
                raise ValueError(
                    "async_queue.selection requires async_queue.policy='sliding_window' (or a custom policy)"
                )
            if self.policy_kwargs:
                raise ValueError("async_queue.policy_kwargs is only valid with a custom 'module:symbol' policy")
        if self.canonical_policy == "submission_order_fifo":
            if self.submission_granularity != "group":
                raise ValueError(
                    "async_queue.submission_granularity='sample' requires async_queue.policy='sliding_window' or "
                    "'completion_order_fifo' (or a custom policy)"
                )
            if self.group_filter.filters_rewards:
                raise ValueError(
                    "async_queue.group_filter reward filtering requires async_queue.policy='sliding_window' "
                    "or 'completion_order_fifo'"
                )

    @property
    def resolved_min_group_size(self) -> int | None:
        return self.group_filter.resolve_minimum(self.min_group_size)

    @property
    def canonical_policy(self) -> str | None:
        """``policy`` with the old name ``fifo`` read as ``submission_order_fifo`` (launch order, not miles' fifo)."""
        return "submission_order_fifo" if self.policy == LEGACY_FIFO_POLICY else self.policy

    def is_default(self) -> bool:
        return self == AsyncQueueConfig()

    def is_sync_default(self) -> bool:
        """True when nothing here asks for async scheduling: every field at its default, the policy unset or set to
        the sync order (``submission_order_fifo``). What a sync run accepts."""
        return (
            self.canonical_policy in (None, "submission_order_fifo")
            and replace(self, policy=None) == AsyncQueueConfig()
        )

    def resolved_policy(self, *, async_enabled: bool) -> str:
        """The policy a run uses: the set one, else ``completion_order_fifo`` when async (a slow group then holds back
        no ready group) and ``submission_order_fifo`` when sync."""
        if self.policy is not None:
            return "submission_order_fifo" if self.policy == LEGACY_FIFO_POLICY else self.policy
        return "completion_order_fifo" if async_enabled else "submission_order_fifo"

    def to_dict(self) -> dict[str, Any]:
        default = AsyncQueueConfig()
        result = {
            key: value
            for key, value in asdict(self).items()
            if key != "group_filter" and value != getattr(default, key)
        }
        if group_filter := self.group_filter.to_dict():
            result["group_filter"] = group_filter
        return result

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | AsyncQueueConfig) -> AsyncQueueConfig:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"async_queue must be a mapping or AsyncQueueConfig, got {type(raw).__name__}")
        return cls(**dict(raw))


class SlidingWindowPolicy:
    """Out-of-order ready-first / bounded-window staleness policy for ``AsyncRolloutBuffer``.

    When ``window`` is ``None``, selects from all fresh ready groups (unbounded ready-first).
    When ``window`` is a non-negative integer ``W``, restricts selection to the oldest
    ``groups_per_update + W`` active groups in ``submit_seq`` order, bounding task-mix skew while
    preventing single-straggler head-of-line stalls. Staleness is judged by the buffer's shared
    ``version_drop_reason`` before ``select_batch`` sees the ready groups.
    """

    def __init__(
        self,
        *,
        max_weight_staleness: int,
        window: int | None = None,
        selection: str = "oldest_first",
        submission_granularity: str = "group",
        unused_group_policy: str = "drop",
        drop_incomplete: bool = True,
        min_group_size: int | None = None,
        max_ready_groups: int | None = None,
        max_group_retries: int = 3,
        seed: int = 0,
        timeout_policy: str | None = None,
        group_filter: Callable[[GroupEntry], bool] | None = None,
        filter_config: GroupFilterConfig | None = None,
    ) -> None:
        if type(max_weight_staleness) is not int or max_weight_staleness < -1:
            raise ValueError(
                f"max_weight_staleness must be -1 (unbounded) or a non-negative integer, got {max_weight_staleness!r}"
            )
        if window is not None and (type(window) is not int or window < 0):
            raise ValueError(f"window must be None or a non-negative integer, got {window!r}")
        if selection not in BUFFER_SELECTIONS:
            raise ValueError(f"selection must be one of {BUFFER_SELECTIONS}, got {selection!r}")
        if submission_granularity not in SUBMISSION_GRANULARITIES:
            raise ValueError(
                f"submission_granularity must be one of {SUBMISSION_GRANULARITIES}, got {submission_granularity!r}"
            )
        if unused_group_policy not in UNUSED_GROUP_POLICIES:
            raise ValueError(f"unused_group_policy must be one of {UNUSED_GROUP_POLICIES}, got {unused_group_policy!r}")
        if type(max_group_retries) is not int or max_group_retries < 1:
            raise ValueError(f"max_group_retries must be a positive integer, got {max_group_retries!r}")
        self.max_weight_staleness = max_weight_staleness
        self.window = window
        self.selection = selection
        self.submission_granularity = submission_granularity
        self.unused_group_policy = unused_group_policy
        self.drop_incomplete = bool(drop_incomplete)
        self.filter_config = filter_config or GroupFilterConfig()
        self._min_group_size = self.filter_config.resolve_minimum(min_group_size)
        self.max_ready_groups = max_ready_groups
        self.max_group_retries = max_group_retries
        self.timeout_policy = timeout_policy
        self.group_filter = group_filter
        self._rng = random.Random(seed)

    def state_dict(self) -> dict[str, Any]:
        version, internal, gauss_next = self._rng.getstate()
        return {"rng_state": [version, list(internal), gauss_next]}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        raw = state.get("rng_state")
        if isinstance(raw, (list, tuple)) and len(raw) == 3:
            self._rng.setstate((int(raw[0]), tuple(int(x) for x in raw[1]), raw[2]))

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
        del current_version, in_flight, ready, pending_commit, groups_per_update
        return capacity.launch_budget(boundary_groups_remaining=boundary_groups_remaining)

    def is_group_ready(self, group: GroupEntry, *, current_version: int) -> bool:
        # Strict Usage-A readiness: wait for all siblings to settle before judging completeness.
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
        dropped: list[GroupEntry] = []
        fresh: list[GroupEntry] = []

        for group in ready_groups:
            # The controller owns per-member admission. Completion FIFO screens before
            # selection, while fixed draws keep the slot until binding.
            if group.metadata.get("unified_admission"):
                fresh.append(group)
                continue
            undersized = self.drop_incomplete and not group.can_keep_partial(
                self.min_group_size(group.target_size),
                require_usable=self._min_group_size is not None,
            )
            reasons = self.filter_config.reasons(
                undersized=undersized,
                rewards=group.effective_rewards(timeout_policy=self.timeout_policy)
                if self.filter_config.filters_rewards
                else (),
            )
            if reasons:
                group.metadata["drop_reasons"] = reasons
                group.metadata["drop_reason"] = reasons[0]
                dropped.append(group)
                continue
            if self.group_filter is not None and not self.group_filter(group):
                group.metadata["drop_reason"] = "filtered"
                dropped.append(group)
                continue
            fresh.append(group)

        candidates = window_candidates(fresh, in_flight_groups, groups_per_update=groups_per_update, window=self.window)
        if len(candidates) < groups_per_update:
            return [], dropped

        if self.selection == "oldest_first":
            # Oldest first by the same age the staleness rule uses (``GroupEntry.age_version``).
            ordered = sorted(
                candidates,
                key=lambda g: (g.age_version if g.age_version is not None else g.launch_version, g.submit_seq),
            )
            return ordered[:groups_per_update], dropped
        if self.selection == "completion_order":
            ordered = sorted(
                candidates,
                key=lambda g: (
                    g.ready_at if g.ready_at is not None else float("inf"),
                    g.submit_seq,
                ),
            )
            return ordered[:groups_per_update], dropped
        sampled = self._rng.sample(candidates, groups_per_update)
        sampled.sort(key=lambda g: g.submit_seq)
        return sampled, dropped

    def on_version_published(
        self,
        in_flight: Sequence[GroupEntry],
        ready: Sequence[GroupEntry],
        *,
        new_version: int,
    ) -> None:
        del in_flight, ready, new_version


_DEFAULT_MAX_GROUP_RETRIES: int = 3


def _load_custom_policy(
    target: str,
    *,
    max_weight_staleness: int,
    policy_kwargs: Mapping[str, Any],
    max_group_retries: int = _DEFAULT_MAX_GROUP_RETRIES,
) -> QueuePolicy:
    module_name, sep, attr_path = target.partition(":")
    if not sep or not module_name or not attr_path:
        raise ValueError(f"custom queue policy must use 'module:symbol' format, got {target!r}")
    obj: Any = importlib.import_module(module_name)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"custom queue policy target {target!r} is not callable")
    kwargs = dict(policy_kwargs)
    if "max_group_retries" in kwargs:
        if max_group_retries != _DEFAULT_MAX_GROUP_RETRIES and kwargs["max_group_retries"] != max_group_retries:
            raise ValueError(
                f"conflicting max_group_retries for custom queue policy {target!r}: "
                f"async_queue.max_group_retries={max_group_retries} vs "
                f"policy_kwargs['max_group_retries']={kwargs['max_group_retries']}"
            )
    else:
        try:
            params = inspect.signature(obj).parameters
        except (TypeError, ValueError):
            params = {}
        retry_param = params.get("max_group_retries")
        accepts_retries = (
            retry_param is not None
            and retry_param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ) or any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())
        if accepts_retries:
            kwargs["max_group_retries"] = max_group_retries
        elif max_group_retries != _DEFAULT_MAX_GROUP_RETRIES:
            raise ValueError(
                f"custom queue policy {target!r} does not accept max_group_retries; "
                "accept it in the policy constructor or leave async_queue.max_group_retries at default"
            )
    instance = obj(max_weight_staleness=max_weight_staleness, **kwargs)
    missing = [name for name in _REQUIRED_POLICY_METHODS if not callable(getattr(instance, name, None))]
    if missing:
        raise TypeError(
            f"custom queue policy {target!r} returned {type(instance).__name__} missing QueuePolicy methods: {missing}"
        )
    return instance


def resolve_queue_policy(
    config: AsyncQueueConfig | Mapping[str, Any] | None,
    *,
    max_weight_staleness: int,
    group_size: int | None = None,
    groups_per_update: int | None = None,
    timeout_policy: str | None = None,
    drop_incomplete: bool = True,
    group_filter: Callable[[GroupEntry], bool] | None = None,
) -> QueuePolicy:
    """Instantiate the configured built-in or custom ``QueuePolicy``."""
    cfg = AsyncQueueConfig() if config is None else AsyncQueueConfig.from_mapping(config)
    policy = cfg.resolved_policy(async_enabled=max_weight_staleness != 0)
    minimum = cfg.resolved_min_group_size
    if group_size is not None and minimum is not None and minimum > group_size:
        raise ValueError(f"async_queue min_group_size ({minimum}) cannot exceed group_size ({group_size})")
    if groups_per_update is not None and cfg.max_ready_groups is not None and cfg.max_ready_groups < groups_per_update:
        raise ValueError(
            f"async_queue.max_ready_groups ({cfg.max_ready_groups}) must be >= groups_per_update ({groups_per_update})"
        )
    if policy == "submission_order_fifo":
        return SubmissionOrderFIFOPolicy(
            max_weight_staleness=max_weight_staleness,
            submission_granularity=cfg.submission_granularity,
            unused_group_policy=cfg.unused_group_policy,
            min_group_size=minimum,
            max_ready_groups=cfg.max_ready_groups,
            max_group_retries=cfg.max_group_retries,
        )
    if policy in ("sliding_window", "completion_order_fifo"):
        completion_order = policy == "completion_order_fifo"
        return SlidingWindowPolicy(
            max_weight_staleness=max_weight_staleness,
            window=None if completion_order else cfg.window,
            selection="completion_order" if completion_order else cfg.selection,
            submission_granularity=cfg.submission_granularity,
            unused_group_policy=cfg.unused_group_policy,
            drop_incomplete=drop_incomplete,
            min_group_size=minimum,
            max_ready_groups=cfg.max_ready_groups,
            max_group_retries=cfg.max_group_retries,
            seed=cfg.seed,
            timeout_policy=timeout_policy,
            group_filter=group_filter,
            filter_config=cfg.group_filter,
        )
    return _load_custom_policy(
        policy,
        max_weight_staleness=max_weight_staleness,
        policy_kwargs=cfg.policy_kwargs,
        max_group_retries=cfg.max_group_retries,
    )


def policy_max_group_retries(policy: QueuePolicy) -> int | None:
    """Resolve the per-prompt retry ceiling for ``unused_group_policy='retry'``."""
    raw = getattr(policy, "max_group_retries", None)
    return raw if type(raw) is int and raw >= 1 else None


def policy_min_allowed_version(policy: QueuePolicy, current_version: int, *, default_staleness: int) -> int:
    """Resolve the lowest weight version accepted by ``policy`` at ``current_version``."""
    hook = getattr(policy, "min_allowed_version", None)
    if callable(hook):
        return int(hook(current_version))
    return 0 if default_staleness < 0 else max(0, current_version - default_staleness)


def policy_min_group_size(policy: QueuePolicy, target_size: int) -> int:
    """Resolve the minimum valid group size allowed under Usage-A crash tolerance."""
    hook = getattr(policy, "min_group_size", None)
    if callable(hook):
        return max(2, min(target_size, int(hook(target_size))))
    raw = getattr(policy, "_min_group_size", None)
    if isinstance(raw, int):
        return max(2, min(target_size, raw))
    return target_size


def policy_unused_group_policy(policy: QueuePolicy) -> str:
    value = getattr(policy, "unused_group_policy", "drop")
    return value if value in UNUSED_GROUP_POLICIES else "drop"


def policy_filters_rewards(policy: QueuePolicy) -> bool:
    return isinstance(policy, SlidingWindowPolicy) and policy.filter_config.filters_rewards


def summarize_batch_staleness(
    selected: Sequence[GroupEntry],
    *,
    current_version: int,
    ready_queue_size: int,
    stale_groups_dropped: int,
) -> dict[str, Any]:
    """Compute Miles-style async buffer and per-token staleness diagnostics for a consumed batch."""
    staleness_vals: list[int] = []
    post_gen_vals: list[int] = []
    span_vals: list[int] = []
    weighted_lag_sum = 0.0
    total_tokens = 0
    trained_vals: list[int] = []
    narrowed = 0
    without_trained_tokens = 0

    for group in selected:
        if (age := group.trained_age_version) is not None:
            trained_vals.append(max(0, current_version - age))
        for trial in group.admitted_trials:
            bounds = trial.trained_versions
            if bounds is None:
                without_trained_tokens += 1
            elif (trial.oldest_version is not None and bounds.oldest_version > trial.oldest_version) or (
                trial.newest_version is not None and bounds.newest_version < trial.newest_version
            ):
                narrowed += 1
        # The group's age, as the stale check reads it; the generation bounds below span every completed trial.
        if group.age_version is not None:
            staleness_vals.append(max(0, current_version - group.age_version))
        oldest = group.completed_oldest_version
        newest = group.completed_newest_version
        if newest is not None:
            post_gen_vals.append(max(0, current_version - newest))
        if oldest is not None and newest is not None:
            span_vals.append(max(0, newest - oldest))
        for trial in group.admitted_trials:
            if not trial.version_token_counts:
                continue
            for version, count in trial.version_token_counts.items():
                if count > 0:
                    weighted_lag_sum += max(0, current_version - version) * count
                    total_tokens += count

    return {
        "ready_queue_size": int(ready_queue_size),
        "stale_groups_dropped": int(stale_groups_dropped),
        "avg_staleness": (sum(staleness_vals) / len(staleness_vals)) if staleness_vals else 0.0,
        "max_staleness": max(staleness_vals) if staleness_vals else 0,
        "avg_post_generation_staleness": (sum(post_gen_vals) / len(post_gen_vals)) if post_gen_vals else 0.0,
        "max_post_generation_staleness": max(post_gen_vals) if post_gen_vals else 0,
        "avg_generation_version_span": (sum(span_vals) / len(span_vals)) if span_vals else 0.0,
        "max_generation_version_span": max(span_vals) if span_vals else 0,
        "token_weighted_staleness": (weighted_lag_sum / total_tokens) if total_tokens > 0 else None,
        # Diagnostic only: the oldest token each group trains. The stale checks age a group by its oldest sampled output
        # (``GroupEntry.age_version``), which ``max_staleness`` reports.
        "max_trained_staleness": max(trained_vals) if trained_vals else 0,
        # Trials (a Harbor episode, a single-turn prompt group) whose trained tokens span fewer versions than their
        # sampled ones, and admitted trials that train no token (masked, or no versioned spans).
        "trials_narrowed": narrowed,
        "trials_without_trained_tokens": without_trained_tokens,
    }

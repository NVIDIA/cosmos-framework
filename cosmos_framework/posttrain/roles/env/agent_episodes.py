# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Env-side admission of published agent attempts and their conversion to training rows.

The training controller reads only verdicts and row handles: this cell reads the stored traces,
decides eligibility and root-agent attribution (``data/packer/agent_episode.py``), applies the group-relative
advantage over complete groups and emits one row per segment with root actions for the trainer's DATA edge, or under
``rl.trajectory_selection="longest"`` one row per episode (``longest_root_segment``).

Without a trajectory filter (``rl.trajectory_filter``) only completed episodes are admitted, and a group trains only
with every member admitted. With one, admission follows verl's agent loop (LEGO-RL ``builtin_swe_agent_loop.py``):
an episode whose agent or verifier timed out is ``timeout``; one without a score, a readable trajectory or a trained
row is ``env_setup_failed``; every other scored episode (out of turns, a non-zero agent exit) trains with its reward.
An episode of a listed reason is admitted as FILTERED: its advantage is 0 and it stays out of its group's baseline,
a timed-out one keeps its rows (the KL term still trains them), and it counts in the update's B. A reason not listed
leaves the episode unadmitted, as without a filter. The kept members of a group are normalized among themselves by
verl's GRPO estimator: (r - mean) / (std + 1e-6), and a lone kept member gets r / (1 + 1e-6). Under
``rl.score_timeouts`` no episode is ``timeout``: a timed-out one with a verifier score is kept with that score, one
without is ``env_setup_failed``.

Explicit ``rl.agent_timeout_policy`` scopes this choice to valid, scored AgentTimeoutError attempts.
``score`` and ``zero`` keep the member with its verifier score or zero respectively. ``filter`` keeps
only its KL rows. In all three modes a verifier timeout follows its original score (no score means
``env_setup_failed``), and an unreadable or invalid trajectory never earns a KL row.
``invalid_tokens`` is independent of either policy: a model-rejected sequence counts in B only when
explicitly filtered, never in the baseline or in a forward, even if the verifier passed.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from cosmos_framework.posttrain.algorithm.annotators.advantage import group_relative
from cosmos_framework.posttrain.data.packer.agent_episode import (
    AbortedEpisode,
    ActionSpan,
    Episode,
    IneligibleEpisode,
    OutOfWindowEpisode,
    SamplingContract,
    episode_trajectory,
    longest_root_segment,
    read_attributed_episode,
    read_trace_summary,
    root_episode,
    segment_rows,
)
from cosmos_framework.posttrain.data.packer.agent_vision import InvalidVisionTokens, VisionAdmission
from cosmos_framework.posttrain.roles.rollout.serving.versions import trainable_window_start
from cosmos_framework.posttrain.roles.rollout.serving.vision import INVALID_VISION_TOKENS, VisionIssue
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.utils.log import logger

# Harbor's exceptions of an attempt that ran out of time (``harbor.trial.trial``).
TIMEOUT_EXCEPTIONS = frozenset({"AgentTimeoutError", "VerifierTimeoutError"})
_ADVANTAGE_EPS = 1e-6


def _rebind_episode(episode: Episode, weight_version: int) -> Episode:
    """Re-stamp ``Episode.weight_version`` and ``RecordedSegment.weight_version`` across a validated episode."""
    return dataclasses.replace(
        episode,
        weight_version=weight_version,
        segments=tuple(dataclasses.replace(segment, weight_version=weight_version) for segment in episode.segments),
    )


@dataclass(frozen=True)
class AttemptRecord:
    """One published Harbor attempt as the controller saw it (``evaluation/agent/controller.py``)."""

    episode_id: str
    group_id: str  # the task digest: every repeat of one task forms one group
    status: str
    reward: float | None
    directory: str | None  # the stored proxy trajectory
    exception_type: str | None = None  # Harbor's ``exception_info.exception_type``
    task: str = ""  # the task directory, whose task.toml ``[metadata]`` a distillation run routes by


@dataclass(frozen=True)
class Admission:
    episode_id: str
    group_id: str
    admitted: bool
    reason: str | None = None
    segments: int = 0
    trained_tokens: int = 0
    tokens: int = 0
    untrained_refusals: int = 0
    filtered: str | None = None  # the trajectory-filter reason of an admitted episode that trains with advantage 0
    ineligible_scored: bool = False  # a scored non-timeout episode whose trajectory failed _read (IneligibleEpisode)
    oldest_weight_version: int | None = None
    newest_weight_version: int | None = None
    # A rowless model rejection has no Episode to rebind. Keep its version evidence with the verdict.
    admitted_weight_version: int | None = None
    weight_update_mode: str | None = None
    vision_issue: VisionIssue | None = None


class AgentEpisodeRole:
    """``mask_truncated`` (``rl.mask_truncated_completions``) leaves out of the loss every episode whose root agent
    was cut at the generation budget and earned no positive reward: a reward of 0 says little about actions the agent had no
    room to finish, while a cut episode the grader still passed keeps its rows. A left-out episode's reward still
    counts in its group's baseline, and its tokens leave the group's token divisor. ``selection``,
    ``trajectory_filter`` and ``score_timeouts`` are ``rl.trajectory_selection``, ``rl.trajectory_filter`` and
    ``rl.score_timeouts`` (module docstring); ``correction`` is ``rl.advantage_std_correction``."""

    def __init__(
        self,
        sampling: SamplingContract,
        max_tokens: int,
        group_size: int,
        mask_truncated: bool = False,
        routing: bool = False,
        *,
        selection: str = "all",
        trajectory_filter: tuple[str, ...] = (),
        score_timeouts: bool = False,
        agent_timeout_policy: str | None = None,
        correction: int = 0,
        vision: VisionAdmission | None = None,
    ) -> None:
        self.sampling = sampling
        self.max_tokens = max_tokens
        self.group_size = group_size
        self.mask_truncated = mask_truncated
        # Routing replay: episodes are admitted with their routed experts (``read_episode(routing=True)``).
        self.routing = routing
        self.selection = selection
        self.trajectory_filter = frozenset(trajectory_filter)
        self.score_timeouts = score_timeouts
        self.agent_timeout_policy = agent_timeout_policy
        self.correction = correction
        self.vision = vision
        # Admitted episodes as recorded and their attributed actions (``episode_actions``), and as they train: their
        # root actions (``root_episode``), selected (``selection``).
        self._admitted: dict[str, Episode] = {}
        self._spans: dict[str, tuple[ActionSpan, ...]] = {}
        self._trained: dict[str, Episode] = {}
        self._filtered: set[str] = set()
        self._verdicts: dict[str, Admission] = {}

    def _training_reward(self, attempt: AttemptRecord) -> float:
        """Reward of a kept member, including the one-member estimator. The published score stays immutable."""
        if attempt.reward is None:
            raise ValueError(f"unscored episode {attempt.episode_id} in the training baseline")
        if self.agent_timeout_policy == "zero" and attempt.exception_type == "AgentTimeoutError":
            return 0.0
        return attempt.reward

    def _left_out(self, attempt: AttemptRecord) -> bool:
        return (
            attempt.episode_id not in self._filtered
            and self.mask_truncated
            and self._trained[attempt.episode_id].truncated
            and self._training_reward(attempt) <= 0
        )

    def masking(self, attempts: list[AttemptRecord]) -> dict[str, int | dict]:
        """What ``rows`` would leave out of these admitted attempts: cut episodes, left-out episodes and their tokens,
        how many episodes keep rows, and the enabled policy-specific admission audit."""
        episodes = [self._trained[a.episode_id] for a in attempts if a.episode_id in self._trained]
        left_out = [self._trained[attempt.episode_id] for attempt in attempts if self._left_out(attempt)]
        report: dict[str, int | dict] = {
            "truncated_episodes": sum(episode.truncated for episode in episodes),
            "masked_episodes": len(left_out),
            "masked_tokens": sum(episode.trained_tokens for episode in left_out),
            "trained_episodes": len(episodes) - len(left_out),
        }
        if self.vision is not None:
            # Use the update's B, including rowless members but excluding groups discarded during refill.
            issues = [
                {
                    "episode_id": a.episode_id,
                    "reason": INVALID_VISION_TOKENS,
                    "raw_reward": a.reward,
                    "train_reward": None,
                    **(dataclasses.asdict(verdict.vision_issue) if verdict.vision_issue is not None else {}),
                }
                for a in attempts
                if (verdict := self._verdicts[a.episode_id]).reason == INVALID_VISION_TOKENS
            ]
            report[INVALID_VISION_TOKENS] = {
                "count": len(issues),
                "total": len(attempts),
                "ratio": len(issues) / len(attempts) if attempts else 0.0,
                "episodes": issues,
            }
        if self.agent_timeout_policy is not None:
            report["agent_timeout_rewards"] = self._reward_audit(attempts)
        return report

    def _reward_audit(self, attempts: list[AttemptRecord]) -> dict:
        """Null means outside the baseline, not the zero placeholder carried by a KL-only row."""
        raw = [a.reward for a in attempts if a.reward is not None]
        kept: list[float] = []
        filtered: Counter[str] = Counter()
        episodes = {}
        for attempt in attempts:
            key = attempt.episode_id
            reason = self._verdicts[key].filtered
            reward = None
            if reason is None:
                reward = self._training_reward(attempt)
                kept.append(reward)
            else:
                filtered[reason] += 1
            episodes[key] = {
                "raw_reward": attempt.reward,
                "train_reward": reward,
                "filtered": reason,
                "has_row": key in self._trained and not self._left_out(attempt),
            }
        return {
            "policy": self.agent_timeout_policy,
            "raw_mean": sum(raw) / len(raw) if raw else None,
            "train_mean": sum(kept) / len(kept) if kept else None,
            "kept": len(kept),
            "filtered": dict(filtered),
            "episodes": episodes,
        }

    def _read(
        self, attempt: AttemptRecord, weight_version: int, *, min_weight_version: int | None = None
    ) -> tuple[Episode, tuple[ActionSpan, ...], Episode]:
        """The attempt's episode as recorded, its attributed actions, and the episode as it trains: its root actions,
        one sequence under ``selection="longest"``."""
        if attempt.directory is None:
            raise IneligibleEpisode("no stored trajectory")
        episode, spans = read_attributed_episode(
            Path(attempt.directory),
            weight_version=weight_version,
            min_weight_version=min_weight_version,
            sampling=self.sampling,
            max_tokens=self.max_tokens,
            routing=self.routing,
            vision=self.vision,
        )
        trained = root_episode(episode, spans)
        if self.selection == "longest":
            trained = longest_root_segment(trained)
        return episode, spans, trained

    @staticmethod
    def _admitted_verdict(
        episode_id: str,
        group_id: str,
        episode: Episode,
        trained: Episode,
        *,
        filtered: str | None = None,
    ) -> Admission:
        return Admission(
            episode_id,
            group_id,
            True,
            segments=len(episode.segments),
            trained_tokens=trained.trained_tokens,
            tokens=sum(segment.tokens for segment in episode.segments),
            untrained_refusals=episode.untrained_refusals,
            filtered=filtered,
            oldest_weight_version=episode.oldest_weight_version,
            newest_weight_version=episode.newest_weight_version,
        )

    def _verdict(
        self, attempt: AttemptRecord, weight_version: int, *, min_weight_version: int | None = None
    ) -> Admission:
        """One attempt's verdict (module docstring); an admitted episode is cached for ``rows``."""
        early = None
        reason = None
        if self.trajectory_filter:
            # Legacy filters combine the timeouts. Agent-only filtering requires a usable score
            # and a validated row. Neither decision may hide a model rejection.
            timed_out = (
                self.agent_timeout_policy is None
                and not self.score_timeouts
                and attempt.exception_type in TIMEOUT_EXCEPTIONS
            )
            reason = "timeout" if timed_out else "env_setup_failed" if attempt.reward is None else None
            if reason is not None and reason not in self.trajectory_filter:
                early = Admission(attempt.episode_id, attempt.group_id, False, f"{reason}, not filtered")
            elif reason == "env_setup_failed":
                # Unscored: nothing to train toward, and verl keeps no row of it.
                early = Admission(attempt.episode_id, attempt.group_id, True, "unscored", filtered=reason)
        elif attempt.status != "completed" or attempt.reward is None:
            failure = f"attempt {attempt.status}" if attempt.status != "completed" else "unscored"
            early = Admission(attempt.episode_id, attempt.group_id, False, failure)
        if early is not None and (self.vision is None or attempt.directory is None):
            return early
        try:
            episode, spans, trained = self._read(attempt, weight_version, min_weight_version=min_weight_version)
        except (OutOfWindowEpisode, AbortedEpisode) as error:
            # Out-of-window episodes and infrastructure aborts never become filtered data errors.
            return Admission(attempt.episode_id, attempt.group_id, False, str(error))
        except InvalidVisionTokens as error:
            # A timeout may keep a KL row; a row MRoPE cannot position never can.
            allowed = "invalid_tokens" in self.trajectory_filter
            summary = error.summary
            return Admission(
                attempt.episode_id,
                attempt.group_id,
                allowed,
                INVALID_VISION_TOKENS,
                filtered="invalid_tokens" if allowed else None,
                ineligible_scored=attempt.reward is not None and attempt.exception_type not in TIMEOUT_EXCEPTIONS,
                oldest_weight_version=summary.oldest_version,
                newest_weight_version=summary.newest_version,
                admitted_weight_version=summary.admitted_version,
                weight_update_mode=summary.weight_update_mode,
                vision_issue=error.issue,
            )
        except IneligibleEpisode as error:
            if early is not None:
                return early
            scored = reason is None
            if reason is None and "env_setup_failed" in self.trajectory_filter:
                reason = "env_setup_failed"
                logger.warning(f"Filtered scored episode {attempt.episode_id} as {reason}: {error}")
            if reason is None:
                return Admission(attempt.episode_id, attempt.group_id, False, str(error), ineligible_scored=scored)
            return Admission(
                attempt.episode_id,
                attempt.group_id,
                True,
                str(error),
                filtered=reason,
                ineligible_scored=scored,
            )
        if early is not None:
            return early
        if reason is None and self.agent_timeout_policy == "filter" and attempt.exception_type == "AgentTimeoutError":
            reason = "timeout"
        self._admitted[attempt.episode_id] = episode
        self._spans[attempt.episode_id] = spans
        self._trained[attempt.episode_id] = trained
        return self._admitted_verdict(attempt.episode_id, attempt.group_id, episode, trained, filtered=reason)

    def admit(
        self,
        attempts: list[AttemptRecord],
        weight_version: int,
        *,
        min_weight_version: int | None = None,
    ) -> list[Admission]:
        """A verdict per attempt; admitted episodes stay cached for ``rows``."""
        return [
            self.admit_trial(attempt, weight_version, min_weight_version=min_weight_version) for attempt in attempts
        ]

    def admit_trial(
        self,
        attempt: AttemptRecord,
        weight_version: int | None = None,
        *,
        min_weight_version: int | None = None,
    ) -> Admission:
        """Validate ``trace.json``, media, and segment SHA256 immediately as one trial finishes.

        Caches the validated ``(Episode, spans, trained)`` by ``attempt.episode_id`` so consumption can
        re-check the window and re-stamp ``Episode.weight_version`` / ``RecordedSegment.weight_version``
        via ``bind_weight_version`` without re-reading disk.
        """
        if weight_version is None:
            summary = read_trace_summary(attempt.directory)
            lower = 0 if min_weight_version is None else min_weight_version
            weight_version = max(lower, summary.newest_version if summary and summary.newest_version is not None else 0)
        if attempt.episode_id in self._verdicts:
            self.discard([attempt.episode_id])
        verdict = self._verdict(attempt, weight_version, min_weight_version=min_weight_version)
        self._verdicts[attempt.episode_id] = verdict
        if verdict.filtered is not None:
            self._filtered.add(attempt.episode_id)
        return verdict

    @staticmethod
    def _cached_window_problem(
        episode: Episode | Admission, weight_version: int, min_weight_version: int | None
    ) -> str | None:
        """Re-check a cached episode's admitted version and span bounds against ``[min_weight_version, weight_version]``."""
        try:
            window_start = trainable_window_start(
                episode.admitted_weight_version,
                episode.weight_update_mode,
                weight_version,
                min_weight_version,
            )
        except ValueError as error:
            return f"session {error}"
        oldest = episode.oldest_weight_version
        newest = episode.newest_weight_version
        if window_start is None:
            if oldest != weight_version or newest != weight_version:
                return f"tokens sampled under weight versions [{oldest}, {newest}], not only {weight_version}"
            return None
        if oldest is None or newest is None or oldest < window_start or newest > weight_version:
            return (
                f"tokens sampled under weight versions [{oldest}, {newest}], outside [{window_start}, {weight_version}]"
            )
        return None

    def bind_weight_version(
        self,
        attempts: list[AttemptRecord],
        weight_version: int,
        *,
        min_weight_version: int | None = None,
    ) -> list[Admission]:
        """Re-check ``[min_weight_version, weight_version]`` and stamp ``Episode.weight_version`` / ``RecordedSegment.weight_version``.

        Returns an ineligible ``Admission(admitted=False, reason=...)`` when a cached episode has fallen out
        of the trainable version window instead of raising, so non-FIFO callers can drop stale groups cleanly.
        Uncached attempts (e.g., reused disk receipts after cold restart) fall back to full admission via ``_verdict``.
        """
        if min_weight_version is not None and (
            type(min_weight_version) is not int or min_weight_version < 0 or min_weight_version > weight_version
        ):
            raise ValueError(f"invalid version window [{min_weight_version!r}, {weight_version!r}]")
        verdicts: list[Admission] = []
        for attempt in attempts:
            eid = attempt.episode_id
            cached = self._verdicts.get(eid)
            if cached is None:
                verdicts.append(self.admit_trial(attempt, weight_version, min_weight_version=min_weight_version))
                continue
            if eid in self._admitted or cached.filtered == "invalid_tokens":
                episode = self._admitted.get(eid, cached)
                oldest = episode.oldest_weight_version
                newest = episode.newest_weight_version
                problem = self._cached_window_problem(episode, weight_version, min_weight_version)
                if problem is not None:
                    self.discard([eid])
                    verdict = Admission(
                        eid,
                        attempt.group_id,
                        False,
                        reason=problem,
                        oldest_weight_version=oldest,
                        newest_weight_version=newest,
                    )
                    self._verdicts[eid] = verdict
                    verdicts.append(verdict)
                    continue
                if isinstance(episode, Episode):
                    self._admitted[eid] = _rebind_episode(episode, weight_version)
                    self._trained[eid] = _rebind_episode(self._trained[eid], weight_version)
            # Rebinding changes the group, never the admission decision or its scored-failure evidence.
            verdict = dataclasses.replace(cached, group_id=attempt.group_id)
            self._verdicts[eid] = verdict
            verdicts.append(verdict)
        return verdicts

    def _row_attempts(self, attempts: list[AttemptRecord]) -> list[AttemptRecord]:
        """Require admission for the whole selection, retaining order but skipping rowless filtered members."""
        missing = [
            attempt.episode_id
            for attempt in attempts
            if attempt.episode_id not in self._trained and attempt.episode_id not in self._filtered
        ]
        if missing:
            raise ValueError(f"{len(missing)} attempt(s) were not admitted, first {missing[0]}")
        return [attempt for attempt in attempts if attempt.episode_id in self._trained]

    def rows(self, attempts: list[AttemptRecord], *, keep_other_cached: bool = False) -> list[Trajectory]:
        """Rows of complete admitted groups: group-relative advantages over each group's rewards."""
        episodes: list[tuple[AttemptRecord, Trajectory]] = []
        for attempt in self._row_attempts(attempts):
            filtered = attempt.episode_id in self._filtered
            # verl zeroes a filtered episode's reward; its advantage is set to 0 below.
            trajectory = episode_trajectory(
                self._trained[attempt.episode_id],
                reward=0.0 if filtered else self._training_reward(attempt),
                group_id=attempt.group_id,
                episode_id=attempt.episode_id,
            )
            episodes.append((attempt, trajectory))
        kept = [(attempt, trajectory) for attempt, trajectory in episodes if attempt.episode_id not in self._filtered]
        if self.trajectory_filter:
            self._verl_advantages(kept)
            for attempt, trajectory in episodes:
                if attempt.episode_id in self._filtered:
                    for transition in trajectory.transitions:
                        transition.advantage = 0.0
        else:
            group_relative(group_size=self.group_size, correction=self.correction)([t for _, t in kept])
        trained = [trajectory for attempt, trajectory in episodes if not self._left_out(attempt)]
        if keep_other_cached:
            self.discard([attempt.episode_id for attempt in attempts])
        else:
            self.discard()
        return segment_rows(trained, update_episodes=len(attempts))

    def _verl_advantages(self, kept: list[tuple[AttemptRecord, Trajectory]]) -> None:
        """verl's GRPO outcome advantage over each group's kept members (module docstring)."""
        groups: dict[str, list[tuple[AttemptRecord, Trajectory]]] = {}
        for attempt, trajectory in kept:
            groups.setdefault(attempt.group_id, []).append((attempt, trajectory))
        for members in groups.values():
            if len(members) > 1:
                group_relative(eps=_ADVANTAGE_EPS, correction=self.correction)([t for _, t in members])
                continue
            ((attempt, trajectory),) = members
            for transition in trajectory.transitions:
                transition.advantage = self._training_reward(attempt) / (1.0 + _ADVANTAGE_EPS)

    def discard(self, episode_ids: Sequence[str] | None = None) -> None:
        """Forget admitted episodes (all when ``episode_ids`` is None, or only the named episode IDs)."""
        if episode_ids is None:
            self._admitted.clear()
            self._spans.clear()
            self._trained.clear()
            self._filtered.clear()
            self._verdicts.clear()
            return
        for episode_id in episode_ids:
            self._admitted.pop(episode_id, None)
            self._spans.pop(episode_id, None)
            self._trained.pop(episode_id, None)
            self._filtered.discard(episode_id)
            self._verdicts.pop(episode_id, None)

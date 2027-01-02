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
default with (r - mean) / (std + 1e-6), and a lone kept member gets r / (1 + 1e-6). With
``rl.unbiased_advantage`` every kept member gets r - mean, including zero for a singleton. Under
``rl.score_timeouts`` no episode is ``timeout``: a timed-out one with a verifier score is kept with that score, one
without is ``env_setup_failed``. Only MOPD admits a completed attempt without a task score when its
source explicitly disabled scoring; the same recording and vision checks still apply.

Explicit ``rl.agent_timeout_policy`` scopes this choice to valid, scored AgentTimeoutError attempts.
``score`` and ``zero`` keep the member with its verifier score or zero respectively. ``filter`` keeps
only its KL rows. In all three modes a verifier timeout follows its original score (no score means
``env_setup_failed``), and an unreadable or invalid trajectory never earns a KL row.
``trial_timeout`` independently admits a whole-trial or pre-verifier deadline failure without a training row.
``invalid_tokens`` is independent of either policy: a model-rejected sequence counts in B only when
explicitly filtered, never in the baseline or in a forward, even if the verifier passed.

With unified admission, unavailable and stale members always retain their group slots without contributing
to the baseline or loss numerator. Only an explicitly filtered, scored timeout can keep a KL row.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from cosmos_framework.posttrain.algorithm.annotators.advantage import group_relative
from cosmos_framework.posttrain.data.agent.rows import EpisodeData
from cosmos_framework.posttrain.data.packer import agent_tq as tq_episode
from cosmos_framework.posttrain.data.packer.agent_episode import (
    RECOVERED_TOOL_ERROR_MASKED_ROWS,
    RECOVERED_TOOL_ERROR_MASKED_TOKENS,
    AbortedEpisode,
    ActionSpan,
    EmptyEpisode,
    Episode,
    IneligibleEpisode,
    OutOfWindowEpisode,
    SamplingContract,
    TrainingContractError,
    episode_trained_versions,
    episode_trajectory,
    exclude_recovered_tool_errors,
    longest_root_segment,
    read_attributed_episode,
    read_trace_summary,
    root_episode,
    segment_rows,
)
from cosmos_framework.posttrain.data.packer.agent_vision import InvalidVisionTokens, VisionAdmission
from cosmos_framework.posttrain.roles.rollout.serving.sessions import trace_summary
from cosmos_framework.posttrain.roles.rollout.serving.types import STALENESS_ABORTED
from cosmos_framework.posttrain.roles.rollout.serving.versions import (
    TokenVersionBounds,
    trainable_window_start,
)
from cosmos_framework.posttrain.roles.rollout.serving.vision import INVALID_VISION_TOKENS, VisionIssue
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.storage import StorageUri, is_storage_uri
from cosmos_framework.posttrain.utils.log import logger

# Harbor's exceptions of an attempt that ran out of time (``harbor.trial.trial``).
TIMEOUT_EXCEPTIONS = frozenset({"AgentTimeoutError", "VerifierTimeoutError", "DirectProviderTimeout"})


def _integrity_floor(exact_version: bool) -> int | None:
    """The ``min_weight_version`` a stored trace's own window check takes (``trainable_window_start``).

    Exact-version (sync) training stays exact (``None``). Bounded async checks the trace only for integrity,
    ``[admitted, weight_version]`` through floor 0: no output before its session's admission and no version ahead of
    the trainer. Freshness is checked separately using the oldest recorded output, so a session admitted below
    the cutoff whose output is all fresh still trains.
    """
    return None if exact_version else 0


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
    """One published training attempt. The source declares whether a missing reward is intentional."""

    episode_id: str
    group_id: str  # every repeat of one task draw from the same source forms one group
    status: str
    reward: float | None
    directory: str | None  # a file-backed trajectory directory or immutable sp:// episode URI
    exception_type: str | None = None  # Harbor's ``exception_info.exception_type``
    task: str = ""  # the task directory, whose task.toml ``[metadata]`` a distillation run routes by
    reward_disabled: bool = False
    source: str = ""
    generation: str = "harbor"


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
    # If selected, rows() emits trained_rows and trains trained_tokens - masked_tokens root actions.
    trained_rows: int = 0
    masked_tokens: int = 0
    recovered_tool_error_tokens: int = 0
    truncated: bool = False
    reward_disabled: bool = False
    # The versions of the tokens its rows train (``episode_trained_versions``); None when it trains none (masked) or
    # the trace gives no evidence. Unlike the bounds above, it leaves out subagent generations and copied history.
    trained_versions: TokenVersionBounds | None = None
    # The GRPO baseline includes masked truncations but excludes KL-only and stale members.
    effective_reward: float | None = None


class AgentEpisodeRole:
    """``mask_truncated`` (``rl.mask_truncated_completions``) leaves out of the loss every episode whose root agent
    was cut at the generation budget and earned no positive reward: a reward of 0 says little about actions the agent had no
    room to finish, while a cut episode the grader still passed keeps its rows. A left-out episode's reward still
    counts in its group's baseline, and its tokens leave the group's token divisor. ``selection``,
    ``trajectory_filter`` and ``score_timeouts`` are ``rl.trajectory_selection``, ``rl.trajectory_filter`` and
    ``rl.score_timeouts`` (module docstring); ``correction`` is ``rl.advantage_std_correction``."""

    _supports_reward_disabled: bool = False
    _supports_async_collection_batches: bool = False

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
        unbiased_advantage: bool = False,
        vision: VisionAdmission | None = None,
        unified_admission: bool = False,
    ) -> None:
        self.sampling = sampling
        self.max_tokens = max_tokens
        self.group_size = group_size
        self.mask_truncated = mask_truncated
        # Routing replay: episodes are admitted with their routed experts (``read_episode(routing=True)``).
        self.routing = routing
        self.selection = selection
        self.unified_admission = unified_admission
        self.trajectory_filter = frozenset(trajectory_filter)
        if unified_admission and not self._supports_reward_disabled:
            self.trajectory_filter |= {"trial_timeout", "env_setup_failed", "invalid_tokens"}
        self.score_timeouts = score_timeouts
        self.agent_timeout_policy = agent_timeout_policy
        self.correction = correction
        self.unbiased_advantage = unbiased_advantage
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

    def masking(self, attempts: list[AttemptRecord]) -> dict[str, int | dict]:
        """What ``rows`` would leave out of these admitted attempts: cut episodes, left-out episodes and their tokens,
        how many episodes keep rows, and the enabled policy-specific admission audit."""
        verdicts = [self._verdicts[a.episode_id] for a in attempts]
        report: dict[str, int | dict] = {
            "truncated_episodes": sum(v.truncated for v in verdicts),
            "masked_episodes": sum(v.masked_tokens > 0 for v in verdicts),
            "masked_tokens": sum(v.masked_tokens for v in verdicts),
            "trained_episodes": sum(v.trained_rows > 0 for v in verdicts),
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
        if self.unified_admission or self.trajectory_filter or self.agent_timeout_policy:
            first: dict[str, float] = {}
            informative: set[str] = set()
            for attempt, verdict in zip(attempts, verdicts, strict=True):
                reward = verdict.effective_reward
                if reward is not None and first.setdefault(attempt.group_id, reward) != reward:
                    informative.add(attempt.group_id)
            report["informative_groups"] = len(informative)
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
                "has_row": self._verdicts[key].trained_rows > 0,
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
        self,
        attempt: AttemptRecord,
        weight_version: int,
        stored: EpisodeData | None = None,
        *,
        min_weight_version: int | None = None,
    ) -> tuple[Episode, tuple[ActionSpan, ...], Episode]:
        """The attempt's episode as recorded, its attributed actions, and the episode as it trains: its root actions,
        one sequence under ``selection="longest"``."""
        if attempt.directory is None:
            raise EmptyEpisode("no stored trajectory")
        if stored is None and is_storage_uri(attempt.directory):
            stored = tq_episode.load_episodes([attempt.directory])[attempt.directory]
        episode, spans = read_attributed_episode(
            stored if stored is not None else Path(attempt.directory),
            weight_version=weight_version,
            min_weight_version=min_weight_version,
            sampling=self.sampling,
            max_tokens=self.max_tokens,
            routing=self.routing,
            vision=self.vision,
            direct=attempt.generation == "direct",
        )
        trained = root_episode(episode, spans)
        if self.selection == "longest":
            trained = longest_root_segment(trained)
        return episode, spans, trained

    def _admitted_verdict(
        self,
        attempt: AttemptRecord,
        episode: Episode,
        trained: Episode,
        spans: tuple[ActionSpan, ...],
        *,
        filtered: str | None = None,
    ) -> Admission:
        reward = self._training_reward(attempt) if filtered is None and not attempt.reward_disabled else None
        masked = reward is not None and self.mask_truncated and trained.truncated and reward <= 0
        tokens = trained.trained_tokens
        masked_if_win = None if masked else exclude_recovered_tool_errors(episode, spans, trained)
        recovered_error_tokens = 0 if masked_if_win is None else tokens - masked_if_win.trained_tokens
        return Admission(
            attempt.episode_id,
            attempt.group_id,
            True,
            segments=len(episode.segments),
            trained_tokens=tokens,
            trained_rows=0 if masked else len(trained.segments),
            masked_tokens=tokens if masked else 0,
            recovered_tool_error_tokens=recovered_error_tokens,
            truncated=trained.truncated,
            tokens=sum(segment.tokens for segment in episode.segments),
            untrained_refusals=episode.untrained_refusals,
            filtered=filtered,
            oldest_weight_version=episode.oldest_weight_version,
            newest_weight_version=episode.newest_weight_version,
            trained_versions=None if masked else episode_trained_versions(episode, spans, trained),
            effective_reward=reward,
        )

    def _verdict(
        self,
        attempt: AttemptRecord,
        weight_version: int,
        stored: EpisodeData | None = None,
        *,
        exact_version: bool = True,
    ) -> Admission:
        """One attempt's verdict (module docstring); an admitted episode is cached for ``rows``."""
        early = None
        reason = None
        if attempt.reward_disabled:
            if not self._supports_reward_disabled:
                return Admission(attempt.episode_id, attempt.group_id, False, "task reward required")
            if attempt.reward is not None:
                return Admission(attempt.episode_id, attempt.group_id, False, "unexpected score with reward disabled")
        if self.unified_admission and (
            attempt.status == STALENESS_ABORTED or attempt.exception_type == "StalenessAbortedError"
        ):
            early = Admission(attempt.episode_id, attempt.group_id, True, STALENESS_ABORTED, filtered="stale")
        elif self.unified_admission and (
            attempt.status in ("aborted", "shutdown", "cancelled") or attempt.exception_type == "CancelledError"
        ):
            early = Admission(attempt.episode_id, attempt.group_id, False, attempt.exception_type or attempt.status)
        elif (
            self.unified_admission
            and attempt.generation == "direct"
            and attempt.exception_type == "DirectTransportError"
        ):
            # The released session proved that no model output existed before the transport error.
            return Admission(
                attempt.episode_id, attempt.group_id, True, attempt.exception_type, filtered="env_setup_failed"
            )
        elif attempt.exception_type == "TrialTimeoutError":
            # A trial deadline discards the attempt even if a partial recording survived cancellation.
            allowed = self.unified_admission or "trial_timeout" in self.trajectory_filter
            early = Admission(
                attempt.episode_id,
                attempt.group_id,
                allowed,
                "trial_timeout",
                filtered="trial_timeout" if allowed else None,
            )
        elif self.unified_admission and self._supports_reward_disabled:
            # Preserve MOPD's original score/exception rules. Missing samples break
            # a complete group but can be left out of an explicitly partial one.
            if attempt.reward_disabled:
                missing = attempt.status != "completed" or attempt.exception_type is not None
            elif self.trajectory_filter:
                missing = attempt.reward is None or attempt.exception_type in TIMEOUT_EXCEPTIONS
            else:
                missing = attempt.reward is None or attempt.status != "completed"
            if missing:
                failure = attempt.exception_type or ("unscored" if attempt.reward is None else attempt.status)
                early = Admission(attempt.episode_id, attempt.group_id, True, failure, filtered="env_setup_failed")
        elif attempt.reward_disabled:
            # A disabled verifier excuses only the missing score, never an execution failure.
            if attempt.status != "completed" or attempt.exception_type is not None:
                early = Admission(
                    attempt.episode_id, attempt.group_id, False, f"attempt {attempt.exception_type or attempt.status}"
                )
        elif self.trajectory_filter:
            # Legacy filters combine the timeouts. Agent-only filtering requires a usable score
            # and a validated row. Neither decision may hide a model rejection.
            timed_out = (
                self.agent_timeout_policy is None
                and not self.score_timeouts
                and attempt.exception_type in TIMEOUT_EXCEPTIONS
                and (not self.unified_admission or ("timeout" in self.trajectory_filter and attempt.reward is not None))
            )
            # Typed transport and harness failures (matching evaluation/agent/outcomes.py) never provide a model
            # training target even when Harbor's verifier still writes a fallback score; model-budget timeouts stay
            # governed by score_timeouts / agent_timeout_policy.
            infra_failure = attempt.exception_type in ("MCPTransportError", "StirrupRunnerError")
            reason: str | None = None
            if timed_out:
                reason = "timeout"
            elif attempt.reward is None or infra_failure:
                reason = "env_setup_failed"
            if reason is not None and reason not in self.trajectory_filter:
                early = Admission(attempt.episode_id, attempt.group_id, False, f"{reason}, not filtered")
            elif reason == "env_setup_failed":
                # Neither missing scores nor infrastructure/harness failures provide a model training target.
                early = Admission(
                    attempt.episode_id,
                    attempt.group_id,
                    True,
                    attempt.exception_type if infra_failure and attempt.exception_type else "unscored",
                    filtered=reason,
                )
        elif attempt.status != "completed" or attempt.reward is None:
            failure = f"attempt {attempt.status}" if attempt.status != "completed" else "unscored"
            early = Admission(attempt.episode_id, attempt.group_id, False, failure)
        if early is not None and (attempt.directory is None or (not early.admitted and self.vision is None)):
            return early
        try:
            episode, spans, trained = self._read(
                attempt, weight_version, stored, min_weight_version=_integrity_floor(exact_version)
            )
        except (OutOfWindowEpisode, AbortedEpisode) as error:
            if self.unified_admission and isinstance(error, AbortedEpisode) and error.abort_reason == STALENESS_ABORTED:
                return Admission(attempt.episode_id, attempt.group_id, True, str(error), filtered="stale")
            # Invalid version evidence and other proxy aborts remain hard refusals.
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
            # A missing task score must not hide a corrupt recording in a partial MOPD group.
            if isinstance(error, TrainingContractError) or (
                self.unified_admission and self._supports_reward_disabled and not isinstance(error, EmptyEpisode)
            ):
                return Admission(
                    attempt.episode_id,
                    attempt.group_id,
                    False,
                    str(error),
                    ineligible_scored=attempt.reward is not None and attempt.exception_type not in TIMEOUT_EXCEPTIONS,
                )
            if early is not None:
                return early
            scored = reason is None and attempt.reward is not None
            if self.unified_admission:
                reason = "no_training_content"
            elif reason is None and "env_setup_failed" in self.trajectory_filter:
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
        return self._admitted_verdict(attempt, episode, trained, spans, filtered=reason)

    def admit(
        self,
        attempts: list[AttemptRecord],
        weight_version: int,
        *,
        exact_version: bool = True,
    ) -> list[Admission]:
        """Preserve attempt order while materializing TQ episodes in bounded batches."""
        locations = {a.directory for a in attempts if a.directory is not None}
        addresses = {uri: StorageUri.parse(uri) for uri in locations if is_storage_uri(uri)}
        if not addresses:
            return [self.admit_trial(attempt, weight_version, exact_version=exact_version) for attempt in attempts]
        # Async MOPD admits a burst of completions from independent prompt groups in one RPC.
        # The TQ reader checks each episode's namespace and launch before returning it.
        single_collection = exact_version or not self._supports_async_collection_batches
        if len(addresses) != len(locations) or (
            single_collection and len({addr.namespace for addr in addresses.values()}) != 1
        ):
            raise ValueError("Mixed collections or storage modes at admission")
        verdicts = []
        for first in range(0, len(attempts), 32):
            chunk = attempts[first : first + 32]
            stored = tq_episode.load_episodes([addresses[a.directory] for a in chunk if a.directory is not None])
            for attempt in chunk:
                source = stored[attempt.directory] if attempt.directory is not None else None
                verdicts.append(self._admit(attempt, weight_version, exact_version, source))
        return verdicts

    def admit_trial(
        self,
        attempt: AttemptRecord,
        weight_version: int | None = None,
        *,
        exact_version: bool = True,
    ) -> Admission:
        """Stream one attempt, retaining only the evidence needed for main's later version binding."""
        stored = None
        if weight_version is None:
            if attempt.directory is not None and is_storage_uri(attempt.directory):
                stored = tq_episode.load_episodes([attempt.directory])[attempt.directory]
                summary = trace_summary(stored.trace)
            else:
                summary = read_trace_summary(attempt.directory)
            weight_version = summary.newest_version if summary and summary.newest_version is not None else 0
        return self._admit(attempt, weight_version, exact_version, stored)

    def _admit(
        self, attempt: AttemptRecord, weight_version: int, exact_version: bool, stored: EpisodeData | None
    ) -> Admission:
        if attempt.episode_id in self._verdicts:
            self.discard([attempt.episode_id])
        verdict = self._verdict(attempt, weight_version, stored, exact_version=exact_version)
        if attempt.reward_disabled:
            verdict = dataclasses.replace(verdict, reward_disabled=True)
        self._verdicts[attempt.episode_id] = verdict
        if verdict.filtered is not None:
            self._filtered.add(attempt.episode_id)
        return verdict

    @staticmethod
    def _cached_window_problem(
        episode: Episode | Admission, weight_version: int, min_weight_version: int | None
    ) -> str | None:
        """Re-check a cached episode's admitted version and span bounds against ``[min_weight_version, weight_version]``
        (``None``: exactly ``weight_version``). Training passes ``_integrity_floor``: the freshness cutoff itself belongs
        to the group verdict, not to one episode."""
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
        exact_version: bool = True,
        min_weight_version: int | None = None,
    ) -> list[Admission]:
        """Re-check trace integrity at ``weight_version`` and stamp ``Episode.weight_version`` / ``RecordedSegment.weight_version``.

        ``exact_version`` (sync) requires every token at ``weight_version``. In bounded async, first check trace
        integrity. Unified admission then compares each member's oldest sampled version to ``min_weight_version``.
        A session admitted before that cutoff can have fresh output. Other modes check freshness by group.
        Uncached attempts (e.g., reused disk receipts after cold restart) fall back to full admission via ``_verdict``.
        """
        floor = min_weight_version if self.unified_admission and not exact_version else None
        verdicts: list[Admission] = []
        for attempt in attempts:
            eid = attempt.episode_id
            cached = self._verdicts.get(eid)
            if cached is None or cached.reward_disabled != attempt.reward_disabled:
                cached = self.admit_trial(attempt, weight_version, exact_version=exact_version)
                if not floor:
                    verdicts.append(cached)
                    continue
            if eid in self._admitted or cached.filtered == "invalid_tokens":
                episode = self._admitted.get(eid, cached)
                oldest = episode.oldest_weight_version
                newest = episode.newest_weight_version
                problem = self._cached_window_problem(episode, weight_version, _integrity_floor(exact_version))
                if problem is not None:
                    self.discard([eid])
                    verdict = Admission(
                        eid,
                        attempt.group_id,
                        False,
                        reason=problem,
                        oldest_weight_version=oldest,
                        newest_weight_version=newest,
                        reward_disabled=cached.reward_disabled,
                    )
                    self._verdicts[eid] = verdict
                    verdicts.append(verdict)
                    continue
                if isinstance(episode, Episode) and floor is not None and oldest is not None and oldest < floor:
                    self.discard([eid])
                    self._filtered.add(eid)
                    cached = Admission(
                        eid,
                        attempt.group_id,
                        True,
                        reason=f"oldest sampled version {oldest} precedes {floor}",
                        filtered="stale",
                        reward_disabled=cached.reward_disabled,
                    )
                elif isinstance(episode, Episode):
                    self._admitted[eid] = _rebind_episode(episode, weight_version)
                    self._trained[eid] = _rebind_episode(self._trained[eid], weight_version)
            verdict = dataclasses.replace(cached, group_id=attempt.group_id)
            self._verdicts[eid] = verdict
            verdicts.append(verdict)
        return verdicts

    def _row_attempts(self, attempts: list[AttemptRecord]) -> list[AttemptRecord]:
        """Require admission for the whole selection, retaining order but skipping rowless filtered members."""
        missing = [
            attempt.episode_id
            for attempt in attempts
            if (verdict := self._verdicts.get(attempt.episode_id)) is None
            or not verdict.admitted
            or verdict.reward_disabled != attempt.reward_disabled
        ]
        if missing:
            raise ValueError(f"{len(missing)} attempt(s) were not admitted, first {missing[0]}")
        return [attempt for attempt in attempts if attempt.episode_id in self._trained]

    def rows(
        self,
        attempts: list[AttemptRecord],
        *,
        keep_other_cached: bool = False,
        min_group_size: int | None = None,
    ) -> list[Trajectory]:
        """Rows of complete (or crash-tolerant partial) admitted groups: group-relative advantages over rewards."""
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
        elif min_group_size is not None and min_group_size < self.group_size:
            if type(min_group_size) is not int or min_group_size < 2:
                raise ValueError(f"min_group_size must be an integer >= 2, got {min_group_size!r}")
            counts: dict[str, int] = {}
            for attempt, _ in kept:
                counts[attempt.group_id] = counts.get(attempt.group_id, 0) + 1
            bad = {gid: n for gid, n in counts.items() if not min_group_size <= n <= self.group_size}
            if bad:
                raise ValueError(
                    f"partial group(s) {bad} outside allowed [{min_group_size}, {self.group_size}] member range"
                )
            group_relative(group_size=None, correction=self.correction, unbiased=self.unbiased_advantage)(
                [t for _, t in kept]
            )
        else:
            group_relative(group_size=self.group_size, correction=self.correction, unbiased=self.unbiased_advantage)(
                [t for _, t in kept]
            )
        for attempt, trajectory in kept:
            if not trajectory.transitions:
                continue
            adv = trajectory.transitions[0].advantage
            spans = self._spans.get(attempt.episode_id, ())
            if adv is not None and adv > 0.0 and any(s.main and s.recovered_tool_error for s in spans):
                orig_ep = self._admitted[attempt.episode_id]
                trained_ep = self._trained[attempt.episode_id]
                masked_ep = exclude_recovered_tool_errors(orig_ep, spans, trained_ep)
                if masked_ep is not trained_ep:
                    kept_by_key = {(seg.index, seg.last_request_id): seg for seg in masked_ep.segments}
                    new_transitions = []
                    dropped_tokens = 0
                    dropped_rows = 0
                    for transition in trajectory.transitions:
                        old_seg = transition.recorded
                        assert old_seg is not None
                        new_seg = kept_by_key.get((old_seg.index, old_seg.last_request_id))
                        if new_seg is None:
                            dropped_tokens += old_seg.trained_tokens
                            dropped_rows += 1
                            continue
                        masked_delta = old_seg.trained_tokens - new_seg.trained_tokens
                        transition.recorded = new_seg
                        if masked_delta > 0:
                            transition.algo_extra[RECOVERED_TOOL_ERROR_MASKED_TOKENS] = masked_delta
                        new_transitions.append(transition)
                    if new_transitions:
                        if dropped_tokens > 0:
                            new_transitions[0].algo_extra[RECOVERED_TOOL_ERROR_MASKED_TOKENS] = (
                                int(new_transitions[0].algo_extra.get(RECOVERED_TOOL_ERROR_MASKED_TOKENS, 0))
                                + dropped_tokens
                            )
                        if dropped_rows > 0:
                            new_transitions[0].algo_extra[RECOVERED_TOOL_ERROR_MASKED_ROWS] = dropped_rows
                    trajectory.transitions = new_transitions
        trained = [trajectory for attempt, trajectory in episodes if self._verdicts[attempt.episode_id].trained_rows]
        if keep_other_cached:
            self.discard([attempt.episode_id for attempt in attempts])
        else:
            self.discard()
        # A partial group still has G slots, including any absent from the controller's selection.
        batch = len({a.group_id for a in attempts}) * self.group_size if self.unified_admission else len(attempts)
        return segment_rows(trained, update_episodes=batch)

    def _verl_advantages(self, kept: list[tuple[AttemptRecord, Trajectory]]) -> None:
        """verl's GRPO outcome advantage over each group's kept members (module docstring)."""
        groups: dict[str, list[tuple[AttemptRecord, Trajectory]]] = {}
        for attempt, trajectory in kept:
            groups.setdefault(attempt.group_id, []).append((attempt, trajectory))
        for members in groups.values():
            if len(members) > 1 or self.unbiased_advantage:
                group_relative(eps=_ADVANTAGE_EPS, correction=self.correction, unbiased=self.unbiased_advantage)(
                    [t for _, t in members]
                )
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

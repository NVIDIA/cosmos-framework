# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Multi-response PPO episodes as recorded rows.

A PPO episode is an ordered chain of responses (model calls) separated by observations; the text
``PPOEpisode`` -- one prompt, one response -- is its one-row, one-response case. A row is one recorded
forward (an agent serving segment or a refused generation, ``schema.RecordedSegment``) and the chain
actions it owns: ``positions`` are the unshifted indices of tokens the policy sampled in the episode's
chain, grouped into ``responses`` that carry their place ``step`` in that chain. Observations and copied
history stay in the row as context and never enter the GAE time axis. Sampled tokens outside the chain
(a subagent's) are listed in ``excluded``: recorded, never trained.

Rows travel as single-transition ``Trajectory`` objects, so the PPO wire invariant (one transition per
trajectory) holds; an episode is the set of rows naming its ``episode_id``. Each role attaches its result
to the row payload: the critic's old values (``RowCriticScore``), the frozen reference's logprobs
(``RowReferenceScore``, only when a reference is needed), the policy's fixed training targets
(``PPORowTargets``) and, under ``rl.old_logprob_source="recompute"``, the actor's own logprobs fixed before
its first optimizer step of the batch (``RowAnchorLogprobs``, the ratio's π_old). Every array is aligned
with ``positions``. A row's own ``old_logprobs`` are the recorded behavior logprobs and never change.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cosmos_framework.posttrain.algorithm.ppo.wire import canonical_digest
from cosmos_framework.posttrain.schema.trajectory import ObsBundle, RecordedSegment, Status, Trajectory, Transition

PPO_ROW_KEY = "ppo_row"
PPO_ROW_SCHEMA_VERSION = 1
# A raw sampled-token logprob is <= 0; float rounding in the engine may leave it slightly above.
_LOGPROB_SLACK = 1e-6


def _ints(values: Sequence[int], name: str) -> tuple[int, ...]:
    result = tuple(values)
    if any(type(value) is not int for value in result):
        raise TypeError(f"{name} must contain exact integers")
    return result


def _floats(values: Sequence[float], name: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if any(not math.isfinite(value) for value in result):
        raise ValueError(f"{name} must be finite")
    return result


def _increasing(values: tuple[int, ...]) -> bool:
    return all(later > earlier for earlier, later in zip(values, values[1:]))


@dataclass(frozen=True)
class PPOResponse:
    """One response of the chain: a contiguous run of its row's ``positions``."""

    request_id: str
    step: int  # the response's index in its episode's chain, 0..K-1 across the episode's rows
    start: int  # the first of the response's entries in the row's ``positions``
    length: int

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("a PPO response needs its request id")
        for name in ("step", "start"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"PPO response {name} must be a non-negative integer")
        if type(self.length) is not int or self.length < 1:
            raise ValueError("a PPO response holds at least one action")


@dataclass(frozen=True)
class PPOSequenceRow:
    """One recorded forward of a PPO episode and the chain actions it owns."""

    row_id: str
    episode_id: str
    group_id: str  # the prompt the episode answers; episodes of one prompt share it
    row: int
    rows: int
    policy_version: int
    recording: RecordedSegment
    positions: tuple[int, ...]  # unshifted token indices of the chain actions, ascending
    old_logprobs: tuple[float, ...]  # the behavior (rollout) logprob of each of those actions
    responses: tuple[PPOResponse, ...]
    excluded: tuple[int, ...]  # sampled tokens outside the chain: recorded, never trained
    terminal_reward: float  # the episode's verifier reward
    terminated: bool
    truncated: bool
    prompt_tokens: int  # M_p: the chain actions of every episode of this row's prompt in the batch

    def __post_init__(self) -> None:
        object.__setattr__(self, "positions", _ints(self.positions, "positions"))
        object.__setattr__(self, "excluded", _ints(self.excluded, "excluded"))
        object.__setattr__(self, "old_logprobs", _floats(self.old_logprobs, "old_logprobs"))
        object.__setattr__(self, "responses", tuple(self.responses))
        object.__setattr__(self, "terminal_reward", float(self.terminal_reward))
        for name in ("row_id", "episode_id", "group_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"PPO row {name} must be a non-empty string")
        if type(self.rows) is not int or type(self.row) is not int or not 0 <= self.row < self.rows:
            raise ValueError(f"PPO row {self.row_id}: row {self.row!r} is outside its episode's {self.rows!r} rows")
        if type(self.policy_version) is not int or self.policy_version < 0:
            raise ValueError(f"PPO row {self.row_id}: policy_version must be a non-negative integer")
        if not isinstance(self.recording, RecordedSegment) or self.recording.weight_version != self.policy_version:
            raise ValueError(f"PPO row {self.row_id}: its recording is not one of policy version {self.policy_version}")
        if not self.positions or self.positions[0] < 1 or not _increasing(self.positions):
            raise ValueError(f"PPO row {self.row_id}: positions must be non-empty, ascending and conditioned")
        if self.positions[-1] >= self.recording.tokens:
            raise ValueError(
                f"PPO row {self.row_id}: a position lies past its recording's {self.recording.tokens} tokens"
            )
        if len(self.old_logprobs) != len(self.positions) or any(v > _LOGPROB_SLACK for v in self.old_logprobs):
            raise ValueError(f"PPO row {self.row_id}: old_logprobs must be one raw logprob per position")
        if not _increasing(self.excluded) or set(self.excluded) & set(self.positions):
            raise ValueError(f"PPO row {self.row_id}: excluded positions must be ascending and outside the chain")
        if not self.responses or any(not isinstance(item, PPOResponse) for item in self.responses):
            raise ValueError(f"PPO row {self.row_id}: needs its responses")
        offset = 0
        for previous, response in zip((None, *self.responses), self.responses):
            if response.start != offset or (previous is not None and response.step <= previous.step):
                raise ValueError(f"PPO row {self.row_id}: responses must partition positions in chain order")
            offset += response.length
        if offset != len(self.positions):
            raise ValueError(f"PPO row {self.row_id}: responses cover {offset} of {len(self.positions)} positions")
        if type(self.terminated) is not bool or type(self.truncated) is not bool or self.terminated == self.truncated:
            raise ValueError(f"PPO row {self.row_id}: exactly one of terminated or truncated must hold")
        if not math.isfinite(self.terminal_reward):
            raise ValueError(f"PPO row {self.row_id}: terminal_reward must be finite")
        if type(self.prompt_tokens) is not int or self.prompt_tokens < len(self.positions):
            raise ValueError(f"PPO row {self.row_id}: M_p {self.prompt_tokens!r} is below its own chain actions")


@dataclass(frozen=True)
class RowCriticScore:
    """The critic's old values: one per chain action state, and each response's closing state."""

    values: tuple[float, ...]  # V before each action, aligned with the row's positions
    bootstraps: tuple[float, ...]  # V after each response's last action, aligned with the row's responses

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", _floats(self.values, "critic values"))
        object.__setattr__(self, "bootstraps", _floats(self.bootstraps, "critic bootstraps"))


@dataclass(frozen=True)
class RowReferenceScore:
    """The frozen reference's logprob of each chain action."""

    action_logprobs: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "action_logprobs", _floats(self.action_logprobs, "reference logprobs"))


@dataclass(frozen=True)
class RowAnchorLogprobs:
    """The actor's own logprob of each chain action, fixed once per batch before its first optimizer step."""

    action_logprobs: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "action_logprobs", _floats(self.action_logprobs, "anchor logprobs"))


_TARGET_ARRAYS = ("action_rewards", "advantages", "returns", "value_advantages")


@dataclass(frozen=True)
class PPORowTargets:
    """Fixed training targets of a row's chain actions, computed over its whole episode.

    ``advantages`` are the batch-normalized policy advantages; ``value_advantages`` the raw GAE terms, so
    ``returns = old value + value_advantages``. ``sample_tokens`` is M_s, the chain actions of the row's whole
    episode (the ``sample_mean`` denominator), counted from the episode's rows.
    """

    action_rewards: tuple[float, ...]
    advantages: tuple[float, ...]
    returns: tuple[float, ...]
    value_advantages: tuple[float, ...]
    sample_tokens: int

    def __post_init__(self) -> None:
        for name in _TARGET_ARRAYS:
            object.__setattr__(self, name, _floats(getattr(self, name), name))
        if type(self.sample_tokens) is not int or self.sample_tokens < 1:
            raise ValueError(f"PPO targets: sample_tokens must be a positive integer, got {self.sample_tokens!r}")


def _check(row: PPOSequenceRow, critic: Any, reference: Any, targets: Any, anchor: Any = None) -> None:
    count = len(row.positions)
    if critic is not None:
        if not isinstance(critic, RowCriticScore):
            raise TypeError(f"PPO row {row.row_id}: critic overlay must be a RowCriticScore")
        if len(critic.values) != count or len(critic.bootstraps) != len(row.responses):
            raise ValueError(f"PPO row {row.row_id}: critic values do not align with its positions and responses")
    if reference is not None:
        if not isinstance(reference, RowReferenceScore) or len(reference.action_logprobs) != count:
            raise ValueError(f"PPO row {row.row_id}: reference logprobs do not align with its positions")
    if targets is not None:
        if not isinstance(targets, PPORowTargets):
            raise TypeError(f"PPO row {row.row_id}: targets overlay must be PPORowTargets")
        if any(len(getattr(targets, name)) != count for name in _TARGET_ARRAYS):
            raise ValueError(f"PPO row {row.row_id}: targets do not align with its positions")
        if not count <= targets.sample_tokens <= row.prompt_tokens:
            raise ValueError(
                f"PPO row {row.row_id}: M_s {targets.sample_tokens} is outside its own {count} actions and "
                f"its prompt's {row.prompt_tokens}"
            )
    if anchor is not None:
        if not isinstance(anchor, RowAnchorLogprobs) or len(anchor.action_logprobs) != count:
            raise ValueError(f"PPO row {row.row_id}: anchor logprobs do not align with its positions")


def row_to_trajectory(row: PPOSequenceRow) -> Trajectory:
    """Encode one row as a single-transition PPO wire object."""
    if not isinstance(row, PPOSequenceRow):
        raise TypeError("row_to_trajectory requires a PPOSequenceRow")
    transition = Transition(
        obs=ObsBundle(id=row.group_id),
        step_idx=row.row,
        policy_info={"weight_version": row.policy_version},
        recorded=row.recording,
        algo_extra={PPO_ROW_KEY: {"schema_version": PPO_ROW_SCHEMA_VERSION, "row": row}},
    )
    return Trajectory(
        transitions=[transition],
        id=row.row_id,
        session=row.episode_id,
        status=Status.COMPLETED,
        group_id=row.group_id,
    )


def is_row_trajectory(trajectory: Trajectory) -> bool:
    """Whether a PPO wire object is a recorded row (else a text PPO episode)."""
    return len(trajectory.transitions) == 1 and PPO_ROW_KEY in trajectory.transitions[0].algo_extra


def _payload(trajectory: Trajectory) -> dict[str, Any]:
    if not isinstance(trajectory, Trajectory) or len(trajectory.transitions) != 1:
        raise ValueError("a PPO row trajectory holds exactly one transition")
    payload = trajectory.transitions[0].algo_extra.get(PPO_ROW_KEY)
    if not isinstance(payload, dict) or payload.get("schema_version") != PPO_ROW_SCHEMA_VERSION:
        raise ValueError(f"trajectory {trajectory.id!r} carries no PPO row payload of the current schema")
    row = payload.get("row")
    if not isinstance(row, PPOSequenceRow) or row.row_id != trajectory.id:
        raise ValueError(f"trajectory {trajectory.id!r} does not hold its own PPO row")
    if trajectory.transitions[0].recorded != row.recording:
        raise ValueError(f"PPO row {row.row_id}: its transition replays another recording")
    return payload


def trajectory_to_row(trajectory: Trajectory) -> PPOSequenceRow:
    return _payload(trajectory)["row"]


def row_scores(
    trajectory: Trajectory,
) -> tuple[PPOSequenceRow, RowCriticScore | None, RowReferenceScore | None, PPORowTargets | None]:
    """The row and the overlays attached to it so far, validated against its alignment."""
    payload = _payload(trajectory)
    row = payload["row"]
    critic, reference, targets = payload.get("critic"), payload.get("reference"), payload.get("targets")
    _check(row, critic, reference, targets, payload.get("anchor"))
    return row, critic, reference, targets


def row_anchor(trajectory: Trajectory) -> RowAnchorLogprobs | None:
    """The actor's fixed π_old of the row's chain actions, when the batch's anchor was fixed."""
    payload = _payload(trajectory)
    anchor = payload.get("anchor")
    _check(payload["row"], None, None, None, anchor)
    return anchor


_OVERLAYS = frozenset({"critic", "reference", "targets", "anchor"})


def attach_row_overlays(trajectory: Trajectory, **overlays: Any) -> Trajectory:
    """A copy of the row with ``critic``, ``reference``, ``targets`` or ``anchor`` attached; the row itself never
    changes."""
    if set(overlays) - _OVERLAYS:
        raise ValueError(f"unknown PPO row overlays {sorted(set(overlays) - _OVERLAYS)}")
    payload = dict(_payload(trajectory))
    payload.update(overlays)
    _check(
        payload["row"], payload.get("critic"), payload.get("reference"), payload.get("targets"), payload.get("anchor")
    )
    transition = trajectory.transitions[0]
    return dataclasses.replace(
        trajectory,
        transitions=[
            dataclasses.replace(
                transition,
                policy_info=copy.deepcopy(transition.policy_info),
                algo_extra={**transition.algo_extra, PPO_ROW_KEY: payload},
            )
        ],
    )


def row_digest(trajectory: Trajectory) -> str:
    """The row's identity: its recording, chain positions and behavior, never an overlay."""
    return canonical_digest(trajectory_to_row(trajectory))


def row_batch_digest(trajectories: Sequence[Trajectory]) -> str:
    """One batch identity, independent of the order the rows arrived in (rank shares concatenate in rank order)."""
    digests = sorted(row_digest(trajectory) for trajectory in trajectories)
    if not digests or len(set(digests)) != len(digests):
        raise ValueError("a PPO row batch needs distinct rows")
    return canonical_digest(tuple(digests))


__all__ = [
    "PPO_ROW_KEY",
    "PPOResponse",
    "PPORowTargets",
    "PPOSequenceRow",
    "RowAnchorLogprobs",
    "RowCriticScore",
    "RowReferenceScore",
    "attach_row_overlays",
    "is_row_trajectory",
    "row_anchor",
    "row_batch_digest",
    "row_digest",
    "row_scores",
    "row_to_trajectory",
    "trajectory_to_row",
]

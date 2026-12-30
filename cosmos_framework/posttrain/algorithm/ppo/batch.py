# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Synchronous PPO batch preparation and deterministic scheduling."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from cosmos_framework.posttrain.algorithm.ppo.gae import compute_gae
from cosmos_framework.posttrain.algorithm.ppo.losses import normalize_advantages, sampled_k3_kl
from cosmos_framework.posttrain.algorithm.ppo.records import PPOStepSource, PPOStepTargets, PPOTargetStep
from cosmos_framework.posttrain.algorithm.ppo.rows import (
    PPORowTargets,
    PPOSequenceRow,
    RowCriticScore,
    RowReferenceScore,
)
from cosmos_framework.posttrain.algorithm.ppo.views import (
    CriticScore,
    PPOEpisode,
    PPOTrainingEpisode,
    ReferenceScore,
    strict_join_ppo_results,
)
from cosmos_framework.posttrain.schema.trajectory import Trajectory


@dataclass(frozen=True)
class PPOMinibatch:
    """One optimizer minibatch, subdivided into fixed-size microbatches."""

    epoch: int
    minibatch_index: int
    microbatches: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class PPOUpdatePlan:
    """The schedule PARAMETERS for one prepared batch — never the schedule itself.

    This is the whole of what the controller hands a trainable role for an update: recipe values it
    read out of `config/rl.py`, with seed derivation owned by the recipe. Text PPO offsets it by
    publication; Joint PPO preserves the reference's fixed per-rank shuffle. Expanding these
    parameters into epochs, global minibatches and this rank's micro-batches is the
    ROLE's job, because only the role knows its live `ParallelDims` and which contiguous shard of
    the global episode order its cache actually holds. A controller that shipped a materialized
    schedule instead would have to guess both, which is exactly how a schedule and a cache come to
    disagree.
    """

    epochs: int
    num_minibatches: int
    microbatch_size: int
    seed: int
    rank_seeded_torch_shuffle: bool = False

    def __post_init__(self) -> None:
        for name in ("epochs", "num_minibatches", "microbatch_size"):
            _require_positive_integer(getattr(self, name), name)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")


def make_ppo_update_plan(config: object, policy_version: int) -> PPOUpdatePlan:
    """Build one iteration's immutable role-owned PPO update parameters."""
    return PPOUpdatePlan(
        epochs=int(getattr(config, "ppo_epochs")),
        num_minibatches=int(getattr(config, "num_minibatches")),
        microbatch_size=int(getattr(config, "microbatch_size")),
        seed=int(getattr(config, "seed")) + policy_version,
    )


def prepare_ppo_training_batch(
    episodes: Sequence[PPOEpisode],
    reference_results: Sequence[ReferenceScore],
    critic_results: Sequence[CriticScore],
    *,
    gamma: float,
    gae_lambda: float,
    reference_kl_coef: float,
    reduce_stats: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[PPOTrainingEpisode, ...]:
    """Strictly join role outputs and construct immutable token-level PPO targets.

    Reference-KL shaping uses rollout-time behavior log-probabilities. Those
    statistics and the old critic estimates remain immutable for every PPO
    epoch; only the returned normalized policy advantages differ from raw GAE.
    """
    if not math.isfinite(reference_kl_coef) or reference_kl_coef < 0.0:
        raise ValueError(f"reference_kl_coef must be finite and >= 0, got {reference_kl_coef}")
    joined = strict_join_ppo_results(list(episodes), list(reference_results), list(critic_results))
    policy_versions = {item.episode.policy_version for item in joined}
    if len(policy_versions) != 1:
        raise ValueError("a PPO on-policy batch must contain exactly one policy_version")

    batch_size = len(joined)
    max_actions = max(len(item.episode.action_token_ids) for item in joined)
    rewards = torch.zeros((batch_size, max_actions), dtype=torch.float64)  # [B,T]
    values = torch.zeros((batch_size, max_actions + 1), dtype=torch.float64)  # [B,T+1]
    action_mask = torch.zeros((batch_size, max_actions), dtype=torch.bool)  # [B,T]
    terminated = torch.zeros(batch_size, dtype=torch.bool)  # [B]
    truncated = torch.zeros(batch_size, dtype=torch.bool)  # [B]

    for row, scored in enumerate(joined):
        episode = scored.episode
        action_length = len(episode.action_token_ids)
        row_mask = torch.tensor(episode.action_mask, dtype=torch.bool)  # [Te]
        old_logprobs = torch.tensor(episode.old_logprobs, dtype=torch.float64)  # [Te]
        reference_logprobs = torch.tensor(scored.reference.action_logprobs, dtype=torch.float64)  # [Te]
        process_rewards = torch.tensor(episode.process_rewards, dtype=torch.float64)  # [Te]
        kl_penalties = sampled_k3_kl(reference_logprobs, old_logprobs)  # [Te]
        shaped_rewards = process_rewards - reference_kl_coef * kl_penalties  # [Te]
        shaped_rewards = torch.where(row_mask, shaped_rewards, torch.zeros_like(shaped_rewards))  # [Te]
        final_action = int(row_mask.sum().item()) - 1
        shaped_rewards[final_action] += episode.terminal_reward

        rewards[row, :action_length] = shaped_rewards
        values[row, : action_length + 1] = torch.tensor(scored.critic.values, dtype=torch.float64)  # [Te+1]
        action_mask[row, :action_length] = row_mask
        terminated[row] = episode.terminated
        truncated[row] = episode.truncated

    value_advantages, returns = compute_gae(
        rewards,
        values,
        action_mask,
        terminated,
        truncated,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )  # [B,T], [B,T]
    advantages = normalize_advantages(value_advantages, action_mask, reduce_stats=reduce_stats)  # [B,T]

    training_episodes: list[PPOTrainingEpisode] = []
    for row, scored in enumerate(joined):
        action_length = len(scored.episode.action_token_ids)
        training_episodes.append(
            PPOTrainingEpisode(
                scored=scored,
                action_rewards=tuple(float(value) for value in rewards[row, :action_length].tolist()),
                advantages=tuple(float(value) for value in advantages[row, :action_length].tolist()),
                returns=tuple(float(value) for value in returns[row, :action_length].tolist()),
                value_advantages=tuple(float(value) for value in value_advantages[row, :action_length].tolist()),
            )
        )
    return tuple(training_episodes)


def requires_reference(*, reference_kl_coef: float, jsd_coef: float) -> bool:
    """Whether a PPO recipe scores a frozen reference: the KL-shaped reward and the JSD term both read it."""
    return float(reference_kl_coef) > 0.0 or float(jsd_coef) > 0.0


def prepare_ppo_row_targets(
    rows: Sequence[tuple[PPOSequenceRow, RowCriticScore, RowReferenceScore | None]],
    *,
    gamma: float,
    gae_lambda: float,
    reference_kl_coef: float,
) -> tuple[PPORowTargets, ...]:
    """Fixed targets of every row, computed over whole episodes; rows may arrive in any order.

    An episode's responses, read across its rows in row order, form one chain whose GAE runs once
    (``prepare_sequence_targets``): an observation between two responses is not a time step and a row
    boundary is not a truncation, so changing how an episode splits into rows changes no target. The
    episode's verifier reward is its last chain action's reward. With ``reference_kl_coef > 0`` every
    action's reward is also shaped by ``-reference_kl_coef * k3(reference, behavior)``, and that one
    shaped reward is what both the advantages and the critic returns read; without it no reference is
    read at all. Advantages are normalized once over every chain action of the batch (the batch is
    whole on every rank, so the statistics are global without a collective). Each row's targets carry M_s,
    its episode's chain actions counted over the episode's rows; a prompt's episodes must add up to the
    M_p its rows carry.
    """
    if not math.isfinite(reference_kl_coef) or reference_kl_coef < 0.0:
        raise ValueError(f"reference_kl_coef must be finite and >= 0, got {reference_kl_coef}")
    if not rows:
        raise ValueError("PPO row targets need at least one row")
    if len({row.policy_version for row, _critic, _reference in rows}) != 1:
        raise ValueError("a PPO on-policy batch must contain exactly one policy_version")
    episodes: dict[str, list[int]] = {}
    for index, (row, critic, reference) in enumerate(rows):
        if not isinstance(row, PPOSequenceRow) or not isinstance(critic, RowCriticScore):
            raise TypeError("PPO row targets need each row with its critic score")
        if len(critic.values) != len(row.positions) or len(critic.bootstraps) != len(row.responses):
            raise ValueError(f"PPO row {row.row_id}: critic values do not align with its positions")
        if reference_kl_coef > 0.0 and (
            not isinstance(reference, RowReferenceScore) or len(reference.action_logprobs) != len(row.positions)
        ):
            raise ValueError(f"PPO row {row.row_id}: reference_kl_coef > 0 needs its reference logprobs")
        episodes.setdefault(row.episode_id, []).append(index)
    steps: list[PPOTargetStep] = []
    owners: list[tuple[int, int]] = []  # (input row index, the response's index in that row)
    for episode_id, indices in episodes.items():
        ordered = sorted(indices, key=lambda index: rows[index][0].row)
        first = rows[ordered[0]][0]
        if [rows[index][0].row for index in ordered] != list(range(first.rows)):
            raise ValueError(f"PPO episode {episode_id}: rows {[rows[i][0].row for i in ordered]} of {first.rows}")
        facts = {
            (r.group_id, r.rows, r.terminal_reward, r.terminated, r.truncated)
            for r, _c, _f in (rows[i] for i in ordered)
        }
        if len(facts) != 1:
            raise ValueError(f"PPO episode {episode_id}: its rows disagree on the episode's prompt or outcome")
        chain = [(index, position) for index in ordered for position in range(len(rows[index][0].responses))]
        for step, (index, position) in enumerate(chain):
            row, critic, reference = rows[index]
            response = row.responses[position]
            if response.step != step:
                raise ValueError(
                    f"PPO episode {episode_id}: response {response.request_id} is step {response.step}, not {step}"
                )
            window = slice(response.start, response.start + response.length)
            rewards = torch.zeros(response.length, dtype=torch.float64)  # [T]
            if reference_kl_coef > 0.0:
                old = torch.tensor(row.old_logprobs[window], dtype=torch.float64)  # [T]
                ref = torch.tensor(reference.action_logprobs[window], dtype=torch.float64)  # [T]
                rewards = rewards - reference_kl_coef * sampled_k3_kl(ref, old)  # [T]
            last = step == len(chain) - 1
            if last:
                rewards[-1] += row.terminal_reward
            steps.append(
                PPOTargetStep(
                    source=PPOStepSource(
                        sample_id=f"{row.row_id}#{response.step}",
                        episode_id=episode_id,
                        fragment_id=row.row_id,
                        step_idx=step,
                    ),
                    rewards=tuple(rewards.tolist()),
                    values=(*critic.values[window], critic.bootstraps[position]),
                    mask=(True,) * response.length,
                    terminated=last and row.terminated,
                    truncated=last and row.truncated,
                    policy_version=row.policy_version,
                )
            )
            owners.append((index, position))
    # M_s counts each chain action of an episode once, over all its rows; copied history, observations and a
    # subagent's tokens are no positions. A prompt's samples must add up to the M_p its rows were given.
    sample_tokens = {
        episode_id: sum(len(rows[index][0].positions) for index in indices) for episode_id, indices in episodes.items()
    }
    prompt_tokens: dict[str, int] = {}
    for episode_id, indices in episodes.items():
        group_id = rows[indices[0]][0].group_id
        prompt_tokens[group_id] = prompt_tokens.get(group_id, 0) + sample_tokens[episode_id]
    for row, _critic, _reference in rows:
        if row.prompt_tokens != prompt_tokens[row.group_id]:
            raise ValueError(
                f"PPO prompt {row.group_id}: row {row.row_id} carries M_p {row.prompt_tokens}, its episodes in the "
                f"batch hold {prompt_tokens[row.group_id]} chain actions"
            )
    targets = prepare_sequence_targets(steps, gamma=gamma, gae_lambda=gae_lambda)
    raw = torch.tensor([value for item in targets for value in item.advantages], dtype=torch.float64)  # [N]
    normalized = normalize_advantages(raw[None], torch.ones_like(raw[None], dtype=torch.bool))[0].tolist()  # [N]
    parts: dict[int, dict[int, tuple[PPOTargetStep, PPOStepTargets, list[float]]]] = {}
    offset = 0
    for step, item, (index, position) in zip(steps, targets, owners, strict=True):
        width = len(item.advantages)
        parts.setdefault(index, {})[position] = (step, item, normalized[offset : offset + width])
        offset += width
    result: list[PPORowTargets] = []
    for index, (row, _critic, _reference) in enumerate(rows):
        pieces = [parts[index][position] for position in range(len(row.responses))]
        result.append(
            PPORowTargets(
                action_rewards=tuple(value for step, _item, _norm in pieces for value in step.rewards),
                advantages=tuple(value for _step, _item, norm in pieces for value in norm),
                returns=tuple(value for _step, item, _norm in pieces for value in item.returns),
                value_advantages=tuple(value for _step, item, _norm in pieces for value in item.advantages),
                sample_tokens=sample_tokens[row.episode_id],
            )
        )
    return tuple(result)


def ppo_row_minibatches(
    rows: Sequence[Trajectory],
    *,
    epochs: int,
    num_minibatches: int,
    seed: int,
    dp_rank: int,
    dp_world: int,
) -> tuple[PPOMinibatch, ...]:
    """Schedule recorded rows: a minibatch is a set of prompts, a forward is one row.

    Each epoch permutes the batch's prompts (``group_id``) with a seed derived from ``seed`` and the
    epoch, splits them into ``num_minibatches`` near-equal groups, and plans each group's rows over
    the DP ranks longest-first (``workers/train_order.py::lpt_rank_share``), so a prompt's rows are never
    split across optimizer steps. Every rank walks the same number of one-row micro-batches; a rank
    short of rows walks empty ones, which the objective runs as zero-weight probes. The plan is a
    pure function of the rows, so every rank derives the same one from the whole batch it holds.
    """
    from cosmos_framework.posttrain.workers.train_order import lpt_rank_share

    _require_positive_integer(epochs, "epochs")
    _require_positive_integer(num_minibatches, "num_minibatches")
    _require_positive_integer(dp_world, "dp_world")
    if type(dp_rank) is not int or not 0 <= dp_rank < dp_world:
        raise ValueError(f"dp_rank {dp_rank!r} is outside model data-parallel world {dp_world}")
    prompts = sorted({str(row.group_id) for row in rows})
    if not prompts:
        raise ValueError("cannot schedule an empty PPO row batch")
    if num_minibatches > len(prompts):
        raise ValueError(f"num_minibatches={num_minibatches} exceeds the batch's {len(prompts)} prompts")
    schedule: list[PPOMinibatch] = []
    for epoch in range(epochs):
        order = list(prompts)
        random.Random(_shard_permutation_seed(seed, epoch, 0)).shuffle(order)
        start = 0
        for index in range(num_minibatches):
            size = len(order) // num_minibatches + int(index < len(order) % num_minibatches)
            chosen = set(order[start : start + size])
            start += size
            own_rows, width = lpt_rank_share(
                [row for row in rows if str(row.group_id) in chosen], dp_rank=dp_rank, dp_world=dp_world
            )
            own = [(row.id,) for row in own_rows]
            schedule.append(PPOMinibatch(epoch, index, tuple(own + [()] * (width - len(own)))))
    return tuple(schedule)


def ppo_row_batch_metrics(
    rows: Sequence[tuple[PPOSequenceRow, RowCriticScore, RowReferenceScore | None, PPORowTargets]],
) -> dict[str, float]:
    """Summarize a recorded-row batch's fixed targets for reporting (``batch/`` keys, chain actions only).

    ``value_explained_variance`` is ``1 - Var(return - old value) / Var(return)`` over the chain actions,
    reported only when the returns vary (a batch whose episodes all scored alike leaves it undefined).
    """
    if not rows:
        raise ValueError("cannot summarize an empty PPO row batch")

    def joined(select: Callable[[Any], Sequence[float]]) -> torch.Tensor:
        return torch.tensor([value for item in rows for value in select(item)], dtype=torch.float64)  # [N]

    returns = joined(lambda item: item[3].returns)  # [N]
    values = joined(lambda item: item[1].values)  # [N]
    episodes = {row.episode_id: row.terminal_reward for row, _critic, _reference, _targets in rows}
    metrics = {
        "batch/reward_mean": sum(episodes.values()) / len(episodes),
        "batch/episodes": float(len(episodes)),
        "batch/rows": float(len(rows)),
        "batch/valid_action_tokens": float(returns.numel()),
        "batch/advantage_mean": float(joined(lambda item: item[3].advantages).mean()),
        "batch/value_advantage_mean": float(joined(lambda item: item[3].value_advantages).mean()),
        "batch/value_advantage_std": float(joined(lambda item: item[3].value_advantages).std(unbiased=False)),
        "batch/return_mean": float(returns.mean()),
        "batch/value_mean": float(values.mean()),
    }
    spread = float(returns.var(unbiased=False))
    if spread > 0.0:
        metrics["batch/value_explained_variance"] = 1.0 - float((returns - values).var(unbiased=False)) / spread
    referenced = [item for item in rows if item[2] is not None]
    if referenced:
        old = torch.tensor([v for item in referenced for v in item[0].old_logprobs], dtype=torch.float64)  # [M]
        ref = torch.tensor([v for item in referenced for v in item[2].action_logprobs], dtype=torch.float64)  # [M]
        metrics["batch/reference_kl_mean"] = float(sampled_k3_kl(ref, old).mean())
    if any(not math.isfinite(value) for value in metrics.values()):
        raise ValueError("PPO row batch summary contains non-finite metrics")
    return metrics


def _require_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _shard_permutation_seed(seed: int, epoch: int, dp_rank: int) -> int:
    """Derive one stable per-(epoch, DP coordinate) permutation seed.

    A single sequential ``random.Random(seed)`` cannot serve here: each rank draws only its OWN
    shard's permutations, so consuming the stream in a different order would give the ranks
    inconsistent — and, worse, silently overlapping — schedules. A content-derived seed makes each
    (epoch, dp_rank) draw independent of what any other rank drew, and reproducible across runs.
    """
    digest = hashlib.blake2b(f"{seed}:{epoch}:{dp_rank}".encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def ppo_minibatches(
    batch: Sequence[str],
    *,
    epochs: int,
    num_minibatches: int,
    microbatch_size: int,
    seed: int,
    dp_rank: int = 0,
    dp_world: int = 1,
    shard_sizes: tuple[int, ...] | None = None,
    rank_seeded_torch_shuffle: bool = False,
) -> tuple[PPOMinibatch, ...]:
    """Schedule local cached samples, with equal forward counts on every rank.

    Permutations stay within each cache shard. ``shard_sizes`` comes from the roles'
    actual caches after decision projection; it cannot be inferred from the number of
    transported episode fragments. Uniform ingress retains its existing permutation
    and minibatch membership. Uneven shares receive empty microbatches, whose public
    objective forwards have zero contribution rather than duplicating a real sample.
    """
    if not batch:
        raise ValueError("cannot schedule an empty PPO batch")
    if any(type(episode_id) is not str for episode_id in batch):
        raise TypeError("batch must contain only exact string episode IDs")
    if any(not episode_id for episode_id in batch):
        raise ValueError("episode IDs must be nonempty")
    if len(set(batch)) != len(batch):
        raise ValueError("episode IDs must be unique")
    _require_positive_integer(epochs, "epochs")
    _require_positive_integer(num_minibatches, "num_minibatches")
    _require_positive_integer(microbatch_size, "microbatch_size")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    _require_positive_integer(dp_world, "dp_world")
    if isinstance(dp_rank, bool) or not isinstance(dp_rank, int) or not 0 <= dp_rank < dp_world:
        raise ValueError(f"dp_rank {dp_rank!r} is outside model data-parallel world {dp_world}")

    batch_size = len(batch)
    if num_minibatches > batch_size:
        raise ValueError("num_minibatches cannot exceed the number of PPO samples")
    if shard_sizes is None:
        if batch_size % dp_world:
            raise ValueError("uneven PPO cache ownership requires explicit shard_sizes")
        shard_sizes = (batch_size // dp_world,) * dp_world
    if (
        len(shard_sizes) != dp_world
        or any(type(size) is not int or size < 0 for size in shard_sizes)
        or sum(shard_sizes) != batch_size
    ):
        raise ValueError("shard_sizes must exactly partition the global PPO sample order")
    offsets = [sum(shard_sizes[:rank]) for rank in range(dp_world)]
    schedule: list[PPOMinibatch] = []
    for epoch in range(epochs):
        permutations: list[list[int]] = []
        for rank, size in enumerate(shard_sizes):
            if rank_seeded_torch_shuffle:
                generator = torch.Generator().manual_seed(seed + rank + epoch)
                indices = torch.randperm(size, generator=generator).tolist()
            else:
                indices = list(range(size))
                random.Random(_shard_permutation_seed(seed, epoch, rank)).shuffle(indices)
            permutations.append(indices)
        ordered = [
            (rank, offsets[rank] + permutations[rank][position])
            for position in range(max(shard_sizes))
            for rank in range(dp_world)
            if position < shard_sizes[rank]
        ]
        start = 0
        for minibatch_index in range(num_minibatches):
            size = batch_size // num_minibatches + int(minibatch_index < batch_size % num_minibatches)
            selected = ordered[start : start + size]
            start += size
            local = tuple(batch[index] for rank, index in selected if rank == dp_rank)
            maximum = max(sum(rank == candidate for rank, _index in selected) for candidate in range(dp_world))
            chunks = (maximum + microbatch_size - 1) // microbatch_size
            microbatches = tuple(
                local[index * microbatch_size : (index + 1) * microbatch_size] for index in range(chunks)
            )
            schedule.append(PPOMinibatch(epoch, minibatch_index, microbatches))
    return tuple(schedule)


def ppo_training_batch_metrics(batch: Sequence[PPOTrainingEpisode]) -> dict[str, float]:
    """Summarize immutable rollout, reward, and GAE targets for reporting."""
    if not batch:
        raise ValueError("cannot summarize an empty PPO training batch")
    rewards: list[torch.Tensor] = []
    advantages: list[torch.Tensor] = []
    value_advantages: list[torch.Tensor] = []
    returns: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    reference_kl: list[torch.Tensor] = []
    for item in batch:
        episode = item.scored.episode
        mask = torch.tensor(episode.action_mask, dtype=torch.bool)  # [T]
        rewards.append(torch.tensor(item.action_rewards, dtype=torch.float64)[mask])
        advantages.append(torch.tensor(item.advantages, dtype=torch.float64)[mask])
        value_advantages.append(torch.tensor(item.value_advantages, dtype=torch.float64)[mask])
        returns.append(torch.tensor(item.returns, dtype=torch.float64)[mask])
        values.append(torch.tensor(item.scored.critic.values[:-1], dtype=torch.float64)[mask])
        old = torch.tensor(episode.old_logprobs, dtype=torch.float64)  # [T]
        reference = torch.tensor(item.scored.reference.action_logprobs, dtype=torch.float64)  # [T]
        reference_kl.append(sampled_k3_kl(reference, old)[mask])
    joined = {
        "reward": torch.cat(rewards),
        "advantage": torch.cat(advantages),
        "value_advantage": torch.cat(value_advantages),
        "return": torch.cat(returns),
        "value": torch.cat(values),
        "reference_kl": torch.cat(reference_kl),
    }
    if any(values.numel() == 0 or not bool(torch.isfinite(values).all()) for values in joined.values()):
        raise ValueError("PPO training batch metrics received empty or non-finite values")
    metrics = {
        "batch/reward_mean": float(joined["reward"].mean()),
        "batch/advantage_mean": float(joined["advantage"].mean()),
        "batch/advantage_std": float(joined["advantage"].std(unbiased=False)),
        "batch/value_advantage_mean": float(joined["value_advantage"].mean()),
        "batch/return_mean": float(joined["return"].mean()),
        "batch/value_mean": float(joined["value"].mean()),
        "batch/reference_kl_mean": float(joined["reference_kl"].mean()),
        "batch/valid_action_tokens": float(joined["reward"].numel()),
    }
    if any(not math.isfinite(value) for value in metrics.values()):
        raise ValueError("PPO training batch summary contains non-finite metrics")
    return metrics


def prepare_sequence_targets(
    steps: Sequence[PPOTargetStep], *, gamma: float, gae_lambda: float
) -> tuple[PPOStepTargets, ...]:
    """Validate the whole input, compute episode GAE, and restore input ordering.

    Each episode's collected portion must be contiguous in absolute decision indices,
    with an explicit environment or collection boundary at its end. Distinct episodes
    are never connected, including when reset occurred inside a storage fragment.
    """
    if not steps:
        raise ValueError("PPO sequence target preparation requires at least one decision")
    for step in steps:
        if type(step.policy_version) is not int or step.policy_version < 0:
            raise ValueError(f"PPO sample {step.source.sample_id!r} has an invalid policy_version")
    if len({step.policy_version for step in steps}) != 1:
        raise ValueError("PPO sequence target preparation requires one policy_version")
    episodes: dict[tuple[str | None, str], list[PPOTargetStep]] = {}
    sources: set[str] = set()
    lengths: dict[str, int] = {}
    for step in steps:
        source = step.source
        if source.sample_id in sources:
            raise ValueError(f"duplicate PPO sample_id {source.sample_id!r}")
        sources.add(source.sample_id)
        width = len(step.rewards)
        if width == 0 or len(step.mask) != width or len(step.values) != width + 1:
            raise ValueError(f"PPO sample {source.sample_id!r} requires rewards/mask [T] and values [T+1]")
        if any(type(valid) is not bool for valid in step.mask):
            raise ValueError(f"PPO sample {source.sample_id!r} mask must contain booleans")
        valid_count = sum(step.mask)
        if not valid_count or step.mask != (True,) * valid_count + (False,) * (width - valid_count):
            raise ValueError(f"PPO sample {source.sample_id!r} valid positions must form a nonempty prefix")
        for name in ("terminated", "truncated", "window_end"):
            if type(getattr(step, name)) is not bool:
                raise ValueError(f"PPO sample {source.sample_id!r} {name} must be a boolean")
        if step.terminated and step.truncated:
            raise ValueError(f"PPO sample {source.sample_id!r} cannot be both terminated and truncated")
        if not bool(torch.isfinite(torch.tensor((*step.rewards, *step.values), dtype=torch.float64)).all()):
            raise ValueError(f"PPO sample {source.sample_id!r} has nonfinite rewards or values")
        lengths[source.sample_id] = valid_count
        episodes.setdefault((source.session, source.episode_id), []).append(step)

    ordered_episodes = [sorted(episode, key=lambda step: step.source.step_idx) for episode in episodes.values()]
    for episode in ordered_episodes:
        for previous, following in zip(episode, episode[1:]):
            if following.source.step_idx != previous.source.step_idx + 1:
                raise ValueError(
                    f"PPO episode {previous.source.episode_id!r} has duplicate or missing decision indices"
                )
            if previous.terminated or previous.truncated or previous.window_end:
                raise ValueError(
                    f"PPO sample {previous.source.sample_id!r} continues after its episode/window boundary"
                )
        last = episode[-1]
        if not (last.terminated or last.truncated or last.window_end):
            raise ValueError(f"PPO sample {last.source.sample_id!r} is missing a final collection boundary")

    width = max(sum(lengths[step.source.sample_id] for step in episode) for episode in ordered_episodes)
    rewards = torch.zeros((len(ordered_episodes), width), dtype=torch.float64)  # [E,T]
    values = torch.zeros((len(ordered_episodes), width + 1), dtype=torch.float64)  # [E,T+1]
    mask = torch.zeros_like(rewards, dtype=torch.bool)  # [E,T]
    terminated = torch.zeros(len(ordered_episodes), dtype=torch.bool)  # [E]
    truncated = torch.zeros_like(terminated)  # [E]
    offsets: dict[str, tuple[int, int, int]] = {}
    for row, episode in enumerate(ordered_episodes):
        offset = 0
        for step in episode:
            count = lengths[step.source.sample_id]
            end = offset + count
            rewards[row, offset:end] = torch.tensor(step.rewards[:count], dtype=torch.float64)
            values[row, offset:end] = torch.tensor(step.values[:count], dtype=torch.float64)
            mask[row, offset:end] = True
            offsets[step.source.sample_id] = (row, offset, end)
            offset = end
        last = episode[-1]
        values[row, offset] = last.values[lengths[last.source.sample_id]]
        terminated[row] = last.terminated
        # Both nonterminal boundary kinds bootstrap, but retain their distinct source facts.
        truncated[row] = last.truncated or last.window_end and not last.terminated
    advantages, returns = compute_gae(
        rewards, values, mask, terminated, truncated, gamma=gamma, gae_lambda=gae_lambda
    )  # [E,T], [E,T]
    result: list[PPOStepTargets] = []
    for step in steps:
        row, start, end = offsets[step.source.sample_id]
        padding = (0.0,) * (len(step.mask) - lengths[step.source.sample_id])
        result.append(
            PPOStepTargets(
                source=step.source,
                advantages=tuple(advantages[row, start:end].tolist()) + padding,
                returns=tuple(returns[row, start:end].tolist()) + padding,
            )
        )
    return tuple(result)


__all__ = [
    "PPOMinibatch",
    "PPOUpdatePlan",
    "make_ppo_update_plan",
    "ppo_minibatches",
    "ppo_row_batch_metrics",
    "ppo_row_minibatches",
    "ppo_training_batch_metrics",
    "prepare_ppo_row_targets",
    "prepare_ppo_training_batch",
    "prepare_sequence_targets",
    "requires_reference",
]

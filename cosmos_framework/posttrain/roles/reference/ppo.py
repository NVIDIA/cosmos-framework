# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Frozen evaluation-only reference role for synchronous PPO."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from cosmos_framework.parallelism.vlm_context_parallel import gather_rows
from cosmos_framework.posttrain.algorithm.ppo.row_objective import score_row_logprobs
from cosmos_framework.posttrain.algorithm.ppo.rows import RowReferenceScore, attach_row_overlays
from cosmos_framework.posttrain.algorithm.ppo.views import (
    PPOEpisode,
    ReferenceScore,
    attach_reference_score,
    processor_inputs_for_role,
    trajectory_to_episode,
)
from cosmos_framework.posttrain.model.context_parallel import (
    context_parallel_group,
    refuse_context_parallel_rows,
    shard_episode_inputs,
)
from cosmos_framework.posttrain.model.ppo import (
    episode_model_inputs,
    prepare_deterministic_ppo_forward,
)
from cosmos_framework.posttrain.model.value import (
    extract_causal_logits,
    forward_causal_model,
    model_device,
    response_action_logits,
    response_logits_to_keep,
    sampled_action_logprobs,
)
from cosmos_framework.posttrain.roles.trainer.ppo_runtime import model_dp_coordinate
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.utils.dist import run_rank_converged
from cosmos_framework.posttrain.workers.train_order import lpt_rank_share


class PPOReferenceRole:
    """Own a frozen reference model and return aligned fixed policy targets."""

    optimizer: None

    def __init__(
        self,
        model: Any,
        *,
        top_k: int = 128,
        temperature: float = 1.0,
        recorded_rows: bool = False,
        parallel_dims: Any = None,
    ) -> None:
        refuse_context_parallel_rows(recorded_rows, parallel_dims)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
        if not 0.01 <= float(temperature) < float("inf"):
            raise ValueError(f"temperature must be finite and >= 0.01 to match vLLM, got {temperature}")
        self.model = model
        self.top_k = top_k
        self.temperature = float(temperature)
        self.optimizer = None
        # Recorded rows (``algorithm/ppo/rows.py``) arrive whole on every rank; each scores its
        # ``lpt_rank_share`` share, so the role needs its live model-DP coordinate.
        self._recorded_rows = bool(recorded_rows)
        self._parallel_dims = parallel_dims
        net = getattr(model, "net", model)
        net.requires_grad_(False)
        net.eval()

    def score(
        self,
        trajectories: list[Trajectory],
    ) -> tuple[Trajectory, ...]:
        """Score rollout trajectories and return reference overlays."""
        if self._recorded_rows:
            return self._score_rows(trajectories)
        if not trajectories:
            raise ValueError("reference score received an empty episode batch")
        if any(not isinstance(item, Trajectory) for item in trajectories):
            raise TypeError("reference score accepts only Trajectory values")
        rollout_trajectories = tuple(trajectories)
        episodes = tuple(trajectory_to_episode(item) for item in rollout_trajectories)
        inputs_by_episode = {item.id: processor_inputs_for_role(item, "reference") for item in rollout_trajectories}
        prepare_deterministic_ppo_forward(self.model)
        device = model_device(self.model)
        group = context_parallel_group(self.model)
        prepared_inputs = run_rank_converged(
            lambda: tuple(
                episode_model_inputs(episode, device, inputs_by_episode, model=self.model) for episode in episodes
            ),
            "reference input preparation",
        )
        results: list[ReferenceScore] = []
        with torch.inference_mode():
            for episode_index, (episode, inputs) in enumerate(zip(episodes, prepared_inputs, strict=True)):
                if group is not None:
                    results.append(self._score_episode_shard(episode, inputs, group, device, episode_index))
                    continue
                output = forward_causal_model(
                    self.model,
                    inputs,
                    logits_to_keep=response_logits_to_keep(len(episode.action_token_ids)),
                )
                results.append(
                    run_rank_converged(
                        lambda episode=episode, output=output: self._score_episode(
                            episode,
                            extract_causal_logits(output),
                            device,
                        ),
                        f"reference scoring episode {episode_index}",
                    )
                )
        return tuple(
            attach_reference_score(trajectory, result)
            for trajectory, result in zip(rollout_trajectories, results, strict=True)
        )

    def _score_rows(self, trajectories: list[Trajectory]) -> tuple[Trajectory, ...]:
        """Reference logprobs of this rank's ``lpt_rank_share`` share of a whole row set.

        Every rank runs the same number of forwards (a short rank runs zero-weight probes); the shares of
        all ranks partition the set.
        """
        if not trajectories:
            raise ValueError("reference score received an empty row batch")
        dp_rank, dp_world = model_dp_coordinate(self._parallel_dims)
        own, width = lpt_rank_share(trajectories, dp_rank=dp_rank, dp_world=dp_world)
        prepare_deterministic_ppo_forward(self.model)
        scored: list[Trajectory] = []
        for index in range(width):
            trajectory = own[index] if index < len(own) else None
            logprobs = score_row_logprobs(self.model, trajectory, self.temperature)
            if trajectory is not None:
                scored.append(attach_row_overlays(trajectory, reference=RowReferenceScore(logprobs)))
        return tuple(scored)

    def _score_episode(
        self,
        episode: PPOEpisode,
        logits: torch.Tensor,  # [1,P+T,V] or [1,T+1,V]
        device: torch.device,
    ) -> ReferenceScore:
        """Postprocess one completed rank-local model forward under convergence."""
        action_logits = response_action_logits(
            logits,
            len(episode.prompt_token_ids),
            len(episode.action_token_ids),
        )  # [1,T,V]
        rows = self._token_rows(episode, action_logits[0], range(len(episode.action_token_ids)), device)
        return self._reference_score(episode, rows)

    def _score_episode_shard(
        self,
        episode: PPOEpisode,
        inputs: dict[str, Any],
        group: Any,
        device: torch.device,
        episode_index: int,
    ) -> ReferenceScore:
        """Score one episode from this context-parallel rank's slice and gather the whole response."""
        local_inputs, shard = run_rank_converged(
            lambda: shard_episode_inputs(inputs, group),
            f"reference input sharding episode {episode_index}",
        )
        positions, offsets = shard.owned(len(episode.prompt_token_ids) - 1, len(episode.action_token_ids))
        local_inputs["logits_to_keep"] = torch.tensor(positions, dtype=torch.long, device=device)  # [M]
        output = forward_causal_model(self.model, local_inputs)
        rows = run_rank_converged(
            lambda: self._token_rows(episode, extract_causal_logits(output)[0], offsets, device),
            f"reference scoring episode {episode_index}",
        )
        return self._reference_score(episode, gather_rows(rows, offsets, len(episode.action_token_ids), group))

    def _token_rows(
        self,
        episode: PPOEpisode,
        action_logits: torch.Tensor,  # [M,V]
        offsets: Sequence[int],
        device: torch.device,
    ) -> list[tuple[float, tuple[int, ...], tuple[float, ...], float]]:
        """Score the response offsets whose logits are given: log-prob, support, support mass, residual."""
        if action_logits.shape[0] != len(offsets):
            raise ValueError(f"reference scored {action_logits.shape[0]} logit rows for {len(offsets)} offsets")
        action_ids = torch.tensor(  # [M]
            [episode.action_token_ids[offset] for offset in offsets], dtype=torch.long, device=device
        )
        action_logprobs = sampled_action_logprobs(
            action_logits,
            action_ids,
            temperature=self.temperature,
        )  # [M]
        support_size = min(self.top_k, action_logits.shape[-1])
        support_ids = torch.topk(action_logits, k=support_size, dim=-1, sorted=True).indices  # [M,K]
        if not bool(torch.isfinite(action_logprobs).all().item()):
            raise ValueError(f"reference produced non-finite action logprobs for {episode.episode_id!r}")
        rows: list[tuple[float, tuple[int, ...], tuple[float, ...], float]] = []
        reference_ids = support_ids.cpu().tolist()
        logprob_values = action_logprobs.cpu().tolist()
        behavior_ids = episode.behavior_topk_token_ids or ((),) * len(episode.action_token_ids)
        for token_index, (offset, reference_row) in enumerate(zip(offsets, reference_ids, strict=True)):
            union_ids = tuple(dict.fromkeys((*behavior_ids[offset], *reference_row)))
            if any(token_id >= action_logits.shape[-1] for token_id in union_ids):
                raise ValueError(f"behavior top-k token ID exceeds the reference vocabulary for {episode.episode_id!r}")
            row_logits = action_logits[token_index].detach().to(dtype=torch.float64)  # [V]
            row_logits = row_logits / self.temperature  # [V]
            log_normalizer = torch.logsumexp(row_logits, dim=0)  # []
            if not bool(torch.isfinite(log_normalizer).item()):
                raise ValueError(f"reference produced non-finite probabilities for {episode.episode_id!r}")
            union_tensor = torch.tensor(union_ids, dtype=torch.long, device=device)  # [K_union]
            union_log_probabilities = row_logits.gather(0, union_tensor) - log_normalizer  # [K_union]
            union_probabilities = union_log_probabilities.exp()  # [K_union]
            excluded_logits = row_logits.clone()  # [V]
            excluded_logits[union_tensor] = -torch.inf  # [V]
            residual_log_probability = torch.logsumexp(excluded_logits, dim=0) - log_normalizer  # []
            residual = residual_log_probability.exp()  # []
            rows.append(
                (
                    float(logprob_values[token_index]),
                    union_ids,
                    tuple(float(value) for value in union_probabilities.cpu().tolist()),
                    float(residual.cpu()),
                )
            )
        return rows

    @staticmethod
    def _reference_score(
        episode: PPOEpisode,
        rows: Sequence[tuple[float, tuple[int, ...], tuple[float, ...], float]],
    ) -> ReferenceScore:
        """Assemble the reference overlay from one scored row per response token."""
        return ReferenceScore(
            episode_id=episode.episode_id,
            policy_version=episode.policy_version,
            rendered_prompt=episode.rendered_prompt,
            prompt_token_ids=episode.prompt_token_ids,
            action_token_ids=episode.action_token_ids,
            action_mask=episode.action_mask,
            media=episode.media,
            action_logprobs=tuple(row[0] for row in rows),
            support_token_ids=tuple(row[1] for row in rows),
            support_probabilities=tuple(row[2] for row in rows),
            residual_probabilities=tuple(row[3] for row in rows),
        )


__all__ = ["PPOReferenceRole"]

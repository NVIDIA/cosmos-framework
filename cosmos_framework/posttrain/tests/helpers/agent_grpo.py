# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Small recorded-agent GRPO fixtures with real segment and policy-forward contracts."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from cosmos_framework.posttrain.algorithm.annotators.advantage import group_relative
from cosmos_framework.posttrain.data.packer.agent_episode import (
    SamplingContract,
    episode_trajectory,
    read_episode,
    segment_rows,
)
from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import (
    TRAIN_SAMPLING,
    SegmentPlan,
    record_policy_logprobs,
    write_episode,
)

VOCAB = 101


class ToyPolicy(torch.nn.Module):
    """A next-token model with the VLM policy capability: logits only at ``logits_to_keep``."""

    embed: torch.nn.Embedding
    head: torch.nn.Linear
    calls: list[tuple[int, ...]]

    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.embed = torch.nn.Embedding(VOCAB, 8)
        self.head = torch.nn.Linear(8, VOCAB)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)  # [*parameter]
        self.calls: list[tuple[int, ...]] = []

    def full_logits(self, ids: torch.Tensor) -> torch.Tensor:  # [L] -> [L,V]
        hidden = (
            torch.cumsum(self.embed(ids), dim=0) / torch.arange(1, len(ids) + 1, device=ids.device)[:, None]
        )  # [L,H]
        return self.head(hidden)  # [L,V]

    def batch_logits(self, batch: dict) -> torch.Tensor:
        """Evaluate each logical document independently, retaining global predictor offsets."""
        ids = batch["input_ids"][0]  # [T]
        lengths = batch.get("sequence_lengths")
        if lengths is None:
            return self.full_logits(ids)
        return torch.cat([self.full_logits(part) for part in ids.split(lengths)])  # [T,V]

    def prepare_policy_batch(self, batch: dict) -> dict:
        device = next(self.parameters()).device
        return {
            key: value.to(device) if isinstance(value, torch.Tensor) else value  # [*input]
            for key, value in batch.items()
            if key != "attention_mask"
        }

    def forward_policy_batch(self, batch: dict) -> SimpleNamespace:
        self.calls.append(tuple(batch["input_ids"].shape))
        logits = self.batch_logits(batch)[batch["logits_to_keep"]]  # [K,V]
        return SimpleNamespace(logits=logits[None])


class ContextParallelToyPolicy(ToyPolicy):
    """``ToyPolicy`` as a ``SelectedTokenLogprobPolicy`` and ``ContextParallelRowPolicy`` on ``group``: each rank scores
    the kept positions of its contiguous slice (the row padded to a multiple of the group's size) and ``gather_owned``
    returns the whole row's. The toy model computes from the whole row on every rank, which a real CP rank cannot; what
    this double carries is the contract the objective relies on: whole-row values everywhere, own-slice gradients."""

    def __init__(self, group: Any) -> None:
        super().__init__()
        self.group = group

    def context_parallel_size(self) -> int:
        import torch.distributed as dist

        return 1 if self.group is None else dist.get_world_size(self.group)

    def validate_token_logprobs(self, batch: dict, targets: torch.Tensor) -> None:
        if tuple(targets.shape) != (1, batch["logits_to_keep"].numel()):
            raise ValueError(f"targets {tuple(targets.shape)} do not match the kept positions")

    def forward_token_logprobs(
        self, batch: dict, targets: torch.Tensor, temperature: float = 1.0
    ) -> torch.Tensor:  # targets [1,K] -> [1,K]
        import torch.distributed as dist

        from cosmos_framework.posttrain.model.context_parallel import gather_owned

        ids, kept = batch["input_ids"][0], batch["logits_to_keep"]  # [L], [K]
        self.calls.append(tuple(batch["input_ids"].shape))
        logits = self.batch_logits(batch)[kept] / temperature  # [K,V]
        values = logits.log_softmax(-1).gather(1, targets[0][:, None]).squeeze(1)  # [K]
        if self.group is None:
            return values[None]
        size, rank = dist.get_world_size(self.group), dist.get_rank(self.group)
        width = -(-len(ids) // size)
        index = ((kept >= rank * width) & (kept < (rank + 1) * width)).nonzero().squeeze(-1)  # [M]
        return gather_owned(values[index], index, kept.numel(), self.group)[None]


def segment_plans(split: bool, shift: int = 0) -> list[SegmentPlan]:
    """One episode's 7 sampled tokens, recorded as one segment or as two (a history rewrite); ``shift`` moves every
    token id, so episodes of a group can differ."""

    def ids(*tokens: int) -> list[int]:
        return [token + shift for token in tokens]

    if not split:
        return [SegmentPlan([(ids(3, 4, 5), ids(10, 11, 12)), (ids(6), ids(13, 14, 15, 16))])]
    return [
        SegmentPlan([(ids(3, 4, 5), ids(10, 11, 12))]),
        SegmentPlan([(ids(3, 4, 5, 10, 11, 12, 6), ids(13, 14, 15, 16))]),
    ]


def recorded_rows(
    tmp_path: Path,
    layout: dict[str, list[tuple[bool, float]]],
    *,
    temperature: float = 1.0,
    behavior: ToyPolicy | None = None,
    distinct: bool = False,
    routing: tuple[int, int] | None = None,
) -> list:
    """Admitted rows of ``layout`` (task -> (split, reward) per episode), sampled at ``temperature``; ``behavior``
    re-records their logprobs as that policy's own (``agent_episode_trace.record_policy_logprobs``). Without ``distinct`` every episode
    samples the same tokens, so a group's opposite advantages cancel in the gradient; with it each has its own.
    ``routing`` (blocks, top_k): the episodes record routed experts and are admitted for routing replay."""
    episodes = []
    for number, (task, members) in enumerate(layout.items()):
        for index, (split, reward) in enumerate(members):
            shift = 20 * (2 * number + index) if distinct else 0
            directory = write_episode(
                tmp_path / f"{task}-{index}",
                segment_plans(split, shift),
                session_id=f"{task}{index}",
                sampling={**TRAIN_SAMPLING, "temperature": temperature},
                routing=routing,
            )
            if behavior is not None:
                record_policy_logprobs(directory, behavior.full_logits, temperature)
            contract = SamplingContract(temperature=temperature)
            episode = read_episode(
                directory, weight_version=3, sampling=contract, max_tokens=64, routing=routing is not None
            )
            episodes.append(episode_trajectory(episode, reward=reward, group_id=task, episode_id=f"{task}-{index}"))
    group_relative(group_size=2)(episodes)
    return segment_rows(episodes)

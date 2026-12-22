# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Recorded PPO rows of written agent episodes, and toy actor and critic models (test fixture).

Both models carry the policy capability the row forwards use (``prepare_policy_batch`` /
``forward_policy_batch``); the critic base names a decoder whose final norm produces its last hidden state,
as Hugging Face decoders do, so ``DenseValueModel`` reads its values there.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import torch

from cosmos_framework.posttrain.data.packer.agent_episode import SamplingContract
from cosmos_framework.posttrain.roles.env.agent_episodes import AttemptRecord
from cosmos_framework.posttrain.roles.env.agent_ppo_episodes import AgentPPOEpisodeRole
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import SegmentPlan, write_episode

VOCAB = 101
HIDDEN = 8


def _seeded(module: torch.nn.Module, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)


def _causal_mean(embedded: torch.Tensor) -> torch.Tensor:  # [B,L,H] -> [B,L,H]
    return torch.cumsum(embedded, dim=1) / torch.arange(1, embedded.shape[1] + 1)[None, :, None]


class ToyPolicy(torch.nn.Module):
    """A next-token model with the policy capability: logits only at ``logits_to_keep``."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(VOCAB, HIDDEN)
        self.head = torch.nn.Linear(HIDDEN, VOCAB)
        _seeded(self, seed)
        self.calls: list[tuple[int, ...]] = []

    def full_logits(self, ids: torch.Tensor) -> torch.Tensor:  # [L] -> [L,V]
        return self.head(_causal_mean(self.embed(ids)[None])[0])

    def prepare_policy_batch(self, batch: dict) -> dict:
        return {key: value for key, value in batch.items() if key != "attention_mask"}

    def forward_policy_batch(self, batch: dict) -> SimpleNamespace:
        self.calls.append(tuple(batch["input_ids"].shape))
        logits = self.full_logits(batch["input_ids"][0])[batch["logits_to_keep"]]  # [K,V]
        return SimpleNamespace(logits=logits[None])


class _Decoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(VOCAB, HIDDEN)
        self.norm = torch.nn.LayerNorm(HIDDEN)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:  # [B,L] -> [B,L,H]
        return self.norm(_causal_mean(self.embed(input_ids)))


class ToyCriticBase(torch.nn.Module):
    """A causal LM whose decoder's final norm output is its last hidden state."""

    def __init__(self, seed: int = 1) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=HIDDEN)
        self.model = _Decoder()
        self.head = torch.nn.Linear(HIDDEN, VOCAB)
        _seeded(self, seed)
        self.calls: list[tuple[int, ...]] = []

    def get_decoder(self) -> torch.nn.Module:
        return self.model

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.model.embed

    def get_output_embeddings(self) -> torch.nn.Module:
        return self.head

    def forward(
        self,
        input_ids: torch.Tensor,  # [B,L]
        attention_mask: torch.Tensor | None = None,
        logits_to_keep: int = 0,
        return_dict: bool = True,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del attention_mask, return_dict, use_cache
        self.calls.append(tuple(input_ids.shape))
        hidden = self.model(input_ids)  # [B,L,H]
        return SimpleNamespace(logits=self.head(hidden[:, -logits_to_keep:]))

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:  # [L] -> [L,H]
        return self.model(ids[None])[0]

    def prepare_policy_batch(self, batch: dict) -> dict:
        return dict(batch)

    def forward_policy_batch(self, batch: dict) -> SimpleNamespace:
        return self(**batch)


def chain_plans(split: bool) -> list[SegmentPlan]:
    """One episode's chain of two responses (3 and 4 sampled tokens), recorded as one segment or as two."""
    if not split:
        return [SegmentPlan([([3, 4, 5], [10, 11, 12]), ([6], [13, 14, 15, 16])])]
    return [SegmentPlan([([3, 4, 5], [10, 11, 12])]), SegmentPlan([([3, 4, 5, 10, 11, 12, 6], [13, 14, 15, 16])])]


def write_tasks(
    root: Path, layout: Mapping[str, Sequence[tuple[Sequence[SegmentPlan], float]]], **episode: object
) -> list[AttemptRecord]:
    """Write each task's scored episodes under weight version 0; returns them as published attempts."""
    attempts = []
    for task, members in layout.items():
        for index, (plans, reward) in enumerate(members):
            directory = write_episode(
                root / f"{task}-{index}", plans, weight_version=0, session_id=f"{task}{index}", **episode
            )
            attempts.append(AttemptRecord(f"{task}-{index}", task, "completed", reward, str(directory)))
    return attempts


def rows_of(attempts: Sequence[AttemptRecord], temperature: float = 1.0) -> list[Trajectory]:
    """The PPO rows of written attempts, admitted under weight version 0 by the production Env cell for a run
    sampling at ``temperature``."""
    samples = {sum(other.group_id == attempt.group_id for other in attempts) for attempt in attempts}
    if len(samples) != 1:
        raise ValueError("every task needs the same number of samples")
    role = AgentPPOEpisodeRole(SamplingContract(temperature=temperature), 512, samples.pop())
    refused = [verdict for verdict in role.admit(list(attempts), 0) if not verdict.admitted]
    if refused:
        raise ValueError(f"fixture episode {refused[0].episode_id} was refused: {refused[0].reason}")
    return role.rows(list(attempts))


def admitted_rows(
    root: Path, layout: Mapping[str, Sequence[tuple[Sequence[SegmentPlan], float]]], **episode: object
) -> list[Trajectory]:
    """Write each task's episodes, admit them under weight version 0 and return their PPO rows."""
    return rows_of(write_tasks(root, layout, **episode))

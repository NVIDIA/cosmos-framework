# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Two-rank probe of MOPD's recorded-row reduction when a rank has no row for a forward (test fixture).

Each rank builds the same toy policy, sharded with FSDP2 over the live process group, the recorded MOPD objective
and a production trainer (posttrain or framework) with plain SGD, so one window's parameter change is ``-lr`` times
its gradient. Each rank trains one window over its ``select_chunk(train_order="lpt")`` chunks of rows written in the
proxy's trace layout, as the policy group's ingress hands them; ``reference`` recomputes the window's loss and
gradient in one process in float64.
"""

from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import Any

import torch

from cosmos_framework.posttrain.algorithm.mopd.recorded import make_recorded_mopd_objective, mopd_row
from cosmos_framework.posttrain.config.mopd import ResolvedObjective
from cosmos_framework.posttrain.data.packer.agent_episode import load_segment
from cosmos_framework.posttrain.schema import TeacherSignal, Trajectory

VOCAB = 48
HIDDEN = 16
LR = 1.0
OBJECTIVES = {
    "sampled_token_pg": ResolvedObjective("sampled_token_pg", student_logprob_source="trainer", advantage_clip=5.0),
    "corrected_topk": ResolvedObjective("corrected_topk", top_k=6),
}


class ToyNet(torch.nn.Module):
    """A next-token model: logits at ``logits_to_keep`` from a causal running mean of embeddings."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.embed = torch.nn.Embedding(VOCAB, HIDDEN)
        self.block = torch.nn.Linear(HIDDEN, HIDDEN)
        self.head = torch.nn.Linear(HIDDEN, VOCAB)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)

    def forward(
        self, input_ids: torch.Tensor, logits_to_keep: torch.Tensor, sequence_lengths: list[int] | None = None
    ) -> torch.Tensor:  # [1,L], [K] -> [1,K,V]
        hidden = self.embed(input_ids)  # [1,L,H]
        # The causal running mean resets at each document boundary of a physical row.
        means = []
        for segment in hidden.split(sequence_lengths or [input_ids.shape[1]], dim=1):
            steps = torch.arange(1, segment.shape[1] + 1, device=hidden.device, dtype=hidden.dtype)  # [L_i]
            means.append(segment.cumsum(dim=1) / steps[None, :, None])
        hidden = torch.tanh(self.block(torch.cat(means, dim=1)))  # [1,L,H]
        return self.head(hidden[:, logits_to_keep])  # [1,K,V]


class ToyPolicy(torch.nn.Module):
    """The policy capability over ``net``: the recorded row's ids and kept positions, on the net's device."""

    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def prepare_policy_batch(self, batch: dict) -> dict:
        return {key: value for key, value in batch.items() if key != "attention_mask"}

    def forward_policy_batch(self, batch: dict) -> SimpleNamespace:
        device = next(self.net.parameters()).device
        return SimpleNamespace(
            logits=self.net(
                batch["input_ids"].to(device), batch["logits_to_keep"].to(device), batch.get("sequence_lengths")
            )
        )


def sign(rows: list[Trajectory], objective: str) -> None:
    """Attach a teacher signal to every row from a fixed toy teacher (its own seed) at the row's actions."""
    teacher = ToyNet(seed=7).double()
    for row in rows:
        record = mopd_row(row)
        ids = load_segment(record.recording).token_ids
        positions = torch.tensor(record.positions)  # [N]
        with torch.no_grad():
            logp = torch.log_softmax(teacher(ids[None], positions - 1)[0], dim=-1)  # [N,V]
        if objective == "sampled_token_pg":
            signal = TeacherSignal(sampled_logprobs=logp.gather(-1, ids[positions, None])[:, 0].float())  # [N]
        else:
            top_k = OBJECTIVES[objective].top_k
            assert top_k is not None
            top = logp.topk(top_k, dim=-1)
            signal = TeacherSignal(topk_ids=top.indices, topk_logprobs=top.values.float())  # [N,K]
        row.transitions[0].targets = signal


def reference(rows: list[Trajectory], objective: str) -> tuple[float, dict[str, torch.Tensor]]:
    """The window's loss, (1/E) Σ_episodes Σ_rows Σ_t ℓ_t / M_i, and its gradient, in one float64 process."""
    net = ToyNet(seed=0).double()
    episodes: dict[str, torch.Tensor] = {}
    for row in rows:
        record = mopd_row(row)
        ids = load_segment(record.recording).token_ids
        positions = torch.tensor(record.positions)  # [N]
        student = torch.log_softmax(net(ids[None], positions - 1)[0], dim=-1)  # [N,V]
        signal = row.transitions[0].targets
        if objective == "sampled_token_pg":
            current = student.gather(-1, ids[positions, None])[:, 0]  # [N]
            advantage = (signal.sampled_logprobs.double() - current.detach()).clamp(-5.0, 5.0)  # [N]
            token_loss = -advantage * current
        else:
            support = signal.topk_ids  # [N,K]
            p, log_p = student.exp().gather(-1, support), student.gather(-1, support)  # [N,K]
            log_q = signal.topk_logprobs.double()  # [N,K]
            token_loss = (p * (log_p - log_q) - p + log_q.exp()).sum(dim=-1)  # [N]
        share = token_loss.sum() / record.episode_tokens
        episodes[record.episode_id] = episodes.get(record.episode_id, 0.0) + share
    total = sum(episodes.values())
    assert isinstance(total, torch.Tensor)
    loss = total / len(episodes)
    loss.backward()
    gradients = {}
    for name, parameter in net.named_parameters():
        assert parameter.grad is not None, name
        gradients[name] = parameter.grad.detach().clone()
    return float(loss.detach()), gradients


class RankProbe:
    """One policy rank: the production trainer over its token-balanced chunks of a window's rows."""

    def __init__(self, trainer: Any, net: torch.nn.Module) -> None:
        self._trainer, self._net = trainer, net

    def window(self, rows: list[Trajectory]) -> dict[str, Any]:
        """One optimizer window as ``agent_grpo.train_window`` drives it, each forward's rows chosen here by the
        policy group's ingress selection (``select_chunk(train_order="lpt")``); returns this rank's record."""
        from torch.distributed.tensor import DTensor

        from cosmos_framework.posttrain.utils.report import merge_training_metric_window
        from cosmos_framework.posttrain.workers.dispatch import select_chunk
        from cosmos_framework.posttrain.workers.train_order import balanced_micro_count

        rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
        count = balanced_micro_count(rows, world)
        self._trainer.set_accumulation_window(count)
        chunks = [
            select_chunk(
                rows, mini=0, micro=j, n_mini=1, n_micro=count, dp_rank=rank, dp_world=world, train_order="lpt"
            )
            for j in range(count)
        ]
        reports = [self._trainer.train(chunk) for chunk in chunks]
        merged = merge_training_metric_window(
            reports,
            max_keys=frozenset(self._trainer.training_metric_max_keys()),
            weighted_mean_by=self._trainer.training_metric_weight_map(),
        )
        params = {}
        for name, parameter in self._net.named_parameters():
            full = parameter.full_tensor() if isinstance(parameter, DTensor) else parameter
            params[name] = full.detach().double().cpu()
        return {
            "rank": rank,
            "rows": [len(chunk) for chunk in chunks],
            "keys": [sorted(report) for report in reports],
            "outcome": reports[-1].get("optim/update_outcome"),
            "metrics": {key: value for key, value in merged.items() if isinstance(value, (int, float, str))},
            "params": params,
        }


def _setup(backend: str, objective: str) -> dict[str, Any]:
    from torch.distributed.fsdp import fully_shard

    from cosmos_framework.posttrain.roles.trainer.factory import causal_trainer_type

    net = ToyNet(seed=0).cuda()
    fully_shard(net)
    policy = ToyPolicy(net)
    trainer = causal_trainer_type(backend)(
        policy, make_recorded_mopd_objective(OBJECTIVES[objective]), torch.optim.SGD(net.parameters(), lr=LR)
    )
    return {"policy": RankProbe(trainer, net)}


def make_grid(hosts: list[Any], backend: str, objective: str) -> Any:
    """Bind two Ray actors into one NCCL group and build the trainer on each (the Harbor MOPD policy's ranks)."""
    import ray

    from cosmos_framework.posttrain.workers.grid import GridBackend
    from cosmos_framework.posttrain.workers.worker_group import WorkerGroup

    master_addr, master_port = ray.get(hosts[0].rendezvous_endpoint.remote())
    ray.get(
        [
            host.init_distributed.remote(master_addr, master_port, rank, len(hosts), "nccl")
            for rank, host in enumerate(hosts)
        ]
    )
    grid = {(0, rank): (f"mopd_policy_r0_k{rank}", host) for rank, host in enumerate(hosts)}
    setup = functools.partial(_setup, backend, objective)
    # FSDP2 shards over the live group itself; ranks=1 keeps run_setup from injecting a mesh.
    ray.get([host.run_setup.remote(setup, False, 0, (), store_id, 1, 1) for store_id, host in grid.values()])
    group = WorkerGroup("policy", role="trainer", replicas=1, ranks=len(hosts))
    group._bind_backend(GridBackend(grid, shape=(1, len(hosts))))
    return group

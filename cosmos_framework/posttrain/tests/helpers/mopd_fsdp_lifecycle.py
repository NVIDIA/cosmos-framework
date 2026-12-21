# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Two-rank lifecycle probe for MOPD's frozen FSDP teachers on shared cards (no checkpoint download).

Each rank holds a trained toy student (parameters and AdamW state on its card) and two teachers sharded
with FSDP2 over the live process group, both parked on the host. A turn moves one teacher on, scores,
and moves it off, so its card memory is released before the other teacher's turn.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any, NoReturn

import torch
from torch.distributed.tensor import DTensor

from cosmos_framework.posttrain.algorithm.mopd.routing import TeacherRouter
from cosmos_framework.posttrain.roles.teacher.base import TeacherScoreResult
from cosmos_framework.posttrain.roles.teacher.fsdp import FSDPTeacher
from cosmos_framework.posttrain.roles.teacher.pool import RoutedTeacher
from cosmos_framework.posttrain.schema import ObsBundle, Status, Trajectory, Transition

VOCAB = 64
_ROUTER = TeacherRouter(mode="metadata", key="domain", mapping=(("a", "a"), ("b", "b")))


class TokenPacker:
    """A token-id packer: the prompt is already ids; the mask selects the completion's predictions."""

    def get_policy_input(self, obs: Any, completion: list[int], *, n_ignore_prefix_tokens: int, prompt_ids: Any) -> Any:
        prompt = list(obs.representations["prompt_ids"])
        return SimpleNamespace(
            input_ids=prompt + list(completion),
            logprob_masks=[0] * (len(prompt) - 1) + [1] * len(completion) + [0],
        )

    def policy_compute_max_len(self, items: list[Any]) -> int:
        return max(len(item.input_ids) for item in items)

    def policy_collate_fn(self, items: list[Any], max_len: int) -> dict[str, torch.Tensor]:
        ids = torch.zeros((len(items), max_len), dtype=torch.long)  # [B,L]
        masks = torch.zeros((len(items), max_len), dtype=torch.bool)  # [B,L]
        for row, item in enumerate(items):
            ids[row, : len(item.input_ids)] = torch.tensor(item.input_ids)
            masks[row, : len(item.logprob_masks)] = torch.tensor(item.logprob_masks, dtype=torch.bool)
        return {"input_ids": ids, "logprob_masks": masks}


class ToyLM(torch.nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.embed = torch.nn.Embedding(VOCAB, 32)
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(32, 32) for _ in range(2)])
        self.head = torch.nn.Linear(32, VOCAB)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:  # [B,L] -> [B,L,V]
        hidden = self.embed(input_ids)
        for block in self.blocks:
            hidden = torch.tanh(block(hidden))
        return self.head(hidden)


def rows(domains: list[str]) -> list[Trajectory]:
    """One trajectory per domain entry, with completions of different lengths (some lanes run probes)."""
    out = []
    for index, domain in enumerate(domains):
        transition = Transition(
            obs=ObsBundle(representations={"prompt_ids": [1, 2, 3 + index], "dataset_row": {"domain": domain}}),
            action=torch.arange(4, 4 + 1 + index % 4),
            done=True,
        )
        out.append(Trajectory(transitions=[transition], id=f"t{index}", group_id=f"g{index}", status=Status.COMPLETED))
    return out


def _digest(tensors: list[torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
        digest.update(local.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


class TeacherLifecycleProbe:
    """Build a toy student and two FSDP teachers on this rank, then run turns on request."""

    def __init__(self) -> None:
        import torch.distributed as dist
        from torch.distributed.fsdp import fully_shard

        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.student = ToyLM(seed=0).to(self.device)
        self.optimizer = torch.optim.AdamW(self.student.parameters(), lr=1e-3)
        self.student(torch.ones((1, 4), dtype=torch.long, device=self.device)).sum().backward()
        self.optimizer.step()  # optimizer state now lives on the card
        self.teachers: dict[str, RoutedTeacher[FSDPTeacher]] = {}
        self.forwards: dict[str, int] = {}
        for teacher_id, seed in (("a", 1), ("b", 2)):
            net = ToyLM(seed=seed).to(self.device)
            for block in net.blocks:
                fully_shard(block)
            fully_shard(net)
            net.register_forward_pre_hook(lambda *_args, teacher_id=teacher_id: self._count(teacher_id))
            body = FSDPTeacher(
                net, TokenPacker(), payload="sampled", top_k=None, dp_rank=self.rank, dp_world=self.world
            )
            body.offload()
            self.teachers[teacher_id] = RoutedTeacher(body, teacher_id, _ROUTER, payload="sampled")
            self.forwards[teacher_id] = 0

    def _count(self, teacher_id: str) -> None:
        self.forwards[teacher_id] += 1

    def _student_digest(self) -> str:
        state = [value for entry in self.optimizer.state.values() for value in entry.values() if torch.is_tensor(value)]
        return _digest([*self.student.parameters(), *state])

    def run_turns(self, domains: list[str], fail_teacher: str = "") -> dict[str, Any]:
        """One round over ``domains``; ``fail_teacher`` raises inside that teacher's scoring on rank 1."""
        batch = rows(domains)
        before = self._student_digest()
        report: dict[str, Any] = {"rank": self.rank, "turns": []}
        for teacher_id in ("a", "b"):
            teacher = self.teachers[teacher_id]
            other = self.teachers["b" if teacher_id == "a" else "a"]
            if fail_teacher == teacher_id and self.rank == 1:

                def failing(logits: torch.Tensor, input_ids: torch.Tensor, masks: torch.Tensor) -> NoReturn:
                    raise RuntimeError("injected teacher failure")

                teacher.body._signal = failing
            teacher.onload()
            other_offloaded = other.offloaded()
            error = None
            try:
                batch = [row for share in self._gather(teacher.score(batch)) for row in share]
                teacher.batch_stats()
            except RuntimeError as caught:
                error = str(caught)
            finally:
                teacher.offload()
                torch.cuda.synchronize()
            report["turns"].append(
                {
                    "teacher": teacher_id,
                    "other_offloaded_during_turn": other_offloaded,
                    "offloaded_after": teacher.offloaded(),
                    "on_card_after": any(p.is_cuda for p in teacher.body.net.parameters()),
                    "error": error,
                }
            )
        report["forwards"] = dict(self.forwards)
        report["signed"] = sorted(row.id for row in batch if row.transitions[0].targets is not None)
        report["student_unchanged"] = self._student_digest() == before
        return report

    def _gather(self, share: TeacherScoreResult) -> list[list[Trajectory]]:
        """What the next consumer concatenates: every lane's share."""
        import torch.distributed as dist

        shares: list[Any] = [None] * self.world
        dist.all_gather_object(shares, share)
        assert all(isinstance(lane, list) for lane in shares)
        return shares


def setup_lifecycle_body() -> dict[str, Any]:
    return {"policy": TeacherLifecycleProbe()}


def make_lifecycle_grid(hosts: list[Any]) -> Any:
    """Bind two Ray actors into one NCCL group and build the probe on each."""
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
    grid = {(0, rank): (f"mopd_teachers_r0_k{rank}", host) for rank, host in enumerate(hosts)}
    # The probe shards over the live group itself; ranks=1 keeps run_setup from injecting a mesh.
    ray.get(
        [host.run_setup.remote(setup_lifecycle_body, False, 0, (), store_id, 1, 1) for store_id, host in grid.values()]
    )
    group = WorkerGroup("policy", role="trainer", replicas=1, ranks=len(hosts))
    group._bind_backend(GridBackend(grid, shape=(1, len(hosts))))
    return group

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Small real source/trainer roles for asymmetric checkpoint and restart qualification."""

from __future__ import annotations

import os
import socket
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch

from cosmos_framework.posttrain.algorithm.primitives.objective import Objective, Reduction
from cosmos_framework.posttrain.checkpoint.data import prompt_source_checkpoint
from cosmos_framework.posttrain.checkpoint.manager import CheckpointManager
from cosmos_framework.posttrain.config.rl import DatasetConfig, GRPOConfig
from cosmos_framework.posttrain.control.checkpointing import CheckpointCoordinator
from cosmos_framework.posttrain.roles.env.arithmetic import DeterministicArithmeticDataset
from cosmos_framework.posttrain.roles.env.continuation import prepare_prompt_continuation
from cosmos_framework.posttrain.roles.env.dataset import DatasetEnv
from cosmos_framework.posttrain.roles.trainer.llm import LLMTrainer
from cosmos_framework.posttrain.utils.entry import resolve_all
from cosmos_framework.posttrain.workers.grid import GridBackend
from cosmos_framework.posttrain.workers.worker_group import WorkerGroup, scatter


class PromptSourceProbe(DatasetEnv):
    def next_identity(self) -> list[tuple[str, str]]:
        return [(row.id, str(row.representations["prompt"])) for row in self.get_samples(2)]

    def restore_checkpoint(self, checkpoint: str) -> None:
        rl = GRPOConfig(resume=checkpoint, data=DatasetConfig(cursor_resume="strict"))
        config = SimpleNamespace(rl=rl, job=SimpleNamespace(project="test", group="resume", name="source"))
        prepare_prompt_continuation(
            self,
            config,
            rl,
            {"shard_index": self._shard_index, "shard_count": self._shard_count},
        )


class PromptTrainerProbe(LLMTrainer):
    def state_probe(self) -> dict[str, Any]:
        return {
            "step": self.iteration(),
            "model": {
                key: value.detach().cpu().tolist() for key, value in self.model.state_dict().items()
            },  # [*parameter]
            "optimizer": [
                {key: value.detach().cpu().tolist() for key, value in state.items()}  # [*optimizer state]
                for state in self.opt.state.values()
            ],
        }

    def process_identity(self) -> tuple[str, int, str]:
        return socket.gethostname(), os.getpid(), str(next(self.model.parameters()).device)

    def restore_checkpoint(self, checkpoint: str) -> int:
        step, provenance = self.checkpoint_manager.load_checkpoint(checkpoint, lambda: self.load(checkpoint))
        if provenance is not None:
            self.set_loaded_checkpoint_provenance(provenance)
        return step


def _objective(model: torch.nn.Module, batch: list[Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    del batch
    inputs = torch.ones(1, 2, device=next(model.parameters()).device)  # [1,2]
    prediction = model(inputs)  # [1,2]
    loss = prediction.square().mean()  # []
    return loss, {"train/loss": loss.detach()}  # []


def _setup_data(index: int) -> dict[str, Any]:
    return {
        "data": PromptSourceProbe(
            DeterministicArithmeticDataset(length=11, seed=13),
            shuffle=True,
            seed=7,
            repeat=True,
            shard_index=index,
            shard_count=2,
            cursor_resume="strict",
        )
    }


def _setup_policy(gpu: bool) -> dict[str, Any]:
    torch.manual_seed(17)
    net = torch.nn.Linear(2, 2).to("cuda:0" if gpu else "cpu")  # weight: [2,2], bias: [2]
    trainer = PromptTrainerProbe(
        net,
        Objective(_objective, Reduction.MEAN),
        torch.optim.AdamW(net.parameters(), lr=0.01),
        n_mini=2,
        checkpoint_format="dcp",
    )
    return {"policy": trainer}


def make_prompt_checkpoint_grids(
    group_id: str,
    *,
    gpu: bool = False,
    node_ids: tuple[str, ...] = (),
    policy_ranks: int = 2,
) -> tuple[WorkerGroup, WorkerGroup, list[Any]]:
    """Create data(2,1) and policy(1,K); optional hard node placement proves cross-node recovery."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    from cosmos_framework.posttrain.workers.ray import _Host

    def host(index: int, policy: bool) -> Any:
        options: dict[str, Any] = {"num_cpus": 0.1, "num_gpus": int(gpu and policy)}
        if node_ids:
            options["scheduling_strategy"] = NodeAffinitySchedulingStrategy(node_ids[index % len(node_ids)], soft=False)
        return _Host.options(**options).remote()

    data_hosts = [host(index, False) for index in range(2)]
    policy_hosts = [host(index, True) for index in range(policy_ranks)]
    all_hosts = data_hosts + policy_hosts
    try:
        address, port = ray.get(policy_hosts[0].rendezvous_endpoint.remote())
        ray.get(
            [
                actor.init_distributed.remote(address, port, rank, policy_ranks)
                for rank, actor in enumerate(policy_hosts)
            ]
        )
        ray.get(
            [
                actor.run_setup.remote(partial(_setup_data, index), store_id=f"{group_id}-data-{index}")
                for index, actor in enumerate(data_hosts)
            ]
        )
        # No model-mesh injection is needed for this replicated tiny parameter-state test.
        ray.get(
            [
                actor.run_setup.remote(partial(_setup_policy, gpu), store_id=f"{group_id}-policy-{index}")
                for index, actor in enumerate(policy_hosts)
            ]
        )
        data = WorkerGroup("data", role="env", replicas=2, ranks=1)
        policy = WorkerGroup("policy", role="trainer", replicas=1, ranks=policy_ranks)
        data._bind_backend(
            GridBackend({(i, 0): (f"{group_id}-data-{i}", actor) for i, actor in enumerate(data_hosts)}, shape=(2, 1))
        )
        policy._bind_backend(
            GridBackend(
                {(0, i): (f"{group_id}-policy-{i}", actor) for i, actor in enumerate(policy_hosts)},
                shape=(1, policy_ranks),
                dp_reduce_op="identical",
            )
        )
        return data, policy, all_hosts
    except BaseException:
        for actor in all_hosts:
            ray.kill(actor, no_restart=True)
        raise


def assert_prompt_checkpoint_restart(
    directory: str,
    *,
    gpu: bool = False,
    node_ids: tuple[str, ...] = (),
    policy_ranks: int = 2,
) -> dict[str, Any]:
    """Compare next prompts and complete tiny Adam state across actual actor death/reconstruction."""
    import ray

    actors: list[Any] = []
    try:
        data, policy, actors = make_prompt_checkpoint_grids(
            "prompt-before",
            gpu=gpu,
            node_ids=node_ids,
            policy_ranks=policy_ranks,
        )
        resolve_all(data.get_samples(scatter([5, 9])))
        resolve_all(policy.train([]))
        resolve_all(policy.train([]))
        coordinator = CheckpointCoordinator(
            directory,
            policy,
            CheckpointManager(checkpoint_format="dcp"),
            data=prompt_source_checkpoint(data, "strict"),
        )
        coordinator.save_full(2)
        resolve_all(policy.finalize_checkpoints())
        expected_source = data.next_identity().all()
        expected_policy = policy.state_probe().all()
        before_processes = policy.process_identity().all()
        if node_ids:
            assert len({host for host, _pid, _device in before_processes.values()}) == len(node_ids)
        if gpu:
            assert all(device.startswith("cuda") for _host, _pid, device in before_processes.values())
        for actor in actors:
            ray.kill(actor, no_restart=True)
        actors = []

        restored_data, restored_policy, actors = make_prompt_checkpoint_grids(
            "prompt-after",
            gpu=gpu,
            node_ids=node_ids,
            policy_ranks=policy_ranks,
        )
        checkpoint = coordinator.path(2)
        resolve_all(restored_data.restore_checkpoint(checkpoint))
        resolve_all(restored_policy.restore_checkpoint(checkpoint))
        resumed = CheckpointCoordinator(
            directory,
            restored_policy,
            CheckpointManager(checkpoint_format="dcp"),
            data=prompt_source_checkpoint(restored_data, "strict"),
            resume_checkpoint=checkpoint,
            initial_step=2,
        )
        resumed.verify_source_restore()
        assert restored_data.next_identity().all() == expected_source
        assert restored_policy.state_probe().all() == expected_policy
        after_processes = restored_policy.process_identity().all()
        assert after_processes != before_processes
        provenance = restored_data.loaded_checkpoint_provenance().all()[(0, 0)]
        changed = {**provenance, "signature": "another-checkpoint-generation"}
        resolve_all(restored_data.set_loaded_checkpoint_provenance(scatter([changed, provenance])))
        try:
            resumed.verify_source_restore()
        except RuntimeError as error:
            assert "loaded_checkpoint_provenance" in str(error)
        else:
            raise AssertionError("mixed source/policy checkpoint generations were accepted")
        return {
            "checkpoint": checkpoint,
            "before_processes": list(before_processes.values()),
            "after_processes": list(after_processes.values()),
            "policy_ranks": policy_ranks,
            "data_replicas": 2,
            "draws": [5, 9],
            "next_prompts_equal": True,
            "model_optimizer_equal": True,
            "mixed_generation_rejected": True,
        }
    finally:
        for actor in actors:
            ray.kill(actor, no_restart=True)

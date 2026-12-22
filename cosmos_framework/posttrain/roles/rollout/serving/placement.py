# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""GPU placement shared by token and policy serving replicas."""

from dataclasses import dataclass

# Rendezvous variables the bind sets in each multi-rank actor; the serving subprocess must not inherit them.
_DISTRIBUTED_ENV = ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK")


@dataclass(frozen=True)
class AgentWorkerEndpoint:
    replica: int
    rank: int
    hostname: str
    gpu_ids: tuple[str, ...]
    url: str
    master_port: int | None = None
    gpu_uuid: str | None = None


def serving_nodes(
    workers: list[AgentWorkerEndpoint], *, replicas: int, tp: int, nodes_per_replica: int
) -> list[list[AgentWorkerEndpoint]]:
    """Consecutive local ranks are the device order vLLM MP assigns on each node.

    Validate *all* nodes before any local owner starts a process. Device ordinals are
    local (each node may name GPU 0); the physical check happens at bind and reload.
    """
    if [(w.replica, w.rank) for w in workers] != [(r, k) for r in range(replicas) for k in range(tp)]:
        raise ValueError("worker endpoints must exactly cover the ordered rollout replica ranks")
    width = tp // nodes_per_replica
    nodes = [workers[start : start + width] for start in range(0, len(workers), width)]
    for node in nodes:
        if len({w.hostname for w in node}) != 1:
            raise RuntimeError(
                f"rollout replica {node[0].replica} local rank group spans hosts {[w.hostname for w in node]}"
            )
        if nodes_per_replica > 1:
            if any(len(w.gpu_ids) != 1 for w in node) or len({w.gpu_ids for w in node}) != width:
                raise ValueError(f"rollout replica {node[0].replica} requires distinct GPUs on {node[0].hostname}")
            if node[0].rank == 0 and node[0].master_port is None:
                raise ValueError(f"rollout replica {node[0].replica} has no vLLM rendezvous port")
    if nodes_per_replica > 1 and len({node[0].hostname for node in nodes}) != len(nodes):
        raise ValueError("multi-node rollout requires distinct hosts for all node groups")
    return nodes


def _replica_rank(tensor_parallel_size: int) -> int:
    """This actor's rank in its replica's tensor-parallel world (the bind's per-replica rendezvous)."""
    import torch.distributed as dist

    world, rank = (dist.get_world_size(), dist.get_rank()) if dist.is_initialized() else (1, 0)
    if world != tensor_parallel_size:
        raise ValueError(
            f"rollout replica has {world} rank(s), but runtime.tensor_parallel_size={tensor_parallel_size}"
        )
    return rank

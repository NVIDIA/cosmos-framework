# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Two node owners, real Gloo collectives and child processes, no CUDA or vLLM required."""

from __future__ import annotations

import json
import subprocess
from builtins import BaseExceptionGroup
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from cosmos_framework.posttrain.comm.transfer.mover import MoveHandle, Mover
from cosmos_framework.posttrain.comm.transfer.movers import CopyMover
from cosmos_framework.posttrain.comm.weight_transfer import WeightPayload, WeightSync
from cosmos_framework.posttrain.config.build import REPLICA_INDEX_ENV
from cosmos_framework.posttrain.roles.rollout import agent
from cosmos_framework.posttrain.roles.rollout.agent import AgentRolloutRole
from cosmos_framework.posttrain.roles.rollout.serving.config import ServiceHandle, ServiceReadiness
from cosmos_framework.posttrain.roles.rollout.serving.weights import PackedBucket, PackedStaging
from cosmos_framework.posttrain.tests.helpers import agent_service
from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir
from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group, run_spawned_ranks

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _worker(rank: int, world: int, rendezvous: str, output: Any, config: str) -> None:
    init_gloo_process_group(rank, world, rendezvous, timeout_seconds=25)
    hosts = {(0, k): f"127.0.0.{1 + k}" for k in range(world)}
    real = subprocess.Popen

    def launch(command: list[str], **kwargs: Any) -> subprocess.Popen:
        return real([command[0], "-m", agent_service.__name__, *command[3:]], **kwargs)

    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("TMPDIR", str(Path(config).parent))
            mp.setenv("CUDA_VISIBLE_DEVICES", "0")
            mp.setenv(REPLICA_INDEX_ENV, "0")
            mp.setattr(agent.subprocess, "Popen", launch)
            mp.setattr(PackedStaging, "_unconfirmed_exports", [])
            contexts = []
            for attempt in range(2):
                # A new engine may get different GPUs. A cached plan or stale readiness cannot cross this boundary.
                uuids = [f"gpu-{attempt}-{k}" for k in range(world)]
                launch_id = f"attempt-{attempt}"
                role = AgentRolloutRole(config)
                mp.setattr(role, "_gpu_uuid", Mock(return_value=uuids[rank]))
                endpoints: list[Any] = [None] * world
                client = Mock()
                plans = [
                    dict(
                        w=dict(
                            shape=[world],
                            dtype="torch.float32",
                            parts=[dict(ops=[["narrow", [0, k, 1], []]], shape=[1])],
                        )
                    )
                    for k in range(world)
                ]
                client.command.side_effect = lambda action, **kwargs: plans if action == "negotiate" else None
                client.bind_plan.return_value = None
                client.update.side_effect = TimeoutError("lost native ACK")
                mp.setattr(role, "_weights", Mock(return_value=client))
                try:
                    role.prepare_service(launch_id, hosts)
                    dist.all_gather_object(endpoints, role.describe_worker())
                    role.start(endpoints)
                    if rank == 0:
                        handle = ServiceHandle("http://unused.invalid", "unused", "fixture-model", "unused")
                        agent_service.publish_record(role, asdict(ServiceReadiness(launch_id, handle)))
                    dist.barrier()
                    mp.setattr(
                        agent.EngineControl,
                        "rpc",
                        Mock(return_value=[[k, hosts[0, k], u] for k, u in enumerate(uuids)]),
                    )
                    assert role.is_ready()
                    mover = CopyMover()
                    mp.setattr(mover, "supports_weight_shards", True, raising=False)
                    # CopyMover has the Mover class constants, but leaves their ClassVar annotations implicit.
                    role.bind_weight_backend(WeightSync(cast(Mover, mover), tp_shards=True))
                    plan = [[("w", (world,), "torch.float32")]]
                    negotiated = role.negotiate_weight_shards(plan)
                    assert negotiated.entries == plans[rank]
                    if rank == 0:
                        client.command.assert_called_once_with("negotiate", plan=plan, gpu_uuids=uuids, full_sources=())
                    else:
                        client.command.assert_not_called()
                    staging = role._staging
                    assert staging is not None
                    allocation = torch.empty(4, dtype=torch.uint8)  # [capacity]
                    mp.setattr(staging, "export", Mock())
                    mp.setattr(staging, "pack", Mock(return_value=PackedBucket(["w"], ["float32"], [[1]], [4])))
                    role.set_bucket_plan(plan, version=7)
                    # Only the owner whose stop cannot be confirmed has a local error. Every owner must quarantine.
                    if attempt == 0:
                        staging.buffer = allocation
                        if rank:
                            mp.setattr(role, "_stop_service", Mock(side_effect=OSError("remote stop not confirmed")))
                    payload = WeightPayload(7, MoveHandle("copy", {"w": torch.ones(1)}), sharded=True)
                    with pytest.raises(BaseExceptionGroup if not attempt else RuntimeError):
                        role.apply_bucket(payload, 0)
                    with pytest.raises(RuntimeError, match="refusing a queued bucket"):
                        role.apply_bucket(payload, 0)
                    if not attempt:
                        assert staging.buffer is None and staging._unconfirmed_exports[0] is allocation
                        if rank:
                            mp.setattr(role, "_stop_service", AgentRolloutRole._stop_service.__get__(role))
                    else:
                        assert role.process is not None and role.process.poll() is not None
                    contexts.append((launch_id, len(staging._unconfirmed_exports), role.engine_invalidated))
                finally:
                    role.close()
                    role.close()
                dist.barrier()
            output.put((rank, dict(attempts=contexts)))
    except BaseException as error:  # noqa: BLE001 -- forward the failed rank to the bounded parent
        output.put((rank, {"worker_error": repr(error)}))
    finally:
        dist.destroy_process_group()


def test_both_owners_stop_or_quarantine_and_rebind_after_lost_ack(tmp_path: Path) -> None:
    with agent_run_dir() as work:
        config = agent_service.service_config(work)
        payload = json.loads(config.read_text())
        payload["runtime"].update(nodes_per_replica=2, tensor_parallel_size=2, weight_updates=True)
        config.write_text(json.dumps(payload))
        results = run_spawned_ranks(
            _worker,
            world_size=2,
            rendezvous_path=tmp_path / "dist",
            args=(str(config),),
            timeout_seconds=100,
            context="multi-node lost ACK",
        )
    for row in results.values():
        assert row["attempts"] == [("attempt-0", 1, True), ("attempt-1", 1, True)]

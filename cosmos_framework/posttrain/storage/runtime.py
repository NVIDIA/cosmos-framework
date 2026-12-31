# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Driver-owned lifetime of a fixed set of node-local TransferQueue supervisors."""

from __future__ import annotations

import json
import os
import subprocess
import time
from builtins import ExceptionGroup
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from cosmos_framework.posttrain.checkpoint.io import atomic_write_json
from cosmos_framework.posttrain.storage.client import close_default_client, get_storage_client
from cosmos_framework.posttrain.storage.config import StorageConfig
from cosmos_framework.posttrain.storage.processes import ensure_secret, spawn_node_supervisor, stop_process_group
from cosmos_framework.posttrain.utils.host_memory import host_memory

_ROOT = Path(__file__).resolve().parents[3]
_HEALTH_TIMEOUT = 5.0
_PROBE_INTERVAL = 2.0


def _placement(node_ids: Iterable[str], nodes: list[dict]) -> list[tuple[str, str]]:
    """Order the selected live nodes by address, independently of worker and TP rank order."""
    selected = set(node_ids)
    live = {n["NodeID"]: n["NodeManagerAddress"] for n in nodes if n["Alive"] and n["NodeID"] in selected}
    if not selected or selected - live.keys():
        raise RuntimeError(f"Missing live storage nodes: {sorted(selected - live.keys())}")
    if len(set(live.values())) != len(live):
        raise RuntimeError(f"Ambiguous storage node addresses: {live}")
    return sorted((address, node_id) for node_id, address in live.items())


class _StorageActor:
    """A pinned CPU actor. The child owns its workers and watches the actor's pipe from startup."""

    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None

    def identify(self) -> tuple[str, str]:
        import ray

        memory = host_memory()
        if memory.cgroup_limit_gib is not None and memory.cgroup_used_gib is not None:
            if memory.cgroup_used_gib >= memory.cgroup_limit_gib:
                raise MemoryError(f"No storage headroom: {memory.format()}")
        return str(ray.get_runtime_context().get_node_id()), memory.format()

    def start(self, directory: Path, launch_id: str, hosts: list[str], rank: int) -> None:
        env = os.environ.copy()
        for name in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"):
            env.pop(name, None)
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        self.process = spawn_node_supervisor(
            config_path=directory / "config.json",
            hosts=hosts,
            rank=rank,
            launch_id=launch_id,
            log_path=directory / f"node-{rank}.log",
            env=env,
            cwd=_ROOT,
        )

    def check(self) -> None:
        if self.process is None:
            raise RuntimeError("Storage supervisor has not started")
        if self.process.poll() is not None:
            raise RuntimeError(f"Storage supervisor {self.process.pid} exited with {self.process.returncode}")

    def close(self, timeout: float) -> None:
        if self.process is None:
            return
        process, self.process = self.process, None
        reserve = min(15.0, timeout / 2)
        code = stop_process_group(
            process, eof_grace=timeout - reserve, term_grace=reserve * 2 / 3, kill_grace=reserve / 3
        )
        if code:
            raise RuntimeError(f"Storage supervisor {process.pid} exited with {code}")


def _remaining(deadline: float, operation: str) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError(f"Storage timed out waiting for {operation}")
    return left


class StorageRuntime:
    """One Driver-local runtime per launch. Workers receive only the ready file path."""

    def __init__(self, config: StorageConfig, launch_id: str) -> None:
        self.config = config
        self.launch_id = launch_id
        self.ready_file = Path(config.output_dir) / "storage-ready.json"
        self._actors: dict[str, Any] = {}
        self._started = False
        self._ready = False
        self._closed = False
        self._next_check = 0.0

    @staticmethod
    def _wait(
        calls: dict[str, Any], deadline: float, stop_reason: Callable[[], str | None] | None = None
    ) -> dict[str, Any]:
        import ray

        pending = {ref: host for host, ref in calls.items()}
        results = {}
        while pending:
            if stop_reason and (reason := stop_reason()):
                raise InterruptedError(reason)
            left = _remaining(deadline, f"actors on {list(pending.values())}")
            done, _ = ray.wait(list(pending), num_returns=len(pending), timeout=min(left, 0.5))
            for ref in done:
                host = pending.pop(ref)
                try:
                    results[host] = ray.get(ref)
                except Exception as exc:
                    raise RuntimeError(f"Storage actor on {host} failed: {exc}") from exc
        return results

    def start(self, node_ids: Iterable[str], *, stop_reason: Callable[[], str | None] | None = None) -> None:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        if self._actors or self._closed:
            raise RuntimeError("Storage runtime already used")
        if stop_reason and (reason := stop_reason()):
            raise InterruptedError(reason)
        deadline = time.monotonic() + self.config.startup_timeout
        placement = _placement(node_ids, ray.nodes())
        hosts = [host for host, _ in placement]
        directory = self.ready_file.parent
        directory.mkdir(parents=True, exist_ok=False)
        ensure_secret(Path(self.config.token_file))
        atomic_write_json(str(directory / "config.json"), self.config.to_dict())

        # Reserve a CPU on each selected host before creating any child processes.
        pythonpath = os.pathsep.join(filter(None, (str(_ROOT), os.environ.get("PYTHONPATH", ""))))
        actor_type = ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)(_StorageActor)
        try:
            for host, node_id in placement:
                self._actors[host] = actor_type.options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False),
                    runtime_env={"env_vars": {"PYTHONPATH": pythonpath}},
                ).remote()
            actual = self._wait({h: a.identify.remote() for h, a in self._actors.items()}, deadline, stop_reason)
            members = []
            for rank, (host, node_id) in enumerate(placement):
                reported, memory = actual[host]
                if reported != node_id:
                    raise RuntimeError(f"Storage actor for {host} landed on {reported}, expected {node_id}")
                members.append(dict(rank=rank, host=host, node_id=node_id, host_memory=memory))
            atomic_write_json(
                str(directory / "topology.json"),
                dict(launch_id=self.launch_id, nodes=members, shards_per_node=self.config.shards_per_node),
            )
            self._started = True
            self._wait(
                {h: self._actors[h].start.remote(directory, self.launch_id, hosts, i) for i, h in enumerate(hosts)},
                deadline,
                stop_reason,
            )
            while not self.ready_file.exists():
                self._wait({h: a.check.remote() for h, a in self._actors.items()}, deadline, stop_reason)
                time.sleep(min(0.25, _remaining(deadline, f"shards on {hosts}")))
            record = json.loads(self.ready_file.read_bytes())
            count = len(hosts) * self.config.shards_per_node
            if (
                record["launch_id"] != self.launch_id
                or record["connection"]["launch_id"] != self.launch_id
                or record["num_nodes"] != len(hosts)
                or record["total_shards"] != count
                or record["total_units"] != count
            ):
                raise RuntimeError(f"Unexpected storage readiness for {self.launch_id} on {hosts}")
            self._probe(deadline, stop_reason)
            self._ready = True
        except BaseException as error:
            try:
                self.close(timeout=30.0)
            except BaseException as cleanup:
                error.add_note(f"Storage startup rollback failed: {cleanup}")
            raise

    def _probe(self, deadline: float, stop_reason: Callable[[], str | None] | None = None) -> None:
        self._wait({h: a.check.remote() for h, a in self._actors.items()}, deadline, stop_reason)
        get_storage_client(self.ready_file).check_health(min(_HEALTH_TIMEOUT, _remaining(deadline, "router")))

    def check_health(self, *, polling: bool = False) -> None:
        """Probe on demand, rate-limiting only the calls inside a collection poll loop."""
        if not self._ready or self._closed:
            raise RuntimeError("Storage runtime is not running")
        if not polling or time.monotonic() >= self._next_check:
            self._probe(time.monotonic() + _HEALTH_TIMEOUT)
            self._next_check = time.monotonic() + _PROBE_INTERVAL

    def close(self, *, timeout: float = 30.0) -> None:
        """Close the Driver client, stop all supervisors in parallel and release their actors."""
        if self._closed:
            return
        self._closed = True
        if not self._actors:
            return
        import ray

        deadline = time.monotonic() + max(0.0, timeout)
        errors: list[Exception] = []

        try:
            try:
                close_default_client(ready_file=self.ready_file)
            except Exception as exc:
                errors.append(exc)
            pending = {}
            if self._started:
                for host, actor in self._actors.items():
                    try:
                        budget = max(0.0, deadline - time.monotonic() - 1.0)
                        pending[host] = actor.close.remote(budget)
                    except Exception as exc:
                        errors.append(exc)
            for host, ref in pending.items():
                try:
                    ray.get(ref, timeout=max(0.0, deadline - time.monotonic()))
                except Exception as exc:
                    errors.append(RuntimeError(f"Storage shutdown failed on {host}: {exc}"))
        finally:
            for actor in self._actors.values():
                try:
                    ray.kill(actor, no_restart=True)
                except Exception as exc:
                    errors.append(exc)
            self._actors.clear()
        if errors:
            raise ExceptionGroup("Storage teardown failed", errors)

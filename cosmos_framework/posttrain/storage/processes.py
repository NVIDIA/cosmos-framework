# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Multi-node process-group launcher & supervisor for `posttrain.storage` over real `TransferQueue` workers."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO, Any

from cosmos_framework.posttrain.checkpoint.io import atomic_write_json
from cosmos_framework.posttrain.storage.config import StorageConfig, StorageHandle
from cosmos_framework.posttrain.storage.router import StorageRouter
from cosmos_framework.posttrain.utils.host_memory import allocated_memory_bytes


def ensure_secret(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32) + "\n")
    return path.read_text().strip()


def _stop_all(processes: list[subprocess.Popen], *, term_grace: float = 10.0) -> None:
    live = [p for p in reversed(processes) if p.poll() is None]
    for p in live:
        try:
            p.terminate()
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + term_grace
    for p in live:
        try:
            p.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for p in live:
        if p.poll() is None:
            try:
                p.kill()
            except ProcessLookupError:
                pass
    for p in live:
        if p.poll() is None:
            try:
                p.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass


def stop_process_group(
    process: subprocess.Popen, *, eof_grace: float = 10.0, term_grace: float = 10.0, kill_grace: float = 5.0
) -> int:
    """Stop an exclusively owned `storage` node process group: stdin EOF -> SIGTERM -> SIGKILL."""
    if process.stdin is not None and not process.stdin.closed:
        process.stdin.close()
    try:
        return process.wait(timeout=eof_grace)
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=term_grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=kill_grace)
        raise TimeoutError(f"Storage supervisor {process.pid} did not drain within {eof_grace:.1f}s") from exc
    finally:
        # A crashed supervisor can leave live workers in its dedicated process group.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def spawn_node_supervisor(
    *,
    config_path: str | Path,
    hosts: list[str],
    rank: int,
    launch_id: str,
    log_path: str | Path,
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
) -> subprocess.Popen:
    """Spawn the storage supervisor on this node in a dedicated OS session (`start_new_session=True`)."""
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_fp = log_file.open("a")
    resolved_hosts = [socket.gethostbyname(h) for h in hosts]
    cmd = [
        sys.executable,
        "-m",
        "cosmos_framework.posttrain.storage.processes",
        "--config",
        str(config_path),
        "--hosts",
        json.dumps(resolved_hosts),
        "--rank",
        str(rank),
        "--launch-id",
        launch_id,
    ]
    try:
        return subprocess.Popen(
            cmd,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.PIPE,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_fp.close()


async def _wait_for_json(
    target: Path,
    processes: list[subprocess.Popen],
    labels: dict[int, str],
    deadline: float,
    *,
    expected_launch_id: str | None = None,
) -> dict[str, Any]:
    while time.monotonic() < deadline:
        for p in processes:
            if p.poll() is not None:
                raise RuntimeError(f"Storage subprocess exited early: {labels[p.pid]} rc={p.returncode}")
        if target.is_file():
            try:
                data = json.loads(target.read_text())
                if expected_launch_id is None or data.get("launch_id") == expected_launch_id:
                    return data
            except (OSError, json.JSONDecodeError):
                pass
        await asyncio.sleep(0.05)
    raise TimeoutError(f"Storage startup timed out waiting for {target}")


async def _serve_node(config: StorageConfig, hosts: list[str], rank: int, launch_id: str) -> None:
    deadline = time.monotonic() + config.startup_timeout
    output = Path(config.output_dir)
    node_work = output / "nodes" / f"rank-{rank:03d}"
    node_work.mkdir(parents=True, exist_ok=True)

    token = ensure_secret(Path(config.token_file))
    num_nodes = len(hosts)
    my_host = socket.gethostbyname(hosts[rank])

    processes: list[subprocess.Popen] = []
    labels: dict[int, str] = {}
    logs: list[IO[str]] = []
    router: StorageRouter | None = None
    router_thread: threading.Thread | None = None

    try:
        ready_files = {}
        first_shard = rank * config.shards_per_node
        for shard_id in range(first_shard, first_shard + config.shards_per_node):
            for role, name in (("controller", "controller"), ("simple_storage", "unit")):
                ready = node_work / f"{name}-{shard_id:04d}.json"
                ready.unlink(missing_ok=True)
                cmd = [
                    sys.executable,
                    "-m",
                    "cosmos_framework.posttrain.storage.tq_workers",
                    "--role",
                    role,
                    "--advertise-host",
                    my_host,
                    "--shard-id",
                    str(shard_id),
                    "--ready-file",
                    str(ready),
                ]
                log = ready.with_suffix(".log").open("a")
                logs.append(log)
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                processes.append(proc)
                labels[proc.pid] = f"{role}[{shard_id}] host={my_host} pid={proc.pid}"
                ready_files[shard_id, role] = ready

        local_shard_specs = []
        for sid in range(first_shard, first_shard + config.shards_per_node):
            c_meta = await _wait_for_json(ready_files[sid, "controller"], processes, labels, deadline)
            u_meta = await _wait_for_json(ready_files[sid, "simple_storage"], processes, labels, deadline)
            spec: dict[str, Any] = {
                "shard_id": sid,
                "host": my_host,
                "controller_pid": c_meta["pid"],
                "controller_zmq_info": c_meta["zmq_info"],
                "unit_pid": u_meta["pid"],
                "storage_unit_zmq_info": u_meta["zmq_info"],
            }
            local_shard_specs.append(spec)

        node_manifest = output / f"storage-node-{rank:04d}.json"
        atomic_write_json(
            str(node_manifest),
            {
                "rank": rank,
                "host": my_host,
                "hostname": socket.gethostname(),
                "allocated_memory_bytes": allocated_memory_bytes(),
                "launch_id": launch_id,
                "shards": local_shard_specs,
            },
        )

        if rank == 0:
            node_manifests = [
                await _wait_for_json(
                    output / f"storage-node-{r:04d}.json",
                    processes,
                    labels,
                    deadline,
                    expected_launch_id=launch_id,
                )
                for r in range(num_nodes)
            ]
            all_shards = []
            for node_rank, (host, manifest) in enumerate(zip(hosts, node_manifests, strict=True)):
                first = node_rank * config.shards_per_node
                expected = [(host, first + index) for index in range(config.shards_per_node)]
                actual = [(shard["host"], shard["shard_id"]) for shard in manifest["shards"]]
                if manifest["rank"] != node_rank or manifest["host"] != host or actual != expected:
                    raise ValueError(f"Storage membership mismatch on {host} (rank {node_rank}): {actual}")
                all_shards.extend(manifest["shards"])

            sft_max_bytes = config.sft_limit([node["allocated_memory_bytes"] for node in node_manifests])
            router = StorageRouter(
                bind_host=config.router_host,
                port=config.router_port,
                advertise_host=my_host,
                launch_id=launch_id,
                backend_name=config.backend,
                token=token,
                shards=all_shards,
                sft_max_bytes=sft_max_bytes,
            )
            router_thread = threading.Thread(target=router.serve_forever, daemon=True)
            router_thread.start()

            await asyncio.to_thread(router.check_cluster_health)

            ready_path = output / "storage-ready.json"
            handle = StorageHandle(
                router_url=router.router_url,
                token_file=config.token_file,
                backend=config.backend,
                ready_file=str(ready_path),
                launch_id=launch_id,
            )
            atomic_write_json(
                str(ready_path),
                {
                    "launch_id": launch_id,
                    "connection": handle.to_dict(),
                    "num_nodes": num_nodes,
                    "sft_max_bytes": sft_max_bytes,
                    "total_shards": len(all_shards),
                    "total_units": len(all_shards),
                },
            )

        while True:
            for p in processes:
                if p.poll() is not None:
                    raise RuntimeError(f"Storage worker exited: {labels[p.pid]} rc={p.returncode}")
            if router_thread is not None and not router_thread.is_alive():
                raise RuntimeError("Storage router exited")
            await asyncio.sleep(0.5)
    finally:
        try:
            if router is not None:
                router.shutdown()
            if router_thread is not None:
                router_thread.join(timeout=5.0)
        finally:
            _stop_all(processes)
            for fp in logs:
                fp.close()


def run_node(config: StorageConfig, hosts: list[str], rank: int, launch_id: str) -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    main_task = loop.create_task(_serve_node(config, hosts, rank, launch_id))

    def on_stdin() -> None:
        try:
            if os.read(0, 4096):
                return
        except OSError:
            pass
        loop.remove_reader(0)
        main_task.cancel()

    # Owner loss must interrupt startup too, including rank zero waiting for other hosts.
    loop.add_reader(0, on_stdin)
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, main_task.cancel)
    try:
        loop.run_until_complete(main_task)
    except asyncio.CancelledError:
        pass
    finally:
        loop.close()


def cli() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--hosts", required=True, help="JSON array of node host IPs")
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--launch-id", required=True)
    args = p.parse_args()

    cfg = StorageConfig.from_dict(json.loads(args.config.read_text()))
    hosts = list(json.loads(args.hosts))
    run_node(cfg, hosts, args.rank, args.launch_id)


if __name__ == "__main__":
    cli()

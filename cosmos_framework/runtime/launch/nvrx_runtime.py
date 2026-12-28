# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exec the NVRX supervisor or a rank-assigned training worker inside Slurm."""

import argparse
import os
import sys
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from packaging.version import Version

from cosmos_framework.runtime.launch.nvrx import (
    NVRX_RUNTIME_MODULE,
    NvrxConfig,
    validate_segment_size,
)
from cosmos_framework.runtime.launch.nvrx_numa import configure_numa_binding

_DISTRIBUTED_ENVIRONMENT: tuple[str, ...] = (
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "ROLE_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "TORCHELASTIC_RUN_ID",
    "TORCHELASTIC_RESTART_COUNT",
    "TORCHELASTIC_MAX_RESTARTS",
    "TORCHELASTIC_USE_AGENT_STORE",
)


def supervisor_command(
    command: list[str],
    *,
    nodes: int,
    workers_per_node: int,
    config: NvrxConfig,
    environment: Mapping[str, str],
    segment_size: int = 1,
) -> tuple[list[str], dict[str, str]]:
    """Build the per-node NVRX launcher command and its environment.

    Called by ``main()`` in supervisor mode, once per Slurm node task before
    replacing that task's process with the NVRX launcher. Validate the fixed
    allocation and configure rendezvous, the restart budget, and durable logs.
    The command tells NVRX to start this module in ``--worker`` mode for each
    local training worker, both initially and when restarting the worker group.

    Return the launcher argv and a copy of the environment with inherited
    distributed-rank/rendezvous variables removed so NVRX can assign them.
    ``main()`` executes this command; NVRX owns worker startup, cleanup, and
    restarts while the supervisor remains alive.
    """
    if "SLURM_ARRAY_TASK_ID" in environment:
        raise ValueError("Basic NVRX restart requires one fixed Slurm allocation, not an array")
    allocated_nodes = int(environment.get("SLURM_JOB_NUM_NODES", environment.get("SLURM_NNODES", "0")))
    if allocated_nodes != nodes:
        raise ValueError(f"NVRX expected {nodes} allocated nodes, found {allocated_nodes}")
    if environment.get("SLURM_NTASKS_PER_NODE", "").split("(", 1)[0] != "1":
        raise ValueError("NVRX requires exactly one Slurm task per node")
    if not command or workers_per_node < 1:
        raise ValueError("NVRX requires a worker command and positive workers_per_node")
    validate_segment_size(nodes, segment_size)
    job_id = environment["SLURM_JOB_ID"]
    endpoint = f"{environment['MASTER_ADDR']}:{config.rendezvous_port}"
    log_root = Path(environment["SLURM_LOG_DIR"]).resolve() / "nvrx"
    argv = [
        sys.executable,
        "-m",
        "nvidia_resiliency_ext.fault_tolerance.launcher",
        f"--nnodes={nodes}",
        f"--nproc-per-node={workers_per_node}",
        # Size 1 needs no domain grouping; leave it unset to avoid the ClusterUUID query.
        *([f"--ft-segment={segment_size}"] if segment_size > 1 else []),
        "--rdzv-backend=c10d",
        f"--rdzv-endpoint={endpoint}",
        f"--rdzv-id={job_id}",
        f"--rdzv-conf=join_timeout={config.rendezvous_timeout}",
        f"--max-restarts={config.max_restarts}",
        # No workload monitor is installed in this phase. Never enforce heartbeat deadlines.
        "--ft-initial-rank-heartbeat-timeout=none",
        "--ft-rank-heartbeat-timeout=none",
        "--ft-rank-out-of-section-timeout=none",
        "--ft-max-no-progress-cycles=0",
        # Shared job-wide paths enable NVRX's gRPC single-writer log collection.
        f"--ft-per-cycle-applog-prefix={log_root / 'application.log'}",
        f"--ft-nvrx-logfile={log_root / 'nvrx.log'}",
        f"--ft-cycle-info-dir={log_root / 'cycles'}",
        "--no-python",
        sys.executable,
        "-m",
        NVRX_RUNTIME_MODULE,
        "--worker",
        "--",
        *command,
    ]
    supervisor_env = dict(environment)
    for name in _DISTRIBUTED_ENVIRONMENT:
        supervisor_env.pop(name, None)
    return argv, supervisor_env


def worker_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """Prepare one NVRX-assigned worker's environment before executing its trainer.

    Called by ``main()`` in ``--worker`` mode for every local worker, on both
    initial launch and each NVRX restart, immediately before executing the
    original training command. Validate the local rank and preserve the ranks
    and world size assigned by NVRX; inherited Slurm ranks identify supervisors.

    Return a copy of the environment. If ``TRITON_CACHE_DIR`` is set, append a
    local-worker subdirectory so workers do not share a cache and the same
    worker can reuse its cache across restart attempts.
    """
    worker_env = dict(environment)
    local_rank = int(environment["LOCAL_RANK"])
    local_world = int(environment["LOCAL_WORLD_SIZE"])
    if not 0 <= local_rank < local_world:
        raise ValueError("Invalid NVRX worker local rank")
    # The executor's base cache uses SLURM_PROCID, shared by all local workers in this mode.
    # Retain it across restart attempts, with a separate subdirectory per GPU worker.
    if cache := environment.get("TRITON_CACHE_DIR"):
        worker_env["TRITON_CACHE_DIR"] = str(Path(cache) / f"worker_{local_rank}")
    return worker_env


def main() -> None:
    defaults = NvrxConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--workers-per-node", type=int, default=4)
    parser.add_argument("--segment-size", type=int, default=1)
    parser.add_argument("--max-restarts", type=int, default=defaults.max_restarts)
    parser.add_argument("--rendezvous-port", type=int, default=defaults.rendezvous_port)
    parser.add_argument("--rendezvous-timeout", type=int, default=defaults.rendezvous_timeout)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A training command is required after --")
    if args.worker:
        environment = worker_environment(os.environ)
        print(
            f"[nvrx] worker rank={environment['RANK']} local_rank={environment['LOCAL_RANK']} "
            f"attempt={environment['TORCHELASTIC_RESTART_COUNT']} pid={os.getpid()}",
            flush=True,
        )
        # Exec retains NVRX's worker PID/session so its process-group cleanup includes our children.
        os.execvpe(command[0], command, environment)
    if sys.version_info < (3, 11):
        parser.error("NVRX requires Python 3.11 or newer")
    try:
        installed = version("nvidia-resiliency-ext")
    except PackageNotFoundError:
        parser.error("Install cosmos-framework[resiliency] or select the NVRX training image")
    if Version(installed) < Version("0.7.1"):
        parser.error(f"NVRX >=0.7.1 is required; found {installed}")
    config = NvrxConfig(args.max_restarts, args.rendezvous_port, args.rendezvous_timeout)
    argv, environment = supervisor_command(
        command,
        nodes=args.nodes,
        workers_per_node=args.workers_per_node,
        config=config,
        environment=os.environ,
        segment_size=args.segment_size,
    )
    configure_numa_binding(environment, args.workers_per_node)
    print(f"[nvrx] supervisor node={environment['SLURM_NODEID']} pid={os.getpid()}", flush=True)
    os.execvpe(argv[0], argv, environment)


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU contracts for fixed-allocation restart submission and worker execution."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from cosmos_framework.runtime.launch.nvrx import NvrxConfig
from cosmos_framework.runtime.launch.nvrx_runtime import supervisor_command, worker_environment

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("segment_size", [1, 2])
def test_supervisor_uses_fixed_world_and_discards_inherited_worker_ranks(tmp_path: Path, segment_size: int) -> None:
    environment = {
        "SLURM_JOB_ID": "123",
        "SLURM_JOB_NUM_NODES": "2",
        "SLURM_NTASKS_PER_NODE": "1",
        "SLURM_NODEID": "1",
        "SLURM_PROCID": "1",
        "SLURM_LOG_DIR": str(tmp_path),
        "MASTER_ADDR": "node0",
        "MASTER_PORT": "1234",
        "RANK": "1",
        "WORLD_SIZE": "2",
        "LOCAL_RANK": "0",
        "TORCHELASTIC_RESTART_COUNT": "7",
    }
    config = NvrxConfig(max_restarts=5, rendezvous_port=31000, rendezvous_timeout=900)
    command = [sys.executable, "train.py", "caption=a 'quoted' caption"]
    wrapped = shlex.split(
        config.wrap_command(shlex.join(command), nodes=2, workers_per_node=4, segment_size=segment_size)
    )
    assert wrapped[wrapped.index("--segment-size") + 1] == str(segment_size)
    assert wrapped[wrapped.index("--") + 1 :] == command
    argv, clean = supervisor_command(
        command, nodes=2, workers_per_node=4, config=config, environment=environment, segment_size=segment_size
    )
    assert [arg for arg in argv if arg.startswith("--ft-segment=")] == (
        [f"--ft-segment={segment_size}"] if segment_size > 1 else []
    )
    assert {
        "--nnodes=2",
        "--nproc-per-node=4",
        "--max-restarts=5",
        "--rdzv-endpoint=node0:31000",
        "--rdzv-conf=join_timeout=900",
    } <= set(argv)
    assert {
        "--ft-initial-rank-heartbeat-timeout=none",
        "--ft-rank-heartbeat-timeout=none",
        "--ft-rank-out-of-section-timeout=none",
        "--ft-max-no-progress-cycles=0",
    } <= set(argv)
    assert {
        f"--ft-per-cycle-applog-prefix={tmp_path}/nvrx/application.log",
        f"--ft-nvrx-logfile={tmp_path}/nvrx/nvrx.log",
        f"--ft-cycle-info-dir={tmp_path}/nvrx/cycles",
    } <= set(argv)
    assert not any(arg.startswith(("--log-dir=", "--tee=", "--redirects=")) for arg in argv)
    assert argv[argv.index("--worker") + 2 :] == command
    assert (
        not {"RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RESTART_COUNT"}
        & clean.keys()
    )
    assert clean["SLURM_PROCID"] == "1"
    assert environment["RANK"] == "1"


@pytest.mark.parametrize(
    "environment_update", [{"SLURM_ARRAY_TASK_ID": "0"}, {"SLURM_NTASKS_PER_NODE": "4"}, {"SLURM_JOB_NUM_NODES": "3"}]
)
def test_supervisor_rejects_incompatible_allocation(environment_update: dict[str, str]) -> None:
    environment = {"SLURM_JOB_NUM_NODES": "2", "SLURM_NTASKS_PER_NODE": "1", **environment_update}
    with pytest.raises(ValueError):
        supervisor_command(
            ["python", "train.py"], nodes=2, workers_per_node=4, config=NvrxConfig(), environment=environment
        )


@pytest.mark.parametrize("settings", [{"max_restarts": 0}, {"rendezvous_port": 65536}, {"rendezvous_timeout": 0}])
def test_restart_settings_reject_invalid_values(settings: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        NvrxConfig(**settings)


@pytest.mark.parametrize(("nodes", "segment_size"), [(4, 0), (3, 2)])
def test_command_rejects_incomplete_segments(nodes: int, segment_size: int) -> None:
    with pytest.raises(ValueError, match="segment size"):
        NvrxConfig().wrap_command("python train.py", nodes=nodes, workers_per_node=4, segment_size=segment_size)


def test_worker_exec_preserves_pid_ranks_and_failure_status(tmp_path: Path) -> None:
    result_path = tmp_path / "worker.json"
    environment = {
        **os.environ,
        "RANK": "7",
        "WORLD_SIZE": "8",
        "LOCAL_RANK": "3",
        "LOCAL_WORLD_SIZE": "4",
        "SLURM_PROCID": "1",
        "SLURM_LOCALID": "0",
        "TORCHELASTIC_RESTART_COUNT": "1",
        "TRITON_CACHE_DIR": str(tmp_path / "cache"),
    }
    code = (
        "import json,os,sys; "
        "env={key:os.environ[key] for key in ('RANK','WORLD_SIZE','LOCAL_RANK','TRITON_CACHE_DIR')}; "
        "json.dump({'pid':os.getpid(),'env':env},open(sys.argv[1],'w')); sys.exit(17)"
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "cosmos_framework.runtime.launch.nvrx_runtime",
            "--worker",
            "--",
            sys.executable,
            "-c",
            code,
            str(result_path),
        ],
        env=environment,
    )
    assert process.wait(timeout=15) == 17
    result = json.loads(result_path.read_text())
    assert result["pid"] == process.pid
    assert {key: result["env"][key] for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK")} == {
        "RANK": "7",
        "WORLD_SIZE": "8",
        "LOCAL_RANK": "3",
    }
    assert Path(result["env"]["TRITON_CACHE_DIR"]).parent == tmp_path / "cache"
    next_attempt = worker_environment({**environment, "TORCHELASTIC_RESTART_COUNT": "2"})
    assert next_attempt["TRITON_CACHE_DIR"] == result["env"]["TRITON_CACHE_DIR"]
    other_worker = worker_environment({**environment, "LOCAL_RANK": "2"})
    assert other_worker["TRITON_CACHE_DIR"] != next_attempt["TRITON_CACHE_DIR"]

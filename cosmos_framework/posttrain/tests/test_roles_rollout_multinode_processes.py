# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Multi-node vLLM MP supervisor: per-replica command identity and node-local child ownership."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import IO

import pytest

from cosmos_framework.posttrain.roles.rollout.serving import processes, tp_ranks
from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig, runtime_topology
from cosmos_framework.posttrain.roles.rollout.serving.runtime import patch_vllm
from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir
from cosmos_framework.posttrain.tests.helpers.agent_service import service_config

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_HEADS = ["192.0.2.1", "192.0.2.2"]


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    with agent_run_dir() as root:
        config = service_config(root, replicas=len(_HEADS))
        payload = json.loads(config.read_text())
        payload["proxy"].update(revision="main", advertise_interface="lo")
        payload["runtime"].update(
            tensor_parallel_size=4,
            nodes_per_replica=2,
            weight_updates=True,
            engine_arguments=["--distributed-timeout-seconds=120"],
        )
        config.write_text(json.dumps(payload))
        private = root / "serving" / "private"
        private.mkdir(parents=True)
        (private / "backend.token").write_text("token")
        monkeypatch.setattr(patch_vllm, "apply_patch", lambda **_: True)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,2")
        monkeypatch.setenv("TMPDIR", str(root / "scratch"))
        monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
        monkeypatch.setenv("VLLM_DP_SIZE", "2")
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", str(root / "shared"))
        yield config


@pytest.mark.parametrize("nodes,width,verbose", [(2, 2, False), (4, 4, True)])
def test_replica_nodes_share_rendezvous_and_seed_but_isolate_children(
    service: Path, monkeypatch: pytest.MonkeyPatch, nodes: int, width: int, verbose: bool
) -> None:
    payload = json.loads(service.read_text())
    payload["runtime"].update(nodes_per_replica=nodes, tensor_parallel_size=nodes * width)
    monkeypatch.delenv("VLLM_LOGGING_LEVEL", raising=False)
    if verbose:
        payload["runtime"]["engine_environment"] = {"VLLM_LOGGING_LEVEL": "INFO"}
        payload["runtime"]["engine_arguments"].append("--uvicorn_log_level=info")
    service.write_text(json.dumps(payload))
    # Use the real CLI, stdin watch and child reaper. A failing child ends startup before any network access.
    started: list[tuple[list[str], dict[str, str], subprocess.Popen]] = []
    popen = subprocess.Popen

    def launch(command: list[str], *, env: dict[str, str], stdout: IO[str], stderr: int) -> subprocess.Popen:
        child = popen([sys.executable, "-c", "raise SystemExit(7)"], env=env, stdout=stdout, stderr=stderr)
        child.wait(timeout=10)
        started.append((command, env, child))
        return child

    monkeypatch.setattr(processes.subprocess, "Popen", launch)
    payload = json.loads(service.read_text())
    payload["runtime"].update(return_routed_experts=True, max_num_seqs=37, load_format="dummy" if verbose else "auto")
    supported = width == 4
    # Exercise both old-image compatibility and strict verification on every node.
    method = "block" if supported else "standard"
    payload["runtime"]["engine_arguments"].extend(
        ["--speculative-config", json.dumps({"method": "dspark", "rejection-sample-method": method})]
    )

    def check_image(*, check: bool, require_r3_snapshot: bool, require_block_verification: bool) -> bool:
        assert check and not require_r3_snapshot
        assert require_block_verification is (method == "block")
        return supported

    monkeypatch.setattr(patch_vllm, "apply_patch", check_image)
    payload["proxy"]["multi_turn_session_routing"] = "least_load"
    service.write_text(json.dumps(payload))
    monkeypatch.setenv("POSTTRAIN_R3_NUMA", "1")
    runtime = RuntimeConfig(**payload["runtime"])
    output = service.parent / "serving"
    seed = 37
    master_ports = (29513, 29517)
    parent, stdin = socket.socketpair()
    with parent, stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        for replica, head in enumerate(_HEADS):
            for node in range(runtime.nodes_per_replica):
                local_ip = f"192.0.2.{10 * node + replica + 1}" if node else head
                gpu_ids = ",".join(str(j) for j in ((3, 1, 2, 0) if node else (5, 2, 1, 4))[:width])
                monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu_ids)
                monkeypatch.setattr(
                    sys,
                    "argv",
                    [
                        "processes",
                        f"--config={service}",
                        f"--hosts={json.dumps(_HEADS)}",
                        f"--rank={replica}",
                        "--launch-id=launch",
                        f"--engine-seed={seed}",
                        f"--node-rank={node}",
                        f"--master-port={master_ports[replica]}",
                        f"--node-ip={local_ip}",
                    ],
                )
                with pytest.raises(RuntimeError, match="returncode=7"):
                    processes.main()
                command, env, child = started[-1]
                assert env["VLLM_LOGGING_LEVEL"] == ("INFO" if verbose else "WARNING")
                if verbose:
                    assert "--uvicorn_log_level=info" in command and "--uvicorn-log-level" not in command
                elif node:
                    assert "--uvicorn-log-level" not in command
                else:
                    assert command[command.index("--uvicorn-log-level") + 1] == "warning"
                assert env["POSTTRAIN_R3_TARGET_GROUP"] == env["POSTTRAIN_R3_SKIP_DECODE"] == str(int(supported))
                assert env["POSTTRAIN_R3_NUMA"] == "0"
                assert command[command.index("--max-num-seqs") + 1] == "37"
                for option, value in {
                    "--distributed-executor-backend": "mp",
                    "--nnodes": str(runtime.nodes_per_replica),
                    "--node-rank": str(node),
                    "--master-addr": head,
                    "--master-port": str(master_ports[replica]),
                    "--tensor-parallel-size": str(runtime.tensor_parallel_size),
                    "--seed": str(seed + replica),
                }.items():
                    assert command.count(option) == 1 and command[command.index(option) + 1] == value
                assert env["VLLM_HOST_IP"] == local_ip and env["CUDA_VISIBLE_DEVICES"] == gpu_ids
                assert "VLLM_DP_SIZE" not in env and "--distributed-timeout-seconds=120" in command
                assert "--weight-transfer-config" in command and "--worker-extension-cls" in command
                label = f"{replica}-node-{node}" if node else str(replica)
                receipt = json.loads((output / f"node-{label}.json").read_text())
                assert receipt["node_rank"] == node and receipt["launch_id"] == "launch"
                (worker,) = receipt["workers"]
                assert worker["replica"] == replica and worker["pid"] == child.pid
                assert worker["gpu_ids"] == gpu_ids.split(",")
                if node:
                    assert "--headless" in command and "url" not in worker
                    assert not {"--api-server-count", "--host", "--port"}.intersection(command)
                else:
                    assert "--headless" not in command
                    assert command[command.index("--port") + 1] == str(runtime.engine_port + replica)
                    assert worker["url"] == f"http://{head}:{runtime.engine_port + replica}"
                assert (output / f"engine-{label}.log").exists()
                assert json.loads((output / f"node-{label}-exit.json").read_text())["returncodes"] == [7]
                assert not Path(env["VLLM_RPC_BASE_PATH"]).exists()
    resolved = json.loads((output / "resolved-serving.json").read_text())
    assert resolved["speculative_draft_unloaded"] is (runtime.load_format == "dummy")
    assert not (output / "service-ready.json").exists()
    assert len(started) == runtime.replicas * runtime.nodes_per_replica
    for key in ("TMPDIR", "HF_HOME", "XDG_CACHE_HOME", "VLLM_CACHE_ROOT", "TRITON_HOME", "VLLM_RPC_BASE_PATH"):
        assert len({env[key] for _, env, _ in started}) == len(started)


@pytest.mark.parametrize(("configured", "expected"), [pytest.param(None, "off"), pytest.param("check", "check")])
def test_every_node_of_a_replica_runs_the_configured_rank_exchange(
    service: Path, monkeypatch: pytest.MonkeyPatch, configured: str | None, expected: str
) -> None:
    """A rank in another exchange mode than its peers would leave them waiting in a broadcast: each node's engine
    gets the mode the shared configuration resolves, whatever that node's own environment holds."""
    payload = json.loads(service.read_text())
    if configured is not None:
        payload["runtime"]["engine_environment"] = {tp_ranks.ENVIRONMENT: configured}
    service.write_text(json.dumps(payload))
    modes: list[str] = []
    popen = subprocess.Popen

    def launch(command: list[str], *, env: dict[str, str], stdout: IO[str], stderr: int) -> subprocess.Popen:
        modes.append(env[tp_ranks.ENVIRONMENT])
        if configured is not None:
            assert "--worker-extension-cls" in command
            assert env["VLLM_USE_V2_MODEL_RUNNER"] == "1"
        child = popen([sys.executable, "-c", "raise SystemExit(7)"], env=env, stdout=stdout, stderr=stderr)
        child.wait(timeout=10)
        return child

    monkeypatch.setattr(processes.subprocess, "Popen", launch)
    parent, stdin = socket.socketpair()
    with parent, stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        for node, inherited in enumerate(("on", None)):
            monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", str(node))
            if inherited is None:
                monkeypatch.delenv(tp_ranks.ENVIRONMENT, raising=False)
            else:
                monkeypatch.setenv(tp_ranks.ENVIRONMENT, inherited)
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "processes",
                    f"--config={service}",
                    f"--hosts={json.dumps(_HEADS)}",
                    "--rank=0",
                    "--launch-id=launch",
                    f"--node-rank={node}",
                    "--master-port=29513",
                    f"--node-ip={'192.0.2.11' if node else _HEADS[0]}",
                ],
            )
            with pytest.raises(RuntimeError, match="returncode=7"):
                processes.main()
    assert modes == [expected, expected]

    if configured is not None:
        runtime = payload["runtime"]
        for settings, error in (
            ({"engine_environment": {tp_ranks.ENVIRONMENT: "invalid"}}, "must be one of"),
            ({"engine_environment": {tp_ranks.ENVIRONMENT: "check", "VLLM_USE_V2_MODEL_RUNNER": "0"}}, "VLLM_USE_V2"),
            ({"weight_updates": False}, "weight_updates"),
        ):
            candidate = {**runtime, **settings}
            with pytest.raises(ValueError, match=error):
                runtime_topology(candidate)
            with pytest.raises(ValueError, match=error):
                RuntimeConfig(**candidate)
        # TP1 has no peer and does not require a worker extension.
        runtime.update(tensor_parallel_size=1, nodes_per_replica=1, weight_updates=False)
        assert processes.rank_exchange_environment(RuntimeConfig(**runtime)) == {tp_ranks.ENVIRONMENT: "off"}


@pytest.mark.parametrize(
    "flag",
    [
        "--nnodes=3",
        "-n2",
        "-r=1",
        "--node_rank=0",
        "--master_addr=x",
        "--master-port=80",
        "--distributed-executor-backend=ray",
        "--distributed-exec=ray",
        "-tp=1",
        "-pp=2",
        "-dp=2",
        "--data-parallel-rank=1",
        "--device_ids=0",
        "--headless",
        "--api_server_count=1",
        "-asc=1",
        "--config=override.yaml",
    ],
)
def test_passthrough_cannot_change_mp_topology(service: Path, flag: str, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.loads(service.read_text())
    payload["runtime"]["engine_arguments"] = [flag]
    service.write_text(json.dumps(payload))
    monkeypatch.setattr(processes.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected child"))
    node = 0 if flag == "--headless" else 1
    with pytest.raises(ValueError, match="runtime.engine_arguments"):
        asyncio.run(
            processes.run_node(
                str(service),
                _HEADS,
                1,
                "launch",
                node_rank=node,
                master_port=29513,
                node_ip="192.0.2.12" if node else _HEADS[1],
            )
        )


@pytest.mark.parametrize("key", ["VLLM_HOST_IP", "VLLM_DP_RANK", "VLLM_RPC_BASE_PATH", "CUDA_VISIBLE_DEVICES"])
def test_passthrough_cannot_change_mp_environment(service: Path, key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.loads(service.read_text())
    payload["runtime"]["engine_environment"] = {key: "override"}
    service.write_text(json.dumps(payload))
    monkeypatch.setattr(processes.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected child"))
    with pytest.raises(ValueError, match=key):
        asyncio.run(
            processes.run_node(str(service), _HEADS, 1, "launch", node_rank=1, master_port=29513, node_ip="192.0.2.12")
        )


@pytest.mark.parametrize(
    ("hosts", "node", "port", "ip", "error"),
    [
        (_HEADS[:1], 1, 29513, "192.0.2.11", "--hosts"),
        (_HEADS, None, 29513, "192.0.2.11", "--node-rank"),
        (_HEADS, 2, 29513, "192.0.2.11", "--node-rank"),
        (_HEADS, 1, 0, "192.0.2.11", "--master-port"),
        (_HEADS, 1, 29513, None, "--node-ip"),
    ],
)
def test_incomplete_mp_launch_starts_nothing(
    service: Path,
    hosts: list[str],
    node: int | None,
    port: int,
    ip: str | None,
    error: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(processes.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected child"))
    with pytest.raises(ValueError, match=error):
        asyncio.run(processes.run_node(str(service), hosts, 0, "launch", node_rank=node, master_port=port, node_ip=ip))

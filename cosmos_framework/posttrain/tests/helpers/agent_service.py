# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Real child-process fixture at the serving supervisor boundary; no model is loaded."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import pytest

from cosmos_framework.posttrain.checkpoint.io import atomic_write_json
from cosmos_framework.posttrain.config.build import REPLICA_INDEX_ENV
from cosmos_framework.posttrain.roles.rollout import agent
from cosmos_framework.posttrain.roles.rollout.agent import AgentRolloutRole
from cosmos_framework.posttrain.roles.rollout.serving.config import ServiceHandle, ServiceReadiness
from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir


def service_config(root: Path, replicas: int = 1) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "image.sqsh").touch()
    (root / "model").mkdir(exist_ok=True)
    path = root / "service.json"
    path.write_text(
        json.dumps(
            {
                "proxy": {"model": "fixture-model", "output_dir": str(root / "serving")},
                "runtime": {"image": str(root / "image.sqsh"), "model_path": str(root / "model"), "replicas": replicas},
            }
        )
    )
    return path


def publish_record(role: AgentRolloutRole, record: dict) -> None:
    process = role.process
    assert process is not None and process.stdin is not None
    process.stdin.write((json.dumps(record) + "\n").encode())
    process.stdin.flush()
    path = role.output / "service-ready.json"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if path.exists() and json.loads(path.read_text()) == record:
            return
        assert process.poll() is None, "fixture supervisor exited before publication"
        time.sleep(0.01)
    pytest.fail("fixture supervisor did not publish readiness")


@contextmanager
def owned_role(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, publish: bool = True
) -> Iterator[tuple[AgentRolloutRole, dict]]:
    config = service_config(root)
    original_popen = subprocess.Popen

    def launch(command: list[str], **kwargs: object) -> subprocess.Popen:
        # Keep Role.start/close and a real process group; replace only the expensive Engine supervisor.
        assert command[1:3] == ["-m", "cosmos_framework.posttrain.roles.rollout.serving.processes"]
        return original_popen([command[0], "-m", __name__, *command[3:]], **kwargs)

    # Serving refuses a TMPDIR under /tmp, where pytest's tmp_path lives on CI.
    with monkeypatch.context() as patch, agent_run_dir() as scratch:
        patch.setenv(REPLICA_INDEX_ENV, "0")
        patch.setenv("CUDA_VISIBLE_DEVICES", "0")
        patch.setenv("TMPDIR", str(scratch))
        patch.setattr(agent.subprocess, "Popen", launch)
        role = AgentRolloutRole(str(config))
        launch_id = uuid4().hex
        connection = ServiceHandle(
            "http://unused.invalid",
            str(role.output / "private/admin.token"),
            "fixture-model",
            str(role.output / "service-ready.json"),
            "http://unused.invalid",
        )
        record = asdict(ServiceReadiness(launch_id, connection))
        try:
            role.prepare_service(launch_id)
            role.start([role.describe_worker()])
            if publish:
                publish_record(role, record)
                assert role.is_ready()
            yield role, record
        finally:
            role.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--hosts", required=True)
    parser.add_argument("--rank", required=True)
    parser.add_argument("--launch-id", required=True)
    parser.add_argument("--master-port", type=int)
    parser.add_argument("--node-rank", type=int)
    parser.add_argument("--node-ip")
    args = parser.parse_args()
    output = Path(json.loads(Path(args.config).read_text())["proxy"]["output_dir"])
    for line in sys.stdin:
        atomic_write_json(str(output / "service-ready.json"), json.loads(line))


if __name__ == "__main__":
    main()

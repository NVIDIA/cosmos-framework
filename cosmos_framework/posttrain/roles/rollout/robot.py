# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Ray-owned robot serving process; external model code stays in its deployment environment."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from cosmos_framework.posttrain.roles.rollout.serving.placement import (
    _DISTRIBUTED_ENV,
    AgentWorkerEndpoint,
    _replica_rank,
)
from cosmos_framework.posttrain.roles.rollout.serving.policy_backend import probe_service
from cosmos_framework.posttrain.roles.rollout.serving.policy_config import RobotServiceHandle, RobotServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.processes import stop_process_group


class PolicyRolloutRole:
    def __init__(self, config_path: str, directory: str) -> None:
        self.config_path = config_path
        self.config = RobotServingConfig.load(config_path)
        self.directory = Path(directory)
        self.rank = _replica_rank(self.config.gpus)
        self.process: subprocess.Popen | None = None
        self.connection: RobotServiceHandle | None = None
        self.endpoint = ""
        self.log = None

    def describe_worker(self) -> AgentWorkerEndpoint:
        ids = tuple(value for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if value)
        if len(ids) != 1:
            raise ValueError("Each serving rank must reserve exactly one Ray GPU")
        import ray

        address = ray.util.get_node_ip_address()
        return AgentWorkerEndpoint(0, self.rank, socket.gethostname(), ids, f"http://{address}:{self.config.port}")

    def start(self, workers: list[AgentWorkerEndpoint]) -> None:
        if [w.rank for w in workers] != list(range(self.config.gpus)) or len({w.hostname for w in workers}) != 1:
            raise ValueError("Robot policy ranks must cover one node-local GPU group")
        if workers[self.rank] != self.describe_worker():
            raise ValueError("Serving GPU assignment changed")
        self.endpoint = (self.config.advertised_endpoint or workers[0].url).rstrip("/")
        if self.rank != 0:
            return
        if self.process is not None:
            raise RuntimeError("Policy process already started")
        self.directory.mkdir(parents=True, mode=0o700, exist_ok=False)
        environment = {
            key: value
            for key, value in os.environ.items()
            if key not in (*_DISTRIBUTED_ENV, "LEPTON_WORKSPACE_TOKEN", "HARBOR_GCS_CREDENTIALS")
        }
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(w.gpu_ids[0] for w in workers)
        self.log = (self.directory / "serving.log").open("ab")
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "cosmos_framework.posttrain.roles.rollout.serving.processes",
                "--config",
                self.config_path,
                "--hosts",
                json.dumps([self.endpoint]),
                "--rank",
                "0",
                "--launch-id",
                self.directory.name,
                "--policy-directory",
                str(self.directory),
            ],
            cwd=str(Path(__file__).resolve().parents[4]),
            env=environment,
            stdin=subprocess.PIPE,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def is_ready(self) -> bool:
        if self.rank == 0 and (self.process is None or self.process.poll() is not None):
            raise RuntimeError(f"Robot serving exited; inspect {self.directory / 'serving.log'}")
        try:
            self.connection = probe_service(self.config, self.directory, self.endpoint)
        except urllib.error.HTTPError as error:
            if error.code in {502, 503, 504}:
                return False
            raise RuntimeError(f"Policy readiness returned HTTP {error.code}") from error
        except (FileNotFoundError, urllib.error.URLError, TimeoutError, ConnectionError):
            return False
        return True

    def serving_connection(self) -> RobotServiceHandle:
        if self.connection is None:
            raise RuntimeError("Robot policy is not ready")
        if self.rank == 0 and (self.process is None or self.process.poll() is not None):
            raise RuntimeError("Robot policy process exited")
        return self.connection

    def close(self) -> None:
        try:
            if self.process is not None:
                stop_process_group(self.process, eof_grace=self.config.shutdown_timeout, term_grace=30)
                self.process = None
        finally:
            if self.log is not None:
                self.log.close()
                self.log = None
            if self.rank == 0:
                (self.directory / "token").unlink(missing_ok=True)
                (self.directory / "backend/token").unlink(missing_ok=True)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Policy serving configuration and service handles; no evaluation dependencies."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from cosmos_framework.posttrain.config.model import ServingTopology


@dataclass(frozen=True)
class RobotServiceHandle:
    protocol: str
    endpoint: str
    directory: str
    identity: str

    def __post_init__(self) -> None:
        if self.protocol not in {"yang", "robodojo_frozen", "model"}:
            raise ValueError("Unknown robot policy protocol")
        parsed = urlsplit(self.endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Policy endpoint must be an HTTP(S) service address without credentials")
        if not Path(self.directory).is_absolute() or not self.identity:
            raise ValueError("Policy connection requires an absolute shared directory and model identity")


@dataclass(frozen=True)
class RobotServingConfig:
    """An externally installed serving command owned by one node-local Ray GPU group.

    Command/env substitutions: {host}, {port}, {output_dir}, {token_file}, {identity}. The command
    must publish binding.json and (for Yangyang) model-contract.json in output_dir.
    Explicit topology derives total gpus and enables {replicas}/{gpus_per_replica}
    command substitutions. {gpus} always names the total allocation.
    Model implementation and checkpoint installation remain deployment responsibilities.
    The command selects the engine; protocol selects its wire. Torch serving requires
    no vLLM/Omni installation, and no engine is implicitly selected or substituted.
    """

    command: tuple[str, ...]
    cwd: str
    protocol: str
    identity: str
    gpus: int = 1
    worker_resource: str | None = None
    port: int = 18080
    backend_port: int = 8080
    advertised_endpoint: str | None = None
    request_timeout: float = 900
    max_body_bytes: int = 64 << 20
    env: dict[str, str] = field(default_factory=dict)
    startup_timeout: float = 1800
    shutdown_timeout: float = 1250
    topology: ServingTopology | None = None

    def __post_init__(self) -> None:
        if self.topology is not None and not isinstance(self.topology, ServingTopology):
            raise TypeError("topology must be a ServingTopology")
        if self.topology is not None:
            self.topology.validate_devices(self.gpus)
        if self.worker_resource is not None and (
            not self.worker_resource.isidentifier()
            or self.worker_resource in {"CPU", "GPU", "memory", "object_store_memory"}
        ):
            raise ValueError("worker_resource must name a custom GPU worker capability")
        if not self.command or not all(isinstance(s, str) and s for s in self.command):
            raise ValueError("serving.command must be a nonempty argv")
        if not Path(self.command[0]).is_absolute() or not Path(self.cwd).is_absolute():
            raise ValueError("Serving interpreter and cwd must be absolute")
        if self.protocol not in {"yang", "robodojo_frozen", "model"} or not self.identity:
            raise ValueError("Serving requires a supported protocol and pinned identity")
        if type(self.gpus) is not int or self.gpus < 1 or type(self.port) is not int or not 0 < self.port < 65536:
            raise ValueError("Serving requires positive GPU count and valid port")
        if type(self.backend_port) is not int or not 0 < self.backend_port < 65536 or self.backend_port == self.port:
            raise ValueError("Backend and proxy ports must be valid and distinct")
        if self.advertised_endpoint is not None:
            parsed = urlsplit(self.advertised_endpoint)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
                or parsed.path not in {"", "/"}
            ):
                raise ValueError("advertised_endpoint must be an HTTP(S) origin without credentials")
            _ = parsed.port
        if type(self.max_body_bytes) is not int or self.max_body_bytes < 1:
            raise ValueError("max_body_bytes must be positive")
        for value in (self.startup_timeout, self.shutdown_timeout, self.request_timeout):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Serving timeouts must be finite and positive")
        if not all(isinstance(k, str) and k.isidentifier() and isinstance(v, str) for k, v in self.env.items()):
            raise ValueError("Serving env must map environment names to strings")
        if set(self.env) & {
            "CUDA_VISIBLE_DEVICES",
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "MASTER_ADDR",
            "MASTER_PORT",
            "LEPTON_WORKSPACE_TOKEN",
            "HARBOR_GCS_CREDENTIALS",
        }:
            raise ValueError("Serving GPU assignment and distributed environment are owned by Ray")

    @classmethod
    def load(cls, path: str | Path) -> RobotServingConfig:
        value = json.loads(Path(path).read_text())
        value["command"] = tuple(value["command"])
        if value.get("topology") is not None:
            value["topology"] = ServingTopology(**value["topology"])
            value.setdefault("gpus", value["topology"].gpus)
        return cls(**value)

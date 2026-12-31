# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Configuration and readiness handle contracts for `posttrain.storage` (backed by `transfer_queue`)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

STORAGE_HANDLE_ENV = "POSTTRAIN_STORAGE_HANDLE"


def validate_backend(backend: str) -> None:
    if backend != "SimpleStorage":
        raise ValueError(
            f"Unsupported storage.backend {backend!r}. Use SimpleStorage or disable tq_trajectory for native files."
        )


def _check_sft_limit(limit: int) -> None:
    if type(limit) is not int or limit < 0:
        raise ValueError("storage.sft_max_bytes must be a nonnegative integer")


def storage_options(settings: dict[str, Any] | None) -> dict[str, Any]:
    """Validate service options before launching workers. Paths are supplied by the launch."""
    opts = {} if settings is None else settings
    allowed = {"backend", "shards_per_node", "startup_timeout", "sft_max_bytes"}
    if not isinstance(opts, dict):
        raise ValueError("Expected storage options to be an object")
    if "backend" in opts:
        validate_backend(opts["backend"])
    if "sft_max_bytes" in opts:
        _check_sft_limit(opts["sft_max_bytes"])
    if unknown := opts.keys() - allowed:
        raise ValueError(f"Unknown storage options: {sorted(unknown)}")
    return opts


@dataclass(frozen=True)
class StorageConfig:
    """Cluster-wide configuration for the owned multi-node `TransferQueue` Storage Service."""

    output_dir: str
    token_file: str
    backend: str = "SimpleStorage"
    router_host: str = "0.0.0.0"
    router_port: int = 0
    shards_per_node: int = 2
    startup_timeout: float = 120.0
    sft_max_bytes: int | None = None  # Set at startup from TQ node allocations. Explicit zero is unlimited.

    def __post_init__(self) -> None:
        validate_backend(self.backend)
        if self.sft_max_bytes is not None:
            _check_sft_limit(self.sft_max_bytes)
        if not self.output_dir or not Path(self.output_dir).is_absolute():
            raise ValueError(f"storage.output_dir must be an absolute path, got {self.output_dir!r}")
        if not self.token_file or not Path(self.token_file).is_absolute():
            raise ValueError(f"storage.token_file must be an absolute path, got {self.token_file!r}")
        if type(self.shards_per_node) is not int or self.shards_per_node < 1:
            raise ValueError("shards_per_node must be an integer >= 1")
        if self.router_port < 0 or self.router_port > 65535:
            raise ValueError(f"Invalid router_port: {self.router_port}")
        if self.startup_timeout <= 0:
            raise ValueError("Storage startup_timeout must be positive")

    def sft_limit(self, node_memory_bytes: list[int]) -> int:
        """One global budget, computed once per launch after all TQ nodes have joined."""
        if self.sft_max_bytes is not None:
            return self.sft_max_bytes
        return max(1, sum(node_memory_bytes) // 1000)

    @classmethod
    def for_launch(cls, directory: Path, secret: Path, settings: dict[str, Any] | None = None) -> StorageConfig:
        """The launch owns its runtime directory and authentication token."""
        options = dict(storage_options(settings))
        if "sft_max_bytes" not in options and (value := os.environ.get("POSTTRAIN_TQ_SFT_MAX_BYTES")):
            try:
                options["sft_max_bytes"] = int(value)
            except ValueError as error:
                raise ValueError("POSTTRAIN_TQ_SFT_MAX_BYTES must be a nonnegative integer") from error
        return cls(output_dir=str(directory), token_file=str(secret), **options)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StorageConfig:
        return cls(**payload)


@dataclass(frozen=True)
class StorageHandle:
    """Connection handle published by Node 0's `StorageRouter` once all TQ workers pass health checks."""

    router_url: str
    token_file: str
    backend: str
    ready_file: str
    launch_id: str

    def __post_init__(self) -> None:
        validate_backend(self.backend)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_ready_file(cls, ready_path: str | Path) -> StorageHandle:
        return cls(**json.loads(Path(ready_path).read_bytes())["connection"])

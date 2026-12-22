# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Supervise a policy backend and rollout proxy in one run-owned process group."""

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

import uvicorn

from cosmos_framework.posttrain.checkpoint.io import atomic_write_json
from cosmos_framework.posttrain.roles.rollout.serving.policy import PolicyProxyConfig
from cosmos_framework.posttrain.roles.rollout.serving.policy_backend import probe_service, substitute
from cosmos_framework.posttrain.roles.rollout.serving.policy_config import RobotServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.processes import _secret, stop_process_group
from cosmos_framework.posttrain.roles.rollout.serving.proxy import create_app


async def run_policy(config_path: str, directory: str, endpoint: str, *, watch_stdin: bool = True) -> None:
    config = RobotServingConfig.load(config_path)
    if config.topology is not None:
        config.topology.validate_devices(len([v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v]))
    root = Path(directory)
    private = root / "backend"
    private.mkdir(mode=0o700, parents=True, exist_ok=False)
    _secret(root / "token")
    _secret(private / "token")
    backend_url = f"http://127.0.0.1:{config.backend_port}"
    variables = {
        "gpus": str(config.gpus),
        "host": "127.0.0.1",
        "port": str(config.backend_port),
        "identity": config.identity,
        "output_dir": str(private),
        "token_file": str(private / "token"),
    }
    if config.topology is not None:
        variables.update(replicas=str(config.topology.replicas), gpus_per_replica=str(config.topology.gpus_per_replica))
    environment = {k: v for k, v in os.environ.items() if k not in {"LEPTON_WORKSPACE_TOKEN", "HARBOR_GCS_CREDENTIALS"}}
    environment.update({k: substitute(v, variables) for k, v in config.env.items()})
    if config.protocol == "robodojo_frozen":
        atomic_write_json(
            str(private / "binding.json"), {"frozen_endpoint": backend_url, "checkpoint": config.identity}
        )
    current, loop = asyncio.current_task(), asyncio.get_running_loop()

    def parent_closed():
        if not os.read(sys.stdin.fileno(), 1):
            loop.remove_reader(sys.stdin.fileno())
            current.cancel()

    if watch_stdin:
        loop.add_reader(sys.stdin.fileno(), parent_closed)
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, current.cancel)
    process = None
    serving = None
    try:
        with (private / "backend.log").open("ab") as log:
            process = subprocess.Popen(
                [substitute(v, variables) for v in config.command],
                cwd=config.cwd,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = time.monotonic() + config.startup_timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"Policy backend exited {process.returncode}")
                try:
                    await asyncio.to_thread(probe_service, config, private, backend_url)
                    break
                except urllib.error.HTTPError:
                    raise
                except (FileNotFoundError, urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Policy backend did not become ready")
                    await asyncio.sleep(1)
            proxy_config = PolicyProxyConfig(
                config.protocol,
                backend_url,
                str(root / "token"),
                str(private / "token"),
                config.identity,
                config.request_timeout,
                config.max_body_bytes,
            )
            server = uvicorn.Server(
                uvicorn.Config(
                    create_app(proxy_config),
                    host="0.0.0.0",
                    port=config.port,
                    log_level="info",
                    ws_max_size=config.max_body_bytes,
                )
            )
            # The supervisor owns signals; uvicorn must not replace EOF/SIGTERM cleanup.
            from contextlib import nullcontext

            server.capture_signals = nullcontext
            serving = asyncio.create_task(server.serve())
            while not server.started:
                if serving.done():
                    await serving
                    raise RuntimeError("Policy proxy exited before readiness")
                if process.poll() is not None:
                    raise RuntimeError("Policy backend exited during proxy startup")
                await asyncio.sleep(0.05)
            binding = json.loads((private / "binding.json").read_text())
            binding["frozen_endpoint" if config.protocol == "robodojo_frozen" else "endpoint"] = endpoint
            if config.protocol == "model":
                binding["replica_id"] = socket.gethostname()
                binding["max_body_bytes"] = config.max_body_bytes
                binding["transport"] = "http-msgpack"
            if config.protocol == "yang":
                shutil.copyfile(private / "model-contract.json", root / "model-contract.json")
            atomic_write_json(str(root / "binding.json"), binding)
            atomic_write_json(
                str(root / "proxy.json"), {"protocol": config.protocol, "endpoint": endpoint, "model": config.identity}
            )
            while not serving.done():
                if process.poll() is not None:
                    raise RuntimeError(f"Policy backend exited {process.returncode}")
                await asyncio.sleep(0.25)
            await serving
    finally:
        if watch_stdin:
            loop.remove_reader(sys.stdin.fileno())
        if serving is not None:
            server.should_exit = True
            _, pending = await asyncio.wait({serving}, timeout=10)
            if pending:
                serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)
        try:
            if process is not None:
                await asyncio.to_thread(stop_process_group, process, eof_grace=0, term_grace=30)
        finally:
            for path in (root / "token", private / "token", root / "binding.json"):
                path.unlink(missing_ok=True)

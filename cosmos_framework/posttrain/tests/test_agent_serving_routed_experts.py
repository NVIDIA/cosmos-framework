# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``runtime.return_routed_experts`` starts every engine returning routed experts and the Proxy recording them; a
service without it builds its engines and Proxy as before."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving import processes
from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig
from cosmos_framework.posttrain.roles.rollout.serving.runtime import patch_vllm
from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

FLAG = "--enable-return-routed-experts"


def _start(monkeypatch: pytest.MonkeyPatch, root: Path, **runtime: object) -> tuple[list[list[str]], dict]:
    """The engine commands ``run_node`` starts and the serving configuration it resolves; each stand-in engine
    exits at once, which ends the node's startup before the router."""
    (root / "image.sqsh").touch()
    (root / "model").mkdir()
    output = root / "serving"
    (output / "private").mkdir(parents=True)
    (output / "private" / "backend.token").write_text("token\n")
    config = root / "service.json"
    config.write_text(
        json.dumps(
            {
                "proxy": {"model": "fixture-model", "revision": "main", "output_dir": str(output)},
                "runtime": {"image": str(root / "image.sqsh"), "model_path": str(root / "model"), **runtime},
            }
        )
    )
    started: list[list[str]] = []
    original_popen = subprocess.Popen

    def launch(command: list[str], **kwargs: object) -> subprocess.Popen:
        started.append(list(command))
        return original_popen([sys.executable, "-c", "pass"], stdout=kwargs["stdout"], stderr=kwargs["stderr"])

    monkeypatch.setattr(patch_vllm, "apply_patch", lambda **_: None)
    monkeypatch.setattr(processes.subprocess, "Popen", launch)
    # The simulated two-engine node has its own network and CPU allocation.
    monkeypatch.setattr(processes, "interface_ipv4", lambda _: "127.0.0.1")
    monkeypatch.setattr(processes.os, "sched_getaffinity", lambda _: {0, 1, 2, 3}, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("TMPDIR", str(root / "tmp"))
    with pytest.raises(RuntimeError, match="exited during startup"):
        asyncio.run(processes.run_node(str(config), ["node-a"], 0, "launch"))
    return started, json.loads((output / "resolved-serving.json").read_text())


@pytest.mark.parametrize("returns", [False, True])
def test_the_service_returns_and_records_routed_experts_only_when_asked(
    monkeypatch: pytest.MonkeyPatch, returns: bool
) -> None:
    with agent_run_dir() as root:
        runtime = {"replicas": 2, **({"return_routed_experts": True} if returns else {})}
        commands, serving = _start(monkeypatch, root, **runtime)
    assert len(commands) == 2 and all((FLAG in command) is returns for command in commands)
    assert serving["routed_experts"] is returns


def test_return_routed_experts_is_a_bool() -> None:
    with pytest.raises(ValueError, match="runtime.return_routed_experts must be a bool"):
        RuntimeConfig(image="/image.sqsh", model_path="/model", return_routed_experts="yes")

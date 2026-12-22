# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A training run seeds its serving engines: engine ``i`` of the service samples with the run's seed + ``i``, so
the attempts of one group spread over fresh engines do not repeat one sequence. A service started without that
seed (an evaluation-only run) builds its engine commands as before. Training engines (weight updates) also record
processed logprobs, the distribution they sample (``serving/sampling.py``)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import pytest

from cosmos_framework.posttrain.config.build import REPLICA_INDEX_ENV
from cosmos_framework.posttrain.roles.rollout import agent
from cosmos_framework.posttrain.roles.rollout.agent import AgentRolloutRole
from cosmos_framework.posttrain.roles.rollout.serving import processes
from cosmos_framework.posttrain.roles.rollout.serving.runtime import patch_vllm
from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _service(root: Path, **runtime: object) -> Path:
    (root / "image.sqsh").touch()
    (root / "model").mkdir()
    output = root / "serving"
    (output / "private").mkdir(parents=True)
    (output / "private" / "backend.token").write_text("token\n")
    path = root / "service.json"
    path.write_text(
        json.dumps(
            {
                # Rank 0 reads its advertised interface before any engine starts; loopback exists everywhere.
                "proxy": {
                    "model": "fixture-model",
                    "revision": "main",
                    "output_dir": str(output),
                    "advertise_interface": "lo",
                },
                "runtime": {"image": str(root / "image.sqsh"), "model_path": str(root / "model"), **runtime},
            }
        )
    )
    return path


def _engine_commands(
    monkeypatch: pytest.MonkeyPatch, config: Path, hosts: list[str], rank: int, engine_seed: int | None
) -> list[list[str]]:
    """The engine commands ``run_node`` starts on node ``rank``; each stand-in engine exits at once, which ends the
    node's startup before the router."""
    started: list[list[str]] = []
    original_popen = subprocess.Popen

    def launch(command: list[str], **kwargs: object) -> subprocess.Popen:
        started.append(list(command))
        return original_popen([sys.executable, "-c", "pass"], stdout=kwargs["stdout"], stderr=kwargs["stderr"])

    monkeypatch.setattr(processes, "interface_ipv4", lambda _: "127.0.0.1")
    monkeypatch.setattr(patch_vllm, "apply_patch", lambda **_: None)
    monkeypatch.setattr(processes.subprocess, "Popen", launch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("TMPDIR", str(config.parent / "tmp"))
    with pytest.raises(RuntimeError, match="exited during startup"):
        asyncio.run(processes.run_node(str(config), hosts, rank, "launch", engine_seed=engine_seed))
    return started


def _seed(command: list[str]) -> str | None:
    return command[command.index("--seed") + 1] if "--seed" in command else None


def test_engines_take_the_run_seed_plus_their_service_wide_index(monkeypatch: pytest.MonkeyPatch) -> None:
    with agent_run_dir() as root:
        config = _service(root, replicas=4)
        # Node 1 of two runs engines 2 and 3 of the service.
        commands = _engine_commands(monkeypatch, config, ["node-a", "node-b"], 1, engine_seed=42)
        assert [_seed(command) for command in commands] == ["44", "45"]


def test_a_service_without_a_run_seed_builds_its_engines_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    with agent_run_dir() as root:
        config = _service(root, replicas=2)
        commands = _engine_commands(monkeypatch, config, ["node-a"], 0, engine_seed=None)
        assert len(commands) == 2 and [_seed(command) for command in commands] == [None, None]


def test_an_engine_seed_passthrough_is_refused_when_the_run_seeds_the_engines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with agent_run_dir() as root:
        config = _service(root, replicas=1, engine_arguments=["--seed", "7"])
        monkeypatch.setattr(processes, "interface_ipv4", lambda _: "127.0.0.1")
        monkeypatch.setattr(patch_vllm, "apply_patch", lambda **_: None)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        monkeypatch.setenv("TMPDIR", str(root / "tmp"))
        with pytest.raises(ValueError, match=r"runtime.engine_arguments sets \['--seed'\]"):
            asyncio.run(processes.run_node(str(config), ["node-a"], 0, "launch", engine_seed=42))
        assert not list((root / "serving").glob("engine-*.log"))
        # Without a run seed the service passes the argument through as written.
        (root / "serving" / "node-0-exit.json").unlink(missing_ok=True)
        commands = _engine_commands(monkeypatch, config, ["node-a"], 0, engine_seed=None)
        assert [_seed(command) for command in commands] == ["7"]


def test_the_rollout_role_hands_the_run_seed_to_its_serving_node(monkeypatch: pytest.MonkeyPatch) -> None:
    with agent_run_dir() as root:
        config = _service(root)
        launched: list[list[str]] = []
        original_popen = subprocess.Popen

        def launch(command: list[str], **kwargs: object) -> subprocess.Popen:
            launched.append(list(command))
            return original_popen([sys.executable, "-c", "pass"], stdin=subprocess.PIPE)

        monkeypatch.setenv(REPLICA_INDEX_ENV, "0")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        monkeypatch.setenv("TMPDIR", str(root / "tmp"))
        monkeypatch.setattr(agent.subprocess, "Popen", launch)
        role = AgentRolloutRole(str(config))
        try:
            role.prepare_service("launch")
            role.start([role.describe_worker()], engine_seed=42)
        finally:
            role.close()
        (command,) = launched
        assert command[command.index("--engine-seed") + 1] == "42"


def test_the_serving_node_runs_from_the_roles_own_source(monkeypatch: pytest.MonkeyPatch) -> None:
    with agent_run_dir() as root:
        config = _service(root)
        directories: list[object] = []
        original_popen = subprocess.Popen

        def launch(command: list[str], **kwargs: object) -> subprocess.Popen:
            directories.append(kwargs.get("cwd"))
            return original_popen([sys.executable, "-c", "pass"], stdin=subprocess.PIPE)

        monkeypatch.setenv(REPLICA_INDEX_ENV, "0")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        monkeypatch.setenv("TMPDIR", str(root / "tmp"))
        monkeypatch.setattr(agent.subprocess, "Popen", launch)
        role = AgentRolloutRole(str(config))
        try:
            role.prepare_service("launch")
            role.start([role.describe_worker()])
        finally:
            role.close()
        (directory,) = directories
        assert Path(directory) / "cosmos_framework/posttrain/roles/rollout/agent.py" == Path(agent.__file__).resolve()


def _logprobs_mode(command: list[str]) -> str | None:
    return command[command.index("--logprobs-mode") + 1] if "--logprobs-mode" in command else None


@pytest.mark.parametrize("weight_updates", [True, False], ids=["training", "fixed-weights"])
def test_training_engines_record_processed_logprobs(monkeypatch: pytest.MonkeyPatch, weight_updates: bool) -> None:
    with agent_run_dir() as root:
        training = {"weight_updates": True, "sleep_level": 1} if weight_updates else {}
        config = _service(root, replicas=2, **training)
        commands = _engine_commands(monkeypatch, config, ["node-a"], 0, engine_seed=None)
        expected = "processed_logprobs" if weight_updates else None
        assert [_logprobs_mode(command) for command in commands] == [expected, expected]


def test_a_logprobs_mode_passthrough_is_refused_for_training_engines(monkeypatch: pytest.MonkeyPatch) -> None:
    with agent_run_dir() as root:
        config = _service(
            root, replicas=1, weight_updates=True, sleep_level=1, engine_arguments=["--logprobs-mode=raw_logprobs"]
        )
        monkeypatch.setattr(processes, "interface_ipv4", lambda _: "127.0.0.1")
        monkeypatch.setattr(patch_vllm, "apply_patch", lambda **_: None)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        monkeypatch.setenv("TMPDIR", str(root / "tmp"))
        with pytest.raises(ValueError, match=r"runtime.engine_arguments sets \['--logprobs-mode'\]"):
            asyncio.run(processes.run_node(str(config), ["node-a"], 0, "launch", engine_seed=None))


def _processor_caches(commands: list[list[str]]) -> list[str]:
    engines = [command for command in commands if "--mm-processor-cache-gb" in command]
    return [command[command.index("--mm-processor-cache-gb") + 1] for command in engines]


def test_engines_take_the_configured_multimodal_processor_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    with agent_run_dir() as root:
        (root / "a").mkdir()
        (root / "b").mkdir()
        default = _engine_commands(monkeypatch, _service(root / "a"), ["node-a"], 0, engine_seed=None)
        sized = _engine_commands(
            monkeypatch, _service(root / "b", mm_processor_cache_gb=4), ["node-a"], 0, engine_seed=None
        )
    assert _processor_caches(default) == ["0"]
    assert _processor_caches(sized) == ["4"]


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "4"])
def test_a_malformed_multimodal_processor_cache_is_refused(value: object) -> None:
    from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig

    with agent_run_dir() as root:
        (root / "image.sqsh").touch()
        (root / "model").mkdir()
        with pytest.raises(ValueError, match="runtime.mm_processor_cache_gb"):
            RuntimeConfig(image=str(root / "image.sqsh"), model_path=str(root / "model"), mm_processor_cache_gb=value)


def test_the_multimodal_processor_cache_leaves_the_positional_fields_in_place() -> None:
    """A caller passing ``RuntimeConfig``'s fields by position still binds ``weight_updates``, not the cache size."""
    from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig

    positional = [f for f in fields(RuntimeConfig) if not f.kw_only]
    names = [f.name for f in positional]
    assert "mm_processor_cache_gb" not in names
    stop = names.index("weight_updates")
    with agent_run_dir() as root:
        (root / "image.sqsh").touch()
        (root / "model").mkdir()
        config = RuntimeConfig(
            str(root / "image.sqsh"), str(root / "model"), *(f.default for f in positional[2:stop]), True
        )
    assert config.weight_updates is True
    assert config.mm_processor_cache_gb == next(
        f.default for f in fields(RuntimeConfig) if f.name == "mm_processor_cache_gb"
    )

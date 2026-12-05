# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import logging
import sys

import pytest
from cosmos3_serving import main as entrypoint
from cosmos3_serving.commands import (
    Command,
    DynamoWorkerStartupCommand,
    GeneratorCommand,
    VllmStartupCommand,
)
from cosmos3_serving.launcher import Launcher

from conftest import reasoner_workspace


def test_entrypoint_logs_config_then_plan(caplog, monkeypatch):
    monkeypatch.setenv("COSMOS3_MODEL_TYPE", "reasoner")
    monkeypatch.setenv("COSMOS3_BATCHING__MAX_MODEL_LEN", "16384")
    monkeypatch.setenv("COSMOS3_SERVER__HTTP_API_PORT", "9000")
    monkeypatch.setenv("COSMOS3_MODEL__WORKSPACE", str(reasoner_workspace()))
    monkeypatch.setenv("COSMOS3_CORE__PRECISION", "bf16")
    launcher = Launcher(Command([sys.executable, "-c", "pass"], {}, {}))
    monkeypatch.setattr(entrypoint, "build_launcher", lambda config: launcher)
    # Keep pytest's log capture handler, which logging setup would replace.
    monkeypatch.setattr(entrypoint.logging, "basicConfig", lambda **kwargs: None)
    with caplog.at_level(logging.INFO, logger="cosmos3_serving"):
        assert entrypoint.main() == 0
    messages = [record.getMessage() for record in caplog.records]
    assert messages[0].startswith("Resolved reasoner config:\n")
    assert messages[1].startswith("Launch plan:\n")
    assert messages[2].startswith("Starting:")
    assert " max_model_len=16384 " in messages[0]
    assert "  server: http_api_port=9000 " in messages[0]
    assert "  streaming: enabled=false " in messages[0]


@pytest.mark.parametrize("dynamo", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_entrypoint_builds_commands_for_selected_engine(monkeypatch, dynamo, streaming):
    monkeypatch.setenv("COSMOS3_MODEL_TYPE", "reasoner")
    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", str(int(dynamo)))
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", str(int(streaming)))
    monkeypatch.setenv("COSMOS3_SERVER__HTTP_API_PORT", "9000")
    monkeypatch.setenv("COSMOS3_MODEL__WORKSPACE", str(reasoner_workspace()))
    monkeypatch.setenv("COSMOS3_CORE__PRECISION", "bf16")
    launched = []

    def run(launcher):
        launched.append(launcher)
        return 17

    monkeypatch.setattr(Launcher, "run", run)
    assert entrypoint.main() == 17
    [launcher] = launched
    if dynamo:
        assert isinstance(launcher.main, DynamoWorkerStartupCommand)
        [frontend] = launcher.sidecars
        assert frontend.before_main
        assert frontend.command.arguments["http-host"] == "0.0.0.0"
        assert frontend.command.arguments["http-port"] == "9000"
        assert launcher.main.executable[-1] == (
            "cosmos3_serving.streaming.dynamo.worker" if streaming else "dynamo.vllm"
        )
    else:
        assert isinstance(launcher.main, VllmStartupCommand)
        assert launcher.sidecars == []
        assert launcher.main.arguments["host"] == "0.0.0.0"
        assert launcher.main.arguments["port"] == 9000
        assert (
            "cosmos3_streaming" in launcher.main.environment["VLLM_PLUGINS"].split(",")
        ) == streaming


def test_entrypoint_uses_the_shared_launcher_for_generator(monkeypatch):
    monkeypatch.setenv("COSMOS3_MODEL_TYPE", "generator")
    launched = []

    def run(launcher):
        launched.append(launcher)
        return 17

    monkeypatch.setattr(Launcher, "run", run)
    assert entrypoint.main() == 17
    [launcher] = launched
    assert launcher.main.executable[-1] == GeneratorCommand.RUNTIME
    assert launcher.sidecars[0].command.executable[-1] == GeneratorCommand.API

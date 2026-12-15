# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import logging
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from cosmos3_serving import main as entrypoint
from cosmos3_serving.commands import (
    Command,
    DynamoWorkerStartupCommand,
    GeneratorCommand,
    VllmStartupCommand,
)
from cosmos3_serving.launcher import Launcher
from cosmos3_serving.model.profile_contract import MODEL_WORKSPACE, checkpoint_artifacts

from conftest import reasoner_workspace


def _write_nano_generator_config(checkpoint):
    transformer = checkpoint / "transformer"
    transformer.mkdir(parents=True)
    (transformer / "config.json").write_text('{"hidden_size":4096,"num_hidden_layers":36}')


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


def test_entrypoint_uses_the_shared_launcher_for_generator(monkeypatch, tmp_path):
    _write_nano_generator_config(tmp_path / MODEL_WORKSPACE)
    monkeypatch.setenv("COSMOS3_MODEL__WORKSPACE", str(tmp_path))
    monkeypatch.setitem(sys.modules, "ngcsdk", None)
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


@pytest.mark.parametrize("runtime", ["generator", "reasoner"])
def test_read_only_workspace_must_match_requested_checkpoint(monkeypatch, tmp_path, runtime):
    checkpoint = tmp_path / MODEL_WORKSPACE
    if runtime == "reasoner":
        shutil.copytree(reasoner_workspace() / MODEL_WORKSPACE, checkpoint)
    else:
        _write_nano_generator_config(checkpoint)
    monkeypatch.setenv("COSMOS3_MODEL_TYPE", runtime)
    monkeypatch.setenv("COSMOS3_MODEL__WORKSPACE", str(tmp_path))
    monkeypatch.setenv("COSMOS3_CORE__PRECISION", "bf16")
    monkeypatch.setitem(sys.modules, "ngcsdk", None)
    launch = Mock()
    launch.return_value.run.return_value = 0
    monkeypatch.setattr(entrypoint, "build_launcher", launch)
    tmp_path.chmod(0o555)
    try:
        monkeypatch.setenv("COSMOS3_CORE__MODEL_VARIANT", "super")
        with pytest.raises(ValueError, match="model_variant=super .*checkpoint: nano"):
            entrypoint.main()
        monkeypatch.setenv("COSMOS3_CORE__MODEL_VARIANT", "nano")
        monkeypatch.setenv("COSMOS3_CORE__PRECISION", "fp8")
        with pytest.raises(ValueError, match="precision=fp8 .*checkpoint: bf16"):
            entrypoint.main()
        launch.assert_not_called()
        monkeypatch.setenv("COSMOS3_CORE__PRECISION", "bf16")
        assert entrypoint.main() == 0
        assert "model_path" not in launch.call_args.args[0].model.model_fields_set
    finally:
        tmp_path.chmod(0o755)


@pytest.mark.parametrize("runtime", ["reasoner", "generator"])
def test_entrypoint_downloads_missing_checkpoints_and_restarts_offline(monkeypatch, tmp_path, runtime):
    monkeypatch.setenv("COSMOS3_MODEL_TYPE", runtime)
    monkeypatch.setenv("HOME", str(tmp_path))
    if runtime == "reasoner":
        # Default precision on the fixture's H100; the pod supplies no model mount.
        precision = "fp8"
        cache = tmp_path / ".cache/cosmos3"
    else:
        precision = "bf16"
        cache = tmp_path / "mounted-cache"
        (cache / MODEL_WORKSPACE).mkdir(parents=True)  # An empty mount contains no checkpoint.
        monkeypatch.setenv("COSMOS3_MODEL__WORKSPACE", str(cache))
    artifacts = checkpoint_artifacts(runtime, "nano", precision)
    versions = [item["ngc_version"] for item in artifacts]
    requests = []

    def download_version(model, destination):
        requests.append(model)
        folder = Path(destination) / "artifact"
        folder.mkdir()
        (folder / "config.json").write_text("{}")
        (folder / "model.safetensors").write_text(model)
        if model.endswith(versions[0]):
            if runtime == "generator":
                _write_nano_generator_config(folder)
            else:
                source = reasoner_workspace(precision=precision) / MODEL_WORKSPACE
                for name in ("config.json", "tokenizer.json", "preprocessor_config.json"):
                    shutil.copyfile(source / name, folder / name)
        return SimpleNamespace(status="Completed", path=folder)

    sdk = Mock()
    sdk.Client.return_value.registry.model.download_version.side_effect = download_version
    monkeypatch.setitem(sys.modules, "ngcsdk", sdk)
    monkeypatch.setenv("NGC_API_KEY", "keep-for-other-services")
    launch = Mock()
    launch.return_value.run.return_value = 0
    monkeypatch.setattr(entrypoint, "build_launcher", launch)
    assert entrypoint.main() == 0
    assert requests == [f"nim/nvidia/cosmos3:{version}" for version in versions]
    workspace = launch.call_args.args[0].model.workspace
    assert workspace.parent == cache / "workspace"
    assert launch.call_args.args[0].model.model_path == workspace / MODEL_WORKSPACE
    for item in artifacts:
        weights = workspace / item["workspace_path"] / "model.safetensors"
        assert weights.read_text() == f"nim/nvidia/cosmos3:{item['ngc_version']}"
    assert os.environ["NGC_API_KEY"] == "keep-for-other-services"

    monkeypatch.setitem(sys.modules, "ngcsdk", None)  # No SDK or network needed on restart.
    assert entrypoint.main() == 0
    assert launch.call_args.args[0].model.workspace == workspace

    # Losing a single version should fetch only that version on the next start.
    shutil.rmtree(cache / "dl" / f"cosmos3_v{versions[-1]}")
    monkeypatch.setitem(sys.modules, "ngcsdk", sdk)
    requests.clear()
    assert entrypoint.main() == 0
    assert requests == [f"nim/nvidia/cosmos3:{versions[-1]}"]


def test_entrypoint_honors_explicit_checkpoint_even_with_empty_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("COSMOS3_MODEL_TYPE", "reasoner")
    monkeypatch.setenv("COSMOS3_CORE__PRECISION", "bf16")
    cache = tmp_path / "cache"
    monkeypatch.setenv("COSMOS3_MODEL__WORKSPACE", str(cache))
    monkeypatch.setitem(sys.modules, "ngcsdk", None)
    launch = Mock()
    launch.return_value.run.return_value = 0
    monkeypatch.setattr(entrypoint, "build_launcher", launch)

    monkeypatch.setenv("COSMOS3_MODEL__MODEL_PATH", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="COSMOS3_MODEL__MODEL_PATH.*missing"):
        entrypoint.main()
    launch.assert_not_called()
    custom = reasoner_workspace() / MODEL_WORKSPACE
    monkeypatch.setenv("COSMOS3_MODEL__MODEL_PATH", str(custom))
    assert entrypoint.main() == 0
    assert launch.call_args.args[0].model.model_path == custom
    assert not cache.exists()

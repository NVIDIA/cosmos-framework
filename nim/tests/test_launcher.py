# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import logging
import shlex
import subprocess
import sys
from importlib.metadata import EntryPoint, entry_points
from types import SimpleNamespace

import pytest
from cosmos3_serving import plugins
from cosmos3_serving.commands import (
    Command,
    DynamoFrontendCommand,
    DynamoWorkerStartupCommand,
    VllmStartupCommand,
)
from cosmos3_serving.configs.reasoner import StreamingConfig
from cosmos3_serving.launcher import Launcher, Sidecar, build_launcher
from pydantic import SecretStr

from conftest import config

SLEEP = [sys.executable, "-c", "import time; time.sleep(30)"]


class Recorded(Command):
    """Records launch and terminate calls into a shared list."""

    def __init__(self, name, events, executable=SLEEP):
        super().__init__(executable=executable, arguments={}, environment={})
        self.name = name
        self.events = events

    def launch(self):
        self.events.append(("launch", self.name))
        super().launch()

    def terminate(self):
        self.events.append(("terminate", self.name))
        super().terminate()


def test_launch_order_and_reverse_termination():
    events = []
    launcher = Launcher(
        main=Recorded("main", events),
        sidecars=[
            Sidecar(Recorded("after", events), before_main=False),
            Sidecar(Recorded("before-1", events), before_main=True),
            Sidecar(Recorded("before-2", events), before_main=True),
        ],
    )
    launcher.launch()
    processes = [
        command._process
        for command in [
            launcher.main,
            *(sidecar.command for sidecar in launcher.sidecars),
        ]
    ]
    assert all(process.poll() is None for process in processes)
    launcher.terminate()
    assert all(process.returncode is not None for process in processes)
    assert [name for kind, name in events if kind == "launch"] == [
        "before-1",
        "before-2",
        "main",
        "after",
    ]
    assert [name for kind, name in events if kind == "terminate"] == [
        "after",
        "main",
        "before-2",
        "before-1",
    ]


def test_sidecar_exit_does_not_affect_others():
    events = []
    short = Recorded("short", events, executable=[sys.executable, "-c", "pass"])
    other = Recorded("other", events)
    launcher = Launcher(
        main=Recorded("main", events),
        sidecars=[Sidecar(short, before_main=True), Sidecar(other, before_main=False)],
    )
    launcher.launch()
    short._process.wait()
    assert launcher.main._process.poll() is None
    assert other._process.poll() is None
    launcher.terminate()


def test_failed_launch_terminates_started_commands():
    started = Recorded("started", [])
    broken = Command(executable=["/nonexistent/binary"], arguments={}, environment={})
    with pytest.raises(FileNotFoundError):
        Launcher(main=broken, sidecars=[Sidecar(started, before_main=True)]).launch()
    assert started._process.returncode is not None


def test_run_stops_everything_when_main_exits():
    sidecar = Recorded("sidecar", [])
    main = Command([sys.executable, "-c", "raise SystemExit(3)"], {}, {})
    launcher = Launcher(main=main, sidecars=[Sidecar(sidecar, before_main=False)])
    assert launcher.run(poll_interval_secs=0.05) == 3
    assert sidecar._process.returncode is not None


def test_run_stops_everything_when_a_sidecar_exits():
    # A dead API proxy leaves the API port closed, so the worker must not outlive it.
    main = Recorded("main", [])
    proxy = Command([sys.executable, "-c", "raise SystemExit(4)"], {}, {})
    launcher = Launcher(main=main, sidecars=[Sidecar(proxy, before_main=False)])
    assert launcher.run(poll_interval_secs=0.05) == 4
    assert main._process.returncode is not None


def test_one_time_sidecars_finish_in_order_and_do_not_stop_main(tmp_path):
    before_marker = tmp_path / "before"
    after_marker = tmp_path / "after"
    background_marker = tmp_path / "background"
    events = []
    before = Recorded(
        "before",
        events,
        [
            sys.executable,
            "-c",
            (f"from pathlib import Path; Path({str(before_marker)!r}).touch()"),
        ],
    )
    main = Recorded(
        "main",
        events,
        [
            sys.executable,
            "-c",
            (
                "import time\nfrom pathlib import Path\n"
                f"assert Path({str(before_marker)!r}).exists()\n"
                "deadline = time.monotonic() + 5\n"
                f"while not Path({str(background_marker)!r}).exists():\n"
                "    assert time.monotonic() < deadline\n"
                "    time.sleep(0.01)\n"
                f"assert Path({str(after_marker)!r}).exists()\n"
                "raise SystemExit(7)\n"
            ),
        ],
    )
    after = Recorded(
        "after",
        events,
        [
            sys.executable,
            "-c",
            (f"from pathlib import Path; Path({str(after_marker)!r}).touch()"),
        ],
    )
    background = Recorded(
        "background",
        events,
        [
            sys.executable,
            "-c",
            (
                "import time; from pathlib import Path; "
                f"Path({str(background_marker)!r}).touch(); time.sleep(30)"
            ),
        ],
    )
    launcher = Launcher(
        main,
        sidecars=[
            Sidecar(after, before_main=False, wait_for_completion=True),
            Sidecar(before, before_main=True, wait_for_completion=True),
            Sidecar(background, before_main=False),
        ],
    )

    assert launcher.run(poll_interval_secs=0.01) == 7
    assert before.poll() == after.poll() == 0
    assert background.poll() is not None
    assert [name for kind, name in events if kind == "launch"] == [
        "before",
        "main",
        "after",
        "background",
    ]


@pytest.mark.parametrize("before_main", [True, False])
def test_failed_one_time_sidecar_stops_startup_and_cleans_up(before_main):
    events = []
    background = Recorded("background", events)
    main = Recorded("main", events)
    failing = Recorded(
        "failing", events, [sys.executable, "-c", "raise SystemExit(12)"]
    )
    later = Recorded("later", events)
    launcher = Launcher(
        main,
        sidecars=[
            Sidecar(background, before_main=True),
            Sidecar(failing, before_main=before_main, wait_for_completion=True),
            Sidecar(later, before_main=False),
        ],
    )

    assert launcher.run(poll_interval_secs=0.01) == 12
    assert background.poll() is not None
    assert (main._process is None) == before_main
    if not before_main:
        assert main.poll() is not None
    assert later._process is None


@pytest.mark.parametrize("before_main", [True, False])
@pytest.mark.parametrize("exit_code", [0, 4])
def test_services_are_supervised_while_waiting_for_sidecar(before_main, exit_code):
    early = Command([sys.executable, "-c", f"raise SystemExit({exit_code})"], {}, {})
    waiting = Command([sys.executable, "-c", "import time; time.sleep(2)"], {}, {})
    main = Recorded("main", []) if before_main else early
    launcher = Launcher(
        main,
        sidecars=[
            *([Sidecar(early, before_main=True)] if before_main else []),
            Sidecar(waiting, before_main=before_main, wait_for_completion=True),
        ],
    )

    assert launcher.run(poll_interval_secs=0.01) == exit_code
    # The waiting process was terminated, rather than allowed to finish.
    assert waiting.poll() < 0
    if before_main:
        assert main._process is None


def test_interrupt_while_waiting_cleans_up(monkeypatch):
    background = Recorded("background", [])
    waiting = Recorded("waiting", [])
    launcher = Launcher(
        Recorded("main", []),
        sidecars=[
            Sidecar(background, before_main=True),
            Sidecar(waiting, before_main=True, wait_for_completion=True),
        ],
    )

    def interrupt(_seconds):
        raise KeyboardInterrupt

    # Keep subprocess.wait's own time.sleep available during cleanup.
    monkeypatch.setattr(
        "cosmos3_serving.launcher.time", SimpleNamespace(sleep=interrupt)
    )
    with pytest.raises(KeyboardInterrupt):
        launcher.run()
    assert background.poll() is not None
    assert waiting.poll() is not None
    assert launcher.main._process is None


def test_plan_is_logged_before_starting_children(caplog, monkeypatch):
    monkeypatch.setenv("INHERITED_SETTING", "inherited-value")
    main = Command([sys.executable, "-c", "raise SystemExit(3)"], {}, {})
    init = Command([sys.executable, "-c", "pass"], {}, {"EXAMPLE": "explicit-value"})
    launcher = Launcher(
        main, [Sidecar(init, before_main=True, wait_for_completion=True)]
    )

    with caplog.at_level(logging.INFO, logger="cosmos3_serving"):
        assert launcher.run(poll_interval_secs=0.01) == 3
    messages = [record.getMessage() for record in caplog.records]
    assert messages[0].startswith("Launch plan:\n")
    plan = messages[0].split("\n", 1)[1]
    assert "# 1. before main sidecar — wait for successful completion" in plan
    assert "# 2. main — supervised background" in plan
    assert "EXAMPLE=explicit-value" in plan
    assert repr(main) + " &" in plan
    assert "inherited-value" not in caplog.text
    assert "Waiting for before_main sidecar" in caplog.text
    assert "Sidecar completed successfully" in caplog.text


def test_vllm_flag_rendering():
    command = VllmStartupCommand(
        executable=["vllm", "serve"],
        arguments={
            "model": "/m",
            "trust_remote_code": True,
            "enable_log_requests": False,
            "kv_cache_dtype": None,
            "limit_mm_per_prompt": {"image": 4},
            "max_model_len": -1,
        },
        environment={},
    )
    assert command._argv() == [
        "vllm",
        "serve",
        "--model",
        "/m",
        "--trust-remote-code",
        "--no-enable-log-requests",
        "--limit-mm-per-prompt",
        '{"image":4}',
        "--max-model-len",
        "-1",
    ]
    assert shlex.split(repr(command).replace("\\\n", "")) == command._argv()
    assert "\\\n    --model /m" in repr(command)


def test_command_repr_is_a_quoted_executable_script():
    value = "spaces; $(echo unexpected) and 'quotes'"
    command = Command(
        [
            sys.executable,
            "-c",
            "import json, os, sys; print(json.dumps([sys.argv[1:], os.environ['EXAMPLE']]))",
        ],
        {"label": value},
        {"EXAMPLE": value},
    )
    result = subprocess.run(
        repr(command), shell=True, check=True, capture_output=True, text=True
    )
    assert json.loads(result.stdout) == [["--label", value], value]


def test_build_launcher_serves_reasoner_with_vllm(monkeypatch):
    monkeypatch.setenv("COSMOS3_SERVER__HTTP_API_PORT", "9000")
    monkeypatch.setenv("COSMOS3_MULTIMODAL__MAX_IMAGES_PER_PROMPT", "4")
    reasoner = config(precision="fp8")
    launcher = build_launcher(reasoner)
    assert launcher.sidecars == []
    assert isinstance(launcher.main, VllmStartupCommand)
    assert launcher.main.environment == {
        "COSMOS3_CORE__MODEL_VARIANT": reasoner.core.model_variant,
        **reasoner.streaming.environment(),
        "VLLM_VIDEO_LOADER_BACKEND": "pynvvc",
        "VLLM_PLUGINS": plugins.vllm_plugins(streaming=False, endpoint="cosmos3_reasoner"),
    }
    argv = launcher.main._argv()
    assert argv[:4] == [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]
    flags = _flags(argv[4:])
    # H.264/HEVC have no software decoder in the image, so video goes to NVDEC.
    assert json.loads(flags["--media-io-kwargs"]) == {"video": {"video_backend": "pynvvc"}}
    assert flags["--host"] == "0.0.0.0" and flags["--port"] == "9000"
    assert flags["--model"] == str(reasoner.model.model_path)
    assert flags["--served-model-name"] == "nvidia/cosmos3-nano-reasoner"
    assert json.loads(flags["--structured-outputs-config"]) == {
        "enable_in_reasoning": True,
        "backend": "xgrammar",
    }
    assert flags["--kv-cache-dtype"] == "fp8"
    assert json.loads(flags["--speculative-config"])["method"] == "dflash"
    assert json.loads(flags["--limit-mm-per-prompt"]) == {"image": 4}
    assert flags["--trust-remote-code"] is True
    assert flags["--no-enable-flashinfer-autotune"] is True
    assert (
        "--async-scheduling" not in flags and "--guided-decoding-backend" not in flags
    )


@pytest.mark.parametrize("count,flag", [("1", None), ("4", "4")])
def test_vllm_runs_extra_api_servers_only_when_asked(monkeypatch, count, flag):
    monkeypatch.setenv("COSMOS3_SERVER__API_SERVER_COUNT", count)
    flags = _flags(build_launcher(config()).main._argv()[2:])
    assert flags.get("--api-server-count") == flag


def test_vllm_frontend_address_can_move_behind_a_proxy():
    launcher = build_launcher(config(), frontend_host="127.0.0.1", frontend_port=8080)
    flags = _flags(launcher.main._argv()[2:])
    assert flags["--host"] == "127.0.0.1" and flags["--port"] == "8080"
    assert launcher.sidecars == []


@pytest.mark.parametrize("dynamo", [False, True])
def test_streaming_settings_reach_engine_environment(monkeypatch, dynamo):
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "1")
    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", str(int(dynamo)))
    main = build_launcher(config()).main
    assert main.environment["COSMOS3_STREAMING__ENABLED"] == "1"
    assert main.environment["COSMOS3_STREAMING__MAX_SESSIONS"] == "2"
    assert {
        name for name in main.environment if name.startswith("COSMOS3_STREAMING__")
    } == {
        f"COSMOS3_STREAMING__{field.upper()}" for field in StreamingConfig.model_fields
    }


@pytest.mark.parametrize("dynamo", [False, True])
def test_reasoner_keeps_installed_vllm_plugins_except_vllm_omni(monkeypatch, dynamo):
    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", str(int(dynamo)))
    installed = [
        EntryPoint("other", "other_pkg.plugin:register", "vllm.general_plugins"),
        EntryPoint("omni", "vllm_omni.engine.arg_utils:register", "vllm.general_plugins"),
        EntryPoint("api", "api_pkg:Plugin", "vllm.endpoint_plugins"),
    ]
    monkeypatch.setattr(plugins, "entry_points", lambda: installed)
    expected = "other" if dynamo else "other,cosmos3_reasoner"
    assert build_launcher(config()).main.environment["VLLM_PLUGINS"] == expected


def test_vllm_streaming_loads_the_endpoint_plugin(monkeypatch):
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "1")
    vllm = build_launcher(config()).main
    flags = _flags(vllm._argv()[2:])
    assert flags["--no-async-scheduling"] is True
    assert json.loads(flags["--limit-mm-per-prompt"])["image"] == 2 * 2 * 8
    assert flags["--mm-processor-cache-gb"] == "0"
    assert vllm.environment["VLLM_PLUGINS"].split(",")[-1] == "cosmos3_streaming"

    monkeypatch.setenv("VLLM_PLUGINS", "modelexpress, other")
    vllm = build_launcher(config()).main
    assert vllm.environment["VLLM_PLUGINS"] == "modelexpress, other,cosmos3_reasoner,cosmos3_streaming"


def test_reasoner_discovery_and_readiness(monkeypatch):
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    monkeypatch.setenv("COSMOS3_CORE__MODEL_VARIANT", "super")
    [entry] = entry_points(group="vllm.endpoint_plugins", name="cosmos3_reasoner")
    plugin = entry.load()()
    native = pytest.importorskip("vllm.entrypoints.serve.instrumentator.health")
    app = FastAPI()
    app.include_router(native.router)
    plugin.attach_router(app)
    probe = AsyncMock()
    app.state.engine_client = SimpleNamespace(check_health=probe)
    with TestClient(app) as client:
        assert client.get("/v1/metadata").json() == {
            "model_type": "reasoner", "model_variant": "super",
            "served_model_name": "nvidia/cosmos3-super-reasoner",
            "streaming_enabled": False, "inference_endpoint": "/v1/chat/completions",
        }
        for error, status in [(None, 200), (native.EngineDeadError(), 503)]:
            probe.side_effect = error
            for path in ("/health", "/v1/health/live", "/v1/health/ready"):
                assert client.get(path).status_code == status
    assert probe.await_count == 6


def test_streaming_plugin_is_registered_with_vllm():
    [plugin] = [
        ep
        for ep in entry_points(group="vllm.endpoint_plugins")
        if ep.name == "cosmos3_streaming"
    ]
    assert (
        plugin.value == "cosmos3_serving.plugins.streaming:StreamingEndpointPlugin"
    )
    instance = plugin.load()()
    assert instance.name == "cosmos3_streaming" and instance.required_tasks == (
        "generate",
    )


def test_dynamo_launcher(monkeypatch):
    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", "1")
    monkeypatch.setenv("COSMOS3_BATCHING__MAX_NUM_SEQS", "4")
    monkeypatch.setenv("COSMOS3_DYNAMO__ARGUMENTS", '{"router_mode":"kv"}')
    reasoner = config()
    launcher = build_launcher(reasoner)

    worker = launcher.main
    assert isinstance(worker, DynamoWorkerStartupCommand)
    assert worker.environment == {
        "DYN_TCP_MAX_MESSAGE_SIZE": "67108864",
        **reasoner.streaming.environment(),
        "VLLM_VIDEO_LOADER_BACKEND": "pynvvc",
        "VLLM_PLUGINS": plugins.vllm_plugins(streaming=False),
    }
    argv = worker._argv()
    assert argv[:3] == [sys.executable, "-m", "dynamo.vllm"]
    flags = _flags(argv[3:])
    assert flags["--model"] == str(reasoner.model.model_path)
    assert flags["--discovery-backend"] == "file"
    assert flags["--async-scheduling"] is True and flags["--enable-multimodal"] is True
    assert flags["--dyn-tool-call-parser"] == "hermes"
    # Each setting is read from its owning config group.
    assert flags["--max-num-seqs"] == "4" and flags["--router-mode"] == "kv"
    for omitted in (
        "--tool-call-parser",
        "--enable-auto-tool-choice",
        "--stream-interval",
        "--host",
    ):
        assert omitted not in flags

    # Without a proxy in front, the frontend serves the API port directly.
    [sidecar] = launcher.sidecars
    assert sidecar.before_main is True
    frontend = sidecar.command
    assert isinstance(frontend, DynamoFrontendCommand)
    assert frontend._argv() == [
        sys.executable,
        "-m",
        "dynamo.frontend",
        "--http-host",
        "0.0.0.0",
        "--http-port",
        "8000",
        "--discovery-backend",
        "file",
        "--dyn-chat-processor",
        "dynamo",
        "--router-mode",
        "round-robin",
    ]
    assert frontend.environment == {"DYN_TCP_MAX_MESSAGE_SIZE": "67108864"}


def test_dynamo_streaming_launcher(monkeypatch):
    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", "1")
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "1")
    monkeypatch.setenv("COSMOS3_ACCELERATION__ASYNC_SCHEDULING", "1")
    monkeypatch.setenv("COSMOS3_MULTIMODAL__DISABLE_MM_PREPROCESSOR_CACHE", "0")
    monkeypatch.setenv("DYN_NAMESPACE", "cosmos")
    monkeypatch.setenv("DYN_NAMESPACE_WORKER_SUFFIX", "a")
    launcher = build_launcher(config())
    worker_flags = _flags(launcher.main._argv()[3:])
    assert launcher.main.executable[-1] == "cosmos3_serving.streaming.dynamo.worker"
    assert worker_flags["--no-async-scheduling"] is True
    assert worker_flags["--mm-processor-cache-gb"] == "0"
    frontend = launcher.sidecars[0].command
    assert frontend.executable[-1] == "cosmos3_serving.streaming.dynamo.frontend"
    assert frontend.arguments["streaming-endpoint"] == "cosmos-a.backend.streaming"

    monkeypatch.setenv("DYN_ENDPOINT", "dyn://ns.worker.generate")
    assert config().dynamo.streaming_endpoint == "ns.worker.streaming"
    monkeypatch.setenv(
        "COSMOS3_DYNAMO__STREAMING_ENDPOINT", "custom.endpoint.streaming"
    )
    assert config().dynamo.streaming_endpoint == "custom.endpoint.streaming"


def test_streaming_constraints_apply_to_dynamo_command(monkeypatch):
    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", "1")
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "1")
    monkeypatch.setenv("COSMOS3_ACCELERATION__ASYNC_SCHEDULING", "1")
    monkeypatch.setenv("COSMOS3_MULTIMODAL__DISABLE_MM_PREPROCESSOR_CACHE", "0")
    monkeypatch.setenv("COSMOS3_MULTIMODAL__MAX_IMAGES_PER_PROMPT", "5")
    monkeypatch.setenv("COSMOS3_MULTIMODAL__MAX_VIDEOS_PER_PROMPT", "1")
    result = config()
    flags = _flags(build_launcher(result).main._argv()[3:])
    assert flags["--no-async-scheduling"] is True
    assert flags["--mm-processor-cache-gb"] == "0"
    assert json.loads(flags["--limit-mm-per-prompt"]) == {"image": 32, "video": 1}
    assert json.loads(flags["--speculative-config"]) == {
        "method": "dflash",
        "model": str(result.speculative.dflash_model_path),
        "num_speculative_tokens": 7,
        "attention_backend": "FLASH_ATTN",
    }
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", "ngram")
    flags = _flags(build_launcher(config()).main._argv()[3:])
    assert json.loads(flags["--speculative-config"])["method"] == "ngram_gpu"


def test_standalone_dynamo_has_no_private_proxy_port_conflict(monkeypatch):
    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", "1")
    monkeypatch.setenv("COSMOS3_DYNAMO__FRONTEND_PORT", "8000")
    launcher = build_launcher(config())
    assert launcher.sidecars[0].command.arguments["http-port"] == "8000"


def _flags(argv):
    """Map each flag to its value, or True for a bare flag."""
    flags = {}
    for index, item in enumerate(argv):
        if item.startswith("--"):
            following = argv[index + 1] if index + 1 < len(argv) else None
            is_value = following is not None and not following.startswith("--")
            flags[item] = following if is_value else True
    return flags


def test_build_launcher_serves_generator_runtime_and_api(monkeypatch):
    from cosmos3_serving.commands import GeneratorCommand
    from cosmos3_serving.commands.generator import load_config

    monkeypatch.setenv("COSMOS3_MODEL_TYPE", "generator")
    generator = config()
    launcher = build_launcher(generator)
    [api] = launcher.sidecars
    assert not api.before_main and not api.wait_for_completion
    assert launcher.main._argv()[1:] == ["-m", "cosmos3_serving.generator.runtime"]
    assert api.command._argv()[1:] == ["-m", "cosmos3_serving.generator.api"]
    for command in (launcher.main, api.command):
        assert isinstance(command, GeneratorCommand)
        for key, value in command.environment.items():
            monkeypatch.setenv(key, value)
        assert load_config().model_dump() == generator.model_dump()


def test_generator_config_crosses_the_process_boundary_without_logging_the_key(
    monkeypatch,
):
    from cosmos3_serving.commands import GeneratorCommand
    from cosmos3_serving.commands.generator import load_config

    monkeypatch.setenv("COSMOS3_MODEL_TYPE", "generator")
    generator = config()
    prompt_upsampling = generator.prompt_upsampling.model_copy(
        update={"api_key": SecretStr("secret-value")}
    )
    generator = generator.model_copy(
        update={
            "parallelism": generator.parallelism.model_copy(update={"dp_replicas": 3}),
            "acceleration": generator.acceleration.model_copy(
                update={"cache_config": {"sea_threshold": 0.123}}
            ),
            "prompt_upsampling": prompt_upsampling,
        }
    )
    command = GeneratorCommand.from_config(generator)
    assert "secret-value" not in repr(command)
    assert "secret-value" not in generator.model_dump_json()
    for key, value in command.environment.items():
        monkeypatch.setenv(key, value)
    assert load_config().model_dump() == generator.model_dump()


def test_add_sidecar_keeps_insertion_order_and_chains():
    main, after, later, setup = (
        Command([name], {}, {}) for name in ("main", "after", "later", "setup")
    )
    launcher = Launcher(main)
    assert (
        launcher.add_sidecar(after)
        .add_sidecar(setup, before_main=True, wait_for_completion=True)
        .add_sidecar(later)
    ) is launcher
    assert launcher._steps() == [
        ("before_main", setup, True),
        ("main", main, False),
        ("after_main", after, False),
        ("after_main", later, False),
    ]


def test_whole_json_compilation_and_dynamo_arguments_reach_cli(monkeypatch):
    compilation = {
        "cudagraph_mode": "NONE",
        "custom_ops": ["all"],
        "pass_config": {"enable_fusion": False},
    }
    upstream = {
        "enable_multimodal": False,
        "kv_transfer_config": {
            "kv_connector": "ExampleConnector",
            "extra": {"names": ["a b", "c"]},
        },
    }
    env = {
        "COSMOS3_ACCELERATION__COMPILATION_CONFIG": json.dumps(compilation),
        "COSMOS3_DYNAMO__WORKER": "1",
        "COSMOS3_DYNAMO__DISCOVERY_BACKEND": "etcd",
        "COSMOS3_DYNAMO__ARGUMENTS": json.dumps(upstream),
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    reasoner = config()
    before = reasoner.model_dump()
    assert reasoner.acceleration.compilation_config == compilation
    for command in (
        VllmStartupCommand.from_config(reasoner),
        DynamoWorkerStartupCommand.from_config(reasoner),
    ):
        argv = command._argv()
        assert json.loads(argv[argv.index("--compilation-config") + 1]) == compilation
    worker = _flags(DynamoWorkerStartupCommand.from_config(reasoner)._argv()[3:])
    assert json.loads(worker["--kv-transfer-config"]) == upstream["kv_transfer_config"]
    assert worker["--discovery-backend"] == "etcd"
    assert worker["--no-enable-multimodal"] is True
    frontend = DynamoFrontendCommand.from_config(reasoner, host="127.0.0.1", port=8000)
    assert frontend.arguments["discovery-backend"] == "etcd"
    assert reasoner.model_dump() == before


@pytest.mark.parametrize(
    "arguments",
    [
        {"max_num_seqs": 4},
        {"compilation-config": {}},
        {"speculative_config": {"method": "dflash"}},
        {"num_speculative_tokens": 11},
        {"mm_processor_cache_gb": 4},
        {"limit_mm_per_prompt": {"image": 1}},
    ],
)
def test_dynamo_arguments_cannot_override_engine_settings(monkeypatch, arguments):
    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", "1")
    monkeypatch.setenv("COSMOS3_DYNAMO__ARGUMENTS", json.dumps(arguments))
    with pytest.raises(ValueError, match="cannot override Reasoner engine settings"):
        DynamoWorkerStartupCommand.from_config(config())


def test_dynamo_discovery_backend_has_one_setting(monkeypatch):
    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", "1")
    monkeypatch.setenv("COSMOS3_DYNAMO__ARGUMENTS", '{"discovery_backend": "etcd"}')
    with pytest.raises(ValueError, match="COSMOS3_DYNAMO__DISCOVERY_BACKEND"):
        config()


@pytest.mark.parametrize("method", ["dflash", "ngram", "none"])
def test_dynamo_worker_keeps_streaming_constraints(monkeypatch, method):
    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", "1")
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "1")
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", method)
    monkeypatch.setenv("COSMOS3_MULTIMODAL__MAX_VIDEOS_PER_PROMPT", "2")
    monkeypatch.setenv(
        "COSMOS3_DYNAMO__ARGUMENTS", '{"endpoint": "dyn://custom.worker.generate"}'
    )
    reasoner = config()
    flags = _flags(DynamoWorkerStartupCommand.from_config(reasoner)._argv()[3:])
    assert flags["--no-async-scheduling"] is True
    assert flags["--mm-processor-cache-gb"] == "0"
    assert json.loads(flags["--limit-mm-per-prompt"]) == {"image": 32, "video": 2}
    assert reasoner.dynamo.streaming_endpoint == "custom.worker.streaming"
    if method == "none":
        assert "--speculative-config" not in flags
    else:
        speculative = json.loads(flags["--speculative-config"])
        assert speculative["method"] == {"dflash": "dflash", "ngram": "ngram_gpu"}[method]


def test_private_frontend_accepts_native_affinity_ttl(monkeypatch):
    frontend = pytest.importorskip("dynamo.frontend.main")
    monkeypatch.setenv("DYN_ROUTER_SESSION_AFFINITY_TTL_SECS", "300")
    command = DynamoFrontendCommand.from_config(config(), host="127.0.0.1", port=18200)
    argv = command._argv()
    assert argv[2] == "dynamo.frontend"
    monkeypatch.setattr(sys, "argv", argv[2:])
    parsed, _, _ = frontend.parse_args()
    assert parsed.session_affinity_ttl_secs == 300
    assert parsed.http_port == 18200

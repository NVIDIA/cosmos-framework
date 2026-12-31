# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""service.json's runtime passes arguments and variables through to vLLM and vllm-router as written; what the
service sets itself is refused before any process starts."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig
from cosmos_framework.posttrain.roles.rollout.serving.families import DEFAULT_FAMILY, load_family
from cosmos_framework.posttrain.roles.rollout.serving.processes import (
    engine_environment,
    extend_arguments,
    extend_environment,
    pin_dspark_model_runner,
    replay_engine_arguments,
    speculative_method,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _runtime(tmp_path: Path, **fields: object) -> RuntimeConfig:
    image, model = tmp_path / "image.sqsh", tmp_path / "model"
    image.write_bytes(b"image")
    model.mkdir(exist_ok=True)
    return RuntimeConfig(image=str(image), model_path=str(model), **fields)


def test_snapshot_optimizations_are_controlled_by_the_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = {
        "r3_snapshot_target_group_only": "POSTTRAIN_R3_TARGET_GROUP",
        "r3_skip_decode_snapshot": "POSTTRAIN_R3_SKIP_DECODE",
        "engine_core_numa_affinity": "POSTTRAIN_R3_NUMA",
    }
    for name, variable in settings.items():
        monkeypatch.setenv(variable, "1")
        with pytest.raises(ValueError, match="return_routed_experts"):
            _runtime(tmp_path, **{name: True})
        with pytest.raises(ValueError, match=name):
            _runtime(tmp_path, return_routed_experts=True, **{name: 1})
        with pytest.raises(ValueError, match=variable):
            _runtime(tmp_path, engine_environment={variable: "1"})
        options = {key: key == name for key in settings}
        runtime = _runtime(tmp_path, return_routed_experts=True, **options)
        assert runtime.requires_r3_patch
        env = extend_environment(runtime.r3_environment(snapshot_supported=True), {})
        assert {key for key in settings.values() if env[key] == "1"} == {variable}
    automatic = _runtime(tmp_path, return_routed_experts=True)
    assert not automatic.requires_r3_patch
    assert automatic.r3_environment(snapshot_supported=True) == {
        "POSTTRAIN_R3_TARGET_GROUP": "1",
        "POSTTRAIN_R3_SKIP_DECODE": "1",
        "POSTTRAIN_R3_NUMA": "0",
    }
    assert all(v == "0" for v in automatic.r3_environment(snapshot_supported=False).values())
    disabled = _runtime(tmp_path, return_routed_experts=True, r3_skip_decode_snapshot=False)
    assert disabled.r3_environment(snapshot_supported=True)["POSTTRAIN_R3_SKIP_DECODE"] == "0"
    env = extend_environment(_runtime(tmp_path).r3_environment(snapshot_supported=True), {})
    assert all(env[key] == "0" for key in settings.values())


def test_unset_passthrough_is_empty(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    assert (runtime.engine_arguments, runtime.engine_environment, runtime.router_arguments) == ((), {}, ())


def test_passthrough_is_kept_as_written(tmp_path: Path) -> None:
    runtime = _runtime(
        tmp_path,
        engine_arguments=["--max-logprobs", "40"],
        engine_environment={"VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": "1073741824"},
        router_arguments=["--max-payload-size", "1073741824"],
    )
    assert runtime.engine_arguments == ("--max-logprobs", "40")
    assert runtime.engine_environment == {"VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": "1073741824"}
    assert runtime.router_arguments == ("--max-payload-size", "1073741824")


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"engine_arguments": "--max-logprobs 40"}, "runtime.engine_arguments must be a list"),
        ({"router_arguments": ["--max-payload-size", 1024]}, r"runtime.router_arguments holds \[1024\]"),
        ({"engine_arguments": [""]}, r"runtime.engine_arguments holds \[''\]"),
        ({"engine_environment": ["VLLM_LOGGING_LEVEL=DEBUG"]}, "runtime.engine_environment must map"),
        ({"engine_environment": {"VLLM LOGGING": "DEBUG"}}, r"runtime.engine_environment \['VLLM LOGGING'\]"),
        ({"engine_environment": {"VLLM_LOGGING_LEVEL": 10}}, r"runtime.engine_environment \['VLLM_LOGGING_LEVEL'\]"),
    ],
)
def test_malformed_passthrough_names_its_field(tmp_path: Path, fields: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _runtime(tmp_path, **fields)


def test_load_format_defaults_to_the_checkpoint(tmp_path: Path) -> None:
    assert _runtime(tmp_path).load_format == "auto"
    assert _runtime(tmp_path, load_format="dummy", weight_updates=True).load_format == "dummy"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"load_format": "safetensors"}, "runtime.load_format must be auto|dummy"),
        ({"load_format": "dummy"}, "runtime.load_format dummy requires runtime.weight_updates"),
    ],
)
def test_malformed_load_format_is_refused(tmp_path: Path, fields: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _runtime(tmp_path, **fields)


def test_arguments_follow_the_service_command() -> None:
    command = ["vllm-router", "--port", "18100", "--policy", "consistent_hash"]
    extended = extend_arguments(command, ("--max-payload-size", "1048576"), "router_arguments")
    assert extended == [*command, "--max-payload-size", "1048576"]
    assert command == ["vllm-router", "--port", "18100", "--policy", "consistent_hash"]


@pytest.mark.parametrize(
    "extra",
    [("--port", "1"), ("--port=1",), ("--max_model_len", "4096"), ("--max-model-len=4096",), ("-asc", "2")],
)
def test_an_argument_the_service_sets_is_refused(extra: tuple[str, ...]) -> None:
    command = ["server", "model", "--port", "18101", "--max-model-len", "32768", "--api-server-count", "1"]
    with pytest.raises(ValueError, match="runtime.engine_arguments sets"):
        extend_arguments(command, extra, "engine_arguments")


def test_the_router_policy_is_the_service_s_own() -> None:
    command = ["vllm-router", "--port", "18100", "--policy", "consistent_hash", "--disable-retries"]
    with pytest.raises(ValueError, match=r"runtime.router_arguments sets \['--policy'\]"):
        extend_arguments(command, ("--policy", "round_robin"), "router_arguments")


def test_a_model_family_argument_is_the_service_s_own() -> None:
    # The family's engine arguments are part of the command the service builds.
    own = [argument for argument in load_family(DEFAULT_FAMILY).engine_arguments() if argument.startswith("--")]
    assert own
    with pytest.raises(ValueError, match="runtime.engine_arguments sets"):
        extend_arguments(["server", *load_family(DEFAULT_FAMILY).engine_arguments()], (own[0], "x"), "engine_arguments")


def test_variables_join_the_inherited_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "INFO")
    env = extend_environment({"VLLM_API_KEY": "token"}, {"VLLM_LOGGING_LEVEL": "DEBUG", "VLLM_X": "1"})
    assert env["VLLM_LOGGING_LEVEL"] == "DEBUG" and env["VLLM_X"] == "1" and env["VLLM_API_KEY"] == "token"
    assert env["PATH"] == os.environ["PATH"]


def test_a_variable_the_service_sets_is_refused() -> None:
    with pytest.raises(ValueError, match=r"runtime.engine_environment sets \['VLLM_API_KEY'\]"):
        extend_environment({"VLLM_API_KEY": "token", "TMPDIR": "/t"}, {"VLLM_API_KEY": "mine"})


def test_engines_isolate_writable_caches_without_overriding_image_cubins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FLASHINFER_CUBIN_DIR", raising=False)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "inherited-shared-cache"))
    own = {"HF_HOME": str(tmp_path / "huggingface"), "XDG_CACHE_HOME": str(tmp_path)}
    first = engine_environment(own, {}, tmp_path, 0)
    second = engine_environment(own, {}, tmp_path, 1)
    autotune = "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"
    assert engine_environment(own, {}, tmp_path, 0)[autotune] != first[autotune]
    assert engine_environment(own, {autotune: "/site/local"}, tmp_path, 0)[autotune] == "/site/local"
    for key in (
        "VLLM_CACHE_ROOT",
        "TRITON_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
        "FLASHINFER_WORKSPACE_BASE",
        "CUDA_CACHE_PATH",
    ):
        assert Path(first[key]).is_relative_to(tmp_path / "cache/engine-0")
        assert Path(second[key]).is_relative_to(tmp_path / "cache/engine-1")
    assert "TRITON_CACHE_DIR" not in first and "TRITON_CACHE_DIR" not in second
    assert first["HF_HOME"] == second["HF_HOME"] == own["HF_HOME"]
    assert "FLASHINFER_CUBIN_DIR" not in first and "FLASHINFER_CUBIN_DIR" not in second
    with pytest.raises(ValueError, match="runtime.engine_environment sets"):
        engine_environment(own, {"TRITON_CACHE_DIR": str(tmp_path / "shared")}, tmp_path, 0)
    installed = str(tmp_path / "installed-cubins")
    selected = str(tmp_path / "selected-cubins")
    monkeypatch.setenv("FLASHINFER_CUBIN_DIR", installed)
    assert engine_environment({}, {}, tmp_path, 0)["FLASHINFER_CUBIN_DIR"] == installed
    assert engine_environment({}, {"FLASHINFER_CUBIN_DIR": selected}, tmp_path, 0)["FLASHINFER_CUBIN_DIR"] == selected
    node = tmp_path / "posttrain-42"
    node.mkdir()
    monkeypatch.setenv("POSTTRAIN_NODE_CACHE_ROOT", str(node))
    first = engine_environment(own, {}, tmp_path, 0)
    restart = engine_environment(own, {}, tmp_path, 0)
    for key in (
        "VLLM_CACHE_ROOT",
        "TRITON_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "FLASHINFER_WORKSPACE_BASE",
        autotune,
    ):
        assert Path(first[key]).is_relative_to(node) and first[key] != restart[key]
    assert "TRITON_CACHE_DIR" not in first and first["FLASHINFER_CUBIN_DIR"] == installed


@pytest.mark.parametrize(
    ("arguments", "inherited", "expected"),
    [
        pytest.param(("--speculative-config", '{"method": "dspark", "model": "/d"}'), {}, "1", id="dspark"),
        pytest.param(('--speculative-config={"method": "dspark"}',), {}, "1", id="dspark-equals-form"),
        pytest.param(
            ("--speculative-config", '{"method": "dspark"}'), {"VLLM_USE_V2_MODEL_RUNNER": "0"}, "0", id="kept"
        ),
        pytest.param(("--speculative_config", '{"method":"dspark"}'), {}, "1", id="dspark-underscore-form"),
        pytest.param(("-sc", '{"method": "dspark"}'), {}, "1", id="dspark-short-form"),
        pytest.param(
            ("--speculative-config", '{"method": "ngram"}', "--speculative-config", '{"method": "dspark"}'),
            {},
            "1",
            id="last-wins-like-vllm",
        ),
        pytest.param(
            ("--speculative-config", '{"method": "dspark"}', "--speculative_config", '{"method": "ngram"}'),
            {},
            None,
            id="last-ngram-wins",
        ),
        pytest.param(("--speculative-config", '{"method": "ngram"}'), {}, None, id="other-method"),
        pytest.param(("--enforce-eager",), {}, None, id="no-draft"),
    ],
)
def test_dspark_engine_pins_the_v2_model_runner_unless_the_environment_chooses(
    arguments: tuple[str, ...], inherited: dict[str, str], expected: str | None
) -> None:
    """vLLM 0.30.0 implements DSpark only in its V2 model runner, which it may otherwise not select."""
    env = pin_dspark_model_runner(dict(inherited), arguments)
    assert env.get("VLLM_USE_V2_MODEL_RUNNER") == expected


@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        pytest.param(("--speculative-config", "not-json"), "needs a JSON object", id="not-json"),
        pytest.param(("--speculative-config", "[1]"), "needs a JSON object", id="not-an-object"),
        pytest.param(("--speculative-config",), "needs a JSON object", id="no-value"),
        pytest.param(("--speculative-config.method", "dspark"), "one --speculative-config JSON", id="dotted"),
        pytest.param(("-sc.method", "dspark"), "one --speculative-config JSON", id="dotted-short"),
        pytest.param(("--specu", '{"method": "dspark"}'), "one --speculative-config JSON", id="abbreviated"),
        pytest.param(("--spec-method", "dspark"), "one --speculative-config JSON", id="spec-method"),
    ],
)
def test_speculative_method_refuses_arguments_it_cannot_resolve_as_the_engine_does(
    arguments: tuple[str, ...], match: str
) -> None:
    """vLLM merges dotted and --spec-* forms into the config; the runner choice must not read another method."""
    with pytest.raises(ValueError, match=match):
        speculative_method(arguments)
    assert speculative_method(("--specialize-active-lora", "--enforce-eager")) is None


def test_runner_pin_reads_the_method_vllm_infers_from_the_draft(tmp_path: Path) -> None:
    """With ``method`` omitted vLLM infers DSpark from the draft; the runner choice reads the same method."""
    draft = tmp_path / "drafter_init"
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({"speculators_config": {"algorithm": "dspark"}}))
    arguments = ["--speculative_config", json.dumps({"model": str(draft), "num_speculative_tokens": 7})]
    runtime = _runtime(tmp_path, engine_arguments=arguments)
    assert speculative_method(runtime.engine_arguments) == "dspark"
    assert pin_dspark_model_runner({}, runtime.engine_arguments)["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    plain = ["--speculative-config", json.dumps({"model": str(tmp_path / "plain")})]
    assert "VLLM_USE_V2_MODEL_RUNNER" not in pin_dspark_model_runner({}, plain)
    for override in (
        ["--speculative-config.method", "dspark"],
        ["-sc.rejection_sample_method", "block"],
        ['--specu={"rejection_sample_method":"block"}'],
        ["--config", "vllm.yaml"],
    ):
        with pytest.raises(ValueError, match="one --speculative-config JSON"):
            _runtime(tmp_path, engine_arguments=[*arguments, *override])


_ADAPTIVE_DRAFT = {
    "method": "dspark",
    "model": "/draft",
    "num_speculative_tokens": 8,
    "draft_sample_method": "probabilistic",
    "rejection_sample_method": "block",
    "enable_adaptive_verification": True,
}


@pytest.mark.parametrize(
    ("arguments", "routed_experts", "guard"),
    [
        pytest.param(
            [part for key, value in _ADAPTIVE_DRAFT.items() for part in (f"-sc.{key}", str(value).lower())],
            True,
            "records no routed experts",
            id="dotted-short-flag-with-r3",
        ),
        pytest.param(["--specu", json.dumps(_ADAPTIVE_DRAFT)], False, "the ranks do not share", id="abbreviated-tp8"),
    ],
)
def test_runtime_refuses_speculative_spellings_that_skip_its_guards(
    tmp_path: Path, arguments: list[str], routed_experts: bool, guard: str
) -> None:
    """vLLM 0.30.0 merges ``-sc.<key>`` into one ``-sc`` object and reads ``--specu`` as ``--speculative-config``.
    Read as no speculation, either spelling would pass adaptive verification by the routing-replay and TP guards;
    the runtime refuses both, and the same draft as one JSON object meets the guard."""
    topology = {"tensor_parallel_size": 8, "nodes_per_replica": 2, "return_routed_experts": routed_experts}
    with pytest.raises(ValueError, match="one --speculative-config JSON"):
        _runtime(tmp_path, engine_arguments=arguments, **topology)
    with pytest.raises(ValueError, match=guard):
        _runtime(tmp_path, engine_arguments=["--speculative-config", json.dumps(_ADAPTIVE_DRAFT)], **topology)


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        pytest.param(["--load-format=dummy"], "runtime.load_format", id="load-format"),
        pytest.param(["--load_format", "dummy"], "runtime.load_format", id="underscore"),
        pytest.param(["--load", "dummy"], "runtime.load_format", id="abbreviated"),
        pytest.param(["--enable-return-routed-experts"], "runtime.return_routed_experts", id="routed-experts"),
        pytest.param(["--no-enable-return-routed-experts"], "runtime.return_routed_experts", id="no-routed-experts"),
    ],
)
def test_typed_engine_flags_are_refused_in_the_passthrough(tmp_path: Path, arguments: list[str], field: str) -> None:
    """The service passes these flags from their fields, and only off the default: a passthrough value would reach
    vLLM while the service's checks and the first publication read the field."""
    with pytest.raises(ValueError, match=field):
        _runtime(tmp_path, engine_arguments=arguments)
    _runtime(tmp_path, engine_arguments=["--enable-prefix-caching", "--max-num-batched-tokens", "16384"])


def test_a_config_file_is_refused_in_the_passthrough(tmp_path: Path) -> None:
    """vLLM expands a --config file into engine arguments, which would reach the engine past every check above, on a
    single node as on several."""
    with pytest.raises(ValueError, match="cannot pass --config"):
        _runtime(tmp_path, engine_arguments=["--config", "engine.yaml"])


@pytest.mark.parametrize(
    ("method", "weight_updates", "warned"),
    [
        pytest.param("block", True, True, id="rl-block"),
        pytest.param("standard", True, False, id="rl-standard"),
        pytest.param("block", False, False, id="no-weight-updates"),
    ],
)
def test_rl_engine_warns_about_block_verification(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, method: str, weight_updates: bool, warned: bool
) -> None:
    """Warn at configuration time about the block patch that the launcher requires before starting the engine."""
    draft = {"method": "dspark", "model": "/draft", "num_speculative_tokens": 8, "rejection-sample-method": method}
    with caplog.at_level(logging.WARNING, logger="cosmos_framework.posttrain.config.speculative"):
        _runtime(tmp_path, weight_updates=weight_updates, engine_arguments=["--speculative-config", json.dumps(draft)])
    assert ("--require-block-verification" in caplog.text) is warned


def test_replay_engine_capacity() -> None:
    other = ("--max-num-batched-tokens", "16384")
    for extra, expected in (
        ((), ("--max-logprobs", "21")),
        (("--max-logprobs", "10"), ("--max-logprobs", "21")),
        (("--max_logprobs=8",), ("--max_logprobs=21",)),
        (("--max-logprobs=21",), ("--max-logprobs=21",)),
        (("--max-logprobs", "64"), ("--max-logprobs", "64")),
        (("--max-logprobs=-1",), ("--max-logprobs=-1",)),
    ):
        assert replay_engine_arguments(other + extra, 21) == other + expected
        assert replay_engine_arguments(other + extra, 0) == other + extra

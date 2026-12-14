# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import os

import pytest
from cosmos3_serving.configs.generator import GeneratorConfig

from conftest import host, use_host


def test_defaults_do_not_probe_hardware(monkeypatch):
    from cosmos3_serving.configs.reasoner import ReasonerConfig
    from cosmos3_serving.model import hardware

    def unexpected_probe():
        raise AssertionError("Hardware defaults must be resolved explicitly")

    monkeypatch.setattr(hardware, "current_host", unexpected_probe)
    assert GeneratorConfig().memory.unified_memory is None
    assert ReasonerConfig().core.precision is None


def test_generator_defaults_resolve_from_current_host_and_env(monkeypatch, tmp_path):
    inferred = GeneratorConfig(model={"workspace": tmp_path})
    explicit = GeneratorConfig(
        memory={"unified_memory": False}, runtime={"visible_devices": None}
    )
    use_host(host(unified=True))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")

    inferred.resolve()
    explicit.resolve()
    assert inferred.memory.unified_memory is True
    assert inferred.runtime.visible_devices == "2,3"
    assert explicit.memory.unified_memory is False
    assert explicit.runtime.visible_devices is None
    assert inferred.model.model_path == tmp_path / "cosmos3-gen"
    assert inferred.model.checkpoint_label == "default"
    before = inferred.model_dump()
    assert inferred.resolve().model_dump() == before


def test_generator_nested_defaults_are_independent():
    first = GeneratorConfig()
    first.memory.offload_mode = "layer"
    first.runtime.visible_devices = "0"
    first.prompt_upsampling.extra_body["seed"] = 42

    second = GeneratorConfig()
    assert second.memory.offload_mode == "none"
    assert second.runtime.visible_devices is None
    assert second.prompt_upsampling.extra_body == {}
def load():
    return GeneratorConfig().resolve()


def _split(config):
    parallelism = config.parallelism
    return (
        parallelism.cfg_size,
        parallelism.tp_size,
        parallelism.ulysses_size,
        parallelism.dp_replicas,
    )


@pytest.mark.parametrize(
    "num_gpus,profile,split",
    [(4, "latency", (2, 1, 2, 1)), (4, "throughput", (1, 1, 1, 4))],
)
def test_num_gpus_derives_split(num_gpus, profile, split):
    os.environ["COSMOS3_CORE__NUM_GPUS"] = str(num_gpus)
    os.environ["COSMOS3_CORE__PERFORMANCE_PROFILE"] = profile
    config = load()
    assert _split(config) == split
    assert config.core.num_gpus == num_gpus


def test_explicit_split_matching_num_gpus():
    os.environ["COSMOS3_CORE__NUM_GPUS"] = "2"
    os.environ["COSMOS3_PARALLELISM__DP_REPLICAS"] = "2"
    os.environ["COSMOS3_CORE__PERFORMANCE_PROFILE"] = "throughput"
    config = load()
    assert config.core.num_gpus == 2
    assert _split(config) == (1, 1, 1, 2)


def test_unsupported_generator_core_rejected():
    os.environ["COSMOS3_CORE__MODEL_VARIANT"] = "edge-droid"
    os.environ["COSMOS3_CORE__PRECISION"] = "fp8"
    with pytest.raises(ValueError, match="unsupported generator core"):
        load()


def test_guardrail_and_offload_groups():
    os.environ["COSMOS3_GUARDRAILS__ENABLE_VIDEO"] = "0"
    os.environ["COSMOS3_MEMORY__OFFLOAD_MODE"] = "model"
    config = load()
    assert config.guardrails.enable_video is False
    assert config.guardrails.enable_text is True
    assert config.memory.offload_mode == "model"


def test_api_key_is_secret():
    os.environ.update(
        {
            "COSMOS3_PROMPT_UPSAMPLING__ENABLED": "1",
            "COSMOS3_PROMPT_UPSAMPLING__ENDPOINT_URL": "https://example.com",
            "COSMOS3_PROMPT_UPSAMPLING__MODEL": "model",
            "COSMOS3_PROMPT_UPSAMPLING__API_KEY": "secret-value",
        }
    )
    config = load()
    assert "secret-value" not in repr(config)
    assert "secret-value" not in config.model_dump_json()
    assert config.prompt_upsampling.api_key.get_secret_value() == "secret-value"


def test_child_config_roundtrip_ignores_env(monkeypatch):
    from cosmos3_serving.commands import GeneratorCommand
    from cosmos3_serving.commands.generator import load_config

    os.environ.update(
        {
            "COSMOS3_PROMPT_UPSAMPLING__ENABLED": "1",
            "COSMOS3_PROMPT_UPSAMPLING__ENDPOINT_URL": "https://example.com",
            "COSMOS3_PROMPT_UPSAMPLING__MODEL": "model",
            "COSMOS3_PROMPT_UPSAMPLING__API_KEY": "secret-value",
            "COSMOS3_PARALLELISM__DP_REPLICAS": "2",
            "COSMOS3_CORE__NUM_GPUS": "2",
            "COSMOS3_CORE__PERFORMANCE_PROFILE": "throughput",
            "COSMOS3_ACCELERATION__CACHE_CONFIG": '{"sea_threshold": 0.123}',
        }
    )
    parent = load()
    command = GeneratorCommand.from_config(parent)
    assert "secret-value" not in repr(command)
    assert "secret-value" not in command.environment["COSMOS3_GENERATOR_CONFIG"]
    for key in [key for key in os.environ if key.startswith("COSMOS3_")]:
        monkeypatch.delenv(key)
    for key, value in command.environment.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("COSMOS3_SERVER__HTTP_API_PORT", "9999")
    child = load_config()
    assert child.model_dump() == parent.model_dump()
    assert child.prompt_upsampling.api_key.get_secret_value() == "secret-value"
    assert child.server.http_api_port == parent.server.http_api_port != 9999


def test_generator_disables_quack_fp8_unless_overridden(monkeypatch):
    from cosmos3_serving.commands import GeneratorCommand

    monkeypatch.delenv("VLLM_OMNI_USE_QUACK_FP8", raising=False)
    command = GeneratorCommand.from_config(GeneratorConfig())
    assert command.environment["VLLM_OMNI_USE_QUACK_FP8"] == "0"
    # The launch plan logs each command's repr.
    assert " VLLM_OMNI_USE_QUACK_FP8=0 " in repr(command)
    monkeypatch.setenv("VLLM_OMNI_USE_QUACK_FP8", "1")
    assert GeneratorCommand.from_config(GeneratorConfig()).environment["VLLM_OMNI_USE_QUACK_FP8"] == "1"


def test_generator_lifts_omni_request_timeout_unless_overridden(monkeypatch):
    from cosmos3_serving.commands import GeneratorCommand

    monkeypatch.delenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", raising=False)
    timeout = GeneratorCommand.from_config(GeneratorConfig()).environment["VLLM_OMNI_DLO_DP_WAVE_TIMEOUT"]
    # Multiview requests run longer than vLLM-Omni's 600 s default.
    assert float(timeout) >= 3600
    monkeypatch.setenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", "900")
    assert GeneratorCommand.from_config(GeneratorConfig()).environment["VLLM_OMNI_DLO_DP_WAVE_TIMEOUT"] == "900"

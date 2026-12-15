# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import logging
import os

import pytest
from cosmos3_serving import parse_config
from cosmos3_serving.configs.generator import GeneratorConfig
from cosmos3_serving.configs.reasoner import (
    ReasonerConfig,
    StreamingConfig,
    StreamingSettings,
)
from cosmos3_serving.launcher import build_launcher

from conftest import config, reasoner_workspace
@pytest.mark.parametrize(
    "variant,precision,num_gpus", [("nano", "bf16", 2), ("edge", "nvfp4", 1)]
)
def test_unsupported_core_rejected(variant, precision, num_gpus):
    os.environ["COSMOS3_CORE__NUM_GPUS"] = str(num_gpus)
    with pytest.raises(ValueError, match="unsupported reasoner core"):
        config(model_variant=variant, precision=precision)


def test_core_mismatch_with_checkpoint():
    checkpoint = reasoner_workspace("nano", "bf16") / "cosmos3-gen"
    os.environ["COSMOS3_MODEL__MODEL_PATH"] = str(checkpoint)
    os.environ["COSMOS3_CORE__PRECISION"] = "fp8"
    with pytest.raises(ValueError, match=r"precision=fp8 \(checkpoint: bf16\)"):
        ReasonerConfig().resolve()
def test_streaming_standalone():
    os.environ["COSMOS3_STREAMING__ENABLED"] = "1"
    os.environ["COSMOS3_STREAMING__MAX_SESSIONS"] = "3"
    assert StreamingSettings().max_sessions == 3
    assert ReasonerConfig().streaming.max_sessions == 3
    assert StreamingConfig().max_sessions == 2


def test_streaming_environment_round_trips(monkeypatch):
    original = StreamingConfig(enabled=True, max_sessions=5)
    for name, value in original.environment().items():
        monkeypatch.setenv(name, value)
    assert StreamingSettings().model_dump() == original.model_dump()
def test_logged_config_masks_upsampler_credentials_and_endpoint(caplog):
    os.environ["COSMOS3_MODEL_TYPE"] = "generator"
    os.environ["COSMOS3_PROMPT_UPSAMPLING__ENABLED"] = "1"
    url = "https://upsampler.example.com/private-endpoint"
    os.environ["COSMOS3_PROMPT_UPSAMPLING__ENDPOINT_URL"] = url
    os.environ["COSMOS3_PROMPT_UPSAMPLING__MODEL"] = "model"
    os.environ["COSMOS3_PROMPT_UPSAMPLING__API_KEY"] = "secret-value"
    with caplog.at_level(logging.INFO, logger="cosmos3_serving"):
        resolved = parse_config()
    assert resolved.prompt_upsampling.endpoint_url == url
    assert url not in build_launcher(resolved).format_plan()
    assert url not in caplog.text
    assert "secret-value" not in caplog.text
    assert "**********" in caplog.text
    [message] = [r.getMessage() for r in caplog.records if "Resolved" in r.getMessage()]
    lines = message.splitlines()
    assert lines[0] == "Resolved generator config:"
    assert len(lines) == len(GeneratorConfig.model_fields)
    assert "  parallelism: cfg_size=1 tp_size=1 ulysses_size=1 dp_replicas=1" in lines


def test_speculative_settings_have_only_individual_parameters(monkeypatch):
    from cosmos3_serving.commands.vllm_startup import build_engine_args

    for name, value in {
        "SPECULATIVE__METHOD": "ngram",
        "SPECULATIVE__NUM_SPECULATIVE_TOKENS": "9",
        "SPECULATIVE__PROMPT_LOOKUP_MIN": "3",
        "SPECULATIVE__PROMPT_LOOKUP_MAX": "8",
        "ACCELERATION__ATTENTION_BACKEND": "TRITON_ATTN",
        "ACCELERATION__ASYNC_SCHEDULING": "0",
        "DYNAMO__WORKER": "1",
    }.items():
        monkeypatch.setenv(f"COSMOS3_{name}", value)
    resolved = config()
    assert build_engine_args(resolved)["speculative_config"] == {
        "method": "ngram_gpu",
        "num_speculative_tokens": 9,
        "prompt_lookup_min": 3,
        "prompt_lookup_max": 8,
    }
    before = resolved.model_dump()
    assert resolved.resolve().model_dump() == before


def test_nested_defaults_are_independent_between_configs():
    first = ReasonerConfig()
    first.speculative.num_speculative_tokens = 11
    first.batching.max_num_seqs = 8
    first.memory.gpu_memory_headroom_gib = 7.0
    first.acceleration.compilation_config = {"custom_ops": ["all"]}
    first.dynamo.arguments["discovery_backend"] = "etcd"

    second = ReasonerConfig()
    assert second.speculative.num_speculative_tokens is None
    assert second.batching.max_num_seqs is None
    assert second.memory.gpu_memory_headroom_gib == 1.0
    assert second.acceleration.compilation_config is None
    assert second.dynamo.arguments == {}

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Resolved configs describe active features across logs and process boundaries."""

import asyncio
import json
import logging
from pathlib import Path

import pytest

from cosmos3_serving.commands import GeneratorCommand
from cosmos3_serving.commands.generator import API_KEY_ENV, load_config
from cosmos3_serving.commands.vllm_startup import build_engine_args
from cosmos3_serving.configs import GeneratorConfig, ReasonerConfig, parse_config
from cosmos3_serving.configs.reasoner import StreamingSettings
from cosmos3_serving.launcher import build_launcher

from conftest import reasoner_workspace


def test_reasoner_disabled_groups_are_unused_and_roundtrip(monkeypatch):
    config = ReasonerConfig(
        core={"precision": "bf16"},
        model={"workspace": reasoner_workspace(draft=False)},
        speculative={"method": "none", "num_speculative_tokens": 5},
        streaming={
            "enabled": False, "max_sessions": 9, "max_video_segments": 12,
            "idle_timeout_s": 30, "rest_idle_timeout_s": 10,
        },
        dynamo={
            "worker": False, "frontend_port": 9999, "discovery_backend": "etcd",
            "arguments": {"namespace": "unused"}, "streaming_endpoint": "unused",
        },
        multimodal={"video_pruning_rate": 0, "video_pruning_method": "evs"},
    ).resolve()
    assert config.speculative.method == "none"
    assert all(value is None for value in config.speculative.model_dump(exclude={"method"}).values())
    assert config.streaming.model_dump() == {
        "enabled": False, "max_sessions": None, "max_video_segments": None,
        "idle_timeout_s": None, "rest_idle_timeout_s": None,
    }
    assert config.streaming.min_images == 0
    assert config.dynamo.model_dump() == {
        "worker": False, "frontend_port": None, "discovery_backend": None, "arguments": {},
        "streaming_endpoint": None,
    }
    assert config.multimodal.video_pruning_method is None
    arguments = build_engine_args(config)
    assert arguments["speculative_config"] is None
    assert arguments["video_pruning_method"] is None
    command = build_launcher(config).main
    assert "--speculative-config" not in command._argv()
    assert "--video-pruning-method" not in command._argv()
    monkeypatch.setenv("COSMOS3_STREAMING__MAX_SESSIONS", "99")
    for name, value in command.environment.items():
        monkeypatch.setenv(name, value)
        assert value != "None"
    assert StreamingSettings().model_dump() == config.streaming.model_dump()
    before = config.model_dump()
    assert config.resolve().model_dump() == before
    assert ReasonerConfig(**json.loads(config.model_dump_json())).resolve().model_dump() == before


@pytest.mark.parametrize("method", ["dflash", "ngram"])
def test_speculative_modes_clear_only_the_other_modes_parameters(method):
    config = ReasonerConfig(
        model={"workspace": reasoner_workspace()},
        speculative={
            "method": method, "num_speculative_tokens": 5,
            "attention_backend": "FLASH_ATTN", "prompt_lookup_min": 3,
            "prompt_lookup_max": 9,
        },
    ).resolve()
    assert config.speculative.num_speculative_tokens == 5
    if method == "dflash":
        assert config.speculative.dflash_model_path.is_dir()
        assert config.speculative.attention_backend == "FLASH_ATTN"
        assert config.speculative.prompt_lookup_min is None
        assert config.speculative.prompt_lookup_max is None
    else:
        assert config.speculative.dflash_model_path is None
        assert config.speculative.attention_backend is None
        assert config.speculative.prompt_lookup_min == 3
        assert config.speculative.prompt_lookup_max == 9


def test_generator_disabled_groups_clear_parameters_and_secrets(monkeypatch):
    config = GeneratorConfig(
        guardrails={
            "enable_text": False, "enable_video": False, "enable_siglip": True,
            "path": "/unused/guards", "qwen3guard_max_input_tokens": 1024,
            "qwen3guard_enforce_eager": True,
        },
        memory={"text_guard_offload": True, "video_guard_offload": True},
        acceleration={
            "cache_backend": "none",
            "enable_vae_parallelism": False, "vae_spatial_temporal_chunk_size": 4,
        },
        prompt_upsampling={
            "enabled": False, "endpoint_url": "https://unused.example", "model": "unused",
            "api_key": "unused-secret", "template_style": "reasoner", "timeout_s": 10,
            "max_tokens": 100, "temperature": 0.5, "top_p": 0.8, "top_k": 10,
            "extra_body": {"unused": True},
        },
    ).resolve()
    assert config.guardrails.path is None
    assert config.guardrails.enable_siglip is False
    assert config.guardrails.qwen3guard_max_input_tokens is None
    assert config.guardrails.qwen3guard_enforce_eager is None
    assert config.memory.text_guard_offload is False
    assert config.memory.video_guard_offload is False
    assert config.acceleration.cache_config is None
    assert config.acceleration.vae_spatial_temporal_chunk_size is None
    # The fast path is independent of VAE parallelism.
    assert config.acceleration.vae_fast_path == "channels_last"
    assert json.loads(config.prompt_upsampling.model_dump_json()) == {
        "enabled": False, "endpoint_url": "", "model": "", "api_key": "",
        "template_style": None, "timeout_s": None, "max_tokens": None,
        "temperature": None, "top_p": None, "top_k": None, "extra_body": {},
    }
    before = config.model_dump()
    assert config.resolve().model_dump() == before
    assert GeneratorConfig(**json.loads(config.model_dump_json())).model_dump() == before
    command = GeneratorCommand.from_config(config)
    assert command.environment[API_KEY_ENV] == ""
    for name, value in command.environment.items():
        monkeypatch.setenv(name, value)
    assert load_config().model_dump() == before


@pytest.mark.parametrize("text,video", [(True, False), (False, True), (True, True)])
def test_guardrails_preserve_settings_for_enabled_filters(text, video):
    config = GeneratorConfig(
        guardrails={
            "enable_text": text, "enable_video": video, "enable_siglip": True,
            "path": "/guards", "qwen3guard_max_input_tokens": 1024,
            "qwen3guard_enforce_eager": True,
        },
        memory={"text_guard_offload": True, "video_guard_offload": True},
    ).resolve()
    assert config.guardrails.path == Path("/guards")
    assert config.guardrails.enable_siglip is video
    assert config.guardrails.qwen3guard_max_input_tokens == (1024 if text else None)
    assert config.guardrails.qwen3guard_enforce_eager == (True if text else None)
    assert config.memory.text_guard_offload is text
    assert config.memory.video_guard_offload is video


@pytest.mark.parametrize("gpus,enabled,chunk", [(1, True, None), (2, False, None), (2, True, 4)])
def test_vae_chunking_requires_active_parallelism(gpus, enabled, chunk):
    config = GeneratorConfig(
        core={"num_gpus": gpus},
        acceleration={"enable_vae_parallelism": enabled, "vae_spatial_temporal_chunk_size": 4},
    ).resolve()
    assert config.acceleration.vae_spatial_temporal_chunk_size == chunk
    assert config.acceleration.enable_vae_parallelism is (chunk is not None)


def test_disabled_streaming_plugin_does_not_initialize_routes(monkeypatch):
    from cosmos3_serving.plugins.streaming import StreamingEndpointPlugin

    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "0")
    plugin = StreamingEndpointPlugin()
    plugin.attach_router(object())
    asyncio.run(plugin.init_state(None, None, None))
    assert plugin._app is None


@pytest.mark.parametrize("kind", ["reasoner", "generator"])
def test_logs_describe_resolved_disabled_features(monkeypatch, caplog, kind):
    monkeypatch.setenv("COSMOS3_MODEL_TYPE", kind)
    if kind == "reasoner":
        monkeypatch.setenv("COSMOS3_MODEL__WORKSPACE", str(reasoner_workspace(draft=False)))
        monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", "none")
        monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "0")
        monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", "0")
    else:
        monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__ENABLED", "0")
        monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__API_KEY", "unused-secret")
        monkeypatch.setenv("COSMOS3_GUARDRAILS__ENABLE_TEXT", "0")
        monkeypatch.setenv("COSMOS3_GUARDRAILS__ENABLE_VIDEO", "0")
    with caplog.at_level(logging.INFO, logger="cosmos3_serving"):
        parse_config()
    message = next(record.message for record in caplog.records if "Resolved" in record.message)
    if kind == "reasoner":
        assert "speculative: method=none num_speculative_tokens=null dflash_model_path=null attention_backend=null prompt_lookup_min=null prompt_lookup_max=null" in message
        assert "streaming: enabled=false max_sessions=null" in message
        assert "dynamo: worker=false frontend_port=null discovery_backend=null arguments={}" in message
    else:
        assert 'prompt_upsampling: enabled=false endpoint_url="" model="" api_key="" template_style=null' in message
        assert "guardrails: path=null enable_text=false enable_video=false enable_siglip=false" in message
        assert "unused-secret" not in message

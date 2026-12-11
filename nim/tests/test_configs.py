# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import logging
import os
from pathlib import Path

import pytest
from cosmos3_serving.commands.vllm_startup import build_engine_args
from cosmos3_serving.configs import ReasonerConfig, parse_config

from conftest import config, host, reasoner_workspace


@pytest.mark.parametrize(
    "gpu,variant,precision,method,cap",
    [
        ("NVIDIA L20", "edge", "bf16", "dflash", 0.80),
        ("NVIDIA L20", "edge", "fp8", "dflash", 0.80),
        ("NVIDIA L20", "edge", "fp8", "none", 0.70),
        ("NVIDIA L20", "nano", "fp8", "dflash", 0.80),
        ("NVIDIA L20", "edge", "bf16", "none", 0.80),
        ("NVIDIA L20", "nano", "bf16", "dflash", 0.91),
        ("NVIDIA L20", "nano", "fp8", "none", 0.91),
        ("NVIDIA L40S", "edge", "bf16", "dflash", 0.91),
    ],
)
def test_l20_video_memory(monkeypatch, gpu, variant, precision, method, cap):
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", method)
    device = host(gpu, 44.39, sm="sm_89")
    settings = dict(hardware=device, model_variant=variant, precision=precision)
    memory = config(**settings).memory
    assert memory.gpu_memory_utilization == pytest.approx(cap)
    monkeypatch.setenv("COSMOS3_MEMORY__GPU_MEMORY_UTILIZATION", "0.85")
    assert config(**settings).memory.gpu_memory_utilization == 0.85


def test_reasoner_defaults():
    result = config()
    assert isinstance(result, ReasonerConfig)
    assert (
        result.model.model_path
        == Path(os.environ["COSMOS3_MODEL__WORKSPACE"]) / "cosmos3-gen"
    )
    assert result.core.num_gpus == 1
    assert (
        result.speculative.dflash_model_path
        == result.model.model_path / "dflash-nano-bf16-v1"
    )
    assert result.served_model_name == "nvidia/cosmos3-nano-reasoner"
    assert (
        result.batching.max_num_seqs,
        result.batching.max_model_len,
        result.batching.max_num_batched_tokens,
    ) == (256, -1, 16384)
    assert result.memory.gpu_memory_utilization == pytest.approx(0.91)
    assert result.acceleration.kv_cache_dtype is None
    assert result.acceleration.linear_backend == "torch"
    assert result.speculative.num_speculative_tokens == 7
    assert result.multimodal.video_pruning_rate == 0.6
    assert result.acceleration.compilation_config["cudagraph_mm_encoder"] is True
    assert result.acceleration.compilation_config["custom_ops"] == ["+rotary_embedding"]


@pytest.mark.parametrize(
    "name,memory,unified,seqs,utilization,graphs",
    [
        # Discrete GPUs whose free share exceeds the cap get the cap.
        ("NVIDIA H100", 80, False, 256, 0.91, True),
        ("RTX PRO 4500", 32, False, 8, 0.91, False),
        ("NVIDIA GB10 Graphics Device", 128, True, 256, 0.68828125, False),
    ],
)
def test_hardware_defaults(name, memory, unified, seqs, utilization, graphs):
    result = config(hardware=host(name, memory, unified=unified))
    assert result.batching.max_num_seqs == seqs
    assert result.memory.gpu_memory_utilization == pytest.approx(utilization)
    assert result.acceleration.compilation_config.get("cudagraph_mm_encoder", False) is graphs


def test_reasoner_overrides_and_edge_batch_floor(monkeypatch):
    monkeypatch.setenv("COSMOS3_BATCHING__MAX_NUM_SEQS", "12")
    monkeypatch.setenv("COSMOS3_MEMORY__GPU_MEMORY_UTILIZATION", "0.8")
    result = config(model_variant="edge")
    assert result.batching.max_num_seqs == 12
    assert result.memory.gpu_memory_utilization == 0.8
    assert result.batching.max_num_batched_tokens == 24300
    monkeypatch.setenv("COSMOS3_MULTIMODAL__DISABLE_CHUNKED_MM_INPUT", "0")
    assert config().batching.max_num_batched_tokens == 8192
    monkeypatch.setenv("COSMOS3_BATCHING__MAX_NUM_BATCHED_TOKENS", "2048")
    assert config().batching.max_num_batched_tokens == 2048


def test_unchunked_multimodal_input_rejects_a_smaller_batch(monkeypatch):
    monkeypatch.setenv("COSMOS3_BATCHING__MAX_NUM_BATCHED_TOKENS", "16384")
    assert config().batching.max_num_batched_tokens == 16384
    with pytest.raises(ValueError, match="at least 24300"):
        config(model_variant="edge")


@pytest.mark.parametrize(
    "method,expected", [("dflash", "dflash"), ("ngram", "ngram_gpu"), ("none", None)]
)
def test_streaming_constraints(monkeypatch, method, expected):
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "1")
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", method)
    monkeypatch.setenv("COSMOS3_SPECULATIVE__NUM_SPECULATIVE_TOKENS", "5")
    monkeypatch.setenv("COSMOS3_ACCELERATION__ASYNC_SCHEDULING", "1")
    monkeypatch.setenv("COSMOS3_MULTIMODAL__MAX_IMAGES_PER_PROMPT", "1")
    result = config()
    assert "VLLM_USE_V2_MODEL_RUNNER" not in result.streaming.environment()
    assert result.acceleration.async_scheduling is False
    assert result.multimodal.disable_mm_preprocessor_cache is True
    assert result.multimodal.max_images_per_prompt == 32
    # As on main: encoder CUDA graphs are off for streaming stability under high load.
    assert result.acceleration.compilation_config["cudagraph_mm_encoder"] is False
    assert "encoder_cudagraph_token_budgets" not in result.acceleration.compilation_config
    args = build_engine_args(result)
    assert args["limit_mm_per_prompt"] == {"image": 32}
    if expected is None:
        assert args["speculative_config"] is None
    else:
        assert args["speculative_config"]["method"] == expected
        assert args["speculative_config"]["num_speculative_tokens"] == 5


def test_overrides_of_explicit_values_are_logged(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger="cosmos3_serving"):
        config()
        assert "Overriding" not in caplog.text
        monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "1")
        monkeypatch.setenv("COSMOS3_ACCELERATION__ASYNC_SCHEDULING", "1")
        config()
    assert "Overriding async_scheduling=True with False: streaming is enabled" in caplog.text


def test_streaming_keeps_larger_media_limit_and_validates_flags(monkeypatch):
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "1")
    monkeypatch.setenv("COSMOS3_MULTIMODAL__MAX_IMAGES_PER_PROMPT", "64")
    assert config().multimodal.max_images_per_prompt == 64
    monkeypatch.setenv("COSMOS3_MULTIMODAL__DISABLE_MM_PREPROCESSOR_CACHE", "invalid")
    with pytest.raises(ValueError, match="multimodal.disable_mm_preprocessor_cache"):
        config()


@pytest.mark.parametrize(
    "key,value",
    [
        ("COSMOS3_MEMORY__GPU_MEMORY_UTILIZATION", "nan"),
        ("COSMOS3_MEMORY__GPU_MEMORY_UTILIZATION", "inf"),
        ("COSMOS3_MEMORY__GPU_MEMORY_UTILIZATION", "0"),
        ("COSMOS3_MEMORY__GPU_MEMORY_UTILIZATION", "1.1"),
        ("COSMOS3_MEMORY__GPU_MEMORY_HEADROOM_GIB", "-1"),
        ("COSMOS3_BATCHING__MAX_MODEL_LEN", "0"),
        ("COSMOS3_BATCHING__MAX_MODEL_LEN", "-2"),
        ("COSMOS3_BATCHING__MAX_NUM_SEQS", "0"),
        ("COSMOS3_SERVER__HTTP_API_PORT", "65536"),
        ("COSMOS3_STREAMING__MAX_SESSIONS", "0"),
        ("COSMOS3_STREAMING__IDLE_TIMEOUT_S", "0"),
        ("COSMOS3_MULTIMODAL__VIDEO_PRUNING_RATE", "1.1"),
        ("COSMOS3_MULTIMODAL__VIDEO_PRUNING_METHOD", "bogus"),
        ("COSMOS3_MULTIMODAL__DISABLE_CHUNKED_MM_INPUT", "maybe"),
        ("COSMOS3_SPECULATIVE__METHOD", "maybe"),
        ("COSMOS3_ACCELERATION__KV_CACHE_DTYPE", "auto"),
        ("COSMOS3_ACCELERATION__LINEAR_BACKEND", "not_a_backend"),
    ],
)
def test_invalid_reasoner_values(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(
        ValueError, match=key.removeprefix("COSMOS3_").replace("__", ".").lower()
    ):
        config()


def test_max_model_len_message_names_env(monkeypatch):
    monkeypatch.setenv("COSMOS3_BATCHING__MAX_MODEL_LEN", "0")
    with pytest.raises(ValueError, match=r"must be -1 \(auto\) or >= 1"):
        config()


def test_disabled_video_pruning(monkeypatch):
    monkeypatch.setenv("COSMOS3_MULTIMODAL__VIDEO_PRUNING_RATE", "0")
    assert config().multimodal.video_pruning_rate == 0.0


@pytest.mark.parametrize("method", ["none", "ngram"])
def test_disabled_dflash_ignores_its_backend_and_rejects_a_draft_path(monkeypatch, method):
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", method)
    monkeypatch.setenv("COSMOS3_SPECULATIVE__ATTENTION_BACKEND", "unused-backend")
    args = build_engine_args(config())["speculative_config"]
    if method == "none":
        assert args is None
    else:
        assert args == {
            "method": "ngram_gpu", "num_speculative_tokens": 3,
            "prompt_lookup_min": 2, "prompt_lookup_max": 5,
        }
    monkeypatch.setenv("COSMOS3_SPECULATIVE__DFLASH_MODEL_PATH", "/draft")
    with pytest.raises(ValueError, match="DFlash is disabled"):
        config()


def test_disabled_speculation_ignores_invalid_parameters():
    result = ReasonerConfig(speculative={
        "method": "none",
        "num_speculative_tokens": "invalid",
        "attention_backend": ["invalid"],
        "prompt_lookup_min": "invalid",
        "prompt_lookup_max": "invalid",
    })
    assert result.speculative.model_fields_set == {"method"}
    assert build_engine_args(result)["speculative_config"] is None


def test_ngram_still_validates_its_active_settings():
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        ReasonerConfig(speculative={
            "method": "ngram", "num_speculative_tokens": 0,
        })


@pytest.mark.parametrize(
    "group,values",
    [
        ("speculative", {"speculative_config": {"method": "dflash"}}),
        ("speculative", {"dflash_config": {"num_speculative_tokens": 3}}),
        ("speculative", {"use_dflash": False}),
        ("speculative", {"dflash_bf16_kv_cache": True}),
        ("acceleration", {"attention_config": {"backend": "FLASH_ATTN"}}),
        ("dynamo", {"async_scheduling": True}),
        ("streaming", {"spec_method": "ngram"}),
    ],
)
def test_duplicate_configuration_inputs_are_rejected(group, values):
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        ReasonerConfig(**{group: values})


def test_dflash_requires_draft_checkpoint(monkeypatch):
    monkeypatch.setenv("COSMOS3_MODEL__WORKSPACE", str(reasoner_workspace(draft=False)))
    monkeypatch.setenv("COSMOS3_CORE__PRECISION", "bf16")
    with pytest.raises(FileNotFoundError, match="DFLASH_MODEL_PATH directory does not exist"):
        ReasonerConfig().resolve()
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", "none")
    result = ReasonerConfig().resolve()
    assert result.speculative.method == "none"
    assert result.speculative.dflash_model_path is None


@pytest.mark.parametrize("streaming", ["0", "1"])
@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_edge_defaults_to_dflash(monkeypatch, streaming, precision):
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", streaming)
    result = config(model_variant="edge", precision=precision)
    assert result.speculative.method == "dflash"
    assert result.speculative.dflash_model_path.name == "dflash-edge-bf16-v1"


def test_core_matches_checkpoint(monkeypatch, tmp_path):
    result = config(model_variant="super", precision="fp8")
    assert result.served_model_name == "nvidia/cosmos3-super-reasoner"
    assert result.acceleration.kv_cache_dtype == "fp8"
    assert (result.core.model_variant, result.core.precision) == ("super", "fp8")
    monkeypatch.setenv("COSMOS3_MODEL__MODEL_PATH", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="MODEL_PATH directory does not exist"):
        ReasonerConfig().resolve()


def test_generator_is_supported(monkeypatch):
    monkeypatch.setenv("COSMOS3_MODEL_TYPE", "generator")
    from cosmos3_serving import GeneratorConfig

    assert isinstance(parse_config(), GeneratorConfig)


@pytest.mark.parametrize(
    "sm,precision,dtype,attention",
    [
        ("sm_90", "fp8", "fp8", "FLASH_ATTN"),
        ("sm_100", "fp8", "bfloat16", "FLASHINFER"),
        ("sm_100", "bf16", "bfloat16", None),
    ],
)
def test_kv_cache_and_attention_defaults(sm, precision, dtype, attention):
    result = config(hardware=host(sm=sm), precision=precision, model_variant="edge")
    assert result.acceleration.kv_cache_dtype == dtype
    assert result.acceleration.attention_backend == attention
    if attention == "FLASHINFER":
        assert result.acceleration.disable_flashinfer_q_quantization is True


def test_attention_backend_override(monkeypatch):
    monkeypatch.setenv("COSMOS3_ACCELERATION__ATTENTION_BACKEND", "TRITON_ATTN")
    assert config().acceleration.attention_backend == "TRITON_ATTN"


def test_presets_fill_unset_values(monkeypatch):
    monkeypatch.setenv("COSMOS3_ACCELERATION__OPTIMIZATION_PRESET", " ttft ")
    monkeypatch.setenv("COSMOS3_BATCHING__MAX_NUM_SEQS", "8")
    monkeypatch.setenv("COSMOS3_CORE__NUM_GPUS", "2")
    result = config(model_variant="super")
    assert result.batching.max_num_batched_tokens == 32768
    assert result.multimodal.mm_encoder_tp_mode == "data"
    assert result.speculative.method == "none"
    assert result.batching.max_num_seqs == 8
    assert result.acceleration.optimization_preset == "TTFT"


def test_explicit_values_win_over_the_preset(monkeypatch):
    monkeypatch.setenv("COSMOS3_ACCELERATION__OPTIMIZATION_PRESET", "TPOT")
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", "none")
    monkeypatch.setenv("COSMOS3_BATCHING__MAX_NUM_BATCHED_TOKENS", "20000")
    monkeypatch.setenv("COSMOS3_MULTIMODAL__DISABLE_CHUNKED_MM_INPUT", "1")
    result = config()
    assert result.speculative.method == "none"
    assert result.batching.max_num_batched_tokens == 20000
    assert result.multimodal.disable_chunked_mm_input is True


@pytest.mark.parametrize("value", ["4096", "bad"])
def test_explicit_values_keep_their_validation_under_a_preset(monkeypatch, value):
    # TPOT enables chunking, but the explicit setting keeps inputs whole.
    monkeypatch.setenv("COSMOS3_ACCELERATION__OPTIMIZATION_PRESET", "TPOT")
    monkeypatch.setenv("COSMOS3_MULTIMODAL__DISABLE_CHUNKED_MM_INPUT", "1")
    monkeypatch.setenv("COSMOS3_BATCHING__MAX_NUM_BATCHED_TOKENS", value)
    with pytest.raises(ValueError, match="(?i)max_num_batched_tokens"):
        config()


@pytest.mark.parametrize("raw", [" ", "unknown"])
def test_invalid_preset_is_not_silently_ignored(monkeypatch, raw):
    monkeypatch.setenv("COSMOS3_ACCELERATION__OPTIMIZATION_PRESET", raw)
    with pytest.raises(ValueError, match="COSMOS3_ACCELERATION__OPTIMIZATION_PRESET"):
        config()


@pytest.mark.parametrize(
    "variant,chunking_disabled,expected",
    [("nano", "1", 16384), ("edge", "1", 24300), ("edge", "0", 16384)],
)
def test_ttft_preset_keeps_unchunked_inputs_whole(
    monkeypatch, variant, chunking_disabled, expected
):
    monkeypatch.setenv("COSMOS3_ACCELERATION__OPTIMIZATION_PRESET", "TTFT")
    monkeypatch.setenv("COSMOS3_MULTIMODAL__DISABLE_CHUNKED_MM_INPUT", chunking_disabled)
    result = config(model_variant=variant, hardware=host("RTX PRO 4500", 32))
    assert result.batching.max_num_batched_tokens == expected


def test_tpot_preset(monkeypatch):
    monkeypatch.setenv("COSMOS3_ACCELERATION__OPTIMIZATION_PRESET", "TPOT")
    result = config()
    assert result.batching.max_num_batched_tokens == 4096
    assert result.multimodal.disable_chunked_mm_input is False
    assert result.speculative.method == "dflash"


@pytest.mark.parametrize("value,expected", [(None, True), ("0", False)])
def test_dynamo_uses_engine_scheduling(monkeypatch, value, expected):
    from cosmos3_serving.commands.dynamo_worker_startup import build_dynamo_worker_args

    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", "1")
    if value is not None:
        monkeypatch.setenv("COSMOS3_ACCELERATION__ASYNC_SCHEDULING", value)
    result = config()
    args = build_dynamo_worker_args(result)
    assert args["discovery_backend"] == "file"
    assert args["async_scheduling"] is result.acceleration.async_scheduling is expected
    assert args["enable_multimodal"] is True


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_edge_streaming_engine_options_survive_dynamo_parser(monkeypatch, precision):
    parse_args = pytest.importorskip("dynamo.vllm.args").parse_args
    from cosmos3_serving.commands.dynamo_worker_startup import DynamoWorkerStartupCommand

    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", "1")
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "1")
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", "none")
    command = DynamoWorkerStartupCommand.from_config(
        config(model_variant="edge", precision=precision)
    )
    parsed = parse_args(command._argv()[len(command.executable):])

    assert parsed.engine_args.speculative_config is None
    assert parsed.engine_args.async_scheduling is False
    assert parsed.engine_args.mm_processor_cache_gb == 0
    assert parsed.engine_args.limit_mm_per_prompt["image"] >= 32
    assert parsed.engine_args.served_model_name == ["nvidia/cosmos3-edge-reasoner"]


def test_compilation_override(monkeypatch):
    monkeypatch.setenv("COSMOS3_ACCELERATION__COMPILATION_CONFIG", "{}")
    assert config().acceleration.compilation_config == {"custom_ops": ["+rotary_embedding"]}
    monkeypatch.setenv(
        "COSMOS3_ACCELERATION__COMPILATION_CONFIG",
        '{"custom_ops":["-rotary_embedding"],"cudagraph_mm_encoder":false}',
    )
    result = config(precision="nvfp4")
    assert result.acceleration.compilation_config["custom_ops"] == [
        "-rotary_embedding",
        "+silu_and_mul",
    ]
    assert result.acceleration.compilation_config["cudagraph_mm_encoder"] is False


@pytest.mark.parametrize("raw", ["[]", "false", "broken"])
def test_json_requires_object(monkeypatch, raw):
    monkeypatch.setenv("COSMOS3_MULTIMODAL__MEDIA_IO_KWARGS", raw)
    with pytest.raises(ValueError, match="multimodal.media_io_kwargs"):
        config()


@pytest.mark.parametrize("method,tokens", [("dflash", 7), ("ngram", 3)])
def test_speculative_defaults_and_command_translation_are_not_cached(
    monkeypatch, method, tokens
):
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", method)
    result = config()
    before = result.model_dump()
    assert result.speculative.num_speculative_tokens == tokens
    args = build_engine_args(result)
    assert result.model_dump() == before
    assert args["speculative_config"]["num_speculative_tokens"] == tokens
    result.speculative.num_speculative_tokens = 11
    result.acceleration.attention_backend = "TRITON_ATTN"
    updated = build_engine_args(result)
    assert updated["speculative_config"]["num_speculative_tokens"] == 11
    assert updated["attention_config"]["backend"] == "TRITON_ATTN"
    assert args["speculative_config"]["num_speculative_tokens"] == tokens


def test_kv_cache_dtype_has_one_owner(monkeypatch):
    monkeypatch.setenv("COSMOS3_ACCELERATION__KV_CACHE_DTYPE", "fp8")
    assert (
        config(hardware=host(sm="sm_100"), precision="fp8").acceleration.kv_cache_dtype
        == "fp8"
    )


def test_speculative_parameters_are_validated():
    with pytest.raises(ValueError):
        ReasonerConfig(speculative={"num_speculative_tokens": 0})


@pytest.mark.parametrize(
    "group,field", [("acceleration", "compilation_config"), ("dynamo", "arguments")]
)
@pytest.mark.parametrize("value", [[], "not an object", False])
def test_upstream_json_options_require_objects(group, field, value):
    with pytest.raises(ValueError):
        ReasonerConfig(**{group: {field: value}})


def test_video_decoder_memory_is_kept_outside_vllm(monkeypatch):
    monkeypatch.setenv("COSMOS3_MEMORY__VIDEO_DECODER_MEMORY_GIB", "10")
    result = config(hardware=host("NVIDIA H100", 80))
    # The CUDA context (0.5), the decoders (10) and the headroom (1) stay outside vLLM.
    assert result.memory.gpu_memory_utilization == (80 - 0.5 - 10 - 1) / 80


def test_each_api_server_keeps_its_decoders_outside_vllm(monkeypatch):
    monkeypatch.setenv("COSMOS3_MEMORY__VIDEO_DECODER_MEMORY_GIB", "10")
    monkeypatch.setenv("COSMOS3_SERVER__API_SERVER_COUNT", "2")
    result = config(hardware=host("NVIDIA H100", 80))
    assert result.memory.gpu_memory_utilization == (80 - 2 * (0.5 + 10) - 1) / 80


@pytest.mark.parametrize(
    "count,dynamo,streaming", [("0", 0, 0), ("17", 0, 0), ("2", 1, 0), ("2", 0, 1)]
)
def test_api_server_count_rejects_unsupported_values(monkeypatch, count, dynamo, streaming):
    monkeypatch.setenv("COSMOS3_SERVER__API_SERVER_COUNT", count)
    monkeypatch.setenv("COSMOS3_DYNAMO__WORKER", str(dynamo))
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", str(streaming))
    with pytest.raises(ValueError, match="api_server_count|API_SERVER_COUNT"):
        config()


def test_memory_budget_larger_than_the_gpu_fails(monkeypatch):
    monkeypatch.setenv("COSMOS3_MEMORY__VIDEO_DECODER_MEMORY_GIB", "100")
    with pytest.raises(ValueError, match="less than the"):
        config(hardware=host("NVIDIA H100", 80))


@pytest.mark.parametrize(
    ("precision", "streaming", "kv_cache_dtype"),
    [
        ("fp8", False, "fp8"),
        # FP8 KV lets co-scheduled streaming sessions change each other's answers.
        ("fp8", True, "bfloat16"),
        ("bf16", True, "bfloat16"),
    ],
)
def test_streaming_uses_a_bf16_kv_cache(monkeypatch, precision, streaming, kv_cache_dtype):
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", str(streaming).lower())
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", "none")
    result = config(hardware=host("NVIDIA H100", 80), precision=precision)
    assert result.acceleration.kv_cache_dtype == kv_cache_dtype


def test_explicit_kv_cache_dtype_wins_over_streaming(monkeypatch):
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "true")
    monkeypatch.setenv("COSMOS3_ACCELERATION__KV_CACHE_DTYPE", "fp8")
    result = config(hardware=host("NVIDIA H100", 80), precision="fp8")
    assert result.acceleration.kv_cache_dtype == "fp8"


@pytest.mark.parametrize(("sm", "expected"), [("sm_100", "torch"), ("sm_120", "auto")])
def test_nvfp4_linear_backend_follows_gpu(sm, expected):
    result = config(hardware=host(sm=sm), precision="nvfp4")
    assert build_engine_args(result)["linear_backend"] == expected


@pytest.mark.parametrize("backend", ["torch", "cutlass"])
def test_linear_backend_reaches_the_engine(monkeypatch, backend):
    monkeypatch.setenv("COSMOS3_ACCELERATION__LINEAR_BACKEND", backend)
    result = config(hardware=host(sm="sm_120"), precision="nvfp4")
    assert build_engine_args(result)["linear_backend"] == backend


@pytest.mark.parametrize(
    ("unified", "total_vram_gib", "expected_budget"),
    [(False, 32.0, 16384), (True, 90.0, 16384), (True, 128.0, 32768)],
)
def test_ttft_prefill_budget_follows_usable_gpu_memory(
    monkeypatch, unified, total_vram_gib, expected_budget
):
    monkeypatch.setenv("COSMOS3_ACCELERATION__OPTIMIZATION_PRESET", "TTFT")
    result = config(hardware=host("GPU", total_vram_gib, unified=unified))
    assert result.batching.max_num_batched_tokens == expected_budget


@pytest.mark.parametrize("method,base", [
    ("dflash", {"method": "dflash", "num_speculative_tokens": 7, "attention_backend": "FLASH_ATTN"}),
    ("ngram", {"method": "ngram_gpu", "num_speculative_tokens": 3, "prompt_lookup_min": 2, "prompt_lookup_max": 5}),
])
def test_speculative_config_passes_extra_vllm_keys(monkeypatch, method, base):
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", method)
    monkeypatch.setenv(
        "COSMOS3_SPECULATIVE__CONFIG",
        '{"num_speculative_tokens": 4, "num_speculative_tokens_per_batch_size": [[1, 7], [8, 3]]}',
    )
    args = build_engine_args(config())["speculative_config"]
    assert {key: args[key] for key in base} == {**base, "num_speculative_tokens": 4}
    assert args["num_speculative_tokens_per_batch_size"] == [[1, 7], [8, 3]]


@pytest.mark.parametrize("method,value,message", [
    ("dflash", '{"method": "eagle"}', "reserved keys"),
    ("ngram", '{"model": "/draft"}', "reserved keys"),
    ("none", '{"num_speculative_tokens": 4}', "requires speculation"),
])
def test_speculative_config_rejects_what_main_rejected(monkeypatch, method, value, message):
    monkeypatch.setenv("COSMOS3_SPECULATIVE__METHOD", method)
    monkeypatch.setenv("COSMOS3_SPECULATIVE__CONFIG", value)
    with pytest.raises(ValueError, match=message):
        config()

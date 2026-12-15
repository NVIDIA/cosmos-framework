# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import os
from pathlib import Path

import pytest
from cosmos3_serving.configs import GeneratorConfig
from cosmos3_serving.configs.generator import PromptUpsamplingConfig

from conftest import host, use_host

_SETTINGS = {
    "model_variant": "COSMOS3_CORE__MODEL_VARIANT",
    "precision": "COSMOS3_CORE__PRECISION",
    "num_gpus": "COSMOS3_CORE__NUM_GPUS",
    "tp": "COSMOS3_PARALLELISM__TP_SIZE",
    "up": "COSMOS3_PARALLELISM__ULYSSES_SIZE",
}


def config(*, hardware=None, **settings):
    # The autouse environment fixture discards these after each test.
    if hardware:
        use_host(hardware)
    for name, value in settings.items():
        os.environ[_SETTINGS[name]] = value
    return GeneratorConfig().resolve()


def test_generator_defaults(monkeypatch):
    monkeypatch.setenv("COSMOS3_MODEL__WORKSPACE", "/workspace")
    result = config()
    assert isinstance(result, GeneratorConfig)
    assert result.model.model_path == result.guardrails.path == Path("/workspace/cosmos3-gen")
    assert result.model.checkpoint_label == "default"
    assert (result.core.model_variant, result.core.precision) == ("nano", "bf16")
    assert (result.core.num_gpus, result.core.performance_profile) == (1, "latency")
    assert result.acceleration.cache_backend == "sea_cache"
    assert result.acceleration.cache_config == {
        "sea_threshold": 0.25,
        "sea_residual_order": 1,
        "sea_max_consecutive_cached": 2,
        "sea_power_exp": 3.0,
    }
    assert result.server.request_timeout_s == 1800.0
    assert result.runtime.video_crf == 15
    assert result.transfer_allowed is True


@pytest.mark.parametrize(
    "world_size,parallel,fast_path",
    [(1, False, "channels_last"), (2, True, "channels_last"), (4, True, "channels_last")],
)
def test_generator_vae_defaults(world_size, parallel, fast_path):
    result = config(tp=str(world_size), num_gpus=str(world_size))
    assert result.core.num_gpus == world_size
    assert result.acceleration.enable_vae_parallelism is parallel
    assert result.acceleration.vae_fast_path == fast_path


@pytest.mark.parametrize(
    "variant,gpus,precision,profile,gpu_name,expected",
    [
        ("super", 1, "bf16", "latency", "NVIDIA H200", ("none", True, None)),
        ("super", 8, "bf16", "latency", "NVIDIA H200", ("none", True, 1)),
        ("super-i2v-4step", 8, "bf16", "latency", "NVIDIA H200", ("none", True, 1)),
        ("super", 4, "bf16", "latency", "NVIDIA H200", ("none", False, None)),
        ("super", 8, "bf16", "throughput", "NVIDIA H200", ("none", False, None)),
        ("super", 8, "fp8", "latency", "NVIDIA H200", ("none", False, None)),
        ("super", 8, "bf16", "latency", "NVIDIA B200", ("none", False, None)),
    ],
)
def test_super_latency_memory(variant, gpus, precision, profile, gpu_name, expected):
    use_host(host(name=gpu_name, memory=140))
    result = GeneratorConfig(core={
        "model_variant": variant, "precision": precision, "num_gpus": gpus,
        "performance_profile": profile,
    }).resolve()
    assert (result.memory.offload_mode, result.memory.text_guard_offload,
            result.acceleration.vae_spatial_temporal_chunk_size) == expected
    assert result.guardrails.enable_text and result.guardrails.enable_video


def test_super_latency_memory_respects_explicit_settings():
    use_host(host(name="NVIDIA H200", memory=140))
    single = GeneratorConfig(core={"model_variant": "super"}, memory={"offload_mode": "model"}).resolve()
    assert single.memory.offload_mode == "model" and not single.resident_h200_transfer
    eight = GeneratorConfig(core={"model_variant": "super", "num_gpus": 8},
                            memory={"text_guard_offload": False},
                            acceleration={"vae_spatial_temporal_chunk_size": 4}).resolve()
    assert not eight.memory.text_guard_offload and eight.acceleration.vae_spatial_temporal_chunk_size == 4


def test_single_h200_super_request_timeout(monkeypatch):
    use_host(host(name="NVIDIA H200", memory=140))
    assert config(model_variant="super").server.request_timeout_s == 7200
    assert config(model_variant="super", num_gpus="4").server.request_timeout_s == 1800
    monkeypatch.setenv("COSMOS3_SERVER__REQUEST_TIMEOUT_S", "2700")
    assert config(model_variant="super", num_gpus="1").server.request_timeout_s == 2700


def test_single_h200_transfer_memory_defaults_and_overrides(monkeypatch):
    from cosmos3_serving.commands import GeneratorCommand

    use_host(host(name="NVIDIA H200", memory=140))
    core = {"model_variant": "super"}
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "VLLM_OMNI_SEACACHE_HISTORY_DEVICE"):
        monkeypatch.delenv(key, raising=False)
    stock = GeneratorConfig(core=core).resolve()
    env = GeneratorCommand.from_config(stock).environment
    assert stock.acceleration.cache_config["sea_history_chunk_rows"] == 16384
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert env["VLLM_OMNI_SEACACHE_HISTORY_DEVICE"] == "cpu"

    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    monkeypatch.setenv("VLLM_OMNI_SEACACHE_HISTORY_DEVICE", "cuda")
    custom = GeneratorConfig(core=core, acceleration={"cache_config": {"sea_history_chunk_rows": 4096}}).resolve()
    env = GeneratorCommand.from_config(custom).environment
    assert custom.acceleration.cache_config["sea_history_chunk_rows"] == 4096
    assert "PYTORCH_CUDA_ALLOC_CONF" not in env
    assert env["VLLM_OMNI_SEACACHE_HISTORY_DEVICE"] == "cuda"
    uncached = GeneratorConfig(core=core, acceleration={"cache_backend": "none"}).resolve()
    assert "VLLM_OMNI_SEACACHE_HISTORY_DEVICE" not in GeneratorCommand.from_config(uncached).environment


def test_generator_vae_overrides(monkeypatch):
    monkeypatch.setenv("COSMOS3_ACCELERATION__VAE_FAST_PATH", "channels_last")
    assert config(tp="4", num_gpus="4").acceleration.enable_vae_parallelism
    monkeypatch.setenv("COSMOS3_ACCELERATION__VAE_SPATIAL_TEMPORAL_CHUNK_SIZE", "2")
    assert config().acceleration.vae_spatial_temporal_chunk_size == 2
    monkeypatch.setenv("COSMOS3_ACCELERATION__ENABLE_VAE_PARALLELISM", "0")
    result = config(tp="4", num_gpus="4")
    assert result.acceleration.enable_vae_parallelism is False
    assert result.acceleration.vae_fast_path == "channels_last"


@pytest.mark.parametrize(
    "variant,mode,steps,shift",
    [
        ("edge-droid", "action", None, None),
        ("nano-droid", "action", None, None),
        ("super-t2i", "text2image", None, 3.0),
        ("super-t2i-4step", "text2image", 4, 1.0),
        ("super-i2v", "image2video", None, 10.0),
        ("super-i2v-4step", "image2video", 4, 1.0),
    ],
)
def test_generator_variants(variant, mode, steps, shift):
    result = config(model_variant=variant)
    assert (result.allowed_mode, result.default_steps, result.default_flow_shift) == (
        mode,
        steps,
        shift,
    )
    if variant == "edge-droid":
        assert result.acceleration.cache_backend == "none"
        assert result.acceleration.cache_config is None


def test_generator_cache_validation(monkeypatch):
    monkeypatch.setenv("COSMOS3_ACCELERATION__CACHE_CONFIG", '{"sea_threshold":0.5}')
    result = config()
    assert result.acceleration.cache_config["sea_threshold"] == 0.5
    assert result.acceleration.cache_config["sea_power_exp"] == 3.0
    # A disabled cache rejects cache settings instead of dropping them.
    with pytest.raises(ValueError, match="CACHE_CONFIG cannot be set"):
        config(model_variant="edge-droid")
    monkeypatch.setenv("COSMOS3_ACCELERATION__CACHE_BACKEND", "none")
    with pytest.raises(ValueError, match="CACHE_CONFIG cannot be set"):
        config()
    monkeypatch.delenv("COSMOS3_ACCELERATION__CACHE_CONFIG")
    assert config().acceleration.cache_config is None


@pytest.mark.parametrize(
    "sm,precision,up,attention,linear",
    [
        ("sm_90", "bf16", "1", "SAGE_ATTN", None),
        ("sm_90", "fp8", "2", None, "cutlass"),
        ("sm_110", "fp8", "1", "FLASH_ATTN", "torch"),
        ("sm_121", "nvfp4", "1", "CUDNN_ATTN", "cutlass"),
    ],
)
def test_generator_backend_defaults(sm, precision, up, attention, linear):
    result = config(hardware=host(sm=sm), precision=precision, up=up, num_gpus=up)
    assert result.acceleration.attention_backend == attention
    assert result.acceleration.linear_backend == linear


def test_attention_backend_setting(monkeypatch):
    monkeypatch.setenv("DIFFUSION_ATTENTION_BACKEND", "FLASH_ATTN")
    assert config().acceleration.attention_backend == "SAGE_ATTN"
    monkeypatch.setenv("COSMOS3_ACCELERATION__ATTENTION_BACKEND", "TORCH_SDPA")
    assert config().acceleration.attention_backend == "TORCH_SDPA"


def test_generator_byoc_validation(monkeypatch, tmp_path):
    transformer = tmp_path / "transformer"
    transformer.mkdir()
    (transformer / "config.json").write_text(
        json.dumps({"hidden_size": 4096, "num_hidden_layers": 36})
    )
    monkeypatch.setenv("COSMOS3_MODEL__MODEL_PATH", str(tmp_path))
    result = config()
    assert result.model.model_path == tmp_path
    assert result.model.checkpoint_label == str(tmp_path)
    assert result.guardrails.path != result.model.model_path
    with pytest.raises(ValueError, match="does not match"):
        config(precision="fp8")


def test_guardrails_and_transfer(monkeypatch):
    monkeypatch.setenv("COSMOS3_GUARDRAILS__ENABLE_TEXT", "0")
    monkeypatch.setenv("COSMOS3_GUARDRAILS__QWEN3GUARD_ENFORCE_EAGER", "yes")
    monkeypatch.setenv("COSMOS3_MEMORY__TRANSFER_VRAM_OK", "0")
    result = config()
    assert result.guardrails.enable_text is False
    assert result.guardrails.enable_video is True
    assert result.guardrails.enable_siglip is False
    assert result.guardrails.qwen3guard_enforce_eager is None
    assert result.guardrails.qwen3guard_max_input_tokens is None
    assert result.transfer_allowed is False
    monkeypatch.setenv("COSMOS3_RUNTIME__ALLOW_UNSAFE_TRANSFER", "1")
    assert config().transfer_allowed is True
    monkeypatch.setenv("COSMOS3_GUARDRAILS__QWEN3GUARD_MAX_INPUT_TOKENS", "511")
    with pytest.raises(ValueError, match="guardrails.qwen3guard_max_input_tokens"):
        config()


def test_host_derived_values(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    result = config(hardware=host(unified=True))
    assert result.runtime.visible_devices == "2,3"
    assert result.memory.unified_memory is True


@pytest.mark.parametrize(
    "shape,quantization,variant,precision",
    [
        ((2048, 28), None, "edge-droid", "bf16"),
        ((4096, 36), "FP8", "nano", "fp8"),
        ((5120, 64), "FP8", "super", "fp8"),
        ((5120, 64), "NVFP4", "super", "nvfp4"),
    ],
)
def test_local_checkpoint_must_match_core(
    monkeypatch, tmp_path, shape, quantization, variant, precision
):
    transformer = tmp_path / "transformer"
    transformer.mkdir()
    (transformer / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": shape[0],
                "num_hidden_layers": shape[1],
                "quantization_config": {"quant_algo": quantization},
            }
        )
    )
    monkeypatch.setenv("COSMOS3_MODEL__MODEL_PATH", str(tmp_path))
    if (variant, precision) != ("nano", "bf16"):
        # The checkpoint never fills the core.
        with pytest.raises(ValueError, match=r"core does not match checkpoint"):
            config()
    result = config(model_variant=variant, precision=precision)
    assert (result.core.model_variant, result.core.precision) == (variant, precision)
    # Explicit specialized variants match the checkpoint on their base variant.
    if (variant, precision) == ("super", "fp8"):
        specialized = config(model_variant="super-i2v-4step")
        assert specialized.allowed_mode == "image2video"
        assert specialized.default_steps == 4
    other = "nano" if variant != "nano" else "super"
    base = variant.split("-")[0]
    with pytest.raises(ValueError, match=rf"model_variant={other} \(checkpoint: {base}\)"):
        config(model_variant=other)


@pytest.mark.parametrize(
    "algorithms,precision",
    [(["FP8", "NVFP4"], "nvfp4"), (["FP8"], "fp8"), ([], None), (["INT4"], None)],
)
def test_mixed_checkpoint_uses_strictest_precision_requirement(
    monkeypatch, tmp_path, algorithms, precision
):
    transformer = tmp_path / "transformer"
    transformer.mkdir()
    (transformer / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 4096,
                "num_hidden_layers": 36,
                "quantization_config": {
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {
                        f"layer.{i}": {"quant_algo": algo}
                        for i, algo in enumerate(algorithms)
                    },
                },
            }
        )
    )
    monkeypatch.setenv("COSMOS3_MODEL__MODEL_PATH", str(tmp_path))
    if precision is None:
        with pytest.raises(ValueError, match="not recognised"):
            config(precision="fp8")
    else:
        assert config(precision=precision).core.precision == precision


@pytest.mark.parametrize(
    ("variant", "backbone_type", "mismatch"),
    [
        ("multiview", "cosmos3_multiview", None),
        ("multiview", None, r"multiview=True \(checkpoint: False\)"),
        ("nano", "cosmos3_multiview", r"multiview=False \(checkpoint: True\)"),
    ],
)
def test_multiview_checkpoint_matches_only_the_multiview_variant(
    monkeypatch, tmp_path, variant, backbone_type, mismatch
):
    transformer = tmp_path / "transformer"
    transformer.mkdir()
    (transformer / "config.json").write_text(
        json.dumps({"hidden_size": 4096, "num_hidden_layers": 36, "backbone_type": backbone_type})
    )
    monkeypatch.setenv("COSMOS3_MODEL__MODEL_PATH", str(tmp_path))
    if mismatch:
        with pytest.raises(ValueError, match=mismatch):
            config(model_variant=variant)
    else:
        assert config(model_variant=variant).core.model_variant == variant


def test_prompt_upsampling_requires_settings_and_hides_key(monkeypatch):
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__ENABLED", "1")
    with pytest.raises(ValueError, match="missing"):
        config()
    with pytest.raises(ValueError, match="missing"):
        PromptUpsamplingConfig(enabled=True)
    for key, value in {
        "ENDPOINT_URL": "https://example.com",
        "MODEL": "model",
        "API_KEY": "secret-value",
    }.items():
        monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__" + key, value)
    result = config().prompt_upsampling
    assert "secret-value" not in repr(result)
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__TEMPLATE_STYLE", "bogus")
    with pytest.raises(ValueError, match="COSMOS3_PROMPT_UPSAMPLING__TEMPLATE_STYLE"):
        config()


def _multiview(num_gpus=1, profile="latency", offload="none", cfg=1, ulysses=1, tp=1, dp=1):
    return GeneratorConfig(
        core={"model_variant": "multiview", "num_gpus": num_gpus, "performance_profile": profile},
        memory={"offload_mode": offload},
        parallelism={"cfg_size": cfg, "ulysses_size": ulysses, "tp_size": tp, "dp_replicas": dp},
    ).resolve()


@pytest.mark.parametrize(
    "settings",
    [
        {"offload": "layer"},
        {"offload": "layer", "num_gpus": 2, "tp": 2},
        {"offload": "layer", "num_gpus": 4, "cfg": 2, "ulysses": 2},
        {"profile": "throughput", "offload": "layer", "num_gpus": 4, "dp": 4},
    ],
)
def test_multiview_layer_offload_bounds_engine_memory_at_every_tp_size(settings):
    assert _multiview(**settings).multiview_engine_env == {
        "VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS": "8",
        "VLLM_OMNI_SEACACHE_HISTORY_DEVICE": "cpu",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "VLLM_OMNI_COSMOS3_MULTIVIEW_VAE_OFFLOAD": "1",
    }


@pytest.mark.parametrize(
    "settings",
    [{}, {"num_gpus": 2, "cfg": 2}, {"num_gpus": 2, "tp": 2}, {"profile": "throughput", "num_gpus": 4, "dp": 4}],
)
def test_resident_multiview_profiles_keep_engine_memory_defaults(settings):
    assert _multiview(**settings).multiview_engine_env == {}


def test_other_variants_have_no_multiview_engine_environment():
    assert config().multiview_engine_env == {}
    assert config().acceleration.multiview_maskless_kernel is None


def test_multiview_layer_offload_is_one_setting_with_vae_tiling_and_no_vae_parallelism():
    resident, offloaded = _multiview(), _multiview(offload="layer")
    assert (resident.acceleration.vae_tiling, offloaded.acceleration.vae_tiling) == (False, True)
    assert not _multiview(num_gpus=2, cfg=2).acceleration.enable_vae_parallelism


def test_multiview_rejects_untested_cache_and_tensor_parallel_layouts(monkeypatch):
    monkeypatch.setenv("COSMOS3_ACCELERATION__CACHE_BACKEND", "cache_dit")
    with pytest.raises(ValueError, match="sea_cache or none"):
        _multiview()
    monkeypatch.delenv("COSMOS3_ACCELERATION__CACHE_BACKEND")
    with pytest.raises(ValueError, match="tp_size 1 or 2"):
        _multiview(num_gpus=4, tp=4)


@pytest.mark.parametrize(
    ("variant", "precision", "capability", "ulysses", "backend", "recipe"),
    [
        ("nano", "fp8", (10, 0), 1, None, "flash"),
        ("nano", "nvfp4", (10, 3), 1, None, "flash"),
        ("nano", "nvfp4", (10, 0), 1, "CUDNN_ATTN", None),
        ("nano", "bf16", (10, 0), 1, None, None),
        ("super", "nvfp4", (10, 0), 1, None, None),
        ("nano-droid", "bf16", (10, 0), 1, None, None),
        ("nano", "fp8", (9, 0), 1, None, "sage"),
        ("nano", "fp8", (9, 0), 1, "FLASH_ATTN", None),
        ("nano", "fp8", (9, 0), 2, None, "flash"),
        ("nano", "fp8", (8, 9), 1, None, None),
        ("nano", "nvfp4", (12, 0), 1, None, None),
    ],
)
def test_nano_sparse_attention_recipe_follows_precision_and_device(
    variant, precision, capability, ulysses, backend, recipe
):
    from importlib import resources

    use_host(host(sm="sm_%d%d" % capability))
    num_gpus = ulysses
    result = GeneratorConfig(
        core={"model_variant": variant, "precision": precision, "num_gpus": num_gpus},
        acceleration={"attention_backend": backend},
        parallelism={"cfg_size": 1, "tp_size": 1, "ulysses_size": ulysses, "dp_replicas": 1},
    ).resolve()
    expected = (
        {
            **json.loads(
                (resources.files("cosmos3_serving.configs") / "attention" / f"nano_sparse60_{recipe}_attn.json").read_text()
            ),
            "small_request": {"below_tokens": 6144, "layout": "dense"},
        }
        if recipe
        else None
    )
    assert result.acceleration.diffusion_attention_config == expected
    assert result.acceleration.transfer_attention_layout == ("dense" if recipe else None)


def test_sparse_attention_can_be_disabled_or_replaced(monkeypatch, tmp_path):
    use_host(host(sm="sm_100"))
    nano_fp8 = {"core": {"model_variant": "nano", "precision": "fp8"}}
    monkeypatch.setenv("COSMOS3_ACCELERATION__ENABLE_SPARSE_ATTENTION", "0")
    assert GeneratorConfig(**nano_fp8).resolve().acceleration.diffusion_attention_config is None
    custom = tmp_path / "attention.json"
    custom.write_text(json.dumps({"layouts": {"dense": {"default": "dense"}}}))
    monkeypatch.setenv("COSMOS3_ACCELERATION__ATTENTION_CONFIG_PATH", str(custom))
    with pytest.raises(ValueError, match="enable_sparse_attention"):
        GeneratorConfig(**nano_fp8).resolve()
    monkeypatch.delenv("COSMOS3_ACCELERATION__ENABLE_SPARSE_ATTENTION")
    assert GeneratorConfig(**nano_fp8).resolve().acceleration.diffusion_attention_config == {
        "layouts": {"dense": {"default": "dense"}}
    }


def _nano_fp8_blackwell():
    use_host(host(sm="sm_100"))
    return GeneratorConfig(core={"model_variant": "nano", "precision": "fp8"}).resolve().acceleration


@pytest.mark.parametrize(
    ("env", "small_request", "transfer_layout"),
    [
        ({}, {"below_tokens": 6144, "layout": "dense"}, "dense"),
        ({"COSMOS3_ACCELERATION__SPARSE_ATTENTION_MIN_TOKENS": "40000"}, {"below_tokens": 40000, "layout": "dense"}, "dense"),
        ({"COSMOS3_ACCELERATION__SPARSE_ATTENTION_MIN_TOKENS": "0"}, None, "dense"),
        ({"COSMOS3_ACCELERATION__TRANSFER_SPARSE_ATTENTION": "1"}, {"below_tokens": 6144, "layout": "dense"}, None),
    ],
)
def test_dense_requests_on_sparse_deployment(monkeypatch, env, small_request, transfer_layout):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    acceleration = _nano_fp8_blackwell()
    assert acceleration.diffusion_attention_config.get("small_request") == small_request
    assert acceleration.transfer_attention_layout == transfer_layout


def test_custom_attention_config_keeps_its_small_request(monkeypatch, tmp_path):
    from importlib import resources

    policy = json.loads(
        (resources.files("cosmos3_serving.configs") / "attention" / "nano_sparse60_flash_attn.json").read_text()
    )
    policy["small_request"] = {"below_tokens": 999, "layout": "dense"}
    custom = tmp_path / "attention.json"
    custom.write_text(json.dumps(policy))
    monkeypatch.setenv("COSMOS3_ACCELERATION__ATTENTION_CONFIG_PATH", str(custom))
    acceleration = _nano_fp8_blackwell()
    assert acceleration.diffusion_attention_config["small_request"]["below_tokens"] == 999
    assert acceleration.transfer_attention_layout == "dense"
    monkeypatch.setenv("COSMOS3_ACCELERATION__SPARSE_ATTENTION_MIN_TOKENS", "5000")
    assert _nano_fp8_blackwell().diffusion_attention_config["small_request"]["below_tokens"] == 5000


def test_small_request_threshold_needs_a_dense_layout(monkeypatch):
    monkeypatch.setenv("COSMOS3_ACCELERATION__ENABLE_SPARSE_ATTENTION", "0")
    monkeypatch.setenv("COSMOS3_ACCELERATION__SPARSE_ATTENTION_MIN_TOKENS", "5000")
    with pytest.raises(ValueError, match="sparse_attention_min_tokens"):
        _nano_fp8_blackwell()
    monkeypatch.setenv("COSMOS3_ACCELERATION__SPARSE_ATTENTION_MIN_TOKENS", "0")
    assert _nano_fp8_blackwell().transfer_attention_layout is None


def _checkpoint(tmp_path, monkeypatch, shape=(4096, 36), quant_algo=None):
    transformer = tmp_path / "transformer"
    transformer.mkdir()
    (transformer / "config.json").write_text(json.dumps({
        "hidden_size": shape[0], "num_hidden_layers": shape[1],
        "quantization_config": {"quant_algo": quant_algo},
    }))
    monkeypatch.setenv("COSMOS3_MODEL__MODEL_PATH", str(tmp_path))


def test_hopper_custom_checkpoint_stays_dense(monkeypatch, tmp_path):
    _checkpoint(tmp_path, monkeypatch, quant_algo="FP8")
    result = config(hardware=host(sm="sm_90"), precision="fp8")
    assert result.acceleration.diffusion_attention_config is None


@pytest.mark.parametrize("contents", [None, "invalid json", "[]", "{}"])
def test_custom_sparse_attention_config_invalid(monkeypatch, tmp_path, contents):
    recipe = tmp_path / "attention.json"
    if contents is not None:
        recipe.write_text(contents)
    monkeypatch.setenv("COSMOS3_ACCELERATION__ATTENTION_CONFIG_PATH", str(recipe))
    with pytest.raises(ValueError, match="attention_config_path"):
        config()


@pytest.mark.parametrize(("shape", "quant_algo", "message"), [
    ((3072, 24), None, "unrecognised shape"),
    ((4096, 36), "INT8", "not recognised"),
])
def test_unknown_checkpoint_fails_closed(monkeypatch, tmp_path, shape, quant_algo, message):
    _checkpoint(tmp_path, monkeypatch, shape, quant_algo)
    with pytest.raises(ValueError, match=message):
        config()


def test_block_scaled_fp8_checkpoint_is_fp8(monkeypatch, tmp_path):
    _checkpoint(tmp_path, monkeypatch, quant_algo="FP8_BLOCK_SCALES")
    assert config(precision="fp8").core.precision == "fp8"


def test_cache_dit_preserves_its_configuration(monkeypatch):
    overrides = {"Fn_compute_blocks": 2, "max_warmup_steps": 4}
    monkeypatch.setenv("COSMOS3_ACCELERATION__CACHE_BACKEND", "cache_dit")
    monkeypatch.setenv("COSMOS3_ACCELERATION__CACHE_CONFIG", json.dumps(overrides))
    assert config().acceleration.cache_config == overrides


def test_edge_droid_allows_explicit_seacache(monkeypatch):
    monkeypatch.setenv("COSMOS3_ACCELERATION__CACHE_BACKEND", "sea_cache")
    acceleration = config(model_variant="edge-droid").acceleration
    assert acceleration.cache_backend == "sea_cache"
    assert acceleration.cache_config["sea_threshold"] == 0.25

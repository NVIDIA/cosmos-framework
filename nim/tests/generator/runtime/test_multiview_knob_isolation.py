# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Multiview engine knobs are inert for the other generator variants and applied for multiview."""

import os

import pytest

pytest.importorskip("pytriton")
pytest.importorskip("vllm_omni")
from conftest import host, use_host
from cosmos3_serving.configs import GeneratorConfig
from cosmos3_serving.generator.runtime import diffusion
from cosmos3_serving.model.profile_contract import MODEL_VARIANTS

OTHER_VARIANTS = [variant for variant in MODEL_VARIANTS if variant != "multiview"]

ENGINE_KNOBS = diffusion.MULTIVIEW_ENGINE_ENV
# Applies to every pipeline, so it reaches the workers of all variants.
SHARED_ENGINE_KNOB = "VLLM_OMNI_SEACACHE_HISTORY_DEVICE"

VALUES = {
    "VLLM_OMNI_COSMOS3_MULTIVIEW_BACKEND": "triton",
    "VLLM_OMNI_COSMOS3_MULTIVIEW_OUTPUT_TRANSPORT": "shm",
    "VLLM_OMNI_COSMOS3_MULTIVIEW_VAE_OFFLOAD": "1",
    "VLLM_OMNI_COSMOS3_MASKLESS_KERNEL": "fa",
    "VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS": "8",
    "VLLM_OMNI_COSMOS3_SAGE_MIN_KEYS": "1",
    "VLLM_OMNI_COSMOS3_FA3_NUM_SPLITS": "2",
    "VLLM_OMNI_COSMOS3_FUSED_INDEXED_MERGE": "1",
}
assert set(VALUES) == set(ENGINE_KNOBS)


@pytest.fixture(autouse=True)
def pre_blackwell_host():
    # Pre-Blackwell, where multiview picks the SageAttention maskless kernel.
    use_host(host(sm="sm_90"))


def build(monkeypatch, config):
    """AsyncOmni kwargs and the engine knob environment the workers would inherit."""
    captured = {}

    def fake_omni(**kwargs):
        captured["kwargs"] = kwargs
        captured["env"] = {name: os.environ.get(name) for name in ENGINE_KNOBS}

    monkeypatch.setattr(diffusion, "AsyncOmni", fake_omni)
    diffusion.build_omni(config, 0)
    return captured["kwargs"], captured["env"]


def variant_config(variant, offload="none"):
    return GeneratorConfig(core={"model_variant": variant}, memory={"offload_mode": offload}).resolve()


@pytest.mark.parametrize("offload", ["none", "model", "layer"])
@pytest.mark.parametrize("variant", OTHER_VARIANTS)
def test_multiview_knobs_do_not_reach_other_variants(monkeypatch, variant, offload):
    config = variant_config(variant, offload)
    baseline, _ = build(monkeypatch, config)

    for name, value in {**VALUES, SHARED_ENGINE_KNOB: "cpu"}.items():
        monkeypatch.setenv(name, value)
    kwargs, worker_env = build(monkeypatch, config)

    assert kwargs == baseline
    assert kwargs["model_class_name"] == "Cosmos3OmniDiffusersPipeline"
    assert worker_env == dict.fromkeys(ENGINE_KNOBS)
    assert os.environ[SHARED_ENGINE_KNOB] == "cpu"


def test_dropped_knobs_are_logged_for_other_variants(monkeypatch, caplog):
    monkeypatch.setenv("VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS", "8")
    monkeypatch.setenv("VLLM_OMNI_COSMOS3_FA3_NUM_SPLITS", "2")
    with caplog.at_level("WARNING", logger=diffusion.logger.name):
        build(monkeypatch, variant_config("nano"))
    assert (
        "Ignoring multiview-only settings: VLLM_OMNI_COSMOS3_FA3_NUM_SPLITS, "
        "VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS." in caplog.text
    )


def test_multiview_applies_its_knobs(monkeypatch):
    for name, value in VALUES.items():
        monkeypatch.setenv(name, value)
    config = GeneratorConfig(
        core={"model_variant": "multiview"},
        memory={"offload_mode": "layer"},
        acceleration={"multiview_fa3_num_splits": 2, "multiview_fused_indexed_merge": True},
    ).resolve()
    kwargs, worker_env = build(monkeypatch, config)

    assert config.acceleration.vae_tiling is True
    assert kwargs["model_class_name"] == "Cosmos3MultiviewPipeline"
    assert kwargs["vae_use_tiling"] is True
    assert kwargs["diffusion_offload_config"] == {"mode": "layer", "components": ["dit"]}
    # The runtime derives the maskless kernel from the attention backend rule.
    assert worker_env == {**VALUES, "VLLM_OMNI_COSMOS3_MASKLESS_KERNEL": "sage"}
    assert config.guardrails.video_backend == "tensorrt"


@pytest.mark.parametrize("user_value", [None, "0", "1"])
@pytest.mark.parametrize(
    "variant,offload,expected",
    [("multiview", "layer", "1"), ("multiview", "none", None)]
    + [(variant, offload, None) for variant in OTHER_VARIANTS for offload in ("none", "model", "layer")],
)
def test_layerwise_pinned_pieces_follow_multiview_layer_offload(monkeypatch, variant, offload, expected, user_value):
    name = diffusion._LAYERWISE_PINNED_PIECES_ENV
    monkeypatch.setenv(name, "")
    if user_value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, user_value)
    seen = {}
    monkeypatch.setattr(diffusion, "AsyncOmni", lambda **kwargs: seen.setdefault("value", os.environ.get(name)))
    diffusion.build_omni(variant_config(variant, offload), 0)

    assert seen["value"] == expected


@pytest.mark.parametrize("variant", [*OTHER_VARIANTS, "multiview"])
def test_seacache_chunking_user_value_wins_for_every_variant(variant):
    config = GeneratorConfig(
        core={"model_variant": variant},
        acceleration={"cache_backend": "sea_cache", "cache_config": {"sea_history_chunk_rows": 7, "sea_threshold": 0.2}},
    ).resolve()
    assert config.acceleration.cache_config["sea_threshold"] == 0.2
    assert config.acceleration.cache_config["sea_history_chunk_rows"] == 7


@pytest.mark.parametrize("variant", [*OTHER_VARIANTS, "multiview"])
def test_seacache_chunking_default_is_multiview_only(variant):
    cache_config = GeneratorConfig(
        core={"model_variant": variant}, acceleration={"cache_backend": "sea_cache"}
    ).resolve().acceleration.cache_config
    if variant == "multiview":
        assert cache_config["sea_history_chunk_rows"] == 65536
    else:
        assert "sea_history_chunk_rows" not in cache_config

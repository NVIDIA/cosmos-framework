# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Behaviour of the Cosmos3 vLLM patches as installed in the serving image."""

from io import BytesIO
from types import SimpleNamespace

import pytest

weight_utils = pytest.importorskip("vllm.model_executor.model_loader.weight_utils")
compute_mm_encoder_budget = pytest.importorskip(
    "vllm.v1.core.encoder_cache_manager"
).compute_mm_encoder_budget

# --- streaming-cosmos3.patch: encoder-cache floor ---------------------------
# The floor disables the cache's capacity-pressure eviction. Applied without
# streaming, it turned cross-request embedding reuse into an unbounded GPU leak
# (limit_mm_per_prompt's 999-item video fallback inflated the budget 2273x and
# OOMed an H200).

_TOKS_PER_ITEM = {"image": 1_000, "video": 4_000}
_SCHEDULER = SimpleNamespace(
    disable_chunked_mm_input=False,
    max_num_batched_tokens=16_384,
    max_num_encoder_input_tokens=8_192,
    encoder_cache_size=8_192,
)


def _cache_size(items_per_prompt):
    _, cache_size = compute_mm_encoder_budget(
        _SCHEDULER, _TOKS_PER_ITEM, items_per_prompt
    )
    return cache_size


def test_encoder_cache_is_not_floored_without_streaming(monkeypatch):
    monkeypatch.delenv("COSMOS3_STREAMING__ENABLED", raising=False)

    assert _cache_size({"image": 64, "video": 999}) == 8_192


@pytest.mark.parametrize("value", ["", "0", "false", "off"])
def test_encoder_cache_floor_ignores_disabled_streaming(monkeypatch, value):
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", value)

    assert _cache_size({"image": 64}) == 8_192


def test_streaming_floors_encoder_cache_to_image_working_set(monkeypatch):
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "1")

    # 64 images x 1000 tokens + 30% headroom.
    assert _cache_size({"image": 64}) == 83_200


def test_streaming_floor_ignores_video_limit(monkeypatch):
    monkeypatch.setenv("COSMOS3_STREAMING__ENABLED", "1")

    assert _cache_size({"video": 999}) == 8_192
    assert _cache_size({"image": 2, "video": 999}) == 8_192


# --- mmap-readonly-cosmos3.patch: unified-memory gate -------
# Dropping write permission from the checkpoint mapping keeps safetensors pages
# reclaimable on unified-memory Tegra SKUs; discrete SKUs must be unchanged.


@pytest.fixture
def mmap_gate(monkeypatch):
    """Return a probe for the gate with a fake filesystem."""
    monkeypatch.delenv("VLLM_CHECKPOINT_MMAP_READONLY", raising=False)

    def probe(existing=(), compatible=None):
        existing = set(existing)
        monkeypatch.setattr(weight_utils.os.path, "exists", existing.__contains__)

        def fake_open(path, *args, **kwargs):
            assert path == "/proc/device-tree/compatible"
            if compatible is None:
                raise FileNotFoundError(path)
            return BytesIO(compatible)

        monkeypatch.setattr(weight_utils, "open", fake_open, raising=False)
        weight_utils._checkpoint_mmap_readonly_enabled.cache_clear()
        try:
            return weight_utils._checkpoint_mmap_readonly_enabled()
        finally:
            weight_utils._checkpoint_mmap_readonly_enabled.cache_clear()

    return probe


def test_mmap_gate_is_off_on_discrete_gpus(mmap_gate):
    assert mmap_gate() is False


@pytest.mark.parametrize(
    "probe",
    [
        {"existing": ["/etc/nv_tegra_release"]},
        {"compatible": b"nvidia,p3971\0nvidia,tegra264\0"},
        {"existing": ["/dev/nvmap"]},
    ],
)
def test_mmap_gate_is_on_for_unified_memory(mmap_gate, probe):
    assert mmap_gate(**probe) is True


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1", True), ("true", True), ("0", False), ("no", False)],
)
def test_mmap_gate_env_override_wins(mmap_gate, monkeypatch, value, expected):
    monkeypatch.setenv("VLLM_CHECKPOINT_MMAP_READONLY", value)

    assert mmap_gate(existing=["/etc/nv_tegra_release"]) is expected

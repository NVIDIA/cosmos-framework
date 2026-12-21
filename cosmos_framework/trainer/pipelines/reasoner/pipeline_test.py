# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""Reasoner pipeline originals from ``models/vlm_model_test.py``.

Sound-encoder checkpoint exclusion (``ReasonerPipeline.state_dict``/``load_state_dict``),
the FSDP-ignored encoder set and the encoder dtype cast share ``_make_sound_checkpoint_stub``.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_framework.model.reasoner.parallelize import _collect_ignored_audio_params
from cosmos_framework.runtime.manifests.reasoner import _set_sound_und_encoder_dtype_for_fsdp
from cosmos_framework.trainer.pipelines.reasoner.config import ReasonerPipelineConfig
from cosmos_framework.trainer.pipelines.reasoner.pipeline import (
    ReasonerPipeline,
    _is_sound_und_encoder_state_dict_key,
)


def _make_sound_checkpoint_stub(*, sound_und: bool = True, exclude_encoder: bool = False) -> ReasonerPipeline:
    model = ReasonerPipeline.__new__(ReasonerPipeline)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        sound_und=sound_und,
        sound_und_config=SimpleNamespace(
            exclude_frozen_encoder_from_training_checkpoint=exclude_encoder,
            freeze_projector=False,
        ),
    )
    model.model = nn.Module()
    model.model.sound_und = sound_und
    model.model.sound_und_config = model.config.sound_und_config
    model.model.model = nn.Module()
    model.model.model.reasoner = nn.Linear(2, 2, bias=False)
    if sound_und:
        model.model.model.sound_und_model = nn.Module()
        model.model.model.sound_und_model.encoder = nn.Linear(2, 2, bias=False)
        model.model.model.sound_und_model.projector = nn.Linear(2, 2, bias=False)
    return model


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "key",
    [
        "model.model.sound_und_model.encoder.weight",
        "model._orig_mod.model.sound_und_model.encoder.weight",
        "model.model.sound_und_model.encoder._checkpoint_wrapped_module.weight",
    ],
)
def test_sound_encoder_state_key_matches_canonical_wrapper_variants(key: str) -> None:
    assert _is_sound_und_encoder_state_dict_key(key)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "key",
    [
        "model.model.sound_und_model.projector.weight",
        "model.model.other.encoder.weight",
        "unrelated.model.model.sound_und_model.encoder.weight",
    ],
)
def test_sound_encoder_state_key_rejects_non_encoder_namespaces(key: str) -> None:
    assert not _is_sound_und_encoder_state_dict_key(key)


@pytest.mark.L0
@pytest.mark.CPU
def test_sound_checkpoint_exclusion_is_exact_and_preserves_projector() -> None:
    model = _make_sound_checkpoint_stub(exclude_encoder=True)
    state_dict = model.state_dict()

    assert not any(_is_sound_und_encoder_state_dict_key(key) for key in state_dict)
    assert "model.model.sound_und_model.projector.weight" in state_dict
    assert "model.model.reasoner.weight" in state_dict


@pytest.mark.L0
@pytest.mark.CPU
def test_dcp_model_state_dict_honors_sound_encoder_exclusion() -> None:
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    model = _make_sound_checkpoint_stub(exclude_encoder=True)
    state_dict = get_model_state_dict(model)

    assert not any(_is_sound_und_encoder_state_dict_key(key) for key in state_dict)
    assert "model.model.sound_und_model.projector.weight" in state_dict


@pytest.mark.L0
@pytest.mark.CPU
def test_sound_checkpoint_exclusion_load_preserves_artifact_encoder() -> None:
    model = _make_sound_checkpoint_stub(exclude_encoder=True)
    full_state_dict = nn.Module.state_dict(model)
    encoder_key = "model.model.sound_und_model.encoder.weight"
    projector_key = "model.model.sound_und_model.projector.weight"
    encoder_before = full_state_dict[encoder_key].clone()
    incoming = {key: torch.full_like(value, 7.0) for key, value in full_state_dict.items()}

    incompatible = model.load_state_dict(incoming, strict=True)

    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    assert torch.equal(model.model.model.sound_und_model.encoder.weight, encoder_before)
    assert torch.equal(model.model.model.sound_und_model.projector.weight, incoming[projector_key])
    assert torch.equal(model.model.model.reasoner.weight, incoming["model.model.reasoner.weight"])


@pytest.mark.L0
@pytest.mark.CPU
def test_sound_checkpoint_default_false_matches_plain_module_state_dict() -> None:
    model = _make_sound_checkpoint_stub(exclude_encoder=False)
    expected = nn.Module.state_dict(model)
    actual = model.state_dict()

    assert list(actual) == list(expected)
    assert all(torch.equal(actual[key], expected[key]) for key in expected)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("freeze_encoder", [False, True])
def test_fsdp_ignores_only_frozen_encoder_not_projector(freeze_encoder: bool) -> None:
    model = _make_sound_checkpoint_stub(exclude_encoder=False)
    encoder = model.model.model.sound_und_model.encoder
    encoder.requires_grad_(not freeze_encoder)
    ignored = _collect_ignored_audio_params(model.model)

    assert ignored == (set(encoder.parameters()) if freeze_encoder else set())
    assert ignored.isdisjoint(model.model.model.sound_und_model.projector.parameters())


@pytest.mark.L0
@pytest.mark.CPU
def test_no_fsdp_keeps_audio_encoder_and_projector_in_same_master_dtype() -> None:
    model = _make_sound_checkpoint_stub(exclude_encoder=False)
    encoder = model.model.model.sound_und_model.encoder
    projector = model.model.model.sound_und_model.projector

    _set_sound_und_encoder_dtype_for_fsdp(
        model.model,
        precision="bfloat16",
        fsdp_enabled=False,
    )

    assert encoder.weight.dtype == torch.float32
    assert projector.weight.dtype == torch.float32
    output = projector(encoder(torch.ones(1, 2)))
    assert output.dtype == torch.float32


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("freeze_encoder", [False, True])
def test_fsdp_casts_only_ignored_audio_encoder_to_forward_dtype(freeze_encoder: bool) -> None:
    model = _make_sound_checkpoint_stub(exclude_encoder=False)
    encoder = model.model.model.sound_und_model.encoder
    projector = model.model.model.sound_und_model.projector
    encoder.requires_grad_(not freeze_encoder)

    _set_sound_und_encoder_dtype_for_fsdp(
        model.model,
        precision="bfloat16",
        fsdp_enabled=True,
    )

    assert encoder.weight.dtype == (torch.bfloat16 if freeze_encoder else torch.float32)
    assert projector.weight.dtype == torch.float32


@pytest.mark.L0
@pytest.mark.CPU
def test_from_model_rejects_a_grouped_gemm_it_cannot_apply() -> None:
    """from_model skips parallelize(), the only place moe.grouped_gemm is applied, so it must refuse
    a non-default choice instead of silently running torch._grouped_mm."""
    config = ReasonerPipelineConfig()
    config.moe.grouped_gemm = "quack_dynamic"
    with pytest.raises(ValueError, match="cannot apply moe.grouped_gemm='quack_dynamic'"):
        ReasonerPipeline.from_model(nn.Linear(2, 2), config=config, hf_config=SimpleNamespace())

    pipeline = ReasonerPipeline.from_model(
        nn.Linear(2, 2), config=ReasonerPipelineConfig(), hf_config=SimpleNamespace()
    )
    assert pipeline.config.moe.grouped_gemm == "torch"

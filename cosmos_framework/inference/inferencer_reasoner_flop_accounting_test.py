# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU check that a standalone reasoner request reports its FLOP total as unavailable, not as an idle 0.0."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.inference.inferencer import Inferencer
from cosmos_framework.runtime.profiling.flops.omni_mot import get_omni_mot_model_descriptor
from cosmos_framework.runtime.profiling.flops.omni_mot_inference import (
    GenerationFlopStats,
    generation_flop_scope,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _stats() -> GenerationFlopStats:
    descriptor = get_omni_mot_model_descriptor(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        intermediate_size=16,
        vocab_size=32,
        use_moe=False,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        decoder_sparse_step=1,
        latent_patch_size=2,
        latent_channel_size=4,
        action_dim=8,
        sound_dim=8,
        frequency_embedding_size=8,
        predict_text_tokens=False,
    )
    return GenerationFlopStats(descriptor, use_cuda_events=False)


def _inferencer() -> Inferencer:
    pipeline = SimpleNamespace(
        tokenize_caption=lambda prompt, system_prompt=None: [1, 2, 3],
        special_tokens={"eos_token_id": 2},
        text_tokenizer=SimpleNamespace(pad_token_id=0, decode=lambda ids, skip_special_tokens=True: "answer"),
        net=SimpleNamespace(generate_reasoner_text=lambda **kwargs: torch.tensor([[5, 6]])),
    )
    inferencer = object.__new__(Inferencer)
    inferencer.executor = SimpleNamespace(device="cpu", pipeline=pipeline)  # type: ignore[assignment]
    inferencer.active_scope = None  # the default Inferencer.__init__ sets; this fixture skips __init__
    return inferencer


def _sample() -> SimpleNamespace:
    return SimpleNamespace(
        prompt="hello",
        system_prompt=None,
        max_new_tokens=2,
        do_sample=False,
        temperature=None,
        top_k=None,
        top_p=None,
        repetition_penalty=None,
        presence_penalty=None,
        seed=0,
    )


def test_standalone_reasoner_text_is_declared_uncounted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "cosmos_framework.inference.inferencer._reasoner_pipeline",
        lambda executor: executor.pipeline,
    )
    stats = _stats()
    with generation_flop_scope(stats):
        _inferencer()._generate_reasoner_text(_sample(), writer=False)  # type: ignore[arg-type]
    unsupported = stats.to_dict()["unsupported_reasons"]
    assert "reasoner_text" in unsupported
    assert stats.to_dict()["total_flops"] is None


def test_without_a_recorder_the_reasoner_request_is_unaffected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "cosmos_framework.inference.inferencer._reasoner_pipeline",
        lambda executor: executor.pipeline,
    )
    assert _inferencer()._generate_reasoner_text(_sample(), writer=False) is None  # type: ignore[arg-type]

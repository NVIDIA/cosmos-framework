# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Fused CE (``model/fused_ce.py``) against the logits objective on a tiny dense Qwen3.5, CPU reference path."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

transformers = pytest.importorskip("transformers", minversion="5.8.1")
from transformers import AutoModelForImageTextToText, GPT2Config, GPT2LMHeadModel

from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM
from cosmos_framework.posttrain.algorithm.sft import make_objective
from cosmos_framework.posttrain.config.sft import SFTConfig
from cosmos_framework.posttrain.model.fused_ce import enable_fused_ce
from cosmos_framework.posttrain.model.hf import HFModel
from cosmos_framework.posttrain.model.protocol import FusedCrossEntropyPolicy
from cosmos_framework.posttrain.roles.trainer.llm import LLMTrainer
from cosmos_framework.posttrain.tests.helpers.qwen3_5_sft import (
    IMAGE_TOKENS,
    QwenPacker,
    image_media,
    tiny_qwen3_5_config,
)
from cosmos_framework.posttrain.tests.helpers.sft_objective import MemoryPacker

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        yield
    torch.set_num_threads(threads)


def _models(tmp_path: Path, tied: bool = False) -> tuple[HFModel, HFModel]:
    """The same checkpoint built twice through ``HFModel``: logits backend and fused backend."""
    source = AutoModelForImageTextToText.from_config(
        tiny_qwen3_5_config(tied), attn_implementation="eager", dtype=torch.float32
    )
    source.save_pretrained(tmp_path)
    models = []
    for fused in (False, True):
        model = HFModel(str(tmp_path), dtype=torch.float32, attn_implementation="eager")
        model.setup(None)
        if fused:
            enable_fused_ce(model)
        models.append(model)
    return models[0], models[1]


def _rows(packer: MemoryPacker, media: bool = False) -> list[Any]:
    """Unequal lengths, right padding and interior masks; with ``media`` the second row carries one image."""
    image = IMAGE_TOKENS if media else [15, 16, 17]
    rows = [
        packer.add([1, 2, 3, 4, 5], [-100, 2, 3, -100, 5]),
        packer.add([6, *image, 7, 8, 9, 10, 11], [-100, -100, -100, -100, 7, 8, -100, 10, 11]),
        packer.add([12, 13, 14], [-100, 13, 14]),
    ]
    if media:
        packer.samples[rows[1].id].mm_kwargs = image_media(seed=1)
    return rows


def _grads(model: HFModel) -> dict[str, torch.Tensor]:
    return {name: param.grad.clone() for name, param in model.net.named_parameters() if param.grad is not None}


@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("chunk_size", [1, 3, 1024])
@pytest.mark.parametrize("media", [False, True])
def test_fused_matches_logits_loss_metrics_and_gradients(
    tmp_path: Path, exponent: float, chunk_size: int, media: bool
) -> None:
    logits_model, fused_model = _models(tmp_path)
    assert isinstance(fused_model, FusedCrossEntropyPolicy) and not isinstance(logits_model, FusedCrossEntropyPolicy)
    packer = QwenPacker()
    rows = _rows(packer, media)
    reference = make_objective(packer, ce_exponent=exponent)
    fused = make_objective(packer, ce_exponent=exponent, ce_backend="fused", fused_ce_chunk_size=chunk_size)
    expected, expected_metrics = reference(logits_model, rows)
    actual, actual_metrics = fused(fused_model, rows)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    for key in ("sft_valid_tokens", "sft_valid_sequences", OBJECTIVE_WEIGHT_SUM):
        assert actual_metrics[key] == expected_metrics[key]
    torch.testing.assert_close(actual_metrics["sft_loss"], expected_metrics["sft_loss"], rtol=1e-5, atol=1e-6)
    (expected * 0.37).backward()
    (actual * 0.37).backward()
    expected_grads, actual_grads = _grads(logits_model), _grads(fused_model)
    assert expected_grads.keys() == actual_grads.keys()
    assert {name for name, _ in fused_model.net.named_parameters()} == set(actual_grads)
    for name, grad in expected_grads.items():
        torch.testing.assert_close(actual_grads[name], grad, rtol=1e-4, atol=1e-6, msg=name)


def test_dummy_rows_and_validation_without_grad(tmp_path: Path) -> None:
    logits_model, fused_model = _models(tmp_path)
    packer = QwenPacker()
    real = packer.add([1, 2, 3, 4], [-100, 2, 3, 4], weight=1.0)
    dummy = packer.add([5, 6, 7, 8, 9], [-100, 6, 7, 8, 9], weight=0.0)
    fused = make_objective(packer, ce_backend="fused")
    expected, _ = make_objective(packer)(logits_model, [real, dummy])
    actual, metrics = fused(fused_model, [real, dummy])
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert metrics["sft_valid_tokens"] == 3 and metrics["sft_valid_sequences"] == 1
    actual.backward()
    assert all(param.grad is not None for param in fused_model.net.parameters())
    fused_model.net.zero_grad(set_to_none=True)
    with torch.no_grad():
        evaluated, _ = fused(fused_model, [real, dummy])
    torch.testing.assert_close(evaluated, actual.detach())


def test_accumulation_update_matches_logits_backend(tmp_path: Path) -> None:
    logits_model, fused_model = _models(tmp_path)
    packer = QwenPacker()
    rows = _rows(packer)
    updated = []
    for model, objective in (
        (logits_model, make_objective(packer, ce_exponent=0.5)),
        (fused_model, make_objective(packer, ce_exponent=0.5, ce_backend="fused", fused_ce_chunk_size=2)),
    ):
        trainer = LLMTrainer(model, objective, torch.optim.SGD(model.net.parameters(), lr=0.5), grad_accum=len(rows))
        for row in rows:
            trainer.train([row])
        assert trainer.iteration() == 1
        updated.append(dict(model.net.named_parameters()))
    for name, param in updated[0].items():
        torch.testing.assert_close(updated[1][name], param, rtol=1e-5, atol=1e-6, msg=name)


def test_tied_head_receives_both_gradient_paths(tmp_path: Path) -> None:
    logits_model, fused_model = _models(tmp_path, tied=True)
    assert fused_model.net.get_output_embeddings().weight is fused_model.net.get_input_embeddings().weight
    packer = QwenPacker()
    rows = _rows(packer)
    make_objective(packer)(logits_model, rows)[0].backward()
    make_objective(packer, ce_backend="fused")(fused_model, rows)[0].backward()
    expected = logits_model.net.get_input_embeddings().weight.grad
    torch.testing.assert_close(fused_model.net.get_input_embeddings().weight.grad, expected, rtol=1e-4, atol=1e-6)


def test_plain_forward_state_dict_and_identity_are_unchanged(tmp_path: Path) -> None:
    logits_model, fused_model = _models(tmp_path)
    assert fused_model.net.state_dict().keys() == logits_model.net.state_dict().keys()
    ids = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(fused_model(input_ids=ids), logits_model(input_ids=ids), rtol=0, atol=0)
    packer = QwenPacker()
    default = make_objective(packer).identity
    assert "ce_backend" not in default
    assert make_objective(packer, ce_backend="logits", fused_ce_chunk_size=7).identity == default
    fused = make_objective(packer, ce_backend="fused", fused_ce_chunk_size=7).identity
    assert fused["ce_backend"] == "fused"
    assert fused == make_objective(packer, ce_backend="fused", fused_ce_chunk_size=8).identity


def test_fused_refusals(tmp_path: Path) -> None:
    packer = QwenPacker()
    rows = _rows(packer)
    logits_model, _ = _models(tmp_path)
    with pytest.raises(TypeError, match="FusedCrossEntropyPolicy"):
        make_objective(packer, ce_backend="fused")(logits_model, rows)
    with pytest.raises(ValueError, match="load-balancing"):
        make_objective(packer, ce_backend="fused", moe_lbl_coeff=0.01)
    with pytest.raises(ValueError, match="chunk_size"):
        make_objective(packer, ce_backend="fused", fused_ce_chunk_size=0)
    with pytest.raises(ValueError, match="ce_backend"):
        SFTConfig(ce_backend="segmented")
    with pytest.raises(ValueError, match="fused_ce_chunk_size"):
        SFTConfig(ce_backend="fused", fused_ce_chunk_size=0)
    with pytest.raises(ValueError, match="load-balancing"):
        SFTConfig(ce_backend="fused", moe_lbl_coeff=0.01)
    gpt2 = GPT2LMHeadModel(GPT2Config(vocab_size=16, n_positions=8, n_layer=1, n_head=1, n_embd=8))
    with pytest.raises(TypeError, match="model_backend='hf'"):
        enable_fused_ce(gpt2)
    gpt2.save_pretrained(tmp_path / "gpt2")
    gpt2_policy = HFModel(str(tmp_path / "gpt2"), dtype=torch.float32, attn_implementation="eager")
    gpt2_policy.setup(None)
    with pytest.raises(NotImplementedError, match="qwen3_5"):
        enable_fused_ce(gpt2_policy)
    with pytest.raises(RuntimeError, match="already"):
        enable_fused_ce(_models(tmp_path)[1])

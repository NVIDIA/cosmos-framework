# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Fused SFT CE preserves natural MoE routing, gradients and accumulated updates."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("transformers", minversion="5.8.1")
from transformers import AutoModelForImageTextToText

from cosmos_framework.posttrain.algorithm.sft import make_objective
from cosmos_framework.posttrain.model.fused_ce import enable_fused_ce
from cosmos_framework.posttrain.model.qwen3_5_moe import Qwen35MoePolicy
from cosmos_framework.posttrain.roles.trainer.llm import LLMTrainer
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.tests.helpers.qwen3_5_sft import (
    IMAGE_TOKENS,
    QwenPacker,
    image_media,
    tiny_qwen3_5_moe_config,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(23)
            yield
    finally:
        torch.set_num_threads(threads)


def _models(directory: Path) -> tuple[Qwen35MoePolicy, Qwen35MoePolicy]:
    source = AutoModelForImageTextToText.from_config(
        tiny_qwen3_5_moe_config(), attn_implementation="eager", dtype=torch.float32
    )
    source.config.save_pretrained(directory)
    # The generic loader consumes the released fused-expert checkpoint layout.
    save_file(
        {name: tensor.contiguous() for name, tensor in source.state_dict().items()}, directory / "model.safetensors"
    )
    models = []
    for fused in (False, True):
        model = Qwen35MoePolicy(str(directory), dtype=torch.float32, attn_implementation="eager")
        model.setup(None)
        if fused:
            enable_fused_ce(model)
        models.append(model)
    return models[0], models[1]


def _rows(packer: QwenPacker, media: bool) -> list[Trajectory]:
    middle = IMAGE_TOKENS if media else [15, 16, 17]
    rows = [
        packer.add([1, 2, 3, 4, 5], [-100, 2, 3, -100, 5]),
        packer.add([6, *middle, 7, 8, 9, 10], [-100, -100, -100, -100, 7, 8, -100, 10]),
        packer.add([12, 13, 14], [-100, 13, 14]),
    ]
    if media:
        packer.samples[rows[1].id].mm_kwargs = image_media(seed=1)
    return rows


@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("media", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 3])
def test_moe_fused_matches_logits_loss_and_gradients(
    tmp_path: Path, exponent: float, media: bool, chunk_size: int
) -> None:
    reference, fused = _models(tmp_path)
    packer = QwenPacker()
    rows = _rows(packer, media)
    expected, expected_metrics = make_objective(packer, ce_exponent=exponent)(reference, rows)  # [] loss
    actual, actual_metrics = make_objective(
        packer, ce_exponent=exponent, ce_backend="fused", fused_ce_chunk_size=chunk_size
    )(fused, rows)  # [] loss
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert actual_metrics["sft_valid_tokens"] == expected_metrics["sft_valid_tokens"] == 8
    expected.backward()
    actual.backward()
    names = set()
    for (name, left), (right_name, right) in zip(
        reference.net.named_parameters(), fused.net.named_parameters(), strict=True
    ):
        assert name == right_name and left.grad is not None and right.grad is not None
        torch.testing.assert_close(right.grad, left.grad, rtol=1e-4, atol=1e-6, msg=name)
        if ".mlp.gate.weight" in name or ".experts." in name or name == "lm_head.weight":
            assert torch.count_nonzero(left.grad) > 0, name
            names.add(name)
    assert any(".experts." in name for name in names)
    assert any(".mlp.gate.weight" in name for name in names)
    assert "lm_head.weight" in names
    assert not reference.replay_pinned() and not fused.replay_pinned()


def test_moe_fused_accumulated_update_matches_logits(tmp_path: Path) -> None:
    reference, fused = _models(tmp_path)
    packer = QwenPacker()
    rows = _rows(packer, media=False)
    for model, backend in ((reference, "logits"), (fused, "fused")):
        objective = make_objective(packer, ce_exponent=0.5, ce_backend=backend, fused_ce_chunk_size=2)
        trainer = LLMTrainer(model, objective, torch.optim.SGD(model.net.parameters(), lr=0.5), grad_accum=3)
        for row in rows:
            trainer.train([row])
        assert trainer.iteration() == 1
    for (name, expected), (_, actual) in zip(
        reference.net.named_parameters(), fused.net.named_parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6, msg=name)

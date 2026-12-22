# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The fused model adapter trains like the logits adapter through ReasonerExecutor (tiny Qwen3.5, CPU reference path)."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

transformers = pytest.importorskip("transformers", minversion="5.8.1")
from transformers import AutoModelForImageTextToText

from cosmos_framework.model.reasoner.fused_ce import FusedWeightedCEOutput
from cosmos_framework.trainer.pipelines.reasoner.config import ReasonerExecutorConfig
from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor
from cosmos_framework.posttrain.integrations.framework_sft.assembly import make_pipeline
from cosmos_framework.posttrain.integrations.framework_sft.loss import token_cross_entropy
from cosmos_framework.posttrain.integrations.framework_sft.model import ReasonerModelAdapter
from cosmos_framework.posttrain.model.fused_ce import enable_fused_ce
from cosmos_framework.posttrain.model.hf import HFModel
from cosmos_framework.posttrain.tests.helpers.qwen3_5_sft import (
    IMAGE_TOKENS,
    QwenPacker,
    image_media,
    tiny_qwen3_5_config,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_STATISTICS = (
    "train_objective_numerator",
    "train_objective_denominator",
    "per_sample_token_ce_sum",
    "per_sample_valid_token_count",
    "per_sample_objective_numerator",
    "per_sample_objective_weight",
    "global_objective_weight",
)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        yield
    torch.set_num_threads(threads)


def _models(tmp_path: Path) -> tuple[HFModel, HFModel]:
    """The same checkpoint built twice through ``HFModel``: logits backend and fused backend."""
    source = AutoModelForImageTextToText.from_config(
        tiny_qwen3_5_config(), attn_implementation="eager", dtype=torch.float32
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


def _rows(packer: QwenPacker, media: bool) -> list[Any]:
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


def _executor(model: HFModel, *, fused: bool, exponent: float, chunk_size: int, accumulation: int) -> ReasonerExecutor:
    """The assembly's pipeline/executor settings for ``rl.ce_backend`` and ``rl.grad_accum``."""
    adapter = ReasonerModelAdapter(
        model, collect_routing=False, fused_ce_chunk_size=chunk_size if fused else None, ce_exponent=exponent
    )
    pipeline = make_pipeline(
        adapter,
        hf_config=model.net.config,
        parallel_dims=None,
        precision="float32",
        ce_exponent=exponent,
        window_normalized=accumulation > 1,
    )
    assert pipeline.config.policy.enable_fused_weighted_ce is fused
    settings = ReasonerExecutorConfig()
    settings.policy.use_weighted_ce = True
    settings.policy.weighted_ce_exponent = exponent
    settings.policy.normalize_weighted_ce_over_accumulation_window = accumulation > 1
    return ReasonerExecutor(pipeline, settings, token_loss_fn=token_cross_entropy)


def _step(executor: ReasonerExecutor, batch: dict[str, Any], accumulation: int) -> tuple[dict[str, Any], torch.Tensor]:
    output, loss = executor.training_step(batch, 0)
    (output.get("_backward_loss", loss) / accumulation).backward()
    return output, loss


@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("chunk_size", [1, 3, 1024])
@pytest.mark.parametrize("media", [False, True])
def test_fused_adapter_matches_logits_adapter_through_the_executor(
    tmp_path: Path, exponent: float, chunk_size: int, media: bool
) -> None:
    logits_model, fused_model = _models(tmp_path)
    packer = QwenPacker()
    rows = _rows(packer, media)
    reference = _executor(logits_model, fused=False, exponent=exponent, chunk_size=chunk_size, accumulation=len(rows))
    fused = _executor(fused_model, fused=True, exponent=exponent, chunk_size=chunk_size, accumulation=len(rows))
    for row in rows:
        sample = packer.sft_process_sample(row.transitions[0].targets)
        batch = packer.sft_collate_fn([sample], len(sample.input_ids) + 3)
        expected, expected_loss = _step(reference, copy.deepcopy(batch), len(rows))
        actual, actual_loss = _step(fused, batch, len(rows))
        torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
        for key in _STATISTICS:
            torch.testing.assert_close(actual[key].float(), expected[key].float(), rtol=1e-5, atol=1e-6, msg=key)
    schedulers = []
    for executor in (reference, fused):
        optimizer = torch.optim.SGD(executor.pipeline.parameters(), lr=0.01)
        schedulers.append(torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0))
        executor.on_before_optimizer_step(optimizer, schedulers[-1], 0)
    expected_grads = {name: p.grad for name, p in logits_model.net.named_parameters() if p.grad is not None}
    actual_grads = {name: p.grad for name, p in fused_model.net.named_parameters() if p.grad is not None}
    assert expected_grads.keys() == actual_grads.keys()
    assert {name for name, _ in fused_model.net.named_parameters()} == set(actual_grads)
    for name, grad in expected_grads.items():
        torch.testing.assert_close(actual_grads[name], grad, rtol=1e-4, atol=1e-6, msg=name)


def test_fused_adapter_contract(tmp_path: Path) -> None:
    """The fused adapter needs the capability and the labels; the logits adapter refuses labels."""
    logits_model, fused_model = _models(tmp_path)
    with pytest.raises(TypeError, match="forward_weighted_ce"):
        ReasonerModelAdapter(logits_model, collect_routing=False, fused_ce_chunk_size=4)
    with pytest.raises(ValueError, match="fused_ce_chunk_size"):
        ReasonerModelAdapter(fused_model, collect_routing=False, fused_ce_chunk_size=0)
    packer = QwenPacker()
    sample = packer.sft_process_sample(_rows(packer, media=False)[0].transitions[0].targets)
    batch = packer.sft_collate_fn([sample], len(sample.input_ids) + 2)
    labels = batch.pop("labels")
    fused = ReasonerModelAdapter(fused_model, collect_routing=False, fused_ce_chunk_size=4, ce_exponent=0.5)
    with pytest.raises(ValueError, match="requires the pipeline to pass labels"):
        fused(**copy.deepcopy(batch))
    logits = ReasonerModelAdapter(logits_model, collect_routing=False)
    with pytest.raises(ValueError, match="received labels"):
        logits(labels=labels, **copy.deepcopy(batch))
    output = fused(labels=labels, **batch)
    assert isinstance(output, FusedWeightedCEOutput)
    assert output.loss.ndim == 0 and output.loss.requires_grad
    assert int(output.stats.valid_token_count) == int((labels[:, 1:] != -100).sum())

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare unified accumulated updates with one full-batch weighted-CE update."""

from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp.grad_scaler import GradScaler

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.configs.base.defaults.reasoner_policy import LBLConfig, PolicyConfig
from cosmos_framework.configs.core.config import CheckpointConfig
from cosmos_framework.contracts.training import Qwen35CaptionLoss
from cosmos_framework.model.attention import flash_attn
from cosmos_framework.model.reasoner.qwen35_caption import losses as fused_ce
from cosmos_framework.runtime.manifests import reasoner as reasoner_manifest
from cosmos_framework.trainer.pipelines.reasoner import losses as ce
from cosmos_framework.trainer.pipelines.reasoner.config import (
    ReasonerExecutorConfig,
    ReasonerExecutorPolicyConfig,
    ReasonerPipelineConfig,
)
from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline
from cosmos_framework.trainer.trainer import Trainer

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _CaptionHead(nn.Module):
    embedding: nn.Embedding
    model: nn.Linear
    exponent: float

    def __init__(self, exponent: float) -> None:
        super().__init__()
        self.embedding = nn.Embedding(17, 5)
        self.model = nn.Linear(5, 17, bias=False)
        self.exponent = exponent

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor, **kwargs: Any) -> Qwen35CaptionLoss:
        return Qwen35CaptionLoss(
            *fused_ce.fused_weighted_cross_entropy_loss(
                self.embedding(input_ids), labels, self.model.weight, exponent=self.exponent
            )
        )


class _GradientProbe(Callback):
    gradients: list[dict[str, torch.Tensor]]

    def __init__(self) -> None:
        super().__init__()
        self.gradients = []

    def on_before_optimizer_step(
        self,
        model: ReasonerPipeline,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: GradScaler,
        iteration: int = 0,
    ) -> None:
        self.gradients.append({name: parameter.grad.clone() for name, parameter in model.named_parameters()})
        # The real trainer must finish window normalization before clipping callbacks run.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.01)


def _no_profile(*args: Any, **kwargs: Any) -> nullcontext[None]:
    return nullcontext()


def _make_model(
    monkeypatch: pytest.MonkeyPatch, exponent: float, normalize: bool = True, *, model_type: str = "qwen3_5"
) -> tuple[ReasonerPipeline, ReasonerExecutor]:
    def init_vlm(self: ReasonerPipeline, config: ReasonerPipelineConfig, checkpoint: CheckpointConfig) -> None:
        setattr(self, "model", _CaptionHead(exponent))
        self.hf_config = SimpleNamespace(model_type=model_type)
        setattr(self, "parallel_dims", None)

    def scalar_ce(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
        return F.cross_entropy(F.linear(hidden, weight), labels, ignore_index=ignore_index, reduction="sum")

    def init_flash_attn_meta(deterministic: bool) -> None:
        pass

    monkeypatch.setattr(reasoner_manifest, "_init_vlm", init_vlm)
    monkeypatch.setattr(flash_attn, "init_flash_attn_meta", init_flash_attn_meta)
    monkeypatch.setattr(fused_ce, "_fused_linear_ce_sum", scalar_ce)
    executor_config = ReasonerExecutorConfig(
        policy=ReasonerExecutorPolicyConfig(
            use_weighted_ce=True,
            weighted_ce_exponent=exponent,
            normalize_weighted_ce_over_accumulation_window=normalize,
        ),
        lbl=LBLConfig(coeff=0.1 if model_type == "qwen3_vl_moe" else None, method="global"),
    )
    pipeline = ReasonerPipeline(
        ReasonerPipelineConfig(
            policy=PolicyConfig(
                use_weighted_ce=True,
                enable_fused_weighted_ce=True,
                weighted_ce_exponent=exponent,
                normalize_weighted_ce_over_accumulation_window=normalize,
            ),
            lbl=LBLConfig(coeff=0.1 if model_type == "qwen3_vl_moe" else None, method="global"),
        ),
        executor_config,
        CheckpointConfig(),
    )
    return pipeline, ReasonerExecutor(pipeline, executor_config)


@pytest.mark.parametrize("microbatches", [1, 2, 32])
@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("all_ignored", [False, True])
def test_accumulation_matches_full_batch_update(
    monkeypatch: pytest.MonkeyPatch, microbatches: int, exponent: float, all_ignored: bool
) -> None:
    torch.manual_seed(110)
    model, executor = _make_model(monkeypatch, exponent)
    reference = deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    probe = _GradientProbe()
    trainer = Trainer.__new__(Trainer)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(
            grad_accum_iter=microbatches,
            distributed_parallelism="fsdp",
            straggler_detection=SimpleNamespace(analyze_forward=False, analyze_backward=False, analyze_optimizer=False),
        )
    )
    monkeypatch.setattr(trainer, "training_timer", _no_profile, raising=False)
    monkeypatch.setattr(trainer, "straggler_detector", SimpleNamespace(profile_section=_no_profile), raising=False)
    monkeypatch.setattr(trainer, "callbacks", probe, raising=False)
    scaler = GradScaler("cpu", enabled=False)
    trainer.executor, trainer.model_ddp = executor, model
    trainer.optimizer, trainer.scheduler, trainer.grad_scaler = optimizer, scheduler, scaler
    trainer.grad_accum_iter = 0

    # Two consecutive windows also verify that the denominator is reset after each update.
    for window in range(2):
        ids = torch.randint(0, 17, (32, 9))
        labels = torch.full_like(ids, -100)
        counts = [0] + [1] * 15 + [3] * 8 + [8] * 8
        if window:
            counts.reverse()
        for row, count in enumerate(counts):
            if count and not all_ignored:
                labels[row, -count:] = ids[row, -count:]
        reference_head = cast(_CaptionHead, reference.model)
        logits = reference_head.model(reference_head.embedding(ids))
        reference_loss = ce.weighted_cross_entropy_loss(logits, labels, exponent)
        assert isinstance(reference_loss, torch.Tensor)
        reference_loss.backward()
        expected_gradients = {name: parameter.grad.clone() for name, parameter in reference.named_parameters()}
        torch.nn.utils.clip_grad_norm_(reference.parameters(), max_norm=0.01)
        reference_optimizer.step()
        reference_optimizer.zero_grad(set_to_none=True)

        accumulated = 0
        numerator = torch.zeros(())
        denominator = torch.zeros(())
        for input_batch, label_batch in zip(ids.chunk(microbatches), labels.chunk(microbatches), strict=True):
            output, _ = trainer.training_step({"input_ids": input_batch, "labels": label_batch}, iteration=window)
            accumulated = trainer.grad_accum_iter
            numerator += output["train_objective_numerator"]
            denominator += output["train_objective_denominator"]
        assert accumulated == 0
        assert executor._weighted_ce_window_denominator is None
        assert executor._weighted_ce_window_microbatches == 0
        torch.testing.assert_close(numerator / denominator.clamp(min=1), reference_loss.detach())
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(probe.gradients[window][name], expected_gradients[name], atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(parameter, dict(reference.named_parameters())[name], atol=2e-6, rtol=2e-5)


def test_window_normalization_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    model, executor = _make_model(monkeypatch, exponent=0.5, normalize=False)
    ids = torch.tensor([[1, 2, 3, 4]])
    output, loss = executor.training_step({"input_ids": ids, "labels": ids.clone()}, iteration=0)
    assert "_backward_loss" not in output
    assert executor._weighted_ce_window_denominator is None
    torch.testing.assert_close(output["train_objective_numerator"], loss.detach())
    assert output["train_objective_denominator"].item() == 1


@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0])
def test_moe_accumulation_keeps_auxiliary_objective_separate(monkeypatch: pytest.MonkeyPatch, exponent: float) -> None:
    torch.manual_seed(917)
    model, executor = _make_model(monkeypatch, exponent, model_type="qwen3_vl_moe")
    reference = deepcopy(model)
    assert executor.requires_accumulation_window

    def auxiliary(self: ReasonerPipeline) -> torch.Tensor:
        # A differentiable auxiliary objective isolates the trainer's CE/aux scaling
        # from MoE routing kernels, whose distributed parity is tested separately.
        return 0.1 * cast(_CaptionHead, self.model).model.weight.square().mean()

    monkeypatch.setattr(ReasonerExecutor, "_moe_load_balancing_loss", lambda self: auxiliary(self.pipeline))
    ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    labels = torch.tensor([[-100, -100, -100, -100, 5], [-100, 7, 8, 9, 10]])
    reference_head = cast(_CaptionHead, reference.model)
    reference_ce = ce.weighted_cross_entropy_loss(reference_head.model(reference_head.embedding(ids)), labels, exponent)
    assert isinstance(reference_ce, torch.Tensor)
    expected = reference_ce + auxiliary(reference)
    expected.backward()
    batches = tuple({"input_ids": ids[i : i + 1], "labels": labels[i : i + 1].clone()} for i in range(2))
    executor.prepare_accumulation_window(batches)
    for batch in batches:
        output, loss = executor.training_step(batch, iteration=0)
        (output.get("_backward_loss", loss) / len(batches)).backward()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    executor.on_before_optimizer_step(optimizer, scheduler, iteration=0)
    for actual, wanted in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, wanted.grad, atol=2e-6, rtol=2e-5)
    assert executor._weighted_ce_window_plan is None
    assert executor._weighted_ce_window_denominator is None

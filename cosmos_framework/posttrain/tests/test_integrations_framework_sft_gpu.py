# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CUDA BF16 window reduction retains the original SFT kernel and scalar precision."""

import copy
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.trainer.pipelines.reasoner.config import (
    ReasonerExecutorConfig,
    ReasonerPipelineConfig,
)
from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline
from cosmos_framework.posttrain.algorithm.primitives.objective import (
    OBJECTIVE_WEIGHT_SUM,
    backward,
    normalization_scale,
)
from cosmos_framework.posttrain.algorithm.sft import make_objective
from cosmos_framework.posttrain.integrations.framework_sft.loss import token_cross_entropy
from cosmos_framework.posttrain.integrations.framework_sft.model import ReasonerModelAdapter
from cosmos_framework.posttrain.tests.helpers.sft_objective import MemoryPacker, Policy

pytestmark = [pytest.mark.L0, pytest.mark.GPU]


@pytest.mark.parametrize("accumulation", [1, 2, 4])
def test_cuda_bf16_sft_window_preserves_kernel_and_normalization_precision(accumulation: int) -> None:
    assert torch.cuda.is_available()
    torch.manual_seed(19)
    policy = Policy()
    policy.net.to(device="cuda", dtype=torch.bfloat16)
    reference = copy.deepcopy(policy)
    packer = MemoryPacker()
    rows = [
        packer.add([1, 2, 3, 4], [-100, 2, 3, 4]),
        packer.add([5, 6, 7], [-100, -100, 7]),
        packer.add([3, 4, 5], [-100, 4, 5]),
        packer.add([2, 3, 4, 5, 6, 7], [-100, -100, 4, 5, 6, 7]),
    ][:accumulation]
    objective = make_objective(packer, ce_exponent=0.5)
    weight_sum = 0.0
    for row in rows:
        loss, metrics = objective(reference, [row])
        weight = metrics[OBJECTIVE_WEIGHT_SUM]
        backward(loss, objective.reduction, accumulation, weight)
        weight_sum += weight
    if accumulation > 1:
        for parameter in reference.net.parameters():
            assert parameter.grad is not None
            parameter.grad.mul_(normalization_scale(weight_sum))

    config = ReasonerPipelineConfig()
    config.policy.use_weighted_ce = True
    config.policy.normalize_weighted_ce_over_accumulation_window = accumulation > 1
    pipeline = ReasonerPipeline.from_model(
        ReasonerModelAdapter(policy, collect_routing=False), config=config, hf_config=SimpleNamespace(model_type="gpt2")
    )
    settings = ReasonerExecutorConfig(auxiliary_weighting="objective_weight")
    settings.policy.use_weighted_ce = True
    settings.policy.weighted_ce_exponent = 0.5
    executor = ReasonerExecutor(pipeline, settings, token_loss_fn=token_cross_entropy)
    for row in rows:
        sample = packer.sft_process_sample(row.transitions[0].targets)
        batch = packer.sft_collate_fn([sample], len(sample.input_ids))
        moved = {key: value.cuda() for key, value in batch.items()}
        output, loss = executor.training_step(moved, 0)
        (output.get("_backward_loss", loss) / accumulation).backward()
    optimizer = torch.optim.SGD(pipeline.parameters(), lr=0.01)
    executor.on_before_optimizer_step(optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0), 0)
    for actual, expected in zip(policy.net.parameters(), reference.net.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)

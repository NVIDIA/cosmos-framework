# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The same SFT targets train through ReasonerExecutor, including unequal accumulation windows."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
import torch
from torch.multiprocessing.spawn import spawn

from cosmos_framework.model.common.load_balancing_stats import LBLMetadata
from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer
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
from cosmos_framework.posttrain.config.sft import SFTDatasetConfig
from cosmos_framework.posttrain.data.packer.sft import QwenSFTDataPacker
from cosmos_framework.posttrain.integrations.framework_sft.callbacks import (
    SFTCheckpointArchiveCallback,
    SFTMetricsCallback,
    SFTStateCallback,
    SFTTerminationCallback,
)
from cosmos_framework.posttrain.integrations.framework_sft.data import ReasonerSFTLoader, require_supervised_targets
from cosmos_framework.posttrain.integrations.framework_sft.loss import token_cross_entropy
from cosmos_framework.posttrain.integrations.framework_sft.model import ReasonerModelAdapter
from cosmos_framework.posttrain.roles.env.sft import build_sft_env
from cosmos_framework.posttrain.tests.helpers.sft_objective import MemoryPacker, Policy
from cosmos_framework.posttrain.tests.helpers.sft_packer import local_tokenizer

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("accumulation", [1, 2, 3])
def test_reasoner_executor_preserves_sft_window_gradients(exponent: float, accumulation: int) -> None:
    torch.manual_seed(73)
    policy = Policy()
    baseline = copy.deepcopy(policy)
    packer = MemoryPacker(padding=3)
    rows = [
        packer.add([1, 2, 3, 4], [-100, -100, 3, 4]),
        packer.add([5, 6, 7], [-100, -100, 7]),
        packer.add([3, 4, 5, 6], [-100, 4, 5, 6]),
    ][:accumulation]
    expected, _ = make_objective(packer, ce_exponent=exponent)(baseline, rows)
    assert isinstance(expected, torch.Tensor)
    expected.backward()
    config = ReasonerPipelineConfig()
    config.policy.use_weighted_ce = True
    config.policy.normalize_weighted_ce_over_accumulation_window = True
    pipeline = ReasonerPipeline.from_model(
        ReasonerModelAdapter(policy, collect_routing=False), config=config, hf_config=SimpleNamespace(model_type="gpt2")
    )
    settings = ReasonerExecutorConfig()
    settings.policy.use_weighted_ce = True
    settings.policy.weighted_ce_exponent = exponent
    executor = ReasonerExecutor(pipeline, settings, token_loss_fn=token_cross_entropy)
    optimizer = torch.optim.SGD(pipeline.parameters(), lr=0.01)
    for row in rows:
        sample = packer.sft_process_sample(row.transitions[0].targets)
        batch = packer.sft_collate_fn([sample], len(sample.input_ids) + 3)
        output, loss = executor.training_step(batch, 0)
        (output.get("_backward_loss", loss) / accumulation).backward()
    executor.on_before_optimizer_step(optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0), 0)
    for actual, reference in zip(policy.net.parameters(), baseline.net.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, reference.grad)
    assert len(tuple(pipeline.parameters())) == len(tuple(policy.net.parameters()))


def _loader(tmp_path: Path, *, training: bool = True, count: int = 3) -> ReasonerSFTLoader:
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": str(i)},
                        {"role": "assistant", "content": "answer " + str(i)},
                    ]
                }
            )
            for i in range(count)
        )
    )
    source = build_sft_env(SFTDatasetConfig(path=str(path)), 42, training=training)
    return ReasonerSFTLoader(source, QwenSFTDataPacker(local_tokenizer(), max_length=256), 2)


def test_loader_cursor_restores_next_packed_batch(tmp_path: Path) -> None:
    loader = _loader(tmp_path)
    next(iter(loader))
    callback = SFTStateCallback(loader, {"objective": "fixture"})
    saved = callback.state_dict()
    expected = next(iter(loader))
    restored = _loader(tmp_path)
    receiver = SFTStateCallback(restored, {"objective": "fixture"})
    receiver.load_state_dict(saved)
    receiver.on_train_start(None, 1)
    actual = next(iter(restored))
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])


def test_validation_tail_is_unsupervised_and_finite(tmp_path: Path) -> None:
    loader = _loader(tmp_path, training=False)
    batches = list(loader)
    assert len(batches) == 2
    assert (batches[-1]["labels"][0] != -100).any()
    assert (batches[-1]["labels"][1] == -100).all()


def test_resume_identity_refused_before_cursor_mutation(tmp_path: Path) -> None:
    loader = _loader(tmp_path)
    receiver = SFTStateCallback(loader, {"source": "new"})
    before = copy.deepcopy(loader.state_dict())
    with pytest.raises(ValueError, match="identity differs"):
        receiver.load_state_dict({"version": 1, "identity": {"source": "old"}, "cursor": {}})
    assert loader.state_dict() == before
    with pytest.raises(RuntimeError, match="requires its data cursor"):
        receiver.on_train_start(None, 1)


def test_framework_optimizer_container_restores_moments_and_groups() -> None:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.weight], "lr": 0.01, "weight_decay": 0.1},
            {"params": [model.bias], "lr": 0.001, "weight_decay": 0.0},
        ]
    )
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    container = OptimizersContainer.from_optimizers(model, [optimizer])
    state = container.state_dict()
    new_model = copy.deepcopy(model)
    new_opt = torch.optim.AdamW(
        [
            {"params": [new_model.weight], "lr": 0.01, "weight_decay": 0.1},
            {"params": [new_model.bias], "lr": 0.001, "weight_decay": 0.0},
        ]
    )
    restored = OptimizersContainer.from_optimizers(new_model, [new_opt])
    restored.load_state_dict(state)
    for key in state:
        assert key in restored.state_dict()
    for old, new in zip(optimizer.state.values(), new_opt.state.values(), strict=True):
        for key in old:
            torch.testing.assert_close(old[key], new[key])
    assert [g["lr"] for g in new_opt.param_groups] == [0.01, 0.001]
    assert [g["weight_decay"] for g in new_opt.param_groups] == [0.1, 0.0]


class _RoutingPolicy(Policy):
    """Small differentiable router exposes the same sufficient statistics as native MoE."""

    metadata: LBLMetadata

    def begin_lbl_collection(self) -> int:
        return 1

    def forward_policy_batch(self, batch: dict) -> object:
        output = super().forward_policy_batch(batch)
        probabilities = torch.softmax(output.logits[..., :3], dim=-1)
        mask = batch["attention_mask"].bool()
        selected = probabilities.argmax(dim=-1)
        counts = torch.nn.functional.one_hot(selected[mask], 3).sum(dim=0)
        self.metadata = LBLMetadata(
            counts, mask.sum().reshape(1), probabilities[mask].mean(dim=0), torch.ones(1, dtype=torch.long)
        )
        return output

    def collect_lbl_metadata(self) -> list:
        return [self.metadata]


@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("weighting", ["objective_weight", "microbatch_mean"])
def test_reasoner_moe_accumulation_preserves_declared_auxiliary_weighting(
    exponent: float, weighting: Literal["objective_weight", "microbatch_mean"]
) -> None:
    torch.manual_seed(19)
    policy = _RoutingPolicy()
    baseline = copy.deepcopy(policy)
    packer = MemoryPacker()
    rows = [packer.add([1, 2, 3, 4], [-100, 2, 3, 4]), packer.add([5, 6, 7], [-100, -100, 7])]
    objective = make_objective(packer, ce_exponent=exponent, moe_lbl_coeff=0.08, moe_lbl_method="local")
    losses, weights, aux = [], [], []
    for row in rows:
        loss, metrics = objective(baseline, [row])
        losses.append(loss)
        weights.append(metrics[OBJECTIVE_WEIGHT_SUM])
        aux.append(metrics["sft_lbl_loss"])
    if weighting == "objective_weight":
        expected = sum(loss * weight for loss, weight in zip(losses, weights, strict=True)) / sum(weights)
    else:
        # Recompute graph-carrying routing terms; detached metrics above only identify CE values.
        # This arm is checked against the executor's existing mean-aux formula below via an independent forward.
        from cosmos_framework.posttrain.algorithm.sft import load_balancing_loss

        ce_objective = make_objective(packer, ce_exponent=exponent)
        expected, _ = ce_objective(baseline, rows)
        terms = []
        for row in rows:
            sample = packer.sft_process_sample(row.transitions[0].targets)
            batch = packer.sft_collate_fn([sample], len(sample.input_ids))
            batch.pop("labels")
            baseline.forward_policy_batch(batch)
            terms.append(load_balancing_loss(baseline.collect_lbl_metadata(), coeff=0.08, method="local")[0])
        expected = expected + sum(terms) / len(terms)
    assert isinstance(expected, torch.Tensor)
    expected.backward()
    config = ReasonerPipelineConfig()
    config.policy.use_weighted_ce = True
    config.policy.normalize_weighted_ce_over_accumulation_window = True
    adapter = ReasonerModelAdapter(policy, collect_routing=True)
    pipeline = ReasonerPipeline.from_model(
        adapter,
        config=config,
        hf_config=SimpleNamespace(model_type="qwen3_vl_moe"),
        routing_metadata=adapter.routing_metadata,
    )
    settings = ReasonerExecutorConfig(auxiliary_weighting=weighting)
    settings.policy.use_weighted_ce = True
    settings.policy.weighted_ce_exponent = exponent
    settings.lbl.coeff = 0.08
    settings.lbl.method = "local"
    executor = ReasonerExecutor(pipeline, settings)
    batches = []
    for row in rows:
        sample = packer.sft_process_sample(row.transitions[0].targets)
        batches.append(packer.sft_collate_fn([sample], len(sample.input_ids)))
    executor.prepare_accumulation_window(tuple(batches))
    for batch in batches:
        output, loss = executor.training_step(batch, 0)
        (output["_backward_loss"] / len(batches)).backward()
    optimizer = torch.optim.SGD(pipeline.parameters(), lr=0.01)
    executor.on_before_optimizer_step(optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0), 0)
    for actual, reference in zip(policy.net.parameters(), baseline.net.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, reference.grad)


@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("accumulation", [1, 2, 3])
def test_reasoner_moe_bf16_preserves_sft_accumulation_rounding(exponent: float, accumulation: int) -> None:
    torch.manual_seed(19)
    policy = _RoutingPolicy()
    policy.net.to(torch.bfloat16)
    baseline = copy.deepcopy(policy)
    packer = MemoryPacker()
    rows = [
        packer.add([1, 2, 3, 4], [-100, 2, 3, 4]),
        packer.add([5, 6, 7], [-100, -100, 7]),
        packer.add([3, 4, 5], [-100, 4, 5]),
    ][:accumulation]
    objective = make_objective(packer, ce_exponent=exponent, moe_lbl_coeff=0.08, moe_lbl_method="local")
    weight_sum = 0.0
    for row in rows:
        loss, metrics = objective(baseline, [row])
        weight = metrics[OBJECTIVE_WEIGHT_SUM]
        backward(loss, objective.reduction, accumulation, weight)
        weight_sum += weight
    if accumulation > 1:
        for parameter in baseline.net.parameters():
            assert parameter.grad is not None
            parameter.grad.mul_(normalization_scale(weight_sum))

    config = ReasonerPipelineConfig()
    config.policy.use_weighted_ce = True
    config.policy.normalize_weighted_ce_over_accumulation_window = accumulation > 1
    adapter = ReasonerModelAdapter(policy, collect_routing=True)
    pipeline = ReasonerPipeline.from_model(
        adapter,
        config=config,
        hf_config=SimpleNamespace(model_type="qwen3_vl_moe"),
        routing_metadata=adapter.routing_metadata,
    )
    settings = ReasonerExecutorConfig(auxiliary_weighting="objective_weight")
    settings.policy.use_weighted_ce = True
    settings.policy.weighted_ce_exponent = exponent
    settings.lbl.coeff = 0.08
    settings.lbl.method = "local"
    executor = ReasonerExecutor(pipeline, settings, token_loss_fn=token_cross_entropy)
    batches = []
    for row in rows:
        sample = packer.sft_process_sample(row.transitions[0].targets)
        batches.append(packer.sft_collate_fn([sample], len(sample.input_ids)))
    if accumulation > 1:
        executor.prepare_accumulation_window(tuple(batches))
    for batch in batches:
        output, _ = executor.training_step(batch, 0)
        (output["_backward_loss"] / accumulation).backward()
    optimizer = torch.optim.SGD(pipeline.parameters(), lr=0.01)
    executor.on_before_optimizer_step(optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0), 0)
    for actual, reference in zip(policy.net.parameters(), baseline.net.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, reference.grad, rtol=0, atol=0)


def test_dataloader_cycles_without_advancing_model_rng_or_prefetching(tmp_path: Path) -> None:
    loader = _loader(tmp_path)
    expected = _loader(tmp_path)
    torch.manual_seed(87)
    rng = torch.get_rng_state().clone()
    iterator = iter(loader.as_dataloader())
    torch.testing.assert_close(torch.get_rng_state(), rng)
    assert loader.state_dict() == expected.state_dict()
    for _ in range(7):
        actual = next(iterator)
        reference = next(iter(expected))
        for key in actual:
            torch.testing.assert_close(actual[key], reference[key])
        assert loader.state_dict() == expected.state_dict()
    torch.testing.assert_close(torch.get_rng_state(), rng)


def test_metrics_aggregate_complete_window_and_disabled_clipping_preserves_gradient(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    model.weight.grad = torch.tensor([[3.0, 4.0]])
    callback = SFTMetricsCallback(max_grad_norm=0.0)
    callback.config = SimpleNamespace(job=SimpleNamespace(path_local=str(tmp_path)))
    before = model.weight.grad.clone()
    callback.on_before_optimizer_step(model, None, None, None)
    torch.testing.assert_close(model.weight.grad, before)
    assert callback.grad_norm == 5.0
    for numerator, denominator, auxiliary in [(6.0, 3.0, 0.5), (2.0, 1.0, 1.5)]:
        output = {
            "per_sample_objective_numerator": torch.tensor([numerator]),
            "per_sample_objective_weight": torch.tensor([denominator]),
            "global_objective_weight": torch.tensor(denominator),
            "aux_loss": torch.tensor(auxiliary),
        }
        callback.on_training_step_batch_end(None, {}, output, torch.tensor(0.0))
    callback.on_training_step_end(None, {}, {}, torch.tensor(999.0), 1)
    row = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert row == {"step": 1, "objective": 2.75, "ce_loss": 2.0, "aux_loss": 0.75, "grad_norm": 5.0}
    assert callback.training_totals is None


def test_single_microbatch_metrics_do_not_count_auxiliary_loss_twice(tmp_path: Path) -> None:
    callback = SFTMetricsCallback(max_grad_norm=1.0)
    callback.config = SimpleNamespace(job=SimpleNamespace(path_local=str(tmp_path)))
    output = {
        "train_objective_numerator": torch.tensor(3.0),
        "train_objective_denominator": torch.tensor(1.0),
        "per_sample_objective_numerator": torch.tensor([4.0]),
        "per_sample_objective_weight": torch.tensor([2.0]),
        "global_objective_weight": torch.tensor(2.0),
        "aux_loss": torch.tensor(1.0),
    }
    callback.on_training_step_batch_end(None, {}, output, torch.tensor(3.0))
    callback.on_training_step_end(None, {}, output, torch.tensor(3.0), 1)
    row = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert row["objective"] == 3.0
    assert row["ce_loss"] == 2.0
    assert row["aux_loss"] == 1.0


@pytest.mark.parametrize("weighting", ["microbatch_mean", "objective_weight"])
def test_window_scale_type_follows_auxiliary_weighting(
    weighting: Literal["microbatch_mean", "objective_weight"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default mode keeps its historical tensor scale; only objective_weight uses a Python scalar."""
    config = ReasonerPipelineConfig()
    config.policy.use_weighted_ce = True
    config.policy.normalize_weighted_ce_over_accumulation_window = True
    pipeline = ReasonerPipeline.from_model(
        ReasonerModelAdapter(Policy(), collect_routing=False),
        config=config,
        hf_config=SimpleNamespace(model_type="gpt2"),
    )
    settings = ReasonerExecutorConfig(auxiliary_weighting=weighting)
    settings.policy.use_weighted_ce = True
    executor = ReasonerExecutor(pipeline, settings)
    executor._weighted_ce_window_denominator = torch.tensor(4.0)
    executor._weighted_ce_window_microbatches = 2
    optimizer = torch.optim.SGD(pipeline.parameters(), lr=0.01)
    for parameter in pipeline.parameters():
        parameter.grad = torch.ones_like(parameter)
    scales: list[object] = []
    original = torch.Tensor.mul_

    def recording(self: torch.Tensor, other: object) -> torch.Tensor:
        scales.append(other)
        return original(self, other)

    monkeypatch.setattr(torch.Tensor, "mul_", recording)
    executor.on_before_optimizer_step(optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0), 0)
    assert scales
    expected_type = float if weighting == "objective_weight" else torch.Tensor
    assert all(type(scale) is expected_type or isinstance(scale, expected_type) for scale in scales)
    for parameter in pipeline.parameters():
        torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 0.5))


def test_nonfinite_window_refused_before_optimizer_step() -> None:
    callback = SFTMetricsCallback(max_grad_norm=1.0)
    with pytest.raises(FloatingPointError, match="nonfinite loss"):
        callback.on_before_backward(None, torch.tensor(float("nan")))
    model = torch.nn.Linear(1, 1)
    model.weight.grad = torch.tensor([[float("inf")]])
    with pytest.raises(FloatingPointError, match="nonfinite gradient norm"):
        callback.on_before_optimizer_step(model, None, None, None)


def test_validation_restores_training_rng_and_uses_token_weighting(tmp_path: Path) -> None:
    callback = SFTMetricsCallback(max_grad_norm=0.0)
    callback.config = SimpleNamespace(job=SimpleNamespace(path_local=str(tmp_path)))
    torch.manual_seed(99)
    rng = torch.get_rng_state().clone()
    callback.on_validation_start(None, None)
    torch.rand(15)
    for numerator, denominator in [(6.0, 3.0), (2.0, 1.0)]:
        callback.on_validation_step_end(
            None,
            {},
            {"val_token_ce_sum": torch.tensor(numerator), "val_n_valid_tokens": torch.tensor(denominator)},
            torch.tensor(999.0),
        )
    callback.on_validation_end(None, 2)
    torch.testing.assert_close(torch.get_rng_state(), rng)
    assert json.loads((tmp_path / "metrics.jsonl").read_text()) == {"step": 2, "val/loss_avg": 2.0, "val/tokens": 4.0}


def _distributed_sft_worker(rank: int, rendezvous: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        for moe in (False, True):
            for exponent in (0.0, 0.5, 1.0):
                torch.manual_seed(29)
                policy = _RoutingPolicy() if moe else Policy()
                baseline = copy.deepcopy(policy)
                packer = MemoryPacker(padding=2)
                rows = [
                    packer.add([1, 2, 3, 4], [-100, -100, -100, -100] if rank == 0 else [-100, 2, 3, 4]),
                    packer.add([5, 6, 7], [-100, 6, 7] if rank == 0 else [-100, -100, 7]),
                ]
                objective = make_objective(
                    packer, ce_exponent=exponent, moe_lbl_coeff=0.08 if moe else 0.0, moe_lbl_method="global"
                )
                losses, weights = [], []
                for row in rows:
                    loss, metrics = objective(baseline, [row])
                    losses.append(loss)
                    weights.append(metrics[OBJECTIVE_WEIGHT_SUM])
                expected = sum(loss * weight for loss, weight in zip(losses, weights, strict=True)) / sum(weights)
                assert isinstance(expected, torch.Tensor)
                expected.backward()
                config = ReasonerPipelineConfig()
                config.policy.use_weighted_ce = True
                config.policy.normalize_weighted_ce_over_accumulation_window = True
                adapter = ReasonerModelAdapter(policy, collect_routing=moe)
                pipeline = ReasonerPipeline.from_model(
                    adapter,
                    config=config,
                    hf_config=SimpleNamespace(model_type="qwen3_vl_moe" if moe else "gpt2"),
                    parallel_dims=SimpleNamespace(cp_enabled=False, dp_mesh=mesh),
                    routing_metadata=adapter.routing_metadata,
                )
                settings = ReasonerExecutorConfig(auxiliary_weighting="objective_weight")
                settings.policy.use_weighted_ce = True
                settings.policy.weighted_ce_exponent = exponent
                settings.lbl.coeff = 0.08 if moe else None
                settings.lbl.method = "global"
                executor = ReasonerExecutor(pipeline, settings, token_loss_fn=token_cross_entropy)
                batches = [
                    packer.sft_collate_fn([packer.sft_process_sample(row.transitions[0].targets)], 6) for row in rows
                ]
                if moe:
                    executor.prepare_accumulation_window(tuple(batches))
                for batch in batches:
                    output, loss = executor.training_step(batch, 0)
                    (output.get("_backward_loss", loss) / len(batches)).backward()
                optimizer = torch.optim.SGD(pipeline.parameters(), lr=0.01)
                executor.on_before_optimizer_step(
                    optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0), 0
                )
                for actual, reference in zip(policy.net.parameters(), baseline.net.parameters(), strict=True):
                    torch.testing.assert_close(actual.grad, reference.grad)
        # No rank may step on an entirely unsupervised microbatch, while an empty local shard is supported above.
        with pytest.raises(ValueError, match="no supervised tokens across ranks"):
            require_supervised_targets(torch.full((1, 4), -100))
    finally:
        dist.destroy_process_group()


def test_distributed_unequal_ranks_empty_local_targets_and_global_moe_match_posttrain(tmp_path: Path) -> None:
    spawn(_distributed_sft_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2)


def test_globally_empty_targets_refused_but_one_shifted_target_is_valid() -> None:
    with pytest.raises(ValueError, match="no supervised tokens across ranks"):
        require_supervised_targets(torch.tensor([[1, -100, -100]]))
    require_supervised_targets(torch.tensor([[-100, -100, 1]]))


@pytest.mark.parametrize("weighting", ["objective_weight", "microbatch_mean"])
def test_planned_window_without_router_metadata_is_refused(
    weighting: Literal["objective_weight", "microbatch_mean"],
) -> None:
    """A planned MoE window with no load-balancing loss would silently mis-scale the gradients."""
    torch.manual_seed(19)
    packer = MemoryPacker()
    rows = [packer.add([1, 2, 3, 4], [-100, 2, 3, 4]), packer.add([5, 6, 7], [-100, -100, 7])]
    config = ReasonerPipelineConfig()
    config.policy.use_weighted_ce = True
    config.policy.normalize_weighted_ce_over_accumulation_window = True
    # An MoE model type with the objective enabled, but a pipeline that publishes no router metadata.
    pipeline = ReasonerPipeline.from_model(
        ReasonerModelAdapter(Policy(), collect_routing=False),
        config=config,
        hf_config=SimpleNamespace(model_type="qwen3_vl_moe"),
    )
    settings = ReasonerExecutorConfig(auxiliary_weighting=weighting)
    settings.policy.use_weighted_ce = True
    settings.lbl.coeff = 0.08
    settings.lbl.method = "local"
    executor = ReasonerExecutor(pipeline, settings)
    batches = []
    for row in rows:
        sample = packer.sft_process_sample(row.transitions[0].targets)
        batches.append(packer.sft_collate_fn([sample], len(sample.input_ids)))
    executor.prepare_accumulation_window(tuple(batches))
    with pytest.raises(RuntimeError, match="router metadata"):
        executor.training_step(batches[0], 0)


def test_objective_weight_window_recovers_the_data_parallel_degree() -> None:
    """The TOKEN_SUM recovery uses the DP mesh size, not the world size, and refuses other replication."""
    config = ReasonerPipelineConfig()
    config.policy.use_weighted_ce = True
    config.policy.normalize_weighted_ce_over_accumulation_window = True
    pipeline = ReasonerPipeline.from_model(
        ReasonerModelAdapter(Policy(), collect_routing=False),
        config=config,
        hf_config=SimpleNamespace(model_type="gpt2"),
        parallel_dims=SimpleNamespace(cp_enabled=False, dp_mesh=SimpleNamespace(size=lambda: 4)),
    )
    settings = ReasonerExecutorConfig(auxiliary_weighting="objective_weight")
    settings.policy.use_weighted_ce = True
    executor = ReasonerExecutor(pipeline, settings)
    assert executor._data_parallel_workers() == 4
    pipeline.parallel_dims = SimpleNamespace(cp_enabled=False, dp_mesh=None, cfgp_enabled=True)
    with pytest.raises(NotImplementedError, match="data parallelism"):
        executor._data_parallel_workers()
    pipeline.parallel_dims = None
    assert executor._data_parallel_workers() == 1


def test_resume_source_preflight_names_differing_keys_and_pruned_optimizer_state(tmp_path: Path) -> None:
    import pickle

    from cosmos_framework.posttrain.integrations.framework_sft.assembly import check_resume_source

    source = tmp_path / "iter_000000002"
    (source / "dataloader").mkdir(parents=True)
    identity = {"version": 1, "max_steps": 5, "seed": 42, "parallelism": (1, 4)}
    # Stored as the callback writes it: the tuple has become a list.
    with (source / "dataloader" / "rank_0.pkl").open("wb") as stream:
        pickle.dump({"version": 1, "identity": {**identity, "parallelism": [1, 4]}, "cursor": {}}, stream)
    with pytest.raises(ValueError, match="identity differs in: max_steps, seed"):
        check_resume_source(source, 0, {**identity, "max_steps": 3, "seed": 7})
    with pytest.raises(ValueError, match="identity differs in: parallelism"):
        check_resume_source(source, 0, {**identity, "parallelism": (2, 2)})
    with pytest.raises(ValueError, match="no optimizer state"):
        check_resume_source(source, 0, identity)
    (source / "optim").mkdir()
    check_resume_source(source, 0, identity)
    check_resume_source(str(source) + "/", 0, identity, backend_key=None)
    # A checkpoint written while the callback still held the LazyCall's DictConfig: still compared key by key.
    from omegaconf import OmegaConf

    with (source / "dataloader" / "rank_0.pkl").open("wb") as stream:
        pickle.dump({"version": 1, "identity": OmegaConf.create(identity), "cursor": {}}, stream)
    check_resume_source(source, 0, identity)
    with pytest.raises(ValueError, match="identity differs in: seed"):
        check_resume_source(source, 0, {**identity, "seed": 7})
    with (source / "dataloader" / "rank_0.pkl").open("wb") as stream:
        pickle.dump({"version": 2, "identity": identity, "cursor": {}}, stream)
    with pytest.raises(ValueError, match=r"no readable continuation identity \(version=2"):
        check_resume_source(source, 0, identity)


def test_resume_identity_folds_the_fusedadam_implementation_spelling(tmp_path: Path) -> None:
    """A checkpoint that recorded `fusedadam` with the implicit default (`impl=""`, apex at the time) continues under
    the TE default and under an explicit `impl="apex"`, on the preflight and on the callback alike; a changed
    optimizer hyperparameter is still refused, and so is a different optimizer class."""
    import pickle
    from dataclasses import asdict

    from cosmos_framework.posttrain.config.rl import OptimizerConfig, continuation_optimizer_identity
    from cosmos_framework.posttrain.integrations.framework_sft.assembly import check_resume_source

    recorded = {"version": 1, "max_steps": 5, "optimizer": asdict(OptimizerConfig(name="fusedadam", lr=1e-5))}
    assert recorded["optimizer"]["impl"] == ""
    source = tmp_path / "iter_000000003"
    (source / "dataloader").mkdir(parents=True)
    (source / "optim").mkdir()
    with (source / "dataloader" / "rank_0.pkl").open("wb") as stream:
        pickle.dump({"version": 1, "identity": recorded, "cursor": {}}, stream)

    def current(**overrides: object) -> dict[str, object]:
        return {
            **recorded,
            "optimizer": continuation_optimizer_identity(
                OptimizerConfig(**{"name": "fusedadam", "lr": 1e-5, **overrides})
            ),
        }

    check_resume_source(source, 0, current())
    check_resume_source(source, 0, current(impl="te"))
    check_resume_source(source, 0, current(impl="apex"))
    with pytest.raises(ValueError, match="identity differs in: optimizer"):
        check_resume_source(source, 0, current(impl="apex", lr=2e-5))
    with pytest.raises(ValueError, match="identity differs in: optimizer"):
        check_resume_source(
            source, 0, {**recorded, "optimizer": continuation_optimizer_identity(OptimizerConfig(name="adamw"))}
        )

    loader = _loader(tmp_path)
    receiver = SFTStateCallback(loader, current(impl="apex"))
    receiver.load_state_dict({"version": 1, "identity": recorded, "cursor": loader.state_dict()})
    assert receiver.restored
    # The other direction: an identity stored with an explicit spelling reads back under the default.
    stored_explicit = {**recorded, "optimizer": asdict(OptimizerConfig(name="fusedadam", lr=1e-5, impl="te"))}
    SFTStateCallback(_loader(tmp_path), current()).load_state_dict(
        {"version": 1, "identity": stored_explicit, "cursor": loader.state_dict()}
    )
    with pytest.raises(ValueError, match="identity differs"):
        SFTStateCallback(_loader(tmp_path), current(lr=2e-5)).load_state_dict(
            {"version": 1, "identity": recorded, "cursor": loader.state_dict()}
        )


def test_state_callback_stores_a_plain_identity(tmp_path: Path) -> None:
    """The LazyCall hands over a DictConfig; the checkpoint must carry and compare a plain mapping."""
    from omegaconf import DictConfig, OmegaConf

    identity = {"version": 1, "model_build": {"depth": 2}, "seed": 42, "parallelism": (1, 4)}
    callback = SFTStateCallback(loader=_loader(tmp_path), identity=OmegaConf.create(identity))
    assert type(callback.identity) is dict and callback.identity == {**identity, "parallelism": [1, 4]}
    # The same canonical form from a plain dict holding a tuple, as assembly computes it.
    assert SFTStateCallback(loader=_loader(tmp_path), identity=identity).identity == callback.identity
    state = callback.state_dict()
    assert type(state["identity"]) is dict and type(state["identity"]["model_build"]) is dict
    callback.load_state_dict({"version": 1, "identity": OmegaConf.create(identity), "cursor": state["cursor"]})
    assert callback.restored
    with pytest.raises(ValueError, match="identity differs"):
        callback.load_state_dict({"version": 1, "identity": {**identity, "seed": 7}, "cursor": state["cursor"]})
    assert isinstance(OmegaConf.create(identity), DictConfig)


def test_termination_callback_shortens_the_horizon_once_at_the_triggering_step(tmp_path: Path) -> None:
    """No trigger leaves the horizon alone; the sentinel ends training at the current step, which the final save covers."""
    sentinel = tmp_path / "SIGUSR1_RECEIVED"
    callback = SFTTerminationCallback(sentinel=str(sentinel))
    callback.trainer = SimpleNamespace(
        max_iterations=10,
        callbacks=SimpleNamespace(_callbacks=[]),
        config=SimpleNamespace(trainer=SimpleNamespace(run_validation=True, validation_iter=3)),
        validate=lambda *args, **kwargs: pytest.fail("validation must not run after a termination trigger"),
    )
    callback.trainer.callbacks._callbacks.append(callback)
    assert SFTTerminationCallback.installed(callback.trainer) is callback
    loss = torch.zeros(())
    callback.on_training_step_end(None, {}, {}, loss, iteration=1)
    assert callback.watch is None and callback.trainer.max_iterations == 10
    callback.on_train_start(None, iteration=0)
    callback.on_training_step_end(None, {}, {}, loss, iteration=2)
    assert (callback.reason, callback.stopped_at, callback.trainer.max_iterations) == (None, None, 10)
    assert callback.trainer.config.trainer.run_validation is True
    sentinel.write_text("")
    callback.on_training_step_end(None, {}, {}, loss, iteration=3)
    assert callback.reason == f"sentinel {sentinel}" and callback.stopped_at == 3
    assert callback.trainer.max_iterations == 3
    # The validation pass due at this boundary (3 % validation_iter == 0) is skipped: the grace period is for the save.
    assert callback.trainer.config.trainer.run_validation is False
    # A later call (validation or a second hook) does not move the horizon again.
    callback.on_training_step_end(None, {}, {}, loss, iteration=4)
    assert callback.stopped_at == 3 and callback.trainer.max_iterations == 3
    with pytest.raises(RuntimeError, match="no termination callback"):
        SFTTerminationCallback.installed(SimpleNamespace(callbacks=SimpleNamespace(_callbacks=[])))


def test_termination_callback_keeps_the_boundary_rule_on_the_final_configured_step(tmp_path: Path) -> None:
    """A trigger on the last configured step: the shared callback records nothing (the loop ends anyway), but the
    former posttrain callback still named the reason and skipped the validation due at that boundary so the grace
    period went to the final save. The adapter keeps that; an off-cadence final step with validation due is the case."""
    sentinel = tmp_path / "SIGUSR1_RECEIVED"
    callback = SFTTerminationCallback(sentinel=str(sentinel))
    callback.trainer = SimpleNamespace(
        max_iterations=3,
        callbacks=SimpleNamespace(_callbacks=[]),
        config=SimpleNamespace(trainer=SimpleNamespace(run_validation=True, validation_iter=3)),
        validate=lambda *args, **kwargs: pytest.fail("validation must not run after a termination trigger"),
    )
    callback.trainer.callbacks._callbacks.append(callback)
    callback.on_train_start(None, iteration=0)
    loss = torch.zeros(())
    callback.on_training_step_end(None, {}, {}, loss, iteration=2)
    assert callback.reason is None and callback.trainer.config.trainer.run_validation is True
    sentinel.write_text("")
    callback.on_training_step_end(None, {}, {}, loss, iteration=3)  # the final configured step
    assert callback.reason == f"sentinel {sentinel}" and callback.stopped_at == 3
    assert callback.trainer.max_iterations == 3, "the horizon was already at its end"
    assert callback.trainer.config.trainer.run_validation is False, "the validation due at this boundary is skipped"
    callback.on_training_step_end(None, {}, {}, loss, iteration=4)
    assert callback.stopped_at == 3


def test_termination_callback_skips_validation_on_a_frozen_config(tmp_path: Path) -> None:
    """When the trainer config cannot be mutated, the bound ``validate`` is replaced instead."""

    class Frozen:
        run_validation = True

        def __setattr__(self, name: str, value: object) -> None:
            raise AttributeError("frozen")

    sentinel = tmp_path / "SIGUSR1_RECEIVED"
    sentinel.write_text("")
    callback = SFTTerminationCallback(sentinel=str(sentinel))
    original = lambda *args, **kwargs: pytest.fail("validation must not run after a termination trigger")  # noqa: E731
    callback.trainer = SimpleNamespace(max_iterations=10, config=SimpleNamespace(trainer=Frozen()), validate=original)
    callback.on_train_start(None, iteration=0)
    callback.on_training_step_end(None, {}, {}, torch.zeros(()), iteration=1)
    assert callback.trainer.config.trainer.run_validation is True and callback.trainer.validate is not original
    callback.trainer.validate(None, iteration=1)


def _write_iteration(root: Path, iteration: int) -> Path:
    """One framework DCP iteration directory as the checkpointer leaves it, with the latest pointer moved to it."""
    directory = root / f"iter_{iteration:09}"
    for component in ("model", "optim", "scheduler", "trainer", "dataloader"):
        (directory / component).mkdir(parents=True)
        (directory / component / "__0_0.distcp").write_bytes(b"\0" * 8)
    (root / "latest_checkpoint.txt").write_text(directory.name)
    return directory


def test_archive_callback_prunes_with_existing_entry_semantics(tmp_path: Path) -> None:
    """Without an upload the newest keep_* iterations stay complete, older optimizer state and iterations go."""
    root = tmp_path / "checkpoints"
    for iteration in (1, 2, 3):
        _write_iteration(root, iteration)
    callback = SFTCheckpointArchiveCallback(upload=None, keep_model_last=2, keep_optim_last=1)
    callback.trainer = SimpleNamespace(checkpointer=SimpleNamespace(save_dirname=str(root)))
    callback.on_save_checkpoint_success(iteration=3)
    assert not (root / "iter_000000001").exists()
    assert (root / "iter_000000002" / "model").is_dir() and not (root / "iter_000000002" / "optim").exists()
    assert (root / "iter_000000003" / "optim").is_dir()
    assert (root / "latest_checkpoint.txt").read_text() == "iter_000000003"


def test_archive_callback_never_deletes_the_only_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With an upload, pruning touches only iterations whose marker names this run's destination."""
    from cosmos_framework.posttrain.checkpoint.archive.marker import MARKER_NAME, write_marker
    from cosmos_framework.posttrain.integrations.framework_sft import callbacks as module
    from cosmos_framework.posttrain.utils.object_store import upload_destination_identity

    credentials = tmp_path / "credentials.json"
    credentials.write_text(json.dumps({"endpoint_url": "https://s3.example.com"}))
    upload = {
        "bucket": "bucket",
        "prefix": "project/group/name/20260101000000/checkpoints",
        "credentials": str(credentials),
    }
    root = tmp_path / "checkpoints"
    archived: list[str] = []

    def fake_archive(iter_dir: str, spec: dict[str, str]) -> None:
        name = os.path.basename(iter_dir)
        if name == "iter_000000001":
            raise OSError("endpoint unreachable")
        archived.append(name)
        write_marker(iter_dir, destination=upload_destination_identity(spec, name), files={})

    monkeypatch.setattr(module, "archive_checkpoint", fake_archive)
    callback = module.SFTCheckpointArchiveCallback(upload=upload, keep_model_last=1, keep_optim_last=1)
    callback.trainer = SimpleNamespace(checkpointer=SimpleNamespace(save_dirname=str(root)))
    for iteration in (1, 2, 3):
        _write_iteration(root, iteration)
        callback.on_save_checkpoint_success(iteration=iteration)
    assert archived == ["iter_000000002", "iter_000000003"]
    # Iteration 1 never archived: its bytes and optimizer state are the only copy and stay.
    assert (root / "iter_000000001" / "optim").is_dir() and not (root / "iter_000000001" / MARKER_NAME).exists()
    # Iteration 2 archived and superseded: pruned by keep_model_last=1.
    assert not (root / "iter_000000002").exists()
    # Iteration 3 is the latest and archived: complete, with its marker.
    assert (root / "iter_000000003" / "optim").is_dir() and (root / "iter_000000003" / MARKER_NAME).is_file()
    assert (root / "latest_checkpoint.txt").read_text() == "iter_000000003"

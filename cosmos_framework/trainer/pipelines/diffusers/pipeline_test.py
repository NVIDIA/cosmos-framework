# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU regressions for the upstream Transformer, CF training, and target-only gradients."""

import copy
import json
import random
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from cosmos_framework.checkpoint import diffusers_training as dcp
from cosmos_framework.checkpoint.diffusers_training import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from cosmos_framework.configs.base.diffusers_training import create_klein_trainer
from cosmos_framework.configs.core import LazyCall, LazyDict
from cosmos_framework.runtime.backends.task import TrainingResult
from cosmos_framework.trainer.pipelines.diffusers import distributed
from cosmos_framework.trainer.pipelines.diffusers import (
    klein as klein_training,
)
from cosmos_framework.trainer.pipelines.diffusers.executor import DiffusersExecutor
from cosmos_framework.trainer.pipelines.diffusers.klein import (
    compute_loss,
    configure_training,
    forward_train,
    klein_blocks,
)
from cosmos_framework.trainer.pipelines.diffusers.pipeline import DiffusersPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Runtime:
    """Use a small real Diffusers Transformer, scheduler and packing helpers without a Hub download."""

    def __init__(self, stage: str) -> None:
        diffusers = pytest.importorskip("diffusers")
        klein = diffusers.Flux2KleinPipeline
        self.spec = SimpleNamespace(mode="train", stage=stage, device=torch.device("cpu"), snapshot_digest="original")
        self.trainable_module = diffusers.Flux2Transformer2DModel(
            in_channels=128,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=16,
            axes_dims_rope=(4, 4, 4, 4),
            guidance_embeds=False,
        )
        self.model = SimpleNamespace(
            transformer=self.trainable_module,
            vae=torch.nn.Linear(1, 1),
            text_encoder=torch.nn.Linear(1, 1),
            scheduler=diffusers.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
            _prepare_latent_ids=klein._prepare_latent_ids,
            _pack_latents=klein._pack_latents,
            _unpack_latents_with_ids=klein._unpack_latents_with_ids,
        )
        self.model.vae.dtype = torch.float32
        configure_training(self.model, stage)

    def prepare_inputs(self, samples: Mapping[str, Any]) -> dict[str, Any]:
        return dict(samples)

    def predict(self, batch: dict[str, Any], **options: Any) -> Any:
        raise AssertionError("Training must not invoke the sampler")

    def forward_train(self, batch: dict[str, Any]) -> TrainingResult:
        output = forward_train(self.model, batch)
        return TrainingResult(output, compute_loss(output, batch))


def _batch() -> dict[str, Any]:
    return {
        "latents": torch.randn(1, 128, 2, 3),
        "embeddings": torch.randn(1, 5, 16),
        "txt_ids": torch.zeros(1, 5, 4, dtype=torch.long),
        "timestep_index": 500,
        "noise_seed": 20261223,
    }


def test_flow_objective_uses_target_prefix_and_fresh_schedule() -> None:
    runtime = _Runtime("full")
    batch = _batch()
    batch["reference_tokens"] = torch.randn(1, 3, 128)
    batch["reference_ids"] = torch.zeros(1, 3, 4, dtype=torch.long)
    runtime.model.scheduler.timesteps = torch.zeros(1)
    result = runtime.forward_train(batch)
    output = result.output
    assert runtime.model.scheduler.timesteps.shape == (1,)
    assert output.timestep.item() == 500 and output.sigma.item() == 0.5
    assert output.packed_prediction.shape == (1, 9, 128)
    assert output.img_ids.shape == (1, 6, 4)
    noise = torch.randn(output.z.shape, generator=torch.Generator().manual_seed(20261223))
    torch.testing.assert_close(output.noise, noise, atol=0, rtol=0)
    torch.testing.assert_close(output.noisy, 0.5 * (noise + output.z), atol=0, rtol=0)
    target = noise - output.z
    torch.testing.assert_close(output.target, target, atol=0, rtol=0)
    torch.testing.assert_close(result.loss, (output.prediction - target).square().mean())
    output.packed_prediction.retain_grad()
    result.loss.backward()
    grad = output.packed_prediction.grad
    assert grad is not None and grad[:, :6].abs().sum() > 0 and grad[:, 6:].count_nonzero() == 0
    expected = 2 * (output.packed_prediction[:, :6].detach() - output.velocity) / output.velocity.numel()
    torch.testing.assert_close(grad[:, :6], expected)


@pytest.mark.parametrize("stage", ["lora", "full"])
def test_trainer_registration_optimizer_backward_and_validation(stage: str) -> None:
    if stage == "lora":
        pytest.importorskip("peft")
    runtime = _Runtime(stage)
    pipeline = DiffusersPipeline(runtime)
    assert list(pipeline.children()) == [runtime.trainable_module]
    assert {name.removeprefix("transformer.") for name in pipeline.state_dict()} == set(
        runtime.trainable_module.state_dict()
    )
    pipeline.train()
    frozen = [runtime.model.vae, runtime.model.text_encoder]
    assert all(not m.training and not any(p.requires_grad for p in m.parameters()) for m in frozen)
    executor = DiffusersExecutor(pipeline)
    optimizer, scheduler = executor.init_optimizer_scheduler(
        LazyDict(LazyCall(torch.optim.AdamW)(lr=1e-4), flags={"allow_objects": True}),
        LazyDict(LazyCall(torch.optim.lr_scheduler.ConstantLR)(factor=1.0), flags={"allow_objects": True}),
    )
    before = {name: p.detach().clone() for name, p in pipeline.named_parameters()}
    selected = {name for name, p in pipeline.named_parameters() if p.requires_grad}
    if stage == "lora":
        assert len(selected) == 12 and all("lora_" in k for k in selected)
    else:
        assert selected == set(before)
    assert {id(p) for p in optimizer.param_groups[0]["params"]} == {
        id(p) for p in pipeline.parameters() if p.requires_grad
    }
    batch = _batch()
    metrics, loss = executor.training_step(batch, 0)
    assert loss.ndim == 0 and loss.requires_grad and torch.isfinite(loss)
    assert all(not m.requires_grad for m in metrics.values())
    assert loss.item() == metrics["loss"].item()
    loss.backward()
    assert executor.optimizer_step_allowed(optimizer, scheduler, 0, metrics)
    assert all((p.grad is not None) == p.requires_grad for p in pipeline.parameters())
    optimizer.step()
    scheduler.step()
    changed = {name for name, p in pipeline.named_parameters() if not torch.equal(before[name], p)}
    assert changed and changed <= selected
    pipeline.eval()
    _, validation_loss = executor.validation_step(batch, 1)
    assert torch.isfinite(validation_loss) and not validation_loss.requires_grad


@pytest.mark.parametrize("field", ["reference_ids", "txt_ids"])
def test_batched_positions_must_share_one_layout(field: str) -> None:
    runtime = _Runtime("full")
    single = _batch()
    single["reference_tokens"] = torch.randn(1, 6, 128)
    single["reference_ids"] = runtime.model._prepare_latent_ids(single["latents"])
    single["noise"] = torch.randn_like(single["latents"])
    del single["noise_seed"]
    batch = {
        key: torch.cat((value, value)) if isinstance(value, torch.Tensor) else value for key, value in single.items()
    }
    expected = runtime.forward_train(single).output.prediction
    actual = runtime.forward_train(batch).output.prediction
    torch.testing.assert_close(actual, torch.cat((expected, expected)))
    if field == "reference_ids":
        batch[field][1] = runtime.model._prepare_latent_ids(single["latents"].transpose(-2, -1))[0]
    else:
        batch[field][1, -1, 1] = 1
    with pytest.raises(ValueError, match=field):
        runtime.forward_train(batch)


@pytest.mark.parametrize("local_failure", [True, False])
def test_bad_batch_stops_all_ranks_before_forward(monkeypatch: pytest.MonkeyPatch, local_failure: bool) -> None:
    root = torch.nn.Linear(1, 1)
    monkeypatch.setattr(distributed, "FSDPModule", type(root))
    monkeypatch.setattr(distributed.context, "get_world_size", lambda: 2)

    def reduce(flag: torch.Tensor, op: Any) -> None:
        assert op == torch.distributed.ReduceOp.MAX and flag.item() == int(local_failure)
        flag.fill_(1)

    def gather(error: str | None) -> list[str | None]:
        assert (error is not None) == local_failure
        return [None, "ValueError: missing reference_ids"]

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    monkeypatch.setattr(distributed.context, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="rank 1: ValueError: missing reference_ids"):
        with distributed.agree_on_inputs(root):
            if local_failure:
                raise ValueError("missing reference_ids")
        pytest.fail("Rank reached the sharded forward")


def test_injected_schedule_replays_and_invalid_inputs_fail() -> None:
    runtime = _Runtime("full")
    batch = _batch()
    result = runtime.forward_train(batch)
    del batch["noise_seed"], batch["timestep_index"]
    batch.update(noise=result.output.noise, timestep=result.output.timestep, sigma=result.output.sigma)
    replay = runtime.forward_train(batch)
    torch.testing.assert_close(replay.output.tokens, result.output.tokens, atol=0, rtol=0)
    torch.testing.assert_close(replay.loss, result.loss, atol=0, rtol=0)
    bad_inputs = [
        {"sigma": 1.5},
        {"noise_seed": 42},
        {"reference_tokens": torch.zeros(1, 4, 128)},
        {"latents": torch.zeros(1, 64, 2, 3)},
        {"txt_ids": torch.zeros(1, 5, 3)},
        {"image": object()},
        {"timestep_index": 400},
    ]
    for updates in bad_inputs:
        with pytest.raises(ValueError):
            runtime.forward_train({**batch, **updates})
    del batch["sigma"], batch["timestep"]
    for index in (-1, 0.5, 1000):
        with pytest.raises(ValueError, match="timestep_index"):
            runtime.forward_train({**batch, "timestep_index": index})
    with pytest.raises(ValueError, match="stage"):
        configure_training(runtime.model, "unknown")


@pytest.mark.parametrize("stage", ["full", "lora"])
def test_embedded_trainer_update(stage: str) -> None:
    if stage == "lora":
        pytest.importorskip("peft")
    runtime = _Runtime(stage)
    before = {k: p.detach().clone() for k, p in runtime.trainable_module.named_parameters()}
    trainer = create_klein_trainer(runtime, max_steps=1, accumulation_steps=2)
    try:
        batch = _batch()
        first = trainer.run_microbatch(batch)
        assert first.outcome == "accumulating"
        assert all(torch.equal(p, before[k]) for k, p in runtime.trainable_module.named_parameters())
        result = trainer.run_microbatch(batch)
        assert result.outcome == "applied" and result.optimizer_steps == 1
        assert result.loss is not None and result.loss.requires_grad
        assert result.output["loss"].item() == result.loss.item() and not result.output["loss"].requires_grad
        changed = [p for k, p in runtime.trainable_module.named_parameters() if not torch.equal(p, before[k])]
        assert changed and all(p.requires_grad for p in changed)
        assert all(p.grad is None for p in runtime.model.vae.parameters())
    finally:
        trainer.finalize()


def test_sharding_is_explicit_and_requires_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _Runtime("full")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    for enabled in (False, True):
        with pytest.raises(RuntimeError, match="WORLD_SIZE"):
            create_klein_trainer(runtime, max_steps=1, fsdp=enabled)
    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(RuntimeError, match="initialized process group"):
        create_klein_trainer(runtime, max_steps=1, fsdp=True)
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setattr(distributed.context, "get_world_size", lambda: 4)
    monkeypatch.setattr(distributed.context, "all_gather_object", lambda record: [record] * 4)
    with pytest.raises(RuntimeError, match="explicit FSDP2"):
        create_klein_trainer(runtime, max_steps=1)


@pytest.mark.parametrize("stage", ["lora", "full"])
def test_fsdp_unit_order_and_precision(stage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    root = torch.nn.Module()
    root.transformer_blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(5))
    root.single_transformer_blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(20))
    blocks = [*root.transformer_blocks, *root.single_transformer_blocks]
    if stage == "lora":
        for block in blocks:
            block.weight.requires_grad_(False)
    calls: list[torch.nn.Module] = []

    def shard(unit: torch.nn.Module, children: list[torch.nn.Module], dims: Any, **options: Any) -> int:
        assert options["param_dtype"] is None and options["reduce_dtype"] is torch.float32
        assert set(options.get("ignored_params", [])) == {p for p in unit.parameters() if not p.requires_grad}
        calls.extend([*children, unit])
        return len(children) + 1

    monkeypatch.setattr(distributed, "shard_blocks_then_root", shard)
    monkeypatch.setattr(distributed.context, "sync_model_states", lambda *args, **kwargs: None)
    distributed._shard_modules(
        root,
        klein_blocks(root),
        distributed.ParallelDims(world_size=4, dp_shard=4, dp_replicate=1),
        replicate_frozen=stage == "lora",
    )
    assert calls == [*blocks, root]


@pytest.mark.parametrize("stage", ["lora", "full"])
def test_dcp_fresh_optimizer_and_next_update(stage: str, tmp_path: Path) -> None:
    if stage == "lora":
        pytest.importorskip("peft")
    path = tmp_path / "step1"
    model_id = "tiny@pinned"
    batch = _batch()
    del batch["noise_seed"], batch["timestep_index"]
    trainer = create_klein_trainer(_Runtime(stage), max_steps=2)
    try:
        assert trainer.run_microbatch(batch).outcome == "applied"
        saved = copy.deepcopy(trainer.capture_training_state())
        save_training_checkpoint(trainer, path, sample_cursor=17, model_id=model_id)
        draws = (random.random(), np.random.rand(), torch.rand(3))
        expected = trainer.run_microbatch(batch)
        assert expected.outcome == "applied"
        after = trainer.capture_training_state()
        with pytest.raises(FileExistsError):
            save_training_checkpoint(trainer, path, sample_cursor=18, model_id=model_id)
    finally:
        trainer.finalize()

    wrong = create_klein_trainer(_Runtime(stage), max_steps=2, learning_rate=3e-5)
    try:
        param = next(wrong.executor.pipeline.parameters())
        before = param.detach().clone()
        with pytest.raises(ValueError, match="initial learning rate"):
            load_training_checkpoint(wrong, path, model_id=model_id)
        assert not wrong.optimizer.state and wrong.optimizer_steps == 0
        assert wrong.optimizer.param_groups[0]["lr"] == 3e-5
        torch.testing.assert_close(param, before, atol=0, rtol=0)
    finally:
        wrong.finalize()

    fresh_runtime = _Runtime(stage)
    resumed = create_klein_trainer(fresh_runtime, max_steps=2)
    try:
        with pytest.raises(ValueError, match="model_id"):
            load_training_checkpoint(resumed, path, model_id="other")
        fresh_runtime.spec.training_recipe = "other-recipe"
        with pytest.raises(ValueError, match="Incompatible"):
            load_training_checkpoint(resumed, path, model_id=model_id)
        fresh_runtime.spec.training_recipe = None
        fresh_runtime.spec.snapshot_digest = "other-frozen-snapshot"
        with pytest.raises(ValueError, match="Incompatible"):
            load_training_checkpoint(resumed, path, model_id=model_id)
        fresh_runtime.spec.snapshot_digest = "original"
        assert not resumed.optimizer.state
        assert load_training_checkpoint(resumed, path, model_id=model_id) == 17
        restored = resumed.capture_training_state()
        assert resumed.iteration == resumed.optimizer_steps == 1
        assert restored["trainer"]["scheduler"] == saved["trainer"]["scheduler"]
        torch.testing.assert_close(restored["model"], saved["model"], atol=0, rtol=0)
        torch.testing.assert_close(restored["optim"]["state"], saved["optim"]["state"], atol=0, rtol=0)
        assert (random.random(), np.random.rand()) == draws[:2]
        torch.testing.assert_close(torch.rand(3), draws[2], atol=0, rtol=0)
        actual = resumed.run_microbatch(batch)
        assert actual.outcome == expected.outcome and actual.optimizer_steps == 2
        torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)
        final = resumed.capture_training_state()
        torch.testing.assert_close(final["model"], after["model"], atol=0, rtol=0)
        torch.testing.assert_close(final["optim"]["state"], after["optim"]["state"], atol=0, rtol=0)
        assert final["trainer"]["scheduler"] == after["trainer"]["scheduler"]
    finally:
        resumed.finalize()


def test_dcp_refuses_partial_update_and_invalid_cursor(tmp_path: Path) -> None:
    path = tmp_path / "partial"
    trainer = create_klein_trainer(_Runtime("full"), max_steps=2, accumulation_steps=2)
    try:
        with pytest.raises(ValueError, match="sample_cursor"):
            save_training_checkpoint(trainer, path, sample_cursor=-1, model_id="tiny")
        assert trainer.run_microbatch(_batch()).outcome == "accumulating"
        with pytest.raises(RuntimeError, match="partial accumulation"):
            save_training_checkpoint(trainer, path, sample_cursor=1, model_id="tiny")
        with pytest.raises(RuntimeError, match="partial accumulation"):
            load_training_checkpoint(trainer, path, model_id="tiny")
        assert not path.exists()
    finally:
        trainer.finalize()


@pytest.mark.parametrize("key", ["fsdp", "stage", "snapshot_digest", "accumulation_steps", "learning_rate"])
def test_collective_preflight_rejects_mismatched_recipe(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    def peer_disagrees(local: tuple[dict[str, Any], str | None]) -> list[Any]:
        peer = {**local[0], key: "other"}
        return [local, (peer, None)]

    monkeypatch.setattr(distributed.context, "get_world_size", lambda: 2)
    monkeypatch.setattr(distributed.context, "all_gather_object", peer_disagrees)
    with pytest.raises(ValueError, match=key):
        with distributed.agree_training_setup() as contract:
            contract.update(fsdp=True, stage="full", snapshot_digest="same", accumulation_steps=1, learning_rate=1e-5)


def test_collective_preflight_propagates_rank_local_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(distributed.context, "get_world_size", lambda: 2)
    monkeypatch.setattr(distributed.context, "all_gather_object", lambda local: [local, ({}, "invalid stage")])
    with pytest.raises(RuntimeError, match="rank 1: invalid stage"):
        with distributed.agree_training_setup():
            pass
    with pytest.raises(RuntimeError, match="rank 0: ValueError: invalid local recipe"):
        with distributed.agree_training_setup():
            raise ValueError("invalid local recipe")


@pytest.mark.parametrize("local_finite", [True, False])
def test_nonfinite_loss_aborts_before_backward_on_every_rank(
    monkeypatch: pytest.MonkeyPatch, local_finite: bool
) -> None:
    pipeline = DiffusersPipeline(_Runtime("full"))
    pipeline.parallel_dims = distributed.ParallelDims(world_size=2, dp_shard=2, dp_replicate=1)
    executor = DiffusersExecutor(pipeline)
    loss = torch.tensor(1.0 if local_finite else float("nan"), requires_grad=True)
    monkeypatch.setattr(pipeline, "training_forward", lambda batch: TrainingResult({}, loss))
    observed: list[int] = []

    def reduce(flag: torch.Tensor, op: Any) -> None:
        assert op == torch.distributed.ReduceOp.MIN and flag.dtype == torch.int32 and flag.ndim == 0
        observed.append(int(flag.item()))
        flag.zero_()

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    with pytest.raises(FloatingPointError, match="Non-finite Diffusers loss"):
        executor.training_step({}, iteration=0)
    assert observed == [int(local_finite)]
    assert loss.grad is None


@pytest.mark.parametrize("stage", ["full", "lora"])
@pytest.mark.parametrize("parity", [False, True])
def test_training_encoder_rotary_precision(stage: str, parity: bool) -> None:
    """The P0 recipe casts non-persistent Qwen buffers only for LoRA."""
    if stage == "lora":
        pytest.importorskip("peft")
    tiny = _Runtime("full").model
    tiny.text_encoder.register_buffer("inv_freq", torch.ones(4, dtype=torch.float32), persistent=False)
    tiny.vae.dtype = torch.bfloat16
    tiny.transformer.bfloat16()
    configure_training(tiny, stage, upstream_parity=parity)
    dreambooth = stage == "lora" and parity
    expected = torch.bfloat16 if dreambooth else torch.float32
    assert tiny.text_encoder.inv_freq.dtype == expected
    for parameter in tiny.transformer.parameters():
        assert parameter.dtype == (expected if parameter.requires_grad else torch.bfloat16)
    assert "inv_freq" not in tiny.text_encoder.state_dict()


@pytest.mark.parametrize("parity", [False, True])
def test_bf16_flow_precision(parity: bool) -> None:
    model = _Runtime("full").model
    model.vae.dtype = torch.bfloat16
    batch = _batch()
    batch["latents"] = batch["latents"].bfloat16()
    batch["timestep_index"] = 1
    out = forward_train(model, batch, upstream_parity=parity)
    for t in (out.z, out.sigma, out.noise, out.noisy, out.target):
        assert t.dtype == (torch.bfloat16 if parity else torch.float32)
    if not parity:
        assert out.sigma.item() == model.scheduler.sigmas[1].item()
        torch.testing.assert_close(out.target, out.noise - batch["latents"].float(), rtol=0, atol=0)


@pytest.mark.parametrize("parity", [False, True])
def test_lora_prompt_layers(parity: bool) -> None:
    pytest.importorskip("peft")
    model = _Runtime("lora").model
    batch = _batch()
    cached = batch.pop("embeddings"), batch.pop("txt_ids")
    batch["prompt"] = "a little red boat"

    def encode(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        assert kwargs["text_encoder_out_layers"] == ((10, 20, 30) if parity else (9, 18, 27))
        return cached

    model.encode_prompt = encode
    result = forward_train(model, batch, upstream_parity=parity)
    assert result.embeddings is cached[0]


@pytest.mark.parametrize("stage", ["lora", "full"])
def test_clipping_belongs_to_recipe(stage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if stage == "lora":
        pytest.importorskip("peft")
    trainer = create_klein_trainer(_Runtime(stage), max_steps=1)
    seen: list[float] = []

    def clip(parameters: Any, max_norm: float, *, error_if_nonfinite: bool) -> torch.Tensor:
        assert not error_if_nonfinite
        seen.append(max_norm)
        return torch.tensor(1.0)

    try:
        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
        trainer.run_microbatch(_batch())
        assert seen == ([1.0] if stage == "lora" else [])
    finally:
        trainer.finalize()


@pytest.mark.parametrize("stage", ["full", "lora"])
@pytest.mark.parametrize("parity", [True, False])
def test_attention_and_adamw_policy(monkeypatch: pytest.MonkeyPatch, stage: str, parity: bool) -> None:
    if stage == "lora":
        pytest.importorskip("peft")
    runtime = _Runtime(stage)
    runtime.spec.training_recipe = "klein-upstream" if parity else "klein"
    kernel = Mock(return_value=nullcontext())
    monkeypatch.setattr(klein_training, "sdpa_kernel", kernel)
    forward_train(runtime.model, _batch(), upstream_parity=parity)
    trainer = create_klein_trainer(runtime, max_steps=1)
    try:
        group = trainer.optimizer.param_groups[0]
        if stage == "full" and parity:
            kernel.assert_called_once_with(torch.nn.attention.SDPBackend.MATH)
            assert group["foreach"] is False and group["fused"] is False
        else:
            kernel.assert_not_called()
            assert group["foreach"] is None and group["fused"] is None
    finally:
        trainer.finalize()


@pytest.mark.parametrize("stage", ["full", "lora"])
@pytest.mark.parametrize("steps", [1, 2])
def test_nonfinite_gradient_skips_window_and_recovers(stage: str, steps: int) -> None:
    if stage == "lora":
        pytest.importorskip("peft")
    runtime = _Runtime(stage)
    trainer = create_klein_trainer(runtime, max_steps=2, accumulation_steps=steps)
    try:
        params = [p for p in runtime.trainable_module.parameters() if p.requires_grad]
        before = [p.detach().clone() for p in params]
        clock = copy.deepcopy(trainer.scheduler.state_dict())
        with params[0].register_hook(lambda g: torch.full_like(g, float("nan") if steps == 1 else float("inf"))):
            for _ in range(steps - 1):
                assert trainer.run_microbatch(_batch()).outcome == "accumulating"
            assert trainer.run_microbatch(_batch()).outcome == "skipped"
        assert trainer.iteration == 1 and trainer.optimizer_steps == trainer.grad_accum_iter == 0
        assert not trainer.optimizer.state and trainer.scheduler.state_dict() == clock
        assert all(p.grad is None and torch.equal(p, old) for p, old in zip(params, before, strict=True))
        for _ in range(steps - 1):
            assert trainer.run_microbatch(_batch()).outcome == "accumulating"
        assert trainer.run_microbatch(_batch()).outcome == "applied"
        assert trainer.optimizer_steps == trainer.scheduler.last_epoch == 1
    finally:
        trainer.finalize()


def test_checkpoint_collectives_and_rank_local_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate CF collectives around a real local DCP write and two distinct worker RNG streams."""
    trainer = create_klein_trainer(_Runtime("full"), max_steps=2)
    directory = tmp_path / "saved"
    rank = 0
    disagree = True
    broadcast = None

    def exchange(value: Any, src: int) -> Any:
        nonlocal broadcast
        assert src == 0
        if rank == 0:
            broadcast = value
        else:
            assert value == (None, None)
        return broadcast

    def gather(local: Any) -> list[Any]:
        if isinstance(local, tuple):
            return [local, (*local[:-1], False) if disagree else local]
        return [local, {"cursor": 29, "rng": peer_rng}]

    try:
        assert trainer.run_microbatch(_batch()).outcome == "applied"
        torch.manual_seed(22)
        peer_rng = trainer.capture_training_state()["trainer"]["rng"]
        expected_peer = torch.rand(5)
        torch.manual_seed(11)
        context = SimpleNamespace(
            get_world_size=lambda: 2,
            get_rank=lambda: rank,
            broadcast_object=exchange,
            all_gather_object=gather,
        )
        monkeypatch.setattr(dcp, "context", context)
        with pytest.raises(ValueError, match="All ranks"):
            save_training_checkpoint(trainer, directory, sample_cursor=17, model_id="test")
        assert not directory.exists()
        disagree = False
        save_training_checkpoint(trainer, directory, sample_cursor=17, model_id="test")
        assert load_training_checkpoint(trainer, directory, model_id="test") == 17
        torch.testing.assert_close(torch.rand(5), torch.rand(5, generator=torch.Generator().manual_seed(11)))
        rank = 1
        assert load_training_checkpoint(trainer, directory, model_id="test") == 29
        torch.testing.assert_close(torch.rand(5), expected_peer)
        for rank in (0, 1):
            with pytest.raises(FileExistsError, match="Refusing to overwrite"):
                save_training_checkpoint(trainer, directory, sample_cursor=17, model_id="test")
    finally:
        trainer.finalize()


@pytest.mark.parametrize("case", ["pending", "corrupt", "nonobject", "version", "adamw", "clocks"])
def test_checkpoint_rejects_invalid_manifest(tmp_path: Path, case: str) -> None:
    directory = tmp_path / "checkpoint"
    trainer = create_klein_trainer(_Runtime("full"), max_steps=2)
    try:
        assert trainer.run_microbatch(_batch()).outcome == "applied"
        save_training_checkpoint(trainer, directory, sample_cursor=1, model_id="test")
        path = directory / "diffusers.json"
        manifest = json.loads(path.read_text())
        if case == "pending":
            (directory / ".diffusers.pending").touch()
        elif case == "corrupt":
            path.write_text("{")
        elif case == "nonobject":
            path.write_text("[]")
        else:
            if case == "version":
                manifest["version"] = 3
            elif case == "adamw":
                manifest["adamw"][0].update(foreach=False, fused=False)
            else:
                manifest["iteration"] = 2
            path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="DCP trainer clocks" if case == "clocks" else None):
            load_training_checkpoint(trainer, directory, model_id="test")
    finally:
        trainer.finalize()

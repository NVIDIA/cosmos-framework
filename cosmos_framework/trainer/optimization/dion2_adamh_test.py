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

"""Check AdamH updates and parameter ownership through the mixed optimizer entry."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed.checkpoint as dcp
from hydra.core.config_store import ConfigStore
from torch import nn

from cosmos_framework.configs.base.defaults.optimizer import register_optimizers
from cosmos_framework.configs.core import instantiate
from cosmos_framework.trainer.optimization import optimizer_factory
from cosmos_framework.trainer.optimization.adamh import AdamH
from cosmos_framework.trainer.optimization.adamh_test import _reference_adamh_step_fp64
from cosmos_framework.trainer.optimization.optimizer_factory import (
    LRSchedulersContainer,
    OptimizersContainer,
    build_dion2withauxadamw_adamh_optimizer,
    build_lr_scheduler,
)

pytestmark = pytest.mark.L0


class _RoleModel(nn.Module):
    """Exercise real module/parameter selection without a language-model forward."""

    def __init__(self) -> None:
        super().__init__()
        self.net: nn.ModuleDict = nn.ModuleDict(
            {
                "embedding": nn.Embedding(2, 3),  # weight: [2,3]
                "hidden": nn.Linear(3, 3, bias=False),  # weight: [3,3]
                "experts": nn.ModuleList([nn.Linear(3, 3, bias=False) for _ in range(2)]),  # two [3,3] weights
                "router": nn.Linear(3, 2, bias=False),  # weight: [2,3]
                "lm_head": nn.Linear(3, 2, bias=False),  # weight: [2,3]
                "norm": nn.LayerNorm(3),  # weight and bias: [3]
                "frozen": nn.Linear(3, 3, bias=False),  # weight: [3,3]
                "excluded": nn.Linear(3, 3, bias=False),  # weight: [3,3]
            }
        )
        self.net["frozen"].requires_grad_(False)
        self.net_ema: nn.Linear = nn.Linear(3, 3, bias=False)  # weight: [3,3], outside the optimized subtree
        with torch.no_grad():
            for index, parameter in enumerate(self.parameters()):
                values = torch.arange(1, parameter.numel() + 1, dtype=torch.float32).reshape_as(parameter)  # [*S]
                parameter.copy_(values / 10 + index / 20)  # [*S]


@pytest.fixture(name="model")
def _cuda_model() -> _RoleModel:
    if not torch.cuda.is_available():
        pytest.skip("Mixed optimizer integration tests require CUDA")
    pytest.importorskip("transformer_engine")
    return _RoleModel().cuda()  # parameter shapes preserved on CUDA


def _build(
    model: _RoleModel,
    *,
    adamh_patterns: tuple[str, ...] = (r"^lm_head\.weight$", r"^router\.weight$"),
    adamh_kwargs: dict[str, Any] | None = None,
    use_distributed: bool = False,
) -> OptimizersContainer:
    options: dict[str, Any] = {"betas": (0.9, 0.95), "eps": 1e-8, "hyperball_eps": 1e-8}
    options.update(adamh_kwargs or {})
    return build_dion2withauxadamw_adamh_optimizer(
        model,
        adamh_patterns=adamh_patterns,
        adamh_kwargs=options,
        lr=0.01,
        lr_multipliers={"lm_head": 2.0, "router": 0.5, "embedding": 0.25},
        weight_decay=0.1,
        disable_weight_decay_for_1d_params=True,
        keys_to_select=["embedding", "hidden", "experts", "router", "lm_head", "norm", "frozen"],
        fused=True,
        fraction=1.0,
        dion2_hyperball=True,
        dion2_hyperball_exact_lr_conversion=False,
        ns_steps=3,
        use_distributed=use_distributed,
    )


@pytest.mark.CPU
@pytest.mark.parametrize(
    ("overrides", "expected_betas", "expected_eps", "expected_hyperball_eps"),
    [
        ({}, (0.9, 0.95), 1e-6, 1e-8),
        ({"betas": (0.7, 0.8)}, (0.7, 0.8), 1e-6, 1e-8),
        ({"eps": 2e-6, "hyperball_eps": 3e-5}, (0.9, 0.95), 2e-6, 3e-5),
    ],
    ids=["inherit", "override_betas", "override_eps_and_hyperball_eps"],
)
def test_mixed_entry_adamh_inherits_only_shared_adam_options(
    overrides: dict[str, Any], expected_betas: tuple[float, float], expected_eps: float, expected_hyperball_eps: float
) -> None:
    """An outer Adam option applies to the head unless the recipe overrides that field."""
    # Dion2 needs CUDA at construction. Inspect the real AdamH groups on CPU.
    with patch.object(optimizer_factory, "_build_optimizer_internal") as build_dion2:
        build_dion2.return_value.param_groups = []
        container = build_dion2withauxadamw_adamh_optimizer(
            _RoleModel(),
            adamh_patterns=[r"^lm_head\.weight$"],
            adamh_kwargs=overrides,
            lr=0.01,
            fused=True,
            adam_betas=[0.9, 0.95],
            eps=1e-6,
            hyperball_eps=1e-4,
        )
    adamh = next(optimizer for optimizer in container if isinstance(optimizer, AdamH))
    (group,) = adamh.param_groups
    assert tuple(group["betas"]) == expected_betas
    assert group["eps"] == expected_eps
    assert group["hyperball_eps"] == expected_hyperball_eps


@pytest.mark.GPU
@torch.no_grad()
def test_mixed_entry_updates_adamh_and_preserves_parameter_assignment(model: _RoleModel) -> None:
    """Catch lost/duplicated parameters, accidental freezing, and wrong AdamH group settings."""
    from cosmos_framework.trainer.optimization.dion2_with_aux_adamw import Dion2WithAuxAdamW

    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}  # each [*S]
    initial_requires_grad = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    parameters = dict(model.net.named_parameters())
    expected_names = {
        "embedding.weight",
        "hidden.weight",
        "experts.0.weight",
        "experts.1.weight",
        "router.weight",
        "lm_head.weight",
        "norm.weight",
        "norm.bias",
    }
    expected_lrs = {name: 0.01 for name in expected_names}
    expected_lrs.update({"lm_head.weight": 0.02, "router.weight": 0.005, "embedding.weight": 0.0025})
    adamh_names = ("lm_head.weight", "router.weight")

    container = _build(model)
    owners: dict[int, torch.optim.Optimizer] = {}
    settings: dict[int, tuple[float, float]] = {}
    for optimizer in container:
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                assert id(parameter) not in owners, "A parameter is owned more than once"
                owners[id(parameter)] = optimizer
                settings[id(parameter)] = (float(group["lr"]), float(group["weight_decay"]))
    assert set(owners) == {id(parameters[name]) for name in expected_names}, (
        "Missing or unexpected optimizer parameters"
    )
    for name, parameter in model.named_parameters():
        expected_trainable = initial_requires_grad[name] and name != "net.excluded.weight"
        assert parameter.requires_grad == expected_trainable, f"Unexpected freeze change: {name}"
    for name in expected_names:
        owner = owners[id(parameters[name])]
        assert isinstance(owner, AdamH if name in adamh_names else Dion2WithAuxAdamW), name
        expected_decay = 0.0 if name in adamh_names or name.startswith("norm.") else 0.1
        lr, decay = settings[id(parameters[name])]
        assert lr == pytest.approx(expected_lrs[name], rel=1e-6, abs=0), name
        assert decay == expected_decay, name

    reference: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for name in adamh_names:
        weight = initial[f"net.{name}"].cpu().double()  # [2,3], captured before optimizer construction
        reference[name] = (weight, torch.zeros_like(weight), torch.zeros_like(weight))  # three [2,3] tensors
    gradients = torch.tensor(
        [
            [[0.2, -0.1, 0.4], [-0.3, 0.5, 0.1]],
            [[-0.4, 0.3, 0.2], [0.1, -0.2, 0.6]],
            [[0.15, 0.45, -0.25], [-0.5, 0.2, -0.35]],
        ],
        device="cuda",
        dtype=torch.float32,
    )  # [3,2,3]
    for step, gradient in enumerate(gradients, start=1):  # gradient: [2,3]
        for index, (name, parameter) in enumerate(parameters.items()):
            if name in expected_names:
                parameter.grad = torch.full_like(parameter, 0.01 * (index + step))  # [*S]
        parameters["lm_head.weight"].grad = gradient.clone()  # [2,3]
        parameters["router.weight"].grad = gradient.roll(1, dims=-1) * 1e-8  # [2,3]
        for name in adamh_names:
            current_gradient = parameters[name].grad  # [2,3]
            assert current_gradient is not None
            reference[name] = _reference_adamh_step_fp64(
                *reference[name],
                current_gradient.cpu().double(),  # [2,3]
                step,
                lr=expected_lrs[name],
                betas=(0.9, 0.95),
                eps=1e-8,
                hyperball_eps=1e-8,
            )  # three [2,3] tensors

        container.step()

        # Only AdamH mathematics is checked here; Dion2/AdamW keep their own tests.
        for name in adamh_names:
            parameter = parameters[name]  # [2,3]
            state = owners[id(parameter)].state[parameter]
            observed_step = state["step"]
            if isinstance(observed_step, torch.Tensor):
                observed_step = observed_step.item()
            assert observed_step == step, name
            expected_weight, expected_avg, expected_avg_sq = reference[name]  # each [2,3]
            comparisons = (
                ("weight", parameter, expected_weight, 1e-6),
                ("exp_avg", state["exp_avg"], expected_avg, 0.0),
                ("exp_avg_sq", state["exp_avg_sq"], expected_avg_sq, 0.0),
            )
            for label, actual, expected, atol in comparisons:  # each [2,3]
                context = f"update={step}, {name}, {label}"
                assert actual.dtype == torch.float32, context
                actual64 = actual.detach().cpu().double()  # [2,3]
                difference = actual64 - expected  # [2,3]
                max_abs = difference.abs().max().item()
                relative_l2 = (difference.norm() / expected.norm()).item()
                print(f"{context}: max_abs={max_abs:.9e}, relative_l2={relative_l2:.9e}")
                torch.testing.assert_close(actual64, expected, atol=atol, rtol=1e-5, msg=context)
        for name, parameter in model.named_parameters():
            if id(parameter) not in owners:
                torch.testing.assert_close(parameter, initial[name], atol=0, rtol=0, msg=name)
        container.zero_grad()


@pytest.mark.GPU
def test_mixed_entry_assigns_tied_parameter_once_when_aliases_agree(model: _RoleModel) -> None:
    """Accept explicit shared-weight ownership without duplicating the parameter."""
    shared_weight = model.net["embedding"].weight  # [2,3]
    model.net["lm_head"].weight = shared_weight  # [2,3], one Parameter with two matching aliases
    container = _build(
        model,
        adamh_patterns=(r"^embedding\.weight$", r"^lm_head\.weight$", r"^router\.weight$"),
    )
    owners = [
        optimizer
        for optimizer in container
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter is shared_weight
    ]
    assert len(owners) == 1, "A shared parameter must be assigned exactly once"
    assert isinstance(owners[0], AdamH)


@pytest.mark.CPU
@pytest.mark.parametrize(
    ("conflict", "expected_error"),
    [
        ("tied_head_embedding", "conflicting AdamH and Dion2/AdamW roles"),
        ("excluded_role", "did not match selected parameters"),
        ("adamh_weight_decay", "AdamH only supports weight_decay=0"),
    ],
)
def test_mixed_entry_rejects_ambiguous_or_unsupported_adamh_recipe(conflict: str, expected_error: str) -> None:
    """Reject shared-weight role conflicts and ignored recipe requests before updating weights."""
    model = _RoleModel()
    patterns = (r"^lm_head\.weight$", r"^router\.weight$")
    options: dict[str, Any] = {}
    if conflict == "tied_head_embedding":
        model.net["lm_head"].weight = model.net["embedding"].weight  # [2,3], one Parameter with two roles
    elif conflict == "excluded_role":
        patterns += (r"^excluded\.weight$",)
    else:
        options["weight_decay"] = 0.1
    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}  # each [*S]
    with pytest.raises(ValueError, match=expected_error):
        _build(model, adamh_patterns=patterns, adamh_kwargs=options)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, initial[name], atol=0, rtol=0, msg=name)


def _adamh_training_state(model: _RoleModel, container: OptimizersContainer) -> dict[str, dict[str, Any]]:
    """Snapshot AdamH by parameter name without creating its lazy state."""
    parameters = dict(model.net.named_parameters())
    snapshot: dict[str, dict[str, Any]] = {}
    for name in ("lm_head.weight", "router.weight"):
        parameter = parameters[name]  # [2,3]
        owners = [
            (optimizer, group)
            for optimizer in container
            for group in optimizer.param_groups
            for candidate in group["params"]
            if candidate is parameter
        ]
        assert len(owners) == 1, f"{name}: missing or duplicate optimizer ownership"
        optimizer, group = owners[0]
        assert isinstance(optimizer, AdamH), name
        assert parameter.grad is None, f"{name}: checkpoint operations must leave cleared gradients unchanged"
        state = optimizer.state.get(parameter, {})
        step = state.get("step", 0)
        snapshot[name] = {
            "weight": parameter.detach().clone(),  # [2,3]
            "step": step.item() if isinstance(step, torch.Tensor) else step,
            "lr": float(group["lr"]),
            "weight_decay": float(group["weight_decay"]),
        }
        for key in ("exp_avg", "exp_avg_sq"):
            value = state.get(key)  # [2,3] or None
            # Checkpoint preparation may allocate zero state, but must not perform an update.
            snapshot[name][key] = torch.zeros_like(parameter) if value is None else value.clone()  # [2,3]
    return snapshot


@pytest.mark.GPU
@pytest.mark.parametrize("updates_before_save", [0, 2], ids=["cold_checkpoint", "trained_checkpoint"])
@torch.no_grad()
def test_mixed_entry_dcp_resume_preserves_adamh_trajectory(
    model: _RoleModel, tmp_path: Path, updates_before_save: int
) -> None:
    """Catch checkpoint-induced updates, misassigned AdamH history, and lost LR progress."""
    container = _build(model)
    schedule_kwargs = {
        "warm_up_steps": [0],
        "f_start": [1.0],
        "f_max": [1.0],
        "f_min": [0.2],
        "cycle_lengths": [8],
    }
    scheduler = build_lr_scheduler(container, "lambdalinear", **schedule_kwargs)
    gradient = torch.tensor([[0.2, -0.1, 0.4], [-0.3, 0.5, 0.1]], device="cuda", dtype=torch.float32)  # [2,3]

    def update(
        current_model: _RoleModel, optimizers: OptimizersContainer, lrs: LRSchedulersContainer, step: int
    ) -> None:
        for parameter in current_model.net.parameters():
            if parameter.requires_grad:
                parameter.grad = torch.full_like(parameter, 0.01 * (step + 1))  # [*S]
        parameters = dict(current_model.net.named_parameters())
        parameters["lm_head.weight"].grad = gradient.roll(step, dims=-1)  # [2,3]
        parameters["router.weight"].grad = None if step == 1 else gradient.flip(0) * (step + 1)  # [2,3] or None
        optimizers.step()
        lrs.step()
        optimizers.zero_grad()

    for step in range(updates_before_save):
        update(model, container, scheduler, step)
    before_save = _adamh_training_state(model, container)
    assert before_save["lm_head.weight"]["step"] == updates_before_save
    assert before_save["router.weight"]["step"] == (1 if updates_before_save else 0)
    saved_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}  # each [*S]
    checkpoint = {"optim": container.state_dict(), "scheduler": scheduler.state_dict()}
    torch.testing.assert_close(_adamh_training_state(model, container), before_save, rtol=0, atol=0)
    checkpoint_path = tmp_path / "mixed_optimizer"
    dcp.save(checkpoint, checkpoint_id=checkpoint_path, no_dist=True)

    restored_model = _RoleModel().cuda()  # parameter shapes preserved on CUDA
    restored_model.load_state_dict(saved_weights)
    restored_container = _build(restored_model)
    restored_scheduler = build_lr_scheduler(restored_container, "lambdalinear", **schedule_kwargs)
    before_template = _adamh_training_state(restored_model, restored_container)
    template = {"optim": restored_container.state_dict(), "scheduler": restored_scheduler.state_dict()}
    # Check before loading can overwrite and conceal an initialization step.
    torch.testing.assert_close(
        _adamh_training_state(restored_model, restored_container), before_template, rtol=0, atol=0
    )
    dcp.load(template, checkpoint_id=checkpoint_path, no_dist=True)
    restored_container.load_state_dict(template["optim"])
    restored_scheduler.load_state_dict(template["scheduler"])
    torch.testing.assert_close(_adamh_training_state(restored_model, restored_container), before_save, rtol=0, atol=0)

    def check_scheduler_progress(expected_updates: int) -> None:
        for current_scheduler in (scheduler, restored_scheduler):
            assert all(inner.last_epoch == expected_updates for inner in current_scheduler)
        torch.testing.assert_close(
            [float(lr) for lr in restored_scheduler.get_last_lr()],
            [float(lr) for lr in scheduler.get_last_lr()],
            rtol=0,
            atol=0,
        )

    check_scheduler_progress(updates_before_save)
    for step in range(updates_before_save, updates_before_save + 2):
        update(model, container, scheduler, step)
        update(restored_model, restored_container, restored_scheduler, step)
        torch.testing.assert_close(
            _adamh_training_state(restored_model, restored_container),
            _adamh_training_state(model, container),
            rtol=0,
            atol=0,
        )
        check_scheduler_progress(step + 1)





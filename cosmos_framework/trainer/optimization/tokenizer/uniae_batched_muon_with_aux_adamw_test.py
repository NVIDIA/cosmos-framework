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

"""Correctness tests for tokenizer shape-batched Muon."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter

pytest.importorskip("transformer_engine", reason="Transformer Engine is required for Muon tests")

from cosmos_framework.checkpoint.uniae.checkpoint_optimizer import _OptimizerDcpLoadProxy
from cosmos_framework.trainer.optimization.muon_with_aux_adamw import MuonWithAuxAdamW
from cosmos_framework.trainer.optimization.tokenizer import (
    uniae_batched_muon_with_aux_adamw as batched_muon_module,
)
from cosmos_framework.trainer.optimization.tokenizer.uniae_batched_muon_with_aux_adamw import (
    BatchedMuonWithAuxAdamW,
)

pytestmark = [
    pytest.mark.L1,
    pytest.mark.GPU,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for batched Muon tests"),
]


class _RepeatedLinearModel(nn.Module):
    """Small model with repeated, singleton, and incomplete-batch shapes."""

    def __init__(self) -> None:
        super().__init__()
        self.repeated = nn.ModuleList([nn.Linear(64, 96, bias=False) for _ in range(9)])
        self.tail = nn.ModuleList([nn.Linear(32, 48, bias=False) for _ in range(3)])
        self.singleton = nn.Linear(16, 24, bias=True)


def _assert_nested_exact(actual: Any, expected: Any, *, path: str = "root") -> None:
    """Compare optimizer-state leaves exactly."""
    if torch.is_tensor(expected):
        assert torch.is_tensor(actual), f"{path}: expected a tensor"
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        assert actual.dtype == expected.dtype, f"{path}: dtype differs"
        assert actual.device == expected.device, f"{path}: device differs"
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected a dictionary"
        assert set(actual) == set(expected), f"{path}: keys differ"
        for key in expected:
            _assert_nested_exact(actual[key], expected[key], path=f"{path}[{key!r}]")
        return
    if isinstance(expected, (list, tuple)):
        assert isinstance(actual, type(expected)), f"{path}: sequence type differs"
        assert len(actual) == len(expected), f"{path}: sequence length differs"
        for index, (actual_value, expected_value) in enumerate(zip(actual, expected, strict=True)):
            _assert_nested_exact(actual_value, expected_value, path=f"{path}[{index}]")
        return
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _build_optimizer(
    optimizer_type: type[MuonWithAuxAdamW],
    model: nn.Module,
) -> MuonWithAuxAdamW:
    """Build and categorize a test Muon optimizer."""
    kwargs: dict[str, object] = {}
    if optimizer_type is BatchedMuonWithAuxAdamW:
        kwargs["max_dense_muon_ns_matrices"] = 4
    optimizer = optimizer_type(
        model.parameters(),
        lr=1.0e-4,
        muon_momentum=0.95,
        muon_lr_scale=0.2,
        ns_steps=5,
        nesterov=True,
        weight_decay=0.01,
        use_distributed=False,
        capturable=False,
        **kwargs,
    )
    optimizer.categorize_params(model)
    return optimizer


def test_shape_batched_update_preserves_muon_algorithm_and_state() -> None:
    """Batched BF16 NS should closely track Muon and keep exact FP32 momentum.

    The model is FP32 because that is what training holds: the parameter is its own master
    copy. Only the batched Newton--Schulz input is BF16, which is what the loose parameter
    tolerance below covers.
    """
    torch.manual_seed(7)
    reference_model = _RepeatedLinearModel().to(device="cuda", dtype=torch.float32)
    batched_model = copy.deepcopy(reference_model)
    reference_optimizer = _build_optimizer(MuonWithAuxAdamW, reference_model)
    batched_optimizer = _build_optimizer(BatchedMuonWithAuxAdamW, batched_model)

    reference_parameters = list(reference_model.parameters())
    batched_parameters = list(batched_model.parameters())
    for step in range(3):
        generator = torch.Generator(device="cuda").manual_seed(100 + step)
        for index, (reference_parameter, batched_parameter) in enumerate(
            zip(reference_parameters, batched_parameters, strict=True)
        ):
            if index == 8:
                reference_parameter.grad = None
                batched_parameter.grad = None
                continue
            gradient = torch.randn(  # [M,N]
                reference_parameter.shape,
                device="cuda",
                dtype=torch.float32,
                generator=generator,
            )
            reference_parameter.grad = gradient.clone()  # [M,N]
            batched_parameter.grad = gradient.clone()  # [M,N]
        reference_optimizer.step()
        batched_optimizer.step()

    for index, (reference_parameter, batched_parameter) in enumerate(
        zip(reference_parameters, batched_parameters, strict=True)
    ):
        if index == 8:
            assert reference_optimizer.state[reference_parameter] == {}
            assert batched_optimizer.state[batched_parameter] == {}
            continue
        if reference_parameter is reference_model.singleton.bias:
            torch.testing.assert_close(batched_parameter, reference_parameter, rtol=0.0, atol=0.0)
            _assert_nested_exact(
                batched_optimizer.state[batched_parameter],
                reference_optimizer.state[reference_parameter],
            )
            continue
        torch.testing.assert_close(
            batched_optimizer.state[batched_parameter]["momentum_buffer"],
            reference_optimizer.state[reference_parameter]["momentum_buffer"],
            rtol=0.0,
            atol=0.0,
        )
        if reference_parameter is reference_model.singleton.weight:
            torch.testing.assert_close(batched_parameter, reference_parameter, rtol=0.0, atol=0.0)
            continue
        torch.testing.assert_close(batched_parameter, reference_parameter, rtol=2.0e-3, atol=1.3e-4)
        batched_flat = batched_parameter.float().flatten()  # [M*N]
        reference_flat = reference_parameter.float().flatten()  # [M*N]
        cosine = torch.nn.functional.cosine_similarity(  # []
            batched_flat,
            reference_flat,
            dim=0,
        )
        assert cosine.item() > 0.99999


def test_direct_resume_rebinds_parameter_groups() -> None:
    """Direct resume must restore moments, LR, weight decay, and group bindings."""
    reference_model = _RepeatedLinearModel().to(device="cuda", dtype=torch.float32)
    reference_optimizer = _build_optimizer(BatchedMuonWithAuxAdamW, reference_model)
    for index, parameter in enumerate(reference_optimizer.muon_params):
        reference_optimizer.state[parameter]["momentum_buffer"] = torch.full(  # [M,N]
            parameter.shape,
            index * 0.01,
            device="cuda",
            dtype=torch.float32,
        )
    reference_bias = reference_model.singleton.bias
    assert reference_bias is not None
    reference_optimizer.state[reference_bias]["exp_avg"] = torch.full(  # [24]
        reference_bias.shape, 0.377, device="cuda", dtype=torch.float32
    )
    reference_optimizer.state[reference_bias]["exp_avg_sq"] = torch.full(  # [24]
        reference_bias.shape, 0.623, device="cuda", dtype=torch.float32
    )
    reference_optimizer.param_groups[0]["step"] = 7
    checkpoint_state = copy.deepcopy(reference_optimizer.state_dict())
    checkpoint_state["param_groups"][0]["lr"] = 2.0e-4
    checkpoint_state["param_groups"][0]["weight_decay"] = 0.02

    resumed_model = _RepeatedLinearModel().to(device="cuda", dtype=torch.float32)
    resumed_optimizer = _build_optimizer(BatchedMuonWithAuxAdamW, resumed_model)
    resumed_optimizer.load_state_dict(checkpoint_state)

    _assert_nested_exact(resumed_optimizer.state_dict(), checkpoint_state)
    parameter = resumed_optimizer.muon_params[0]
    assert resumed_optimizer._param_group_map[id(parameter)] is resumed_optimizer.param_groups[0]
    assert resumed_optimizer._base_lr_for(parameter) == pytest.approx(2.0e-4)
    assert resumed_optimizer._wd_for(parameter) == pytest.approx(0.02)


def test_alternating_active_sets_keep_compiled_batch_capacity_stable() -> None:
    """Task-dependent gradients must not create list-length recompilation churn."""
    model = _RepeatedLinearModel().to(device="cuda", dtype=torch.float32)
    optimizer = _build_optimizer(BatchedMuonWithAuxAdamW, model)
    parameters = list(model.parameters())

    for active_count in range(9):
        for index, parameter in enumerate(parameters):
            parameter.grad = (  # [M,N] or None
                torch.full_like(parameter, 0.01 * (active_count + 1)) if index < active_count else None
            )
        optimizer.step()

    assert len(optimizer.state) == 8


@pytest.mark.parametrize("invalid_value", [False, True, -1, 0, 1, 2.5, "8"])
def test_batch_limit_rejects_invalid_values(invalid_value: object) -> None:
    """The batch bound must not silently accept booleans or non-integers."""
    with pytest.raises(ValueError, match="non-boolean integer of at least 2"):
        BatchedMuonWithAuxAdamW([], max_dense_muon_ns_matrices=invalid_value)  # type: ignore[arg-type]


def test_dense_batching_does_not_require_legacy_master_weights_attribute() -> None:
    """The batched path must remain usable after shared Muon removes master weights."""
    parameter = nn.Parameter(torch.ones(8, 8, device="cuda", dtype=torch.float32))  # [M,N]
    optimizer = BatchedMuonWithAuxAdamW([parameter], use_distributed=False, capturable=False)
    optimizer.muon_params = [parameter]
    parameter.grad = torch.ones_like(parameter)  # [M,N]
    if hasattr(optimizer, "master_weights"):
        delattr(optimizer, "master_weights")

    assert optimizer._can_batch_dense_muon()


def test_dense_update_is_applied_in_reduced_parameter_precision() -> None:
    """A float32 orthogonalized update is cast to a bfloat16 parameter's dtype before LR scaling (tracked change)."""
    parameter = nn.Parameter(torch.ones(8, 8, device="cuda", dtype=torch.bfloat16))  # [M,N]
    optimizer = BatchedMuonWithAuxAdamW([parameter], use_distributed=False, capturable=False)
    update = torch.linspace(-1.0, 1.0, 64, device="cuda", dtype=torch.float32).reshape(8, 8)  # [M,N]
    base_lr = optimizer._base_lr_for(parameter)
    adjusted_lr = optimizer._get_adjusted_lr(parameter.shape, base_lr)
    expected = parameter.detach().clone()  # [M,N]
    expected.mul_(1 - base_lr * optimizer._wd_for(parameter))  # [M,N]
    expected.add_(update.to(torch.bfloat16) * (-adjusted_lr))  # [M,N]

    with torch.no_grad():
        optimizer._apply_dense_update(parameter, update)

    assert parameter.dtype == torch.bfloat16
    torch.testing.assert_close(parameter.detach(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("fallback_mode", ["capturable", "dtensor"])
def test_unsupported_dense_modes_fall_back_to_shared_muon(
    monkeypatch: pytest.MonkeyPatch,
    fallback_mode: str,
) -> None:
    """Unsupported update modes must use the complete shared Muon path."""
    parameter = nn.Parameter(torch.ones(8, 8, device="cuda", dtype=torch.float32))  # [M,N]
    optimizer = BatchedMuonWithAuxAdamW(
        [parameter],
        use_distributed=False,
        capturable=fallback_mode == "capturable",
    )
    optimizer.muon_params = [parameter]
    parameter.grad = torch.ones_like(parameter)  # [M,N]
    if fallback_mode == "dtensor":
        monkeypatch.setattr(batched_muon_module, "DTensor", nn.Parameter)
    calls: list[bool] = []

    def record_shared_fallback(_optimizer: MuonWithAuxAdamW) -> None:
        calls.append(True)

    monkeypatch.setattr(MuonWithAuxAdamW, "_step_muon", record_shared_fallback)

    optimizer._step_muon()

    assert calls == [True]


def test_dcp_proxy_resume_materializes_batched_muon_state_exactly(tmp_path: Path) -> None:
    """Batched Muon must round-trip the shared Muon DCP schema exactly."""
    reference_model = _RepeatedLinearModel().to(device="cuda", dtype=torch.float32)
    reference_optimizer = _build_optimizer(BatchedMuonWithAuxAdamW, reference_model)
    for index, parameter in enumerate(reference_optimizer.muon_params):
        reference_optimizer.state[parameter]["momentum_buffer"] = torch.full(  # [M,N]
            parameter.shape,
            0.125 + index * 0.001,
            device="cuda",
            dtype=torch.float32,
        )
    reference_optimizer.param_groups[0]["lr"] = 1.25e-4
    checkpoint_state = copy.deepcopy(reference_optimizer.state_dict())
    checkpoint_path = tmp_path / "batched_muon"
    dcp.save(checkpoint_state, storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)

    resumed_model = _RepeatedLinearModel().to(device="cuda", dtype=torch.float32)
    resumed_optimizer = _build_optimizer(BatchedMuonWithAuxAdamW, resumed_model)
    reader = FileSystemReader(checkpoint_path)
    proxy = _OptimizerDcpLoadProxy(resumed_optimizer, reader.read_metadata)
    load_template = proxy.state_dict()
    dcp.load(load_template, storage_reader=reader, no_dist=True)
    proxy.load_state_dict(load_template)

    _assert_nested_exact(resumed_optimizer.state_dict(), checkpoint_state)
    resumed_parameter = resumed_optimizer.muon_params[0]
    assert resumed_optimizer._param_group_map[id(resumed_parameter)] is resumed_optimizer.param_groups[0]

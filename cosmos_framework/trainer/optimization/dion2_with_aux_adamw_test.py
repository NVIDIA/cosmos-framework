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

"""Single-GPU behavioral tests for :class:`Dion2WithAuxAdamW`."""

import copy
import math
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)

pytest.importorskip("transformer_engine")

from cosmos_framework.trainer.optimization import aux_optimizer_utils as aux_optimizer_utils_module
from cosmos_framework.trainer.optimization import dion2_with_aux_adamw as dion2_module
from cosmos_framework.trainer.optimization.dion2_with_aux_adamw import (
    Dion2WithAuxAdamW,
    LogicalRowSplit,
)

pytestmark = [pytest.mark.L0, pytest.mark.GPU]

# The production Newton-Schulz helper is torch-compiled, while the independent
# oracle below deliberately remains eager. Both operate in BF16, but Inductor
# fusion changes intermediate rounding by a few ULPs before the LR-scaled update.
COMPILED_BF16_NS_ATOL = 5e-4
# Inductor can likewise fuse the weight-decay and the update, so the compiled apply can
# differ from the eager reference by one rounding step near zero.
COMPILED_APPLY_ATOL = 2**-13


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("DION2 requires CUDA and Transformer Engine")


def _independent_ns(grad: torch.Tensor, steps: int) -> torch.Tensor:  # grad: [M,N], returns [M,N]
    """Newton-Schulz reference kept independent from the production helper."""
    x = grad.to(torch.bfloat16)  # [M,N]
    transposed = grad.shape[0] > grad.shape[1]
    if transposed:
        x = x.T  # [N,M]
    x = x / (x.norm() + 1e-7)  # [min(M,N),max(M,N)]
    for _ in range(steps):
        a_mat = x @ x.T  # [min(M,N),min(M,N)]
        b_mat = -4.7750 * a_mat + 2.0315 * (a_mat @ a_mat)  # [min(M,N),min(M,N)]
        x = 3.4445 * x + b_mat @ x  # [min(M,N),max(M,N)]
    return x.T if transposed else x  # [M,N]


def _dense_optimizer(
    params: list[nn.Parameter],
    *,
    lr: float = 1e-2,
    momentum: float = 0.9,
    lr_scale: float = 0.2,
    ns_steps: int = 3,
    nesterov: bool = True,
    fraction: float = 1.0,
    ef_decay: float = 0.95,
    weight_decay: float = 0.1,
    max_megabatch_width: int = 25,
    split_expert_gate_up: bool = False,
    param_names: list[str] | None = None,
    dion2_hyperball: bool = False,
    dion2_hyperball_exact_lr_conversion: bool = False,
    dion2_hyperball_skip_patterns: tuple[str, ...] = (),
    qkv_layout: LogicalRowSplit | None = None,
) -> Dion2WithAuxAdamW:
    optimizer = Dion2WithAuxAdamW(
        params,
        lr=lr,
        muon_momentum=momentum,
        muon_lr_scale=lr_scale,
        ns_steps=ns_steps,
        nesterov=nesterov,
        fraction=fraction,
        ef_decay=ef_decay,
        weight_decay=weight_decay,
        use_distributed=False,
        max_dion2_megabatch_width=max_megabatch_width,
        split_expert_gate_up=split_expert_gate_up,
        dion2_hyperball=dion2_hyperball,
        dion2_hyperball_exact_lr_conversion=dion2_hyperball_exact_lr_conversion,
        dion2_hyperball_skip_patterns=dion2_hyperball_skip_patterns,
    )
    optimizer.dion2_params = list(params)
    names = param_names or [f"weight_{idx}" for idx in range(len(params))]
    optimizer.param_to_name = {param: name for param, name in zip(params, names)}
    optimizer._freeze_shared_expert_gate_up_params()
    if qkv_layout is not None:
        optimizer._dense_row_splits.update({id(param): qkv_layout for param in params})
    optimizer._freeze_hyperball_params()
    optimizer._param_group_map = {id(param): group for group in optimizer.param_groups for param in group["params"]}
    optimizer._create_dion2_batches()
    return optimizer


def test_invalid_configuration_is_rejected() -> None:
    param = nn.Parameter(torch.zeros(2, 2))  # [M,N]
    invalid_widths: list[tuple[object, type[Exception]]] = [
        (True, TypeError),
        (0, ValueError),
        (-1, ValueError),
        (1.0, TypeError),
        ("2", TypeError),
    ]
    for width, error_type in invalid_widths:
        with pytest.raises(error_type, match="max_dion2_megabatch_width"):
            Dion2WithAuxAdamW([param], max_dion2_megabatch_width=width)  # type: ignore[arg-type]
    for fraction in (0.0, 1.5):
        with pytest.raises(ValueError, match="fraction"):
            Dion2WithAuxAdamW([param], fraction=fraction)
    with pytest.raises(TypeError, match="dion2_megabatch_width has been removed"):
        Dion2WithAuxAdamW([param], dion2_megabatch_width=4)
    for value in (0, 1, None, "true"):
        with pytest.raises(TypeError, match="dion2_allgather_redistribute"):
            Dion2WithAuxAdamW([param], dion2_allgather_redistribute=value)  # type: ignore[arg-type]
    for group_size, error_type in invalid_widths:
        with pytest.raises(error_type, match="dion2_allgather_intra_group_size"):
            Dion2WithAuxAdamW([param], dion2_allgather_intra_group_size=group_size)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="capturable=True"):
        Dion2WithAuxAdamW([param], capturable=False)
    # Master weights are rejected rather than ignored: the parameters are FP32, so a
    # master would be a bit-identical duplicate, and a caller asking for one is asking
    # for precision that is already there.
    with pytest.raises(ValueError, match="no longer maintains FP32 master weights"):
        Dion2WithAuxAdamW([param], master_weights=True)


def test_hyperball_configuration_is_validated() -> None:
    param = nn.Parameter(torch.zeros(2, 2))
    with pytest.raises(ValueError, match="fraction=1.0"):
        Dion2WithAuxAdamW([param], dion2_hyperball=True, fraction=0.5)
    for value in (0, 1, None, "true"):
        with pytest.raises(TypeError, match="dion2_hyperball"):
            Dion2WithAuxAdamW([param], dion2_hyperball=value)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="dion2_hyperball_exact_lr_conversion"):
            Dion2WithAuxAdamW([param], dion2_hyperball_exact_lr_conversion=value)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires dion2_hyperball=True"):
        Dion2WithAuxAdamW([param], dion2_hyperball_exact_lr_conversion=True)
    with pytest.raises(ValueError, match="requires dion2_hyperball=True"):
        Dion2WithAuxAdamW([param], dion2_hyperball_skip_patterns=(r"down_proj",))
    for value, error_type in ((0.0, ValueError), (-1.0, ValueError), (float("inf"), ValueError), (True, TypeError)):
        with pytest.raises(error_type, match="hyperball_eps"):
            Dion2WithAuxAdamW([param], hyperball_eps=value)


def test_non_fp32_parameters_are_rejected() -> None:
    """The FP32-parameter invariant replaces master weights, so it is enforced up front."""
    _require_cuda()
    for dtype in (torch.bfloat16, torch.float16):
        with pytest.raises(ValueError, match="requires FP32 parameters"):
            Dion2WithAuxAdamW([nn.Parameter(torch.zeros(2, 2, dtype=dtype))])
    # Also on a group added after construction.
    optimizer = Dion2WithAuxAdamW([nn.Parameter(torch.zeros(2, 2))])
    with pytest.raises(ValueError, match="requires FP32 parameters"):
        optimizer.add_param_group({"params": [nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))]})


def test_megabatch_scheduler_groups_by_shape_and_capped_width() -> None:
    # The batch key is (global shape, dtype), but every parameter is FP32 (see
    # test_non_fp32_parameters_are_rejected), so shape alone separates the groups.
    _require_cuda()
    group_a = [nn.Parameter(torch.full((4, 8), float(idx), device="cuda")) for idx in range(11)]  # [M,N] each
    group_b = [nn.Parameter(torch.full((8, 4), float(idx), device="cuda")) for idx in range(5)]  # [M,N] each
    group_c = [nn.Parameter(torch.full((2, 16), float(idx), device="cuda")) for idx in range(2)]  # [M,N] each
    params = group_a + group_b + group_c
    optimizer = _dense_optimizer(params, max_megabatch_width=2)
    optimizer._world_size = 4
    optimizer._create_dion2_batches()

    assert [len(batch) for batch in optimizer._dion2_batches] == [8, 3, 5, 2]
    assert [optimizer._effective_dion2_batch_width(len(batch)) for batch in optimizer._dion2_batches] == [
        2,
        1,
        2,
        1,
    ]
    assert [param for batch in optimizer._dion2_batches for param in batch] == params
    assert all(len({(tuple(param.shape), param.dtype) for param in batch}) == 1 for batch in optimizer._dion2_batches)


def test_megabatch_width_uses_smallest_tail_and_default_cap() -> None:
    _require_cuda()
    param = nn.Parameter(torch.zeros(4, 8, device="cuda"))  # [M,N]
    optimizer = _dense_optimizer([param], max_megabatch_width=2)
    optimizer._world_size = 4

    assert optimizer._effective_dion2_batch_width(1) == 1
    assert optimizer._effective_dion2_batch_width(4) == 1
    assert optimizer._effective_dion2_batch_width(5) == 2
    assert optimizer._effective_dion2_batch_width(8) == 2
    with pytest.raises(ValueError, match="batch size"):
        optimizer._effective_dion2_batch_width(0)
    with pytest.raises(ValueError, match="batch size"):
        optimizer._effective_dion2_batch_width(9)
    width_four_optimizer = _dense_optimizer([param], max_megabatch_width=4)
    width_four_optimizer._world_size = 4
    assert width_four_optimizer._dion2_group_megabatch_width(13) == 4
    assert width_four_optimizer._effective_dion2_batch_width(13) == 4
    default_optimizer = _dense_optimizer([param])
    default_optimizer._world_size = 4
    assert default_optimizer.max_dion2_megabatch_width == 25
    assert default_optimizer._dion2_group_megabatch_width(101) == 25
    with pytest.raises(ValueError, match="group size"):
        default_optimizer._dion2_group_megabatch_width(0)


def test_orthogonalization_dispatches_by_megabatch_width() -> None:
    _require_cuda()
    param = nn.Parameter(torch.zeros(4, 8, device="cuda"))  # [M,N]
    optimizer = _dense_optimizer([param])
    single = torch.randn(1, 4, 8, device="cuda", dtype=torch.bfloat16)  # [1,M,N]
    multiple = torch.randn(4, 4, 8, device="cuda", dtype=torch.bfloat16)  # [K,M,N]

    with (
        patch.object(dion2_module, "zeropower_via_newtonschulz5", return_value=single[0]) as two_dimensional_ns,
        patch.object(dion2_module, "zeropower_via_newtonschulz5_batched", return_value=multiple) as batched_ns,
    ):
        actual_single = optimizer._dion2_orthogonalize(single)  # [1,M,N]
        actual_multiple = optimizer._dion2_orthogonalize(multiple)  # [K,M,N]

    two_dimensional_ns.assert_called_once()
    batched_ns.assert_called_once()
    assert torch.equal(actual_single, single)
    assert torch.equal(actual_multiple, multiple)


def test_shared_expert_gate_up_is_split_for_ns_and_uses_logical_lr_scale() -> None:
    _require_cuda()
    fused = nn.Parameter(torch.zeros(16, 6, device="cuda"))  # [2I,H]
    optimizer = _dense_optimizer(
        [fused],
        split_expert_gate_up=True,
        param_names=["layers.0.mlp.shared_expert.gate_up_proj.weight"],
    )
    matrices = torch.randn(2, 16, 6, device="cuda", dtype=torch.bfloat16)  # [K,2I,H]
    logical = matrices.reshape(4, 8, 6)  # [2K,I,H]
    logical_ortho = torch.randn_like(logical)  # [2K,I,H]

    with patch.object(optimizer, "_dion2_orthogonalize", return_value=logical_ortho) as ns:
        actual = optimizer._dion2_orthogonalize_dense_batch(matrices, row_split=LogicalRowSplit(1, (8, 8)))

    ns.assert_called_once()
    torch.testing.assert_close(ns.call_args.args[0], logical)
    torch.testing.assert_close(actual, logical_ortho.reshape(2, 16, 6))
    assert optimizer._get_adjusted_lr_ratio_for_param(fused) == optimizer.muon_lr_scale * math.sqrt(8)


def test_shared_expert_gate_up_single_device_step_uses_logical_lr_scale() -> None:
    _require_cuda()
    torch.manual_seed(72)
    initial = torch.randn(16, 6, device="cuda")  # [2I,H]
    fused = nn.Parameter(initial.clone())
    lr, lr_scale = 0.03, 0.4
    optimizer = _dense_optimizer(
        [fused],
        lr=lr,
        lr_scale=lr_scale,
        weight_decay=0.0,
        split_expert_gate_up=True,
        param_names=["layers.0.mlp.shared_expert.gate_up_proj.weight"],
    )
    fused.grad = torch.randn_like(fused)
    logical_ortho = torch.linspace(-2.0, 3.0, fused.numel(), device="cuda", dtype=torch.bfloat16).reshape(2, 8, 6)

    with patch.object(optimizer, "_dion2_orthogonalize", return_value=logical_ortho):
        optimizer.step()

    expected = initial - lr * lr_scale * math.sqrt(8) * logical_ortho.float().reshape_as(fused)
    torch.testing.assert_close(fused, expected, rtol=0, atol=2e-6)


def test_shared_expert_gate_up_flag_disabled_preserves_fused_ns_and_scale() -> None:
    _require_cuda()
    fused = nn.Parameter(torch.zeros(16, 6, device="cuda"))  # [2I,H]
    optimizer = _dense_optimizer(
        [fused],
        split_expert_gate_up=False,
        param_names=["layers.0.mlp.shared_expert.gate_up_proj.weight"],
    )
    matrices = torch.randn(2, 16, 6, device="cuda", dtype=torch.bfloat16)  # [K,2I,H]

    with patch.object(optimizer, "_dion2_orthogonalize", return_value=matrices) as ns:
        actual = optimizer._dion2_orthogonalize_dense_batch(matrices)

    ns.assert_called_once_with(matrices)
    assert torch.equal(actual, matrices)
    assert optimizer._get_adjusted_lr_ratio_for_param(fused) == optimizer.muon_lr_scale * math.sqrt(16)


def test_shared_expert_gate_up_uses_separate_dense_batch() -> None:
    _require_cuda()
    shared_fused = nn.Parameter(torch.zeros(16, 6, device="cuda"))  # [2I,H]
    ordinary = nn.Parameter(torch.zeros(16, 6, device="cuda"))  # [M,N]
    optimizer = _dense_optimizer(
        [shared_fused, ordinary],
        split_expert_gate_up=True,
        param_names=["layers.0.mlp.shared_expert.gate_up_proj.weight", "layers.0.mlp.proj.weight"],
    )

    assert optimizer._dion2_batches == [[shared_fused], [ordinary]]
    assert id(optimizer._dion2_batches[0]) in optimizer._dense_batch_row_splits
    assert id(optimizer._dion2_batches[1]) not in optimizer._dense_batch_row_splits


def test_shared_expert_gate_up_classification_is_frozen_after_setup() -> None:
    _require_cuda()
    fused = nn.Parameter(torch.zeros(16, 6, device="cuda"))  # [2I,H]
    optimizer = _dense_optimizer(
        [fused],
        split_expert_gate_up=True,
        param_names=["layers.0.mlp.shared_expert.gate_up_proj.weight"],
    )

    optimizer.param_to_name[fused] = "layers.0.mlp.renamed.weight"

    assert not optimizer._matches_shared_expert_gate_up_name(fused)
    assert optimizer._is_shared_expert_gate_up(fused)


def test_hyperball_eligibility_is_frozen_after_setup() -> None:
    _require_cuda()
    included = nn.Parameter(torch.randn(8, 6, device="cuda"))
    excluded = nn.Parameter(torch.randn(8, 6, device="cuda"))
    optimizer = _dense_optimizer(
        [included, excluded],
        param_names=["layers.0.mlp.up_proj.weight", "layers.0.mlp.down_proj.weight"],
        dion2_hyperball=True,
        dion2_hyperball_skip_patterns=(r"down_proj",),
    )

    # Step-time routing uses cached parameter identities, not repeated regexes.
    optimizer.param_to_name[included] = "layers.0.mlp.down_proj.weight"
    optimizer.param_to_name[excluded] = "layers.0.mlp.up_proj.weight"

    assert optimizer._uses_hyperball(included)
    assert not optimizer._uses_hyperball(excluded)


def test_redistributed_matrix_shape_guard_rejects_incomplete_logical_matrix() -> None:
    local_matrices = torch.empty(2, 3, 4)  # [K,local_M,N]

    with pytest.raises(RuntimeError, match=r"expected full matrix shape \(6, 4\)"):
        Dion2WithAuxAdamW._validate_redistributed_matrix_shape(local_matrices, 2, (6, 4))


def test_shared_expert_gate_up_rejects_invalid_shape_and_fraction() -> None:
    _require_cuda()
    odd_fused = nn.Parameter(torch.zeros(15, 6, device="cuda"))  # invalid [2I,H]
    with pytest.raises(ValueError, match=r"shape \[2I,H\]"):
        _dense_optimizer(
            [odd_fused],
            split_expert_gate_up=True,
            param_names=["layers.0.mlp.shared_expert.gate_up_proj.weight"],
        )
    with pytest.raises(ValueError, match="requires fraction=1.0"):
        Dion2WithAuxAdamW(
            [odd_fused],
            split_expert_gate_up=True,
            fraction=0.5,
        )


def test_compiled_pre_ns_update_packs_active_inactive_and_padding_slots() -> None:
    _require_cuda()
    optimizer = _dense_optimizer(
        [nn.Parameter(torch.zeros(3, 5, device="cuda"))],
        momentum=0.9,
    )
    first_grad = torch.full((3, 5), 2.0, device="cuda")  # [local_M,N]
    second_grad = torch.full((3, 5), -3.0, device="cuda")  # [local_M,N]
    first_momentum = torch.full((3, 5), 0.5, device="cuda")  # [local_M,N]
    second_momentum = torch.full((3, 5), -0.25, device="cuda")  # [local_M,N]
    local_param_shard = torch.empty_like(first_momentum)  # [local_M,N]

    packed = optimizer._dion2_pre_ns_updates_and_pack(  # [S,local_M,N]
        [first_grad, second_grad],
        [first_momentum, second_momentum],
        active_indices=[0, 2],
        local_param_shard=local_param_shard,
        actual_batch_size=3,
        batch_capacity=5,
    )

    expected_first_momentum = torch.full_like(first_momentum, 2.45)  # [local_M,N]
    expected_second_momentum = torch.full_like(second_momentum, -3.225)  # [local_M,N]
    expected_first = (first_grad + 0.9 * expected_first_momentum).to(torch.bfloat16)  # [local_M,N]
    expected_second = (second_grad + 0.9 * expected_second_momentum).to(torch.bfloat16)  # [local_M,N]
    torch.testing.assert_close(first_momentum, expected_first_momentum)
    torch.testing.assert_close(second_momentum, expected_second_momentum)
    torch.testing.assert_close(packed[0], expected_first)
    assert torch.count_nonzero(packed[1]).item() == 0
    torch.testing.assert_close(packed[2], expected_second)
    assert torch.count_nonzero(packed[3:]).item() == 0


def _adamw_optimizer(
    params: list[nn.Parameter],
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    dion2_hyperball: bool = False,
) -> Dion2WithAuxAdamW:
    optimizer = Dion2WithAuxAdamW(
        params,
        lr=lr,
        adam_betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        use_distributed=False,
        dion2_hyperball=dion2_hyperball,
    )
    optimizer.adamw_params = list(params)
    optimizer._adamw_param_ids = {id(param) for param in params}
    optimizer._param_group_map = {id(param): group for group in optimizer.param_groups for param in group["params"]}
    optimizer._initialize_optimizer_state()
    return optimizer


def test_full_matrix_step_matches_independent_reference() -> None:
    _require_cuda()
    lr, momentum, lr_scale, ns_steps, wd = 1e-2, 0.9, 0.2, 3, 0.1
    for seed, shape in enumerate(((8, 32), (32, 8)), start=11):
        torch.manual_seed(seed)
        initial = torch.randn(shape, device="cuda", dtype=torch.float32)  # [M,N]
        grad = torch.randn(shape, device="cuda", dtype=torch.float32)  # [M,N]
        param = nn.Parameter(initial.clone())  # [M,N]
        optimizer = _dense_optimizer(
            [param], lr=lr, momentum=momentum, lr_scale=lr_scale, ns_steps=ns_steps, weight_decay=wd
        )
        param.grad = grad.clone()  # [M,N]

        optimizer.step()

        pre_ns = grad + momentum * grad  # [M,N]
        ortho = _independent_ns(pre_ns, ns_steps).float()  # [M,N]
        adjusted_lr = lr * lr_scale * math.sqrt(max(shape))
        expected = initial * (1 - lr * wd) - adjusted_lr * ortho  # [M,N]
        torch.testing.assert_close(param, expected, rtol=0, atol=COMPILED_BF16_NS_ATOL)
        torch.testing.assert_close(optimizer.state[param]["momentum_buffer"], grad, rtol=0, atol=0)


def test_hyperball_step_matches_formula_and_ignores_muon_scaling_and_decay() -> None:
    _require_cuda()
    torch.manual_seed(91)
    initial = torch.randn(8, 16, device="cuda", dtype=torch.float32)  # [M,N]
    param = nn.Parameter(initial.clone())  # [M,N]
    lr = 0.03
    optimizer = _dense_optimizer(
        [param],
        lr=lr,
        lr_scale=123.0,
        weight_decay=9.0,
        dion2_hyperball=True,
    )
    param.grad = torch.randn_like(param)  # [M,N]
    ortho = torch.linspace(-2.0, 3.0, param.numel(), device="cuda", dtype=torch.bfloat16).reshape_as(param)

    with patch.object(dion2_module, "zeropower_via_newtonschulz5", return_value=ortho):
        optimizer.step()

    radius = initial.norm()
    normalized_update = ortho.float() * (radius / ortho.float().norm())
    trial = initial - lr * normalized_update
    expected = trial * (radius / trial.norm())
    torch.testing.assert_close(param, expected, rtol=0, atol=2e-6)
    torch.testing.assert_close(optimizer.state[param]["hyperball_radius"], radius, rtol=0, atol=0)
    torch.testing.assert_close(param.norm(), radius, rtol=0, atol=2e-6)


def test_hyperball_exact_lr_conversion_preserves_orthogonalized_update_norm() -> None:
    _require_cuda()
    torch.manual_seed(93)
    initial = torch.randn(8, 16, device="cuda", dtype=torch.float32)  # [M,N]
    param = nn.Parameter(initial.clone())  # [M,N]
    lr = 0.03
    lr_scale = 0.4
    optimizer = _dense_optimizer(
        [param],
        lr=lr,
        lr_scale=lr_scale,
        weight_decay=9.0,
        dion2_hyperball=True,
        dion2_hyperball_exact_lr_conversion=True,
    )
    param.grad = torch.randn_like(param)  # [M,N]
    ortho = torch.linspace(-2.0, 3.0, param.numel(), device="cuda", dtype=torch.bfloat16).reshape_as(param)

    with patch.object(dion2_module, "zeropower_via_newtonschulz5", return_value=ortho):
        optimizer.step()

    radius = initial.norm()
    exact_update = ortho.float() * (lr_scale * math.sqrt(max(param.shape)))
    trial = initial - lr * exact_update
    expected = trial * (radius / trial.norm())
    torch.testing.assert_close(param, expected, rtol=0, atol=2e-6)
    torch.testing.assert_close(param.norm(), radius, rtol=0, atol=2e-6)


def test_split_shared_expert_hyperball_preserves_two_logical_radii() -> None:
    _require_cuda()
    first = torch.linspace(-1.0, 1.0, 48, device="cuda").reshape(8, 6)
    second = torch.linspace(-3.0, 2.0, 48, device="cuda").reshape(8, 6)
    initial = torch.cat((first, second), dim=0)  # [2I,H]
    fused = nn.Parameter(initial.clone())
    lr = 0.03
    optimizer = _dense_optimizer(
        [fused],
        lr=lr,
        weight_decay=9.0,
        split_expert_gate_up=True,
        param_names=["layers.0.mlp.shared_expert.gate_up_proj.weight"],
        dion2_hyperball=True,
    )
    fused.grad = torch.randn_like(fused)
    logical_ortho = torch.linspace(-2.0, 3.0, fused.numel(), device="cuda", dtype=torch.bfloat16).reshape(2, 8, 6)

    with patch.object(optimizer, "_dion2_orthogonalize", return_value=logical_ortho):
        optimizer.step()

    logical_initial = initial.reshape(2, 8, 6)
    radii = logical_initial.norm(dim=(-2, -1))
    normalized = logical_ortho.float() * (radii.view(2, 1, 1) / logical_ortho.float().norm(dim=(-2, -1), keepdim=True))
    trial = logical_initial - lr * normalized
    expected = trial * (radii.view(2, 1, 1) / trial.norm(dim=(-2, -1), keepdim=True))

    torch.testing.assert_close(fused.reshape(2, 8, 6), expected, rtol=0, atol=2e-6)
    torch.testing.assert_close(optimizer.state[fused]["hyperball_radius"], radii, rtol=0, atol=0)
    torch.testing.assert_close(fused.reshape(2, 8, 6).norm(dim=(-2, -1)), radii, rtol=0, atol=2e-6)

    saved = copy.deepcopy(optimizer.state_dict())
    restored_fused = nn.Parameter(fused.detach().clone())
    restored = _dense_optimizer(
        [restored_fused],
        lr=lr,
        split_expert_gate_up=True,
        param_names=["layers.0.mlp.shared_expert.gate_up_proj.weight"],
        dion2_hyperball=True,
    )
    restored.load_state_dict(saved)
    torch.testing.assert_close(restored.state[restored_fused]["hyperball_radius"], radii, rtol=0, atol=0)


def test_split_shared_expert_rejects_legacy_combined_hyperball_radius() -> None:
    _require_cuda()
    fused = nn.Parameter(torch.randn(16, 6, device="cuda"))
    optimizer = _dense_optimizer(
        [fused],
        split_expert_gate_up=True,
        param_names=["layers.0.mlp.shared_expert.gate_up_proj.weight"],
        dion2_hyperball=True,
    )
    optimizer.state[fused]["hyperball_radius"] = fused.detach().norm()
    fused.grad = torch.randn_like(fused)

    with pytest.raises(ValueError, match="legacy combined radius"):
        optimizer.step()


def test_hyperball_rejects_zero_initial_matrix() -> None:
    _require_cuda()
    param = nn.Parameter(torch.zeros(8, 16, device="cuda"))  # [M,N]
    optimizer = _dense_optimizer([param], dion2_hyperball=True)
    param.grad = torch.randn_like(param)  # [M,N]
    with pytest.raises(ValueError, match="zero radius"):
        optimizer.step()


@pytest.mark.parametrize("exact_conversion", [False, True])
def test_hyperball_skip_pattern_keeps_zero_matrix_on_vanilla_dion2(exact_conversion: bool) -> None:
    _require_cuda()
    torch.manual_seed(94)
    shape = (8, 16)
    constrained_initial = torch.randn(shape, device="cuda", dtype=torch.float32)  # [M,N]
    constrained = nn.Parameter(constrained_initial.clone())  # [M,N]
    excluded = nn.Parameter(torch.zeros(shape, device="cuda", dtype=torch.float32))  # [M,N]
    lr, lr_scale, weight_decay = 0.03, 0.4, 0.2
    optimizer = _dense_optimizer(
        [constrained, excluded],
        lr=lr,
        lr_scale=lr_scale,
        weight_decay=weight_decay,
        dion2_hyperball=True,
        dion2_hyperball_exact_lr_conversion=exact_conversion,
        dion2_hyperball_skip_patterns=(r"(?:^|\.)shared_expert\.down_proj\.weight$",),
        param_names=("layers.0.mlp.weight", "layers.0.shared_expert.down_proj.weight"),
    )
    constrained.grad = torch.randn_like(constrained)
    excluded.grad = torch.randn_like(excluded)
    ortho = torch.linspace(-2.0, 3.0, excluded.numel(), device="cuda", dtype=torch.bfloat16).reshape_as(excluded)

    with patch.object(dion2_module, "zeropower_via_newtonschulz5", return_value=ortho):
        optimizer.step()

    radius = constrained_initial.norm()
    adjusted_lr = lr * lr_scale * math.sqrt(max(shape))
    if exact_conversion:
        constrained_update = adjusted_lr * ortho.float()
    else:
        constrained_update = lr * ortho.float() * (radius / ortho.float().norm())
    constrained_trial = constrained_initial - constrained_update
    constrained_expected = constrained_trial * (radius / constrained_trial.norm())
    excluded_expected = -adjusted_lr * ortho.float()

    torch.testing.assert_close(constrained, constrained_expected, rtol=0, atol=2e-6)
    torch.testing.assert_close(constrained.norm(), radius, rtol=0, atol=2e-6)
    torch.testing.assert_close(excluded, excluded_expected, rtol=0, atol=2e-6)
    assert "hyperball_radius" in optimizer.state[constrained]
    assert "hyperball_radius" not in optimizer.state[excluded]
    assert len(optimizer._dion2_batches) == 2


def test_fractional_step_selects_high_norm_rows_and_decays_error_feedback() -> None:
    _require_cuda()
    param = nn.Parameter(torch.zeros(4, 6, device="cuda"))  # [M,N]
    optimizer = _dense_optimizer(
        [param],
        lr=1e-2,
        lr_scale=0.2,
        fraction=0.5,
        ef_decay=0.5,
        weight_decay=0.0,
    )
    grad = torch.tensor(  # [M,N]
        [[1, 0, 0, 0, 0, 0], [2, 2, 0, 0, 0, 0], [3, 3, 3, 0, 0, 0], [4, 4, 4, 4, 0, 0]],
        device="cuda",
        dtype=torch.float32,
    )
    param.grad = grad.clone()  # [M,N]

    def unit_orthogonalization(selected: torch.Tensor, steps: int) -> torch.Tensor:  # returns [K,N]
        del steps
        return torch.ones_like(selected)  # [K,N]

    with patch.object(
        dion2_module,
        "zeropower_via_newtonschulz5",
        side_effect=unit_orthogonalization,
    ):
        optimizer.step()

    selected_rows = torch.tensor([2, 3], device="cuda")  # [K]
    unselected_rows = torch.tensor([0, 1], device="cuda")  # [M-K]
    expected_update = -1e-2 * 0.2 * math.sqrt(6)
    selected_param = param.index_select(0, selected_rows)  # [K,N]
    unselected_param = param.index_select(0, unselected_rows)  # [M-K,N]
    expected_selected = torch.full_like(selected_param, expected_update)  # [K,N]
    torch.testing.assert_close(selected_param, expected_selected)
    torch.testing.assert_close(unselected_param, torch.zeros_like(unselected_param))  # [M-K,N]
    expected_momentum = grad.clone()  # [M,N]
    selected_momentum = grad.index_select(0, selected_rows) * 0.5  # [K,N]
    expected_momentum.index_copy_(
        0,
        selected_rows,
        selected_momentum,
    )  # [M,N]
    torch.testing.assert_close(optimizer.state[param]["momentum_buffer"], expected_momentum)


def test_gradless_parameters_are_inert_across_update_buckets() -> None:
    _require_cuda()
    dense_active = nn.Parameter(torch.randn(8, 16, device="cuda"))  # [M,N]
    dense_frozen = nn.Parameter(torch.randn(8, 16, device="cuda"))  # [M,N]
    dense_frozen_before = dense_frozen.detach().clone()  # [M,N]
    dense_optimizer = _dense_optimizer([dense_active, dense_frozen])
    for step in range(3):
        torch.manual_seed(200 + step)
        dense_active.grad = torch.randn_like(dense_active)  # [M,N]
        dense_frozen.grad = None
        dense_optimizer.step()
    assert torch.equal(dense_frozen, dense_frozen_before)
    assert dense_frozen not in dense_optimizer.state

    adamw_active = nn.Parameter(torch.randn(16, device="cuda"))  # [N]
    adamw_frozen = nn.Parameter(torch.randn(16, device="cuda"))  # [N]
    adamw_frozen_before = adamw_frozen.detach().clone()  # [N]
    adamw_optimizer = _adamw_optimizer(
        [adamw_active, adamw_frozen],
        lr=1e-2,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
    )
    initial_state_params = set(adamw_optimizer.state)
    adamw_active.grad = None
    adamw_frozen.grad = None
    adamw_optimizer.step()
    assert adamw_optimizer.param_groups[0]["step"] == 0
    for step in range(3):
        torch.manual_seed(400 + step)
        adamw_active.grad = torch.randn_like(adamw_active)  # [N]
        adamw_frozen.grad = None
        adamw_optimizer.step()
    assert torch.equal(adamw_frozen, adamw_frozen_before)
    assert set(adamw_optimizer.state) == initial_state_params
    assert adamw_optimizer.state[adamw_frozen]["step"] == 0
    assert torch.count_nonzero(adamw_optimizer.state[adamw_frozen]["exp_avg"]).item() == 0
    assert torch.count_nonzero(adamw_optimizer.state[adamw_frozen]["exp_avg_sq"]).item() == 0
    assert adamw_optimizer.param_groups[0]["step"] == 3


class _CategorizationModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden: nn.Linear = nn.Linear(8, 8)
        self.gate: nn.Linear = nn.Linear(8, 8, bias=False)
        self.embedding: nn.Embedding = nn.Embedding(16, 8)
        self.lm_head: nn.Linear = nn.Linear(8, 16, bias=False)
        self.norm: nn.LayerNorm = nn.LayerNorm(8)
        self.expert_weight: nn.Parameter = nn.Parameter(torch.randn(3, 8, 8))  # [E,M,N]


class _SharedExpertForSplitTest(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj: nn.Linear = nn.Linear(8, 8, bias=False)  # weight: [2I,H]


class _RoutedExpertsForSplitTest(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj: nn.Parameter = nn.Parameter(torch.randn(2, 8, 8))  # [E,2I,H]
        self.down_proj: nn.Parameter = nn.Parameter(torch.randn(2, 8, 4))  # [E,H,I]


class _CombinedExpertSplitModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared_expert: _SharedExpertForSplitTest = _SharedExpertForSplitTest()
        self.routed_experts: _RoutedExpertsForSplitTest = _RoutedExpertsForSplitTest()


def test_parameter_categorization_and_skip_patterns() -> None:
    _require_cuda()
    model = _CategorizationModel().cuda()
    optimizer = Dion2WithAuxAdamW(
        model.parameters(),
        use_distributed=False,
        expert_param_keywords=("expert_weight",),
        orthogonalize_skip_patterns=(r"gate\.weight$",),
    )
    optimizer.categorize_params(model)
    names = optimizer.param_to_name
    assert {names[param] for param in optimizer.dion2_params} == {"hidden.weight"}
    assert {names[param] for param in optimizer.stacked_dion2_params} == {"expert_weight"}
    assert {names[param] for param in optimizer.adamw_params} == {
        "hidden.bias",
        "gate.weight",
        "embedding.weight",
        "lm_head.weight",
        "norm.weight",
        "norm.bias",
    }


def test_expert_gate_up_split_allows_model_without_shared_experts() -> None:
    _require_cuda()
    model = _CategorizationModel().cuda()
    optimizer = Dion2WithAuxAdamW(
        model.parameters(),
        use_distributed=False,
        split_expert_gate_up=True,
    )

    optimizer.categorize_params(model)

    assert not optimizer._shared_expert_gate_up_param_ids


def test_one_expert_split_flag_covers_shared_and_routed_experts() -> None:
    _require_cuda()
    model = _CombinedExpertSplitModel().cuda()
    optimizer = Dion2WithAuxAdamW(
        model.parameters(),
        use_distributed=False,
        expert_param_keywords=("routed_experts",),
        split_expert_gate_up=True,
        batch_split_expert_ns=True,
        max_moe_expert_ns_matrices=12,
    )

    optimizer.categorize_params(model)

    assert id(model.shared_expert.gate_up_proj.weight) in optimizer._shared_expert_gate_up_param_ids
    assert optimizer._split_expert_pairs == [(model.routed_experts.gate_up_proj, model.routed_experts.down_proj)]
    assert optimizer._moe_megabatches == [optimizer._split_expert_pairs]


def test_stacked_experts_match_independent_dense_updates() -> None:
    _require_cuda()
    torch.manual_seed(7)
    initial = torch.randn(3, 8, 16, device="cuda")  # [E,M,N]
    grad = torch.randn_like(initial)  # [E,M,N]
    stacked = nn.Parameter(initial.clone())  # [E,M,N]
    stacked_optimizer = Dion2WithAuxAdamW([stacked], lr=1e-2, ns_steps=3, use_distributed=False)
    stacked_optimizer.stacked_dion2_params = [stacked]
    stacked_optimizer._param_group_map = {id(stacked): stacked_optimizer.param_groups[0]}
    stacked.grad = grad.clone()  # [E,M,N]

    dense_params = [nn.Parameter(initial[idx].clone()) for idx in range(3)]  # [M,N] each
    dense_optimizer = _dense_optimizer(dense_params, ns_steps=3)
    for idx, param in enumerate(dense_params):
        param.grad = grad[idx].clone()  # [M,N]

    stacked_optimizer.step()
    dense_optimizer.step()

    expected = torch.stack([param.detach() for param in dense_params])  # [E,M,N]
    torch.testing.assert_close(stacked, expected, rtol=1.5e-2, atol=1.5e-2)


def test_stacked_hyperball_preserves_per_expert_radii_and_inactive_experts() -> None:
    _require_cuda()
    torch.manual_seed(71)
    initial = torch.randn(3, 8, 16, device="cuda")  # [E,M,N]
    stacked = nn.Parameter(initial.clone())  # [E,M,N]
    optimizer = Dion2WithAuxAdamW(
        [stacked],
        lr=0.02,
        weight_decay=7.0,
        use_distributed=False,
        dion2_hyperball=True,
    )
    optimizer.stacked_dion2_params = [stacked]
    optimizer.param_to_name = {stacked: "experts"}
    optimizer._param_group_map = {id(stacked): optimizer.param_groups[0]}
    stacked.grad = torch.randn_like(stacked)  # [E,M,N]
    stacked.grad[1].zero_()
    before_inactive = stacked[1].detach().clone()  # [M,N]

    optimizer.step()

    expected_radii = initial.norm(dim=(-2, -1))  # [E]
    actual_radii = stacked.float().norm(dim=(-2, -1))  # [E]
    torch.testing.assert_close(optimizer.state[stacked]["hyperball_radius"], expected_radii)
    torch.testing.assert_close(actual_radii[[0, 2]], expected_radii[[0, 2]], rtol=0, atol=2e-5)
    assert torch.equal(stacked[1], before_inactive)


def test_stacked_hyperball_exact_lr_conversion_preserves_per_expert_update_norm() -> None:
    _require_cuda()
    initial = torch.stack(
        (
            torch.full((8, 16), 0.5, device="cuda"),
            torch.full((8, 16), 2.0, device="cuda"),
        )
    )  # [E,M,N]
    stacked = nn.Parameter(initial.clone())  # [E,M,N]
    lr = 0.02
    lr_scale = 0.3
    optimizer = Dion2WithAuxAdamW(
        [stacked],
        lr=lr,
        muon_lr_scale=lr_scale,
        use_distributed=False,
        dion2_hyperball=True,
        dion2_hyperball_exact_lr_conversion=True,
    )
    optimizer.stacked_dion2_params = [stacked]
    optimizer.param_to_name = {stacked: "experts"}
    optimizer._param_group_map = {id(stacked): optimizer.param_groups[0]}
    stacked.grad = torch.randn_like(stacked)  # [E,M,N]
    ortho = torch.stack(
        (
            torch.linspace(-1.0, 2.0, 128, device="cuda", dtype=torch.bfloat16).reshape(8, 16),
            torch.linspace(3.0, -2.0, 128, device="cuda", dtype=torch.bfloat16).reshape(8, 16),
        )
    )  # [E,M,N]

    with patch.object(aux_optimizer_utils_module, "zeropower_via_newtonschulz5_batched", return_value=ortho):
        optimizer.step()

    radii = initial.norm(dim=(-2, -1), keepdim=True)
    exact_update = ortho.float() * (lr_scale * math.sqrt(max(initial.shape[-2:])))
    trial = initial - lr * exact_update
    expected = trial * (radii / trial.norm(dim=(-2, -1), keepdim=True))
    torch.testing.assert_close(stacked, expected, rtol=0, atol=2e-6)
    torch.testing.assert_close(stacked.float().norm(dim=(-2, -1), keepdim=True), radii, rtol=0, atol=2e-6)


def test_dense_update_honors_per_group_lr_and_weight_decay() -> None:
    _require_cuda()
    torch.manual_seed(17)
    initial = torch.randn(8, 16, device="cuda")  # [M,N]
    grad = torch.randn_like(initial)  # [M,N]
    fast = nn.Parameter(initial.clone())  # [M,N]
    slow = nn.Parameter(initial.clone())  # [M,N]
    optimizer = Dion2WithAuxAdamW(
        [
            {"params": [fast], "lr": 2e-2, "weight_decay": 0.0},
            {"params": [slow], "lr": 1e-2, "weight_decay": 0.2},
        ],
        muon_momentum=0.9,
        muon_lr_scale=0.2,
        ns_steps=3,
        use_distributed=False,
    )
    optimizer.dion2_params = [fast, slow]
    optimizer._freeze_hyperball_params()
    optimizer._param_group_map = {id(param): group for group in optimizer.param_groups for param in group["params"]}
    optimizer._create_dion2_batches()
    fast.grad = grad.clone()  # [M,N]
    slow.grad = grad.clone()  # [M,N]
    optimizer.step()

    ortho = _independent_ns(grad + 0.9 * grad, steps=3).float()  # [M,N]
    scale = 0.2 * math.sqrt(16)
    expected_fast = initial - (2e-2 * scale) * ortho  # [M,N]
    expected_slow = initial * (1 - 1e-2 * 0.2) - (1e-2 * scale) * ortho  # [M,N]
    torch.testing.assert_close(fast, expected_fast, rtol=0, atol=COMPILED_BF16_NS_ATOL)
    torch.testing.assert_close(slow, expected_slow, rtol=0, atol=COMPILED_BF16_NS_ATOL)


def test_compiled_apply_updates_fp32_params_and_reuses_tensor_lr_graph() -> None:
    _require_cuda()
    torch.manual_seed(23)
    initial = torch.randn(8, 16, device="cuda", dtype=torch.float32)  # [M,N]
    updates = torch.randn(2, 8, 16, device="cuda", dtype=torch.bfloat16)  # [T,M,N]
    weight_decay = 0.1
    adjusted_lr_ratio = 0.8

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    try:
        # A scheduler that has not yet written a device tensor leaves a plain float LR.
        scalar_param = initial.clone()  # [M,N]
        scalar_back = updates[0:1].clone()  # [1,M,N]
        scalar_lr = 1e-2
        expected_scalar = initial.clone()  # [M,N]
        dion2_module._apply_dion2_distributed_updates_compiled(
            [scalar_param],
            scalar_back,
            [0],
            [scalar_lr],
            [weight_decay],
            [adjusted_lr_ratio],
        )
        expected_scalar.mul_(1 - scalar_lr * weight_decay)  # [M,N]
        expected_scalar.add_(
            updates[0].to(expected_scalar.dtype) * scalar_lr,
            alpha=-adjusted_lr_ratio,
        )  # [M,N]
        assert scalar_param.dtype == torch.float32
        torch.testing.assert_close(scalar_param, expected_scalar, atol=COMPILED_APPLY_ATOL, rtol=1.6e-2)

        # The capturable path keeps the LR as a device tensor the scheduler mutates in
        # place; that must reuse the compiled graph rather than recompile per step.
        tensor_param = initial.clone()  # [M,N]
        tensor_back = updates[0:1].clone()  # [1,M,N]
        tensor_lr = torch.tensor(1e-2, device="cuda", dtype=torch.float32)  # []
        expected_tensor = initial.clone()  # [M,N]
        dion2_module._apply_dion2_distributed_updates_compiled(
            [tensor_param],
            tensor_back,
            [0],
            [tensor_lr],
            [weight_decay],
            [adjusted_lr_ratio],
        )
        expected_tensor.mul_(1 - tensor_lr * weight_decay)  # [M,N]
        expected_tensor.add_(
            updates[0].to(expected_tensor.dtype) * tensor_lr,
            alpha=-adjusted_lr_ratio,
        )  # [M,N]
        graphs_after_tensor_lr_compile = torch._dynamo.utils.counters["stats"]["unique_graphs"]

        tensor_lr.fill_(2e-2)  # []
        tensor_back.copy_(updates[1:2])  # [1,M,N]
        dion2_module._apply_dion2_distributed_updates_compiled(
            [tensor_param],
            tensor_back,
            [0],
            [tensor_lr],
            [weight_decay],
            [adjusted_lr_ratio],
        )
        expected_tensor.mul_(1 - tensor_lr * weight_decay)  # [M,N]
        expected_tensor.add_(
            updates[1].to(expected_tensor.dtype) * tensor_lr,
            alpha=-adjusted_lr_ratio,
        )  # [M,N]
        torch.testing.assert_close(tensor_param, expected_tensor, atol=COMPILED_APPLY_ATOL, rtol=1.6e-2)
        unique_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        assert unique_graphs == graphs_after_tensor_lr_compile, (
            f"expected no recompilation after changing a tensor LR, "
            f"got stats[unique_graphs]={unique_graphs} (counters={dict(torch._dynamo.utils.counters)})"
        )
    finally:
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()


def test_distributed_apply_calls_compiled_helper_only_for_active_slots() -> None:
    _require_cuda()
    torch.manual_seed(29)
    owner = nn.Parameter(torch.zeros(8, 16, device="cuda"))  # [M,N]
    optimizer = _dense_optimizer([owner])
    local_shard = owner.detach().clone()  # [M,N]
    # The distributed apply path reads ``_local_tensor`` off a DTensor parameter; a mock
    # stands in for one so the dispatch can be exercised on a single device.
    param = Mock(_local_tensor=local_shard, shape=local_shard.shape)
    optimizer._param_group_map[id(param)] = optimizer.param_groups[0]
    back_local = torch.randn(1, 8, 16, device="cuda", dtype=torch.bfloat16)  # [1,M,N]

    with patch.object(dion2_module, "_apply_dion2_distributed_updates_compiled") as apply_compiled:
        optimizer._apply_dion2_distributed_updates(
            [param],
            actual_batch_size=1,
            active=[True],
            back_local=back_local,
        )
    apply_compiled.assert_called_once()

    # A batch whose only slot sat out this step must not enter the compiled helper.
    with patch.object(dion2_module, "_apply_dion2_distributed_updates_compiled") as apply_compiled:
        optimizer._apply_dion2_distributed_updates(
            [param],
            actual_batch_size=1,
            active=[False],
            back_local=back_local,
        )
    apply_compiled.assert_not_called()


def test_inactive_stacked_expert_is_unchanged() -> None:
    _require_cuda()
    param = nn.Parameter(torch.randn(3, 8, 16, device="cuda"))  # [E,M,N]
    before = param.detach().clone()  # [E,M,N]
    optimizer = Dion2WithAuxAdamW([param], lr=1e-2, weight_decay=0.1, use_distributed=False)
    optimizer.stacked_dion2_params = [param]
    optimizer._param_group_map = {id(param): optimizer.param_groups[0]}
    param.grad = torch.randn_like(param)  # [E,M,N]
    param.grad[1].zero_()
    optimizer.step()
    assert torch.equal(param[1], before[1])
    assert not torch.equal(param[0], before[0])


def test_aux_adamw_matches_torch_fused() -> None:
    # FP32 only: lower-precision parameters are rejected, since the in-place FP32 update
    # is what replaces master weights.
    _require_cuda()
    torch.manual_seed(5)
    ours = [
        nn.Parameter(torch.randn(32, device="cuda")),  # [32]
        nn.Parameter(torch.randn(8, 16, device="cuda")),  # [8,16]
        nn.Parameter(torch.randn(1, device="cuda")),  # [1]
    ]
    reference = [nn.Parameter(param.detach().clone()) for param in ours]  # matching shapes
    lr, betas, eps, wd = 1e-2, (0.9, 0.95), 1e-8, 0.1
    optimizer = _adamw_optimizer(ours, lr=lr, betas=betas, eps=eps, weight_decay=wd)
    ref_optimizer = torch.optim.AdamW(reference, lr=lr, betas=betas, eps=eps, weight_decay=wd, fused=True)

    for step in range(5):
        torch.manual_seed(300 + step)
        for actual, expected in zip(ours, reference):
            grad = torch.randn_like(actual) * 0.1  # same shape as parameter
            actual.grad = grad.clone()  # same shape as parameter
            expected.grad = grad.clone()  # same shape as parameter
        optimizer.step()
        ref_optimizer.step()

    atol = 1e-5
    for actual, expected in zip(ours, reference):
        torch.testing.assert_close(actual, expected, rtol=0, atol=atol)
        torch.testing.assert_close(
            optimizer.state[actual]["exp_avg"],
            ref_optimizer.state[expected]["exp_avg"].float(),
            rtol=0,
            atol=atol,
        )
        torch.testing.assert_close(
            optimizer.state[actual]["exp_avg_sq"],
            ref_optimizer.state[expected]["exp_avg_sq"].float(),
            rtol=0,
            atol=atol,
        )
    assert optimizer.param_groups[0]["step"] == 5


def test_aux_adamw_none_grad_freezes_per_parameter_bias_correction() -> None:
    _require_cuda()
    torch.manual_seed(17)
    always_active = nn.Parameter(torch.randn(32, device="cuda"))  # [32]
    sparse = nn.Parameter(torch.randn(32, device="cuda"))  # [32]
    reference_active = nn.Parameter(always_active.detach().clone())  # [32]
    reference_sparse = nn.Parameter(sparse.detach().clone())  # [32]
    lr, betas, eps, wd = 1e-2, (0.9, 0.95), 1e-8, 0.1
    optimizer = _adamw_optimizer(
        [always_active, sparse],
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=wd,
    )
    reference = torch.optim.AdamW(
        [reference_active, reference_sparse],
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=wd,
        fused=True,
    )

    sparse_schedule = (True, False, False, True, False)
    for step, sparse_active in enumerate(sparse_schedule):
        torch.manual_seed(900 + step)
        active_grad = torch.randn_like(always_active)  # [32]
        always_active.grad = active_grad.clone()  # [32]
        reference_active.grad = active_grad.clone()  # [32]
        if sparse_active:
            sparse_grad = torch.randn_like(sparse)  # [32]
            sparse.grad = sparse_grad.clone()  # [32]
            reference_sparse.grad = sparse_grad.clone()  # [32]
        else:
            sparse.grad = None
            reference_sparse.grad = None
        optimizer.step()
        reference.step()

    torch.testing.assert_close(always_active, reference_active, rtol=0, atol=1e-5)
    torch.testing.assert_close(sparse, reference_sparse, rtol=0, atol=1e-5)
    assert optimizer.state[always_active]["step"] == len(sparse_schedule)
    assert optimizer.state[sparse]["step"] == sum(sparse_schedule)
    assert optimizer.param_groups[0]["step"] == len(sparse_schedule)


def test_aux_adamw_fully_skipped_group_does_not_advance_steps() -> None:
    _require_cuda()
    param = nn.Parameter(torch.randn(32, device="cuda"))  # [32]
    optimizer = _adamw_optimizer(
        [param],
        lr=1e-2,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
    )

    optimizer.step()
    assert optimizer.param_groups[0]["step"] == 0
    assert optimizer.state[param]["step"] == 0

    param.grad = torch.ones_like(param)  # [32]
    optimizer.step()
    assert optimizer.param_groups[0]["step"] == 1
    assert optimizer.state[param]["step"] == 1

    param.grad = None
    optimizer.step()
    assert optimizer.param_groups[0]["step"] == 1
    assert optimizer.state[param]["step"] == 1


def test_aux_adamw_omits_trailing_empty_shard_without_skipping_preceding_parameter() -> None:
    _require_cuda()
    input_projector_shard = nn.Parameter(torch.ones(32, 192, device="cuda"))  # [M,N]
    empty_output_shard = nn.Parameter(torch.empty(0, device="cuda"))  # [0]
    optimizer = _adamw_optimizer(
        [input_projector_shard, empty_output_shard],
        lr=1e-2,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
    )
    input_projector_shard.grad = torch.ones_like(input_projector_shard)  # [M,N]
    empty_output_shard.grad = torch.empty_like(empty_output_shard)  # [0]

    with patch.object(dion2_module.te.pytorch.optimizers, "multi_tensor_applier") as fused_adam:
        optimizer._step_adamw()

    fused_adam.assert_called_once()
    tensor_lists = fused_adam.call_args.args[2]
    assert all(len(tensors) == 1 for tensors in tensor_lists)
    assert tensor_lists[1][0] is input_projector_shard
    assert all(tensor.numel() > 0 for tensors in tensor_lists for tensor in tensors)
    assert optimizer.state[empty_output_shard]["step"] == 1
    assert optimizer.state[input_projector_shard]["step"] == 1
    assert optimizer.param_groups[0]["step"] == 1


def test_aux_adamw_eager_state_avoids_dcp_initialization_step() -> None:
    _require_cuda()
    model = nn.LayerNorm(16, device="cuda")
    optimizer = _adamw_optimizer(list(model.parameters()), lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    initial_state_keys = {param: set(state) for param, state in optimizer.state.items()}
    with patch.object(optimizer, "_multi_tensor_adam_capturable") as kernel:
        get_optimizer_state_dict(model, optimizer)
        kernel.assert_not_called()

    assert {param: set(state) for param, state in optimizer.state.items()} == initial_state_keys
    assert optimizer.param_groups[0]["step"] == 0
    for name, param in model.named_parameters():
        torch.testing.assert_close(param, before[name], rtol=0, atol=0)
        assert param.grad is None
        assert optimizer.state[param]["step"] == 0


def test_mixed_dion2_adamw_dcp_round_trip_restores_complete_state(tmp_path: Path) -> None:
    _require_cuda()

    class MixedOptimizerStateModel(nn.Module):
        stacked_experts: nn.Parameter
        projection: nn.Linear
        norm: nn.LayerNorm

        def __init__(self) -> None:
            super().__init__()
            self.stacked_experts = nn.Parameter(torch.randn(2, 4, 4, device="cuda"))  # [E,M,N]
            self.projection = nn.Linear(4, 4, bias=False, device="cuda")
            self.norm = nn.LayerNorm(4, device="cuda")

    def make_model_and_optimizer() -> tuple[MixedOptimizerStateModel, Dion2WithAuxAdamW]:
        model = MixedOptimizerStateModel()
        optimizer = Dion2WithAuxAdamW(
            model.parameters(),
            lr=1e-3,
            use_distributed=False,
            expert_param_keywords=("stacked_experts",),
            dion2_hyperball=True,
        )
        optimizer.categorize_params(model)
        return model, optimizer

    source_model, source_optimizer = make_model_and_optimizer()
    assert {id(param) for param in source_optimizer.dion2_params} == {id(source_model.projection.weight)}
    assert {id(param) for param in source_optimizer.stacked_dion2_params} == {id(source_model.stacked_experts)}
    assert {id(param) for param in source_optimizer.adamw_params} == {
        id(source_model.norm.weight),
        id(source_model.norm.bias),
    }
    for param in (*source_optimizer.dion2_params, *source_optimizer.stacked_dion2_params):
        assert set(source_optimizer.state[param]) == {"momentum_buffer"}
    for param in source_optimizer.adamw_params:
        assert set(source_optimizer.state[param]) == {"exp_avg", "exp_avg_sq", "step"}

    source_optimizer.state[source_model.projection.weight]["momentum_buffer"].fill_(1.25)  # [M,N]
    source_optimizer.state[source_model.stacked_experts]["momentum_buffer"].fill_(-2.5)  # [E,M,N]
    for index, param in enumerate(source_optimizer.adamw_params, start=1):
        source_optimizer.state[param]["exp_avg"].fill_(index * 0.1)  # [*param.shape]
        source_optimizer.state[param]["exp_avg_sq"].fill_(index * 0.2)  # [*param.shape]
        source_optimizer.state[param]["step"] = index + 3
    source_optimizer.param_groups[0]["step"].fill_(7)  # [1]

    options = StateDictOptions(flatten_optimizer_state_dict=True)
    with patch.object(source_optimizer, "step") as source_step:
        source_state = get_optimizer_state_dict(source_model, source_optimizer, options=options)
        source_step.assert_not_called()
    expected_state_keys = {
        "state.projection.weight.momentum_buffer",
        "state.stacked_experts.momentum_buffer",
        "state.projection.weight.hyperball_radius",
        "state.stacked_experts.hyperball_radius",
        "state.norm.weight.exp_avg",
        "state.norm.weight.exp_avg_sq",
        "state.norm.weight.step",
    }
    assert expected_state_keys.issubset(source_state)

    checkpoint_path = tmp_path / "mixed_optimizer"
    dcp.save(source_state, checkpoint_id=checkpoint_path, no_dist=True)

    restored_model, restored_optimizer = make_model_and_optimizer()
    with patch.object(restored_optimizer, "step") as restored_step:
        load_template = get_optimizer_state_dict(restored_model, restored_optimizer, options=options)
        restored_step.assert_not_called()
    assert expected_state_keys.issubset(load_template)
    dcp.load(load_template, checkpoint_id=checkpoint_path, no_dist=True)
    set_optimizer_state_dict(
        restored_model,
        restored_optimizer,
        optim_state_dict=load_template,
        options=options,
    )

    for source_param, restored_param in (
        (source_model.projection.weight, restored_model.projection.weight),
        (source_model.stacked_experts, restored_model.stacked_experts),
    ):
        torch.testing.assert_close(
            restored_optimizer.state[restored_param]["momentum_buffer"],
            source_optimizer.state[source_param]["momentum_buffer"],
        )
        torch.testing.assert_close(
            restored_optimizer.state[restored_param]["hyperball_radius"],
            source_optimizer.state[source_param]["hyperball_radius"],
        )
    for source_param, restored_param in zip(
        source_optimizer.adamw_params,
        restored_optimizer.adamw_params,
        strict=True,
    ):
        torch.testing.assert_close(
            restored_optimizer.state[restored_param]["exp_avg"],
            source_optimizer.state[source_param]["exp_avg"],
        )
        torch.testing.assert_close(
            restored_optimizer.state[restored_param]["exp_avg_sq"],
            source_optimizer.state[source_param]["exp_avg_sq"],
        )
        assert restored_optimizer.state[restored_param]["step"] == source_optimizer.state[source_param]["step"]


def test_legacy_dcp_without_per_parameter_steps_strictly_restores(tmp_path: Path) -> None:
    _require_cuda()
    model = nn.LayerNorm(16, device="cuda")
    optimizer = _adamw_optimizer(
        list(model.parameters()),
        lr=1e-3,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
    )
    for param in model.parameters():
        param.grad = torch.randn_like(param)  # [16]
    optimizer.step()

    options = StateDictOptions(flatten_optimizer_state_dict=True)
    current_state = get_optimizer_state_dict(model, optimizer, options=options)
    parameter_step_keys = {key for key in current_state if key.startswith("state.") and key.endswith(".step")}
    assert parameter_step_keys
    partial_modern_template = dict(current_state)
    optimizer.prepare_state_dict_for_checkpoint_load(
        partial_modern_template,
        {next(iter(parameter_step_keys))},
    )
    assert parameter_step_keys.issubset(partial_modern_template)
    assert all("step" in optimizer.state[param] for param in optimizer.adamw_params)

    legacy_state = {key: value for key, value in current_state.items() if key not in parameter_step_keys}
    checkpoint_path = tmp_path / "legacy_optim"
    dcp.save(legacy_state, checkpoint_id=checkpoint_path, no_dist=True)

    restored_model = nn.LayerNorm(16, device="cuda")
    restored_optimizer = _adamw_optimizer(
        list(restored_model.parameters()),
        lr=1e-3,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
    )
    load_template = get_optimizer_state_dict(restored_model, restored_optimizer, options=options)
    storage_reader = dcp.FileSystemReader(checkpoint_path)
    restored_optimizer.prepare_state_dict_for_checkpoint_load(
        load_template,
        storage_reader.read_metadata().state_dict_metadata.keys(),
    )
    assert parameter_step_keys.isdisjoint(load_template)
    assert all("step" not in restored_optimizer.state[param] for param in restored_optimizer.adamw_params)

    dcp.load(
        load_template,
        storage_reader=storage_reader,
        planner=dcp.DefaultLoadPlanner(allow_partial_load=False),
        no_dist=True,
    )
    set_optimizer_state_dict(
        restored_model,
        restored_optimizer,
        optim_state_dict=load_template,
        options=options,
    )

    assert restored_optimizer.param_groups[0]["step"] == optimizer.param_groups[0]["step"]
    for source_param, restored_param in zip(model.parameters(), restored_model.parameters(), strict=True):
        assert restored_optimizer.state[restored_param]["step"] == 1
        torch.testing.assert_close(
            restored_optimizer.state[restored_param]["exp_avg"],
            optimizer.state[source_param]["exp_avg"],
        )
        torch.testing.assert_close(
            restored_optimizer.state[restored_param]["exp_avg_sq"],
            optimizer.state[source_param]["exp_avg_sq"],
        )


def test_hyperball_mode_does_not_change_aux_adamw_updates() -> None:
    _require_cuda()
    torch.manual_seed(501)
    baseline_param = nn.Parameter(torch.randn(32, device="cuda"))  # [N]
    hyperball_param = nn.Parameter(baseline_param.detach().clone())  # [N]
    kwargs = dict(lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.2)
    baseline = _adamw_optimizer([baseline_param], **kwargs)
    hyperball = _adamw_optimizer(
        [hyperball_param],
        dion2_hyperball=True,
        **kwargs,
    )

    for step in range(3):
        torch.manual_seed(600 + step)
        grad = torch.randn_like(baseline_param)
        baseline_param.grad = grad.clone()
        hyperball_param.grad = grad.clone()
        baseline.step()
        hyperball.step()

    torch.testing.assert_close(hyperball_param, baseline_param, rtol=0, atol=0)
    torch.testing.assert_close(
        hyperball.state[hyperball_param]["exp_avg"], baseline.state[baseline_param]["exp_avg"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        hyperball.state[hyperball_param]["exp_avg_sq"],
        baseline.state[baseline_param]["exp_avg_sq"],
        rtol=0,
        atol=0,
    )


def test_state_dict_round_trip_resumes_the_uninterrupted_trajectory() -> None:
    """There is no master weight to rebuild: the FP32 parameter and state are the whole state."""
    _require_cuda()
    torch.manual_seed(31)
    param = nn.Parameter(torch.randn(8, 16, device="cuda"))  # [M,N]
    optimizer = _dense_optimizer([param])
    first_grad = torch.randn(8, 16, device="cuda")  # [M,N]
    second_grad = torch.randn(8, 16, device="cuda")  # [M,N]

    param.grad = first_grad.clone()  # [M,N]
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    after_first_step = param.detach().clone()  # [M,N]

    param.grad = second_grad.clone()  # [M,N]
    optimizer.step()
    uninterrupted = param.detach().clone()  # [M,N]

    restored_param = nn.Parameter(after_first_step.clone())  # [M,N]
    restored = _dense_optimizer([restored_param])
    restored.load_state_dict(saved)
    # The moments are stored at the parameter's dtype, so the FP32 invariant carries them.
    assert restored.state[restored_param]["momentum_buffer"].dtype == torch.float32
    # The capturable kernels read the LR from device memory.
    assert restored.param_groups[0]["lr"].device.type == "cuda"

    restored_param.grad = second_grad.clone()  # [M,N]
    restored.step()
    torch.testing.assert_close(restored_param, uninterrupted, rtol=0, atol=0)


def test_hyperball_radius_round_trips_and_legacy_state_initializes_from_restored_weight() -> None:
    _require_cuda()
    param = nn.Parameter(torch.randn(8, 16, device="cuda"))  # [M,N]
    optimizer = _dense_optimizer([param], dion2_hyperball=True, weight_decay=3.0)
    param.grad = torch.randn_like(param)  # [M,N]
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    saved_radius = optimizer.state[param]["hyperball_radius"].clone()

    restored_param = nn.Parameter(param.detach().clone())  # [M,N]
    restored = _dense_optimizer([restored_param], dion2_hyperball=True, weight_decay=3.0)
    restored.load_state_dict(saved)
    torch.testing.assert_close(restored.state[restored_param]["hyperball_radius"], saved_radius)
    restored_param.grad = torch.randn_like(restored_param)  # [M,N]
    restored.step()
    torch.testing.assert_close(restored_param.norm(), saved_radius, rtol=0, atol=2e-5)

    legacy_param = nn.Parameter(torch.randn_like(restored_param))  # [M,N]
    legacy_radius = legacy_param.float().norm()
    legacy = _dense_optimizer([legacy_param], dion2_hyperball=True, weight_decay=3.0)
    legacy_param.grad = torch.randn_like(legacy_param)  # [M,N]
    legacy.step()
    torch.testing.assert_close(legacy.state[legacy_param]["hyperball_radius"], legacy_radius)


# Two KV groups of (q x 8 rows, k x 2 rows, v x 2 rows): Megatron's per-group linear_qkv layout.
QKV_LAYOUT = LogicalRowSplit(num_groups=2, group_rows=(8, 2, 2))


def _qkv_logical(full: torch.Tensor, layout: LogicalRowSplit) -> list[torch.Tensor]:  # [R,H] -> [G*rows_j,H] each
    """Megatron's split-QKV view: rows of each logical matrix gathered across KV groups."""
    grouped = full.reshape(layout.num_groups, layout.group_size, full.shape[-1])  # [G,S,H]
    return [part.reshape(-1, full.shape[-1]) for part in grouped.split(layout.group_rows, dim=1)]


def _qkv_fuse(parts: list[torch.Tensor], layout: LogicalRowSplit) -> torch.Tensor:  # [G*rows_j,H] each -> [R,H]
    columns = parts[0].shape[-1]
    grouped = [part.reshape(layout.num_groups, rows, columns) for part, rows in zip(parts, layout.group_rows)]
    return torch.cat(grouped, dim=1).reshape(-1, columns)


def test_fused_qkv_step_orthogonalizes_q_k_v_separately_with_their_own_lr_scale() -> None:
    _require_cuda()
    lr, momentum, lr_scale, ns_steps, wd = 1e-2, 0.9, 0.2, 3, 0.1
    torch.manual_seed(81)
    initial = torch.randn(24, 4, device="cuda")  # [R,H]: q [16,4], k [4,4], v [4,4]
    grad = torch.randn(24, 4, device="cuda")  # [R,H]
    param = nn.Parameter(initial.clone())
    optimizer = _dense_optimizer(
        [param], lr=lr, momentum=momentum, lr_scale=lr_scale, ns_steps=ns_steps, weight_decay=wd, qkv_layout=QKV_LAYOUT
    )
    param.grad = grad.clone()

    optimizer.step()

    pre_ns = grad + momentum * grad  # [R,H]
    updates = [
        lr * lr_scale * math.sqrt(max(part.shape)) * _independent_ns(part, ns_steps).float()
        for part in _qkv_logical(pre_ns, QKV_LAYOUT)
    ]
    expected = initial * (1 - lr * wd) - _qkv_fuse(updates, QKV_LAYOUT)  # [R,H]
    torch.testing.assert_close(param, expected, rtol=0, atol=COMPILED_BF16_NS_ATOL)


def test_fused_qkv_batches_same_shape_k_and_v_into_one_newton_schulz_call() -> None:
    _require_cuda()
    param = nn.Parameter(torch.zeros(24, 4, device="cuda"))
    optimizer = _dense_optimizer([param], qkv_layout=QKV_LAYOUT)
    matrices = torch.randn(3, 24, 4, device="cuda", dtype=torch.bfloat16)  # [K,R,H]
    calls: list[torch.Tensor] = []

    def record(stacked: torch.Tensor) -> torch.Tensor:
        calls.append(stacked.clone())
        return stacked * 2

    with patch.object(optimizer, "_dion2_orthogonalize", side_effect=record):
        actual = optimizer._dion2_orthogonalize_dense_batch(
            matrices, row_split=QKV_LAYOUT, part_lr_scales=(1.0, 0.5, 0.5)
        )

    logical = [_qkv_logical(matrix, QKV_LAYOUT) for matrix in matrices]
    assert [tuple(call.shape) for call in calls] == [(3, 16, 4), (6, 4, 4)]
    torch.testing.assert_close(calls[0], torch.stack([parts[0] for parts in logical]), rtol=0, atol=0)
    # Key and value share one call, interleaved per matrix: k0, v0, k1, v1, ...
    torch.testing.assert_close(calls[1], torch.stack([part for parts in logical for part in parts[1:]]), rtol=0, atol=0)
    expected = torch.stack([_qkv_fuse([2 * parts[0], parts[1], parts[2]], QKV_LAYOUT) for parts in logical])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fused_qkv_hyperball_preserves_three_logical_radii() -> None:
    _require_cuda()
    torch.manual_seed(82)
    initial = torch.randn(24, 4, device="cuda")  # [R,H]
    param = nn.Parameter(initial.clone())
    optimizer = _dense_optimizer([param], lr=0.03, weight_decay=9.0, dion2_hyperball=True, qkv_layout=QKV_LAYOUT)
    param.grad = torch.randn_like(param)

    optimizer.step()

    radii = torch.stack([part.norm() for part in _qkv_logical(initial, QKV_LAYOUT)])  # [3]
    torch.testing.assert_close(optimizer.state[param]["hyperball_radius"], radii, rtol=1e-6, atol=0)
    after = torch.stack([part.norm() for part in _qkv_logical(param.detach(), QKV_LAYOUT)])  # [3]
    torch.testing.assert_close(after, radii, rtol=1e-5, atol=0)
    assert not torch.equal(param.detach(), initial)


def test_fused_qkv_rejects_a_combined_hyperball_radius() -> None:
    _require_cuda()
    param = nn.Parameter(torch.randn(24, 4, device="cuda"))
    optimizer = _dense_optimizer([param], dion2_hyperball=True, qkv_layout=QKV_LAYOUT)
    optimizer.state[param]["hyperball_radius"] = param.detach().norm()
    param.grad = torch.randn_like(param)
    with pytest.raises(ValueError, match="legacy combined radius"):
        optimizer.step()


class _AttentionForQKVTest(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv_split_rows: tuple[int, int, int] = (8, 2, 2)
        self.qkv_proj: nn.Linear = nn.Linear(4, 24, bias=False)  # weight: [G*S,H]
        self.o_proj: nn.Linear = nn.Linear(16, 4, bias=False)


class _QKVModel(nn.Module):
    def __init__(self, group_rows: tuple[int, ...] = (8, 2, 2)) -> None:
        super().__init__()
        self.layers: nn.ModuleList = nn.ModuleList([_AttentionForQKVTest(), _AttentionForQKVTest()])
        for layer in self.layers:
            layer.qkv_split_rows = group_rows
        self.proj: nn.Linear = nn.Linear(4, 24, bias=False)  # same shape as qkv_proj, not fused QKV


def test_fused_qkv_weights_are_found_from_qkv_split_rows_and_batched_apart() -> None:
    _require_cuda()
    model = _QKVModel().cuda()
    optimizer = Dion2WithAuxAdamW(model.parameters(), use_distributed=False, split_fused_qkv=True)
    optimizer.categorize_params(model)
    for layer in model.layers:
        assert optimizer._dense_row_split(layer.qkv_proj.weight) == QKV_LAYOUT
        assert optimizer._dense_row_split(layer.o_proj.weight) is None
    assert optimizer._dense_row_split(model.proj.weight) is None
    for batch in optimizer._dion2_batches:
        assert len({optimizer._dense_row_split(p) for p in batch}) == 1

    disabled = Dion2WithAuxAdamW(model.parameters(), use_distributed=False)
    disabled.categorize_params(model)
    assert all(disabled._dense_row_split(layer.qkv_proj.weight) is None for layer in model.layers)


def test_fused_qkv_split_rejects_invalid_configuration() -> None:
    _require_cuda()
    param = nn.Parameter(torch.randn(24, 4, device="cuda"))
    with pytest.raises(ValueError, match="fraction=1.0"):
        Dion2WithAuxAdamW([param], use_distributed=False, split_fused_qkv=True, fraction=0.5)
    with pytest.raises(TypeError, match="split_fused_qkv"):
        Dion2WithAuxAdamW([param], use_distributed=False, split_fused_qkv=1)  # type: ignore[arg-type]

    no_qkv = nn.Sequential(nn.Linear(4, 8, bias=False), nn.Linear(8, 4, bias=False)).cuda()
    optimizer = Dion2WithAuxAdamW(no_qkv.parameters(), use_distributed=False, split_fused_qkv=True)
    with pytest.raises(ValueError, match="no DION2-routed fused QKV weight"):
        optimizer.categorize_params(no_qkv)

    mismatched = _QKVModel(group_rows=(5, 2, 2)).cuda()  # 24 rows is not a whole number of 9-row groups
    optimizer = Dion2WithAuxAdamW(mismatched.parameters(), use_distributed=False, split_fused_qkv=True)
    with pytest.raises(ValueError, match="whole number of KV groups"):
        optimizer.categorize_params(mismatched)



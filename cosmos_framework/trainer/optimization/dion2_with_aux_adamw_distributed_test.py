# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Four-GPU DTensor parity and regression tests for DION2."""

import datetime
import math
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch._inductor import config as inductor
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.multiprocessing.spawn import spawn

pytest.importorskip("transformer_engine")

from cosmos_framework.checkpoint.expert_layout import ExpertLayoutLoadPlanner
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.expert_layout import is_expert_weight
from cosmos_framework.parallelism.mesh import ParallelDims, fsdp_mesh
from cosmos_framework.parallelism.strategies.expert_parallel import expert_shard_placement_fn
from cosmos_framework.runtime.launch import set_torch_compile_options
from cosmos_framework.trainer.optimization import aux_optimizer_utils as aux
from cosmos_framework.trainer.optimization import dion2_with_aux_adamw as dion
from cosmos_framework.trainer.optimization.dion2_with_aux_adamw import (
    Dion2WithAuxAdamW,
    LogicalRowSplit,
)
from cosmos_framework.trainer.optimization.muon_with_aux_adamw import MuonWithAuxAdamW

WORLD_SIZE = 4
BF16_RTOL = 1.5e-2
# The parameters are FP32, but the pre-NS pack, the all-to-alls, and Newton-Schulz all
# run in BF16, so permit one BF16 quantization step near magnitude one when an update
# straddles a rounding boundary between the distributed and single-device paths.
BF16_ATOL = 2**-6


def _configure_optimizer(
    params: list[nn.Parameter],
    *,
    fraction: float = 1.0,
    max_megabatch_width: int = 1,
    split_expert_gate_up: bool = False,
    param_names: list[str] | None = None,
    dion2_allgather_redistribute: bool = False,
    dion2_allgather_intra_group_size: int = 1,
    dion2_hyperball: bool = False,
    dion2_hyperball_exact_lr_conversion: bool = False,
    qkv_layout: LogicalRowSplit | None = None,
) -> Dion2WithAuxAdamW:
    optimizer = Dion2WithAuxAdamW(
        params,
        lr=1e-2,
        muon_momentum=0.9,
        muon_lr_scale=0.2,
        ns_steps=3,
        weight_decay=0.1,
        fraction=fraction,
        use_distributed=True,
        max_dion2_megabatch_width=max_megabatch_width,
        dion2_allgather_redistribute=dion2_allgather_redistribute,
        dion2_allgather_intra_group_size=dion2_allgather_intra_group_size,
        split_expert_gate_up=split_expert_gate_up,
        dion2_hyperball=dion2_hyperball,
        dion2_hyperball_exact_lr_conversion=dion2_hyperball_exact_lr_conversion,
    )
    optimizer.dion2_params = list(params)
    names = param_names or [f"weight_{idx}" for idx in range(len(params))]
    optimizer.param_to_name = {param: name for param, name in zip(params, names)}
    optimizer._freeze_shared_expert_gate_up_params()
    if qkv_layout is not None:
        optimizer._dense_row_splits.update({id(param): qkv_layout for param in params})
    optimizer._freeze_hyperball_params()
    optimizer._param_group_map = {id(param): group for group in optimizer.param_groups for param in group["params"]}
    optimizer._setup_distributed_from_params()
    optimizer._create_dion2_batches()
    return optimizer


def _configure_adamw_optimizer(params: list[nn.Parameter]) -> Dion2WithAuxAdamW:
    optimizer = Dion2WithAuxAdamW(
        params,
        lr=1e-2,
        adam_betas=(0.9, 0.95),
        weight_decay=0.1,
        use_distributed=False,
    )
    optimizer.adamw_params = list(params)
    optimizer._adamw_param_ids = {id(param) for param in params}
    optimizer._param_group_map = {id(param): group for group in optimizer.param_groups for param in group["params"]}
    optimizer._initialize_optimizer_state()
    return optimizer


def _make_full_tensors(shapes: list[tuple[int, int]], device: torch.device, seed: int) -> list[torch.Tensor]:
    # FP32 throughout: the optimizer requires FP32 parameters, and under
    # MixedPrecisionPolicy(param_dtype=bfloat16, reduce_dtype=float32) the gradients it
    # sees are FP32 too.
    generator = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn(shape, generator=generator, device=device) for shape in shapes]  # [M,N]


def _run_parity_case(
    mesh: DeviceMesh,
    *,
    shapes: list[tuple[int, int]],
    shard_dim: int,
    steps: int = 2,
    gradless_after_first: int | None = None,
    always_gradless: int | None = None,
    seed: int = 0,
    max_megabatch_width: int = 1,
    dion2_allgather_redistribute: bool = False,
    dion2_allgather_intra_group_size: int = 1,
    split_expert_gate_up: bool = False,
    shared_gate_up_indices: set[int] | None = None,
    dion2_hyperball: bool = False,
    dion2_hyperball_exact_lr_conversion: bool = False,
    simulate_legacy_optimizer: bool = False,
    qkv_layout: LogicalRowSplit | None = None,
) -> None:
    device = torch.device("cuda", dist.get_rank())
    full_values = _make_full_tensors(shapes, device, seed)  # [M,N] each
    distributed_params = [
        nn.Parameter(distribute_tensor(value.clone(), mesh, [Shard(shard_dim)])) for value in full_values
    ]  # DTensor [M,N] each
    assert all(isinstance(param, DTensor) for param in distributed_params)
    reference_params = [nn.Parameter(value.clone()) for value in full_values]  # [M,N] each
    if shared_gate_up_indices is None:
        shared_gate_up_indices = set(range(len(shapes))) if split_expert_gate_up else set()
    param_names = [
        (
            f"layers.{idx}.mlp.shared_expert.gate_up_proj.weight"
            if idx in shared_gate_up_indices
            else f"layers.{idx}.mlp.proj.weight"
        )
        for idx in range(len(shapes))
    ]
    distributed_optimizer = _configure_optimizer(
        distributed_params,
        max_megabatch_width=max_megabatch_width,
        dion2_allgather_redistribute=dion2_allgather_redistribute,
        dion2_allgather_intra_group_size=dion2_allgather_intra_group_size,
        split_expert_gate_up=split_expert_gate_up,
        param_names=param_names,
        dion2_hyperball=dion2_hyperball,
        dion2_hyperball_exact_lr_conversion=dion2_hyperball_exact_lr_conversion,
        qkv_layout=qkv_layout,
    )
    reference_optimizer = _configure_optimizer(
        reference_params,
        max_megabatch_width=1,
        split_expert_gate_up=split_expert_gate_up,
        param_names=param_names,
        dion2_hyperball=dion2_hyperball,
        dion2_hyperball_exact_lr_conversion=dion2_hyperball_exact_lr_conversion,
        qkv_layout=qkv_layout,
    )
    if simulate_legacy_optimizer:
        assert not dion2_hyperball
        # Objects restored from checkpoints written before Hyperball support do
        # not carry any of its configuration or dense-batch caches.
        for attr in (
            "dion2_allgather_redistribute",
            "dion2_allgather_intra_group_size",
            "_intra_process_group",
            "_inter_process_group",
            "_effective_intra_group_size",
            "dion2_hyperball",
            "dion2_hyperball_exact_lr_conversion",
            "dion2_hyperball_skip_patterns",
            "_dion2_hyperball_skip_res",
            "hyperball_eps",
            "_hyperball_param_ids",
            "_hyperball_classification_frozen",
            "_hyperball_dense_batch_ids",
            "_dense_owner_radii",
        ):
            delattr(distributed_optimizer, attr)
    frozen_full: torch.Tensor | None = None
    frozen_momentum: torch.Tensor | None = None

    for step in range(steps):
        generator = torch.Generator(device=device).manual_seed(seed + 100 + step)
        for idx, (distributed_param, reference_param) in enumerate(zip(distributed_params, reference_params)):
            if always_gradless == idx or (gradless_after_first == idx and step > 0):
                distributed_param.grad = None
                reference_param.grad = None
                continue
            grad = torch.randn(shapes[idx], generator=generator, device=device)  # [M,N]
            distributed_param.grad = distribute_tensor(grad.clone(), mesh, [Shard(shard_dim)])  # DTensor [M,N]
            reference_param.grad = grad.clone()  # [M,N]
        distributed_optimizer.step()
        reference_optimizer.step()

        if gradless_after_first is not None and step == 0:
            frozen_full = distributed_params[gradless_after_first].full_tensor().clone()  # [M,N]
            frozen_momentum = (
                distributed_optimizer.state[distributed_params[gradless_after_first]]["momentum_buffer"]
                .full_tensor()
                .clone()
            )  # [M,N]

    for distributed_param in distributed_params:
        actual = distributed_param.full_tensor()  # [M,N]
        assert torch.isfinite(actual).all()
    for idx, (initial, distributed_param, reference_param) in enumerate(
        zip(full_values, distributed_params, reference_params)
    ):
        actual_delta = distributed_param.full_tensor() - initial  # [M,N]
        reference_delta = reference_param.detach() - initial  # [M,N]
        torch.testing.assert_close(actual_delta, reference_delta, rtol=BF16_RTOL, atol=BF16_ATOL)
        if dion2_hyperball:
            if qkv_layout is not None:

                def logical_norms(full: torch.Tensor) -> torch.Tensor:  # [R,H] -> [len(group_rows)]
                    grouped = full.float().reshape(qkv_layout.num_groups, qkv_layout.group_size, full.shape[-1])
                    return torch.stack([part.norm() for part in grouped.split(qkv_layout.group_rows, dim=1)])

                expected_radius = logical_norms(initial)
                actual_radius = logical_norms(distributed_param.full_tensor())
            elif split_expert_gate_up and idx in shared_gate_up_indices:
                expected_radius = initial.float().reshape(2, initial.shape[0] // 2, initial.shape[1]).norm(dim=(-2, -1))
                actual_full = distributed_param.full_tensor()
                actual_radius = actual_full.reshape(2, actual_full.shape[0] // 2, actual_full.shape[1]).norm(
                    dim=(-2, -1)
                )
            else:
                expected_radius = initial.float().norm()
                actual_radius = distributed_param.full_tensor().norm()
            torch.testing.assert_close(actual_radius, expected_radius, rtol=0, atol=2e-5)

    if gradless_after_first is not None:
        frozen_param = distributed_params[gradless_after_first]
        assert frozen_full is not None and frozen_momentum is not None
        assert torch.equal(frozen_param.full_tensor(), frozen_full)
        actual_momentum = distributed_optimizer.state[frozen_param]["momentum_buffer"].full_tensor()  # [M,N]
        assert torch.equal(actual_momentum, frozen_momentum)
    if always_gradless is not None:
        inert_param = distributed_params[always_gradless]
        assert torch.equal(inert_param.full_tensor(), full_values[always_gradless])
        inert_momentum = distributed_optimizer.state[inert_param]["momentum_buffer"].full_tensor()  # [M,N]
        assert torch.count_nonzero(inert_momentum).item() == 0


@torch.no_grad()
def _run_dense_mlp_block_case(mesh: DeviceMesh, shard_dim: int, *, refresh: bool, fp32_return: bool) -> None:
    """Check the projected weights after returning each logical update to uneven shards."""
    torch.manual_seed(17)
    net = nn.Module()
    gate_up = nn.Linear(8, 30, bias=False, device="cuda")
    down = nn.Linear(15, 8, bias=False, device="cuda")
    net.mlp = nn.ModuleDict({"gate_up_proj": gate_up, "down_proj": down})
    # Four shards split 30 gate/up rows as 8/8/8/6 and 15 down columns as 4/4/4/3, cutting five-neuron blocks.
    initial = [proj.weight.detach().clone() for proj in (gate_up, down)]  # [30,8], [8,15]
    for proj in (gate_up, down):
        proj.weight = nn.Parameter(distribute_tensor(proj.weight.detach(), mesh, [Shard(shard_dim)]))
    lr = 0.05
    opt = Dion2WithAuxAdamW(
        net.parameters(),
        lr=lr,
        weight_decay=0,
        split_expert_gate_up=True,
        dense_mlp_block_neurons=5,
        dion2_hyperball=True,
        hyperball_current_radius=refresh,
        hyperball_fp32_return=fp32_return,
        muon_momentum=0,
        nesterov=False,
        ns_steps=5,
        ns_coefficients="quintic",
    )
    opt.categorize_params(net)
    for scale in (1.0, 1.5):  # Separate current and initial radii on step two, including on the update owner.
        expected = []
        for p, axis, start in zip(net.parameters(), (0, 1), initial, strict=True):
            assert isinstance(p, DTensor)
            p.mul_(scale)
            weight = p.full_tensor()  # [30,8] or [8,15]
            grad = torch.zeros_like(weight)
            parts = []
            target = weight if refresh else start  # [30,8] or [8,15]
            for block, g, source in zip(
                weight.split(5, dim=axis), grad.split(5, dim=axis), target.split(5, dim=axis), strict=True
            ):
                # Newton-Schulz preserves a one-hot direction after normalization, giving an independent oracle.
                g[-1, -1] = 1
                radius = source.norm()  # []
                # Only the nonzero update entry is rounded on return. Projection still uses the FP32 radius.
                magnitude = radius if fp32_return else radius.bfloat16().float()  # []
                trial = block - lr * magnitude * g  # [5,8] or [8,5]
                parts.append(trial * (radius / trial.norm()))
            p.grad = distribute_tensor(grad, mesh, [Shard(shard_dim)])
            expected.append(torch.cat(parts, dim=axis))
        opt.step()
        for p, ref in zip(net.parameters(), expected, strict=True):
            assert isinstance(p, DTensor)
            torch.testing.assert_close(p.full_tensor(), ref, rtol=0, atol=2e-6)


def _run_empty_shard_case(
    mesh: DeviceMesh,
    *,
    rows: int,
    cols: int,
    seed: int,
    steps: int = 1,
    max_megabatch_width: int = 1,
) -> None:
    rank = dist.get_rank()
    device = torch.device("cuda", rank)
    full = _make_full_tensors([(rows, cols)], device, seed)[0]  # [M,N]
    param = nn.Parameter(distribute_tensor(full.clone(), mesh, [Shard(0)]))  # DTensor [M,N]
    reference = nn.Parameter(full.clone())  # [M,N]
    optimizer = _configure_optimizer([param], max_megabatch_width=max_megabatch_width)
    reference_optimizer = _configure_optimizer([reference])
    local_before = param.to_local().clone()  # [local_M,N]

    for step in range(steps):
        generator = torch.Generator(device=device).manual_seed(seed + step + 1)
        grad = torch.randn((rows, cols), generator=generator, device=device)  # [M,N]
        param.grad = distribute_tensor(grad.clone(), mesh, [Shard(0)])  # DTensor [M,N]
        reference.grad = grad.clone()  # [M,N]
        optimizer.step()
        reference_optimizer.step()

    local_after = param.to_local()  # [local_M,N]
    assert local_after.shape == local_before.shape
    assert torch.isfinite(local_after).all()
    if local_after.numel() == 0:
        assert torch.equal(local_after, local_before)
    else:
        assert not torch.equal(local_after, local_before)
    torch.testing.assert_close(param.full_tensor(), reference, rtol=BF16_RTOL, atol=BF16_ATOL)


def _run_adamw_empty_output_shard_case(mesh: DeviceMesh) -> None:
    """A trailing empty output shard must not suppress the preceding input projector."""
    rank = dist.get_rank()
    device = torch.device("cuda", rank)
    shapes = [(4096, 192), (2, 192)]
    full_values = _make_full_tensors(shapes, device, seed=90)  # [M,N] each
    distributed_params = [
        nn.Parameter(distribute_tensor(value.clone(), mesh, [Shard(0)])) for value in full_values
    ]  # DTensor [M,N] each
    reference_params = [nn.Parameter(value.clone()) for value in full_values]  # [M,N] each
    optimizer = _configure_adamw_optimizer(distributed_params)
    reference_optimizer = _configure_adamw_optimizer(reference_params)

    generator = torch.Generator(device=device).manual_seed(91)
    for shape, distributed_param, reference_param in zip(
        shapes,
        distributed_params,
        reference_params,
        strict=True,
    ):
        grad = torch.randn(shape, generator=generator, device=device)  # [M,N]
        distributed_param.grad = distribute_tensor(grad.clone(), mesh, [Shard(0)])  # DTensor [M,N]
        reference_param.grad = grad.clone()  # [M,N]

    optimizer.step()
    reference_optimizer.step()

    # With four ranks, the two-row output projection is empty on ranks 2 and 3,
    # while every rank owns 1024 rows of the input projector.
    if rank >= 2:
        assert distributed_params[0].to_local().shape == torch.Size([1024, 192])
        assert distributed_params[1].to_local().numel() == 0
    for distributed_param, reference_param in zip(distributed_params, reference_params, strict=True):
        torch.testing.assert_close(distributed_param.full_tensor(), reference_param, rtol=0, atol=2e-6)
        assert optimizer.state[distributed_param]["step"] == 1


def _run_stacked_hyperball_radius_state_case(mesh: DeviceMesh) -> None:
    """The per-expert radius must remain globally sharded checkpoint state."""
    device = torch.device("cuda", dist.get_rank())
    generator = torch.Generator(device=device).manual_seed(70)
    full = torch.randn((8, 4, 4), generator=generator, device=device)  # [E,M,N]
    # Give every expert a distinguishable radius so accidental replicated-state
    # handling cannot pass by coincidence.
    full.mul_(torch.arange(1, 9, device=device).view(-1, 1, 1))

    model = nn.Module()
    param = nn.Parameter(distribute_tensor(full.clone(), mesh, [Shard(0)]))  # DTensor [E,M,N]
    model.register_parameter("experts", param)
    optimizer = Dion2WithAuxAdamW(
        [param],
        lr=1e-2,
        use_distributed=True,
        dion2_hyperball=True,
    )
    optimizer.stacked_dion2_params = [param]
    optimizer.param_to_name = {param: "experts"}
    optimizer._param_group_map = {id(param): optimizer.param_groups[0]}
    optimizer._maybe_init_hyperball_radii()

    radius = optimizer.state[param]["hyperball_radius"]
    assert isinstance(radius, DTensor)
    assert radius.shape == torch.Size([8])
    assert radius.placements == param.placements
    expected = full.float().norm(dim=(-2, -1))  # [E]
    torch.testing.assert_close(radius.full_tensor(), expected, rtol=0, atol=0)

    # The custom loader must not strip DTensor metadata while preserving FP32.
    restored_param = nn.Parameter(distribute_tensor(full.clone(), mesh, [Shard(0)]))  # DTensor [E,M,N]
    restored = Dion2WithAuxAdamW(
        [restored_param],
        lr=1e-2,
        use_distributed=True,
        dion2_hyperball=True,
    )
    restored.stacked_dion2_params = [restored_param]
    restored.param_to_name = {restored_param: "experts"}
    restored._param_group_map = {id(restored_param): restored.param_groups[0]}
    restored.load_state_dict(optimizer.state_dict())
    restored_radius = restored.state[restored_param]["hyperball_radius"]
    assert isinstance(restored_radius, DTensor)
    assert restored_radius.shape == torch.Size([8])
    assert restored_radius.placements == restored_param.placements
    torch.testing.assert_close(restored_radius.full_tensor(), expected, rtol=0, atol=0)

    # This is the exact flattened optimizer-state interface used by the production
    # DCP wrapper. Its radius leaf must still be a shard-aware DTensor.
    flattened = get_optimizer_state_dict(
        model,
        optimizer,
        options=StateDictOptions(flatten_optimizer_state_dict=True),
    )
    radius_leaves = [value for key, value in flattened.items() if key.endswith(".hyperball_radius")]
    assert len(radius_leaves) == 1
    assert isinstance(radius_leaves[0], DTensor)
    assert radius_leaves[0].shape == torch.Size([8])
    assert radius_leaves[0].placements == param.placements


def _expert_parallel_model(
    values: list[torch.Tensor],
    dense: torch.Tensor,
    parallel_dims: ParallelDims | None,
) -> nn.Module:
    """MoE-style model: per-layer stacked gen experts plus one dense Linear.

    With ``parallel_dims``, experts are sharded like production expert parallelism
    (``ExpertParallel`` Shard(0) on the EP axis, then ``apply_fsdp``'s block unit puts
    them in an expert param group, Shard(2) on the expert-FSDP axis) and the dense
    Linear is FSDP-sharded on the dense mesh.
    """
    model = nn.Module()
    model.layers = nn.ModuleList()
    for layer in range(len(values) // 2):
        block = nn.Module()
        block.mlp_moe_gen = nn.Module()
        experts = nn.Module()
        for name, value in (("gate_up_proj", values[2 * layer]), ("down_proj", values[2 * layer + 1])):
            if parallel_dims is None:
                param = nn.Parameter(value.clone())  # [E,M,N]
            else:
                param = nn.Parameter(
                    distribute_tensor(value.clone(), parallel_dims.moe_mesh["ep"], [Shard(0)])
                )  # [E,M,N], local [E/ep,M,N]
            experts.register_parameter(name, param)
        block.mlp_moe_gen.experts = experts
        if parallel_dims is not None:
            fully_shard(
                block,
                mesh=fsdp_mesh(parallel_dims),
                shard_placement_fn=expert_shard_placement_fn([experts], parallel_dims.moe_mesh["dp_shard"]),
                reshard_after_forward=True,
            )
        model.layers.append(block)
    model.proj = nn.Linear(dense.shape[1], dense.shape[0], bias=False, device=dense.device)
    with torch.no_grad():
        model.proj.weight.copy_(dense)  # [M,N]
    if parallel_dims is not None:
        fully_shard(model.proj, mesh=parallel_dims.dp_shard_mesh, reshard_after_forward=True)
    return model


def _expert_parallel_optimizer(model: nn.Module, *, dion2_hyperball: bool = False) -> Dion2WithAuxAdamW:
    # The production 470B recipe's DION2 expert settings, with a small matrix budget.
    optimizer = Dion2WithAuxAdamW(
        list(model.parameters()),
        lr=1e-2,
        muon_momentum=0.9,
        muon_lr_scale=0.2,
        ns_steps=3,
        weight_decay=0.1,
        use_distributed=True,
        expert_param_keywords=("gate_up_proj", "down_proj"),
        split_expert_gate_up=True,
        batch_split_expert_ns=True,
        max_moe_expert_ns_matrices=9,
        dion2_allgather_redistribute=True,
        dion2_allgather_intra_group_size=32,
        dion2_hyperball=dion2_hyperball,
    )
    optimizer.categorize_params(model)
    return optimizer


def _run_expert_parallel_case(rank: int, *, dion2_hyperball: bool = False) -> None:
    """Row-sharded experts (EP=2 x expert FSDP=2) must match the unsharded DION2 update, also with Hyperball,
    whose per-expert norms then sum over the expert-FSDP group."""
    device = torch.device("cuda", rank)
    parallel_dims = ParallelDims(world_size=WORLD_SIZE, dp_shard=WORLD_SIZE, ep=2)
    parallel_dims.build_meshes(device_type="cuda")
    generator = torch.Generator(device=device).manual_seed(90)
    # E=6 gives three local experts per EP rank (odd matrix counts are padded); FSDP2
    # requires even dim-2 shards, so H=6 and I=4 split evenly over the expert-FSDP group.
    num_layers, num_experts, hidden, intermediate = 3, 6, 6, 4
    values: list[torch.Tensor] = []
    for _ in range(num_layers):
        values.append(
            torch.randn((num_experts, 2 * intermediate, hidden), generator=generator, device=device)
        )  # [E,2I,H]
        values.append(torch.randn((num_experts, hidden, intermediate), generator=generator, device=device))  # [E,H,I]
    dense = torch.randn((8, 4), generator=generator, device=device)  # [M,N]

    distributed_model = _expert_parallel_model(values, dense, parallel_dims)
    reference_model = _expert_parallel_model(values, dense, None)
    distributed_optimizer = _expert_parallel_optimizer(distributed_model, dion2_hyperball=dion2_hyperball)
    reference_optimizer = _expert_parallel_optimizer(reference_model, dion2_hyperball=dion2_hyperball)
    # E_local=3 redistributed over 2 ranks is 4.5 whole matrices per pair, so a budget of
    # 9 groups two layers per NS round.
    assert [len(batch) for batch in distributed_optimizer._moe_megabatches] == [2, 1]

    distributed_params = list(distributed_model.parameters())
    reference_params = list(reference_model.parameters())
    after_first: list[torch.Tensor] = []
    for step in range(2):
        for d_param, r_param in zip(distributed_params, reference_params, strict=True):
            grad = torch.randn(r_param.shape, generator=generator, device=device)  # [*parameter_shape]
            if step >= 1 and grad.ndim == 3:
                # Expert 1 gets no tokens; expert 0's gate_up gradient is zero only on the
                # first expert-FSDP input-feature chunk, so that expert remains active globally.
                grad[1].zero_()  # [M,N]
                if grad.shape[-2] == 2 * intermediate:
                    grad[0, :, : math.ceil(hidden / 2)].zero_()  # [2I,H/2]
            d_param.grad = distribute_tensor(
                grad.clone(), d_param.device_mesh, d_param.placements
            )  # [*parameter_shape]
            r_param.grad = grad.clone()  # [*parameter_shape]
        distributed_optimizer.step()
        reference_optimizer.step()
        if step == 0:
            after_first = [param.full_tensor().clone() for param in distributed_params]  # list of [*parameter_shape]

    initial = [*values, dense]
    names = [name for name, _ in reference_model.named_parameters()]
    for idx, (d_param, r_param) in enumerate(zip(distributed_params, reference_params, strict=True)):
        actual = d_param.full_tensor()  # [*parameter_shape]
        torch.testing.assert_close(
            actual - initial[idx], r_param.detach() - initial[idx], rtol=BF16_RTOL, atol=BF16_ATOL, msg=names[idx]
        )
        actual_momentum = distributed_optimizer.state[d_param]["momentum_buffer"]  # [*parameter_shape]
        assert isinstance(actual_momentum, DTensor) and actual_momentum.placements == d_param.placements
        torch.testing.assert_close(
            actual_momentum.full_tensor(),
            reference_optimizer.state[r_param]["momentum_buffer"],
            # Element-wise FP32 on both paths; only kernel fusion (FMA) may differ. A
            # frozen-instead-of-decayed row slice would be off by 10%.
            rtol=1e-5,
            atol=1e-6,
            msg=names[idx],
        )
        if actual.ndim == 3:
            assert torch.equal(actual[1], after_first[idx][1]), names[idx]
        if dion2_hyperball and actual.ndim == 3:
            radius = distributed_optimizer.state[d_param]["hyperball_radius"]  # [E] or [E,2]
            assert isinstance(radius, DTensor), names[idx]
            torch.testing.assert_close(
                radius.full_tensor(), reference_optimizer.state[r_param]["hyperball_radius"], msg=names[idx]
            )

    # Muon orthogonalizes whole local expert matrices only: it rejects row-sharded experts at setup.
    with pytest.raises(NotImplementedError, match="Use Dion2WithAuxAdamW"):
        muon_model = _expert_parallel_model(values, dense, parallel_dims)
        MuonWithAuxAdamW(
            list(muon_model.parameters()), expert_param_keywords=("gate_up_proj", "down_proj")
        ).categorize_params(muon_model)


def _full_state(model: nn.Module, optimizer: Dion2WithAuxAdamW) -> dict[str, object]:
    """Model and flattened optimizer state, every tensor gathered whole (DTensors via ``full_tensor``)."""
    flat = StateDictOptions(flatten_optimizer_state_dict=True)
    state: dict[str, object] = {f"model.{k}": v for k, v in get_model_state_dict(model).items()}
    state.update({f"optim.{k}": v for k, v in get_optimizer_state_dict(model, optimizer, options=flat).items()})
    return {
        key: (value.full_tensor() if isinstance(value, DTensor) else value).clone()
        if isinstance(value, torch.Tensor)
        else value
        for key, value in state.items()
    }


def _run_expert_parallel_reshard_case(rank: int, checkpoint_dir: Path) -> None:
    """A DCP checkpoint written at one EP degree restores exactly at another, DION2 momentum included.

    Saved at EP=2 x expert FSDP=2 (input-feature-sharded experts), then loaded at EP=4 (whole local experts) and
    without expert parallelism (unsharded). Each target's own initial weights and optimizer state
    are different, so only a correct reshard reproduces the saved values.
    """
    device = torch.device("cuda", rank)
    flat = StateDictOptions(flatten_optimizer_state_dict=True)
    generator = torch.Generator(device=device).manual_seed(91)
    num_layers, num_experts, hidden, intermediate = 2, 8, 6, 4  # E=8 divides EP=2 and EP=4

    def values(seed: int) -> tuple[list[torch.Tensor], torch.Tensor]:
        gen = torch.Generator(device=device).manual_seed(seed)
        experts: list[torch.Tensor] = []
        for _ in range(num_layers):
            experts.append(
                torch.randn((num_experts, 2 * intermediate, hidden), generator=gen, device=device)
            )  # [E,2I,H]
            experts.append(torch.randn((num_experts, hidden, intermediate), generator=gen, device=device))  # [E,H,I]
        return experts, torch.randn((8, 4), generator=gen, device=device)  # [M,N] dense

    def train_one_step(model: nn.Module, optimizer: Dion2WithAuxAdamW) -> None:
        for param in model.parameters():
            grad = torch.randn(param.shape, generator=generator, device=device)  # [*parameter_shape], same on all ranks
            param.grad = (
                distribute_tensor(grad, param.device_mesh, param.placements) if isinstance(param, DTensor) else grad
            )
        optimizer.step()

    source_dims = ParallelDims(world_size=WORLD_SIZE, dp_shard=WORLD_SIZE, ep=2)
    source_dims.build_meshes(device_type="cuda")
    source = _expert_parallel_model(*values(seed=1), source_dims)
    source_optimizer = _expert_parallel_optimizer(source)
    train_one_step(source, source_optimizer)
    expected = _full_state(source, source_optimizer)
    assert any(key.endswith("momentum_buffer") for key in expected)
    dcp.save(
        {
            "model": get_model_state_dict(source),
            "optim": get_optimizer_state_dict(source, source_optimizer, options=flat),
        },
        checkpoint_id=str(checkpoint_dir),
    )

    target_dims = ParallelDims(world_size=WORLD_SIZE, dp_shard=WORLD_SIZE, ep=4)
    target_dims.build_meshes(device_type="cuda")
    for dims in (target_dims, None):
        target = _expert_parallel_model(*values(seed=2), dims)
        target_optimizer = _expert_parallel_optimizer(target)
        train_one_step(target, target_optimizer)  # different state, to be overwritten by the load
        state = {
            "model": get_model_state_dict(target),
            "optim": get_optimizer_state_dict(target, target_optimizer, options=flat),
        }
        dcp.load(state, checkpoint_id=str(checkpoint_dir))
        set_model_state_dict(target, state["model"])
        set_optimizer_state_dict(target, target_optimizer, state["optim"], options=flat)
        restored = _full_state(target, target_optimizer)
        assert restored.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(restored[key], value, rtol=0, atol=0, msg=f"ep={dims and dims.ep}: {key}")
            else:
                assert restored[key] == value, key
    dist.barrier()


def _run_legacy_layout_expert_parallel_case(rank: int, checkpoint_dir: Path) -> None:
    """A legacy-layout DCP checkpoint restores exactly into expert-parallel weights, DION2 momentum included.

    Saved without expert parallelism with every expert weight and its optimizer state transposed into the
    legacy ``[E,H,2I]`` / ``[E,I,H]`` layout, then loaded through ``ExpertLayoutLoadPlanner`` at EP=2 x
    expert FSDP=2 and without expert parallelism. The targets start from different values, so only a
    correct transposed read reproduces the source.
    """
    device = torch.device("cuda", rank)
    flat = StateDictOptions(flatten_optimizer_state_dict=True)
    generator = torch.Generator(device=device).manual_seed(93)
    num_layers, num_experts, hidden, intermediate = 2, 8, 6, 4  # 2I != H, so the two layouts differ

    def values(seed: int) -> tuple[list[torch.Tensor], torch.Tensor]:
        gen = torch.Generator(device=device).manual_seed(seed)
        experts: list[torch.Tensor] = []
        for _ in range(num_layers):
            experts.append(
                torch.randn((num_experts, 2 * intermediate, hidden), generator=gen, device=device)
            )  # [E,2I,H]
            experts.append(torch.randn((num_experts, hidden, intermediate), generator=gen, device=device))  # [E,H,I]
        return experts, torch.randn((8, 4), generator=gen, device=device)  # [M,N] dense

    def train_one_step(model: nn.Module, optimizer: Dion2WithAuxAdamW) -> None:
        for param in model.parameters():
            grad = torch.randn(param.shape, generator=generator, device=device)  # [*parameter_shape], same on all ranks
            param.grad = (
                distribute_tensor(grad, param.device_mesh, param.placements) if isinstance(param, DTensor) else grad
            )
        optimizer.step()

    def to_legacy_layout(state: dict[str, object]) -> dict[str, object]:
        return {
            key: value.mT.contiguous() if isinstance(value, torch.Tensor) and is_expert_weight(key, value) else value
            for key, value in state.items()
        }

    source = _expert_parallel_model(*values(seed=1), None)
    source_optimizer = _expert_parallel_optimizer(source)
    train_one_step(source, source_optimizer)
    expected = _full_state(source, source_optimizer)
    legacy = {
        "model": to_legacy_layout(dict(get_model_state_dict(source))),
        "optim": to_legacy_layout(dict(get_optimizer_state_dict(source, source_optimizer, options=flat))),
    }
    transposed = [key for key, value in legacy["optim"].items() if isinstance(value, torch.Tensor) and value.ndim == 3]
    assert any(key.endswith("momentum_buffer") for key in transposed)
    assert legacy["model"]["layers.0.mlp_moe_gen.experts.gate_up_proj"].shape == (num_experts, hidden, 2 * intermediate)
    dcp.save(legacy, checkpoint_id=str(checkpoint_dir))

    target_dims = ParallelDims(world_size=WORLD_SIZE, dp_shard=WORLD_SIZE, ep=2)
    target_dims.build_meshes(device_type="cuda")
    for dims in (target_dims, None):
        target = _expert_parallel_model(*values(seed=2), dims)
        target_optimizer = _expert_parallel_optimizer(target)
        train_one_step(target, target_optimizer)  # different state, to be overwritten by the load
        state = {
            "model": get_model_state_dict(target),
            "optim": get_optimizer_state_dict(target, target_optimizer, options=flat),
        }
        dcp.load(state, checkpoint_id=str(checkpoint_dir), planner=ExpertLayoutLoadPlanner())
        set_model_state_dict(target, state["model"])
        set_optimizer_state_dict(target, target_optimizer, state["optim"], options=flat)
        restored = _full_state(target, target_optimizer)
        assert restored.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(restored[key], value, rtol=0, atol=0, msg=f"ep={dims and dims.ep}: {key}")
            else:
                assert restored[key] == value, key
    dist.barrier()


def _run_expert_parallel_hyperball_checkpoint_case(rank: int, checkpoint_dir: Path) -> None:
    """With EP == world size, Hyperball's expert radii are valid DTensors and survive a DCP round trip.

    The expert-FSDP axis then has one rank, so every local expert matrix is whole and Hyperball runs,
    but the weights still carry its Shard(2). The ``[E]`` (down_proj) and split ``[E,2]`` (gate_up_proj)
    radii must keep only the expert-axis shard and replicate the rest: a Shard(2) on them would fail DCP
    save planning. A target with different weights and radii must restore the saved radii exactly.
    """
    device = torch.device("cuda", rank)
    flat = StateDictOptions(flatten_optimizer_state_dict=True)
    num_experts, hidden, intermediate = 8, 6, 4  # E=8 divides EP=4
    dims = ParallelDims(world_size=WORLD_SIZE, dp_shard=WORLD_SIZE, ep=WORLD_SIZE)
    dims.build_meshes(device_type="cuda")

    def trained(seed: int) -> tuple[nn.Module, Dion2WithAuxAdamW]:
        gen = torch.Generator(device=device).manual_seed(seed)
        experts = [
            torch.randn((num_experts, 2 * intermediate, hidden), generator=gen, device=device),  # [E,2I,H]
            torch.randn((num_experts, hidden, intermediate), generator=gen, device=device),  # [E,H,I]
        ]
        model = _expert_parallel_model(experts, torch.randn((8, 4), generator=gen, device=device), dims)
        optimizer = _expert_parallel_optimizer(model, dion2_hyperball=True)
        for param in model.parameters():
            grad = torch.randn(param.shape, generator=gen, device=device)  # [*parameter_shape], same on all ranks
            param.grad = distribute_tensor(grad, param.device_mesh, param.placements)
        optimizer.step()  # initializes the radii
        return model, optimizer

    def expert_radii(model: nn.Module, optimizer: Dion2WithAuxAdamW) -> dict[str, DTensor]:
        radii: dict[str, DTensor] = {}
        for name, param in model.named_parameters():
            if param.ndim == 3:
                radius = optimizer.state[param]["hyperball_radius"]
                assert isinstance(radius, DTensor), name
                radii[name] = radius
        return radii

    source, source_optimizer = trained(seed=1)
    source_params = dict(source.named_parameters())
    saved = expert_radii(source, source_optimizer)
    assert {name.rsplit(".", 1)[-1]: tuple(radius.shape) for name, radius in saved.items()} == {
        "gate_up_proj": (num_experts, 2),
        "down_proj": (num_experts,),
    }
    for name, radius in saved.items():
        placements = source_params[name].placements
        assert Shard(2) in placements, name  # the one-rank expert-FSDP shard the radii must not copy
        assert radius.placements == tuple(
            placement if placement == Shard(0) else Replicate() for placement in placements
        ), name
    expected = {name: radius.full_tensor().clone() for name, radius in saved.items()}  # [E] or [E,2]
    dcp.save(
        {
            "model": get_model_state_dict(source),
            "optim": get_optimizer_state_dict(source, source_optimizer, options=flat),
        },
        checkpoint_id=str(checkpoint_dir),
    )

    target, target_optimizer = trained(seed=2)  # different weights, so different radii until the load
    state = {
        "model": get_model_state_dict(target),
        "optim": get_optimizer_state_dict(target, target_optimizer, options=flat),
    }
    dcp.load(state, checkpoint_id=str(checkpoint_dir))
    set_model_state_dict(target, state["model"])
    set_optimizer_state_dict(target, target_optimizer, state["optim"], options=flat)
    restored = expert_radii(target, target_optimizer)
    assert restored.keys() == expected.keys()
    for name, radius in restored.items():
        assert radius.placements == saved[name].placements, name
        torch.testing.assert_close(radius.full_tensor(), expected[name], rtol=0, atol=0, msg=name)
    dist.barrier()


def _distributed_worker(rank: int, world_size: int, rendezvous_uri: str, cache_root: str) -> None:
    # Uneven DTensor shards have different local shapes on different ranks. Isolate
    # persistent compiler artifacts so a cached rank-0 graph cannot be loaded by a
    # later rank or pytest invocation with an incompatible local shard shape.
    rank_cache = Path(cache_root) / f"rank{rank}"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(rank_cache)
    os.environ["TRITON_CACHE_DIR"] = str(rank_cache / "triton")

    # Match the production Dion2 experiment's compile settings for the collective
    # sharding, megabatch, and gradient-activity paths retained in this test.
    set_torch_compile_options(recompile_limit=100, use_duck_shape=False)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        init_method=rendezvous_uri,
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=180),
    )
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp_shard",))

        # Uneven row sharding through a partially filled W*K=8 megabatch. The
        # second step covers parameters that become gradless after carrying momentum;
        # another parameter is gradless for the entire run.
        _run_parity_case(
            mesh,
            shapes=[(5, 4)] * 5,
            shard_dim=0,
            gradless_after_first=2,
            always_gradless=1,
            seed=20,
            max_megabatch_width=2,
        )

        # Two-step AllGather + local slice redistribution must match the default
        # direct AllToAll path on uneven row shards and padded megabatches.
        _run_parity_case(
            mesh,
            shapes=[(5, 4)] * 5,
            shard_dim=0,
            steps=2,
            gradless_after_first=2,
            always_gradless=1,
            seed=20,
            max_megabatch_width=2,
            dion2_allgather_redistribute=True,
        )

        # 2-D hierarchical redistribution (intra-domain AllToAll + inter-domain AllGather
        # with slice-before-copy) must match on uneven row and column shards.
        _run_parity_case(
            mesh,
            shapes=[(5, 4)] * 5,
            shard_dim=0,
            steps=2,
            gradless_after_first=2,
            always_gradless=1,
            seed=20,
            max_megabatch_width=2,
            dion2_allgather_redistribute=True,
            dion2_allgather_intra_group_size=2,
        )
        _run_parity_case(
            mesh,
            shapes=[(5, 4)] * 5,
            shard_dim=1,
            steps=1,
            seed=30,
            max_megabatch_width=2,
            dion2_allgather_redistribute=True,
            dion2_allgather_intra_group_size=2,
        )
        # An intra_group_size that is a multiple of world_size (e.g. 32 on 4 GPUs)
        # clamps cleanly to world_size.
        _run_parity_case(
            mesh,
            shapes=[(5, 4)] * 5,
            shard_dim=0,
            steps=1,
            seed=20,
            max_megabatch_width=2,
            dion2_allgather_redistribute=True,
            dion2_allgather_intra_group_size=32,
        )

        # Fused QKV split into Q, K, V: three KV groups of 15 rows over four row shards
        # (4, 4, 4, 3) cut through groups and logical matrices; also column shards,
        # vanilla DION2 and Hyperball (three radii per parameter).
        qkv_layout = LogicalRowSplit(num_groups=3, group_rows=(3, 1, 1))
        for shard_dim, hyperball in ((0, False), (0, True), (1, True)):
            _run_parity_case(
                mesh,
                shapes=[(15, 6)] * 5,
                shard_dim=shard_dim,
                steps=2,
                seed=40,
                max_megabatch_width=2,
                dion2_hyperball=hyperball,
                qkv_layout=qkv_layout,
            )

        for shard_dim in (0, 1):
            _run_dense_mlp_block_case(mesh, shard_dim, refresh=True, fp32_return=True)
        _run_dense_mlp_block_case(mesh, 0, refresh=True, fp32_return=False)
        _run_dense_mlp_block_case(mesh, 0, refresh=False, fp32_return=True)

        # A distributed optimizer restored from code predating Hyperball lacks
        # the new feature flags and caches but must retain vanilla-DION2 parity.
        _run_parity_case(
            mesh,
            shapes=[(5, 4)] * 5,
            shard_dim=0,
            steps=1,
            seed=21,
            max_megabatch_width=2,
            simulate_legacy_optimizer=True,
        )

        # Shared-expert fused gate/up matrices are reconstructed before being
        # split into independent logical halves for NS, including padded slots.
        _run_parity_case(
            mesh,
            shapes=[(10, 4)] * 5,
            shard_dim=0,
            steps=1,
            seed=35,
            max_megabatch_width=2,
            split_expert_gate_up=True,
        )

        # Exercise both dense batch types in one optimizer step: shared fused
        # gate/up matrices are split, while ordinary matrices of the exact same
        # physical shape retain the standard fused NS and LR scaling behavior.
        _run_parity_case(
            mesh,
            shapes=[(10, 4)] * 5,
            shard_dim=0,
            steps=1,
            seed=36,
            max_megabatch_width=2,
            split_expert_gate_up=True,
            shared_gate_up_indices={0, 2, 4},
        )

        # Split shared-expert gate/up weights carry two independent Hyperball
        # radii even when an uneven row shard crosses the logical-half boundary.
        _run_parity_case(
            mesh,
            shapes=[(10, 4)] * 5,
            shard_dim=0,
            steps=1,
            seed=37,
            max_megabatch_width=2,
            split_expert_gate_up=True,
            dion2_hyperball=True,
        )

        # Hyperball uses complete-matrix update normalization on each DION2 owner
        # and one batched global-norm retraction after the sharded trial updates.
        _run_parity_case(
            mesh,
            shapes=[(5, 4)] * 5,
            shard_dim=0,
            steps=2,
            gradless_after_first=2,
            seed=25,
            max_megabatch_width=2,
            dion2_hyperball=True,
        )

        _run_stacked_hyperball_radius_state_case(mesh)

        _run_parity_case(
            mesh,
            shapes=[(5, 4)] * 4,
            shard_dim=1,
            steps=1,
            seed=27,
            dion2_hyperball=True,
            dion2_hyperball_exact_lr_conversion=True,
        )

        # Column sharding uses the same full-matrix shape and K=2 NS graph as the
        # row-sharded case; one step is sufficient to validate the alternate placement.
        _run_parity_case(
            mesh,
            shapes=[(5, 4)] * 5,
            shard_dim=1,
            steps=1,
            seed=30,
            max_megabatch_width=2,
        )

        # Rows fewer than ranks produce empty local shards.
        _run_empty_shard_case(mesh, rows=2, cols=4, seed=40, max_megabatch_width=2)
        _run_adamw_empty_output_shard_case(mesh)

        device = torch.device("cuda", rank)
        full = _make_full_tensors([(16, 16)], device, 80)[0]  # [M,N]
        fractional_param = nn.Parameter(distribute_tensor(full.clone(), mesh, [Shard(0)]))  # DTensor [M,N]
        fractional_optimizer = _configure_optimizer([fractional_param], fraction=0.5)
        fractional_param.grad = distribute_tensor(full.clone(), mesh, [Shard(0)])  # DTensor [M,N]
        with pytest.raises(NotImplementedError, match="fraction=1.0"):
            fractional_optimizer.step()

        row_param = nn.Parameter(distribute_tensor(full.clone(), mesh, [Shard(0)]))  # DTensor [M,N]
        col_param = nn.Parameter(distribute_tensor(full.clone(), mesh, [Shard(1)]))  # DTensor [M,N]
        heterogeneous = Dion2WithAuxAdamW([row_param, col_param], use_distributed=True)
        heterogeneous.dion2_params = [row_param, col_param]
        heterogeneous.param_to_name = {row_param: "row", col_param: "col"}
        with pytest.raises(NotImplementedError, match="Heterogeneous sharding"):
            heterogeneous._setup_distributed_from_params()

        with pytest.raises(ValueError, match="dion2_allgather_intra_group_size"):
            _configure_optimizer(
                [row_param],
                dion2_allgather_redistribute=True,
                dion2_allgather_intra_group_size=3,
            )
        # Row-sharded EP experts must follow the full optimizer update and state contract, with and without Hyperball.
        _run_expert_parallel_case(rank)
        _run_expert_parallel_case(rank, dion2_hyperball=True)
        # With EP == world size, Hyperball runs on whole local experts; its radii must checkpoint.
        _run_expert_parallel_hyperball_checkpoint_case(rank, Path(cache_root).parent / "ep_hyperball_checkpoint")
        # ... and their checkpoints must restore at another EP degree.
        _run_expert_parallel_reshard_case(rank, Path(cache_root).parent / "ep_reshard_checkpoint")
        # ... and legacy-layout checkpoints must restore into expert-parallel weights.
        _run_legacy_layout_expert_parallel_case(rank, Path(cache_root).parent / "ep_legacy_layout_checkpoint")
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.serial
def test_dion2_four_gpu_distributed_parity_and_edge_cases(tmp_path: Path) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < WORLD_SIZE:
        pytest.skip("requires at least four CUDA devices")
    spawn(
        _distributed_worker,
        args=(
            WORLD_SIZE,
            (tmp_path / "four_gpu_rendezvous").as_uri(),
            str(tmp_path / "torchinductor"),
        ),
        nprocs=WORLD_SIZE,
        join=True,
    )


def _bitwise_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Check finite values including signed zero and the last mantissa bit."""
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and bool(torch.isfinite(left).all())
        and bool(torch.isfinite(right).all())
        and torch.equal(
            left.contiguous().reshape(-1).view(torch.uint8), right.contiguous().reshape(-1).view(torch.uint8)
        )
    )


@torch.no_grad()
def _run_deterministic_hsdp_case(mesh: DeviceMesh) -> None:
    """Compare only equal shard coordinates, including delayed dense and inactive expert updates."""
    replicas = mesh.get_group("dp_replicate")
    shards = mesh.size(1)
    torch.manual_seed(73)

    class SplitQKV(nn.Module):
        qkv_split_rows: tuple[int, ...] = (4, 2, 2)

    net = SplitQKV()
    net.qkv_proj = nn.Linear(8, 16, bias=False, device="cuda")  # [2*(4+2+2),8]
    net.proj = nn.Linear(8, 9, bias=False, device="cuda")  # [9,8], uneven over two shards
    net.down_proj = nn.Parameter(torch.randn(4, 8, 6, device="cuda"))  # [E,H,I]
    # Row-sharded over dp_shard and replicated over dp_replicate: its norms sum partials across ranks.
    net.row_experts = nn.Parameter(torch.randn(2, 8, 6, device="cuda"))  # [E,M,N]
    for module in net.modules():
        for name, param in module.named_parameters(recurse=False):
            shard = Shard(1) if name == "row_experts" else Shard(0)
            sharded = distribute_tensor(param.detach(), mesh, [Replicate(), shard])  # [*parameter_shape]
            module.register_parameter(name, nn.Parameter(sharded))
    opt = Dion2WithAuxAdamW(
        net.parameters(),
        lr=0.01,
        weight_decay=0.0,
        ns_coefficients="quintic",
        deterministic_reductions=True,
        dion2_hyperball=True,
        split_fused_qkv=True,
        expert_param_keywords=("down_proj", "row_experts"),
        dion2_allgather_redistribute=True,
        dion2_allgather_intra_group_size=1,
    )
    opt.categorize_params(net)
    # A different graph history on one replica must not change the target update.
    if mesh.get_local_rank("dp_replicate"):
        aux.zeropower_via_newtonschulz_quintic(torch.ones(3, 8, 6, device="cuda"), deterministic=True)

    params = {name: p for name, p in net.named_parameters() if isinstance(p, DTensor)}
    assert set(params) == {"down_proj", "proj.weight", "qkv_proj.weight", "row_experts"}
    assert (opt._expert_row_shard_spec(params["row_experts"]) is not None) == (shards > 1)
    errors: list[str] = []
    for step in range(2):
        before = {name: p.to_local().clone() for name, p in params.items()}  # local shards
        for name, p in params.items():
            grad = torch.randn(p.shape, device="cuda")  # [*parameter_shape]
            if name == "down_proj":
                grad[0].zero_()  # [H,I], inactive only on the first shard
            if name == "proj.weight" and step == 0:
                p.grad = None
            else:
                p.grad = distribute_tensor(grad, mesh, p.placements)
        with patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather:
            opt.step()
        # FP32 vector gathers initialize the radii once and retract the active weights every step.
        norm_calls = [call for call in gather.call_args_list if call.args[1].ndim == 1]
        expected_sizes = ([4, 3] if step == 0 else [4]) if shards > 1 else []
        if [call.args[1].numel() for call in norm_calls] != expected_sizes:
            errors.append(f"step {step}: unexpected norm gathers {len(norm_calls)}")
        for name, p in params.items():
            local = p.to_local()  # local shard
            if name == "proj.weight" and _bitwise_equal(before[name], local) != (step == 0):
                errors.append(f"step {step}: delayed update")
            if (
                name == "down_proj"
                and mesh.get_local_rank("dp_shard") == 0
                and not _bitwise_equal(before[name][0], local[0])
            ):
                errors.append(f"step {step}: inactive expert changed")
            for key, value in (
                ("weight", p),
                ("momentum", opt.state[p]["momentum_buffer"]),
                ("radius", opt.state[p]["hyperball_radius"]),
            ):
                shard = value.to_local() if isinstance(value, DTensor) else value
                ref = shard.contiguous().clone()
                dist.broadcast(ref, group=replicas, group_src=0)
                if not _bitwise_equal(shard, ref):
                    errors.append(f"step {step}: {name}.{key}")
    # Finish all collectives before surfacing a rank-local error.
    reports: list[list[str] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(reports, errors)
    assert not any(reports), reports


def _deterministic_hsdp_worker(rank: int, root: str) -> None:
    from torch._inductor.codegen.multi_kernel import MultiKernelCall
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    cache = Path(root) / f"rank{rank}"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "inductor")
    os.environ["TRITON_CACHE_DIR"] = str(cache / "triton")
    set_torch_compile_options(recompile_limit=100, use_duck_shape=False)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=(Path(root) / "rendezvous").as_uri(), rank=rank, world_size=WORLD_SIZE)
    try:
        required = {
            "deterministic": True,
            "dynamic_scale_rblock": False,
            "max_autotune": False,
            "max_autotune_pointwise": False,
            "max_autotune_gemm": False,
            "coordinate_descent_tuning": False,
            "combo_kernels_autotune": 0,
            "benchmark_combo_kernel": False,
            "triton.autotune_pointwise": False,
            "triton.autotune_cublasLt": False,
            "triton.multi_kernel": 0,
            "benchmark_fusion": False,
        }
        outer = {key: (1 if type(value) is int else not value) for key, value in required.items()}
        observed: list[dict[str, object]] = []

        def record_mode(_graph: torch.fx.Graph) -> None:
            config = inductor.get_config_copy()
            observed.append({key: config[key] for key in required})

        # Give different replicas opposite timing preferences if a tuner ever runs.
        timings = (float(i if rank < 2 else 10000 - i) for i in range(1, 10000))
        with (
            inductor.patch({**outer, "pre_grad_custom_pass": record_mode}),
            patch.object(CachingAutotuner, "bench", side_effect=timings) as bench,
            patch.object(MultiKernelCall, "benchmark_sub_kernels") as multi,
            patch.object(aux, "_deterministic_reduction", wraps=aux._deterministic_reduction) as kernels,
            patch.object(dion, "_deterministic_reduction", wraps=dion._deterministic_reduction) as writeback,
        ):
            for shape in ((2, 2), (4, 1)):
                _run_deterministic_hsdp_case(
                    init_device_mesh("cuda", shape, mesh_dim_names=("dp_replicate", "dp_shard"))
                )
            config = inductor.get_config_copy()
            assert {key: config[key] for key in required} == outer
        bench.assert_not_called()
        multi.assert_not_called()
        assert {call.args[0] for call in kernels.call_args_list + writeback.call_args_list} == {
            aux._compute_pre_ns_update_impl,
            aux._compute_pre_ns_updates_and_pack_impl,
            aux._quintic_impl,
            dion._apply_dion2_distributed_updates_impl,
            aux._compute_pre_ns_update_moe_expert_impl,
            aux._apply_stacked_expert_updates,
        }
        assert observed and all(options == required for options in observed), observed
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.serial
def test_dion2_deterministic_hsdp(tmp_path: Path) -> None:
    """Exercise all six selective graphs with cold, rank-private compiler caches."""
    if torch.cuda.device_count() < WORLD_SIZE:
        pytest.skip("requires at least four CUDA devices")
    spawn(_deterministic_hsdp_worker, args=(str(tmp_path),), nprocs=WORLD_SIZE, join=True)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Stacked-expert orthogonalization under expert parallelism + expert FSDP, on CPU/gloo.

Expert parallelism shards each stacked expert parameter on dim 0 (experts) across the EP
mesh axis, then ``apply_fsdp`` FSDP-shards it on dim 2 (the input features of the
output-first ``[E, out, in]`` weights) across the expert-FSDP axis (an expert param group
of the block's FSDP unit), so each rank holds an input-feature slice of its experts.
These tests build that exact layout with the production ``ParallelDims`` mesh and the
same ``fully_shard`` call and placement function, run the
stacked-expert step with row-shard support, and compare against the communication-free
local path run on the unsharded tensors.
"""

import math
import os
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from cosmos_framework.parallelism.mesh import ParallelDims, fsdp_mesh
from cosmos_framework.parallelism.strategies.expert_parallel import expert_shard_placement_fn
from cosmos_framework.runtime.launch.process import set_torch_compile_options
from cosmos_framework.trainer.optimization import aux_optimizer_utils
from cosmos_framework.trainer.optimization.aux_optimizer_utils import (
    ExpertRowShardSpec,
    create_moe_megabatches,
    expert_axis_shards,
    expert_row_shard_spec,
    pair_moe_gate_up_down_params,
    step_stacked_expert_params,
)

WORLD_SIZE = 4
# Pre-NS packing and Newton-Schulz run in BF16 on both paths, but on differently
# composed batches, so allow one BF16 rounding step near magnitude one.
BF16_RTOL = 1.5e-2
BF16_ATOL = 2**-6
# Relative norm error of each parameter's whole update against the local path: BF16
# Newton-Schulz noise stays below 0.02, while scaling the LR of column-sharded gate_up by its
# local columns (HIDDEN / 2) instead of the logical HIDDEN gives about 0.15.
UPDATE_RTOL = 0.05
NUM_EXPERTS = 6  # three local experts per EP rank at ep=2: an odd matrix count needs padding
# Expert FSDP shards the input-feature dim (2) of the output-first weights; FSDP2 requires
# those shards to be even, so H and I divide by the shard group.
HIDDEN = 6  # gate_up input features, split 3 + 3 over a two-rank shard group
INTERMEDIATE = 4  # down input features, split 2 + 2
NUM_LAYERS = 3
LR = 1e-2
WEIGHT_DECAY = 0.1


def _adjusted_lr(matrix_shape: tuple[int, ...], base_lr: float | torch.Tensor) -> float | torch.Tensor:
    return base_lr * 0.2 * math.sqrt(max(matrix_shape[:2]))


def _layer_names(num_layers: int) -> list[str]:
    names: list[str] = []
    for layer in range(num_layers):
        names.append(f"layers.{layer}.mlp_moe_gen.experts.gate_up_proj")
        names.append(f"layers.{layer}.mlp_moe_gen.experts.down_proj")
    return names


def _full_values(num_layers: int, seed: int, num_experts: int = NUM_EXPERTS) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    values: list[torch.Tensor] = []
    for _ in range(num_layers):
        values.append(torch.randn((num_experts, 2 * INTERMEDIATE, HIDDEN), generator=generator))  # [E,2I,H]
        values.append(torch.randn((num_experts, HIDDEN, INTERMEDIATE), generator=generator))  # [E,H,I]
    return values


def _expert_parallel_params(values: list[torch.Tensor], parallel_dims: ParallelDims) -> list[nn.Parameter]:
    """Shard like ``ExpertParallel._partition_fn`` then ``apply_fsdp``'s block unit with its expert param group."""
    module = nn.Module()
    for idx, value in enumerate(values):
        param = nn.Parameter(distribute_tensor(value.clone(), parallel_dims.moe_mesh["ep"], [Shard(0)]))
        module.register_parameter(f"p{idx}", param)
    block = nn.Module()
    block.mlp_moe_gen = nn.Module()
    block.mlp_moe_gen.experts = module
    fully_shard(
        block,
        mesh=fsdp_mesh(parallel_dims),
        shard_placement_fn=expert_shard_placement_fn([module], parallel_dims.moe_mesh["dp_shard"]),
        reshard_after_forward=True,
    )
    params = [getattr(module, f"p{idx}") for idx in range(len(values))]
    for param, value in zip(params, values, strict=True):
        assert isinstance(param, DTensor)
        assert param.placements == (Shard(2), Shard(0))
        # The FSDP layout must be the plain (dim-2, dim-0) chunking the redistribution assumes.
        expected = distribute_tensor(value, param.device_mesh, param.placements).to_local()
        torch.testing.assert_close(param.to_local(), expected, rtol=0, atol=0)
    return params


def _step_grads(step: int, values: list[torch.Tensor], seed: int, row_chunk: int) -> list[torch.Tensor]:
    """Random gradients, with routing-like zero patterns from the second step on.

    From step 1, expert 1 receives no tokens anywhere (exactly zero gradient), and
    expert 0's gate_up gradient is zero only in the first input-feature chunk -- the
    slice one rank of the shard group holds -- so that expert is still active globally.
    """
    generator = torch.Generator().manual_seed(seed + 100 + step)
    grads = [torch.randn(value.shape, generator=generator) for value in values]
    if step >= 1:
        for idx, grad in enumerate(grads):
            grad[1].zero_()
            if idx % 2 == 0:  # gate_up
                grad[0, :, :row_chunk].zero_()
    return grads


@torch.no_grad()  # Optimizer.step() runs the helper under no_grad; its updates are in place.
def _run_step(
    params: list[nn.Parameter],
    names: list[str],
    state: dict,
    *,
    row_shard_spec_for: Callable[[nn.Parameter], ExpertRowShardSpec | None] | None,
    split_pairs: bool,
    megabatch_layers: list[list[int]] | None,
) -> None:
    param_to_name = dict(zip(params, names, strict=True))
    pairs = pair_moe_gate_up_down_params(params, param_to_name) if split_pairs else []
    megabatches = None
    if megabatch_layers is not None:
        megabatches = [[pairs[layer] for layer in batch] for batch in megabatch_layers]
    step_stacked_expert_params(
        params,
        pairs,
        {id(param) for pair in pairs for param in pair},
        optimizer_state=state,
        param_to_name=param_to_name,
        param_to_master={},
        master_weights=False,
        momentum=0.9,
        nesterov=True,
        ns_steps=3,
        batch_split_expert_ns=True,
        base_lr_for=lambda p: LR,
        weight_decay_for=lambda p: WEIGHT_DECAY,
        adjusted_lr_for=_adjusted_lr,
        moe_megabatches=megabatches,
        row_shard_spec_for=row_shard_spec_for,
    )


def _run_parity_case(
    ep: int,
    *,
    split_pairs: bool,
    megabatch_layers: list[list[int]] | None,
    seed: int,
    num_experts: int = NUM_EXPERTS,
) -> None:
    parallel_dims = ParallelDims(world_size=dist.get_world_size(), dp_shard=dist.get_world_size(), ep=ep)
    parallel_dims.build_meshes(device_type="cpu")
    names = _layer_names(NUM_LAYERS)
    values = _full_values(NUM_LAYERS, seed, num_experts)
    distributed = _expert_parallel_params(values, parallel_dims)
    reference = [nn.Parameter(value.clone()) for value in values]
    specs: dict[int, ExpertRowShardSpec | None] = {}

    def spec_for(p: nn.Parameter) -> ExpertRowShardSpec | None:
        if id(p) not in specs:
            specs[id(p)] = expert_row_shard_spec(p)
        return specs[id(p)]

    row_group = parallel_dims.dp_shard_with_ep
    assert (spec_for(distributed[0]) is None) == (row_group == 1)
    row_chunk = math.ceil(HIDDEN / row_group)
    distributed_state: dict = {}
    reference_state: dict = {}
    after_first: list[torch.Tensor] = []
    for step in range(2):
        grads = _step_grads(step, values, seed, row_chunk)
        for d_param, r_param, grad in zip(distributed, reference, grads, strict=True):
            d_param.grad = distribute_tensor(grad.clone(), d_param.device_mesh, d_param.placements)
            r_param.grad = grad.clone()
        _run_step(
            distributed,
            names,
            distributed_state,
            row_shard_spec_for=spec_for,
            split_pairs=split_pairs,
            megabatch_layers=megabatch_layers,
        )
        _run_step(
            reference,
            names,
            reference_state,
            row_shard_spec_for=None,
            split_pairs=split_pairs,
            megabatch_layers=megabatch_layers,
        )
        if step == 0:
            after_first = [param.full_tensor().clone() for param in distributed]

    for idx, (d_param, r_param, value) in enumerate(zip(distributed, reference, values, strict=True)):
        actual = d_param.full_tensor()
        update, expected_update = actual - value, r_param.detach() - value
        torch.testing.assert_close(update, expected_update, rtol=BF16_RTOL, atol=BF16_ATOL)
        # The updates are far smaller than BF16_ATOL, so the check above cannot see a wrong
        # LR scale (e.g. local instead of logical gate_up columns); compare each update to its size.
        error = torch.linalg.vector_norm(update - expected_update) / torch.linalg.vector_norm(expected_update)
        assert error < UPDATE_RTOL, (names[idx], error.item())
        # Momentum is element-wise FP32 on both paths; only kernel fusion (FMA) may
        # differ. A slice with an all-zero gradient (expert 0's first gate_up
        # chunk) that froze its momentum while the other slices of the same expert
        # decayed would be off by 10%, far outside this tolerance.
        actual_momentum = distributed_state[d_param]["momentum_buffer"].full_tensor()
        torch.testing.assert_close(actual_momentum, reference_state[r_param]["momentum_buffer"], rtol=1e-5, atol=1e-6)
        # Expert 1 got no tokens in the second step: weight and momentum stay frozen.
        assert torch.equal(actual[1], after_first[idx][1])


def _run_megabatch_plan_case() -> None:
    parallel_dims = ParallelDims(world_size=dist.get_world_size(), dp_shard=dist.get_world_size(), ep=2)
    parallel_dims.build_meshes(device_type="cpu")
    values = _full_values(4, seed=5)
    params = _expert_parallel_params(values, parallel_dims)
    pairs = pair_moe_gate_up_down_params(params, dict(zip(params, _layer_names(4), strict=True)))
    spec = expert_row_shard_spec(params[0])
    assert spec is not None and spec.group_size == 2 and spec.expert_shards == 2 and spec.shard_dim == 2
    # E_local = 6 / 2 = 3 experts per rank, redistributed over 2 ranks: 3 * 3 / 2 = 4.5
    # whole matrices per rank per pair, so a budget of 9 fits K = 9 * 2 // 9 = 2 pairs.
    plan = create_moe_megabatches(pairs, 1, 9, row_shard_spec_for=expert_row_shard_spec)
    assert [len(batch) for batch in plan] == [2, 2]
    # Without the row-shard lookup the matrices count as whole: E_local = 3 still comes from
    # the expert axis, whatever world size the caller passes, so K = 9 // 9 = 1.
    for world_size in (1, 4):
        assert [len(batch) for batch in create_moe_megabatches(pairs, world_size, 9)] == [1, 1, 1, 1]

    # EP = world_size: the expert-FSDP axis has size 1, so there is no row-shard group, but each
    # rank still holds only E_local = 8 / 4 = 2 experts and a budget of 24 fits K = 24 // 6 = 4
    # pairs. DION2 passes its dense FSDP shard size, e.g. 2 under HSDP with dp_shard=2 and
    # dp_replicate=2, or 1 when only stacked experts are selected; neither may change the plan.
    parallel_dims = ParallelDims(world_size=dist.get_world_size(), dp_shard=dist.get_world_size(), ep=4)
    parallel_dims.build_meshes(device_type="cpu")
    params = _expert_parallel_params(_full_values(4, seed=7, num_experts=8), parallel_dims)
    pairs = pair_moe_gate_up_down_params(params, dict(zip(params, _layer_names(4), strict=True)))
    assert expert_row_shard_spec(params[0]) is None and expert_axis_shards(params[0]) == 4
    for world_size in (2, 1):
        plan = create_moe_megabatches(pairs, world_size, 24, row_shard_spec_for=expert_row_shard_spec)
        assert [len(batch) for batch in plan] == [4], world_size


def _run_opt_out_rejects_row_sharding_case() -> None:
    """Callers that do not opt in (e.g. Muon) keep the original expert-axis-only contract."""
    parallel_dims = ParallelDims(world_size=dist.get_world_size(), dp_shard=dist.get_world_size(), ep=2)
    parallel_dims.build_meshes(device_type="cpu")
    values = _full_values(1, seed=6)
    params = _expert_parallel_params(values, parallel_dims)
    for param, value in zip(params, values, strict=True):
        param.grad = distribute_tensor(torch.ones_like(value), param.device_mesh, param.placements)
    with pytest.raises(NotImplementedError, match="requires sharding on the expert"):
        _run_step(params, _layer_names(1), {}, row_shard_spec_for=None, split_pairs=True, megabatch_layers=None)


def _run_dim1_pairs_rejected_case() -> None:
    """A dim-1 expert-FSDP shard would split gate_up between its gate and up rows."""
    parallel_dims = ParallelDims(world_size=dist.get_world_size(), dp_shard=dist.get_world_size(), ep=2)
    parallel_dims.build_meshes(device_type="cpu")
    values = _full_values(1, seed=7)
    mesh = parallel_dims.moe_mesh
    params = [nn.Parameter(distribute_tensor(value.clone(), mesh, [Shard(1), Shard(0)])) for value in values]
    for param, value in zip(params, values, strict=True):
        param.grad = distribute_tensor(torch.ones_like(value), param.device_mesh, param.placements)
    spec = expert_row_shard_spec(params[0])
    assert spec is not None and spec.shard_dim == 1
    with pytest.raises(NotImplementedError, match="input-feature dim"):
        _run_step(
            params,
            _layer_names(1),
            {},
            row_shard_spec_for=expert_row_shard_spec,
            split_pairs=True,
            megabatch_layers=None,
        )


def _run_hyperball_norms_batched_case() -> None:
    """A batch of row-sharded matrices takes its Hyperball norms in one reduction per phase, not one per matrix."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    generator = torch.Generator().manual_seed(8)
    shape = (2, 4, 2 * world_size)  # [E,M,N]; each rank holds two input features of every matrix
    full_targets = [torch.randn(shape, generator=generator) for _ in range(2)]  # [E,M,N] each
    full_orthos = [torch.randn(shape, generator=generator) for _ in range(2)]  # [E,M,N] each
    actives = [torch.tensor([True, False]), torch.tensor([True, True])]  # [E] each
    common = dict(
        wd_factors=torch.tensor([1e-3, 2e-3]),  # [N_mat]
        neg_adjusted_lrs=torch.tensor([-1e-2, -2e-2]),  # [N_mat]
        hyperball_radii=torch.stack([target.norm(dim=(-2, -1)) for target in full_targets]),  # [N_mat,E]
        hyperball_enabled=torch.tensor([True, False]).view(-1, 1, 1, 1),  # [N_mat,1,1,1]: a mixed batch
        normalize_hyperball_updates=True,
    )
    expected = [target.clone() for target in full_targets]  # [E,M,N] each
    aux_optimizer_utils._apply_stacked_expert_updates(expected, full_orthos, actives, **common)

    def local(x: torch.Tensor) -> torch.Tensor:  # [E,M,N] -> [E,M,2]
        return x.chunk(world_size, dim=2)[rank].clone()

    targets = [local(target) for target in full_targets]  # [E,M,2] each
    all_gather = aux_optimizer_utils.funcol.all_gather_tensor
    with patch.object(aux_optimizer_utils.funcol, "all_gather_tensor", wraps=all_gather) as reductions:
        aux_optimizer_utils._apply_stacked_expert_updates(
            targets, [local(ortho) for ortho in full_orthos], actives, **common, norm_group=dist.group.WORLD
        )
    assert reductions.call_count == 2  # the update norms, then the retraction norms
    for target, full in zip(targets, expected, strict=True):
        torch.testing.assert_close(target, local(full))


def _worker(rank: int, world_size: int, init_file: str, cache_root: str) -> None:
    # Ranks hold differently shaped row slices; keep compiled artifacts per rank.
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(cache_root) / f"rank{rank}")
    # Every case compiles the shared helpers for new shapes; match the DION2 distributed
    # test's limits instead of Dynamo's default of 8 recompiles.
    set_torch_compile_options(recompile_limit=100, use_duck_shape=False)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        # EP=2 on 4 ranks: two-rank row-shard groups and odd matrix counts (padding).
        _run_parity_case(2, split_pairs=True, megabatch_layers=[[0, 1], [2]], seed=11)
        _run_parity_case(2, split_pairs=True, megabatch_layers=None, seed=12)
        _run_parity_case(2, split_pairs=False, megabatch_layers=None, seed=13)
        # EP=world_size: the expert-FSDP axis has size 1, so rows stay whole and the
        # step must stay on the communication-free local path despite the Shard(2) label.
        # ExpertParallel requires the expert count to divide by the EP size.
        _run_parity_case(4, split_pairs=True, megabatch_layers=[[0, 1], [2]], seed=14, num_experts=8)
        _run_megabatch_plan_case()
        _run_opt_out_rejects_row_sharding_case()
        _run_dim1_pairs_rejected_case()
        _run_hyperball_norms_batched_case()
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.timeout(300)
def test_row_sharded_expert_orthogonalization_matches_local_path(tmp_path: Path) -> None:
    mp.spawn(
        _worker,
        args=(WORLD_SIZE, str(tmp_path / "init"), str(tmp_path / "inductor")),
        nprocs=WORLD_SIZE,
        join=True,
    )

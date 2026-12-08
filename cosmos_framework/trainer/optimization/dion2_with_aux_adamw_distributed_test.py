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

"""Four-GPU DTensor parity and regression tests for DION2."""

import datetime
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

pytest.importorskip("transformer_engine")

from cosmos_framework.runtime.launch import set_torch_compile_options
from cosmos_framework.trainer.optimization.dion2_with_aux_adamw import (
    Dion2WithAuxAdamW,
    LogicalRowSplit,
)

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
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.serial
def test_dion2_four_gpu_distributed_parity_and_edge_cases(tmp_path: Path) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < WORLD_SIZE:
        pytest.skip("requires at least four CUDA devices")
    mp.spawn(
        _distributed_worker,
        args=(
            WORLD_SIZE,
            (tmp_path / "four_gpu_rendezvous").as_uri(),
            str(tmp_path / "torchinductor"),
        ),
        nprocs=WORLD_SIZE,
        join=True,
    )

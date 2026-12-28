# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Row-sharded and HSDP AdamH updates and mixed-optimizer checkpoint recovery."""

import datetime
import os
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.debug import CommDebugMode

from cosmos_framework.trainer.optimization.adamh import AdamH


def _check_packed_and_singleton_cancelled_step() -> None:
    mesh = init_device_mesh("cpu", (4,))
    grad = torch.tensor([[68.0], [87.0], [66.0], [100.0]], dtype=torch.float32)  # [4,1]
    # With these betas and eps, the first Adam direction is g / (abs(g) + 1) in FP32.
    direction = grad / (grad + 1.0)  # [4,1]
    other_grad = torch.tensor([[99.0], [37.0], [94.0], [75.0]], dtype=torch.float32)  # [4,1]
    other = other_grad / (other_grad + 1.0)  # [4,1]
    scaled_grad = torch.tensor([[3.0], [-15.0], [63.0], [-255.0]], dtype=torch.float32)  # [4,1]
    scaled = (scaled_grad / (scaled_grad.abs() + 1.0) / 3.0) * 7.0  # [4,1], exactly 7/3 times its direction
    cases = [(grad, direction, direction, 0.0), (other_grad, other, other, 0.0), (scaled_grad, scaled, scaled, 0.0)]
    for neighbor in (float("inf"), float("-inf")):
        initial = direction.clone()  # [4,1]
        initial[0] = torch.nextafter(initial[0], torch.full_like(initial[0], neighbor))  # [1]
        # Evaluate the nonzero spherical update on the stored FP32 inputs with ample precision for a 1-ULP change.
        w, d = initial.double(), direction.double()  # [4,1]
        trial = w - (w.norm() / d.norm()) * d  # [4,1]
        expected = (trial / trial.norm() * w.norm()).float()  # [4,1]
        cases.append((grad, initial, expected, 2e-6))

    packed = [distribute_tensor(w.clone(), mesh, [Shard(0)]) for _, w, _, _ in cases]  # [4,1] each
    singletons = [p.clone() for p in packed]  # [4,1] each
    groups = [{"params": packed}, *({"params": [p]} for p in singletons)]
    optimizer = AdamH(groups, lr=1.0, betas=(0.0, 0.0), eps=1.0)
    for (gradient, _, _, _), p, s in zip(cases, packed, singletons, strict=True):
        p.grad = s.grad = distribute_tensor(gradient, mesh, [Shard(0)])  # [4,1]
    optimizer.step()
    for (_, _, expected, rtol), p, s in zip(cases, packed, singletons, strict=True):
        # An incorrect projection can preserve the norm while reversing individual coordinates.
        for weight in (p, s):
            torch.testing.assert_close(weight.full_tensor(), expected, rtol=rtol, atol=0)  # [4,1]


def _check_overlapping_parameter_updates(mesh: DeviceMesh) -> None:
    placements = (Replicate(), Shard(0))

    def parameters(repeated: bool) -> tuple[DTensor, DTensor]:
        storage = torch.arange(1, 7, dtype=torch.float32).reshape(3, 2)  # local [3,2]
        first = DTensor.from_local(storage[:2], mesh, placements)  # local [2,2]
        # Only one shard shares a row. All ranks must still perform the same serial updates.
        other = storage[1:] if mesh.get_local_rank("shard") == 0 else storage[1:].clone()  # local [2,2]
        second = first if repeated else DTensor.from_local(other, mesh, placements)  # local [2,2]
        first.grad = DTensor.from_local(torch.tensor([[1.0, -1.0], [-2.0, 2.0]]), mesh, placements)  # local [2,2]
        if not repeated:
            second.grad = -first.grad  # local [2,2]
        return first, second

    for repeated in (False, True):
        actual = parameters(repeated)
        expected = parameters(repeated)
        independent = [actual[0].clone(), actual[0].clone()]  # two independent local [2,2] shards
        for p in independent:
            p.grad = actual[0].grad  # local [2,2]
        batched = AdamH([*actual, *independent], lr=0.125)
        with CommDebugMode() as comm:
            batched.step()
        # Two serial writes (3 reductions each) and a pair of independent matrices (2), plus setup.
        assert comm.get_total_counts() <= 8 + mesh.ndim

        # One optimizer per distinct reference parameter retains the right history across serial visits.
        serial = {p: AdamH([p], lr=0.125) for p in dict.fromkeys(expected)}
        for p in expected:
            serial[p].step()
        for p, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(p.to_local(), ref.to_local(), rtol=0, atol=0)  # local [2,2]
            assert batched.state[p]["step"] == serial[ref].state[ref]["step"]
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    batched.state[p][key].to_local(), serial[ref].state[ref][key].to_local(), rtol=0, atol=0
                )  # local [2,2]


def _check_graph_kept_across_a_step_is_rejected(mesh: DeviceMesh) -> None:
    """Backward through a graph that saved a sharded parameter fails once a step has changed that parameter.

    The step writes the parameter through its local shard; without advancing the sharded tensor's own version,
    backward would differentiate through the updated weight without an error.
    """
    placements = (Replicate(), Shard(0))
    generator = torch.Generator().manual_seed(7)
    weight = torch.nn.Parameter(distribute_tensor(torch.randn(6, 4, generator=generator), mesh, placements))  # [6,4]
    with torch.enable_grad():
        loss = (weight * weight).sum()  # []
    weight.grad = distribute_tensor(torch.randn(6, 4, generator=generator), mesh, placements)  # [6,4]
    AdamH([weight], lr=0.1).step()
    weight.grad = None
    with torch.enable_grad(), pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@torch.no_grad()
def _check_batched_router_norms(rank: int, rendezvous_uri: str) -> None:
    dist.init_process_group(
        "gloo", init_method=rendezvous_uri, rank=rank, world_size=4, timeout=datetime.timedelta(seconds=60)
    )
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("replica", "shard"))
        placements = (Replicate(), Shard(0))
        generator = torch.Generator().manual_seed(42)
        # Layer order interleaves two matrix shapes. Both have uneven row shards and distinct per-matrix radii.
        weights = [torch.randn(rows, 4, generator=generator) for rows in (3, 7, 3, 7)]  # [R,4] each
        local = [distribute_tensor(w, mesh, placements).to_local() for w in weights]  # local [r,4] each
        # Separate matrices can occupy disjoint views of the same flat buffer and still batch together.
        flat = torch.cat(local)  # local [sum(r),4]
        sharded = [
            DTensor.from_local(view, mesh, placements, shape=w.shape, stride=w.stride())
            for view, w in zip(flat.split([p.size(0) for p in local]), weights, strict=True)
        ]  # global [R,4] each
        reference = AdamH(weights, lr=0.1, hyperball_eps=2.0)
        candidate = AdamH(sharded, lr=0.1, hyperball_eps=2.0)
        for step in range(3):
            for i, (w, p) in enumerate(zip(weights, sharded, strict=True)):
                if i == 1 and step == 1:
                    p.grad = w.grad = None
                    continue
                grad = torch.randn(w.shape, generator=generator)  # [R,4]
                if i == 2:
                    # Only this matrix hits the direction-norm clamp, exposing swapped norms or replicated sums.
                    grad.mul_(1e-9)  # [R,4]
                if i == 0 and step == 1:
                    grad.zero_()  # [R,4]; a zero gradient must still advance initialized moments
                w.grad = grad  # [R,4]
                p.grad = distribute_tensor(grad, mesh, placements)  # global [R,4]

            with CommDebugMode() as comm:
                candidate.step()
            # Each pair takes two reductions. Allow one setup reduction per mesh axis on the first step.
            # The missing gradient on step 2 leaves one singleton, which also packs its weight and
            # direction norms into one reduction (two reductions).
            limit = (4 + mesh.ndim, 4, 4)[step]
            count = comm.get_total_counts()
            assert 0 < count <= limit, f"update {step + 1}: expected at most {limit} collectives, got {count}"
            reference.step()
            for w, p in zip(weights, sharded, strict=True):
                torch.testing.assert_close(p.full_tensor(), w, rtol=1e-5, atol=1e-6)  # [R,4]
                actual, expected = candidate.state[p], reference.state[w]
                assert actual["step"] == expected["step"]
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(actual[key].full_tensor(), expected[key], rtol=1e-5, atol=0)  # [R,4]
        _check_packed_and_singleton_cancelled_step()
        _check_overlapping_parameter_updates(mesh)
        _check_graph_kept_across_a_step_is_rejected(mesh)
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_sharded_router_norms_share_collectives_and_preserve_updates(tmp_path: Path) -> None:
    """Bound communication per batch and catch mixed-up radii, skipped gradients and double-counted replicas."""
    mp.spawn(_check_batched_router_norms, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)


@torch.no_grad()
def _distributed_worker(rank: int, rendezvous_uri: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        init_method=rendezvous_uri,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=180),
    )
    try:
        device = torch.device("cuda", rank)
        mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("dp_shard",))
        # Nonzero global matrices may have an all-zero or empty local shard.
        initial = (
            torch.tensor(
                [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [3.0, -4.0, 0.5, 1.0]],
                device=device,
                dtype=torch.float32,
            ),  # [3,4]
            torch.tensor([[0.5, 1.0, -1.5, 0.25]], device=device, dtype=torch.float32),  # [1,4]
        )
        reference_params = [torch.nn.Parameter(value.clone()) for value in initial]  # [3,4], [1,4]
        sharded_params = [
            torch.nn.Parameter(distribute_tensor(value.clone(), mesh, [Shard(0)])) for value in initial
        ]  # global [3,4], [1,4]; local rank 0: [2,4], [1,4]; rank 1: [1,4], [0,4]
        local_shapes = (((2, 4), (1, 4)), ((1, 4), (0, 4)))
        for index, (sharded, reference) in enumerate(zip(sharded_params, reference_params, strict=True)):
            assert isinstance(sharded, DTensor)
            assert sharded.to_local().shape == local_shapes[rank][index]
            torch.testing.assert_close(sharded.full_tensor(), reference, rtol=0, atol=0)  # [R,4]

        lr, betas, eps, hyperball_eps = 0.01, (0.9, 0.95), 1e-8, 1e-8
        reference_optimizer = AdamH(reference_params, lr=lr, betas=betas, eps=eps, hyperball_eps=hyperball_eps)
        sharded_optimizer = AdamH(sharded_params, lr=lr, betas=betas, eps=eps, hyperball_eps=hyperball_eps)
        gradients = (
            torch.tensor(
                [[0.2, -0.1, 0.4, -0.3], [0.5, 0.1, -0.2, 0.6], [-0.4, 0.3, 0.2, -0.5]],
                device=device,
                dtype=torch.float32,
            ),  # [3,4]
            torch.tensor([[0.15, -0.25, 0.45, -0.35]], device=device, dtype=torch.float32),  # [1,4]
        )
        participation = (
            gradients,  # [3,4], [1,4]: initialize both histories
            (None, -0.5 * gradients[1]),  # None, [1,4]: advance only the second parameter
            (torch.zeros_like(gradients[0]), None),  # [3,4], None: zero still advances the first
            (0.75 * gradients[0].flip((0, 1)), torch.zeros_like(gradients[1])),  # [3,4], [1,4]
        )
        expected_steps = [0, 0]
        for call, step_gradients in enumerate(participation, start=1):
            for index, (sharded, reference, gradient) in enumerate(
                zip(sharded_params, reference_params, step_gradients, strict=True)
            ):
                if gradient is None:
                    sharded.grad = None
                    reference.grad = None
                else:
                    sharded.grad = distribute_tensor(gradient.clone(), mesh, [Shard(0)])  # DTensor [R,4]
                    reference.grad = gradient.clone()  # [R,4]
                    expected_steps[index] += 1
                    torch.testing.assert_close(sharded.grad.full_tensor(), reference.grad, rtol=0, atol=0)  # [R,4]
            sharded_optimizer.step()
            reference_optimizer.step()

            # Every rank participates in reconstruction, including the empty-shard rank.
            for index, (sharded, reference) in enumerate(zip(sharded_params, reference_params, strict=True)):
                context = f"call={call}, parameter={index}, rank={rank}"
                actual_weight = sharded.full_tensor()  # [R,4]
                torch.testing.assert_close(actual_weight, reference, rtol=1e-5, atol=1e-6, msg=context)
                for label, optimizer, parameter in (
                    ("sharded", sharded_optimizer, sharded),
                    ("reference", reference_optimizer, reference),
                ):
                    count = optimizer.state[parameter]["step"]
                    if isinstance(count, torch.Tensor):
                        count = count.item()
                    assert count == expected_steps[index], f"{context}: {label} participation count"

                for key in ("exp_avg", "exp_avg_sq"):
                    actual: torch.Tensor = sharded_optimizer.state[sharded][key]  # [R,4] DTensor or [R_local,4]
                    actual_local = actual.to_local() if isinstance(actual, DTensor) else actual  # [R_local,4]
                    reference_moment: torch.Tensor = reference_optimizer.state[reference][key]  # [R,4]
                    expected_local = distribute_tensor(
                        reference_moment.clone(), mesh, [Shard(0)]
                    ).to_local()  # [R_local,4]
                    torch.testing.assert_close(actual_local, expected_local, rtol=1e-5, atol=0, msg=f"{context}: {key}")
                if rank == 0:
                    max_abs = (actual_weight - reference).abs().max().item()  # [] -> float
                    print(f"{context}: weight_max_abs={max_abs:.9e}, step={expected_steps[index]}")

        # A newly added matrix below hyperball_eps can have a zero trial on just one rank.
        r = 2**-35
        small = torch.tensor([[r, 0, 0], [r, r, r]], device=device, dtype=torch.float32)  # [2,3], norm 2r
        weight = torch.nn.Parameter(distribute_tensor(small, mesh, [Shard(0)]))  # local [1,3]
        sharded_optimizer.zero_grad(set_to_none=True)
        sharded_optimizer.add_param_group({"params": [weight], "lr": 0.5, "betas": (0.0, 0.0), "eps": 1.0})
        grad = torch.tensor([[1, 0, 0], [0, 0, 0]], device=device, dtype=torch.float32)  # [2,3]
        weight.grad = distribute_tensor(grad, mesh, [Shard(0)])  # local [1,3]
        sharded_optimizer.step()
        # Rank 0's row cancels. Rank 1's three equal entries must still span the original radius.
        expected = torch.zeros_like(small)  # [2,3]
        expected[1].fill_(2 * r / 3**0.5)  # [3]
        assert isinstance(weight, DTensor)
        torch.testing.assert_close(weight.full_tensor(), expected, rtol=1e-6, atol=0)  # [2,3]
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.serial
def test_adamh_two_gpu_row_shards_match_complete_matrix(tmp_path: Path) -> None:
    """Keep updates and per-parameter history consistent across uneven and empty shards."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires at least two CUDA devices")
    mp.spawn(
        _distributed_worker,
        args=((tmp_path / "two_gpu_rendezvous").as_uri(),),
        nprocs=2,
        join=True,
    )


def _check_replicas(
    local: torch.Tensor,  # [1,3]
    mesh: DeviceMesh,
    *,
    rtol: float,
    atol: float,
    context: str,
) -> float:
    """Compare actual local shards rather than trusting Replicate metadata."""
    group = mesh.get_group("dp_replicate")
    replicas = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]  # each [1,3]
    dist.all_gather(replicas, local.contiguous(), group=group)  # each [1,3]
    torch.testing.assert_close(replicas[0], replicas[1], rtol=rtol, atol=atol, msg=context)
    return (replicas[0] - replicas[1]).abs().max().item()  # [] -> float


@torch.no_grad()
def _check_mixed_updates(rank: int, mesh: DeviceMesh, *, epsilon_boundary: bool = False) -> None:
    """Use fresh state for each scenario; supplied gradients are already synchronized."""
    from cosmos_framework.trainer.optimization.dion2_adamh_test import _build, _RoleModel
    from cosmos_framework.trainer.optimization.dion2_with_aux_adamw import Dion2WithAuxAdamW

    placements = (Replicate(), Shard(0)) if mesh.ndim == 2 else (Shard(0),)
    model = _RoleModel().cuda(rank)  # parameters: [3,3], [2,3], or [3]
    if epsilon_boundary:
        boundary_weight = torch.tensor(
            [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]], device=torch.device("cuda", rank), dtype=torch.float32
        )  # [2,3]
        for name in ("lm_head", "router"):
            model.net.get_parameter(f"{name}.weight").copy_(boundary_weight)  # [2,3]
    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}  # each [*S]
    initial_requires_grad = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    for module in model.modules():
        for name, parameter in list(module.named_parameters(recurse=False)):
            sharded = distribute_tensor(parameter.detach().clone(), mesh, placements)  # global [*S]
            module.register_parameter(
                name, torch.nn.Parameter(sharded, requires_grad=parameter.requires_grad)
            )  # global [*S], local [ceil(R/2),...] or [floor(R/2),...]
    parameters = dict(model.net.named_parameters())
    expected_names = (
        "embedding.weight",
        "hidden.weight",
        "experts.0.weight",
        "experts.1.weight",
        "router.weight",
        "lm_head.weight",
        "norm.weight",
        "norm.bias",
    )
    adamh_names = ("lm_head.weight", "router.weight")
    expected_lrs = {name: 0.01 for name in expected_names}
    expected_lrs.update({"lm_head.weight": 0.02, "router.weight": 0.005, "embedding.weight": 0.0025})
    reference_params = {
        name: torch.nn.Parameter(initial[f"net.{name}"].clone()) for name in adamh_names
    }  # each [2,3], complete matrices on the same GPU
    reference_optimizer = AdamH(
        [{"params": [reference_params[name]], "lr": expected_lrs[name]} for name in adamh_names],
        betas=(0.9, 0.95),
        eps=1.0 if epsilon_boundary else 1e-8,
        hyperball_eps=1.0 if epsilon_boundary else 1e-8,
    )

    container = _build(
        model,
        use_distributed=True,
        adamh_kwargs={"eps": 1.0, "hyperball_eps": 1.0} if epsilon_boundary else None,
    )
    owners: dict[int, torch.optim.Optimizer] = {}
    for optimizer in container:
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                assert id(parameter) not in owners, "A sharded parameter is owned more than once"
                owners[id(parameter)] = optimizer
    assert set(owners) == {id(parameters[name]) for name in expected_names}, (
        "Missing or unexpected sharded optimizer parameters"
    )
    for name in expected_names:
        parameter = parameters[name]  # global [*S]
        owner = owners[id(parameter)]
        assert isinstance(owner, AdamH if name in adamh_names else Dion2WithAuxAdamW), name
        group = next(group for group in owner.param_groups if any(item is parameter for item in group["params"]))
        assert float(group["lr"]) == pytest.approx(expected_lrs[name], rel=1e-6, abs=0), name
        expected_decay = 0.0 if name in adamh_names or name.startswith("norm.") else 0.1
        assert float(group["weight_decay"]) == expected_decay, name
    for name, parameter in model.named_parameters():
        assert isinstance(parameter, DTensor)
        assert parameter.placements == placements, name
        expected_trainable = initial_requires_grad[name] and name != "net.excluded.weight"
        assert parameter.requires_grad == expected_trainable, name
        torch.testing.assert_close(parameter.full_tensor(), initial[name], rtol=0, atol=0, msg=name)  # [*S]

    gradients = torch.tensor(
        [
            [[0.2, -0.1, 0.4], [-0.3, 0.5, 0.1]],
            [[-0.4, 0.3, 0.2], [0.1, -0.2, 0.6]],
            [[0.15, 0.45, -0.25], [-0.5, 0.2, -0.35]],
        ],
        device=torch.device("cuda", rank),
        dtype=torch.float32,
    )  # [3,2,3]
    if epsilon_boundary:
        # A duplicated replica makes the direction norm cross the clamp boundary.
        gradients = torch.tensor(
            [[[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]]], device=torch.device("cuda", rank), dtype=torch.float32
        )  # [1,2,3]
    expected_steps = dict.fromkeys(adamh_names, 0)
    for call, gradient in enumerate(gradients, start=1):  # gradient: [2,3]
        for index, name in enumerate(expected_names):
            full_gradient = torch.full_like(initial[f"net.{name}"], 0.01 * (index + call))  # [*S]
            if name == "lm_head.weight":
                full_gradient = gradient.clone()  # [2,3]
            elif name == "router.weight":
                full_gradient = gradient.clone() if epsilon_boundary else gradient.roll(1, dims=-1) * 1e-8  # [2,3]
            parameter = parameters[name]  # global [*S]
            if name == "lm_head.weight" and call == 2:
                parameter.grad = None
                reference_params[name].grad = None
                continue
            parameter.grad = distribute_tensor(full_gradient.clone(), mesh, placements)  # global [*S]
            if name in adamh_names:
                reference_params[name].grad = full_gradient.clone()  # [2,3]
                expected_steps[name] += 1

        container.step()
        reference_optimizer.step()

        for name in adamh_names:
            parameter = parameters[name]  # global [2,3]
            assert isinstance(parameter, DTensor)
            reference = reference_params[name]  # [2,3]
            scenario = "epsilon_boundary" if epsilon_boundary else "ordinary"
            context = f"scenario={scenario}, call={call}, parameter={name}, rank={rank}"
            actual_weight = parameter.full_tensor()  # [2,3]
            torch.testing.assert_close(actual_weight, reference, rtol=1e-5, atol=1e-6, msg=context)
            if epsilon_boundary:
                # First-step direction is 3/(3+1)=0.75; its clamped norm is 1.
                displacement = expected_lrs[name] * 5.0 * 0.75
                expected_weight = torch.tensor(
                    [[3.0, -displacement, 0.0], [0.0, 4.0, 0.0]], device=reference.device, dtype=torch.float64
                )  # [2,3]
                expected_weight *= 5.0 / (25.0 + displacement**2) ** 0.5  # [2,3]
                torch.testing.assert_close(
                    actual_weight, expected_weight.float(), rtol=1e-5, atol=1e-6, msg=f"{context}: closed form"
                )  # [2,3]
            if mesh.ndim == 2:
                replica_max_abs = _check_replicas(
                    parameter.to_local(), mesh, rtol=1e-5, atol=1e-6, context=f"{context}: weight"
                )  # local [1,3] -> float
                print(f"{context}: weight_replica_max_abs={replica_max_abs:.9e}")
            actual_state = owners[id(parameter)].state[parameter]
            expected_state = reference_optimizer.state[reference]
            for state in (actual_state, expected_state):
                count = state["step"]
                if isinstance(count, torch.Tensor):
                    count = count.item()
                assert count == expected_steps[name], f"{context}: participation count"
            for key in ("exp_avg", "exp_avg_sq"):
                actual: torch.Tensor = actual_state[key]  # [2,3] DTensor or [1,3] local Tensor
                actual_local = actual.to_local() if isinstance(actual, DTensor) else actual  # [1,3]
                expected_local = distribute_tensor(expected_state[key].clone(), mesh, placements).to_local()  # [1,3]
                torch.testing.assert_close(actual_local, expected_local, rtol=1e-5, atol=0, msg=f"{context}: {key}")
                if mesh.ndim == 2:
                    replica_max_abs = _check_replicas(
                        actual_local, mesh, rtol=1e-5, atol=0, context=f"{context}: {key}"
                    )
                    moment_max_abs = (actual_local - expected_local).abs().max().item()  # [] -> float
                    print(f"{context}: {key}_max_abs={moment_max_abs:.9e}, {key}_replica_max_abs={replica_max_abs:.9e}")
            if rank == 0 or mesh.ndim == 2:
                max_abs = (actual_weight - reference).abs().max().item()  # [] -> float
                print(f"{context}: weight_max_abs={max_abs:.9e}, step={expected_steps[name]}")

        for name, parameter in model.named_parameters():
            assert isinstance(parameter, DTensor)
            full_weight = parameter.full_tensor()  # [*S]
            assert torch.isfinite(full_weight).all().item(), name
            if id(parameter) not in owners:
                torch.testing.assert_close(full_weight, initial[name], rtol=0, atol=0, msg=name)
            elif call == len(gradients):
                assert not torch.equal(full_weight, initial[name]), f"Managed parameter did not update: {name}"
        container.zero_grad()
        assert all(parameters[name].grad is None for name in expected_names)


@torch.no_grad()
def _check_mixed_dcp_resume(rank: int, mesh: DeviceMesh, checkpoint_path: Path, updates_before_save: int) -> None:
    """Compare fresh-object recovery with uninterrupted updates in the same layout."""
    from cosmos_framework.checkpoint.training_state import model_state_dict, restore_model_state_dict
    from cosmos_framework.trainer.optimization.dion2_adamh_test import (
        _adamh_training_state,
        _build,
        _RoleModel,
    )
    from cosmos_framework.trainer.optimization.optimizer_factory import (
        LRSchedulersContainer,
        OptimizersContainer,
        build_lr_scheduler,
    )

    placements = (Replicate(), Shard(0)) if mesh.ndim == 2 else (Shard(0),)
    context = f"mesh={tuple(mesh.shape)}, saved_updates={updates_before_save}, rank={rank}"
    schedule_kwargs = {
        "warm_up_steps": [0],
        "f_start": [1.0],
        "f_max": [1.0],
        "f_min": [0.2],
        "cycle_lengths": [8],
    }

    def make_model(offset: float) -> _RoleModel:
        model = _RoleModel().cuda(rank)  # parameters: [3,3], [2,3], or [3]
        for module in model.modules():
            for name, parameter in list(module.named_parameters(recurse=False)):
                value = parameter.detach() + offset  # [*S]; different restore weights expose a missed model load
                sharded = distribute_tensor(value, mesh, placements)  # global [*S]
                module.register_parameter(
                    name, torch.nn.Parameter(sharded, requires_grad=parameter.requires_grad)
                )  # global [*S], local [R_local,...]
        return model

    def local_weights(model: _RoleModel) -> dict[str, torch.Tensor]:
        weights: dict[str, torch.Tensor] = {}
        for name, parameter in model.named_parameters():
            assert isinstance(parameter, DTensor)
            assert parameter.placements == placements, name
            weights[name] = parameter.to_local().detach().clone()  # [R_local,...]
        return weights

    def training_state(
        model: _RoleModel, optimizers: OptimizersContainer, scheduler: LRSchedulersContainer, updates: int
    ) -> dict[str, Any]:
        adamh = _adamh_training_state(model, optimizers)
        assert adamh["lm_head.weight"]["step"] == updates, context
        assert adamh["router.weight"]["step"] == updates - int(updates >= 2), context
        assert all(inner.last_epoch == updates for inner in scheduler), context
        for name, state in adamh.items():
            for key in ("weight", "exp_avg", "exp_avg_sq"):
                value = state[key]  # global [2,3]
                assert isinstance(value, DTensor), f"{context}: {name}.{key} lost its sharded state"
                assert value.device_mesh == mesh and value.placements == placements, context
                assert value.shape == (2, 3) and value.dtype == torch.float32, context
                state[key] = value.to_local().detach().clone()  # [1,3]; snapshots must not alias live state
                if mesh.ndim == 2:
                    _check_replicas(state[key], mesh, rtol=0, atol=0, context=f"{context}: {name}.{key}")
        return {
            "adamh": adamh,
            "scheduler_epochs": [inner.last_epoch for inner in scheduler],
            "scheduled_lrs": [float(lr) for lr in scheduler.get_last_lr()],
            "group_lrs": [[float(group["lr"]) for group in optimizer.param_groups] for optimizer in optimizers],
        }

    gradient = torch.tensor(
        [[0.2, -0.1, 0.4], [-0.3, 0.5, 0.1]], device=torch.device("cuda", rank), dtype=torch.float32
    )  # [2,3]

    def update(model: _RoleModel, optimizers: OptimizersContainer, scheduler: LRSchedulersContainer, step: int) -> None:
        for name, parameter in model.net.named_parameters():
            if not parameter.requires_grad:
                continue
            if name == "router.weight" and step == 1:
                parameter.grad = None
                continue
            full_gradient = torch.full(
                parameter.shape, 0.01 * (step + 1), device=gradient.device, dtype=torch.float32
            )  # [*S]; all ranks supply the same already-synchronized gradient
            if name == "lm_head.weight":
                full_gradient = gradient.roll(step, dims=-1)  # [2,3]
            elif name == "router.weight":
                full_gradient = gradient.flip(0) * (step + 1)  # [2,3]
            parameter.grad = distribute_tensor(full_gradient, mesh, placements)  # global [*S]
        optimizers.step()
        scheduler.step()
        optimizers.zero_grad()

    model = make_model(0.0)
    optimizers = _build(model, use_distributed=True)
    scheduler = build_lr_scheduler(optimizers, "lambdalinear", **schedule_kwargs)
    for step in range(updates_before_save):
        update(model, optimizers, scheduler, step)
    before_save = training_state(model, optimizers, scheduler, updates_before_save)
    saved_weights = local_weights(model)
    checkpoint = {
        "model": model_state_dict(model),
        "optim": optimizers.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    torch.testing.assert_close(
        training_state(model, optimizers, scheduler, updates_before_save), before_save, rtol=0, atol=0, msg=context
    )
    torch.testing.assert_close(local_weights(model), saved_weights, rtol=0, atol=0, msg=context)
    dcp.save(checkpoint, checkpoint_id=checkpoint_path)
    torch.testing.assert_close(
        training_state(model, optimizers, scheduler, updates_before_save), before_save, rtol=0, atol=0, msg=context
    )
    torch.testing.assert_close(local_weights(model), saved_weights, rtol=0, atol=0, msg=context)

    restored_model = make_model(0.5)
    for name, value in local_weights(restored_model).items():  # value: [R_local,...]
        assert not torch.equal(value, saved_weights[name]), (
            f"{context}: restore target must start with different weights"
        )
    # Model weights must be restored before optimizer templates derive Hyperball radii.
    model_template = {"model": model_state_dict(restored_model)}
    dcp.load(model_template, checkpoint_id=checkpoint_path)
    restore_model_state_dict(restored_model, model_template["model"])
    torch.testing.assert_close(local_weights(restored_model), saved_weights, rtol=0, atol=0, msg=context)
    restored_optimizers = _build(restored_model, use_distributed=True)
    restored_scheduler = build_lr_scheduler(restored_optimizers, "lambdalinear", **schedule_kwargs)
    before_template = training_state(restored_model, restored_optimizers, restored_scheduler, 0)
    template = {"optim": restored_optimizers.state_dict(), "scheduler": restored_scheduler.state_dict()}
    # Loading could conceal a fake initialization step, so inspect the untouched template first.
    torch.testing.assert_close(
        training_state(restored_model, restored_optimizers, restored_scheduler, 0),
        before_template,
        rtol=0,
        atol=0,
        msg=context,
    )
    torch.testing.assert_close(local_weights(restored_model), saved_weights, rtol=0, atol=0, msg=context)
    dcp.load(template, checkpoint_id=checkpoint_path)
    restored_optimizers.load_state_dict(template["optim"])
    restored_scheduler.load_state_dict(template["scheduler"])
    torch.testing.assert_close(
        training_state(restored_model, restored_optimizers, restored_scheduler, updates_before_save),
        before_save,
        rtol=0,
        atol=0,
        msg=context,
    )
    torch.testing.assert_close(local_weights(restored_model), saved_weights, rtol=0, atol=0, msg=context)

    for step in range(updates_before_save, updates_before_save + 2):
        update(model, optimizers, scheduler, step)
        update(restored_model, restored_optimizers, restored_scheduler, step)
        torch.testing.assert_close(
            training_state(restored_model, restored_optimizers, restored_scheduler, step + 1),
            training_state(model, optimizers, scheduler, step + 1),
            rtol=0,
            atol=0,
            msg=f"{context}: resumed update={step + 1}",
        )


@torch.no_grad()
def _mixed_distributed_worker(
    rank: int,
    rendezvous_uri: str,
    cache_root: str,
    hsdp: bool = False,
    checkpoint_root: str | None = None,
) -> None:
    """Share process setup for mixed updates and AdamH checkpoint recovery."""
    rank_cache = Path(cache_root) / f"rank{rank}"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(rank_cache)
    os.environ["TRITON_CACHE_DIR"] = str(rank_cache / "triton")

    from cosmos_framework.runtime.launch.process import set_torch_compile_options

    set_torch_compile_options(recompile_limit=100, use_duck_shape=False)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        init_method=rendezvous_uri,
        rank=rank,
        world_size=4 if hsdp else 2,
        timeout=datetime.timedelta(seconds=180),
    )
    try:
        mesh = init_device_mesh(
            "cuda",
            (2, 2) if hsdp else (2,),
            mesh_dim_names=("dp_replicate", "dp_shard") if hsdp else ("dp_shard",),
        )
        if checkpoint_root is None:
            _check_mixed_updates(rank, mesh)
            if hsdp:
                _check_mixed_updates(rank, mesh, epsilon_boundary=True)
        else:
            for updates_before_save in (0, 2):
                _check_mixed_dcp_resume(
                    rank, mesh, Path(checkpoint_root) / f"updates_{updates_before_save}", updates_before_save
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.serial
def test_mixed_entry_two_gpu_row_shards_preserves_assignment_and_adamh_updates(tmp_path: Path) -> None:
    """Catch sharded factory ownership, LR/WD, and composition-step regressions."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires at least two CUDA devices")
    pytest.importorskip("transformer_engine")
    mp.spawn(
        _mixed_distributed_worker,
        args=((tmp_path / "mixed_two_gpu_rendezvous").as_uri(), str(tmp_path / "compiler_cache")),
        nprocs=2,
        join=True,
    )


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.serial
def test_mixed_entry_four_gpu_hsdp_matches_complete_matrix_and_replicas(tmp_path: Path) -> None:
    """Catch replica double-counting and mixed optimizer state divergence under HSDP."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        pytest.skip("requires at least four CUDA devices")
    pytest.importorskip("transformer_engine")
    mp.spawn(
        _mixed_distributed_worker,
        args=((tmp_path / "mixed_hsdp_rendezvous").as_uri(), str(tmp_path / "compiler_cache"), True),
        nprocs=4,
        join=True,
    )


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.serial
@pytest.mark.parametrize("hsdp", [False, True], ids=["row_shards", "hsdp"])
def test_mixed_entry_distributed_dcp_resume_preserves_adamh_trajectory(tmp_path: Path, hsdp: bool) -> None:
    """Preserve weights, AdamH history, participation and LR across cold/trained checkpoints."""
    world_size = 4 if hsdp else 2
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"requires at least {world_size} CUDA devices")
    pytest.importorskip("transformer_engine")
    mp.spawn(
        _mixed_distributed_worker,
        args=(
            (tmp_path / "dcp_rendezvous").as_uri(),
            str(tmp_path / "compiler_cache"),
            hsdp,
            str(tmp_path / "checkpoints"),
        ),
        nprocs=world_size,
        join=True,
    )

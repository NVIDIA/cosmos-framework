# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""HostOffload: host/device round trips keep values, parameter identity and optimizer keying."""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from cosmos_framework.posttrain.utils.residency import (
    MEMORY_SAVER_ENABLE_ENV,
    HostOffload,
    classic_cuda_segments,
    make_offload,
    memory_saver_active,
    untracked_allocation,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _model_and_opt(device: str) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.LayerNorm(16), torch.nn.Linear(16, 2)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randn(4, 8, device=device)  # [4,8]
    model(x).sum().backward()
    opt.step()
    return model, opt


@pytest.mark.L0
@pytest.mark.CPU
def test_cpu_state_is_never_moved_and_onload_is_a_noop():
    model, opt = _model_and_opt("cpu")
    offload = HostOffload()
    assert offload.offload([model], optimizer=opt, grads_of=model.parameters()) == 0.0
    assert not offload.offloaded
    assert offload.onload() == 0.0


@cuda
@pytest.mark.L1
@pytest.mark.GPU
def test_offload_frees_device_memory_and_onload_restores_values_and_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTTRAIN_PINNED_HANDOFF", "0")
    model, opt = _model_and_opt("cuda")
    params = list(model.parameters())
    before = {id(p): p.detach().clone() for p in params}
    state_before = {k: {n: v.clone() for n, v in s.items() if torch.is_tensor(v)} for k, s in opt.state.items()}
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()

    offload = HostOffload()
    moved = offload.offload([model], optimizer=opt)
    assert moved > 0
    assert torch.cuda.memory_allocated() < allocated
    assert all(p.device.type == "cpu" and p.grad.device.type == "cpu" for p in params)
    assert all(not p.is_pinned() for p in params)
    # Optimizer state is keyed by parameter object; identity must survive the move.
    assert set(opt.state) == set(params)
    assert offload.offload([model], optimizer=opt) == 0.0  # already offloaded

    assert offload.onload() == moved
    assert all(p.device.type == "cuda" for p in params)
    for p in params:
        torch.testing.assert_close(p.detach(), before[id(p)])
    for k, saved in state_before.items():
        for n, v in saved.items():
            assert opt.state[k][n].device == v.device  # moments back on the GPU, `step` stays on CPU
            torch.testing.assert_close(opt.state[k][n], v)
    # A second cycle still round-trips, and training continues on the restored state.
    offload.offload([model], optimizer=opt)
    offload.onload()
    x = torch.randn(4, 8, device="cuda")  # [4,8]
    model(x).sum().backward()
    opt.step()


@cuda
@pytest.mark.L1
@pytest.mark.GPU
def test_fsdp2_model_round_trip_trains_identically_to_an_untouched_twin(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    monkeypatch.delenv("POSTTRAIN_PINNED_HANDOFF", raising=False)
    if not dist.is_initialized():
        if "RANK" in os.environ:
            dist.init_process_group("nccl")
        else:
            port = os.environ.get("MASTER_PORT", "29517")
            dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
        request.addfinalizer(dist.destroy_process_group)
    torch.cuda.set_device(dist.get_rank() % torch.cuda.device_count())
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))

    def build() -> tuple[torch.nn.Module, torch.optim.Optimizer]:
        torch.manual_seed(1)
        model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Linear(16, 2)).cuda()
        for layer in model:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        return model, torch.optim.AdamW(model.parameters(), lr=1e-2)

    torch.manual_seed(7)
    x = torch.randn(4, 8, device="cuda")  # [4,8]
    ref_model, ref_opt = build()
    model, opt = build()
    for m, o in ((ref_model, ref_opt), (model, opt)):
        m(x).sum().backward()
        o.step()
        o.zero_grad()
    assert all(isinstance(p, DTensor) for p in model.parameters())

    offload = HostOffload()
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    assert offload.offload([model], optimizer=opt) > 0
    assert torch.cuda.memory_allocated() < allocated
    assert all(isinstance(p, DTensor) and p.to_local().device.type == "cpu" for p in model.parameters())
    assert all(p.to_local().is_pinned() for p in model.parameters())
    offload.onload()
    assert all(p.to_local().device.type == "cuda" for p in model.parameters())

    for m, o in ((ref_model, ref_opt), (model, opt)):
        m(x).sum().backward()
        o.step()
    for p_ref, p in zip(ref_model.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(p.to_local(), p_ref.to_local(), rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.CPU
def test_without_the_memory_saver_hook_the_host_mover_is_selected(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(MEMORY_SAVER_ENABLE_ENV, raising=False)
    assert not memory_saver_active()
    assert isinstance(make_offload(), HostOffload)
    with untracked_allocation():  # plain pass-through when nothing is tracked
        pass


@pytest.mark.L0
@pytest.mark.CPU
def test_classic_cuda_segments_turns_expandable_off_and_restores_the_exact_settings():
    """IPC-exported buffers bypass expandable segments; every other allocator option survives."""
    prior = torch._C._accelerator_getAllocatorSettings()
    try:
        for configured, inside in (
            ("max_split_size_mb:256,expandable_segments:True", "max_split_size_mb:256,expandable_segments:False"),
            ("expandable_segments:False", "expandable_segments:False"),
        ):
            torch._C._accelerator_setAllocatorSettings(configured)
            with classic_cuda_segments():
                assert torch._C._accelerator_getAllocatorSettings() == inside
            assert torch._C._accelerator_getAllocatorSettings() == configured
    finally:
        # A settings string keeps the options it omits: turn expandable segments off, then replay the original.
        torch._C._accelerator_setAllocatorSettings("expandable_segments:False")
        if prior:
            torch._C._accelerator_setAllocatorSettings(prior)


@cuda
@pytest.mark.L1
@pytest.mark.GPU
def test_classic_cuda_segments_does_not_reuse_a_cached_expandable_block():
    """A block freed under expandable segments stays cached; the buffer must still get a classic segment.

    The allocator checks the setting when it picks a cached block, so ``classic_cuda_segments`` needs no
    ``empty_cache``; this test fails if a torch upgrade reuses the cached expandable block."""
    prior = torch._C._accelerator_getAllocatorSettings()
    torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
    try:
        size = 256 << 20

        def segment_of(tensor: torch.Tensor) -> dict:
            address = tensor.data_ptr()
            return next(
                s for s in torch.cuda.memory_snapshot() if s["address"] <= address < s["address"] + s["total_size"]
            )

        cached = torch.empty(size, dtype=torch.uint8, device="cuda")
        assert segment_of(cached)["is_expandable"]
        del cached
        with classic_cuda_segments():
            buffer = torch.empty(size, dtype=torch.uint8, device="cuda")
        assert not segment_of(buffer)["is_expandable"]
        del buffer
    finally:
        torch.cuda.empty_cache()
        torch._C._accelerator_setAllocatorSettings("expandable_segments:False")
        if prior:
            torch._C._accelerator_setAllocatorSettings(prior)


@pytest.mark.L0
@pytest.mark.CPU
def test_hook_env_alone_does_not_select_the_memory_saver(monkeypatch: pytest.MonkeyPatch):
    """The env flag says the process was started under the hook; the package must also be present."""
    import importlib.util

    monkeypatch.setenv(MEMORY_SAVER_ENABLE_ENV, "1")
    if importlib.util.find_spec("torch_memory_saver") is None:
        assert not memory_saver_active()
        assert isinstance(make_offload(), HostOffload)


@cuda
@pytest.mark.L1
@pytest.mark.GPU
def test_offload_moves_optimizer_tensors_outside_state_such_as_master_weights():
    """FusedAdam-style optimizers keep fp32 masters in ``param_groups_master`` and capturable ``lr``
    tensors in the groups; both must leave the device with the rest of the optimizer."""
    model = torch.nn.Linear(8, 4).cuda()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    opt.param_groups[0]["lr"] = torch.tensor(0.1, device="cuda")
    opt.param_groups_master = [{"params": [p.detach().clone().float() for p in model.parameters()]}]
    master_before = [m.clone() for m in opt.param_groups_master[0]["params"]]

    offload = HostOffload()
    moved = offload.offload([model], optimizer=opt)
    assert opt.param_groups[0]["lr"].device.type == "cpu"
    assert all(m.device.type == "cpu" for m in opt.param_groups_master[0]["params"])
    assert moved > sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20  # more than the params alone

    offload.onload()
    assert opt.param_groups[0]["lr"].device.type == "cuda"
    for m, saved in zip(opt.param_groups_master[0]["params"], master_before, strict=True):
        assert m.device.type == "cuda"
        torch.testing.assert_close(m, saved)
    assert next(model.parameters()).device.type == "cuda"


@cuda
@pytest.mark.L1
@pytest.mark.GPU
def test_a_master_aliased_from_state_and_the_side_list_moves_once_and_stays_one_tensor():
    """The framework FusedAdam with ``masters_in_state`` keeps ``param_groups_master`` as aliases of
    ``state[p]["master_param"]``: the round trip must move each master once (not two pinned copies
    and two device tensors) and hand the same tensor back to both slots, so the alias survives."""
    model = torch.nn.Linear(8, 4).cuda()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    params = list(model.parameters())
    for p in params:
        opt.state[p]["master_param"] = p.detach().clone().float()
    opt.param_groups_master = [{"params": [opt.state[p]["master_param"] for p in params]}]
    master_bytes = sum(p.numel() * 4 for p in params)
    param_bytes = sum(p.numel() * p.element_size() for p in params)

    offload = HostOffload()
    moved_mib = offload.offload([model], optimizer=opt)
    assert abs(moved_mib * 2**20 - (param_bytes + master_bytes)) < 1, "each master counted once"
    for i, p in enumerate(params):
        assert opt.param_groups_master[0]["params"][i] is opt.state[p]["master_param"]
        assert opt.state[p]["master_param"].device.type == "cpu"

    offload.onload()
    for i, p in enumerate(params):
        assert opt.param_groups_master[0]["params"][i] is opt.state[p]["master_param"]
        assert opt.state[p]["master_param"].device.type == "cuda"
        torch.testing.assert_close(opt.state[p]["master_param"], p.detach().float())


@cuda
@pytest.mark.L1
@pytest.mark.GPU
def test_resident_policy_accumulation_round_trip_and_abort() -> None:
    """A rollout between accumulation rows keeps the gradients without putting host data on GPU parameters."""
    import copy

    model, opt = _model_and_opt("cuda")
    opt.zero_grad(set_to_none=True)
    twin = copy.deepcopy(model)
    twin_opt = torch.optim.AdamW(twin.parameters(), lr=1e-2)
    twin_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
    x = torch.randn(4, 8, device="cuda")  # [4,8]
    for m in (model, twin):
        m(x).square().mean().backward()
    saved = [p.grad.clone() for p in model.parameters()]
    offload = HostOffload()
    moved = offload.offload(optimizer=opt, grads_of=model.parameters())
    assert moved > 0
    assert all(p.is_cuda and p.grad is None for p in model.parameters())
    with torch.no_grad():
        model(x)
    assert offload.onload() == moved
    for p, grad in zip(model.parameters(), saved, strict=True):
        torch.testing.assert_close(p.grad, grad, rtol=0, atol=0)
    for m, o in ((model, opt), (twin, twin_opt)):
        m(x * 2).square().mean().backward()
        o.step()
    for p, twin_p in zip(model.parameters(), twin.parameters(), strict=True):
        torch.testing.assert_close(p, twin_p, rtol=0, atol=0)

    offload.offload(optimizer=opt, grads_of=model.parameters())
    offload.discard_gradients()
    opt.zero_grad(set_to_none=True)
    offload.onload()
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.L0
@pytest.mark.CPU
def test_parked_gradients_are_restored_and_can_be_discarded():
    """The parking bookkeeping itself, on host tensors: restore on onload, nothing after a discard."""
    model, _ = _model_and_opt("cpu")
    params = list(model.parameters())
    saved = [p.grad.clone() for p in params]
    offload = HostOffload()
    offload._device = torch.device("cpu")
    offload._grads = [(p, p.grad.detach().clone()) for p in params]
    for p in params:
        p.grad = None
    offload.onload()
    for p, grad in zip(params, saved, strict=True):
        torch.testing.assert_close(p.grad, grad, rtol=0, atol=0)
    assert not offload.offloaded

    offload._device = torch.device("cpu")
    offload._grads = [(p, p.grad.detach().clone()) for p in params]
    for p in params:
        p.grad = None
    offload.discard_gradients()
    offload.onload()
    assert all(p.grad is None for p in params)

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

"""Parameter-precision tests for :mod:`cosmos_framework.trainer.optimization.fused_adam`.

Something has to hold the weights in FP32: either the optimizer's master weights, or the
parameters themselves. FusedAdam accepts both arrangements and refuses the third, where a
BF16/FP16 parameter is the accumulator and every update below its resolution rounds away.
These tests pin that contract, and check that the FP32-parameter arrangement -- what FSDP2's
``MixedPrecisionPolicy`` produces, and the one the Muon/Dion2 optimizers require -- trains
and resumes exactly. They also cover the ``capturable=True`` requirement, since only the
CUDA-graph-capturable update is implemented.

Single process and single GPU: the concern here is the parameter contract, not sharding.
``load_state_dict`` broadcasts the group step only when ``world_size > 1``, so it is safe
to call without a process group.

Run with (no ``torchrun``; the single-rank cases are L0 and GPU, so select them with ``--L0`` or ``--all``):
    pytest -v -s cosmos_framework/trainer/optimization/fused_adam_test.py --all

Needs a GPU node inside the the internal repository container: ``transformer_engine`` supplies the
fused kernel, so the whole module is skipped at import on a login node or a bare env.
The multi-rank counterpart to these tests is ``fsdp_params_test.py``, whose L1 cases must
be launched under ``torchrun`` to get a real FSDP2 mesh. The DTensor/DCP cases below are L1
(selected with ``--L1`` or ``--all``); single rank under plain pytest, sharded under

    torchrun --standalone --nproc_per_node=4 -m pytest --L1 -k dtensor \
        cosmos_framework/trainer/optimization/fused_adam_test.py
"""

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformer_engine")

from cosmos_framework.trainer.optimization.fused_adam import FusedAdam  # noqa: E402

_LR = 1.0e-4
_STEPS = 5


def _make_param(dtype: torch.dtype) -> torch.nn.Parameter:
    """A parameter whose scale makes an ``_LR``-sized update underflow in BF16."""
    return torch.nn.Parameter(torch.full((256,), 0.02, dtype=dtype, device="cuda"))


def _make_optimizer(param: torch.nn.Parameter, master_weights: bool) -> FusedAdam:
    return FusedAdam([param], lr=_LR, weight_decay=0.1, capturable=True, master_weights=master_weights)


def _run_steps(param: torch.nn.Parameter, optimizer: FusedAdam, steps: int = _STEPS) -> None:
    """Take ``steps`` deterministic steps so two optimizers can be compared bit-exactly."""
    for step in range(steps):
        param.grad = torch.full_like(param, 1.0 / (step + 1))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_params_are_rejected_without_master_weights(dtype: torch.dtype) -> None:
    """Nothing would hold the weights in FP32, so construction must fail rather than train."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    with pytest.raises(ValueError, match="requires FP32 parameters"):
        _make_optimizer(_make_param(dtype), master_weights=False)


@pytest.mark.L0
@pytest.mark.GPU
def test_low_precision_params_are_accepted_with_master_weights() -> None:
    """The master weight is the FP32 accumulator, which frees the parameter's dtype."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    param = _make_param(torch.bfloat16)
    optimizer = _make_optimizer(param, master_weights=True)
    _run_steps(param, optimizer)

    assert optimizer.param_groups_master[0]["params"][0].dtype == torch.float32


@pytest.mark.L0
@pytest.mark.GPU
def test_non_capturable_mode_is_rejected() -> None:
    """Only the capturable update is implemented, so the flag cannot be turned off."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    with pytest.raises(ValueError, match="only supports capturable=True"):
        FusedAdam([_make_param(torch.float32)], lr=_LR, capturable=False)


@pytest.mark.L0
@pytest.mark.GPU
def test_param_groups_added_after_construction_are_checked_too() -> None:
    """The check lives in ``add_param_group``, so a later group cannot slip past it."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    optimizer = _make_optimizer(_make_param(torch.float32), master_weights=False)
    with pytest.raises(ValueError, match="requires FP32 parameters"):
        optimizer.add_param_group({"params": [_make_param(torch.bfloat16)]})


@pytest.mark.L0
@pytest.mark.GPU
def test_fp32_params_train_and_resume_exactly() -> None:
    """With an FP32 parameter and no master, resuming lands where never stopping would.

    The parameter is the accumulator, and the model checkpoint stores it exactly, so
    everything needed across a resume is in a checkpoint somewhere -- unlike a master weight,
    which is re-derived from the parameter and loses whatever precision the parameter cannot
    hold. This is the configuration ``MixedPrecisionPolicy`` gives the training paths.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    uninterrupted_param = _make_param(torch.float32)
    uninterrupted_optimizer = _make_optimizer(uninterrupted_param, master_weights=False)
    _run_steps(uninterrupted_param, uninterrupted_optimizer)
    checkpoint = copy.deepcopy(uninterrupted_optimizer.state_dict())
    param_at_checkpoint = uninterrupted_param.detach().clone()
    _run_steps(uninterrupted_param, uninterrupted_optimizer)

    resumed_param = _make_param(torch.float32)
    resumed_param.data.copy_(param_at_checkpoint)  # stands in for the model checkpoint
    resumed_optimizer = _make_optimizer(resumed_param, master_weights=False)
    resumed_optimizer.load_state_dict(checkpoint)
    _run_steps(resumed_param, resumed_optimizer)

    assert torch.equal(resumed_param.detach(), uninterrupted_param.detach())


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.parametrize("live_rows", [0, 34])
def test_empty_local_shards_preserve_checkpoint_and_resume(live_rows: int) -> None:
    """Retain empty moments and resume a mixed batch identically to uninterrupted training."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    shapes = [(0, 1152)] * 54 + [(live_rows, 1152)]
    params = [torch.nn.Parameter(torch.ones(shape, device="cuda")) for shape in shapes]  # list[[rows,1152]]
    optimizer = FusedAdam(params, lr=_LR, weight_decay=0.1)
    for param in params:
        param.grad = torch.ones_like(param)  # [rows,1152]
    optimizer.step()
    torch.cuda.synchronize()
    checkpoint = copy.deepcopy(optimizer.state_dict())
    assert len(checkpoint["state"]) == len(params)
    resumed = [torch.nn.Parameter(param.detach().clone()) for param in params]  # list[[rows,1152]]
    restored = FusedAdam(resumed, lr=_LR, weight_decay=0.1)
    restored.load_state_dict(checkpoint)
    for step in range(2):
        for original, loaded in zip(params, resumed):
            original.grad = torch.full_like(original, 0.25 * (step + 1))  # [rows,1152]
            loaded.grad = original.grad.clone()  # [rows,1152]
        optimizer.step()
        restored.step()
        torch.cuda.synchronize()
        for original, loaded in zip(params, resumed):
            torch.testing.assert_close(original, loaded, rtol=0, atol=0)
            for key in ("exp_avg", "exp_avg_sq"):
                assert restored.state[loaded][key].shape == loaded.shape
                torch.testing.assert_close(optimizer.state[original][key], restored.state[loaded][key], rtol=0, atol=0)
        torch.testing.assert_close(optimizer.param_groups[0]["step"], restored.param_groups[0]["step"], rtol=0, atol=0)


# ------------------------------------------------------------------ masters in the optimizer state ------------------
# With a BF16 parameter the FP32 master is the only place sub-resolution updates accumulate. Off, the master lives in
# a side list `state_dict()` does not see and is rebuilt from the (rounded) parameter after a load; on
# (`masters_in_state=True`) it is state like the moments and a resume is exact.

_SUB_RESOLUTION_LR = 1.0e-5  # a step on a 0.02 BF16 parameter (resolution ~7.8e-5) is below what the parameter can hold


def _make_master_optimizer(
    param: torch.nn.Parameter, *, masters_in_state: bool, lr: float = _SUB_RESOLUTION_LR
) -> FusedAdam:
    return FusedAdam(
        [param], lr=lr, weight_decay=0.0, capturable=True, master_weights=True, masters_in_state=masters_in_state
    )


def _resume_bf16(masters_in_state: bool) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Train 5 steps, checkpoint, train 5 more; resume from the checkpoint (parameter from the model checkpoint,
    i.e. the BF16 value) and train the same 5 steps. Returns (uninterrupted, resumed, checkpoint)."""
    uninterrupted_param = _make_param(torch.bfloat16)
    uninterrupted = _make_master_optimizer(uninterrupted_param, masters_in_state=masters_in_state)
    _run_steps(uninterrupted_param, uninterrupted)
    checkpoint = copy.deepcopy(uninterrupted.state_dict())
    param_at_checkpoint = uninterrupted_param.detach().clone()  # what the model checkpoint holds: BF16
    _run_steps(uninterrupted_param, uninterrupted)

    resumed_param = _make_param(torch.bfloat16)
    resumed_param.data.copy_(param_at_checkpoint)
    resumed = _make_master_optimizer(resumed_param, masters_in_state=masters_in_state)
    resumed.load_state_dict(copy.deepcopy(checkpoint))
    _run_steps(resumed_param, resumed)
    torch.cuda.synchronize()
    return uninterrupted_param.detach(), resumed_param.detach(), checkpoint


@pytest.mark.L0
@pytest.mark.GPU
def test_bf16_params_resume_exactly_only_with_masters_in_state() -> None:
    """Sub-resolution updates: five steps never move the BF16 parameter, but the master accumulates them and the
    tenth step flips the parameter. Off, the resumed master restarts from the rounded parameter and the flip never
    comes (the resume is not exact); on, the master is in the checkpoint and the resumed run lands exactly."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    uninterrupted, resumed, checkpoint = _resume_bf16(masters_in_state=False)
    assert "master_param" not in checkpoint["state"][0]
    assert not torch.equal(uninterrupted, resumed), "without masters in the state the resume cannot be exact"

    uninterrupted, resumed, checkpoint = _resume_bf16(masters_in_state=True)
    master = checkpoint["state"][0]["master_param"]
    assert master.dtype == torch.float32 and master.shape == uninterrupted.shape
    assert torch.equal(uninterrupted, resumed)
    assert not torch.equal(uninterrupted, _make_param(torch.bfloat16).detach()), "the parameter did move by step 10"


@pytest.mark.L0
@pytest.mark.GPU
def test_masters_in_state_are_fp32_dtensors_like_the_moments_and_restored_without_rounding() -> None:
    """torch's `load_state_dict` casts floating state to the parameter dtype; the moments and the master must come
    back as the FP32 tensors that were saved."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    param = _make_param(torch.bfloat16)
    optimizer = _make_master_optimizer(param, masters_in_state=True, lr=_LR)
    _run_steps(param, optimizer, steps=3)
    checkpoint = copy.deepcopy(optimizer.state_dict())
    state = checkpoint["state"][0]
    assert {state[key].dtype for key in ("exp_avg", "exp_avg_sq", "master_param")} == {torch.float32}

    other = _make_param(torch.bfloat16)
    restored = _make_master_optimizer(other, masters_in_state=True, lr=_LR)
    restored.load_state_dict(copy.deepcopy(checkpoint))
    for key in ("exp_avg", "exp_avg_sq", "master_param"):
        assert restored.state[other][key].dtype == torch.float32
        torch.testing.assert_close(restored.state[other][key], state[key], rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.GPU
def test_a_checkpoint_without_masters_loads_with_rebuilt_masters_and_vice_versa() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    param = _make_param(torch.bfloat16)
    side_list = _make_master_optimizer(param, masters_in_state=False, lr=_LR)
    _run_steps(param, side_list, steps=2)
    without_masters = copy.deepcopy(side_list.state_dict())

    loaded = _make_param(torch.bfloat16)
    loaded.data.copy_(param.detach())
    in_state = _make_master_optimizer(loaded, masters_in_state=True, lr=_LR)
    in_state.load_state_dict(copy.deepcopy(without_masters))
    # Rebuilt from the loaded parameter: present, FP32, equal to the parameter's value.
    torch.testing.assert_close(in_state.state[loaded]["master_param"], loaded.detach().float(), rtol=0, atol=0)
    _run_steps(loaded, in_state, steps=1)  # and usable by the kernel
    with_masters = copy.deepcopy(in_state.state_dict())
    assert "master_param" in with_masters["state"][0]

    # The other direction drops the master: the side list is rebuilt lazily on the next step.
    back = _make_param(torch.bfloat16)
    side_again = _make_master_optimizer(back, masters_in_state=False, lr=_LR)
    side_again.load_state_dict(copy.deepcopy(with_masters))
    assert "master_param" not in side_again.state[back] and side_again.param_groups_master is None
    _run_steps(back, side_again, steps=1)
    assert side_again.param_groups_master is not None


@pytest.mark.L0
@pytest.mark.GPU
def test_flag_off_still_restores_fp32_moments_and_rebuilds_the_side_list_after_a_load() -> None:
    """The default mode (BF16 parameters, `master_weights=True`, masters in the side list) shares the load path: the
    moments come back as the FP32 tensors that were saved, not rounded to the parameter dtype, and a side list built
    by steps before the load is discarded so the next step rebuilds it from the loaded parameters."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    param = _make_param(torch.bfloat16)
    optimizer = _make_master_optimizer(param, masters_in_state=False, lr=_LR)
    _run_steps(param, optimizer, steps=3)
    checkpoint = copy.deepcopy(optimizer.state_dict())
    assert {checkpoint["state"][0][key].dtype for key in ("exp_avg", "exp_avg_sq")} == {torch.float32}
    assert "master_param" not in checkpoint["state"][0]

    other = _make_param(torch.bfloat16)
    restored = _make_master_optimizer(other, masters_in_state=False, lr=_LR)
    _run_steps(other, restored, steps=2)  # builds a side list the load must not keep
    stale_side_list = restored.param_groups_master
    assert stale_side_list is not None
    restored.load_state_dict(copy.deepcopy(checkpoint))
    assert restored.param_groups_master is None, "the side list is rebuilt from the loaded parameters on the next step"
    for key in ("exp_avg", "exp_avg_sq"):
        assert restored.state[other][key].dtype == torch.float32
        torch.testing.assert_close(restored.state[other][key], checkpoint["state"][0][key], rtol=0, atol=0)
    _run_steps(other, restored, steps=1)
    assert restored.param_groups_master is not None and restored.param_groups_master is not stale_side_list
    torch.testing.assert_close(
        restored.param_groups_master[0]["params"][0].dtype == torch.float32 and True, True
    )  # an FP32 master rebuilt from the parameter


@pytest.mark.L0
@pytest.mark.GPU
def test_a_master_is_created_lazily_for_state_that_has_moments_but_no_master_and_the_side_list_aliases_it() -> None:
    """State pre-initialized for a checkpoint template (moments only), or loaded from a checkpoint written without
    masters, gets its master on the next step; the side list points at the very same tensor."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    param = _make_param(torch.bfloat16)
    optimizer = _make_master_optimizer(param, masters_in_state=True, lr=_LR)
    optimizer.state[param] = {
        "exp_avg": torch.zeros_like(param).float(),
        "exp_avg_sq": torch.zeros_like(param).float(),
    }
    before = param.detach().clone().float()
    _run_steps(param, optimizer, steps=1)
    master = optimizer.state[param]["master_param"]
    assert master.dtype == torch.float32 and optimizer.param_groups_master[0]["params"][0] is master
    assert not torch.equal(master, before), "the master was created from the parameter and then updated"

    # The distillation trainer's eager initializer (moments first, then the masters) ends with the same picture:
    # one FP32 master per parameter, in the state, aliased by the side list -- never a second FP32 copy.
    from cosmos_framework.trainer.interactive import DistillationTrainer

    eager_param = _make_param(torch.bfloat16)
    eager = _make_master_optimizer(eager_param, masters_in_state=True, lr=_LR)
    DistillationTrainer._eager_init_optimizer_state(eager, "net")
    eager_master = eager.state[eager_param]["master_param"]
    assert eager_master.dtype == torch.float32 and eager.param_groups_master[0]["params"][0] is eager_master
    torch.testing.assert_close(eager_master, eager_param.detach().float(), rtol=0, atol=0)
    _run_steps(eager_param, eager, steps=1)
    assert eager.param_groups_master[0]["params"][0] is eager.state[eager_param]["master_param"]
    # Off: the eager initializer fills the side list with FP32 copies, as before.
    side_param = _make_param(torch.bfloat16)
    side = _make_master_optimizer(side_param, masters_in_state=False, lr=_LR)
    DistillationTrainer._eager_init_optimizer_state(side, "net")
    assert (
        side.param_groups_master[0]["params"][0].dtype == torch.float32 and "master_param" not in side.state[side_param]
    )


@pytest.mark.L0
@pytest.mark.GPU
def test_the_load_template_hook_drops_master_leaves_only_when_the_checkpoint_has_none() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    param = _make_param(torch.bfloat16)
    optimizer = _make_master_optimizer(param, masters_in_state=True, lr=_LR)
    _run_steps(param, optimizer, steps=1)
    template = {"state.w.exp_avg": 1, "state.w.exp_avg_sq": 2, "state.w.master_param": 3, "param_groups": []}
    # A checkpoint with masters: template and live state untouched.
    optimizer.prepare_state_dict_for_checkpoint_load(dict(template), {"state.w.master_param", "state.w.exp_avg"})
    assert "master_param" in optimizer.state[param]
    # A checkpoint without: the leaves go from the template and the live state; load_state_dict rebuilds them.
    without = dict(template)
    optimizer.prepare_state_dict_for_checkpoint_load(without, {"state.w.exp_avg", "state.w.exp_avg_sq"})
    assert "state.w.master_param" not in without and "master_param" not in optimizer.state[param]
    assert optimizer.param_groups_master is None, "the side list aliased the dropped master"
    optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    assert "master_param" in optimizer.state[param]


@pytest.mark.L0
@pytest.mark.GPU
def test_the_load_template_hook_clears_every_fused_adam_of_a_container() -> None:
    """`checkpoint/dcp.py` calls the hook once per inner optimizer with the same merged template: the first call
    strips the template, and every later one must still clear its own live masters, deciding from the checkpoint."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from cosmos_framework.checkpoint.dcp import _prepare_optimizer_state_dict_for_load
    from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer

    class _Two(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Parameter(torch.full((256,), 0.02, dtype=torch.bfloat16, device="cuda"))
            self.b = torch.nn.Parameter(torch.full((128,), 0.02, dtype=torch.bfloat16, device="cuda"))

    module = _Two()
    first = _make_master_optimizer(module.a, masters_in_state=True, lr=_LR)
    second = _make_master_optimizer(module.b, masters_in_state=True, lr=_LR)
    _run_steps(module.a, first, steps=1)
    _run_steps(module.b, second, steps=1)
    container = OptimizersContainer.from_optimizers(module, [first, second])
    template = {"state.a.exp_avg": 1, "state.a.master_param": 2, "state.b.exp_avg": 3, "state.b.master_param": 4}
    _prepare_optimizer_state_dict_for_load(container, template, {"state.a.exp_avg", "state.b.exp_avg"})
    assert set(template) == {"state.a.exp_avg", "state.b.exp_avg"}
    assert "master_param" not in first.state[module.a] and "master_param" not in second.state[module.b]
    assert first.param_groups_master is None and second.param_groups_master is None
    # A checkpoint WITH masters leaves both alone, whatever the template holds.
    _run_steps(module.a, first, steps=1)
    kept = {"state.a.master_param": 2}
    _prepare_optimizer_state_dict_for_load(container, kept, {"state.a.master_param", "state.b.master_param"})
    assert kept == {"state.a.master_param": 2} and "master_param" in first.state[module.a]


@pytest.mark.L0
@pytest.mark.GPU
def test_masters_in_state_requires_master_weights() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    with pytest.raises(ValueError, match="masters_in_state requires master_weights"):
        FusedAdam([_make_param(torch.float32)], lr=_LR, master_weights=False, masters_in_state=True)


# ------------------------------------------------------------------ DTensor parameters through DCP ------------------
# The masters must shard and reshard like the moments. This case puts a BF16 DTensor parameter through a real DCP
# save/load round trip with `masters_in_state=True`: placement, exact FP32 values and the next update are checked.
# Single-rank under plain pytest; multi-rank (the sharded case) under
#     torchrun --standalone --nproc_per_node=4 -m pytest --L1 -q -k dtensor fused_adam_test.py


def _init_process_group_once() -> bool:
    """Join the torchrun group or stand up a single-rank one; True when this call initialized it."""
    import os
    import socket

    import torch.distributed as dist

    if dist.is_initialized():
        return False
    launched = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if not launched:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            os.environ.setdefault("MASTER_PORT", str(sock.getsockname()[1]))
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if launched:
        dist.init_process_group(backend="nccl", init_method="env://")
    else:
        dist.init_process_group(backend="nccl", init_method="env://", rank=0, world_size=1)
    return True


class _OneWeight(torch.nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight)


@pytest.mark.L1
@pytest.mark.GPU
def test_dtensor_masters_in_state_round_trip_through_dcp_and_resume_exactly(tmp_path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor, init_device_mesh

    owns_group = _init_process_group_once()
    try:
        mesh = init_device_mesh("cuda", (dist.get_world_size(),))
        rows = 64 * dist.get_world_size()
        full = torch.full((rows, 32), 0.02, dtype=torch.bfloat16, device="cuda")  # [rows,32]

        def build() -> tuple[_OneWeight, FusedAdam]:
            module = _OneWeight(distribute_tensor(full.clone(), mesh, [Shard(0)]))
            optimizer = FusedAdam(
                [module.weight], lr=_SUB_RESOLUTION_LR, capturable=True, master_weights=True, masters_in_state=True
            )
            return module, optimizer

        def step(module: _OneWeight, optimizer: FusedAdam, count: int) -> None:
            for index in range(count):
                module.weight.grad = torch.full_like(module.weight, 1.0 / (index + 1))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        module, optimizer = build()
        step(module, optimizer, 5)
        master = optimizer.state[module.weight]["master_param"]
        assert isinstance(master, DTensor) and master.dtype == torch.float32
        assert master.placements == module.weight.placements and master.shape == module.weight.shape
        optimizer_state = get_optimizer_state_dict(module, optimizer)
        model_state = {"weight": module.weight.detach()}
        # One checkpoint directory for the whole group: under torchrun every rank gets its own `tmp_path`.
        shared = [str(tmp_path / "ckpt")]
        dist.broadcast_object_list(shared, src=0)
        checkpoint = shared[0]
        dcp.save({"model": model_state, "optim": optimizer_state}, checkpoint_id=checkpoint)
        master_local_at_save = master.to_local().clone()
        step(module, optimizer, 5)

        resumed_module, resumed_optimizer = build()
        loaded = {
            "model": {"weight": resumed_module.weight.detach()},
            "optim": get_optimizer_state_dict(resumed_module, resumed_optimizer),
        }
        # Fresh optimizer: no state yet, so the load fills the structure DCP needs through the model key only, then the
        # optimizer state is loaded through the setter (the framework's restore path).
        dcp.load({"model": loaded["model"]}, checkpoint_id=checkpoint)
        with torch.no_grad():
            resumed_module.weight.copy_(loaded["model"]["weight"])
        step(resumed_module, resumed_optimizer, 1)  # materialize the optimizer state shape for the resharding load
        optim_loaded = get_optimizer_state_dict(resumed_module, resumed_optimizer)
        dcp.load({"optim": optim_loaded}, checkpoint_id=checkpoint)
        set_optimizer_state_dict(resumed_module, resumed_optimizer, optim_state_dict=optim_loaded)
        with torch.no_grad():
            resumed_module.weight.copy_(
                loaded["model"]["weight"]
            )  # the probe step above moved nothing visible, but be exact
        restored_master = resumed_optimizer.state[resumed_module.weight]["master_param"]
        assert isinstance(restored_master, DTensor) and restored_master.dtype == torch.float32
        assert restored_master.placements == module.weight.placements
        torch.testing.assert_close(restored_master.to_local(), master_local_at_save, rtol=0, atol=0)
        step(resumed_module, resumed_optimizer, 5)
        torch.cuda.synchronize()
        torch.testing.assert_close(resumed_module.weight.to_local(), module.weight.to_local(), rtol=0, atol=0)
        assert not torch.equal(module.weight.to_local(), full[: rows // dist.get_world_size()]), (
            "the parameter did move"
        )
    finally:
        if owns_group:
            dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.GPU
def test_dtensor_checkpoint_written_without_masters_loads_through_the_template_hook(tmp_path) -> None:
    """A run that saved in the side-list mode is resumed with `masters_in_state=True` through the framework's path:
    `OptimizersContainer.state_dict()` builds the load template, `checkpoint/dcp.py`'s hook caller lets the optimizer
    drop the master leaves the checkpoint does not hold, the strict `dcp.load` succeeds, and
    `OptimizersContainer.load_state_dict` rebuilds the masters from the loaded parameters (not exact, by design)."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor, init_device_mesh

    from cosmos_framework.checkpoint.dcp import _prepare_optimizer_state_dict_for_load
    from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer

    owns_group = _init_process_group_once()
    try:
        mesh = init_device_mesh("cuda", (dist.get_world_size(),))
        full = torch.full((64 * dist.get_world_size(), 32), 0.02, dtype=torch.bfloat16, device="cuda")  # [rows,32]

        def build(masters_in_state: bool) -> tuple[_OneWeight, FusedAdam, OptimizersContainer]:
            module = _OneWeight(distribute_tensor(full.clone(), mesh, [Shard(0)]))
            optimizer = FusedAdam(
                [module.weight], lr=_LR, capturable=True, master_weights=True, masters_in_state=masters_in_state
            )
            module.weight.grad = torch.full_like(module.weight, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            return module, optimizer, OptimizersContainer.from_optimizers(module, [optimizer])

        module, side_list, container = build(masters_in_state=False)
        saved = container.state_dict()
        assert not any(key.endswith(".master_param") for key in saved)
        shared = [str(tmp_path / "ckpt")]
        dist.broadcast_object_list(shared, src=0)
        checkpoint = shared[0]
        dcp.save({"optim": saved}, checkpoint_id=checkpoint)

        resumed_module, in_state, resumed_container = build(masters_in_state=True)
        with torch.no_grad():
            resumed_module.weight.copy_(module.weight)
        template = resumed_container.state_dict()
        assert any(key.endswith(".master_param") for key in template)
        _prepare_optimizer_state_dict_for_load(resumed_container, template, set(saved))
        assert not any(key.endswith(".master_param") for key in template)
        dcp.load({"optim": template}, checkpoint_id=checkpoint)
        resumed_container.load_state_dict(template)
        master = in_state.state[resumed_module.weight]["master_param"]
        assert isinstance(master, DTensor) and master.dtype == torch.float32
        torch.testing.assert_close(master.to_local(), resumed_module.weight.to_local().float(), rtol=0, atol=0)
        torch.testing.assert_close(
            in_state.state[resumed_module.weight]["exp_avg"].to_local(),
            side_list.state[module.weight]["exp_avg"].to_local(),
            rtol=0,
            atol=0,
        )
        in_state.step()  # the side list is re-aliased to the rebuilt masters
        assert in_state.param_groups_master[0]["params"][0] is in_state.state[resumed_module.weight]["master_param"]
    finally:
        if owns_group:
            dist.destroy_process_group()

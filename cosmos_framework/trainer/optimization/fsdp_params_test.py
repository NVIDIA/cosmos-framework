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

r"""Multi-GPU tests for the FP32-parameter / BF16-compute training setup.

Validates the invariant that ``Dion2WithAuxAdamW`` and ``MuonWithAuxAdamW`` now depend
on: the parameter the optimizer steps is FP32, while the forward/backward runs in BF16
because FSDP2's ``MixedPrecisionPolicy`` down-casts for compute and all-gather. That is
what makes optimizer-side FP32 master weights redundant, so it is worth checking end to
end rather than inferring it from the config.

Most of these want a real multi-rank FSDP2 mesh (``world_size > 1`` is what exercises
DION2's all-to-all path and any gradient reduction at all), so they are L1 and launched
under ``torchrun`` on a GPU node:

    torchrun --standalone --nproc_per_node=2 -m pytest -v -s -p no:randomly \
        projects/cosmos3/cosmos3/utils/fsdp_params_test.py --L1

Every rank runs every test, so the collectives inside them stay in lockstep only while all
ranks agree on collection order: hence ``-p no:randomly`` (each rank is its own pytest
process, and pytest-randomly would otherwise seed from the clock and shuffle them
differently) and no ``-n``/xdist. A plain ``pytest ... --L1`` still checks the dtype and
optimizer plumbing at ``world_size=1`` -- the fixture stands up a single-rank group on a
free port -- but skips :func:`test_sharded_params_are_dtensors`, leaving the sharded DION2
path untested.

The two tests that need neither a mesh nor a process group are L0, so they run in the
per-MR GPU job: :func:`test_low_precision_params_are_rejected` and
:func:`test_fused_adam_default_tracks_param_dtype`.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator

import pytest

torch = pytest.importorskip("torch")
# Dion2/Muon import transformer_engine at module scope, so it gates this whole module.
pytest.importorskip("transformer_engine")

import torch.nn as nn  # noqa: E402
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh  # noqa: E402
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard  # noqa: E402
from torch.distributed.tensor import DTensor  # noqa: E402

from cosmos_framework.parallelism.context import get_local_tensor_if_DTensor  # noqa: E402
from cosmos_framework.trainer.optimization.dion2_with_aux_adamw import Dion2WithAuxAdamW  # noqa: E402
from cosmos_framework.trainer.optimization.muon_with_aux_adamw import MuonWithAuxAdamW  # noqa: E402
from cosmos_framework.trainer.optimization.optimizer_factory import _needs_master_weights  # noqa: E402

_HIDDEN = 64
_VOCAB = 128
_SEQ = 8
_LR = 1e-3
_COMPUTE_DTYPE = torch.bfloat16

_OPTIMIZER_CLASSES = (Dion2WithAuxAdamW, MuonWithAuxAdamW)
_OPTIMIZER_IDS = [cls.__name__ for cls in _OPTIMIZER_CLASSES]


class _ToyModel(nn.Module):
    """Smallest model that exercises both optimizer sides.

    The four hidden ``nn.Linear`` weights share one shape so DION2 batches them
    world_size at a time (its all-to-all requires a uniform batch); the embedding, norm
    and output head land on the auxiliary AdamW side.
    """

    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(_VOCAB, _HIDDEN)
        self.layers = nn.ModuleList([nn.Linear(_HIDDEN, _HIDDEN, bias=False) for _ in range(4)])
        self.norm = nn.LayerNorm(_HIDDEN)
        self.lm_head = nn.Linear(_HIDDEN, _VOCAB, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.embed_tokens(tokens)  # [B,T,H]
        for layer in self.layers:
            hidden = torch.relu(layer(hidden))  # [B,T,H]
        return self.lm_head(self.norm(hidden))  # [B,T,V]


def _init_process_group() -> None:
    """Join the ``torchrun`` group, or stand up a single-rank one for a plain pytest run.

    ``torchrun`` populates RANK/WORLD_SIZE/LOCAL_RANK but does not initialize
    ``torch.distributed`` itself. Without those (a bare ``pytest``, including one xdist
    worker among several) we rendezvous on a free localhost port so concurrent workers
    cannot collide on a fixed one.
    """
    launched_by_torchrun = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if not launched_by_torchrun:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            _, port = sock.getsockname()
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(port))

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if launched_by_torchrun:
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
    else:
        torch.distributed.init_process_group(backend="nccl", init_method="env://", rank=0, world_size=1)


@pytest.fixture(scope="module")
def mesh() -> Iterator[DeviceMesh]:
    """A one-dimensional mesh over however many ranks the test was launched with."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    we_initialized = not torch.distributed.is_initialized()
    if we_initialized:
        _init_process_group()
    try:
        yield init_device_mesh("cuda", (torch.distributed.get_world_size(),))
    finally:
        # Only tear down a group this module created; another module's fixture may own it.
        if we_initialized:
            torch.distributed.destroy_process_group()


@pytest.fixture
def sharded_model(mesh: DeviceMesh) -> _ToyModel:
    """Build the model in FP32 and shard it with a BF16-compute policy.

    Mirrors ``OmniMoTModel.build_net``: the parameters are already in their storage dtype
    (here FP32) before ``fully_shard`` runs, because each FSDP unit records its params'
    dtype as it is built.

    Function-scoped: the stepping tests below mutate the weights.
    """
    torch.manual_seed(0)
    model = _ToyModel().to(device="cuda", dtype=torch.float32)
    mp_policy = MixedPrecisionPolicy(param_dtype=_COMPUTE_DTYPE, reduce_dtype=torch.float32)
    for layer in model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp_policy)
    fully_shard(model, mesh=mesh, mp_policy=mp_policy)
    return model


def _forward(model: _ToyModel) -> torch.Tensor:
    """Forward on a fixed batch; returns the raw (pre-loss) output."""
    tokens = torch.randint(0, _VOCAB, (2, _SEQ), device="cuda")
    return model(tokens)  # [B,T,V]


def _step_once(model: _ToyModel) -> None:
    """Forward + backward on a fixed batch, leaving gradients on the params."""
    _forward(model).float().pow(2).mean().backward()


def _build_optimizer(model: _ToyModel, optimizer_cls: type) -> torch.optim.Optimizer:
    optimizer = optimizer_cls(list(model.parameters()), lr=_LR, weight_decay=0.1, capturable=True)
    optimizer.categorize_params(model)
    return optimizer


@pytest.mark.L1
@pytest.mark.GPU
def test_sharded_params_stay_fp32(sharded_model: _ToyModel) -> None:
    """The parameters the optimizer will step must be FP32 after sharding."""
    for name, param in sharded_model.named_parameters():
        assert param.dtype == torch.float32, f"{name}: param dtype {param.dtype} != float32"
        local = get_local_tensor_if_DTensor(param)
        assert local.dtype == torch.float32, f"{name}: local shard dtype {local.dtype} != float32"


@pytest.mark.L1
@pytest.mark.GPU
def test_sharded_params_are_dtensors(sharded_model: _ToyModel) -> None:
    """Sharding is what makes the rest of this module a test of the distributed path."""
    if torch.distributed.get_world_size() == 1:
        pytest.skip("world_size=1: params are not DTensors, so the sharded DION2 path is untested")
    assert isinstance(next(sharded_model.parameters()), DTensor), "expected sharded DTensor params"


@pytest.mark.L1
@pytest.mark.GPU
def test_forward_computes_in_bf16(sharded_model: _ToyModel) -> None:
    """The forward must produce a BF16 activation even though every param is FP32.

    The output dtype is the reliable signal here, and it is sufficient: FSDP casts the
    forward inputs to ``param_dtype``, so had the weights reached the matmul in FP32 the
    result would have been promoted to FP32 rather than staying BF16. Reading
    ``module.weight.dtype`` from a hook would be racing FSDP's own pre-forward unshard
    and post-forward reshard hooks instead.
    """
    output = _forward(sharded_model)
    assert output.dtype == _COMPUTE_DTYPE, f"forward produced {output.dtype} != {_COMPUTE_DTYPE}"


@pytest.mark.L1
@pytest.mark.GPU
def test_grads_reduce_in_fp32(sharded_model: _ToyModel) -> None:
    """``reduce_dtype`` must leave the gradient in FP32, matching the FP32 param."""
    _step_once(sharded_model)
    for name, param in sharded_model.named_parameters():
        assert param.grad is not None, f"{name}: no gradient"
        assert param.grad.dtype == torch.float32, f"{name}: grad dtype {param.grad.dtype} != float32"
    sharded_model.zero_grad(set_to_none=True)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize("optimizer_cls", _OPTIMIZER_CLASSES, ids=_OPTIMIZER_IDS)
def test_optimizer_keeps_no_masters(sharded_model: _ToyModel, optimizer_cls: type) -> None:
    """Two steps must move the FP32 params in place, with no master-weight side table."""
    optimizer = _build_optimizer(sharded_model, optimizer_cls)
    assert not hasattr(optimizer, "param_groups_master"), (
        f"{optimizer_cls.__name__} still exposes param_groups_master; "
        "LowPrecisionCallback and DistillationTrainer would treat it as a master-weight optimizer"
    )
    assert not hasattr(optimizer, "master_weights"), f"{optimizer_cls.__name__} still exposes master_weights"

    before = {name: get_local_tensor_if_DTensor(p).detach().clone() for name, p in sharded_model.named_parameters()}
    for _ in range(2):
        _step_once(sharded_model)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    for name, param in sharded_model.named_parameters():
        local = get_local_tensor_if_DTensor(param)
        assert local.dtype == torch.float32, f"{name}: param dtype drifted to {local.dtype}"
        assert not torch.equal(local, before[name]), f"{name}: unchanged after two steps"
    for param in sharded_model.parameters():
        for key, value in optimizer.state[param].items():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                assert value.dtype == torch.float32, f"state[{key}] dtype {value.dtype} != float32"


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize("optimizer_cls", _OPTIMIZER_CLASSES, ids=_OPTIMIZER_IDS)
def test_state_dict_round_trip_stays_fp32(sharded_model: _ToyModel, optimizer_cls: type) -> None:
    """A resume must return the moments in FP32, bit-for-bit.

    This is the claim that let ``load_state_dict`` drop its ``.float()`` calls: the base
    class casts state to the param dtype, which the FP32-param invariant makes FP32.

    Steps first, because empty optimizer state would make the round trip vacuous.
    """
    optimizer = _build_optimizer(sharded_model, optimizer_cls)
    _step_once(sharded_model)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    saved = optimizer.state_dict()
    expected = {
        (id(p), key): get_local_tensor_if_DTensor(value).detach().clone()
        for p in sharded_model.parameters()
        for key, value in optimizer.state[p].items()
        if isinstance(value, torch.Tensor) and value.is_floating_point()
    }

    resumed = _build_optimizer(sharded_model, optimizer_cls)
    resumed.load_state_dict(saved)

    for param in sharded_model.parameters():
        for key, value in resumed.state[param].items():
            if not (isinstance(value, torch.Tensor) and value.is_floating_point()):
                continue
            local = get_local_tensor_if_DTensor(value)
            assert local.dtype == torch.float32, f"restored state[{key}] dtype {local.dtype} != float32"
            reference = expected.get((id(param), key))
            assert reference is not None, f"restored unexpected state key {key}"
            assert torch.equal(local, reference), f"restored state[{key}] differs from the saved tensor"


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.parametrize("optimizer_cls", _OPTIMIZER_CLASSES, ids=_OPTIMIZER_IDS)
def test_low_precision_params_are_rejected(optimizer_cls: type) -> None:
    """A BF16 param and an explicit ``master_weights`` must both fail loudly.

    Construction is validated before any collective, so this needs no mesh.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    bf16_param = nn.Parameter(torch.zeros(_HIDDEN, _HIDDEN, device="cuda", dtype=_COMPUTE_DTYPE))
    with pytest.raises(ValueError, match="FP32"):
        optimizer_cls([bf16_param], lr=_LR, capturable=True)

    fp32_param = nn.Parameter(torch.zeros(_HIDDEN, _HIDDEN, device="cuda", dtype=torch.float32))
    with pytest.raises(ValueError, match="master_weights"):
        optimizer_cls([fp32_param], lr=_LR, capturable=True, master_weights=True)


@pytest.mark.L0
@pytest.mark.GPU
def test_fused_adam_default_tracks_param_dtype() -> None:
    """The factory must stop asking FusedAdam for a master copy of an FP32 param."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    fp32 = nn.Parameter(torch.zeros(4, device="cuda", dtype=torch.float32))
    bf16 = nn.Parameter(torch.zeros(4, device="cuda", dtype=_COMPUTE_DTYPE))
    assert _needs_master_weights([fp32]) is False, "FP32 params should not ask for master weights"
    assert _needs_master_weights([bf16]) is True, "BF16 params still need master weights"
    assert _needs_master_weights([{"params": [fp32, bf16]}]) is True, "a mixed group needs master weights"

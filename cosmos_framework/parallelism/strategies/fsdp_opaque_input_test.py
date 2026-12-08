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

"""An opaque forward input skips FSDP2's input walk without changing forward or backward."""

import dataclasses
from datetime import timedelta
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from torch.distributed.fsdp._common_utils import collect_grad_tensors
from torch.multiprocessing import spawn

from cosmos_framework.parallelism.strategies.fsdp_opaque_input import (
    FSDPOpaqueInput,
    holds_grad_tensors,
    unwrap_fsdp_opaque_inputs,
)


@dataclasses.dataclass
class _Item:
    tokens: torch.Tensor
    shape: tuple[int, ...]


class _Pair(NamedTuple):
    first: Any
    second: Any


@dataclasses.dataclass
class _Pack:
    items: list[_Item]
    lengths: list[int]
    extra: dict[str, Any]


@dataclasses.dataclass(slots=True)
class _SlottedBase:
    weight: Any


@dataclasses.dataclass
class _ChildOfSlotted(_SlottedBase):
    note: str = ""


def _pack(grad_leaf: torch.Tensor | None) -> _Pack:
    items = [_Item(torch.zeros(3), (3, 1, 1)) for _ in range(4)]
    extra: dict[str, Any] = {"pair": _Pair(torch.ones(2), [1, 2, (3, 4)]), "none": None}
    if grad_leaf is not None:
        extra["deep"] = [{"leaf": _Pair(1, grad_leaf)}]
    return _Pack(items, [3] * 4, extra)


@pytest.mark.L0
@pytest.mark.CPU
def test_holds_grad_tensors_agrees_with_fsdp_walk() -> None:
    grad_leaf = torch.ones(2, requires_grad=True)
    for value in (_pack(None), _pack(grad_leaf), [_pack(None), {"x": grad_leaf}], (1, "a", None), grad_leaf):
        assert holds_grad_tensors(value) == bool(collect_grad_tensors(value))
    cyclic: list[Any] = [torch.zeros(1)]
    cyclic.append(cyclic)
    assert not holds_grad_tensors(cyclic)
    # Attributes outside the dataclass fields count too, so a False never hides a tensor from FSDP2.
    pack = _pack(None)
    pack.cache = grad_leaf  # type: ignore[attr-defined]
    assert holds_grad_tensors(pack)
    # A field inherited from a slotted dataclass is not in the child's __dict__, but FSDP2 visits it.
    child = _ChildOfSlotted(weight=grad_leaf)
    assert "weight" not in vars(child)
    assert holds_grad_tensors(child) == bool(collect_grad_tensors(child)) is True


class _Consumer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((3,), 2.0))
        self.register_forward_pre_hook(unwrap_fsdp_opaque_inputs, with_kwargs=True)

    def forward(self, packed_seq: _Pack, scale: float = 1.0) -> torch.Tensor:  # -> []
        assert isinstance(packed_seq, _Pack)
        return sum((item.tokens * self.weight).sum() for item in packed_seq.items) * scale


@pytest.mark.L0
@pytest.mark.CPU
def test_prepended_hooks_see_the_holder_and_forward_sees_the_value() -> None:
    module = _Consumer()
    seen: list[type] = []
    module.register_forward_pre_hook(
        lambda _module, args, kwargs: seen.append(type(kwargs["packed_seq"])), prepend=True, with_kwargs=True
    )
    pack = _pack(None)
    for item in pack.items:
        item.tokens = torch.arange(3.0)
    assert module(packed_seq=FSDPOpaqueInput(pack), scale=2.0).item() == module(packed_seq=pack, scale=2.0).item()
    assert seen == [FSDPOpaqueInput, _Pack]


def _fsdp_parity(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=1, timeout=timedelta(seconds=90))
    try:
        module = _Consumer().cuda()
        fully_shard(module)
        pack = _pack(None)
        for item in pack.items:
            item.tokens = torch.arange(3.0, device="cuda")
        grads = []
        for packed in (pack, FSDPOpaqueInput(pack)):
            module.zero_grad()
            loss = module(packed_seq=packed)
            loss.backward()
            grads.append((loss.detach().clone(), module.weight.grad.full_tensor().clone()))
        torch.testing.assert_close(grads[0][0], grads[1][0], rtol=0, atol=0)
        torch.testing.assert_close(grads[0][1], grads[1][1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FSDP2 parity")
def test_fsdp2_forward_and_backward_match_with_the_holder(tmp_path: Path) -> None:
    spawn(_fsdp_parity, args=((tmp_path / "rendezvous").as_uri(),), nprocs=1, join=True)

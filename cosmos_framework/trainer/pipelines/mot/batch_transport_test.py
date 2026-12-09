# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CP transport must preserve compiled metadata layouts and release unused tensor storage promptly."""

import gc
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch._dynamo.testing import CompileCounterWithBackend
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.multiprocessing import spawn

from cosmos_framework.data.sequence_packing.common.sequence import PackedSequence
from cosmos_framework.data.sequence_packing.common.sequence_pack_metadata import (
    SequencePackMetadata,
    prepare_sequence_pack_metadata,
)
from cosmos_framework.data.sequence_packing.generator.packing_test_utils import make_packer
from cosmos_framework.data.sequence_packing.generator.training_template import TrainingPackingTemplate
from cosmos_framework.trainer.pipelines.mot.batch_transport import (
    _pack_host_tensors,
    _unpack_host_tensors,
    broadcast_prepared_batch,
    prepare_batch_transport,
)


@contextmanager
def _disabled_cyclic_gc() -> Iterator[None]:
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@pytest.mark.L0
@pytest.mark.CPU
def test_prepared_batch_releases_tensors_without_gc() -> None:
    with _disabled_cyclic_gc():
        tokens = torch.arange(2048)  # [N], above the CPU-header threshold
        reference = weakref.ref(tokens)
        payload = {"tokens": tokens, "alias": [tokens]}
        prepared = prepare_batch_transport(payload)
        assert len(prepared.tensors) == 1 and prepared.tensors[0] is tokens
        del payload, tokens
        assert reference() is not None
        del prepared
        assert reference() is None


class _MetadataConsumer(torch.nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.weight: torch.nn.Parameter = torch.nn.Parameter(torch.eye(8, device=device))  # [D,D]

    def forward(self, pack: dict[str, torch.Tensor]) -> torch.Tensor:  # [N,D], metadata [M] -> []
        causal = pack["tokens"][pack["_causal_indices"]] @ self.weight  # [N_causal,D]
        full = pack["tokens"][pack["_full_indices"]] @ self.weight  # [N_full,D]
        result = causal.square().mean() + full.square().mean()  # []
        for key, tensor in pack.items():
            if key != "tokens":
                result = result + tensor.float().mean() * 1e-5  # []
        return result


def _make_payload(rank: int, window: int, device: torch.device, captions: bool) -> dict[str, Any]:
    length = 1024 + rank * 128 + window * 256
    splits = [7, length, 11, length + 32]
    text_indexes = torch.cat((torch.arange(7), torch.arange(7 + length, 18 + length)))  # [18]
    metadata = prepare_sequence_pack_metadata(
        sample_lens=[sum(splits[:2]), sum(splits[2:])],
        split_lens=splits,
        attn_modes=["causal", "full", "causal", "full"],
        packed_und_token_indexes=text_indexes,
        device=device,
        text_caption_lens=[[3, 4], [5, 6]] if captions else None,
    )
    # Exercise an owner whose metadata is itself a view; the cache must stay unchanged.
    if rank % 2:
        for field in fields(metadata):
            value = getattr(metadata, field.name)
            if isinstance(value, torch.Tensor):
                padded = torch.cat((value.new_zeros(3), value))  # [N_metadata+3]
                object.__setattr__(metadata, field.name, padded[3:])  # [N_metadata]
    tokens = torch.arange(sum(splits) * 8, device=device, dtype=torch.float32).reshape(-1, 8) / 10000  # [N,D]
    return {
        # Force nonzero and changing offsets in the receiver's int32 and int64 buckets.
        "prefix32": torch.zeros(1100 + rank * 13 + window * 17, device=device, dtype=torch.int32),  # [N_prefix]
        "prefix64": torch.zeros(1100 + rank * 11 + window * 19, device=device, dtype=torch.int64),  # [N_prefix]
        "metadata": metadata,
        "tokens": tokens,
        "alias": tokens,
        "empty": torch.empty(0, device=device),  # [0]
        "scalar": torch.tensor(float(rank), device=device),  # []
    }


def _compiled_rotation_check(rank: int, rendezvous: str, world_size: int, cuda: bool, captions: bool) -> None:
    torch.set_num_threads(1)
    if cuda:
        torch.cuda.set_device(rank)
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=600),
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        counter = CompileCounterWithBackend("inductor" if cuda else "aot_eager")
        model = _MetadataConsumer(device)
        reference = _MetadataConsumer(device)
        compiled = torch.compile(checkpoint_wrapper(model), backend=counter, fullgraph=True, dynamic=True)
        for window in range(2):
            payload = _make_payload(rank, window, device, captions)
            original_metadata = payload["metadata"]
            original_tensors = {
                field.name: getattr(original_metadata, field.name)
                for field in fields(original_metadata)
                if isinstance(getattr(original_metadata, field.name), torch.Tensor)
            }
            prepared = prepare_batch_transport(payload, bucket_bytes=16000 + window * 8000)
            # Every rank acts as both source and receiver, in both orders, over two windows.
            for owner in [*range(world_size), *reversed(range(world_size))]:
                received = broadcast_prepared_batch(prepared, group, owner)
                metadata = received["metadata"]
                assert isinstance(metadata, SequencePackMetadata)
                assert received["tokens"] is received["alias"]
                expected = _make_payload(owner, window, device, captions)
                torch.testing.assert_close(received["tokens"], expected["tokens"], rtol=0, atol=0)
                torch.testing.assert_close(received["scalar"], expected["scalar"], rtol=0, atol=0)
                assert received["empty"].numel() == 0
                for field in fields(metadata):
                    value = getattr(metadata, field.name)
                    if isinstance(value, torch.Tensor):
                        torch.testing.assert_close(value, getattr(expected["metadata"], field.name), rtol=0, atol=0)
                        assert value._base is None and value.storage_offset() == 0
                # Consumers can replace containers without changing the owner's cached payload.
                for key, value in original_tensors.items():
                    assert getattr(original_metadata, key) is value
                inputs = received["tokens"].detach().clone().requires_grad_(True)  # [N,D]
                reference_inputs = inputs.detach().clone().requires_grad_(True)  # [N,D]
                pack = {
                    key: value
                    for key, value in metadata.as_sequence_pack_fields().items()
                    if isinstance(value, torch.Tensor)
                }
                pack["tokens"] = inputs
                model.zero_grad(set_to_none=True)
                reference.zero_grad(set_to_none=True)
                actual = compiled(pack)  # []
                eager = reference({**pack, "tokens": reference_inputs})  # []
                actual.backward()
                eager.backward()
                torch.testing.assert_close(actual, eager)
                torch.testing.assert_close(inputs.grad, reference_inputs.grad)
                torch.testing.assert_close(model.weight.grad, reference.weight.grad)
        assert counter.frame_count == 1, f"Rank {rank} compiled {counter.frame_count} graphs across owner rotations"
        print(
            f"rank={rank} cuda={cuda} captions={captions}: one graph; forward/backward parity across two windows",
            flush=True,
        )
    finally:
        torch._dynamo.reset()
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
def test_compiled_cpu_transport_owner_rotation(tmp_path: Path) -> None:
    spawn(_compiled_rotation_check, args=((tmp_path / "cpu").as_uri(), 2, False, False), nprocs=2, join=True)


@pytest.mark.L1
@pytest.mark.parametrize("captions", [False, True])
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Four GPUs required for compiled owner rotation")
def test_compiled_cuda_transport_owner_rotation(tmp_path: Path, captions: bool) -> None:
    spawn(_compiled_rotation_check, args=((tmp_path / "cuda").as_uri(), 4, True, captions), nprocs=4, join=True)


def _subgroup_rotation_check(rank: int, rendezvous: str, cuda: bool = False) -> None:
    torch.set_num_threads(1)
    if cuda:
        torch.cuda.set_device(rank)
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    dist.init_process_group(
        "nccl" if cuda else "gloo", init_method=rendezvous, rank=rank, world_size=3, timeout=timedelta(seconds=90)
    )
    try:
        members = [1, 2]
        group = dist.new_group(members)
        if rank in members:
            with _disabled_cyclic_gc():
                tokens = torch.full((2048,), float(rank), device=device)  # [N]
                extra = tokens + 10  # [N]
                token_ref = weakref.ref(tokens)
                prepared = prepare_batch_transport({"owner": rank, "tokens": tokens, "alias": tokens, "extra": extra})
                prepared_ref = weakref.ref(prepared)
                for group_src, global_src in enumerate(members):
                    received = broadcast_prepared_batch(prepared, group, group_src=group_src)
                    assert received["owner"] == global_src
                    assert received["tokens"] is received["alias"]
                    torch.testing.assert_close(received["tokens"], torch.full_like(tokens, float(global_src)))  # [N]
                    torch.testing.assert_close(received["extra"], torch.full_like(extra, float(global_src + 10)))  # [N]
                    if rank == global_src:
                        assert received["tokens"] is tokens
                        del received
                    else:
                        base = received["tokens"]._base  # [N_bucket]
                        assert base is not None
                        references = [weakref.ref(received["tokens"]), weakref.ref(base)]
                        del base, received
                        assert all(reference() is None for reference in references)
                del prepared
                assert prepared_ref() is None
                assert token_ref() is tokens
                del tokens, extra
                assert token_ref() is None
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
def test_transport_uses_group_relative_source_rank(tmp_path: Path) -> None:
    # Both subgroup ranks differ from their global ranks, including the source at local rank zero.
    spawn(_subgroup_rotation_check, args=((tmp_path / "subgroup").as_uri(),), nprocs=3, join=True)


@pytest.mark.L1
@pytest.mark.skipif(torch.cuda.device_count() < 3, reason="Three GPUs required for subgroup transport")
def test_cuda_transport_releases_owner_and_receiver_without_gc(tmp_path: Path) -> None:
    spawn(_subgroup_rotation_check, args=((tmp_path / "cuda_subgroup").as_uri(), True), nprocs=3, join=True)


def _transport_rotation_check(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        group = dist.group.WORLD
        assert group is not None
        pack, _ = make_packer("mixed")
        template = TrainingPackingTemplate.build(pack, 2, 1)
        template.packed.prepare_sequence_pack_metadata()
        tensor = torch.arange(6000, dtype=torch.float32).reshape(60, 100) + rank  # [60,100]
        payload = {
            "tensor": tensor,
            "alias": tensor,
            "strided": tensor[:, ::2],
            "template": template,
            "ints": torch.arange(4000),
        }
        prepared = prepare_batch_transport(payload, bucket_bytes=16000)
        for owner in (0, 1, 1, 0):
            result = broadcast_prepared_batch(prepared, group, owner)
            assert result["tensor"] is result["alias"]
            torch.testing.assert_close(result["tensor"], torch.arange(6000).reshape(60, 100).float() + owner)
            torch.testing.assert_close(result["strided"], result["tensor"][:, ::2])
            assert result["template"].packed.get_sequence_pack_metadata() is not None
            bound = result["template"].bind(torch.tensor([[0.1], [0.8]]))  # [B,1]
            assert isinstance(bound, PackedSequence)
            # Consumer replacement must not corrupt a later rotation of this owner's cache.
            result["template"].packed.vision.tokens = []
            assert template.packed.vision.tokens
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
def test_transport_rotation(tmp_path: Path) -> None:
    spawn(_transport_rotation_check, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)


def _cuda_transport_scratch_reuse_check(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        group = dist.group.WORLD
        assert group is not None
        # Multiple buckets of each dtype exercise scratch reuse while NCCL is asynchronous.
        values = [
            torch.full((3000,), rank + i, dtype=dtype, device=device)
            for dtype in (torch.float32, torch.bfloat16, torch.int64)
            for i in range(15)
        ]  # list[[3000]]
        pack, _ = make_packer("vision")
        template = TrainingPackingTemplate.build(pack, 2, 1)
        template.packed.to_cuda()
        prepared = prepare_batch_transport({"values": values, "template": template}, bucket_bytes=64000)
        for owner in (0, 1):
            received = broadcast_prepared_batch(prepared, group, owner)
            packed = received["template"].bind(torch.tensor([[0.2], [0.7]]))  # [B,1]
            metadata = packed.get_sequence_pack_metadata()
            assert metadata is not None and metadata.device == device
            assert metadata.matches_layout(packed.sample_lens, packed.split_lens, packed.attn_modes, device)
            for index, tensor in enumerate(received["values"]):
                torch.testing.assert_close(tensor, torch.full_like(tensor, owner + index % 15), rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two CUDA devices required for NCCL transport parity")
def test_cuda_transport_scratch_reuse(tmp_path: Path) -> None:
    spawn(_cuda_transport_scratch_reuse_check, args=((tmp_path / "nccl_rendezvous").as_uri(),), nprocs=2, join=True)


def _host_tensor_check(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        generator = torch.Generator().manual_seed(17)
        small = {
            "scalar": torch.tensor(7),
            "times": torch.arange(5, dtype=torch.float32) / 30,
            "half": torch.randn(3, 2, generator=generator).to(torch.bfloat16),
            "flags": torch.tensor([True, False, True]),
            "empty": torch.empty(0, 4, dtype=torch.int32),
            "strided": torch.arange(12.0).view(3, 4).t(),  # not contiguous: keeps the pickled path
            "grad": torch.ones(2, requires_grad=True),  # autograd state: keeps the pickled path
        }
        payload = {"small": small, "alias": small["times"], "per_sample": [list(range(n)) for n in range(4)]}
        prepared = prepare_batch_transport(payload)
        assert len(prepared.host_tensors) == 5 and any(tensor is small["scalar"] for tensor in prepared.host_tensors)
        received = broadcast_prepared_batch(prepared if rank == 0 else None, dist.group.WORLD, 0)
        assert received["per_sample"] == payload["per_sample"]
        assert received["alias"] is received["small"]["times"]
        for name, tensor in small.items():
            value = received["small"][name]
            assert (
                value.dtype == tensor.dtype
                and value.shape == tensor.shape
                and value.requires_grad == tensor.requires_grad
            )
            torch.testing.assert_close(value.detach(), tensor.detach(), rtol=0, atol=0)
            if rank == 0:
                assert value is tensor
        if rank == 1:
            # Each receiver tensor owns its storage, as an individually unpickled tensor did.
            pointers = {
                received["small"][name].untyped_storage().data_ptr() for name in ("scalar", "times", "half", "flags")
            }
            assert len(pointers) == 4
        # When every host tensor is empty, the header's host blob has no bytes at all.
        empty = {"ids": torch.empty(0, dtype=torch.long), "mask": torch.empty(0, 4, dtype=torch.bool)}
        prepared_empty = prepare_batch_transport(empty)
        assert len(prepared_empty.host_tensors) == 2
        received_empty = broadcast_prepared_batch(prepared_empty if rank == 0 else None, dist.group.WORLD, 0)
        for name, tensor in empty.items():
            assert received_empty[name].dtype == tensor.dtype and received_empty[name].shape == tensor.shape
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
def test_small_host_tensors_arrive_exactly_with_their_own_storage(tmp_path: Path) -> None:
    spawn(_host_tensor_check, args=((tmp_path / "host").as_uri(),), nprocs=2, join=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_all_empty_host_tensors_round_trip() -> None:
    """An all-empty host blob still rebuilds each tensor's shape and dtype on the receiver."""
    tensors = [
        torch.empty(0, dtype=torch.long),
        torch.empty(0, 4, dtype=torch.bool),
        torch.empty(2, 0, dtype=torch.bfloat16),
    ]  # each with no elements
    specs, blob = _pack_host_tensors(tensors)
    assert blob == b""
    rebuilt = _unpack_host_tensors(specs, blob)
    assert len(rebuilt) == len(tensors)
    for value, tensor in zip(rebuilt, tensors, strict=True):
        assert value.dtype == tensor.dtype and value.shape == tensor.shape


@pytest.mark.L0
@pytest.mark.CPU
def test_host_tensors_with_any_layout_round_trip() -> None:
    """Layouts that cannot be viewed as bytes, such as a one-element strided slice that still reports
    itself contiguous, are copied into the blob rather than rejected."""
    tensors = [
        torch.arange(2.0, dtype=torch.float32)[::2],  # [1], stride (2,), is_contiguous() is True
        torch.arange(6, dtype=torch.long).view(2, 3).t(),  # [3,2], transposed
        torch.arange(8, dtype=torch.bfloat16)[1::3],  # [3], strided
        torch.tensor(True),  # 0-dim
    ]
    specs, blob = _pack_host_tensors(tensors)
    rebuilt = _unpack_host_tensors(specs, blob)
    for value, tensor in zip(rebuilt, tensors, strict=True):
        assert value.dtype == tensor.dtype and value.shape == tensor.shape
        assert torch.equal(value, tensor)

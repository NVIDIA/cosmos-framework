# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bounded-scratch CP transport for an owner-prepared training payload."""

import pickle
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.data.sequence_packing.common.sequence_pack_metadata import SequencePackMetadata

# CPU tensors below this size travel in the header rather than in a typed bucket.
_HOST_TENSOR_BYTES = 4096
# Offsets of host tensors in the header blob, so every dtype can view its bytes in place.
_HOST_TENSOR_ALIGNMENT = 16
# Leaves that both walks return unchanged. A container holding only these (per-sample token-id
# lists, plan fields) is copied in one call instead of visiting each element: the per-element
# recursion over a few hundred samples' lists dominated rebuilding a large payload.
_SCALAR_TYPES = frozenset((int, float, bool, str, bytes, type(None)))


def _holds_only_scalars(values: Any) -> bool:
    return all(type(value) in _SCALAR_TYPES for value in values)


@dataclass(frozen=True)
class _TensorSlot:
    index: int
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class _HostTensorSlot:
    """A small CPU tensor carried as bytes of the header's host blob."""

    index: int


@dataclass(frozen=True)
class _DataclassNode:
    cls: type
    values: dict[str, Any]


@dataclass
class PreparedBatch:
    """One owner's cached tree, with tensor identities and transport buckets resolved once.

    ``header`` is the pickled ``(skeleton, buckets, specs, host_specs, host_blob)`` the owner
    sends. It is serialized here, when the owner prepares its batch, so receivers do not wait
    for the owner to pickle the tree at the slot it broadcasts.
    """

    skeleton: Any
    tensors: list[torch.Tensor]
    buckets: list[list[int]]
    specs: list[tuple[tuple[int, ...], torch.dtype]]
    host_tensors: list[torch.Tensor]
    header: torch.Tensor  # [N_header_bytes] uint8


def _travels_as_host_bytes(tensor: torch.Tensor) -> bool:
    """Whether a small CPU tensor can be rebuilt exactly from its raw bytes, shape and dtype.

    Pickling a tensor runs a separate ``torch.save`` for it, and unpickling a ``torch.load``.
    Both cost a fraction of a millisecond each, and a pack of a few hundred samples carries
    hundreds of small bookkeeping tensors (per-item action dims and frame timestamps), which
    made the header the slowest part of a large broadcast. Anything that raw bytes would not
    reproduce -- autograd state, subclasses, non-strided or quantized layouts, conjugate
    views, strides -- keeps the ordinary pickled path.
    """
    return (
        type(tensor) is torch.Tensor
        and tensor.layout == torch.strided
        and not tensor.requires_grad
        and not tensor.is_quantized
        and not tensor.is_complex()
        and tensor.is_contiguous()
    )


def _extract_transport_tree(
    node: Any,
    tensors: list[torch.Tensor],
    slots: dict[int, _TensorSlot],
    host_tensors: list[torch.Tensor],
    host_slots: dict[int, _HostTensorSlot],
) -> Any:
    """Keep recursion at module scope so a closure cannot retain tensor leaves until cyclic GC."""
    if isinstance(node, torch.Tensor):
        if node.device.type == "cpu" and node.numel() * node.element_size() < _HOST_TENSOR_BYTES:
            if not _travels_as_host_bytes(node):
                return node
            if id(node) not in host_slots:
                host_slots[id(node)] = _HostTensorSlot(len(host_tensors))
                host_tensors.append(node)
            return host_slots[id(node)]
        if id(node) not in slots:
            slots[id(node)] = _TensorSlot(len(tensors), tuple(node.shape), node.dtype)
            tensors.append(node)
        return slots[id(node)]
    if is_dataclass(node) and not isinstance(node, type):
        values = {field.name: getattr(node, field.name) for field in fields(node)}
        values.update(getattr(node, "__dict__", {}))
        return _DataclassNode(
            type(node),
            {
                key: _extract_transport_tree(value, tensors, slots, host_tensors, host_slots)
                for key, value in values.items()
            },
        )
    if type(node) is list and _holds_only_scalars(node):
        return list(node)
    if type(node) is dict and _holds_only_scalars(node.values()):
        return dict(node)
    if type(node) is tuple and _holds_only_scalars(node):
        return node
    if isinstance(node, dict):
        return {
            key: _extract_transport_tree(child, tensors, slots, host_tensors, host_slots) for key, child in node.items()
        }
    if isinstance(node, list):
        return [_extract_transport_tree(child, tensors, slots, host_tensors, host_slots) for child in node]
    if isinstance(node, tuple):
        children = [_extract_transport_tree(child, tensors, slots, host_tensors, host_slots) for child in node]
        return type(node)(*children) if hasattr(node, "_fields") else tuple(children)
    return node


def _pack_host_tensors(
    host_tensors: list[torch.Tensor],
) -> tuple[list[tuple[int, tuple[int, ...], torch.dtype]], bytes]:
    """Lay the small CPU tensors end to end in one aligned byte blob."""
    specs: list[tuple[int, tuple[int, ...], torch.dtype]] = []
    end = 0
    for tensor in host_tensors:
        start = -(-end // _HOST_TENSOR_ALIGNMENT) * _HOST_TENSOR_ALIGNMENT
        specs.append((start, tuple(tensor.shape), tensor.dtype))
        end = start + tensor.numel() * tensor.element_size()
    blob = torch.zeros(end, dtype=torch.uint8)  # [N_host_bytes]
    for (start, shape, dtype), tensor in zip(specs, host_tensors, strict=True):
        # Copy through a typed view of the blob instead of viewing the tensor as bytes: a tensor can
        # report itself contiguous with a non-unit stride (a one-element strided slice such as
        # x[::2]), and view(torch.uint8) rejects that layout.
        nbytes = tensor.numel() * tensor.element_size()
        blob[start : start + nbytes].view(dtype).view(shape).copy_(tensor)  # [*shape]
    return specs, blob.numpy().tobytes()


def _unpack_host_tensors(specs: list[tuple[int, tuple[int, ...], torch.dtype]], blob: bytes) -> list[torch.Tensor]:
    """Rebuild each host tensor with storage of its own, as unpickling it individually did."""
    if not specs:
        return []
    # When every host tensor is empty the blob has no bytes, and torch.frombuffer rejects an
    # empty buffer. The empty slices below still rebuild each tensor's shape and dtype.
    if blob:
        storage = torch.frombuffer(bytearray(blob), dtype=torch.uint8)  # [N_host_bytes]
    else:
        storage = torch.empty(0, dtype=torch.uint8)  # [0]
    tensors: list[torch.Tensor] = []
    for start, shape, dtype in specs:
        nbytes = torch.Size(shape).numel() * dtype.itemsize
        tensors.append(storage[start : start + nbytes].view(dtype).view(shape).clone())  # [*shape]
    return tensors


def prepare_batch_transport(value: Any, *, bucket_bytes: int = 64 * 1024 * 1024) -> PreparedBatch:
    """Extract tensor leaves without cloning latents or expanding aliased tensors twice.

    Small CPU tensors stay in the header: callers keep small bookkeeping on the host and upload
    model-facing packing metadata before preparing transport. The header carries them as one
    byte blob rather than as pickled tensors, and is serialized once here. CUDA tensors use
    typed buckets. The CPU-only test path uses the same buckets for tensors larger than the
    header threshold.
    """
    tensors: list[torch.Tensor] = []
    slots: dict[int, _TensorSlot] = {}
    host_tensors: list[torch.Tensor] = []
    host_slots: dict[int, _HostTensorSlot] = {}

    skeleton = _extract_transport_tree(value, tensors, slots, host_tensors, host_slots)
    groups: dict[tuple[torch.device, torch.dtype], list[int]] = {}
    for index, tensor in enumerate(tensors):
        groups.setdefault((tensor.device, tensor.dtype), []).append(index)
    buckets: list[list[int]] = []
    for indexes in groups.values():
        bucket: list[int] = []
        nbytes = 0
        for index in indexes:
            size = tensors[index].numel() * tensors[index].element_size()
            if bucket and nbytes + size > bucket_bytes:
                buckets.append(bucket)
                bucket, nbytes = [], 0
            bucket.append(index)
            nbytes += size
        if bucket:
            buckets.append(bucket)
    specs = [(tuple(tensor.shape), tensor.dtype) for tensor in tensors]
    host_specs, host_blob = _pack_host_tensors(host_tensors)
    header = pickle.dumps((skeleton, buckets, specs, host_specs, host_blob), protocol=pickle.HIGHEST_PROTOCOL)
    return PreparedBatch(
        skeleton,
        tensors,
        buckets,
        specs,
        host_tensors,
        torch.frombuffer(bytearray(header), dtype=torch.uint8),  # [N_header_bytes]
    )


def _rebuild_transport_tree(
    node: Any,
    tensors: list[torch.Tensor] | dict[int, torch.Tensor],
    host_tensors: list[torch.Tensor],
    device: torch.device,
) -> Any:
    """Rebuild without a recursive closure that would keep owner or receiver buffers alive."""
    if isinstance(node, _TensorSlot):
        return tensors[node.index]
    if isinstance(node, _HostTensorSlot):
        return host_tensors[node.index]
    if isinstance(node, _DataclassNode):
        # Some dataclasses contain non-init caches. Reconstruct all fields without rerunning
        # validation on device tensors; the owner's builder has already validated the layout.
        obj = node.cls.__new__(node.cls)
        for key, value in node.values.items():
            value = _rebuild_transport_tree(value, tensors, host_tensors, device)
            if (
                node.cls is SequencePackMetadata
                and isinstance(value, torch.Tensor)
                and (value._base is not None or value.storage_offset() != 0)
            ):
                # detach() leaves the bucket offset, and contiguous() is a no-op for
                # contiguous views. Both can still recompile when this rank becomes owner.
                value = value.clone(memory_format=torch.contiguous_format)  # [N_metadata]
            object.__setattr__(obj, key, value)
        return obj
    if isinstance(node, torch.device) and node.type == "cuda":
        return device
    # Fresh containers, as the element-wise rebuild below makes, so consumers cannot edit the
    # owner's cached skeleton. Tuples are immutable and come back as they are.
    if type(node) is list and _holds_only_scalars(node):
        return list(node)
    if type(node) is dict and _holds_only_scalars(node.values()):
        return dict(node)
    if type(node) is tuple and _holds_only_scalars(node):
        return node
    if isinstance(node, dict):
        return {key: _rebuild_transport_tree(value, tensors, host_tensors, device) for key, value in node.items()}
    if isinstance(node, list):
        return [_rebuild_transport_tree(value, tensors, host_tensors, device) for value in node]
    if isinstance(node, tuple):
        values = [_rebuild_transport_tree(value, tensors, host_tensors, device) for value in node]
        return type(node)(*values) if hasattr(node, "_fields") else tuple(values)
    return node


def _broadcast_header(
    local: PreparedBatch | None, group: dist.ProcessGroup, group_src: int, device: torch.device
) -> tuple[Any, list[list[int]], list[tuple[tuple[int, ...], torch.dtype]], list[torch.Tensor]] | None:
    """Send the owner's pre-pickled header; receivers return its unpickled contents, the owner None."""
    if local is not None:
        size = torch.tensor([local.header.numel()], dtype=torch.long, device=device)  # [1]
    else:
        size = torch.empty(1, dtype=torch.long, device=device)  # [1]
    dist.broadcast(size, group=group, group_src=group_src)
    if local is not None:
        payload = local.header.to(device)  # [N_header_bytes]
    else:
        payload = torch.empty(int(size.item()), dtype=torch.uint8, device=device)  # [N_header_bytes]
    dist.broadcast(payload, group=group, group_src=group_src)
    if local is not None:
        return None
    skeleton, buckets, specs, host_specs, host_blob = pickle.loads(memoryview(payload.cpu().numpy()))
    return skeleton, buckets, specs, _unpack_host_tensors(host_specs, host_blob)


def broadcast_prepared_batch(local: PreparedBatch | None, group: dist.ProcessGroup, group_src: int) -> Any:
    """Broadcast from a group-relative owner rank; receivers retain latent bucket views without unpack copies.

    Source scratch is bounded by the bucket size. A single larger tensor is sent directly.
    Neither the source's cached tensors nor its containers are changed by consumers.
    Sequence-pack metadata uses standalone storage on both owners and receivers so switching
    owners does not invalidate compiled-block guards on tensor bases and storage offsets.
    """
    source = dist.get_rank(group) == group_src
    device = (
        torch.device("cuda", torch.cuda.current_device()) if dist.get_backend(group) == "nccl" else torch.device("cpu")
    )
    if source:
        assert local is not None
        _broadcast_header(local, group, group_src, device)
        skeleton, buckets, specs, host_tensors = local.skeleton, local.buckets, local.specs, local.host_tensors
    else:
        received_header = _broadcast_header(None, group, group_src, device)
        assert received_header is not None
        skeleton, buckets, specs, host_tensors = received_header
    received: dict[int, torch.Tensor] = {}
    scratch: torch.Tensor | None = None
    if source:
        assert local is not None
        scratch_bytes = max(
            (
                sum(local.tensors[i].numel() * local.tensors[i].element_size() for i in indexes)
                for indexes in buckets
                if len(indexes) > 1
            ),
            default=0,
        )
        # Reuse one allocation even while NCCL is queued. broadcast() orders the next
        # current-stream copy after the preceding collective's consumption of this buffer.
        scratch = torch.empty((scratch_bytes + 15) // 16 * 16, dtype=torch.uint8, device=device)  # [N_scratch_bytes]
    for indexes in buckets:
        lengths = [torch.Size(specs[index][0]).numel() for index in indexes]
        count = sum(lengths)
        if source and len(indexes) == 1:
            assert local is not None
            buffer = local.tensors[indexes[0]].to(device).contiguous().view(-1)  # [N_bucket]
        elif source:
            assert local is not None and scratch is not None
            nbytes = count * local.tensors[indexes[0]].element_size()
            buffer = scratch[:nbytes].view(specs[indexes[0]][1])  # [N_bucket]
        else:
            buffer = torch.empty(count, device=device, dtype=specs[indexes[0]][1])  # [N_bucket]
        # One split yields every leaf's span of the bucket; each is then viewed at its shape.
        views = [
            piece.view(specs[index][0]) for index, piece in zip(indexes, buffer.split(lengths), strict=True)
        ]  # list[[*shape]]
        if not source:
            received.update(zip(indexes, views, strict=True))
        if source and len(indexes) > 1:
            assert local is not None
            torch._foreach_copy_(views, [local.tensors[index] for index in indexes])  # list[[*shape]]
        dist.broadcast(buffer, group=group, group_src=group_src)

    if source:
        assert local is not None
        return _rebuild_transport_tree(skeleton, local.tensors, host_tensors, device)
    return _rebuild_transport_tree(skeleton, received, host_tensors, device)

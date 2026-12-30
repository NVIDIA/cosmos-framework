# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native vLLM IPC mover: one packed buffer and one receiver transaction per stream."""

from __future__ import annotations

import math
import time
from builtins import BaseExceptionGroup
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from itertools import pairwise
from traceback import clear_frames
from typing import Any, ClassVar

import torch
from torch.multiprocessing.reductions import reduce_tensor

from cosmos_framework.posttrain.comm.transfer.flat import carve
from cosmos_framework.posttrain.comm.transfer.mover import STAGED, MoveHandle
from cosmos_framework.posttrain.comm.weight_transfer import BucketPlan, WireManifest, WireTensor, bucket_plan
from cosmos_framework.posttrain.utils.dist import run_rank_converged
from cosmos_framework.posttrain.utils.residency import untracked_allocation


def _dtype_itemsize(dtype: str) -> int:
    return getattr(torch, dtype.removeprefix("torch.")).itemsize


def _bucket_bytes(bucket: list[WireTensor]) -> int:
    return sum(math.prod(shape) * _dtype_itemsize(dtype) for _, shape, dtype in bucket)


def packed_capacity(plan: BucketPlan) -> int:
    """Byte capacity of the largest unpadded vLLM IPC bucket."""
    return max((_bucket_bytes(bucket) for bucket in plan), default=0)


def _adjacent_peak(sizes: list[int]) -> int:
    return max((a + b for a, b in pairwise(sizes)), default=max(sizes, default=0))


def _packed_order(bucket: list[WireTensor]) -> list[WireTensor]:
    # vLLM expects no padding; wider elements go first to keep every typed view aligned.
    return sorted(bucket, key=lambda entry: -_dtype_itemsize(entry[2]))


def _packed_names(plan: BucketPlan) -> list[str]:
    return [name for bucket in plan for name, _, _ in _packed_order(bucket)]


def plan_for_reserved_ipc_capacity(manifest: WireManifest, default_bytes: int) -> BucketPlan:
    """Fill the existing native allocation within the original stream's two-bucket overlap bound."""
    original = bucket_plan(manifest, default_bytes)
    largest = max((math.prod(shape) * _dtype_itemsize(dtype) for _, shape, dtype in manifest), default=0)
    if largest <= default_bytes:
        return original
    original_sizes = [_bucket_bytes(bucket) for bucket in original]
    if max(original_sizes) != largest:
        # The generic planner's historical dtype estimates may differ from the native wire widths.
        return original
    # The bucket containing the largest tensor reaches this capacity, and no bucket can exceed it.
    candidate = bucket_plan(manifest, largest, dtype_bytes=_dtype_itemsize)
    # The consumer may be using this bucket's cloned IPC tensors while the producer gathers the next.
    if _adjacent_peak([_bucket_bytes(bucket) for bucket in candidate]) > _adjacent_peak(original_sizes):
        return original
    # Native packing sorts by element width within each bucket. Keep the wire order of layerwise reload.
    if _packed_names(candidate) != _packed_names(original):
        return original
    return candidate


class NativeIpcMover:
    """Stage native descriptors; vLLM owns mapping them and loading its local TP shard.

    The common publication loop owns gathering, overlap and ACK-before-reuse. This mover
    owns storage and the receiver transaction. A failed transaction cannot be retried: vLLM
    0.30 has no rollback API, so every participating receiver must shut its engine down.
    """

    lifetime: ClassVar[str] = STAGED
    tensors_only: ClassVar[bool] = True
    retains_source: ClassVar[bool] = False
    supports_weight_shards: ClassVar[bool] = True
    # A disconnected receiver may still read its CUDA allocation after the grid discards
    # the mover. Keep only these ambiguous exports alive until the producer process exits.
    _unconfirmed_exports: ClassVar[list[torch.Tensor]] = []  # each [capacity], uint8

    def __init__(self) -> None:
        self._capacity: int = 0
        self._shard_layout: dict[str, tuple[str, tuple[int, ...], str, int, int]] = {}
        self._buffer: torch.Tensor | None = None  # [capacity], uint8
        self._handles: dict[str, tuple] = {}
        self._abort_unconfirmed: bool = False
        self.last_published_bytes: int | None = None
        self.last_ipc_pack_s: float | None = None
        self.last_received_bytes: int | None = None

    def reserve(self, buckets: list) -> None:
        for index, bucket in enumerate(buckets):
            for name, shape, _ in bucket:
                if not shape:
                    raise ValueError(f"native IPC bucket {index}: scalar tensor {name!r} is unsupported")
        self._capacity = packed_capacity(buckets)
        self._shard_layout.clear()

    def reserve_shards(self, wire_plan: BucketPlan) -> None:
        """Reserve from this rank's validated wire sizes, including whole native-loader inputs."""
        self.reserve(wire_plan)
        for bucket in wire_plan:
            offset = 0
            for name, shape, dtype in _packed_order(bucket):
                size = math.prod(shape) * _dtype_itemsize(dtype)
                self._shard_layout[name] = (name, shape, dtype, offset, size)
                offset += size

    def projection_target(self, names: Iterable[str]) -> dict[str, torch.Tensor]:
        """Borrow typed views of the single export only after its previous reader ACKed."""
        self._require_usable()
        if self._buffer is None:
            raise RuntimeError("native IPC projection requires an active publication session")
        return carve(self._buffer, [self._shard_layout[name] for name in sorted(names)])  # values: [wire_numel]

    def allocate(self) -> None:
        self._require_usable()
        if self._capacity <= 0:
            raise RuntimeError("native IPC requires a nonempty reserved bucket plan")
        # CUDA IPC requires ordinary CUDA allocations, outside trainer memory-saver mappings.
        with untracked_allocation():
            self._buffer = torch.empty(self._capacity, dtype=torch.uint8, device="cuda")  # [capacity]
        _, ipc_args = reduce_tensor(self._buffer)
        gpu_uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        # Every i4 lane owns a local target, unlike vLLM's single-controller example. The receiver
        # needs only this GPU's handle; do not exchange handles through the default FSDP group.
        self._handles = {gpu_uuid: ipc_args}

    def stage(self, obj: dict[str, torch.Tensor]) -> MoveHandle:  # values: [*wire_shape]
        self._require_usable()
        if self._buffer is None:
            raise RuntimeError("native IPC bucket staging requires an active publication session")
        started = time.perf_counter()
        descriptor = _pack_bucket(obj, self._buffer, self._handles)
        self.last_ipc_pack_s = time.perf_counter() - started  # Includes the existing stream fence.
        self.last_published_bytes = sum(descriptor["tensor_sizes"])
        return MoveHandle(kind="vllm_ipc", payload=descriptor)

    def _require_usable(self) -> None:
        if self._abort_unconfirmed:
            raise RuntimeError(
                "native IPC staging is quarantined after unconfirmed receiver shutdown; restart the worker"
            )

    def fetch(self, handle: MoveHandle) -> dict[str, Any]:
        # Mapping happens inside the vLLM worker, not in this hosting actor. Passing the native
        # descriptor avoids serializing carved tensors back through the engine RPC boundary.
        if handle.kind != "vllm_ipc":
            raise ValueError(f"native IPC received incompatible handle {handle.kind!r}")
        # WeightSync records this descriptor's payload only after the consumer accepts it.
        self.last_received_bytes = sum(handle.payload["tensor_sizes"])
        return handle.payload

    @contextmanager
    def publication_session(self, peers: tuple[Any, ...]) -> Iterator[None]:
        from cosmos_framework.posttrain.comm.weight_transfer import _resolved

        def validate() -> None:
            if len(peers) != 1:
                raise ValueError("native IPC requires exactly one colocated rollout target per policy lane")

        run_rank_converged(validate, "native IPC target validation")
        started = False
        try:
            run_rank_converged(self.allocate, "native IPC buffer preparation")
            run_rank_converged(
                lambda: _resolved(peers[0].native_init_weight_transfer({"packed": True})), "native IPC initialization"
            )
            # Mark before the call: a failed start may already have mutated a receiver.
            started = True
            run_rank_converged(lambda: _resolved(peers[0].native_start_weight_update()), "native IPC start")
            yield
            run_rank_converged(lambda: _resolved(peers[0].native_finish_weight_update()), "native IPC finish")
        except BaseException as update_error:
            if self._shard_layout:
                # A retained projection failure must not pin borrowed export or gather views.
                # The mover itself still owns the export through the shutdown acknowledgement.
                clear_frames(update_error.__traceback__)
            if started:
                try:
                    run_rank_converged(lambda: _resolved(peers[0].native_abort_weight_update()), "native IPC abort")
                except BaseException as stop_error:
                    self._abort_unconfirmed = True
                    if self._buffer is not None:
                        self._unconfirmed_exports.append(self._buffer)
                    raise BaseExceptionGroup(
                        f"native IPC publication failed ({update_error}); receiver shutdown unconfirmed ({stop_error}); "
                        "staging is quarantined until worker exit",
                        [update_error, stop_error],
                    ) from None
            raise
        finally:
            self.release_staged()

    def release_staged(self) -> None:
        if self._abort_unconfirmed:
            return
        allocated = self._buffer is not None
        self._handles = {}
        self._buffer = None
        if allocated:
            # The common loop drains all reads before session exit; finish or engine shutdown
            # releases receiver mappings before producer storage is collected.
            torch.cuda.ipc_collect()

    def close(self) -> None:
        self.release_staged()


def _pack_bucket(
    state: dict[str, torch.Tensor],  # values: [*wire_shape]
    buffer: torch.Tensor,  # [capacity], uint8
    handles: dict[str, tuple],
) -> dict[str, Any]:
    """Pack locally, without advancing a source iterator or entering an FSDP collective."""
    names, shapes, dtypes, sizes = [], [], [], []
    offset = 0
    entries = [(name, tuple(t.shape), str(t.dtype)) for name, t in state.items()]
    for name, _, _ in _packed_order(entries):
        tensor = state[name]  # [*wire_shape]
        flat = tensor.contiguous().view(torch.uint8).reshape(-1)  # [tensor_bytes]
        size = flat.numel()
        target = buffer[offset : offset + size]  # [tensor_bytes]
        if not target.is_set_to(flat):  # Projected slices already occupy their final byte ranges.
            target.copy_(flat)
        names.append(name)
        shapes.append(list(tensor.shape))
        dtypes.append(str(tensor.dtype).removeprefix("torch."))
        sizes.append(size)
        offset += size
    # Fence writes before sending the handle. The receiver fences reads even on failure.
    torch.cuda.current_stream().synchronize()
    return dict(names=names, shapes=shapes, dtype_names=dtypes, tensor_sizes=sizes, ipc_handles=handles)

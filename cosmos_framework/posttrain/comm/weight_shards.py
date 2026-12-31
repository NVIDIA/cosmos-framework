# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Loader-derived TP slices, projected only after the policy's full-tensor gather.

Plans contain pure tensor-view operations, never executable loader code. The receiver supplies
transferred slices at cached native destinations for qualified layers; other layers receive full
tensors through their native loaders. Padding, repacking and storage restoration retain
the native reload lifecycle.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

if TYPE_CHECKING:
    from cosmos_framework.posttrain.comm.weight_shard_reload import ShardReload


# Keep the producer independent of vLLM. Importing its loader changes the process-wide
# CUDA SDPA backend, including the trainer's vision attention. Check parity in a separate process.
ALLOWED_SHARD_OPS = frozenset(
    {
        "narrow",
        "view",
        "reshape",
        "__getitem__",
        "unsqueeze",
        "squeeze",
        "transpose",
        "t",
        "permute",
        "flatten",
        "contiguous",
        "chunk",
        "unbind",
    }
)


def encode(value: Any) -> Any:
    """JSON representation of the native recorder's view-operation arguments."""
    if isinstance(value, slice):
        return {"slice": [value.start, value.stop, value.step]}
    if isinstance(value, torch.dtype):
        return {"dtype": str(value).removeprefix("torch.")}
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise NotImplementedError(f"unsupported weight slice argument {type(value).__name__}")


def decode(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(decode(item) for item in value)
    if isinstance(value, dict):
        if set(value) == {"slice"}:
            return slice(*value["slice"])
        if set(value) == {"dtype"}:
            return getattr(torch, value["dtype"])
        raise ValueError("invalid weight slice argument")
    return value


SHARD_PLAN_DIGEST_KEY = "__posttrain_shard_plan_digest__"


def shard_plan_canonical_bytes(entries: dict[str, dict[str, Any]]) -> bytes:
    """Canonical JSON bytes of one worker's TP shard plan, invariant to key order and whitespace."""
    return json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()


def shard_plan_digest(entries: dict[str, dict[str, Any]]) -> str:
    """Canonical digest of one worker's TP shard plan, invariant to JSON key order and whitespace."""
    return hashlib.sha256(shard_plan_canonical_bytes(entries)).hexdigest()


def shard_plan_receipt_digest(reply: Any) -> str | None:
    """Extract a follower's SHA-256 digest from a compact receipt, not a full plan."""
    if (
        isinstance(reply, dict)
        and len(reply) == 1
        and isinstance(digest := reply.get(SHARD_PLAN_DIGEST_KEY), str)
        and len(digest) == 64
        and all(c in "0123456789abcdef" for c in digest)
    ):
        return digest
    return None


@dataclass(frozen=True)
class WeightShardPlan:
    entries: dict[str, dict[str, Any]]

    def wire_plan(self, full_plan: list) -> list:
        """Validate the complete worker reply against the original sources before any load."""
        if self.entries.keys() != {name for bucket in full_plan for name, _, _ in bucket}:
            raise ValueError("TP shard sources differ from the checkpoint plan")
        buckets: list[list[tuple[str, tuple[int, ...], str]]] = []
        for bucket in full_plan:
            wire_bucket: list[tuple[str, tuple[int, ...], str]] = []
            for name, shape, dtype in bucket:
                entry = self.entries[name]
                if entry["shape"] != list(shape) or entry["dtype"] != dtype or not isinstance(entry["parts"], list):
                    raise ValueError(f"TP shard source metadata differs for {name!r}")
                count = 0
                for part in entry["parts"]:
                    if not isinstance(part["ops"], list) or any(type(n) is not int or n <= 0 for n in part["shape"]):
                        raise ValueError(f"invalid TP shard part for {name!r}")
                    count += math.prod(part["shape"])
                source_numel = math.prod(shape)
                if count > source_numel:
                    raise ValueError(f"TP shard payload exceeds source size for {name!r}")
                wire_bucket.append((name, (count or source_numel,), dtype))
            buckets.append(wire_bucket)
        return buckets

    def wire_bucket(self, bucket: list) -> list:
        return [
            (
                name,
                (sum(math.prod(part["shape"]) for part in self.entries[name]["parts"]) or math.prod(shape),),
                dtype,
            )
            for name, shape, dtype in bucket
        ]

    @cached_property
    def native_inputs(self) -> frozenset[str]:
        """Whole-source fallbacks; a same-size view program can still permute the data."""
        return frozenset(name for name, entry in self.entries.items() if not entry["parts"])

    @cached_property
    def _programs(self) -> dict[str, tuple[list, list]]:
        return {}

    def _program(self, name: str) -> tuple[list, list]:
        """Compile shared operation prefixes once; one unbind serves every expert slice."""
        if name not in self._programs:
            nodes, pieces, seen = [], [], {}
            offset = 0
            for part in self.entries[name]["parts"]:
                parent = -1
                for encoded in part["ops"]:
                    key = (parent, json.dumps(encoded))
                    if key not in seen:
                        op, args, kwargs = decode(encoded)
                        if op not in ALLOWED_SHARD_OPS:
                            raise ValueError(f"unsupported weight slice operation {op!r}")
                        seen[key] = len(nodes)
                        nodes.append((parent, op, args, dict(kwargs)))
                    parent = seen[key]
                shape = tuple(part["shape"])
                count = math.prod(shape)
                pieces.append((parent, shape, offset, count))
                offset += count
            self._programs[name] = nodes, pieces
        return self._programs[name]

    def project_into(
        self,
        state: dict[str, torch.Tensor],  # values: [*full_shape]
        outputs: dict[str, torch.Tensor],  # values: [shard_numel], transport slot views
    ) -> None:
        """Write slices into their final packed slot without per-expert flatten/cat temporaries."""
        if state.keys() != outputs.keys():
            raise ValueError("TP projection source and destination names differ")
        for name, tensor in state.items():  # tensor: [*full_shape]
            entry = self.entries[name]
            if list(tensor.shape) != entry["shape"] or str(tensor.dtype) != entry["dtype"]:
                raise ValueError(f"source metadata changed after weight shard planning: {name}")
            nodes, pieces = self._program(name)
            output = outputs[name]  # [shard_numel]
            count = sum(piece[3] for piece in pieces) if pieces else tensor.numel()
            if output.shape != (count,) or output.dtype != tensor.dtype:
                raise ValueError(f"weight slice output metadata mismatch: {name}")
            if not pieces:
                # Preserve full native-loader inputs and ignored checkpoint rows without
                # introducing zero-byte transport objects or changing source coverage receipts.
                # This is not an EP/PP ownership filter: with per-expert keys or pipeline stages,
                # non-local weights would also have no parts and send their entire payload.
                # Extending the fused-expert model allowlist needs explicit ownership/skip handling.
                target = output.view(tensor.shape)  # [*full_shape], ignored by the native loader
                if not target.is_set_to(tensor):  # Serial IPC can gather this entry in place.
                    target.copy_(tensor)
                continue
            values: list[Any] = []  # tensor views or tuples of views
            for parent, op, args, kwargs in nodes:
                source = tensor if parent < 0 else values[parent]
                values.append(getattr(source, op)(*args, **kwargs))  # [*slice_shape] or tuple of views
            sources, destinations = [], []
            for leaf, shape, offset, count in pieces:
                view = tensor if leaf < 0 else values[leaf]  # [*slice_shape]
                if tuple(view.shape) != shape or view.dtype != tensor.dtype:
                    raise ValueError(f"weight slice metadata mismatch: {name}")
                sources.append(view)
                destinations.append(output.narrow(0, offset, count).view(shape))  # [*slice_shape]
            torch._foreach_copy_(destinations, sources)  # each [*slice_shape]

    def project(
        self, state: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:  # values: [*full_shape] -> [shard_numel]
        projected = {
            name: torch.empty(
                sum(math.prod(part["shape"]) for part in self.entries[name]["parts"]) or tensor.numel(),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            for name, tensor in state.items()
        }  # values: [shard_numel]
        self.project_into(state, projected)
        return projected


class _RecordCopies:
    def __init__(self, reload: ShardReload) -> None:
        self.parts: dict[str, list[dict[str, Any]]] = {}
        self._indices: dict[str, dict[str, int]] = {}
        self.reload = reload

    def accept_copy(self, destination: torch.Tensor, source: Any) -> torch.Tensor:  # both: [*slice_shape]
        if destination.numel() != source.numel() or destination.dtype != source.dtype:
            raise NotImplementedError("TP slice recording requires equal-size, same-dtype copies")
        part = {"ops": encode(source._ops), "shape": list(source.shape)}
        parts = self.parts.setdefault(source._name, [])
        # A fused MoE source has two parts per expert. Keep the original first-use order
        # without doing two linear searches of every earlier operation for every copy.
        indices = self._indices.setdefault(source._name, {})
        index = indices.setdefault(json.dumps(part), len(parts))
        if index == len(parts):
            parts.append(part)
        self.reload.record(source._name, index, destination)
        # Planning must not write live inference storage or advance layerwise reload counters.
        return destination


class _PlanningWrites(TorchDispatchMode):
    """Keep native padding initialization from touching live parameters during the dry run."""

    def __init__(self, reload: ShardReload) -> None:
        super().__init__()
        self.reload = reload

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        if func._schema.is_mutable:
            if func in (torch.ops.aten.fill_.Scalar, torch.ops.aten.zero_.default):
                self.reload.note_initialization()
                return args[0]  # [*destination_shape], padding initialization runs only during real reload
            raise NotImplementedError(f"weight slice planning cannot execute mutating operation {func}")
        return func(*args, **(kwargs or {}))


@contextmanager
def _loader_geometry(model: torch.nn.Module) -> Iterator[None]:
    """Use native pre-processing shapes on meta, retaining the exact live tensor references.

    MoE kernels may repack a 3D expert parameter into 4D storage. The next reload restores
    checkpoint geometry before loading, so planning must use that same saved metadata.
    No reload session/counters are opened, and even a failed trace restores the live model.
    """
    from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO, _get_original_loader
    from vllm.model_executor.model_loader.reload.meta import restore_layer_on_meta
    from vllm.model_executor.model_loader.reload.utils import get_layer_tensors

    saved = []
    try:
        for layer in model.modules():
            info = LAYERWISE_INFO.get(layer)
            if info is not None:
                saved.append(
                    (layer, layer._parameters.copy(), layer._buffers.copy(), set(layer._non_persistent_buffers_set))
                )
                restore_layer_on_meta(layer, info)  # parameters/buffers: [*checkpoint_shape], zero storage
                # A previous reload may leave deferred-loader wrappers on the saved meta tensors.
                # Planning uses the original loaders without opening or advancing a reload session.
                for tensor in get_layer_tensors(layer).values():  # [*checkpoint_shape]
                    if tensor.is_meta and hasattr(tensor, "weight_loader"):
                        tensor.weight_loader = _get_original_loader(tensor)
        yield
    finally:
        for layer, parameters, buffers, non_persistent in saved:
            layer._parameters.clear()
            layer._parameters.update(parameters)
            layer._buffers.clear()
            layer._buffers.update(buffers)
            layer._non_persistent_buffers_set = non_persistent


def trace_weight_shards(model: Any, plan: list, *, reload: ShardReload) -> WeightShardPlan:
    """Dry-run the native loader; no parameter storage is changed or cloned."""
    from vllm.distributed.weight_transfer.sharded_rdt_fake import FakeRDTTensor

    device = next(model.parameters()).device
    loader = getattr(model, "_posttrain_load_weights", model.load_weights)
    entries = {}
    with (
        torch.no_grad(),
        _loader_geometry(model),
        _PlanningWrites(reload),
        reload.recording(model),
    ):
        for bucket in plan:
            sink = _RecordCopies(reload)  # each source belongs to one bucket
            symbolic = [
                (
                    name,
                    FakeRDTTensor(
                        name, torch.Size(shape), getattr(torch, dtype.removeprefix("torch.")), device, sink=sink
                    ),
                )
                for name, shape, dtype in bucket
            ]  # tensors: [*full_shape], zero storage
            loader(symbolic)
            for name, shape, dtype in bucket:
                parts = sink.parts.get(name, [])
                entries[name] = {"shape": list(shape), "dtype": dtype, "parts": parts}
    for name, entry in entries.items():
        # A padding-only vocabulary copy needs native loading, unlike a truly ignored weight.
        # Both keep a full payload; native loading initializes padding and ignores disabled weights.
        if not reload.owns(name):
            entry["parts"] = []
            entry["fallback_reason"] = reload.fallback_reasons.get(name, "no_tracked_destination")
        elif sum(math.prod(part["shape"]) for part in entry["parts"]) > math.prod(entry["shape"]):
            raise NotImplementedError(f"loader cannot provide a compact slice plan for {name}")
    return WeightShardPlan(entries)

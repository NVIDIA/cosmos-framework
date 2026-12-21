# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Cached native copy destinations, retaining vLLM's layerwise reload lifecycle."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Any

import torch

from cosmos_framework.posttrain.comm.weight_shards import WeightShardPlan


@dataclass(frozen=True)
class _Copy:
    parameter: str
    part: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    offset: int


class ShardReload:
    """Record fully covered native layers once; partial or ambiguous layers keep their native loader.

    This is the native sharded-RDT bake/scatter discipline applied to our pushed IPC buckets.
    Only checkpoint geometry is recorded: live parameter/storage references are resolved again
    after native start_weight_update restores and materializes each layer.
    """

    def __init__(self, full_sources: tuple[str, ...] = ()) -> None:
        self._full_sources: frozenset[str] = frozenset(full_sources)
        self._current: tuple[torch.nn.Module, str] | None = None
        self._recorded: dict[torch.nn.Module, dict[str, list[_Copy]]] = {}
        self._owners: dict[str, torch.nn.Module] = {}
        self._unowned: set[str] = set()
        self._invalid: dict[torch.nn.Module, str] = {}
        self.fallback_reasons: dict[str, str] = {}
        self._prefixes: dict[torch.nn.Module, str] = {}
        self._pending: dict[torch.nn.Module, set[str]] = {}

    def record(self, name: str, part: int, destination: torch.Tensor) -> None:  # [*slice_shape]
        if self._current is not None:
            layer, parameter = self._current
            if not torch._C._is_alias_of(getattr(layer, parameter), destination):
                self._invalid[layer] = "temporary_destination"
            copy = _Copy(parameter, part, tuple(destination.shape), destination.stride(), destination.storage_offset())
            self._recorded.setdefault(layer, {}).setdefault(name, []).append(copy)
        else:
            self._unowned.add(name)

    def note_initialization(self) -> None:
        if self._current is not None:
            self._invalid[self._current[0]] = "native_initialization"

    def owns(self, name: str) -> bool:
        return name in self._owners

    @staticmethod
    def _complete(layer: torch.nn.Module, sources: dict[str, list[_Copy]]) -> bool:
        """Require exact, nonoverlapping coverage; copied element counts alone can hide holes."""
        from vllm.model_executor.model_loader.reload.meta import SKIP_LOAD_TENSORS
        from vllm.model_executor.model_loader.reload.utils import get_layer_tensors

        regions: dict[str, list[tuple[int, int]]] = {}
        for copies in sources.values():
            for copy in copies:
                size = 1
                for stride, extent in sorted(zip(copy.stride, copy.shape, strict=True)):
                    if extent == 1:
                        continue
                    if extent == 0 or stride != size:
                        return False  # padding-only or non-dense copy: let the native loader handle it
                    size *= extent
                regions.setdefault(copy.parameter, []).append((copy.offset, copy.offset + size))
        for name, tensor in get_layer_tensors(layer).items():  # tensor: [*checkpoint_shape], meta
            if name in SKIP_LOAD_TENSORS:
                continue
            cursor = tensor.storage_offset()
            for start, stop in sorted(regions.get(name, [])):
                if start != cursor:
                    return False
                cursor = stop
            if cursor != tensor.storage_offset() + tensor.numel():
                return False
        return True

    @contextmanager
    def recording(self, model: torch.nn.Module) -> Iterator[None]:
        """Stamp original native loaders on the temporary meta tensors used by slice planning."""
        from vllm.distributed.weight_transfer.sharded_rdt_fake import FakeRDTTensor, _UnsupportedFakeOp
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO, _get_original_loader
        from vllm.model_executor.model_loader.reload.utils import get_layer_tensors

        saved = []

        def stamp(layer: torch.nn.Module, name: str, inner: Any) -> Any:
            @wraps(inner)
            def load(*args: Any, **kwargs: Any) -> Any:
                self._current = layer, name
                try:
                    return inner(*args, **kwargs)
                except _UnsupportedFakeOp:
                    # Only an identified native loader and its source can be excluded safely.
                    # Even earlier copies into this layer must now be loaded through vLLM.
                    inputs = [t for t in (*args, *kwargs.values()) if isinstance(t, FakeRDTTensor)]
                    if not inputs:
                        raise
                    self._invalid[layer] = "unsupported_loader_op"
                    for tensor in inputs:
                        self._recorded.setdefault(layer, {}).setdefault(tensor._name, [])
                finally:
                    self._current = None

            return load

        try:
            for prefix, layer in model.named_modules():
                if layer not in LAYERWISE_INFO:
                    continue
                self._prefixes[layer] = prefix
                for name, tensor in get_layer_tensors(layer).items():  # [*checkpoint_shape], meta
                    if not hasattr(tensor, "weight_loader"):
                        continue
                    saved.append((tensor, tensor.weight_loader))
                    tensor.weight_loader = stamp(layer, name, _get_original_loader(tensor))
            yield
            uses: dict[str, int] = {}
            for sources in self._recorded.values():
                for name in sources:
                    uses[name] = uses.get(name, 0) + 1
            for layer, sources in self._recorded.items():
                # Refuse partial/padded modules rather than bypass their native initialization.
                # A source feeding multiple layers or an unrecorded sink stays entirely native:
                # one layer must never mix direct scatter and native deferred loading.
                # The witnessed QKV layer also stays native so its reference uses full source rows.
                reason = self._invalid.get(layer)
                if not self._full_sources.isdisjoint(sources):
                    reason = "full_source_witness"
                elif any(uses[name] > 1 for name in sources):
                    reason = "multiple_destination_layers"
                elif not self._unowned.isdisjoint(sources):
                    reason = "untracked_destination"
                elif reason is None and not self._complete(layer, sources):
                    reason = "incomplete_or_non_dense_destination"
                if reason is None:
                    self._owners.update((name, layer) for name in sources)
                else:
                    self.fallback_reasons.update(dict.fromkeys(sources, reason))
        finally:
            for tensor, loader in saved:  # tensor: [*checkpoint_shape], meta
                tensor.weight_loader = loader
            self._current = None

    def require_complete(self) -> None:
        if self._pending:
            raise RuntimeError("TP shard stream left a layer incomplete")

    def load(
        self, named: list[tuple[str, torch.Tensor]], plan: WeightShardPlan
    ) -> tuple[list[tuple[str, torch.Tensor]], set[str]]:  # input/remaining tensors: [shard_numel]
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO
        from vllm.model_executor.model_loader.reload.meta import materialize_layer

        remaining, loaded = [], set()
        for name, tensor in named:  # tensor: [shard_numel]
            layer = self._owners.get(name)
            entry = plan.entries[name]
            if layer is None:
                if entry["parts"] or tensor.ndim != 1 or str(tensor.dtype) != entry["dtype"]:
                    raise ValueError(f"invalid full-tensor fallback metadata: {name}")
                remaining.append((name, tensor.view(entry["shape"])))  # [*full_shape], native loader input
                continue
            _, pieces = plan._program(name)
            if tensor.shape != (sum(piece[3] for piece in pieces),) or str(tensor.dtype) != entry["dtype"]:
                raise ValueError(f"invalid TP shard metadata: {name}")
            info = LAYERWISE_INFO[layer]
            if not info.can_load():
                raise RuntimeError("native reload was not started, or a source was loaded twice")
            if layer not in self._pending:
                materialize_layer(layer, info)  # parameters: [*checkpoint_shape], on device
                self._pending[layer] = set(self._recorded[layer])
            if name not in self._pending[layer]:
                raise ValueError(f"duplicate TP source: {name}")
            destinations, sources = [], []
            for copy in self._recorded[layer][name]:
                _, shape, offset, count = pieces[copy.part]
                source = tensor.narrow(0, offset, count).view(shape)  # [*slice_shape]
                parameter = getattr(layer, copy.parameter)  # [*checkpoint_shape]
                destination = parameter.data.as_strided(copy.shape, copy.stride, copy.offset)  # [*slice_shape]
                if destination.shape != source.shape or destination.dtype != source.dtype:
                    raise ValueError(f"native destination changed after planning: {name}")
                sources.append(source)
                destinations.append(destination)
                loaded.add(".".join(part for part in (self._prefixes[layer], copy.parameter) if part))
            with torch.no_grad(), torch._C.DisableTorchFunctionSubclass():
                torch._foreach_copy_(destinations, sources)  # each [*slice_shape]
            self._pending[layer].remove(name)
            if not self._pending[layer]:
                self._finish(layer, info)
                del self._pending[layer]
        return remaining, loaded

    @staticmethod
    def _finish(layer: torch.nn.Module, info: Any) -> None:
        """Native quant/repack and copy back to original kernel storage, as sharded-RDT does."""
        from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
        from vllm.model_executor.model_loader.reload.layerwise import _copy_and_restore_kernel_tensors

        quant_method = getattr(layer, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            if hasattr(layer, "_already_called_process_weights_after_loading"):
                delattr(layer, "_already_called_process_weights_after_loading")
            quant_method.process_weights_after_loading(layer)
            if hasattr(layer, "update_param_tp_status"):
                layer.update_param_tp_status()
        if info.kernel_tensors is not None:
            _copy_and_restore_kernel_tensors(layer, info)
        info.reset()

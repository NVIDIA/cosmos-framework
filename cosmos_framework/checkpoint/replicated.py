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

"""Read an immutable checkpoint once per process group, broadcasting CPU tensor payloads."""

import io
import pickle
from collections.abc import Callable
from typing import Any, TypeVar, cast

import torch
import torch.distributed as dist

_T = TypeVar("_T")
_CHUNK_BYTES = 16 * 1024 * 1024


class _PayloadPickler(pickle.Pickler):
    def __init__(self, stream: io.BytesIO) -> None:
        super().__init__(stream, protocol=pickle.HIGHEST_PROTOCOL)
        self.tensors: list[torch.Tensor] = []
        self.indices: dict[int, int] = {}

    def persistent_id(self, obj: Any) -> int | None:
        if isinstance(obj, torch.Tensor):
            if obj.layout != torch.strided or obj.is_meta:
                raise ValueError("Checkpoint broadcast requires materialized strided tensors")
            if id(obj) not in self.indices:
                self.indices[id(obj)] = len(self.tensors)
                self.tensors.append(obj.detach().cpu().contiguous())  # [*shape]
            return self.indices[id(obj)]
        return None


class _PayloadUnpickler(pickle.Unpickler):
    def __init__(self, stream: io.BytesIO, tensors: list[torch.Tensor]) -> None:
        super().__init__(stream)
        self.tensors = tensors

    def persistent_load(self, pid: int) -> torch.Tensor:
        return self.tensors[pid]  # [*shape]


def load_on_rank_zero(load: Callable[[], _T], *, group: dist.ProcessGroup | None = None) -> _T:
    """Collective: all group members call in the same order; only group rank zero runs ``load``.

    Non-distributed/single-rank callers run normally. Load/serialization errors are reported to every
    member before tensor transfer. Tensor leaves stay on CPU; NCCL uses at most one 16-MiB staging
    chunk. Container types, checkpoint metadata and repeated tensor references are preserved.
    Call only for replicated artifacts, never rank-specific checkpoints or dataloader state.
    """
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        return load()
    source = dist.get_rank(group) == 0
    source_rank = 0 if group is None else dist.get_global_rank(group, 0)
    tensors: list[torch.Tensor] = []
    header: list[Any] = [None]
    value: _T | None = None
    if source:
        try:
            value = load()
            stream = io.BytesIO()
            pickler = _PayloadPickler(stream)
            pickler.dump(value)
            tensors = pickler.tensors
            header[0] = (None, stream.getvalue(), [(tuple(t.shape), t.dtype) for t in tensors])
        except Exception as error:
            header[0] = (f"{type(error).__name__}: {error}", None, None)
    dist.broadcast_object_list(header, src=source_rank, group=group)
    error, skeleton, metadata = header[0]
    if error is not None:
        raise RuntimeError(f"Checkpoint source rank {source_rank} failed: {error}")
    assert skeleton is not None and metadata is not None
    device = (
        torch.device("cuda", torch.cuda.current_device()) if dist.get_backend(group) == "nccl" else torch.device("cpu")
    )
    for index, (shape, dtype) in enumerate(metadata):
        tensor = tensors[index] if source else torch.empty(shape, dtype=dtype, device="cpu")  # [*shape]
        # Transport raw bytes: collective backends do not support every checkpoint dtype (e.g. int16).
        flat = tensor.reshape(-1).view(torch.uint8)  # [nbytes]
        for offset in range(0, flat.numel(), _CHUNK_BYTES):
            part = flat[offset : offset + _CHUNK_BYTES]  # [chunk_bytes]
            chunk = part.to(device) if source else torch.empty_like(part, device=device)  # [chunk_bytes]
            dist.broadcast(chunk, src=source_rank, group=group)
            if not source:
                part.copy_(chunk)  # [chunk_bytes]
            del chunk
        if not source:
            tensors.append(tensor)
    if source:
        return cast(_T, value)
    return cast(_T, _PayloadUnpickler(io.BytesIO(skeleton), tensors).load())

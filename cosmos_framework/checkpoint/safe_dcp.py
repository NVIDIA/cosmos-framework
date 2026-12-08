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

"""DCP storage reader and load planner that only reconstruct checkpoint data.

PyTorch's ``FileSystemReader`` unpickles the ``.metadata`` file and ``DefaultLoadPlanner`` restores non-tensor values
with ``torch.load(weights_only=False)``, so a crafted checkpoint can run code while it is being resumed. The subclasses
here restrict both steps to the types cosmos checkpoints contain; the on-disk format is unchanged. Ported from the
public cosmos-framework fix (NVIDIA/cosmos-framework#418), keeping the Python 3.13 ``pathlib._local.PosixPath``
remap of the framework's reader.
"""

from __future__ import annotations

import io
import pickle
from pathlib import PosixPath
from typing import Any

import numpy as np
import torch
from torch.distributed.checkpoint._traverse import set_element
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.filesystem import FileSystemReader as TorchFileSystemReader
from torch.distributed.checkpoint.metadata import Metadata, StorageMeta
from torch.distributed.checkpoint.planner import ReadItem

from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.safe_unpickle import ForbiddenPickleGlobalError, _AllowListUnpickler

DCP_METADATA_PICKLE_GLOBALS = frozenset(
    {
        ("torch.distributed.checkpoint.metadata", "Metadata"),
        ("torch.distributed.checkpoint.metadata", "StorageMeta"),
        ("torch.distributed.checkpoint.metadata", "MetadataIndex"),
        ("torch.distributed.checkpoint.metadata", "TensorStorageMetadata"),
        ("torch.distributed.checkpoint.metadata", "BytesStorageMetadata"),
        ("torch.distributed.checkpoint.metadata", "ChunkStorageMetadata"),
        ("torch.distributed.checkpoint.metadata", "TensorProperties"),
        ("torch.distributed.checkpoint.metadata", "_MEM_FORMAT_ENCODING"),
        ("torch.distributed.checkpoint.filesystem", "_StorageInfo"),
        ("torch", "Size"),
        ("torch.serialization", "_get_layout"),
        ("pathlib", "PosixPath"),
        ("pathlib._local", "PosixPath"),
        # protocol-0/1 metadata (the framework's compatibility tests, older writers) reconstructs dataclasses through
        # copyreg._reconstructor(cls, object, None): it only instantiates classes that are themselves on this list.
        ("copyreg", "_reconstructor"),
        ("copy_reg", "_reconstructor"),
        ("builtins", "object"),
        ("__builtin__", "object"),
        *(
            ("torch", str(dtype).removeprefix("torch."))
            for dtype in vars(torch).values()
            if isinstance(dtype, torch.dtype)
        ),
    }
)

_BYTES_SAFE_GLOBALS: list[Any] = [
    np._core.multiarray._reconstruct,
    np._core.multiarray.scalar,
    np.ndarray,
    np.dtype,
    *{type(np.dtype(code)) for code in "?bhilqBHILQefdg"},
]


class _MetadataUnpickler(_AllowListUnpickler):
    """Allow-listed DCP metadata unpickler that also reads Python 3.13 ``PosixPath`` records on Python 3.12."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in self._allowed_globals:
            raise ForbiddenPickleGlobalError(f"forbidden global {module}.{name}")
        if (module, name) == ("pathlib._local", "PosixPath"):
            return PosixPath
        return pickle.Unpickler.find_class(self, module, name)


class SafeFileSystemReader(TorchFileSystemReader):
    """``FileSystemReader`` whose metadata unpickling resolves only DCP metadata types."""

    def read_metadata(self, *args: Any, **kwargs: Any) -> Metadata:
        path = self._get_metadata_path(kwargs.get("rank"))
        with self.fs.create_stream(path, "rb") as metadata_file:
            data = metadata_file.read()
        try:
            metadata = _MetadataUnpickler(io.BytesIO(data), DCP_METADATA_PICKLE_GLOBALS).load()
            if type(metadata) is not Metadata:
                raise ValueError(f"expected Metadata, got {type(metadata).__name__}")
        except Exception as e:
            message = f"Refusing to load checkpoint metadata from '{path}': {e}"
            # dcp.load treats a failed read as missing metadata and only reports "metadata is None", so log why.
            log.error(message, rank0_only=False)
            raise ValueError(message) from e

        # Preserve the native FileSystemReader's storage bookkeeping.
        if getattr(metadata, "storage_meta", None) is None:
            metadata.storage_meta = StorageMeta()
        metadata.storage_meta.load_id = self.load_id
        return metadata


class SafeLoadPlanner(DefaultLoadPlanner):
    """``DefaultLoadPlanner`` that restores non-tensor values with ``torch.load(weights_only=True)``."""

    def load_bytes(self, read_item: ReadItem, value: io.BytesIO) -> None:
        fqn = read_item.dest_index.fqn
        try:
            with torch.serialization.safe_globals(_BYTES_SAFE_GLOBALS):
                obj = torch.load(value, weights_only=True)
        except pickle.UnpicklingError as e:
            raise ValueError(f"Refusing to load checkpoint value '{fqn}': {e}") from e
        if self.flatten_state_dict:
            set_element(self.original_state_dict, self.mappings[fqn], obj)
        else:
            self.state_dict[fqn] = obj

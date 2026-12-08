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

"""Checkpoint streaming primitives shared by Cosmos3 conversion scripts."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.checkpoint.metadata import Metadata, TensorStorageMetadata
from torch.distributed.checkpoint.storage import StorageReader

from cosmos_framework.checkpoint.expert_layout import ExpertLayoutLoadPlanner

_HF_STORAGE_READER_THREADS = 4


@dataclass(frozen=True)
class TensorSource:
    """One lazily loaded tensor and its output-sharding metadata."""

    name: str
    metadata: torch.Tensor
    load: Callable[[str], torch.Tensor]
    load_many: Callable[[list[str]], dict[str, torch.Tensor]] | None = None


TensorMapping = Callable[[str, torch.Tensor], tuple[str | None, torch.Tensor | None]]


@dataclass(frozen=True)
class OutputShard:
    shard_index: int
    filename: str
    tensor_names: tuple[str, ...]
    size_bytes: int


def _balance_shards_by_size(
    output_shards: list[OutputShard],
    world_size: int,
) -> list[list[OutputShard]]:
    """Assign whole output shards to ranks with balanced byte totals.

    Largest shards are assigned first to the currently lightest rank.  The
    assignments are then restored to output-file order within each rank so
    checkpoint reads retain as much locality as possible.
    """
    assignments: list[list[OutputShard]] = [[] for _ in range(world_size)]
    assigned_bytes = [0] * world_size

    for shard in sorted(output_shards, key=lambda shard: (-shard.size_bytes, shard.shard_index)):
        rank = min(range(world_size), key=lambda candidate: (assigned_bytes[candidate], candidate))
        assignments[rank].append(shard)
        assigned_bytes[rank] += shard.size_bytes

    return [sorted(rank_assignment, key=lambda shard: shard.shard_index) for rank_assignment in assignments]


def key_mapping(map_key: Callable[[str], str | None]) -> TensorMapping:
    """Lift a key-only mapping into a tensor mapping."""

    def map_tensor(source_name: str, tensor: torch.Tensor) -> tuple[str | None, torch.Tensor]:
        return map_key(source_name), tensor

    return map_tensor


@dataclass(frozen=True)
class MappedCheckpointSource:
    """A checkpoint reader plus the mapping applied to each of its tensors."""

    tensor_names: Sequence[str]
    metadata: Callable[[str], torch.Tensor]
    load: Callable[[str], torch.Tensor]
    map_tensor: TensorMapping
    load_many: Callable[[list[str]], dict[str, torch.Tensor]] | None = None
    overwrite: bool = False


def build_mapped_tensor_sources(
    checkpoint_sources: Sequence[MappedCheckpointSource],
    *,
    target_metadata: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, TensorSource]:
    """Map checkpoint tensors into lazily loaded output tensor sources."""
    tensor_sources: dict[str, TensorSource] = {}
    for checkpoint_source in checkpoint_sources:

        def load_tensor(
            source_name: str,
            *,
            current_source: MappedCheckpointSource = checkpoint_source,
        ) -> torch.Tensor:
            target_name, tensor = current_source.map_tensor(source_name, current_source.load(source_name))
            if target_name is None or tensor is None:
                raise RuntimeError(f"Tensor mapping unexpectedly dropped {source_name!r} while loading.")
            return tensor

        load_many = None
        if checkpoint_source.load_many is not None:

            def load_many(
                source_names: list[str],
                *,
                current_source: MappedCheckpointSource = checkpoint_source,
            ) -> dict[str, torch.Tensor]:
                assert current_source.load_many is not None
                loaded = current_source.load_many(source_names)
                mapped: dict[str, torch.Tensor] = {}
                for source_name, tensor in loaded.items():
                    target_name, mapped_tensor = current_source.map_tensor(source_name, tensor)
                    if target_name is None or mapped_tensor is None:
                        raise RuntimeError(f"Tensor mapping unexpectedly dropped {source_name!r} while loading.")
                    mapped[source_name] = mapped_tensor
                return mapped

        for source_name in checkpoint_source.tensor_names:
            target_name, metadata = checkpoint_source.map_tensor(source_name, checkpoint_source.metadata(source_name))
            if target_name is None or metadata is None:
                continue
            if target_metadata is not None:
                if target_name not in target_metadata:
                    continue
                metadata = target_metadata[target_name]
            if checkpoint_source.overwrite or target_name not in tensor_sources:
                tensor_sources[target_name] = TensorSource(
                    source_name,
                    metadata,
                    load_tensor,
                    load_many,
                )
    return tensor_sources


def stream_safetensors_checkpoint(
    sources: Mapping[str, TensorSource],
    *,
    output_dir: Path,
    filename_pattern: str,
    index_filename: str,
    max_shard_size: int,
    max_load_size: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    prepare_tensor: Callable[[str, str, torch.Tensor], torch.Tensor] | None = None,
    shard_written: Callable[[str, int], None] | None = None,
) -> None:
    """Load tensors in bounded windows and write independently sized Safetensors shards."""
    if max_load_size is None:
        max_load_size = max_shard_size
    if max_load_size <= 0:
        raise ValueError(f"max_load_size must be positive, got {max_load_size}.")
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}.")
    if world_size > 1 and not dist.is_initialized():
        raise RuntimeError("Distributed checkpoint streaming requires an initialized process group.")
    state_dict_split = split_torch_state_dict_into_shards(
        {name: source.metadata for name, source in sources.items()},
        filename_pattern=filename_pattern,
        max_shard_size=max_shard_size,
    )
    output_shards = [
        OutputShard(
            shard_index=shard_index,
            filename=filename,
            tensor_names=tuple(tensor_names),
            size_bytes=sum(
                sources[name].metadata.numel() * sources[name].metadata.element_size() for name in tensor_names
            ),
        )
        for shard_index, (filename, tensor_names) in enumerate(state_dict_split.filename_to_tensors.items())
    ]
    rank_output_shards = _balance_shards_by_size(output_shards, world_size)
    local_output_shards = rank_output_shards[rank]
    load_windows: list[list[OutputShard]] = []
    window: list[OutputShard] = []
    window_size = 0
    for shard in local_output_shards:
        if window and window_size + shard.size_bytes > max_load_size:
            load_windows.append(window)
            window = []
            window_size = 0
        window.append(shard)
        window_size += shard.size_bytes
    if window:
        load_windows.append(window)

    for load_window in load_windows:
        window_target_names = [name for shard in load_window for name in shard.tensor_names]
        batched_sources: dict[Callable[[list[str]], dict[str, torch.Tensor]], list[str]] = {}
        for target_name in window_target_names:
            source = sources[target_name]
            if source.load_many is not None:
                batched_sources.setdefault(source.load_many, []).append(source.name)
        loaded: dict[tuple[Callable[[list[str]], dict[str, torch.Tensor]], str], torch.Tensor] = {}
        for load_many, source_names in batched_sources.items():
            loaded.update({(load_many, name): tensor for name, tensor in load_many(source_names).items()})

        def prepare_shard(
            target_names: Sequence[str],
            loaded_tensors: Mapping[
                tuple[Callable[[list[str]], dict[str, torch.Tensor]], str],
                torch.Tensor,
            ],
        ) -> dict[str, torch.Tensor]:
            shard: dict[str, torch.Tensor] = {}
            for target_name in target_names:
                source = sources[target_name]
                tensor = (
                    loaded_tensors[(source.load_many, source.name)]
                    if source.load_many is not None
                    else source.load(source.name)
                )
                if prepare_tensor is not None:
                    tensor = prepare_tensor(source.name, target_name, tensor)
                shard[target_name] = tensor.contiguous()
            return shard

        for output_shard in load_window:
            shard = prepare_shard(output_shard.tensor_names, loaded)
            save_file(shard, output_dir / output_shard.filename, metadata={"format": "pt"})
            if shard_written is not None:
                shard_written(output_shard.filename, len(shard))
            del shard
        del loaded

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        missing_shards = [shard.filename for shard in output_shards if not (output_dir / shard.filename).is_file()]
        if missing_shards:
            raise RuntimeError(
                f"Distributed checkpoint export is missing {len(missing_shards)} output shards, "
                f"starting with {missing_shards[:4]}."
            )

    if rank == 0 and state_dict_split.is_sharded:
        index = {
            "metadata": state_dict_split.metadata,
            "weight_map": state_dict_split.tensor_to_filename,
        }
        (output_dir / index_filename).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")

    if world_size > 1:
        dist.barrier()


class SafetensorsCheckpoint:
    """Random-access reader for a local sharded or single-file HF checkpoint."""

    def __init__(self, path: Path) -> None:
        self.hf_storage_reader = dcp.HuggingFaceStorageReader(
            str(path),
            thread_count=_HF_STORAGE_READER_THREADS,
        )
        index_path = path / "model.safetensors.index.json"
        if index_path.is_file():
            self.weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
        else:
            checkpoint_path = path / "model.safetensors"
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"No Hugging Face safetensors checkpoint found in {path}.")
            with safe_open(str(checkpoint_path), framework="pt", device="cpu") as checkpoint:
                self.weight_map = dict.fromkeys(checkpoint.keys(), checkpoint_path.name)

        missing_shards = sorted(shard for shard in set(self.weight_map.values()) if not (path / shard).is_file())
        if missing_shards:
            raise FileNotFoundError(
                f"Safetensors checkpoint is incomplete; missing {len(missing_shards)} shards, "
                f"starting with {missing_shards[:4]}."
            )

        self._metadata: dict[str, torch.Tensor] = {}
        for shard_name in sorted(set(self.weight_map.values())):
            with safe_open(str(path / shard_name), framework="pt", device="cpu") as shard:
                for name in shard.keys():
                    tensor_slice = shard.get_slice(name)
                    self._metadata[name] = torch.empty(
                        tensor_slice.get_shape(),
                        dtype=_torch_dtype_from_safetensors_header(tensor_slice.get_dtype()),
                        device="meta",
                    )

    @property
    def tensor_names(self) -> list[str]:
        return sorted(self.weight_map)

    def metadata(self, name: str) -> torch.Tensor:
        return self._metadata[name]

    def load(self, name: str) -> torch.Tensor:
        return self.load_many([name])[name]

    def load_many(self, names: list[str]) -> dict[str, torch.Tensor]:
        tensors = {name: torch.empty_like(self._metadata[name], device="cpu") for name in names}
        dcp.load(
            tensors,
            storage_reader=self.hf_storage_reader,
            planner=ExpertLayoutLoadPlanner(allow_partial_load=True),
            no_dist=True,
        )
        return {name: tensor.contiguous() for name, tensor in tensors.items()}


class DcpCheckpoint:
    """Random-access reader for the selected DCP net or EMA namespace."""

    def __init__(
        self,
        storage_reader: StorageReader,
        *,
        use_ema_weights: bool,
        output_dtype: torch.dtype | None = torch.bfloat16,
    ) -> None:
        if output_dtype is not None and not output_dtype.is_floating_point:
            raise ValueError(f"output_dtype must be floating point, got {output_dtype}.")
        self.storage_reader: StorageReader = storage_reader
        self.output_dtype = output_dtype
        self.checkpoint_metadata: Metadata = storage_reader.read_metadata()
        tensor_names = {
            name
            for name, metadata in self.checkpoint_metadata.state_dict_metadata.items()
            if isinstance(metadata, TensorStorageMetadata)
        }
        has_ema = any(name.startswith(("model.net_ema.", "net_ema.")) for name in tensor_names)
        namespace = "net_ema." if use_ema_weights and has_ema else "net."
        prefixes = (f"model.{namespace}", namespace)
        self.prefix: str = next(
            (prefix for prefix in prefixes if any(name.startswith(prefix) for name in tensor_names)),
            prefixes[0],
        )
        self.tensor_names: list[str] = sorted(name for name in tensor_names if name.startswith(self.prefix))
        if not self.tensor_names:
            raise RuntimeError(f"No DCP tensors found under {self.prefix!r}.")

    def core_name(self, name: str) -> str:
        return name.removeprefix(self.prefix)

    def _resolve_output_dtype(self, source_dtype: torch.dtype) -> torch.dtype:
        if self.output_dtype is not None and source_dtype.is_floating_point:
            return self.output_dtype
        return source_dtype

    def metadata(self, name: str) -> torch.Tensor:
        metadata = self.checkpoint_metadata.state_dict_metadata[name]
        assert isinstance(metadata, TensorStorageMetadata)
        return torch.empty(
            tuple(metadata.size),
            dtype=self._resolve_output_dtype(metadata.properties.dtype),
            device="meta",
        )

    def load(self, name: str) -> torch.Tensor:
        return self.load_many([name])[name]

    def load_many(self, names: list[str]) -> dict[str, torch.Tensor]:
        state_dict: dict[str, torch.Tensor] = {}
        for name in names:
            metadata = self.checkpoint_metadata.state_dict_metadata[name]
            assert isinstance(metadata, TensorStorageMetadata)
            state_dict[name] = torch.empty(
                tuple(metadata.size),
                dtype=self._resolve_output_dtype(metadata.properties.dtype),
                device="cpu",
            )
        dcp.load(
            state_dict,
            storage_reader=self.storage_reader,
            planner=ExpertLayoutLoadPlanner(allow_partial_load=True),
            no_dist=True,
        )
        return {name: tensor.contiguous() for name, tensor in state_dict.items()}


def _torch_dtype_from_safetensors_header(dtype: str) -> torch.dtype:
    """Translate the dtype code returned by ``get_slice()`` without loading tensor data."""
    dtypes = {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
    }
    try:
        return dtypes[dtype]
    except KeyError as exc:
        raise ValueError(f"Unsupported Safetensors dtype: {dtype}") from exc

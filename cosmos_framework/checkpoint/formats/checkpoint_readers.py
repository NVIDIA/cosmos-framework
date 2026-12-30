# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Checkpoint streaming primitives shared by Cosmos3 conversion scripts."""

import json
from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from os import PathLike
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.checkpoint.filesystem import _StorageInfo
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, Metadata, MetadataIndex, TensorStorageMetadata
from torch.distributed.checkpoint.planner import LoadPlan, LoadPlanner, ReadItem
from torch.distributed.checkpoint.storage import StorageReader
from torch.futures import Future

from cosmos_framework.checkpoint.expert_layout import ExpertLayoutLoadPlanner
from cosmos_framework.checkpoint.formats.safetensors_writer import (
    SAFETENSORS_DTYPES,
    FragmentLoader,
    OutputShard,
    PrepareFragment,
    TensorFragment,
    TensorSource,
    write_fragment_window,
)
from cosmos_framework.checkpoint.storage.filesystem import FileSystemReader
from cosmos_framework.runtime.logging import log

_HF_STORAGE_READER_THREADS = 4
_HF_FRAGMENT_BYTES = 64 * 1024**2
GEN_EXPERT_BIAS_SUFFIX = ".mlp_moe_gen.expert_bias"


TensorMapping = Callable[[str, torch.Tensor], tuple[str | None, torch.Tensor | None]]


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
    """A checkpoint reader plus the mapping applied to each of its tensors.

    ``load`` reads one whole tensor and ``load_many`` batches whole-tensor reads.
    ``load_fragments`` accepts original checkpoint names and yields slices or
    whole tensors that cover the requested data. When it is ``None``, the
    fragment writer falls back to ``load``.
    """

    tensor_names: Sequence[str]
    metadata: Callable[[str], torch.Tensor]
    load: Callable[[str], torch.Tensor]
    map_tensor: TensorMapping
    load_many: Callable[[list[str]], dict[str, torch.Tensor]] | None = None
    overwrite: bool = False
    load_fragments: FragmentLoader | None = None


def build_mapped_tensor_sources(
    checkpoint_sources: Sequence[MappedCheckpointSource],
    *,
    target_metadata: Mapping[str, torch.Tensor] | None = None,
    preserve_dtype_for_suffixes: tuple[str, ...] = (),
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

        load_fragments: FragmentLoader | None = None
        if checkpoint_source.load_fragments is not None:

            def read_source_fragments(
                source_names: Sequence[str],
                *,
                current_source: MappedCheckpointSource = checkpoint_source,
            ) -> Iterator[TensorFragment]:
                assert current_source.load_fragments is not None
                for fragment in current_source.load_fragments(source_names):
                    target_name, tensor = current_source.map_tensor(fragment.name, fragment.tensor)
                    if target_name is None or tensor is None:
                        raise RuntimeError(f"Tensor mapping unexpectedly dropped {fragment.name!r} while loading.")
                    yield replace(fragment, tensor=tensor)
                    del fragment, tensor

            load_fragments = read_source_fragments

        for source_name in checkpoint_source.tensor_names:
            target_name, metadata = checkpoint_source.map_tensor(source_name, checkpoint_source.metadata(source_name))
            if target_name is None or metadata is None:
                continue
            if target_metadata is not None:
                if target_name not in target_metadata:
                    continue
                target = target_metadata[target_name]
                metadata = (
                    target.to(dtype=metadata.dtype) if target_name.endswith(preserve_dtype_for_suffixes) else target
                )
            if checkpoint_source.overwrite or target_name not in tensor_sources:
                tensor_sources[target_name] = TensorSource(
                    source_name,
                    metadata,
                    load_tensor,
                    load_many,
                    load_fragments,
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
    log_timings: bool = False,
    prepare_fragment: PrepareFragment | None = None,
    already_written_shards: Sequence[OutputShard] = (),
) -> None:
    """Write local shards in one pass for fragments or in bounded windows for whole tensors.

    Include ``already_written_shards`` from the output directory in the final
    shard numbering and checkpoint index.
    """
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
    # Fragment streaming holds only the current records. Group all local shards
    # so the reader visits each DCP file once for the ordinary weight fragments.
    for shard in local_output_shards:
        if prepare_fragment is None and window and window_size + shard.size_bytes > max_load_size:
            load_windows.append(window)
            window = []
            window_size = 0
        window.append(shard)
        window_size += shard.size_bytes
    if window:
        load_windows.append(window)

    for window_index, load_window in enumerate(load_windows, start=1):
        if prepare_fragment is not None:
            load, prepare, save = write_fragment_window(load_window, sources, output_dir, prepare_fragment)
            if shard_written is not None:
                for output_shard in load_window:
                    shard_written(output_shard.filename, len(output_shard.tensor_names))
            if log_timings:
                log.info(
                    f"Weight window {window_index}/{len(load_windows)} ({len(load_window)} shards): "
                    f"load {load:.2f}s, prepare {prepare:.2f}s, save {save:.2f}s",
                    rank0_only=world_size == 1,
                )
            continue

        load_started = perf_counter()
        window_target_names = [name for shard in load_window for name in shard.tensor_names]
        batched_sources: dict[Callable[[list[str]], dict[str, torch.Tensor]], list[str]] = {}
        for target_name in window_target_names:
            source = sources[target_name]
            if source.load_many is not None:
                batched_sources.setdefault(source.load_many, []).append(source.name)
        loaded: dict[tuple[Callable[[list[str]], dict[str, torch.Tensor]], str], torch.Tensor] = {}
        for load_many, source_names in batched_sources.items():
            loaded.update({(load_many, name): tensor for name, tensor in load_many(source_names).items()})
        load_seconds = perf_counter() - load_started
        prepare_seconds = 0.0
        save_seconds = 0.0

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
            prepare_started = perf_counter()
            shard = prepare_shard(output_shard.tensor_names, loaded)
            save_started = perf_counter()
            prepare_seconds += save_started - prepare_started
            save_file(shard, output_dir / output_shard.filename, metadata={"format": "pt"})
            save_seconds += perf_counter() - save_started
            if shard_written is not None:
                shard_written(output_shard.filename, len(shard))
            del shard
        del loaded
        if log_timings:
            log.info(
                f"Weight window {window_index}/{len(load_windows)} ({len(load_window)} shards): "
                f"load {load_seconds:.2f}s, prepare {prepare_seconds:.2f}s, save {save_seconds:.2f}s",
                rank0_only=world_size == 1,
            )

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        missing_shards = [
            shard.filename
            for shard in (*output_shards, *already_written_shards)
            if not (output_dir / shard.filename).is_file()
        ]
        if missing_shards:
            raise RuntimeError(
                f"Distributed checkpoint export is missing {len(missing_shards)} output shards, "
                f"starting with {missing_shards[:4]}."
            )

    if rank == 0 and (state_dict_split.is_sharded or already_written_shards):
        metadata = dict(state_dict_split.metadata)
        if already_written_shards:
            metadata["total_size"] += sum(shard.size_bytes for shard in already_written_shards)
            shards = (*already_written_shards, *output_shards)
            shard_count = len(shards)
            final_paths = [
                output_dir
                / filename_pattern.format(suffix=f"-{index:05d}-of-{shard_count:05d}" if shard_count > 1 else "")
                for index in range(1, shard_count + 1)
            ]
            for path in final_paths:
                if path.exists() or path.is_symlink():
                    raise FileExistsError(path)
            weight_map = {}
            for shard, path in zip(shards, final_paths, strict=True):
                (output_dir / shard.filename).rename(path)
                weight_map.update(dict.fromkeys(shard.tensor_names, path.name))
        else:
            weight_map = dict(state_dict_split.tensor_to_filename)
        index = {"metadata": metadata, "weight_map": weight_map}
        (output_dir / index_filename).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")

    if world_size > 1:
        dist.barrier()


class _CachedHuggingFaceStorageReader(dcp.HuggingFaceStorageReader):
    """Reuse shard metadata across loads from one immutable snapshot."""

    def __init__(self, path: str, thread_count: int = 1) -> None:
        super().__init__(path, thread_count=thread_count)
        self._cached_metadata: Metadata | None = None

    def read_metadata(self) -> Metadata:
        if self._cached_metadata is None:
            self._cached_metadata = super().read_metadata()
        return self._cached_metadata

    def reset(self, checkpoint_id: str | PathLike[str] | None = None) -> None:
        super().reset(checkpoint_id)
        self._cached_metadata = None


class SafetensorsCheckpoint:
    """Random-access reader for a local sharded or single-file HF checkpoint."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.hf_storage_reader = _CachedHuggingFaceStorageReader(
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

    def load_fragments(self, names: Sequence[str]) -> Iterator[TensorFragment]:
        """Read Safetensors data in slices along the first tensor axis."""
        by_file: dict[str, list[str]] = {}
        for name in names:
            by_file.setdefault(self.weight_map[name], []).append(name)
        for filename, file_names in by_file.items():
            with safe_open(str(self.path / filename), framework="pt", device="cpu") as shard:
                for name in file_names:
                    metadata = self.metadata(name)
                    if metadata.ndim == 0 or metadata.numel() == 0:
                        yield TensorFragment(name, shard.get_tensor(name))
                        continue
                    rows = max(1, _HF_FRAGMENT_BYTES // (metadata[0].numel() * metadata.element_size()))
                    tensor_slice = shard.get_slice(name)
                    for start in range(0, metadata.shape[0], rows):
                        yield TensorFragment(name, tensor_slice[start : start + rows], start)


class ExportDcpFileSystemReader(FileSystemReader):
    """Read an immutable local DCP across streamed export windows."""

    def __init__(self, path: str | PathLike[str]) -> None:
        super().__init__(path)
        self._cached_metadata: Metadata | None = None

    def read_metadata(self, *args: Any, **kwargs: Any) -> Metadata:
        if kwargs.get("rank") is not None:
            return super().read_metadata(*args, **kwargs)
        if self._cached_metadata is None:
            self._cached_metadata = super().read_metadata(*args, **kwargs)
        return self._cached_metadata

    def reset(self, checkpoint_id: str | PathLike[str] | None = None) -> None:
        super().reset(checkpoint_id)
        self._cached_metadata = None

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        per_file: dict[str, list[ReadItem]] = {}
        for item in plan.items:
            info = self.storage_data[item.storage_index]
            per_file.setdefault(info.relative_path, []).append(item)

        ordered_items = []
        for items in per_file.values():
            ordered_items.extend(sorted(items, key=lambda item: self.storage_data[item.storage_index].offset))
        return super().read_data(replace(plan, items=ordered_items), planner)


@dataclass(frozen=True)
class DcpTensorRecord:
    """One serialized DCP record containing complete tensor rows."""

    name: str
    chunk: ChunkStorageMetadata
    location: _StorageInfo

    @property
    def filename(self) -> str:
        return self.location.relative_path

    @property
    def offset(self) -> int:
        return self.location.offset


class DcpCheckpoint:
    """Random-access reader for the selected DCP net or EMA namespace."""

    def __init__(
        self,
        storage_reader: StorageReader,
        *,
        use_ema_weights: bool,
        output_dtype: torch.dtype | None = torch.bfloat16,
        preserve_dtype_for_suffixes: tuple[str, ...] = (),
    ) -> None:
        if output_dtype is not None and not output_dtype.is_floating_point:
            raise ValueError(f"output_dtype must be floating point, got {output_dtype}.")
        self.storage_reader: StorageReader = storage_reader
        self.output_dtype = output_dtype
        self.preserve_dtype_for_suffixes = preserve_dtype_for_suffixes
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

    def _resolve_output_dtype(self, name: str, source_dtype: torch.dtype) -> torch.dtype:
        if name.endswith(self.preserve_dtype_for_suffixes):
            return source_dtype
        if self.output_dtype is not None and source_dtype.is_floating_point:
            return self.output_dtype
        return source_dtype

    def metadata(self, name: str) -> torch.Tensor:
        metadata = self.checkpoint_metadata.state_dict_metadata[name]
        assert isinstance(metadata, TensorStorageMetadata)
        return torch.empty(
            tuple(metadata.size),
            dtype=self._resolve_output_dtype(name, metadata.properties.dtype),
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
                dtype=self._resolve_output_dtype(name, metadata.properties.dtype),
                device="cpu",
            )
        dcp.load(
            state_dict,
            storage_reader=self.storage_reader,
            planner=ExpertLayoutLoadPlanner(allow_partial_load=True),
            no_dist=True,
        )
        return {name: tensor.contiguous() for name, tensor in state_dict.items()}

    def fragment_records(self, name: str) -> list[DcpTensorRecord] | None:
        """Plan native records for complete rows, or require a whole-tensor load."""
        locations = self.checkpoint_metadata.storage_data
        if not isinstance(self.storage_reader, FileSystemReader) or locations is None:
            return None

        metadata = self.checkpoint_metadata.state_dict_metadata[name]
        assert isinstance(metadata, TensorStorageMetadata)
        if not metadata.size:
            return None

        records: list[DcpTensorRecord] = []
        row = 0
        for chunk in sorted(metadata.chunks, key=lambda chunk: chunk.offsets):
            location = locations.get(MetadataIndex(name, chunk.offsets))
            if (
                chunk.offsets[0] != row
                or any(chunk.offsets[1:])
                or chunk.sizes[0] == 0
                or chunk.sizes[1:] != metadata.size[1:]
                or location is None
                or getattr(location, "transform_descriptors", ())
            ):
                return None
            records.append(DcpTensorRecord(name, chunk, location))
            row += chunk.sizes[0]
        return records if records and row == metadata.size[0] else None

    def read_fragment_file(
        self, filename: str, records: Sequence[DcpTensorRecord]
    ) -> Generator[TensorFragment, None, None]:
        """Open one DCP file and read its selected records in physical order."""
        reader = self.storage_reader
        if not isinstance(reader, FileSystemReader):
            raise ValueError("Reading DCP row fragments requires a local file-system reader.")
        path = reader.fs.concat_path(reader.path, filename)
        with reader.fs.create_stream(path, "rb") as file:
            for record in sorted(records, key=lambda record: record.offset):
                if record.filename != filename:
                    raise ValueError(
                        f"DCP record for {record.name!r} belongs to {record.filename}, expected {filename}."
                    )
                tensor = torch.load(reader._slice_file(file, record.location), map_location="cpu", weights_only=True)
                if not isinstance(tensor, torch.Tensor) or tensor.shape != record.chunk.sizes:
                    raise ValueError(f"Invalid DCP record for {record.name!r} at {tuple(record.chunk.offsets)}.")
                output_dtype = self.metadata(record.name).dtype
                yield TensorFragment(record.name, tensor.to(dtype=output_dtype), record.chunk.offsets[0])
                del tensor

    def read_fragment_files(
        self, by_file: Mapping[str, Sequence[DcpTensorRecord]]
    ) -> Generator[TensorFragment, None, None]:
        """Read the selected files with one record of prefetch."""
        if not by_file:
            return

        def read_records() -> Generator[TensorFragment, None, None]:
            for filename, records in by_file.items():
                yield from self.read_fragment_file(filename, records)

        # One reader owns the file handles and stays at most one record ahead of the writer.
        with closing(read_records()) as fragments, ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(next, fragments, None)
            while (fragment := pending.result()) is not None:
                pending = executor.submit(next, fragments, None)
                yield fragment

    def load_fragments(self, names: Sequence[str]) -> Iterator[TensorFragment]:
        """Read complete row ranges directly from their native DCP records."""
        by_file: dict[str, list[DcpTensorRecord]] = {}
        whole_tensors: list[str] = []
        for name in names:
            records = self.fragment_records(name)
            if records is None:
                whole_tensors.append(name)
                continue
            for record in records:
                by_file.setdefault(record.filename, []).append(record)

        yield from self.read_fragment_files(by_file)
        for name in whole_tensors:
            yield TensorFragment(name, self.load(name))


def _torch_dtype_from_safetensors_header(dtype: str) -> torch.dtype:
    """Translate the dtype code returned by ``get_slice()`` without loading tensor data."""
    try:
        return SAFETENSORS_DTYPES[dtype]
    except KeyError as exc:
        raise ValueError(f"Unsupported Safetensors dtype: {dtype}") from exc

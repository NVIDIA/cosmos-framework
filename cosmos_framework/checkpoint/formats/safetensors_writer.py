# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Write checkpoint weights into Safetensors files.

Each worker opens all its assigned output shards together in one window.
It uses each weight's shape and dtype to calculate where its bytes belong.

A DCP file can contain pieces of weights for several output files, and
one weight can span several DCP files. The reader groups the pieces it
needs for the window by input file. As each piece arrives, the writer
writes it to its assigned location in the output file. The worker can
fill the files without holding all their weights in memory at once.
"""

import json
import struct
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from os import pwrite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import torch

SAFETENSORS_DTYPES = {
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
_SAFETENSORS_DTYPE_CODES = {dtype: code for code, dtype in SAFETENSORS_DTYPES.items()}


@dataclass(frozen=True)
class TensorFragment:
    """A whole tensor or a contiguous slice along its first axis.

    ``name`` is the checkpoint tensor name. ``row_start`` is the zero-based
    offset along axis 0, or ``None`` for a whole tensor.
    """

    name: str
    tensor: torch.Tensor
    row_start: int | None = None


FragmentLoader = Callable[[Sequence[str]], Iterator[TensorFragment]]
PrepareFragment = Callable[[str, TensorFragment], torch.Tensor]


@dataclass(frozen=True)
class TensorSource:
    """Describe a source weight and how to write it to the output checkpoint.

    ``metadata`` gives the exported shape and dtype, usually as a tensor
    on the meta device. The writer uses it to plan the output before reading
    any weight values.

    ``load_fragments`` takes source tensor names and yields their actual data
    in slices along axis 0. For example, a weight ``W`` of shape ``[8, 4]``
    can yield ``W[:3]`` with ``row_start=0`` and ``W[3:]`` with ``row_start=3``.
    Readers may yield fragments in a different order than requested, for example
    by source file. Each fragment carries its source name and offset so the writer
    can place it immediately.
    A whole tensor has ``row_start=None``. If the callback is absent, the writer
    uses ``load`` to read the whole tensor.
    """

    name: str
    metadata: torch.Tensor
    load: Callable[[str], torch.Tensor]
    load_many: Callable[[list[str]], dict[str, torch.Tensor]] | None = None
    load_fragments: FragmentLoader | None = None


@dataclass(frozen=True)
class OutputShard:
    shard_index: int
    filename: str
    tensor_names: tuple[str, ...]
    size_bytes: int


def _pwrite_all(fd: int, data: memoryview, offset: int) -> None:
    while data:
        count = pwrite(fd, data, offset)
        if count == 0:
            raise OSError("Safetensors write made no progress.")
        data = data[count:]
        offset += count


@contextmanager
def _create_fragment_shard(
    path: Path, output_specs: Mapping[str, torch.Tensor]
) -> Iterator[tuple[int, dict[str, int]]]:
    """Write the header and set the final file length from the output tensor specs.

    The header stores offsets relative to the tensor data section. Yield the
    open file descriptor and absolute byte offsets for fragment writes. The
    descriptor stays open until the context exits.
    """
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    size = 0
    offsets: dict[str, int] = {}
    # Store wider elements first so every tensor is aligned without padding between tensors.
    for name in sorted(output_specs, key=lambda name: (-output_specs[name].element_size(), name)):
        tensor = output_specs[name]
        end = size + tensor.numel() * tensor.element_size()
        header[name] = {
            "dtype": _SAFETENSORS_DTYPE_CODES[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [size, end],
        }
        offsets[name] = size
        size = end
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    prefix = struct.pack("<Q", len(encoded)) + encoded
    with path.open("xb", buffering=0) as file:
        _pwrite_all(file.fileno(), memoryview(prefix), 0)
        file.truncate(len(prefix) + size)
        yield file.fileno(), {name: len(prefix) + offset for name, offset in offsets.items()}


def write_fragment_window(
    shards: Sequence[OutputShard],
    sources: Mapping[str, TensorSource],
    output_dir: Path,
    prepare_fragment: PrepareFragment,
) -> tuple[float, float, float]:
    """Write a group of output shards from tensor data supplied by the loaders.

    Keep the shard files open while the loaders yield whole tensors or slices
    along axis 0. Write each fragment at its target position as soon as it is
    ready. Check that the fragments cover every tensor exactly once before
    publishing the shards.

    Return the time spent loading, preparing, and saving in seconds.
    """
    load_seconds = prepare_seconds = 0.0
    save_started = perf_counter()
    destinations: dict[str, tuple[int, int]] = {}
    written_ranges: dict[str, list[tuple[int, int]]] = {}
    targets_by_loader: dict[FragmentLoader, dict[str, list[str]]] = {}
    whole_tensor_targets: list[str] = []
    # Keep incomplete shards on the destination filesystem for an atomic publication.
    with TemporaryDirectory(prefix=".shards-", dir=output_dir) as staging, ExitStack() as stack:
        staging_dir = Path(staging)
        for shard in shards:
            fd, offsets = stack.enter_context(
                _create_fragment_shard(
                    staging_dir / shard.filename, {name: sources[name].metadata for name in shard.tensor_names}
                )
            )
            for name in shard.tensor_names:
                destinations[name] = fd, offsets[name]
                written_ranges[name] = []
                source = sources[name]
                if source.load_fragments is None:
                    whole_tensor_targets.append(name)
                else:
                    targets = targets_by_loader.setdefault(source.load_fragments, {})
                    targets.setdefault(source.name, []).append(name)
        save_seconds = perf_counter() - save_started

        def write_fragment(name: str, fragment: TensorFragment) -> None:
            nonlocal prepare_seconds, save_seconds
            started = perf_counter()
            tensor = prepare_fragment(name, fragment).contiguous()
            metadata = sources[name].metadata
            if tensor.dtype != metadata.dtype:
                raise ValueError(f"{name!r} produced {tensor.dtype}, expected {metadata.dtype}.")
            start = 0 if fragment.row_start is None else fragment.row_start * metadata[0].numel()
            end = start + tensor.numel()
            if not 0 <= start <= end <= metadata.numel():
                raise ValueError(f"Invalid fragment range for {name!r}: {start}:{end}.")
            payload = memoryview(tensor.reshape(-1).view(torch.uint8).numpy())
            fd, offset = destinations[name]
            ready = perf_counter()
            _pwrite_all(fd, payload, offset + start * metadata.element_size())
            written_ranges[name].append((start, end))
            prepare_seconds += ready - started
            save_seconds += perf_counter() - ready

        for loader, targets in targets_by_loader.items():
            load_started = perf_counter()
            for fragment in loader(list(targets)):
                load_seconds += perf_counter() - load_started
                for name in targets[fragment.name]:
                    write_fragment(name, fragment)
                del fragment
                load_started = perf_counter()

        for name in whole_tensor_targets:
            source = sources[name]
            load_started = perf_counter()
            tensor = source.load(source.name)
            load_seconds += perf_counter() - load_started
            write_fragment(name, TensorFragment(source.name, tensor))
            del tensor

        save_started = perf_counter()
        for name, written in written_ranges.items():
            offset = 0
            for start, end in sorted(written):
                if start != offset:
                    raise RuntimeError(f"Missing or overlapping fragments for {name!r} at element {offset}.")
                offset = end
            if not written or offset != sources[name].metadata.numel():
                raise RuntimeError(f"Incomplete Safetensors output for {name!r}.")
        stack.close()
        for shard in shards:
            (staging_dir / shard.filename).replace(output_dir / shard.filename)
        save_seconds += perf_counter() - save_started
    return load_seconds, prepare_seconds, save_seconds

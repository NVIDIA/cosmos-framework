# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Copy Safetensors weights as byte ranges.

The caller supplies the input and output names of the selected tensors.
This module writes those names to a new header and copies the tensor data
directly from the source file.
"""

import errno
import json
import os
import shutil
import struct
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, TypedDict

from safetensors import safe_open

from cosmos_framework.checkpoint.formats.safetensors_writer import SAFETENSORS_DTYPES

_COPY_BUFFER_SIZE = 8 * 1024**2
_SENDFILE_UNSUPPORTED = {errno.EINVAL, errno.ENOSYS, errno.ENOTSOCK, errno.EOPNOTSUPP, errno.EXDEV}
_MAX_HEADER_SIZE = 100_000_000
_HEADER_LENGTH_SIZE = 8


class _TensorHeader(TypedDict):
    dtype: str
    shape: list[int]
    data_offsets: list[int]


def _copy_ranges(source: BinaryIO, target: BinaryIO, data_start: int, ranges: list[tuple[int, int]]) -> None:
    """Append the selected byte ranges to the target in the given order.

    Each range is a half-open interval relative to ``data_start``, the start
    of the tensor data in the source file. Use ``sendfile`` when supported
    and resume with buffered reads and writes if it is unavailable.
    """
    sendfile = getattr(os, "sendfile", None)
    if sendfile is not None:
        target.flush()
    for start, end in ranges:
        offset = data_start + start
        remaining = end - start
        while sendfile is not None and remaining:
            try:
                copied = sendfile(target.fileno(), source.fileno(), offset, remaining)
            except OSError as exc:
                if exc.errno not in _SENDFILE_UNSUPPORTED:
                    raise
                sendfile = None
                # Resume at the descriptor position after any successful sends.
                target.seek(os.lseek(target.fileno(), 0, os.SEEK_CUR))
                break
            if not copied:
                raise OSError("Safetensors source ended before the selected payload was copied.")
            offset += copied
            remaining -= copied
        if not remaining:
            continue
        source.seek(offset)
        while remaining:
            data = source.read(min(remaining, _COPY_BUFFER_SIZE))
            if not data:
                raise OSError("Safetensors source ended before the selected payload was copied.")
            target.write(data)
            remaining -= len(data)


def copy_safetensors_shard(source: Path, destination: Path, tensor_names: Mapping[str, str]) -> None:
    """Create a shard from the source-to-destination names in ``tensor_names``.

    If every tensor is selected and the new header fits in the original
    header space, copy the whole file and replace the header in the copy.
    Otherwise, write a new header with updated offsets, then append the
    selected tensor bytes. Validate the temporary shard before publishing it
    at the new ``destination`` path.
    """
    target_names = set(tensor_names.values())
    if not target_names or len(target_names) != len(tensor_names) or "__metadata__" in target_names:
        raise ValueError("A Safetensors shard copy requires nonempty, unique tensor names.")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)

    with source.open("rb") as source_file:
        (header_size,) = struct.unpack("<Q", source_file.read(_HEADER_LENGTH_SIZE))
        if header_size > _MAX_HEADER_SIZE:
            raise ValueError(f"Safetensors header exceeds {_MAX_HEADER_SIZE} bytes: {source}")
        source_header: dict[str, _TensorHeader] = json.loads(source_file.read(header_size))
        source_header.pop("__metadata__", None)
        whole_shard = source_header.keys() == tensor_names.keys()
        selected = sorted(tensor_names, key=lambda name: source_header[name]["data_offsets"])
        if not whole_shard:
            # Dropping bytes can misalign wider tensors. Keep source order within each width to merge adjacent reads.
            selected.sort(key=lambda name: -SAFETENSORS_DTYPES[source_header[name]["dtype"]].itemsize)
        output_header: dict[str, _TensorHeader | dict[str, str]] = {"__metadata__": {"format": "pt"}}
        ranges: list[tuple[int, int]] = []
        offset = 0
        for source_name in selected:
            target_name = tensor_names[source_name]
            info = source_header[source_name]
            start, end = info["data_offsets"]
            next_offset = offset + end - start
            output_header[target_name] = {**info, "data_offsets": [offset, next_offset]}
            offset = next_offset
            if end > start:
                if ranges and ranges[-1][1] == start:
                    ranges[-1] = ranges[-1][0], end
                else:
                    ranges.append((start, end))
        encoded = json.dumps(output_header, separators=(",", ":")).encode()

        with TemporaryDirectory(prefix=".copy-shard-", dir=destination.parent) as staging_dir:
            staged = Path(staging_dir) / destination.name
            if whole_shard and len(encoded) <= header_size:
                shutil.copyfile(source, staged)
                with staged.open("r+b") as staged_file:
                    staged_file.seek(_HEADER_LENGTH_SIZE)
                    staged_file.write(encoded.ljust(header_size, b" "))
            else:
                encoded += b" " * (-len(encoded) % 8)
                with staged.open("wb") as staged_file:
                    staged_file.write(struct.pack("<Q", len(encoded)))
                    staged_file.write(encoded)
                    _copy_ranges(source_file, staged_file, _HEADER_LENGTH_SIZE + header_size, ranges)
            # Validate the header and tensor extents before publishing the shard.
            with safe_open(str(staged), framework="pt", device="cpu"):
                pass
            staged.replace(destination)

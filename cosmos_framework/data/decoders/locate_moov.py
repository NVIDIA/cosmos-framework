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

"""Locate the top-level ``moov`` box in a seekable MP4 byte stream."""

from __future__ import annotations

import struct
from typing import BinaryIO


def _read_exact(source: BinaryIO, size: int) -> bytes:
    data = source.read(size)
    if len(data) != size:
        raise ValueError(f"Truncated MP4: expected {size} bytes, received {len(data)}")
    return data


def _read_box_header(source: BinaryIO, offset: int, file_size: int) -> tuple[bytes, int]:
    """Read and validate one MP4 box header at ``offset``."""
    source.seek(offset)
    header = _read_exact(source, 8)
    size32, box_type = struct.unpack(">I4s", header)
    header_size = 8
    if size32 == 1:
        extended_size = _read_exact(source, 8)
        box_size = struct.unpack(">Q", extended_size)[0]
        header_size = 16
    elif size32 == 0:
        box_size = file_size - offset
    else:
        box_size = size32
    if box_size < header_size or offset + box_size > file_size:
        raise ValueError(f"Invalid MP4 box {box_type!r} at offset {offset}: size={box_size}, file_size={file_size}")
    return box_type, box_size


def locate_mp4_moov(source: BinaryIO, file_size: int) -> tuple[int, int]:
    """Return the byte offset and encoded size of the top-level ``moov`` box."""
    if file_size <= 0:
        raise ValueError(f"file_size must be positive, got {file_size}")
    offset = 0
    while offset < file_size:
        box_type, box_size = _read_box_header(source, offset, file_size)
        if box_type == b"moov":
            return offset, box_size
        offset += box_size
    raise ValueError("MP4 does not contain a top-level moov box")


if __name__ == "__main__":
    import io
    import sys
    from pathlib import Path

    if len(sys.argv) != 2:
        raise SystemExit(
            f"Usage: {sys.executable} -m cosmos_framework.data.decoders.locate_moov VIDEO.mp4"
        )

    video_bytes = Path(sys.argv[1]).read_bytes()
    moov_offset, moov_size = locate_mp4_moov(io.BytesIO(video_bytes), len(video_bytes))
    print(f"{moov_offset=}, {moov_size=}")

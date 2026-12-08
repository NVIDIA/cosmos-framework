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

"""Shared MP4 box-parsing primitives for remote video utilities."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class MP4Box:
    """One ISO base media file-format box within an in-memory byte range."""

    box_type: bytes  # Four-byte box type, such as b"moov" or b"mdat".
    start: int  # Offset of the box header in the enclosing byte buffer.
    payload_start: int  # Offset of the first payload byte after the box header.
    end: int  # Exclusive offset of the box's final byte.


def iter_boxes(data: bytes, start: int, end: int) -> Iterator[MP4Box]:
    """Yield consecutive MP4 boxes contained in the in-memory range ``[start, end)``."""
    offset = start
    while offset < end:
        if end - offset < 8:
            raise ValueError(f"Truncated MP4 box header at in-memory offset {offset}")
        size32, box_type = struct.unpack_from(">I4s", data, offset)
        header_size = 8
        if size32 == 1:
            if end - offset < 16:
                raise ValueError(f"Truncated extended MP4 box header at in-memory offset {offset}")
            box_size = struct.unpack_from(">Q", data, offset + 8)[0]
            header_size = 16
        elif size32 == 0:
            box_size = end - offset
        else:
            box_size = size32
        box_end = offset + box_size
        if box_size < header_size or box_end > end:
            raise ValueError(f"Invalid MP4 box {box_type!r} at in-memory offset {offset}: size={box_size}")
        yield MP4Box(box_type=box_type, start=offset, payload_start=offset + header_size, end=box_end)
        offset = box_end


def children(data: bytes, parent: MP4Box) -> Iterator[MP4Box]:
    """Yield the boxes directly contained in ``parent``."""
    return iter_boxes(data, parent.payload_start, parent.end)


def find_child(data: bytes, parent: MP4Box, box_type: bytes) -> MP4Box | None:
    """Return the first direct child with ``box_type``, or ``None`` when absent."""
    return next((box for box in children(data, parent) if box.box_type == box_type), None)


def require_child(data: bytes, parent: MP4Box, box_type: bytes) -> MP4Box:
    """Return a required direct child or raise ``ValueError`` when absent."""
    box = find_child(data, parent, box_type)
    if box is None:
        raise ValueError(f"MP4 box {parent.box_type!r} is missing required child {box_type!r}")
    return box


def full_box_payload(box: MP4Box) -> int:
    """Return the payload offset after a FullBox's four-byte version-and-flags field."""
    if box.end - box.payload_start < 4:
        raise ValueError(f"Truncated full MP4 box {box.box_type!r}")
    return box.payload_start + 4


def find_video_track(moov: bytes, moov_box: MP4Box) -> MP4Box:
    """Return the first track whose media handler type is video."""
    for track in (box for box in children(moov, moov_box) if box.box_type == b"trak"):
        media = find_child(moov, track, b"mdia")
        if media is None:
            continue
        handler = find_child(moov, media, b"hdlr")
        if handler is None:
            continue
        payload = full_box_payload(handler)
        if payload + 8 <= handler.end and moov[payload + 4 : payload + 8] == b"vide":
            return track
    raise ValueError("MP4 moov does not contain a video track")

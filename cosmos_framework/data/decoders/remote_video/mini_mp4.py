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

"""Build self-contained mini-MP4s from selected remote-video media bytes."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass

from cosmos_framework.data.decoders.remote_video.frame_index import MP4FrameIndex
from cosmos_framework.data.decoders.remote_video.mp4 import (
    MP4Box,
    find_video_track,
    full_box_payload,
    iter_boxes,
    require_child,
)


@dataclass(frozen=True)
class MiniMP4:
    """Self-contained video-only MP4 for one requested presentation window."""

    data: bytes  # Complete ftyp + rewritten moov + selected-sample mdat bytes.
    mappings: bytes  # TorchCodec frame metadata for the reconstructed local timeline.
    requested_indices: tuple[int, ...]  # Mini-MP4 presentation indices corresponding to the requested frames.


# =============================================================================
# Mini-MP4 construction
# =============================================================================


def _make_box(box_type: bytes, payload: bytes) -> bytes:
    """Serialize an MP4 box with a standard or extended-size header."""
    if len(box_type) != 4:
        raise ValueError(f"MP4 box type must contain four bytes, got {box_type!r}")
    size = 8 + len(payload)
    if size <= 0xFFFFFFFF:
        return struct.pack(">I4s", size, box_type) + payload
    return struct.pack(">I4sQ", 1, box_type, 16 + len(payload)) + payload


def _make_full_box(box_type: bytes, version: int, flags: int, payload: bytes) -> bytes:
    """Serialize a FullBox whose payload begins with one-byte version and three-byte flags."""
    if not 0 <= version <= 255 or not 0 <= flags <= 0xFFFFFF:
        raise ValueError(f"Invalid full-box version={version} or flags={flags}")
    return _make_box(box_type, bytes([version]) + flags.to_bytes(3, "big") + payload)


def _box_bytes(data: bytes, box: MP4Box) -> bytes:
    """Copy one complete box, including its header, from ``data``."""
    return data[box.start : box.end]


def _box_timescale(data: bytes, box: MP4Box) -> int:
    """Read the timestamp units per second from a versioned ``mvhd`` or ``mdhd`` box."""
    relative_payload = box.payload_start - box.start
    box_data = _box_bytes(data, box)
    version = box_data[relative_payload]
    timescale_offset = relative_payload + (20 if version == 1 else 12)
    if timescale_offset + 4 > len(box_data):
        raise ValueError(f"Truncated timescale in {box.box_type!r}")
    timescale = struct.unpack_from(">I", box_data, timescale_offset)[0]
    if timescale == 0:
        raise ValueError(f"Invalid zero timescale in {box.box_type!r}")
    return timescale


def _patch_box_duration(data: bytes, box: MP4Box, duration: int, *, track_header: bool = False) -> bytes:
    """Copy a movie, media, or track header box and replace its duration field."""
    box_data = bytearray(_box_bytes(data, box))
    relative_payload = box.payload_start - box.start
    version = box_data[relative_payload]
    if track_header:
        duration_offset = relative_payload + (28 if version == 1 else 20)
    else:
        duration_offset = relative_payload + (24 if version == 1 else 16)
    duration_format = ">Q" if version == 1 else ">I"
    maximum_duration = 0xFFFFFFFFFFFFFFFF if version == 1 else 0xFFFFFFFF
    if not 0 <= duration <= maximum_duration or duration_offset + struct.calcsize(duration_format) > len(box_data):
        raise ValueError(f"Duration {duration} does not fit {box.box_type!r} version {version}")
    struct.pack_into(duration_format, box_data, duration_offset, duration)
    return bytes(box_data)


def _run_length_encode(values: tuple[int, ...]) -> list[tuple[int, int]]:
    """Encode consecutive equal values as ``(count, value)`` pairs for MP4 timing tables."""
    if not values:
        return []
    entries: list[tuple[int, int]] = []
    current = values[0]
    count = 1
    for value in values[1:]:
        if value == current:
            count += 1
        else:
            entries.append((count, current))
            current = value
            count = 1
    entries.append((count, current))
    return entries


def _build_stts(durations: tuple[int, ...]) -> bytes:
    """Build an ``stts`` box from per-sample decode durations."""
    entries = _run_length_encode(durations)
    payload = struct.pack(">I", len(entries)) + b"".join(struct.pack(">II", count, value) for count, value in entries)
    return _make_full_box(b"stts", 0, 0, payload)


def _build_ctts(offsets: tuple[int, ...]) -> bytes | None:
    """Build an optional ``ctts`` box from decode-to-presentation time offsets."""
    if not any(offsets):
        return None
    entries = _run_length_encode(offsets)
    version = 1 if any(value < 0 for value in offsets) else 0
    entry_format = ">Ii" if version == 1 else ">II"
    payload = struct.pack(">I", len(entries)) + b"".join(
        struct.pack(entry_format, count, value) for count, value in entries
    )
    return _make_full_box(b"ctts", version, 0, payload)


def _build_stss(key_frame_indices: tuple[int, ...]) -> bytes:
    """Build an ``stss`` box from zero-based keyframe indices."""
    payload = struct.pack(">I", len(key_frame_indices)) + b"".join(
        struct.pack(">I", index + 1) for index in key_frame_indices
    )
    return _make_full_box(b"stss", 0, 0, payload)


def _build_stbl(
    sample_description: bytes,
    durations: tuple[int, ...],
    composition_offsets: tuple[int, ...],
    key_frame_indices: tuple[int, ...],
    sample_sizes: tuple[int, ...],
    sample_description_index: int,
    chunk_offset: int,
) -> bytes:
    """Build a single-chunk sample table describing the selected mini-MP4 samples."""
    stts = _build_stts(durations)
    ctts = _build_ctts(composition_offsets)
    stss = _build_stss(key_frame_indices)
    stsc = _make_full_box(
        b"stsc",
        0,
        0,
        struct.pack(">IIII", 1, 1, len(sample_sizes), sample_description_index),
    )
    stsz_payload = struct.pack(">II", 0, len(sample_sizes)) + b"".join(struct.pack(">I", size) for size in sample_sizes)
    stsz = _make_full_box(b"stsz", 0, 0, stsz_payload)
    if chunk_offset <= 0xFFFFFFFF:
        chunk_offsets = _make_full_box(b"stco", 0, 0, struct.pack(">II", 1, chunk_offset))
    else:
        chunk_offsets = _make_full_box(b"co64", 0, 0, struct.pack(">IQ", 1, chunk_offset))
    children = [sample_description, stts]
    if ctts is not None:
        children.append(ctts)
    children.extend([stss, stsc, stsz, chunk_offsets])
    return _make_box(b"stbl", b"".join(children))


def _validate_sample_description(moov: bytes, stsd: MP4Box, sample_description_index: int) -> None:
    """Require the selected sample description to use a supported AVC or HEVC codec."""
    offset = full_box_payload(stsd)
    if offset + 4 > stsd.end:
        raise ValueError("Truncated stsd entry count")
    entry_count = struct.unpack_from(">I", moov, offset)[0]
    entries = list(iter_boxes(moov, offset + 4, stsd.end))
    if len(entries) != entry_count:
        raise ValueError(f"stsd declares {entry_count} entries but contains {len(entries)}")
    if not 1 <= sample_description_index <= entry_count:
        raise ValueError(
            f"Sample description index {sample_description_index} is outside stsd entry count {entry_count}"
        )
    sample_entry_type = entries[sample_description_index - 1].box_type
    if sample_entry_type not in {b"avc1", b"avc3", b"hvc1", b"hev1"}:
        raise ValueError(
            f"Mini-MP4 requires an AVC/HEVC sample description, got index={sample_description_index}, "
            f"type={sample_entry_type!r}"
        )


def _build_mini_moov(index: MP4FrameIndex, first_sample: int, last_sample: int, chunk_offset: int) -> bytes:
    """Build a video-only ``moov`` with copied codec metadata and tables for the selected samples."""
    moov = index.moov
    top_level_boxes = list(iter_boxes(moov, 0, len(moov)))
    if len(top_level_boxes) != 1 or top_level_boxes[0].box_type != b"moov":
        raise ValueError("Frame index does not contain exactly one moov box")
    source_moov = top_level_boxes[0]
    source_trak = find_video_track(moov, source_moov)
    source_mdia = require_child(moov, source_trak, b"mdia")
    source_minf = require_child(moov, source_mdia, b"minf")
    source_stbl = require_child(moov, source_minf, b"stbl")

    mvhd = require_child(moov, source_moov, b"mvhd")
    tkhd = require_child(moov, source_trak, b"tkhd")
    mdhd = require_child(moov, source_mdia, b"mdhd")
    hdlr = require_child(moov, source_mdia, b"hdlr")
    vmhd = require_child(moov, source_minf, b"vmhd")
    dinf = require_child(moov, source_minf, b"dinf")
    stsd = require_child(moov, source_stbl, b"stsd")

    durations = index.sample_durations[first_sample:last_sample]
    composition_offsets = index.composition_offsets[first_sample:last_sample]
    sample_sizes = index.sample_sizes[first_sample:last_sample]
    sample_description_indices = set(index.sample_description_indices[first_sample:last_sample])
    if len(sample_description_indices) != 1:
        raise ValueError(
            f"Mini-MP4 does not support a sample window with multiple descriptions: {sample_description_indices}"
        )
    sample_description_index = next(iter(sample_description_indices))
    _validate_sample_description(moov, stsd, sample_description_index)
    key_frame_indices = tuple(
        sample - first_sample for sample in sorted(index.key_frame_samples) if first_sample <= sample < last_sample
    )
    media_duration = sum(durations)
    media_timescale = _box_timescale(moov, mdhd)
    movie_timescale = _box_timescale(moov, mvhd)
    movie_duration = (media_duration * movie_timescale + media_timescale - 1) // media_timescale

    mini_stbl = _build_stbl(
        _box_bytes(moov, stsd),
        durations,
        composition_offsets,
        key_frame_indices,
        sample_sizes,
        sample_description_index,
        chunk_offset,
    )
    mini_minf = _make_box(b"minf", _box_bytes(moov, vmhd) + _box_bytes(moov, dinf) + mini_stbl)
    mini_mdia = _make_box(
        b"mdia",
        _patch_box_duration(moov, mdhd, media_duration) + _box_bytes(moov, hdlr) + mini_minf,
    )
    mini_trak = _make_box(
        b"trak",
        _patch_box_duration(moov, tkhd, movie_duration, track_header=True) + mini_mdia,
    )
    return _make_box(b"moov", _patch_box_duration(moov, mvhd, movie_duration) + mini_trak)


def build_mini_mp4_from_media(
    index: MP4FrameIndex,
    *,
    start_frame: int,
    frame_count: int,
    media_range_start: int,
    media_bytes: bytes,
) -> MiniMP4:
    """Build a self-contained video-only MP4 from fetched media bytes for one presentation window."""
    first_sample, last_sample = index.decode_sample_interval(start_frame, frame_count)
    selected_samples = range(first_sample, last_sample)
    sample_payloads: list[bytes] = []
    for sample in selected_samples:
        relative_start = index.sample_offsets[sample] - media_range_start
        relative_end = relative_start + index.sample_sizes[sample]
        if relative_start < 0 or relative_end > len(media_bytes):
            raise ValueError(
                f"Media range does not contain sample {sample}: relative=[{relative_start}, {relative_end}), "
                f"available={len(media_bytes)}"
            )
        sample_payloads.append(media_bytes[relative_start:relative_end])
    mdat_payload = b"".join(sample_payloads)

    ftyp = _make_box(b"ftyp", b"isom" + struct.pack(">I", 512) + b"isomiso6mp41")
    provisional_moov = _build_mini_moov(index, first_sample, last_sample, 0)
    chunk_offset = len(ftyp) + len(provisional_moov) + 8
    mini_moov = _build_mini_moov(index, first_sample, last_sample, chunk_offset)
    mini_data = ftyp + mini_moov + _make_box(b"mdat", mdat_payload)

    selected_decode_samples = tuple(range(first_sample, last_sample))
    new_decode_timestamps: dict[int, int] = {}
    decode_timestamp = 0
    for sample in selected_decode_samples:
        new_decode_timestamps[sample] = decode_timestamp
        decode_timestamp += index.sample_durations[sample]
    selected_presentation_samples = tuple(
        sample for sample in index.presentation_to_decode_sample if first_sample <= sample < last_sample
    )
    frames = [
        {
            "pts": new_decode_timestamps[sample] + index.composition_offsets[sample],
            "duration": index.sample_durations[sample],
            "key_frame": int(sample in index.key_frame_samples),
        }
        for sample in selected_presentation_samples
    ]
    local_index_by_sample = {sample: position for position, sample in enumerate(selected_presentation_samples)}
    requested_indices = tuple(
        local_index_by_sample[index.presentation_to_decode_sample[position]]
        for position in range(start_frame, start_frame + frame_count)
    )
    mappings = json.dumps({"frames": frames}, separators=(",", ":")).encode()
    return MiniMP4(
        data=mini_data,
        mappings=mappings,
        requested_indices=requested_indices,
    )

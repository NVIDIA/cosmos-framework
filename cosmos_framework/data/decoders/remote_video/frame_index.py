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

"""Locate MP4 metadata and build frame indexes for selective remote video decoding."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from itertools import pairwise

from cosmos_framework.data.decoders.remote_video.mp4 import (
    MP4Box,
    find_child,
    find_video_track,
    full_box_payload,
    iter_boxes,
    require_child,
)


@dataclass(frozen=True)
class MP4FrameIndex:
    """TorchCodec mappings and the remote ``moov`` range used to build them."""

    mappings: bytes  # serialized frame mappings passed to TorchCodec
    frame_count: int
    moov_offset: int
    moov: bytes
    presentation_to_decode_sample: tuple[int, ...]
    key_frame_samples: frozenset[int]  # samples where decoding can safely begin
    sample_durations: tuple[int, ...]
    composition_offsets: tuple[int, ...]
    sample_offsets: tuple[int, ...]
    sample_sizes: tuple[int, ...]
    sample_description_indices: tuple[int, ...]

    @property
    def moov_size(self) -> int:
        """Return the encoded ``moov`` size."""
        return len(self.moov)

    def decode_sample_interval(self, start_frame: int, frame_count: int) -> tuple[int, int]:
        """Return the decode-order sample interval needed for a presentation window."""
        if start_frame < 0 or frame_count <= 0 or start_frame + frame_count > self.frame_count:
            raise ValueError(f"Invalid frame window start={start_frame}, count={frame_count}, total={self.frame_count}")
        # Search backward in presentation order for the nearest frame backed by a keyframe sample.
        key_frame_position = next(
            (
                position
                for position in range(start_frame, -1, -1)
                if self.presentation_to_decode_sample[position] in self.key_frame_samples
            ),
            None,
        )
        if key_frame_position is None:
            raise ValueError(f"No preceding keyframe found for presentation frame {start_frame}")
        # Begin decoding at that keyframe's decode-order sample.
        first_sample = self.presentation_to_decode_sample[key_frame_position]
        # Map the requested presentation window to the samples that the decoder must consume.
        requested_samples = self.presentation_to_decode_sample[start_frame : start_frame + frame_count]
        # Cover every requested sample even when decode order differs from presentation order.
        last_sample = max(requested_samples)
        # Include the next keyframe so FFmpeg can emit delayed B-frames without reading beyond the planned range.
        next_key_frame = min((sample for sample in self.key_frame_samples if sample > last_sample), default=None)
        if next_key_frame is not None:
            last_sample = next_key_frame
        # Guard against malformed mappings before returning a half-open sample interval.
        if last_sample < first_sample:
            raise ValueError(
                f"Invalid decode sample interval for frame {start_frame}: first={first_sample}, last={last_sample}"
            )
        return first_sample, last_sample + 1

    def media_range(
        self,
        start_frame: int,
        frame_count: int,
        file_size: int,
        *,
        read_ahead_bytes: int = 0,
    ) -> tuple[int, int]:
        """Return one byte span containing the required keyframe-to-window samples."""
        if read_ahead_bytes < 0:
            raise ValueError(f"read_ahead_bytes must be nonnegative, got {read_ahead_bytes}")
        first_sample, last_sample_exclusive = self.decode_sample_interval(start_frame, frame_count)
        sample_range = range(first_sample, last_sample_exclusive)
        # Cover the required samples with one contiguous object-store range, including any gaps between them.
        range_start = min(self.sample_offsets[index] for index in sample_range)
        range_end = max(self.sample_offsets[index] + self.sample_sizes[index] for index in sample_range)
        if range_end > file_size:
            raise ValueError(f"Sample range ends at {range_end}, beyond file size {file_size}")
        # When moov follows the media bytes, do not let optional read-ahead cross into it.
        read_ahead_limit = self.moov_offset if self.moov_offset >= range_end else file_size
        range_end = min(range_end + read_ahead_bytes, read_ahead_limit)
        return range_start, range_end


# =============================================================================
# Frame index parsing
# =============================================================================


def _video_stbl(moov: bytes, trak: MP4Box) -> MP4Box:
    """Return the video's ``stbl`` (sample table), which groups timing, size, and byte-location metadata."""
    mdia = require_child(moov, trak, b"mdia")
    minf = require_child(moov, mdia, b"minf")
    return require_child(moov, minf, b"stbl")


def _parse_sample_description_count(moov: bytes, stbl: MP4Box) -> int:
    """Return the number of codec sample descriptions declared by ``stsd``."""
    stsd = require_child(moov, stbl, b"stsd")
    offset = full_box_payload(stsd)
    if offset + 4 > stsd.end:
        raise ValueError("Truncated stsd entry count")
    entry_count = struct.unpack_from(">I", moov, offset)[0]
    if entry_count == 0:
        raise ValueError("Video stsd contains no sample descriptions")
    return entry_count


def _parse_stts(moov: bytes, stbl: MP4Box) -> list[int]:
    """Expand ``stts`` (decoding time-to-sample) runs into one decode duration per sample."""
    stts = require_child(moov, stbl, b"stts")
    offset = full_box_payload(stts)
    if offset + 4 > stts.end:
        raise ValueError("Truncated stts entry count")
    entry_count = struct.unpack_from(">I", moov, offset)[0]
    offset += 4
    if offset + entry_count * 8 > stts.end:
        raise ValueError("Truncated stts entries")
    durations: list[int] = []
    for _ in range(entry_count):
        sample_count, sample_delta = struct.unpack_from(">II", moov, offset)
        offset += 8
        if sample_count == 0 or sample_delta == 0:
            raise ValueError(f"Invalid stts entry: sample_count={sample_count}, sample_delta={sample_delta}")
        durations.extend([sample_delta] * sample_count)
    if not durations:
        raise ValueError("Video stts contains no samples")
    return durations


def _parse_ctts(moov: bytes, stbl: MP4Box, sample_count: int) -> list[int]:
    """Expand ``ctts`` (composition time-to-sample) into offsets from decode time to presentation time."""
    ctts = find_child(moov, stbl, b"ctts")
    if ctts is None:
        return [0] * sample_count
    if ctts.end - ctts.payload_start < 8:
        raise ValueError("Truncated ctts header")
    version = moov[ctts.payload_start]
    offset = full_box_payload(ctts)
    entry_count = struct.unpack_from(">I", moov, offset)[0]
    offset += 4
    if offset + entry_count * 8 > ctts.end:
        raise ValueError("Truncated ctts entries")
    composition_offsets: list[int] = []
    value_format = ">Ii" if version == 1 else ">II"
    for _ in range(entry_count):
        count, composition_offset = struct.unpack_from(value_format, moov, offset)
        offset += 8
        composition_offsets.extend([composition_offset] * count)
    if len(composition_offsets) != sample_count:
        raise ValueError(
            f"ctts sample count {len(composition_offsets)} does not match stts sample count {sample_count}"
        )
    return composition_offsets


def _parse_sync_samples(moov: bytes, stbl: MP4Box, sample_count: int) -> set[int]:
    """Parse ``stss`` (sync sample table) into zero-based keyframe sample indices."""
    stss = find_child(moov, stbl, b"stss")
    if stss is None:
        return set(range(sample_count))
    offset = full_box_payload(stss)
    if offset + 4 > stss.end:
        raise ValueError("Truncated stss entry count")
    entry_count = struct.unpack_from(">I", moov, offset)[0]
    offset += 4
    if offset + entry_count * 4 > stss.end:
        raise ValueError("Truncated stss entries")
    sync_samples = {struct.unpack_from(">I", moov, offset + index * 4)[0] - 1 for index in range(entry_count)}
    if any(sample < 0 or sample >= sample_count for sample in sync_samples):
        raise ValueError("stss contains an out-of-range sample number")
    return sync_samples


def _parse_sample_sizes(moov: bytes, stbl: MP4Box, expected_sample_count: int) -> list[int]:
    """Parse ``stsz`` (sample size table) into one encoded byte size per sample."""
    stsz = require_child(moov, stbl, b"stsz")
    offset = full_box_payload(stsz)
    if offset + 8 > stsz.end:
        raise ValueError("Truncated stsz header")
    fixed_sample_size, sample_count = struct.unpack_from(">II", moov, offset)
    offset += 8
    if sample_count != expected_sample_count:
        raise ValueError(f"stsz sample count {sample_count} does not match stts sample count {expected_sample_count}")
    if fixed_sample_size != 0:
        return [fixed_sample_size] * sample_count
    if offset + sample_count * 4 > stsz.end:
        raise ValueError("Truncated stsz entries")
    return [struct.unpack_from(">I", moov, offset + index * 4)[0] for index in range(sample_count)]


def _parse_chunk_offsets(moov: bytes, stbl: MP4Box) -> list[int]:
    """Parse ``stco``/``co64`` into the original-file byte offset of each media chunk."""
    offsets_box = find_child(moov, stbl, b"co64")
    value_format = ">Q"
    value_size = 8
    if offsets_box is None:
        offsets_box = require_child(moov, stbl, b"stco")
        value_format = ">I"
        value_size = 4
    offset = full_box_payload(offsets_box)
    if offset + 4 > offsets_box.end:
        raise ValueError(f"Truncated {offsets_box.box_type.decode()} entry count")
    entry_count = struct.unpack_from(">I", moov, offset)[0]
    offset += 4
    if offset + entry_count * value_size > offsets_box.end:
        raise ValueError(f"Truncated {offsets_box.box_type.decode()} entries")
    return [struct.unpack_from(value_format, moov, offset + index * value_size)[0] for index in range(entry_count)]


def _parse_sample_layout(
    moov: bytes,
    stbl: MP4Box,
    sample_sizes: list[int],
    sample_description_count: int,
) -> tuple[list[int], list[int]]:
    """Expand ``stsc`` and chunk offsets into byte offsets and description indices per sample."""
    stsc = require_child(moov, stbl, b"stsc")
    offset = full_box_payload(stsc)
    if offset + 4 > stsc.end:
        raise ValueError("Truncated stsc entry count")
    entry_count = struct.unpack_from(">I", moov, offset)[0]
    offset += 4
    if entry_count == 0 or offset + entry_count * 12 > stsc.end:
        raise ValueError("Invalid or truncated stsc entries")
    entries: list[tuple[int, int, int]] = []
    for index in range(entry_count):
        first_chunk, samples_per_chunk, sample_description_index = struct.unpack_from(">III", moov, offset + index * 12)
        if first_chunk == 0 or samples_per_chunk == 0 or not 1 <= sample_description_index <= sample_description_count:
            raise ValueError(
                "Invalid stsc entry: "
                f"first_chunk={first_chunk}, samples_per_chunk={samples_per_chunk}, "
                f"sample_description_index={sample_description_index}, "
                f"sample_description_count={sample_description_count}"
            )
        entries.append((first_chunk, samples_per_chunk, sample_description_index))
    if entries[0][0] != 1 or any(left[0] >= right[0] for left, right in pairwise(entries)):
        raise ValueError("stsc first_chunk values must begin at 1 and increase strictly")

    chunk_offsets = _parse_chunk_offsets(moov, stbl)
    sample_offsets: list[int] = []
    sample_description_indices: list[int] = []
    sample_index = 0
    entry_index = 0
    for chunk_number, chunk_offset in enumerate(chunk_offsets, start=1):
        while entry_index + 1 < len(entries) and chunk_number >= entries[entry_index + 1][0]:
            entry_index += 1
        samples_per_chunk = entries[entry_index][1]
        sample_description_index = entries[entry_index][2]
        sample_offset = chunk_offset
        for _ in range(samples_per_chunk):
            if sample_index >= len(sample_sizes):
                raise ValueError("stsc describes more samples than stsz")
            sample_offsets.append(sample_offset)
            sample_description_indices.append(sample_description_index)
            sample_offset += sample_sizes[sample_index]
            sample_index += 1
    if sample_index != len(sample_sizes):
        raise ValueError(f"stsc maps {sample_index} samples, but stsz contains {len(sample_sizes)}")
    return sample_offsets, sample_description_indices


def _parse_edit_timeline_offset(moov: bytes, moov_box: MP4Box, trak: MP4Box) -> int:
    """Return the media-timescale offset that maps sample timestamps onto the edited timeline."""
    edts = find_child(moov, trak, b"edts")
    if edts is None:
        return 0
    elst = find_child(moov, edts, b"elst")
    if elst is None or elst.end - elst.payload_start < 8:
        return 0
    version = moov[elst.payload_start]
    if version not in {0, 1}:
        raise ValueError(f"Unsupported elst version {version}")
    offset = full_box_payload(elst)
    entry_count = struct.unpack_from(">I", moov, offset)[0]
    offset += 4
    entry_size = 20 if version == 1 else 12
    if offset + entry_count * entry_size > elst.end:
        raise ValueError("Truncated elst entries")

    mvhd = require_child(moov, moov_box, b"mvhd")
    mdia = require_child(moov, trak, b"mdia")
    mdhd = require_child(moov, mdia, b"mdhd")

    def parse_timescale(box: MP4Box) -> int:
        box_version = moov[box.payload_start]
        if box_version not in {0, 1}:
            raise ValueError(f"Unsupported {box.box_type.decode()} version {box_version}")
        timescale_offset = box.payload_start + (20 if box_version == 1 else 12)
        if timescale_offset + 4 > box.end:
            raise ValueError(f"Truncated timescale in {box.box_type!r}")
        timescale = struct.unpack_from(">I", moov, timescale_offset)[0]
        if timescale == 0:
            raise ValueError(f"Invalid zero timescale in {box.box_type!r}")
        return timescale

    movie_timescale = parse_timescale(mvhd)
    media_timescale = parse_timescale(mdhd)
    leading_empty_duration = 0
    media_edit_count = 0
    media_time = 0
    for _ in range(entry_count):
        if version == 1:
            segment_duration, entry_media_time, media_rate_integer, media_rate_fraction = struct.unpack_from(
                ">Qqhh", moov, offset
            )
        else:
            segment_duration, entry_media_time, media_rate_integer, media_rate_fraction = struct.unpack_from(
                ">Iihh", moov, offset
            )
        if (media_rate_integer, media_rate_fraction) != (1, 0):
            raise ValueError(f"Unsupported elst media rate {media_rate_integer}+{media_rate_fraction}/65536")
        if entry_media_time == -1:
            if media_edit_count > 0:
                raise ValueError("Empty elst entries after media edits are not supported")
            leading_empty_duration += segment_duration
        elif entry_media_time >= 0:
            media_edit_count += 1
            if media_edit_count > 1:
                raise ValueError("Multiple non-empty elst entries are not supported")
            media_time = entry_media_time
        else:
            raise ValueError(f"Invalid elst media time {entry_media_time}")
        offset += entry_size
    leading_empty_media_duration = (leading_empty_duration * media_timescale + movie_timescale // 2) // movie_timescale
    return leading_empty_media_duration - media_time


def build_frame_index_from_moov(moov: bytes, *, moov_offset: int) -> MP4FrameIndex:
    """Create exact TorchCodec frame mappings from one complete ``moov`` box."""
    if moov_offset < 0:
        raise ValueError(f"moov_offset must be nonnegative, got {moov_offset}")
    top_level_boxes = list(iter_boxes(moov, 0, len(moov)))
    if len(top_level_boxes) != 1 or top_level_boxes[0].box_type != b"moov":
        raise ValueError("Fetched bytes do not contain exactly one moov box")
    trak = find_video_track(moov, top_level_boxes[0])
    stbl = _video_stbl(moov, trak)
    durations = _parse_stts(moov, stbl)
    composition_offsets = _parse_ctts(moov, stbl, len(durations))
    sync_samples = _parse_sync_samples(moov, stbl, len(durations))
    sample_sizes = _parse_sample_sizes(moov, stbl, len(durations))
    sample_description_count = _parse_sample_description_count(moov, stbl)
    sample_offsets, sample_description_indices = _parse_sample_layout(
        moov,
        stbl,
        sample_sizes,
        sample_description_count,
    )
    edit_timeline_offset = _parse_edit_timeline_offset(moov, top_level_boxes[0], trak)

    decode_timestamp = 0
    frames_with_decode_index: list[tuple[dict[str, int], int]] = []
    for sample_index, (duration, composition_offset) in enumerate(zip(durations, composition_offsets, strict=True)):
        frames_with_decode_index.append(
            (
                {
                    "pts": decode_timestamp + composition_offset + edit_timeline_offset,
                    "duration": duration,
                    "key_frame": int(sample_index in sync_samples),
                },
                sample_index,
            )
        )
        decode_timestamp += duration
    frames_with_decode_index.sort(key=lambda item: item[0]["pts"])
    frames = [item[0] for item in frames_with_decode_index]
    presentation_to_decode_sample = tuple(item[1] for item in frames_with_decode_index)
    mappings = json.dumps({"frames": frames}, separators=(",", ":")).encode()
    return MP4FrameIndex(
        mappings=mappings,
        frame_count=len(frames),
        moov_offset=moov_offset,
        moov=moov,
        presentation_to_decode_sample=presentation_to_decode_sample,
        key_frame_samples=frozenset(sync_samples),
        sample_durations=tuple(durations),
        composition_offsets=tuple(composition_offsets),
        sample_offsets=tuple(sample_offsets),
        sample_sizes=tuple(sample_sizes),
        sample_description_indices=tuple(sample_description_indices),
    )

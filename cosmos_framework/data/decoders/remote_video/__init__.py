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

"""Public building blocks for selective remote MP4 decoding.

Two modes are available:
- **Remote-seek** fetches the required byte ranges and lets the decoder read
  them through a seekable remote file.
  - One inefficiency is that TorchCodec still read the original file prefix
    and initial encoded packet while ffmpeg probes the container.
- **Mini-MP4** avoids above extra read by constructing a "mini" in-memory MP4
  containing the required media and decodes that instead.

Both modes need the location of the MP4 ``moov`` metadata.
- `cosmos_framework.data.decoders.locate_moov.locate_mp4_moov` returns
  `[moov_offset, moov_size]`, which could require multiple read operations.
- You can store this information in the database to avoid these reads.

For remote-seek mode:

    from cosmos_framework.data.decoders.locate_moov import locate_mp4_moov

    video = create_remote_video_file(backend=backend, path=path, size=file_size)
    moov_offset, moov_size = locate_mp4_moov(video, video.size)
    with ThreadPoolExecutor(max_workers=2) as executor:
        moov = fetch_container_and_moov(
            video,
            moov_offset=moov_offset,
            moov_size=moov_size,
            executor=executor,
        )
    index = build_frame_index_from_moov(moov, moov_offset=moov_offset)
    fetch_media_for_frames(
        video,
        index,
        start_frame=start_frame,
        frame_count=frame_count,
        read_ahead_bytes=64 * 1024,
    )
    decoder = TorchCodecVideoReader(video, custom_frame_mappings=index.mappings)
    frames = decoder.get_frames_tchw_uint8(list(range(start_frame, start_frame + frame_count)))

For in-memory mini-mp4 mode:

    video = create_remote_video_file(backend=backend, path=path, size=file_size)
    moov_offset, moov_size = locate_mp4_moov(video, video.size)
    moov = fetch_moov(video, moov_offset=moov_offset, moov_size=moov_size)
    index = build_frame_index_from_moov(moov, moov_offset=moov_offset)
    media_start, media = fetch_media_for_frames(
        video,
        index,
        start_frame=start_frame,
        frame_count=frame_count,
    )
    mini = build_mini_mp4_from_media(
        index,
        start_frame=start_frame,
        frame_count=frame_count,
        media_range_start=media_start,
        media_bytes=media,
    )
    decoder = TorchCodecVideoReader(mini.data, custom_frame_mappings=mini.mappings)
    frames = decoder.get_frames_tchw_uint8(list(mini.requested_indices))
"""

from __future__ import annotations

from collections.abc import Callable

from cosmos_framework.data.decoders.remote_video.frame_index import (
    MP4FrameIndex,
    build_frame_index_from_moov,
)
from cosmos_framework.data.decoders.remote_video.mini_mp4 import MiniMP4, build_mini_mp4_from_media
from cosmos_framework.data.decoders.remote_video.reader import (
    ByteRangeBackend,
    IOStats,
    RangeRequest,
    RemoteVideoFile,
    fetch_container_and_moov,
    fetch_moov,
)

__all__ = [
    "ByteRangeBackend",
    "IOStats",
    "MP4FrameIndex",
    "MiniMP4",
    "RangeRequest",
    "RemoteVideoFile",
    "build_frame_index_from_moov",
    "build_mini_mp4_from_media",
    "create_remote_video_file",
    "fetch_container_and_moov",
    "fetch_media_for_frames",
    "fetch_moov",
]


def create_remote_video_file(
    *,
    backend: ByteRangeBackend,
    path: str,
    size: int,
    request_callback: Callable[[RangeRequest], None] | None = None,
) -> RemoteVideoFile:
    """Create a seekable remote video file backed by an object-store object."""
    return RemoteVideoFile(backend=backend, path=path, size=size, request_callback=request_callback)


def fetch_media_for_frames(
    video: RemoteVideoFile,
    index: MP4FrameIndex,
    *,
    start_frame: int,
    frame_count: int,
    read_ahead_bytes: int = 0,
) -> tuple[int, bytes]:
    """Fetch and retain the media required for a frame window, then reset the file position."""
    media_start, media_end = index.media_range(
        start_frame,
        frame_count,
        video.size,
        read_ahead_bytes=read_ahead_bytes,
    )
    media = video.fetch_range(media_start, media_end, purpose="media_fetch")
    video.seek(0)
    return media_start, media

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

"""AAC muxing of a decoded waveform into the written ``vision.mp4``: ``packages/cosmos3/cosmos3/sound.py:mux_audio_into_video``
(T ``f29a23915ed``) moved verbatim. The video packets are copied, the audio is encoded with FFmpeg's native ``aac`` at 256 kbps
(1024-sample frames); the file is replaced through an atomic rename of a ``.muxing`` sibling. Determinism and the lossy nature of
the track: ``rf030_docs/sound_harness_notes.md`` §2."""

from pathlib import Path

import torch


def mux_audio_into_video(
    video_path: Path,
    audio_waveform: torch.Tensor,
    sample_rate: int,
) -> None:
    """Mux a decoded audio waveform into an existing MP4's audio track.

    The video stream is copied without re-encoding; the audio is encoded as AAC.
    The input file is replaced in place via an atomic rename.

    Args:
        video_path: Path to an existing .mp4 (replaced in place).
        audio_waveform: Decoded audio tensor of shape (C, N) or (N,).
        sample_rate: Audio sample rate in Hz.
    """
    import av
    import numpy as np

    if audio_waveform.ndim == 1:
        audio_waveform = audio_waveform.unsqueeze(0)
    audio_np = audio_waveform.clamp(-1, 1).to(dtype=torch.float32).cpu().numpy()
    channels, total_samples = audio_np.shape

    if channels == 1:
        layout = "mono"
    elif channels == 2:
        layout = "stereo"
    else:
        raise ValueError(f"Unsupported channel count {channels} for AAC muxing")

    tmp_path = video_path.with_suffix(video_path.suffix + ".muxing")
    with av.open(str(video_path), mode="r") as in_container:
        in_video_stream = in_container.streams.video[0]
        with av.open(str(tmp_path), mode="w", format="mp4") as out_container:
            out_video_stream = out_container.add_stream_from_template(in_video_stream)
            out_audio_stream = out_container.add_stream("aac", rate=sample_rate)
            out_audio_stream.layout = layout
            out_audio_stream.bit_rate = 256_000

            for packet in in_container.demux(in_video_stream):
                if packet.dts is None:
                    continue
                packet.stream = out_video_stream
                out_container.mux(packet)

            frame_size = out_audio_stream.frame_size or 1024
            pts = 0
            for start in range(0, total_samples, frame_size):
                end = min(start + frame_size, total_samples)
                chunk = np.ascontiguousarray(audio_np[:, start:end])
                frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout=layout)
                frame.sample_rate = sample_rate
                frame.pts = pts
                pts += end - start
                for packet in out_audio_stream.encode(frame):
                    out_container.mux(packet)
            for packet in out_audio_stream.encode():
                out_container.mux(packet)

    tmp_path.replace(video_path)

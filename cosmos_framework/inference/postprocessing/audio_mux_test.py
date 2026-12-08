# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The AAC mux of a decoded waveform into a written ``vision.mp4``: one audio track, the video packets untouched, deterministic bytes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from cosmos_framework.inference.postprocessing.audio_mux import mux_audio_into_video
from cosmos_framework.inference.postprocessing.media import save_img_or_video

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SAMPLE_RATE, FPS, FRAMES = 48000, 16, 9


def _video(path: Path) -> Path:
    torch.manual_seed(3)
    sample = (torch.rand(3, FRAMES, 32, 48) * 255).to(torch.uint8)  # [C,T,H,W]
    save_img_or_video(sample, str(path.with_suffix("")), fps=FPS, quality=10)
    return path


def _waveform(seconds: float = FRAMES / FPS) -> torch.Tensor:
    t = torch.arange(int(seconds * SAMPLE_RATE), dtype=torch.float32) / SAMPLE_RATE
    return torch.stack([0.3 * torch.sin(2 * torch.pi * 440 * t), 0.3 * torch.sin(2 * torch.pi * 660 * t)])  # [2,N]


def _streams(path: Path) -> dict[str, object]:
    av = pytest.importorskip("av")
    with av.open(str(path)) as container:
        audio = container.streams.audio
        video_packets = [
            packet.size for packet in container.demux(container.streams.video[0]) if packet.dts is not None
        ]
        info = {
            "audio_streams": len(audio),
            "video_streams": len(container.streams.video),
            "video_packet_sizes": video_packets,
        }
        if audio:
            info.update(codec=audio[0].codec_context.name, rate=audio[0].rate, channels=audio[0].channels)
    return info


def test_mux_adds_one_aac_track_and_copies_the_video_packets(tmp_path: Path) -> None:
    pytest.importorskip("av")
    path = _video(tmp_path / "vision.mp4")
    before = _streams(path)
    assert before["audio_streams"] == 0 and before["video_streams"] == 1

    mux_audio_into_video(path, _waveform(), SAMPLE_RATE)

    after = _streams(path)
    assert after["audio_streams"] == 1 and after["video_streams"] == 1
    assert (after["codec"], after["rate"], after["channels"]) == ("aac", SAMPLE_RATE, 2)
    assert after["video_packet_sizes"] == before["video_packet_sizes"]  # copied, not re-encoded
    assert not path.with_suffix(".mp4.muxing").exists()


def test_mux_is_deterministic_and_supports_mono(tmp_path: Path) -> None:
    pytest.importorskip("av")
    first, second = _video(tmp_path / "a.mp4"), _video(tmp_path / "b.mp4")
    assert first.read_bytes() == second.read_bytes()
    mux_audio_into_video(first, _waveform(), SAMPLE_RATE)
    mux_audio_into_video(second, _waveform(), SAMPLE_RATE)
    assert hashlib.sha256(first.read_bytes()).hexdigest() == hashlib.sha256(second.read_bytes()).hexdigest()
    mono = _video(tmp_path / "mono.mp4")
    mux_audio_into_video(mono, _waveform()[0], SAMPLE_RATE)  # [N] -> mono
    assert _streams(mono)["channels"] == 1
    with pytest.raises(ValueError, match="Unsupported channel count 3"):
        mux_audio_into_video(_video(tmp_path / "three.mp4"), torch.zeros(3, 1024), SAMPLE_RATE)


def test_mux_clamps_the_waveform_to_the_unit_range(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    path = _video(tmp_path / "loud.mp4")
    mux_audio_into_video(path, torch.full((2, 4096), 7.0), SAMPLE_RATE)
    with av.open(str(path)) as container:
        frames = [frame.to_ndarray() for frame in container.decode(audio=0)]
    decoded = np.concatenate(frames, axis=-1)
    # The track is lossy (AAC rings past full scale by a few percent); an unclamped 7.0 would come back near 7.
    assert 0.9 < np.abs(decoded).max() < 1.2

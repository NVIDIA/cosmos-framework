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

"""Tests for ActivityNet online-subset clip creation helpers."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _import_or_skip(module_name: str) -> Any:
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        pytest.skip(f"Optional dependency unavailable while importing {module_name}: {exc.name}")


def test_write_clip_uses_probe_and_selected_frames(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    module = _import_or_skip(
        "cosmos_framework.tools.tokenizer.visual.data.create_activitynet_online_subset"
    )
    calls: dict[str, object] = {}
    probe_calls: list[object] = []

    def fake_probe_video(source: object, **_: object) -> SimpleNamespace:
        probe_calls.append(source)
        return SimpleNamespace(num_frames=12, average_fps=30.0, height=10, width=20)

    def fake_decode_frames_nhwc_uint8(
        source: object,
        indices: list[int],
        **_: object,
    ) -> tuple[np.ndarray, SimpleNamespace]:
        calls["decode"] = (source, indices)
        frames = np.arange(len(indices) * 10 * 20 * 3, dtype=np.uint8).reshape(len(indices), 10, 20, 3)  # [T,H,W,C]
        return frames, fake_probe_video(source)

    class FakeVideoEncoder:
        def __init__(self, frames: torch.Tensor, *, frame_rate: float) -> None:
            calls["encoder"] = (tuple(frames.shape), frames.dtype, frame_rate)

        def to_file(self, output_path: str) -> None:
            calls["write"] = output_path

    monkeypatch.setattr(module, "probe_video", fake_probe_video)
    monkeypatch.setattr(module, "decode_frames_nhwc_uint8", fake_decode_frames_nhwc_uint8)
    monkeypatch.setattr(module, "VideoEncoder", FakeVideoEncoder)

    output_path = tmp_path / "clips" / "clip.mp4"
    metadata = module._write_clip(
        source_path="/data/source.mp4",
        output_path=str(output_path),
        start_frame=3,
        num_frames=4,
        short_side=8,
        size_factor=4,
        output_fps=16,
    )

    assert probe_calls == ["/data/source.mp4", "/data/source.mp4"]
    assert calls["decode"] == ("/data/source.mp4", [3, 4, 5, 6])
    assert calls["encoder"] == ((4, 3, 8, 16), torch.uint8, 16.0)
    assert calls["write"] == str(output_path)
    assert metadata == {
        "frames": 4,
        "height": 8,
        "width": 16,
        "source_total_frames": 12,
    }


def test_write_clip_rejects_short_source(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    module = _import_or_skip(
        "cosmos_framework.tools.tokenizer.visual.data.create_activitynet_online_subset"
    )
    monkeypatch.setattr(
        module,
        "probe_video",
        lambda *_args, **_kwargs: SimpleNamespace(num_frames=6, average_fps=30.0, height=10, width=20),
    )

    with pytest.raises(ValueError, match="fewer than required"):
        module._write_clip(
            source_path="/data/source.mp4",
            output_path=str(tmp_path / "clips" / "clip.mp4"),
            start_frame=3,
            num_frames=4,
            short_side=8,
            size_factor=4,
            output_fps=16,
        )

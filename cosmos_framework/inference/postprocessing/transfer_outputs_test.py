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

"""The Transfer output helpers (RF-032-4 T3) against ``inference.py:516-522`` (debug unbatch), ``:4683-4694`` (dump entries),
``:4730-4745`` (control files) and ``transfer.py:2314-2321`` (panels) at T f29a23915ed."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.inference.postprocessing import transfer_outputs
from cosmos_framework.inference.preprocessing.control_media import uint8_to_normalized_float
from cosmos_framework.inference.preprocessing.omni_requests import TransferHintKey

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _controls(frames: int) -> dict[TransferHintKey, torch.Tensor]:
    return {
        TransferHintKey.EDGE: torch.full((1, 3, frames, 8, 8), -0.5, dtype=torch.bfloat16),
        TransferHintKey.SEG: torch.full((1, 3, frames, 8, 8), 0.5, dtype=torch.bfloat16),
    }


def test_the_debug_payload_unbatches_the_clip_and_every_control_in_hint_order() -> None:
    output = torch.zeros(1, 3, 4, 8, 24)
    payload = transfer_outputs.transfer_output_payload(output, _controls(4))
    # TransferHintKey is a StrEnum: the original's f"control_{hint_key}" spells control_edge
    assert list(payload) == ["vision", "control_edge", "control_seg"]
    assert tuple(payload["vision"].shape) == (3, 4, 8, 24) and payload["vision"].dtype == torch.float32
    assert tuple(payload["control_edge"].shape) == (3, 4, 8, 8) and payload["control_edge"].dtype == torch.bfloat16
    with pytest.raises(ValueError, match=r"'vision' must have shape \[1,C,T,H,W\]"):
        transfer_outputs.transfer_output_payload(torch.zeros(2, 3, 4, 8, 8), {})
    with pytest.raises(ValueError, match="'control_seg'"):
        transfer_outputs.transfer_output_payload(output, {TransferHintKey.SEG: torch.zeros(3, 4, 8, 8)})


def test_control_files_follow_the_output_frame_count_for_quality_and_the_hint_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[dict[str, Any]] = []

    def record(
        sample: torch.Tensor, save_fp_wo_ext: str, fps: float = 24, quality: int | None = None, **kwargs: Any
    ) -> None:
        written.append(
            {
                "path": save_fp_wo_ext,
                "fps": fps,
                "quality": quality,
                "min": float(sample.min()),
                "max": float(sample.max()),
            }
        )

    monkeypatch.setattr(transfer_outputs, "save_img_or_video", record)
    sample = SimpleNamespace(image_save_quality=95, video_save_quality=5, vision_extension=".mp4")
    files = transfer_outputs.save_control_videos(
        _controls(4), output_dir=tmp_path, fps=12.0, sample=sample, vision_frames=4
    )
    assert files == [tmp_path / "control_edge.mp4", tmp_path / "control_seg.mp4"]
    assert [w["path"] for w in written] == [str(tmp_path / "control_edge"), str(tmp_path / "control_seg")]
    # the simple qscale path: video quality for a multi-frame output, the display mapping (1 + x) / 2
    assert all(w["quality"] == 5 and w["fps"] == 12.0 for w in written)
    assert (written[0]["min"], written[0]["max"]) == (0.25, 0.25) and (written[1]["min"], written[1]["max"]) == (
        0.75,
        0.75,
    )
    written.clear()
    # a one-frame OUTPUT picks the image quality even for a longer control (inference.py:4730-4734 keys on vision_cthw.shape[1])
    transfer_outputs.save_control_videos(
        _controls(4),
        output_dir=tmp_path,
        fps=12.0,
        sample=SimpleNamespace(**{**vars(sample), "vision_extension": ".jpg"}),
        vision_frames=1,
    )
    assert all(w["quality"] == 95 for w in written)


def test_a_control_video_is_written_through_the_route_writer(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    sample = SimpleNamespace(image_save_quality=95, video_save_quality=5, vision_extension=".mp4")
    (path,) = transfer_outputs.save_control_videos(
        {TransferHintKey.DEPTH: torch.zeros(1, 3, 5, 16, 16, dtype=torch.bfloat16)},
        output_dir=tmp_path,
        fps=12.0,
        sample=sample,
        vision_frames=5,
    )
    assert path == tmp_path / "control_depth.mp4" and path.is_file()
    with av.open(str(path)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    assert len(frames) == 5 and all(abs(float(frame.mean()) - 127.5) <= 1.5 for frame in frames)


def test_panels_go_in_front_of_the_output_input_first_then_controls_in_hint_order() -> None:
    output = torch.full((1, 3, 4, 8, 8), 0.125)
    controls = _controls(4)
    input_frames = torch.full((3, 6, 8, 8), 255, dtype=torch.uint8)  # padded beyond total_frames
    plain = transfer_outputs.with_panels(
        output, controls, input_frames, show_control_condition=False, show_input=False, total_frames=4
    )
    assert torch.equal(plain, output)
    controls_only = transfer_outputs.with_panels(
        output, controls, None, show_control_condition=True, show_input=True, total_frames=4
    )
    assert tuple(controls_only.shape) == (1, 3, 4, 8, 24)  # no input clip: show_input is a no-op (transfer.py:2319)
    assert torch.all(controls_only[..., :8] == -0.5) and torch.all(controls_only[..., 8:16] == 0.5)
    assert torch.all(controls_only[..., 16:] == 0.125)
    both = transfer_outputs.with_panels(
        output, controls, input_frames, show_control_condition=True, show_input=True, total_frames=4
    )
    assert tuple(both.shape) == (1, 3, 4, 8, 32)
    expected_input = uint8_to_normalized_float(input_frames[:, :4], dtype=torch.float32).unsqueeze(0)
    assert torch.equal(both[..., :8], expected_input) and both.dtype == torch.float32
    assert torch.equal(both[..., 8:], controls_only)


def test_restore_transfer_output_size_resizes_each_panel_separately() -> None:
    video = torch.rand(3, 10, 8, 24)  # three 8x8 panels, 10 frames (two interpolation batches of 8 + 2)
    assert transfer_outputs.restore_transfer_output_size(video, original_hw=(8, 8), model_hw=(8, 8)) is video
    restored = transfer_outputs.restore_transfer_output_size(video, original_hw=(12, 20), model_hw=(8, 8))
    assert tuple(restored.shape) == (3, 10, 12, 60)
    for panel in range(3):
        expected = (
            F.interpolate(
                video[:, :, :, panel * 8 : (panel + 1) * 8].permute(1, 0, 2, 3),
                size=(12, 20),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            .clamp(0, 1)
            .permute(1, 0, 2, 3)
        )
        assert torch.equal(restored[:, :, :, panel * 20 : (panel + 1) * 20], expected)
    with pytest.raises(ValueError, match=r"floating-point \[C,T,H,W\]"):
        transfer_outputs.restore_transfer_output_size(
            torch.zeros(3, 2, 8, 8, dtype=torch.uint8), original_hw=(8, 8), model_hw=(8, 8)
        )
    with pytest.raises(ValueError, match="complete panels at the model resolution"):
        transfer_outputs.restore_transfer_output_size(video, original_hw=(12, 20), model_hw=(8, 10))
    with pytest.raises(ValueError, match="dimensions must be positive"):
        transfer_outputs.restore_transfer_output_size(video, original_hw=(0, 20), model_hw=(8, 8))


def test_save_transfer_rgb_writes_the_native_clip_and_the_restored_one_with_the_geometry_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: list[tuple[Path, tuple[int, ...]]] = []

    def record(vision_cthw: torch.Tensor, vision_file: Path, *, fps: int, sample_args: Any) -> list[Path]:
        saved.append((vision_file, tuple(vision_cthw.shape)))
        vision_file.write_bytes(b"v")
        return [vision_file]

    monkeypatch.setattr(transfer_outputs, "_save_vision", record)
    video = torch.rand(
        3, 5, 8, 16
    )  # model 8x16 (one panel of 16? no: two 8x8 panels), source 11x11 -> odd encoder padding
    model = SimpleNamespace(
        output_dir=tmp_path, transfer_output_size="model", transfer_resize_mode="center_crop", vision_extension=".mp4"
    )
    content: dict[str, Any] = {}
    files = transfer_outputs.save_transfer_rgb(
        video, original_hw=(11, 11), model_hw=(8, 8), fps=12.0, sample=model, content=content
    )
    # centre crop at model size: the plain vision file, no receipt keys (inference.py:590-616 skipped)
    assert files == [tmp_path / "vision.mp4"] and content == {} and saved == [(tmp_path / "vision.mp4", (3, 5, 8, 16))]
    saved.clear()
    original = SimpleNamespace(
        output_dir=tmp_path,
        transfer_output_size="original",
        transfer_resize_mode="direct_resize",
        vision_extension=".mp4",
    )
    content = {}
    files = transfer_outputs.save_transfer_rgb(
        video, original_hw=(11, 11), model_hw=(8, 8), fps=12.0, sample=original, content=content
    )
    assert files == [tmp_path / "vision_model.mp4", tmp_path / "vision.mp4"]
    assert saved == [(tmp_path / "vision_model.mp4", (3, 5, 8, 16)), (tmp_path / "vision.mp4", (3, 5, 11, 22))]
    assert content["native_vision_file"] == str(tmp_path / "vision_model.mp4")
    assert content["transfer_geometry"] == {
        "resize_mode": "direct_resize",
        "source_hw": [11, 11],
        "model_hw": [8, 8],
        "scale_xy": [8 / 11, 8 / 11],
        "aspect_distortion": 0.0,
        "output_size": "original",
        "resized_hw": [11, 22],
        "output_hw": [12, 22],  # the MP4 writer pads the odd height by one row
        "encoder_padding_hw": [1, 0],
    }
    # direct_resize at model size: no restore, the receipt still records the geometry; a still image keeps its exact size
    saved.clear()
    still = SimpleNamespace(
        output_dir=tmp_path, transfer_output_size="model", transfer_resize_mode="direct_resize", vision_extension=".jpg"
    )
    content = {}
    transfer_outputs.save_transfer_rgb(
        video[:, :1], original_hw=(11, 11), model_hw=(8, 8), fps=12.0, sample=still, content=content
    )
    assert "native_vision_file" not in content and content["transfer_geometry"]["output_hw"] == [8, 16]
    assert content["transfer_geometry"]["encoder_padding_hw"] == [0, 0] and saved == [
        (tmp_path / "vision.jpg", (3, 1, 8, 16))
    ]

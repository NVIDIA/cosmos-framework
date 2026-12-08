# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU pins of the joint camera + LiDAR decode/save module (RF-032-4 T4d J2/J3) and the moved preview helpers: the joint decode plan,
the sweep IDs, the legacy file set of B's LiDAR oracle, the manifest keys and order, the surround board layout, with the renderers stubbed
as module attributes of their shipping home."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.inference.postprocessing import ar_multiview_joint_outputs as mod
from cosmos_framework.inference.postprocessing import ar_multiview_outputs as cam
from cosmos_framework.inference.postprocessing import lidar_preview as pv

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

C, V, TCF, H, W, CL, TL, HL, WL = 4, 2, 4, 2, 2, 3, 2, 4, 8


def _fake_decode(latent: torch.Tensor) -> torch.Tensor:  # camera: [B,C,T,h,w] -> [B,3,T*TCF,h,w] in [-1,1]
    return latent[:, :1].repeat_interleave(TCF, dim=2).expand(-1, 3, -1, -1, -1).clamp(-1, 1)


def _fake_decode_lidar(latent: torch.Tensor) -> torch.Tensor:  # [B,C,T,h,w] -> [B,3,T,2h,2w]
    return latent[:, :3].repeat_interleave(2, dim=3).repeat_interleave(2, dim=4) * 10.0


def _camera_major_latent(frames: int) -> torch.Tensor:  # view v, frame t -> (t + 10 v) / 100
    values = torch.tensor([(t + 10 * v) / 100 for v in range(V) for t in range(frames)]).reshape(1, 1, V * frames, 1, 1)
    return values.expand(1, C, V * frames, H, W).clone()


def test_joint_decode_assembles_cameras_camera_major_and_decodes_lidar_once() -> None:
    frames = 3
    video, lidar, local = mod._decode_joint_outputs(
        _fake_decode, _fake_decode_lidar, _camera_major_latent(frames), torch.ones(1, CL, TL, HL, WL),
        sample_n_views=V, output_camera_frames=frames * TCF,
    )  # fmt: skip
    assert video is not None and lidar is not None and local == {}
    assert video.shape == (1, 3, V * frames * TCF, H, W) and lidar.shape == (1, 3, TL, 2 * HL, 2 * WL)
    torch.testing.assert_close(
        video[0, 0, frames * TCF, 0, 0], torch.tensor(0.10)
    )  # view 1, frame 0 (untrimmed decode, [-1,1])
    torch.testing.assert_close(lidar[0, 0, 0, 0, 0], torch.tensor(10.0))
    with pytest.raises(ValueError, match="Joint camera latents must have shape"):
        mod._decode_joint_outputs(
            _fake_decode,
            _fake_decode_lidar,
            torch.ones(C, V, H, W),
            torch.ones(1, CL, TL, HL, WL),
            sample_n_views=V,
            output_camera_frames=4,
        )


def test_sweep_ids_follow_the_camera_clock() -> None:
    assert mod.joint_lidar_sweep_ids(4, camera_fps=30.0, lidar_fps=10.0).tolist() == [0, 3, 6, 9]
    assert mod.joint_lidar_sweep_ids(16, camera_fps=30.0, lidar_fps=10.0).tolist()[-1] == 45
    with pytest.raises(ValueError, match="num_sweeps must be positive"):
        mod.joint_lidar_sweep_ids(0, camera_fps=30.0, lidar_fps=10.0)


class _Sample:
    def __init__(self, output_dir: Path, cameras: list[str]) -> None:
        self.output_dir = output_dir
        self.multiview = SimpleNamespace(
            views=[SimpleNamespace(camera_key=c) for c in cameras], camera_keys=cameras, output_fps=None
        )
        self.fps = 30
        self.vision_extension = ".mp4"
        self.video_save_quality = 5
        self.save_latents = False

    def model_dump_json(self, indent: int = 2) -> str:
        return json.dumps({"name": "joint"}, indent=indent)

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        return {"name": "joint"}


@pytest.fixture
def stubbed_renderers(monkeypatch):
    """Deterministic stand-ins for the three renderers (module attributes of the shipping home)."""

    def render_range(clip: torch.Tensor, **kwargs) -> np.ndarray:  # [1,3,T,H,W] -> uint8 [T,3,H,W]
        return np.zeros((clip.shape[2], 3, clip.shape[3], clip.shape[4]), dtype=np.uint8)

    def render_bev(clip: torch.Tensor, *, aspect_ratio: float | None = None, **kwargs) -> np.ndarray:
        size = 16
        width = size if aspect_ratio is None else int(round(size * aspect_ratio))
        return np.full((clip.shape[2], 3, size, width), 255, dtype=np.uint8)

    monkeypatch.setattr(mod, "render_lidar_angled_bev_video", render_bev)
    monkeypatch.setattr(mod, "render_lidar_range_video", render_range)
    monkeypatch.setattr(mod, "render_lidar_intensity_video", render_range)
    yield


def test_run_saves_the_legacy_file_set_and_manifest_of_the_lidar_oracle(
    monkeypatch, tmp_path: Path, stubbed_renderers
) -> None:
    saved_videos: list[tuple[str, float, tuple[int, ...]]] = []
    saved_cams: list[str] = []
    range_saves: list[tuple[str, tuple[int, ...]]] = []

    def fake_save_img_or_video(video, path_wo_ext, fps, quality=None, **kw):
        saved_videos.append((Path(path_wo_ext).name, fps, tuple(video.shape)))
        Path(path_wo_ext + ".mp4").write_bytes(b"")

    def fake_save_range_view(output_video, output_file, *, range_projection, frame_ids=None):
        range_saves.append((output_file.name, tuple(frame_ids.tolist())))
        output_file.write_bytes(b"")
        return output_file

    def fake_save_vision(view, f, *, fps, sample_args, encoder_threads=None):
        saved_cams.append(f.name)
        f.write_bytes(b"")
        return [f]

    monkeypatch.setattr(mod, "save_img_or_video", fake_save_img_or_video)
    monkeypatch.setattr(mod, "save_lidar_range_view", fake_save_range_view)
    monkeypatch.setattr(cam, "_save_vision", fake_save_vision)
    cameras = [
        "camera_cross_left_120fov",
        "camera_front_wide_120fov",
        "camera_front_tele_30fov",
        "camera_rear_right_70fov",
    ]
    sample = _Sample(tmp_path, cameras)
    request = SimpleNamespace(sample=sample, total_frames=3 * TCF)
    projection = SimpleNamespace(to_dict=lambda: {"sensor": "pandar128", "model_width": 1808})
    chunks = [{"frame_range": [0, 11], "source_frame_range": [0, 299], "prompt": ["a"] * 4, "seed": 0}]
    schedule = SimpleNamespace(sink_tokens=4, context_before=0, context_after=0, fixed_text_extent=520)
    latent = torch.cat([_camera_major_latent(3), _camera_major_latent(3)], dim=2)  # 4 views x 3 frames
    lidar_latent = torch.ones(1, CL, TL, HL, WL)
    control = torch.zeros(3, TL, 2 * HL, 2 * WL)

    assert mod.run(
        request, vision_latent=latent, lidar_latent=lidar_latent, lidar_control=control, decode=_fake_decode, decode_lidar=_fake_decode_lidar,
        range_projection=projection, lidar_fps=10.0, writer=False, caption_chunks=chunks,
    ) == []  # fmt: skip
    assert not saved_videos and not saved_cams  # non-writers decode only
    content: dict[str, Any] = {}
    files = mod.run(
        request, vision_latent=latent, lidar_latent=lidar_latent, lidar_control=control, decode=_fake_decode, decode_lidar=_fake_decode_lidar,
        range_projection=projection, lidar_fps=10.0, writer=True, caption_chunks=chunks, rolling_prompt_schedule=schedule, content=content,
    )  # fmt: skip
    names = sorted(p.name for p in files)
    assert names == sorted(
        [f"vision_view{i:02d}_{c}.mp4" for i, c in enumerate(cameras)]
        + [
            "sample_args.json",
            "caption_chunks.json",
            "rolling_prompt.json",
            "lidar.safetensors",
            "lidar_range.mp4",
            "lidar_intensity.mp4",
            "lidar_bev.mp4",
            "control_lidar.mp4",
            "lidar_stack.mp4",
            "cam_lidar_stack.mp4",
            "lidar.pt",
        ]
    )  # fmt: skip  -- exactly B's sim_auto_lidar_49f_480_P1c file set
    assert range_saves == [("lidar.safetensors", (0, 3))]  # sweep ids on the camera clock for TL=2 sweeps
    assert [name for name, _, _ in saved_videos] == [
        "lidar_range",
        "lidar_intensity",
        "lidar_bev",
        "control_lidar",
        "lidar_stack",
        "cam_lidar_stack",
    ]
    assert all(fps == 10.0 for name, fps, _ in saved_videos if name != "cam_lidar_stack") and saved_videos[-1][1] == 30
    assert torch.load(tmp_path / "lidar.pt").shape == (
        1,
        3,
        TL,
        2 * HL,
        2 * WL,
    )  # the decoded LiDAR clip, as legacy's result["lidar"]
    assert list(content) == [
        "multiview_cameras",
        "vision_files_by_camera",
        "caption_chunks",
        "lidar_file",
        "lidar_range_projection",
        "rolling_prompt",
    ]
    assert content["lidar_file"].endswith("lidar.safetensors") and content["lidar_range_projection"] == {
        "sensor": "pandar128",
        "model_width": 1808,
    }


def test_run_writes_both_sampler_targets_of_a_save_latents_sample(
    monkeypatch, tmp_path: Path, stubbed_renderers
) -> None:
    """inference_simulation.py:681-684, :743-750: one ``{"vision_latent", "lidar_latent"}`` entry holding the joint sampler's
    targets on the host, written by the writing rank only, after ``lidar.pt``."""

    def fake_save_img_or_video(video, path_wo_ext, fps, quality=None, **kw):
        Path(path_wo_ext + ".mp4").write_bytes(b"")

    def fake_save_range_view(output_video, output_file, *, range_projection, frame_ids=None):
        return output_file

    monkeypatch.setattr(mod, "save_img_or_video", fake_save_img_or_video)
    monkeypatch.setattr(mod, "save_lidar_range_view", fake_save_range_view)
    monkeypatch.setattr(cam, "_save_vision", lambda view, f, *, fps, sample_args, encoder_threads=None: [f])
    cameras = ["camera_cross_left_120fov", "camera_front_wide_120fov"]
    sample = _Sample(tmp_path, cameras)
    sample.save_latents = True
    request = SimpleNamespace(sample=sample, total_frames=3 * TCF)
    projection = SimpleNamespace(to_dict=lambda: {"sensor": "pandar128"})
    chunks = [{"frame_range": [0, 11], "source_frame_range": [0, 299], "prompt": ["a"] * 2, "seed": 0}]
    latent = _camera_major_latent(3).requires_grad_()
    lidar_latent = torch.arange(CL * TL * HL * WL, dtype=torch.float32).reshape(1, CL, TL, HL, WL).requires_grad_()
    control = torch.zeros(3, TL, 2 * HL, 2 * WL)
    common = dict(
        vision_latent=latent, lidar_latent=lidar_latent, lidar_control=control, decode=_fake_decode,
        decode_lidar=_fake_decode_lidar, range_projection=projection, lidar_fps=10.0, caption_chunks=chunks,
    )  # fmt: skip

    with torch.no_grad():
        assert mod.run(request, writer=False, **common) == []
        assert not (tmp_path / "latents.pt").exists()  # non-writers decode only
        files = mod.run(request, writer=True, **common)
    assert [p.name for p in files][-2:] == ["lidar.pt", "latents.pt"]
    latents = torch.load(tmp_path / "latents.pt")
    assert isinstance(latents, list) and len(latents) == 1 and list(latents[0]) == ["vision_latent", "lidar_latent"]
    saved_vision, saved_lidar = latents[0]["vision_latent"], latents[0]["lidar_latent"]
    assert torch.equal(saved_vision, latent.detach()) and torch.equal(saved_lidar, lidar_latent.detach())
    assert not saved_vision.requires_grad and not saved_lidar.requires_grad


def test_lidar_preview_helpers_keep_the_original_geometry() -> None:
    panel = torch.rand(3, 4, 8, 32)
    assert pv._resize_lidar_panel(panel, height=4, width=16).shape == (3, 4, 4, 16)
    assert pv._match_lidar_panel_width(panel, 40).shape == (3, 4, 8, 40) and pv._match_lidar_panel_width(
        panel, 20
    ).shape == (3, 4, 8, 20)
    stacked = pv._stack_lidar_preview_panels([panel, panel], torch.rand(3, 4, 16, 16))
    assert (
        stacked.shape[0] == 3 and stacked.shape[1] == 4 and stacked.shape[2] == 16
    )  # left column at BEV height, BEV right
    assert pv._camera_clip_to_unit(torch.full((1, 3, 2, 2, 2), 200.0)).max() <= 1.0  # uint8-range clip -> /255
    torch.testing.assert_close(
        pv._camera_clip_to_unit(torch.full((3, 2, 2, 2), -1.0)).max(), torch.tensor(0.0)
    )  # [-1,1] -> (1+v)/2
    assert (
        pv._stretch_temporal(torch.rand(3, 2, 2, 2), 5).shape == (3, 5, 2, 2)
        and pv._even_dim(7) == 6
        and pv._even_dim(1) == 2
    )
    # the MADS board: 7 known cameras take their vehicle cells, front_tele is skipped in the surround, LiDAR spans the 2x2 centre
    rows, cols, span, cells = pv._surround_layout(
        ["camera_cross_left_120fov", "camera_front_wide_120fov", "camera_rear_right_70fov", "unknown_cam"]
    )
    assert (
        (rows, cols, span) == (4, 4, (1, 1, 2, 2))
        and cells["camera_cross_left_120fov"] == (1, 0)
        and cells["unknown_cam"] == (0, 0)
    )
    assert pv._iter_ring_cells(3, 3) == [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    assert pv._surround_layout(["a", "b"])[:3] == (3, 3, (1, 1, 1, 1))
    board = pv._stack_cam_lidar_surround(
        {"camera_front_wide_120fov": torch.rand(3, 2, 8, 16), "camera_front_tele_30fov": torch.rand(3, 2, 8, 16)},
        torch.rand(3, 2, 8, 8),
    )
    assert board.shape == (3, 2, 4 * 8, 4 * 16)  # 4x4 board of 8x16 cells; front_tele skipped
    with pytest.raises(ValueError, match="requires at least one camera view"):
        pv._camera_aspect({"camera_front_tele_30fov": torch.rand(3, 2, 8, 16)})

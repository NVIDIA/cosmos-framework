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

"""Opt-in decode/factory wiring and post-formatter mask alignment."""

from pathlib import Path
from types import SimpleNamespace

import av
import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import SPATIAL_PRESENCE_KEY
from cosmos_framework.datasets.generator.joint_dataloader import custom_collate_fn
from cosmos_framework.datasets.generator.multiview import multiview_dataset as module
from cosmos_framework.datasets.generator.multiview.wsm_spatial import (
    WSM_FRAME_IDS_KEY,
)
from cosmos_framework.datasets.generator.multiview.wsm_spatial_config import WSMMaskConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_collation_preserves_ragged_masks_per_sample() -> None:
    masks = [torch.zeros(6, frames, 2, 2, dtype=torch.bool) for frames in (5, 18)]  # list[[G,V*T,H,W]]
    batch = custom_collate_fn([{SPATIAL_PRESENCE_KEY: mask} for mask in masks])
    assert isinstance(batch[SPATIAL_PRESENCE_KEY], list)
    for actual, expected in zip(batch[SPATIAL_PRESENCE_KEY], masks, strict=True):
        torch.testing.assert_close(actual, expected)


def test_native_masks_leave_decoder_pixels_and_frame_selection_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    native = torch.zeros(5, 3, 48, 48, dtype=torch.uint8)  # [T,3,H,W]
    native[1, :, 5, 5] = torch.tensor([220, 20, 20], dtype=torch.uint8)  # [3]
    resized = torch.full((5, 3, 32, 32), 7, dtype=torch.uint8)  # [T,3,H,W]

    class Reader:
        metadata: SimpleNamespace = SimpleNamespace(num_frames=5, average_fps=30.0)

        def __init__(self, video: bytes, *, num_threads: int, resize_size: tuple[int, int] | None = None) -> None:
            self.resize_size: tuple[int, int] | None = resize_size

        def get_frames_tchw_uint8(self, indices: list[int]) -> torch.Tensor:
            return (native if self.resize_size is None else resized)[indices].clone()  # [T,3,H,W]

    monkeypatch.setattr(module, "TorchCodecVideoReader", Reader)
    first_ids, second_ids = list(range(5)), list(range(5))
    baseline, _, _ = module.ExtractFramesAndCaptions._prepare_frames(b"video", first_ids, (32, 32))
    enabled, _, _ = module.ExtractFramesAndCaptions._prepare_frames(
        b"video", second_ids, (32, 32), wsm_loss_config=WSMMaskConfig()
    )
    torch.testing.assert_close(baseline.decode(), enabled.decode(), rtol=0, atol=0)
    assert first_ids == second_ids == list(range(5))
    assert enabled.wsm_presence[0][2, 1, 0, 0]
    assert not baseline.wsm_presence


@pytest.mark.parametrize("resize", [False, True])
def test_real_codec_preserves_control_pixels_across_native_mask_chunks(tmp_path: Path, resize: bool) -> None:
    if resize:
        transforms = pytest.importorskip("torchcodec.transforms")
        if not hasattr(transforms, "Resize"):
            pytest.skip("The base decoder's resized path requires TorchCodec transforms.Resize")
    height, width = (48, 96) if resize else (32, 64)
    frames = torch.zeros(21, 3, height, width, dtype=torch.uint8)  # [T,3,H,W]
    frames[17, :, 5, 5] = torch.tensor([220, 20, 20], dtype=torch.uint8)  # [3]
    path = tmp_path / "controls.mp4"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264rgb", rate=30)
        stream.width, stream.height, stream.pix_fmt = width, height, "rgb24"
        stream.options = {"crf": "0", "preset": "ultrafast"}
        for pixels in frames:
            frame = av.VideoFrame.from_ndarray(pixels.permute(1, 2, 0).numpy(), format="rgb24")  # input [H,W,3]
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    content = path.read_bytes()
    baseline, _, _ = module.ExtractFramesAndCaptions._prepare_frames(content, list(range(21)), (32, 64))
    enabled, _, _ = module.ExtractFramesAndCaptions._prepare_frames(
        content, list(range(21)), (32, 64), wsm_loss_config=WSMMaskConfig()
    )
    torch.testing.assert_close(baseline.decode(), enabled.decode(), rtol=0, atol=0)
    assert enabled.wsm_presence[0].shape == (6, 21, 2, 4)
    assert enabled.wsm_presence[0][2, 17, 0, 0]


def test_alignment_follows_joint_formatter_offset_and_tail_crop() -> None:
    presence = torch.zeros(6, 18, 1, 1, dtype=torch.bool)  # [G,V*T,H,W]
    presence[2, 3] = True  # [H,W], first camera source frame 3
    presence[3, 9 + 6] = True  # [H,W], second camera source frame 6
    data = {
        SPATIAL_PRESENCE_KEY: presence,
        WSM_FRAME_IDS_KEY: torch.arange(9),  # [T_source]
        "frame_indices": torch.arange(3, 8),  # [T_final]
        "view_indices_selection": torch.tensor([0, 8]),  # [V]
    }
    output = module.AlignWSMPresence()(data)
    assert WSM_FRAME_IDS_KEY not in output
    actual = output[SPATIAL_PRESENCE_KEY]  # [G,V*T_final,H,W]
    assert actual.shape == (6, 10, 1, 1)
    assert actual[2, 0] and actual[3, 8] and actual.sum() == 2


def test_transfer_factory_opts_in_without_changing_base_decode() -> None:
    common = dict(
        dataset_name="mads_large_v1",
        camera_keys=("camera_front_wide_120fov",),
        single_caption_camera_name="camera_front_wide_120fov",
        enable_per_camera_vae_encoding=True,
        augmentations_only=True,
    )
    baseline, keys = module.get_multiview_transfer_dataset(**common)
    config = WSMMaskConfig()
    enabled, enabled_keys = module.get_multiview_transfer_dataset(**common, wsm_loss_config=config)
    assert keys == enabled_keys
    assert baseline["extract_frames_and_captions"].wsm_loss_config is None
    assert "align_wsm_presence" not in baseline
    assert enabled["extract_frames_and_captions"].wsm_loss_config is config
    assert list(enabled).index("transfer_to_training_format") < list(enabled).index("align_wsm_presence")


@pytest.mark.parametrize("resize", [False, True])
def test_native_decode_reuse_and_validation_do_not_repeat_masks(monkeypatch: pytest.MonkeyPatch, resize: bool) -> None:
    native = torch.zeros(5, 3, 32, 64, dtype=torch.uint8)  # [T,C,H,W]
    target = (16, 32) if resize else (32, 64)
    reads: list[tuple[int, int] | None] = []
    mask_calls: list[int] = []
    real_presence = module.native_wsm_presence

    class Reader:
        metadata: SimpleNamespace = SimpleNamespace(num_frames=5, average_fps=30.0)

        def __init__(self, video: bytes, *, num_threads: int, resize_size: tuple[int, int] | None = None) -> None:
            self.resize_size: tuple[int, int] | None = resize_size

        def get_frames_tchw_uint8(self, indices: list[int]) -> torch.Tensor:
            reads.append(self.resize_size)
            return native[indices, :, : target[0], : target[1]] if self.resize_size else native[indices]  # [T,C,H,W]

    def presence(
        frames: torch.Tensor, resize_hw: tuple[int, int], target_hw: tuple[int, int], config: WSMMaskConfig
    ) -> torch.Tensor:
        mask_calls.append(1)
        return real_presence(frames, resize_hw, target_hw, config)  # [G,T,LH,LW]

    monkeypatch.setattr(module, "TorchCodecVideoReader", Reader)
    monkeypatch.setattr(module, "native_wsm_presence", presence)
    plan, _, _ = module.ExtractFramesAndCaptions._prepare_frames(
        b"video",
        list(range(5)),
        target,
        wsm_loss_config=WSMMaskConfig(),
    )
    reads.clear()
    first = plan.decode()  # [T,C,H,W]
    assert len(reads) == (2 if resize else 1)
    torch.testing.assert_close(first, plan.decode())
    assert len(mask_calls) == 1 and len(reads) == (3 if resize else 2)


@pytest.mark.parametrize("resolution,temporal,message", [((31, 64), 4, "divisible"), ((32, 64), 2, "1\\+4k")])
def test_bad_wsm_geometry_fails_during_factory_construction(
    resolution: tuple[int, int], temporal: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        module.get_multiview_transfer_dataset(
            dataset_name="mads_large_v1",
            camera_keys=("camera_front_wide_120fov",),
            single_caption_camera_name="camera_front_wide_120fov",
            enable_per_camera_vae_encoding=True,
            augmentations_only=True,
            resolution_hw=resolution,
            wsm_loss_config=WSMMaskConfig(temporal_compression=temporal),
        )


def test_wsm_only_failure_has_distinct_fatal_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class Reader:
        metadata: SimpleNamespace = SimpleNamespace(num_frames=5, average_fps=30.0)

        def __init__(self, video: bytes, *, num_threads: int, resize_size: tuple[int, int] | None = None) -> None:
            pass

        def get_frames_tchw_uint8(self, indices: list[int]) -> torch.Tensor:
            return torch.zeros(len(indices), 3, 32, 64, dtype=torch.uint8)  # [T,C,H,W]

    def broken_presence(*args: object, **kwargs: object) -> torch.Tensor:
        raise ValueError("mask-only failure")

    monkeypatch.setattr(module, "TorchCodecVideoReader", Reader)
    monkeypatch.setattr(module, "native_wsm_presence", broken_presence)
    plan, _, _ = module.ExtractFramesAndCaptions._prepare_frames(
        b"video",
        list(range(5)),
        (32, 64),
        wsm_loss_config=WSMMaskConfig(),
    )
    with pytest.raises(module.WSMPreparationError, match="mask-only failure"):
        plan.decode()
    camera = "camera_front_wide_120fov"
    extractor = module.ExtractFramesAndCaptions(
        camera_order=(camera,),
        num_frames=5,
        resolution_hw=(32, 64),
        fps_downsample_factor=1,
        caption_probability={"caption": 1.0},
        camera_view_mapping={camera: 0},
        camera_caption_key_mapping={camera: "caption"},
        camera_video_key_mapping={camera: "rgb"},
        camera_control_key_mapping={camera: "wsm"},
        wsm_loss_config=WSMMaskConfig(),
    )
    # Exercise the real decode-error handler: WSM-only failures must propagate,
    # not become None (a silently dropped sample) like corrupt base video media.
    with pytest.raises(module.WSMPreparationError, match="mask-only failure"):
        extractor(
            {
                "__key__": "clip",
                "__url__": "test",
                "rgb": b"video",
                "wsm": b"video",
                "caption": {"t2w_windows": [{"start_frame": 0, "caption": "road"}]},
            }
        )


def test_parallel_decode_keeps_native_masks_aligned_with_control_views(monkeypatch: pytest.MonkeyPatch) -> None:
    class Reader:
        metadata: SimpleNamespace = SimpleNamespace(num_frames=5, average_fps=30.0)

        def __init__(self, video: bytes, *, num_threads: int, resize_size: tuple[int, int] | None = None) -> None:
            self.video: bytes = video

        def get_frames_tchw_uint8(self, indices: list[int]) -> torch.Tensor:
            frames = torch.zeros(len(indices), 3, 32, 64, dtype=torch.uint8)  # [T,C,H,W]
            if self.video == b"sign":
                frames[:, :, 0, 0] = torch.tensor([220, 20, 20], dtype=torch.uint8)  # [T,C]
            return frames  # [T,C,H,W]

    monkeypatch.setattr(module, "TorchCodecVideoReader", Reader)
    monkeypatch.setattr(module, "_VIEW_DECODE_VALIDATED", False)
    monkeypatch.setenv("COSMOS3_MULTIVIEW_VIEW_DECODE_WORKERS", "0")
    front, rear = "camera_front_wide_120fov", "camera_rear_tele_30fov"
    cameras = (front, rear)
    extractor = module.ExtractFramesAndCaptions(
        camera_order=cameras,
        num_frames=5,
        resolution_hw=(32, 64),
        fps_downsample_factor=1,
        caption_probability={"caption": 1.0},
        camera_view_mapping={front: 0, rear: 1},
        camera_caption_key_mapping={camera: "caption" for camera in cameras},
        camera_video_key_mapping={camera: "rgb" for camera in cameras},
        camera_control_key_mapping={front: "front_control", rear: "rear_control"},
        wsm_loss_config=WSMMaskConfig(),
    )
    sample = extractor(
        {
            "__key__": "clip",
            "__url__": "test",
            "rgb": b"rgb",
            "front_control": b"sign",
            "rear_control": b"background",
            "caption": {"t2w_windows": [{"start_frame": 0, "caption": "road"}]},
        }
    )
    assert sample is not None and module._VIEW_DECODE_VALIDATED
    mask = sample[SPATIAL_PRESENCE_KEY]  # [G,V*T,LH,LW]
    control = sample[extractor.control_output_key]  # [C,V*T,H,W]
    torch.testing.assert_close(mask[2, :, 0, 0], control[0, :, 0, 0] == 220)


def test_real_joint_formatter_moves_masks_with_both_cameras() -> None:
    presence = torch.zeros(6, 26, 2, 2, dtype=torch.bool)  # [G,V*T,LH,LW]
    presence[2, 2, 0, 0] = True  # [], first retained frame of first camera
    presence[3, 13 + 10, 1, 1] = True  # [], last retained frame of second camera
    presence[5, 13 + 12, 0, 0] = True  # [], trimmed tail must disappear
    sample = {
        "__key__": "joint-clip",
        "ai_caption": "two cameras",
        "video": torch.ones(3, 26, 32, 32),
        "control_input": torch.zeros(3, 26, 32, 32),  # [C,V*T,H,W]
        "hdmap_range": torch.zeros(3, 5, 8, 16),
        "lidar_range": torch.ones(3, 5, 8, 16),  # [C,T,H,W]
        "frame_indices": torch.arange(100, 113),
        WSM_FRAME_IDS_KEY: torch.arange(100, 113),  # [T]
        "hdmap_frame_indices": torch.tensor([102, 105, 108, 111, 114]),  # [T_lidar]
        "lidar_frame_indices": torch.tensor([102, 105, 108, 111, 114]),  # [T_lidar]
        "fps": torch.tensor(30.0),
        "sample_n_views": torch.tensor(2),  # [], []
        "num_video_frames_per_view": torch.tensor(13),  # []
        "view_indices_selection": torch.tensor([0, 2]),  # [V]
        "view_indices": torch.tensor([0] * 13 + [2] * 13),  # [V*T]
        SPATIAL_PRESENCE_KEY: presence,
    }
    formatted = module.JointCamLidarToTrainingFormat(
        conditioning_config={0: 1.0},
        enable_per_camera_vae_encoding=True,
    )(sample)
    assert formatted is not None
    torch.testing.assert_close(formatted["frame_indices"], torch.arange(102, 111))
    aligned = module.AlignWSMPresence()(formatted)[SPATIAL_PRESENCE_KEY]  # [G,V*T_final,LH,LW]
    assert aligned.shape == (6, 18, 2, 2)
    assert aligned[2, 0, 0, 0] and aligned[3, 17, 1, 1] and aligned.sum() == 2

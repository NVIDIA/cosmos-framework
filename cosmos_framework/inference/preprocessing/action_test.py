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

"""Batch contract of the ported standalone action route (RF-032 action modes, slice A).

Pins, per ``forward_dynamics`` / ``inverse_dynamics`` / ``wam`` mode, the batch that ``get_action_sample_data``
builds from a tiny synthetic clip (8 frames, 64x48) and a synthetic action JSON, the legacy error paths, and
``read_media_frames`` on image and video inputs. Everything runs on the CPU; the expected values are the legacy
contract (padding to the ``"256"`` table, pad-by-repeat / truncate, zero actions for the generated modes, the
JSON prompt dict, the per-mode ``SequencePlan``).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.action.utils.action_processing import ActionProcessingRecord
from cosmos_framework.datasets.generator.action.utils.domain_utils import EMBODIMENT_TO_DOMAIN_ID
from cosmos_framework.datasets.generator.action.utils.viewpoint_utils import (
    DEFAULT_VIEWPOINT_TEMPLATES,
)
from cosmos_framework.inference.preprocessing import action as action_module
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

CLIP_FRAMES = 8
CLIP_H = 48
CLIP_W = 64
FPS = 4
MAX_ACTION_DIM = 64
DOMAIN = "bridge_orig_lerobot"  # fixed width 10, domain id 7
DOMAIN_RAW_DIM = 10
# 48x64 (h/w = 0.75) snaps to the "4,3" entry of the "256" table: (W, H) = (320, 256); no upscaling, so the content
# region stays 48x64 at the top-left and the rest is edge padding (padding >= content size).
TARGET_H = 256
TARGET_W = 320
ALL_MODES = (ModelMode.FORWARD_DYNAMICS, ModelMode.INVERSE_DYNAMICS, ModelMode.WAM)


def _synthetic_pixels(num_frames: int) -> np.ndarray:  # [T,H,W,3] uint8
    t = np.arange(num_frames, dtype=np.int64)[:, None, None, None]
    y = np.arange(CLIP_H, dtype=np.int64)[None, :, None, None]
    x = np.arange(CLIP_W, dtype=np.int64)[None, None, :, None]
    c = np.arange(3, dtype=np.int64)[None, None, None, :]
    return ((t * 29 + y * 3 + x * 2 + c * 60) % 256).astype(np.uint8)


@pytest.fixture(scope="module")
def media_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torchvision_io = pytest.importorskip("torchvision.io")
    pil_image = pytest.importorskip("PIL.Image")
    root = tmp_path_factory.mktemp("action_media")
    pixels = _synthetic_pixels(CLIP_FRAMES)
    torchvision_io.write_video(str(root / "clip.mp4"), torch.from_numpy(pixels), fps=FPS)
    pil_image.fromarray(pixels[0]).save(root / "frame.png")
    return root


@pytest.fixture
def clip_path(media_dir: Path) -> Path:
    return media_dir / "clip.mp4"


@pytest.fixture
def image_path(media_dir: Path) -> Path:
    return media_dir / "frame.png"


def _write_actions(path: Path, num_steps: int, width: int) -> torch.Tensor:  # returns [T,D_raw]
    rows = [[float(step * width + col) / 10.0 for col in range(width)] for step in range(num_steps)]
    path.write_text(json.dumps(rows))
    return torch.tensor(rows, dtype=torch.float32)


def _sample(
    mode: ModelMode,
    *,
    vision_path: Path,
    action_path: Path | None = None,
    domain_name: str = DOMAIN,
    raw_action_dim: int | None = None,
    view_point: str | None = None,
    chunk: int = 4,
    batch_size: int = 1,
    resolution: str = "256",
    prompt: str = "Pick up the cup",
) -> dict[str, Any]:
    return action_module.get_action_sample_data(
        SimpleNamespace(input_video_key="video"),
        batch_size=batch_size,
        prompt=prompt,
        vision_path=vision_path,
        model_mode=mode,
        action_path=action_path,
        domain_name=domain_name,
        raw_action_dim=raw_action_dim,
        view_point=view_point,
        resolution=resolution,
        action_chunk_size=chunk,
        max_action_dim=MAX_ACTION_DIM,
        fps=FPS,
        device="cpu",
    )


def _expected_plan(mode: ModelMode, chunk: int) -> SequencePlan:
    video_length = chunk + 1
    if mode is ModelMode.FORWARD_DYNAMICS:
        cond_vision, cond_action = [0], list(range(chunk))
    elif mode is ModelMode.INVERSE_DYNAMICS:
        cond_vision, cond_action = list(range((video_length - 1) // 4 + 1)), []
    else:
        cond_vision, cond_action = [0], []
    return SequencePlan(
        has_text=True,
        has_vision=True,
        has_action=True,
        condition_frame_indexes_vision=cond_vision,
        condition_frame_indexes_action=cond_action,
        action_start_frame_offset=1,
    )


def _assert_edge_padded(video: torch.Tensor, content: torch.Tensor) -> None:  # video [C,T,Hp,Wp], content [C,T,H,W]
    assert video.shape == (3, content.shape[1], TARGET_H, TARGET_W)
    assert video.dtype == torch.uint8
    assert torch.equal(video[:, :, :CLIP_H, :CLIP_W], content)
    right = video[:, :, :CLIP_H, CLIP_W:]  # [C,T,H,Wp-W]
    assert torch.equal(right, video[:, :, :CLIP_H, CLIP_W - 1 : CLIP_W].expand_as(right))
    bottom = video[:, :, CLIP_H:, :]  # [C,T,Hp-H,Wp]
    assert torch.equal(bottom, video[:, :, CLIP_H - 1 : CLIP_H, :].expand_as(bottom))


@pytest.mark.parametrize("mode", ALL_MODES, ids=[mode.value for mode in ALL_MODES])
def test_batch_contract_per_mode(mode: ModelMode, clip_path: Path, tmp_path: Path) -> None:
    chunk = 4  # 5 target frames < 8 clip frames -> truncation
    action_path = tmp_path / "action.json"
    file_actions = _write_actions(action_path, chunk, DOMAIN_RAW_DIM)  # [T,D_raw]

    batch = _sample(mode, vision_path=clip_path, action_path=action_path, chunk=chunk)

    assert set(batch) == {
        "video",
        "action",
        "raw_action_dim",
        "action_processing_record",
        "mode",
        "ai_caption",
        "prompt",
        "conditioning_fps",
        "image_size",
        "domain_id",
        "sequence_plan",
    }
    for key in ("video", "action", "raw_action_dim", "action_processing_record", "mode", "ai_caption", "prompt"):
        assert isinstance(batch[key], list) and len(batch[key]) == 1, key
    for key in ("conditioning_fps", "domain_id", "sequence_plan"):
        assert isinstance(batch[key], list) and len(batch[key]) == 1, key

    frames, _ = action_module.read_media_frames(clip_path, max_frames=chunk + 1)  # [C,T,H,W]
    assert frames.shape == (3, chunk + 1, CLIP_H, CLIP_W)
    assert batch["video"][0] == [batch["video"][0][0]]  # one vision item per sample
    _assert_edge_padded(batch["video"][0][0], frames)

    action = batch["action"][0][0]  # [T,D_model]
    assert action.shape == (chunk, MAX_ACTION_DIM) and action.dtype == torch.float32
    if mode is ModelMode.FORWARD_DYNAMICS:
        assert torch.equal(action[:, :DOMAIN_RAW_DIM], file_actions)
        assert torch.count_nonzero(action[:, DOMAIN_RAW_DIM:]) == 0
    else:
        assert torch.count_nonzero(action) == 0

    raw_action_dim = batch["raw_action_dim"][0]
    assert raw_action_dim.shape == () and raw_action_dim.dtype == torch.long and int(raw_action_dim) == DOMAIN_RAW_DIM
    assert batch["action_processing_record"][0] == ActionProcessingRecord(
        raw_action_dim=DOMAIN_RAW_DIM, action_normalizer=None
    )
    assert batch["mode"] == [mode.value]
    assert batch["prompt"] == ["Pick up the cup"]
    assert isinstance(batch["ai_caption"][0], str)  # the training JSON string, not the formatter's dict
    assert json.loads(batch["ai_caption"][0]) == {
        # 5 frames / 4 fps = 1.25 s -> rounded "0:01" range, truncated "1s"; no cinematography when view_point is None.
        "actions": [{"time": "0:00-0:01", "description": "Pick up the cup."}],
        "duration": "1s",
        "fps": float(FPS),
        "resolution": {"H": TARGET_H, "W": TARGET_W},
        "aspect_ratio": "4,3",
    }
    fps = batch["conditioning_fps"][0]
    assert fps.shape == () and fps.dtype == torch.long and int(fps) == FPS
    image_size = batch["image_size"]
    assert image_size.shape == (1, 4) and image_size.dtype == torch.float32 and image_size.device.type == "cpu"
    assert image_size.tolist() == [[TARGET_H, TARGET_W, CLIP_H, CLIP_W]]
    domain_id = batch["domain_id"][0]
    assert domain_id.shape == () and domain_id.dtype == torch.long
    assert int(domain_id) == EMBODIMENT_TO_DOMAIN_ID[DOMAIN] == 7
    assert batch["sequence_plan"][0] == _expected_plan(mode, chunk)
    assert batch["sequence_plan"][0].action_start_frame_offset == 1


def test_ai_caption_is_the_training_json_string_of_the_formatter_dict(clip_path: Path) -> None:
    """Declared legacy-defect deviation: the structured caption reaches the tokenizer as training's ``json.dumps``
    of the formatter's dict (default arguments, as CF), not as the dict the chat templates render empty."""
    from cosmos_framework.datasets.generator.action.utils.json_formatter import (
        ActionPromptJsonFormatter,
    )

    caption = _sample(ModelMode.WAM, vision_path=clip_path, view_point="ego_view")["ai_caption"][0]
    assert isinstance(caption, str)
    as_dict = json.loads(caption)
    assert caption == json.dumps(as_dict)  # default separators / ensure_ascii, byte for byte the training transform
    assert as_dict["cinematography"] == {"framing": DEFAULT_VIEWPOINT_TEMPLATES["ego_view"]}
    assert isinstance(
        ActionPromptJsonFormatter()(
            {
                "viewpoint": "ego_view",
                "ai_caption": "x",
                "video": torch.zeros(3, 1, 8, 8),
                "action": torch.zeros(1, 1),
                "conditioning_fps": torch.tensor(1),
                "image_size": torch.tensor([8, 8]),
            }
        )["ai_caption"],
        dict,
    )


def test_ai_caption_framing_follows_view_point(clip_path: Path) -> None:
    with_view = json.loads(_sample(ModelMode.WAM, vision_path=clip_path, view_point="ego_view")["ai_caption"][0])
    without_view = json.loads(_sample(ModelMode.WAM, vision_path=clip_path, view_point=None)["ai_caption"][0])
    unknown_view = json.loads(_sample(ModelMode.WAM, vision_path=clip_path, view_point="from_above")["ai_caption"][0])

    assert list(with_view) == ["cinematography", "actions", "duration", "fps", "resolution", "aspect_ratio"]
    assert with_view["cinematography"] == {"framing": DEFAULT_VIEWPOINT_TEMPLATES["ego_view"]}
    assert "cinematography" not in without_view
    assert "cinematography" not in unknown_view
    assert {k: v for k, v in with_view.items() if k != "cinematography"} == without_view == unknown_view


def test_short_clip_is_padded_by_repeating_the_last_frame(clip_path: Path) -> None:
    chunk = 10  # 11 target frames > 8 clip frames

    batch = _sample(ModelMode.WAM, vision_path=clip_path, chunk=chunk, batch_size=2)

    frames, _ = action_module.read_media_frames(clip_path, max_frames=chunk + 1)  # [C,8,H,W]
    assert frames.shape[1] == CLIP_FRAMES
    expected = torch.cat([frames, frames[:, -1:].expand(-1, chunk + 1 - CLIP_FRAMES, -1, -1)], dim=1)  # [C,11,H,W]
    for sample in range(2):
        _assert_edge_padded(batch["video"][sample][0], expected)
        assert batch["action"][sample][0].shape == (chunk, MAX_ACTION_DIM)
    assert batch["video"][0][0] is batch["video"][1][0]
    assert batch["image_size"].shape == (1, 4)
    assert batch["mode"] == ["wam", "wam"]
    assert len(batch["action_processing_record"]) == 2
    assert len(batch["sequence_plan"]) == 2
    caption = json.loads(batch["ai_caption"][0])
    assert caption["duration"] == "2s"  # 11 frames / 4 fps = 2.75 s -> truncated
    assert caption["actions"][0]["time"] == "0:00-0:03"  # ... and rounded for the time range


def test_image_input_becomes_repeated_conditioning_frames(image_path: Path, tmp_path: Path) -> None:
    chunk = 3
    action_path = tmp_path / "action.json"
    _write_actions(action_path, chunk, DOMAIN_RAW_DIM)

    batch = _sample(ModelMode.FORWARD_DYNAMICS, vision_path=image_path, action_path=action_path, chunk=chunk)

    image = torch.from_numpy(_synthetic_pixels(1)[0]).permute(2, 0, 1)  # [C,H,W]
    expected = image.unsqueeze(1).expand(-1, chunk + 1, -1, -1)  # [C,T,H,W]
    _assert_edge_padded(batch["video"][0][0], expected)
    assert batch["sequence_plan"][0] == _expected_plan(ModelMode.FORWARD_DYNAMICS, chunk)


def test_variable_width_domain_uses_the_request_raw_action_dim(clip_path: Path, tmp_path: Path) -> None:
    action_path = tmp_path / "action.json"
    file_actions = _write_actions(action_path, 2, 57)

    batch = _sample(
        ModelMode.FORWARD_DYNAMICS,
        vision_path=clip_path,
        action_path=action_path,
        domain_name="hand_pose",
        raw_action_dim=57,
        chunk=2,
    )

    assert int(batch["raw_action_dim"][0]) == 57
    assert batch["action_processing_record"][0].raw_action_dim == 57
    assert int(batch["domain_id"][0]) == EMBODIMENT_TO_DOMAIN_ID["hand_pose"] == 3
    assert torch.equal(batch["action"][0][0][:, :57], file_actions)
    assert torch.count_nonzero(batch["action"][0][0][:, 57:]) == 0


def test_domain_name_is_lowercased_and_stripped(clip_path: Path) -> None:
    batch = _sample(ModelMode.INVERSE_DYNAMICS, vision_path=clip_path, domain_name="  Bridge_Orig_LeRobot ")

    assert int(batch["domain_id"][0]) == 7
    assert int(batch["raw_action_dim"][0]) == DOMAIN_RAW_DIM


def test_unknown_or_empty_domain_name_is_rejected(clip_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid domain_name 'nonexistent_robot'"):
        _sample(ModelMode.WAM, vision_path=clip_path, domain_name="nonexistent_robot")
    with pytest.raises(ValueError, match="invalid domain_name ''"):
        _sample(ModelMode.WAM, vision_path=clip_path, domain_name="")


def test_raw_action_dim_validation_against_the_domain_table(clip_path: Path) -> None:
    with pytest.raises(ValueError, match="raw_action_dim is required for variable-width domain_name='hand_pose'"):
        _sample(ModelMode.INVERSE_DYNAMICS, vision_path=clip_path, domain_name="hand_pose")
    with pytest.raises(ValueError, match=r"raw_action_dim \(5\) does not match domain_name='av' dimension \(9\)"):
        _sample(ModelMode.INVERSE_DYNAMICS, vision_path=clip_path, domain_name="av", raw_action_dim=5)
    # An explicit value equal to the fixed width is accepted.
    batch = _sample(ModelMode.INVERSE_DYNAMICS, vision_path=clip_path, domain_name="av", raw_action_dim=9)
    assert int(batch["raw_action_dim"][0]) == 9 and int(batch["domain_id"][0]) == 1


def test_forward_dynamics_requires_an_action_file(clip_path: Path) -> None:
    with pytest.raises(AssertionError, match="action_path is required for forward_dynamics mode"):
        _sample(ModelMode.FORWARD_DYNAMICS, vision_path=clip_path, action_path=None)


def test_forward_dynamics_rejects_action_width_and_shape_mismatches(clip_path: Path, tmp_path: Path) -> None:
    narrow = tmp_path / "narrow.json"
    _write_actions(narrow, 4, 7)
    # T raises ValueError here (action.py:67-180); the route's earlier copy asserted -- updated with the loader port
    with pytest.raises(
        ValueError, match=r"Raw action dimension from file \(7\) does not match expected dimension \(10\)"
    ):
        _sample(ModelMode.FORWARD_DYNAMICS, vision_path=clip_path, action_path=narrow)

    flat = tmp_path / "flat.json"
    flat.write_text(json.dumps([0.0] * DOMAIN_RAW_DIM))
    with pytest.raises(ValueError, match=r"must have shape \[T,D\]"):
        _sample(ModelMode.FORWARD_DYNAMICS, vision_path=clip_path, action_path=flat)


def test_load_actions_ignores_the_file_for_generated_modes_and_rejects_vision_modes(tmp_path: Path) -> None:
    action_path = tmp_path / "action.json"
    _write_actions(action_path, 4, DOMAIN_RAW_DIM)

    # T's signature and LoadedActionCondition return (action.py:67-180) -- updated with the loader port
    for mode in (ModelMode.INVERSE_DYNAMICS, ModelMode.WAM):
        condition = action_module._load_actions(action_path, mode, 4, MAX_ACTION_DIM, DOMAIN_RAW_DIM, DOMAIN)
        zeros = condition.action  # [T,D_model]
        assert zeros.shape == (4, MAX_ACTION_DIM) and zeros.dtype == torch.float32
        assert torch.count_nonzero(zeros) == 0
        assert condition.raw_action_dim == DOMAIN_RAW_DIM and condition.domain_id.shape == ()
    with pytest.raises(ValueError, match="Unsupported action model_mode"):
        action_module._load_actions(action_path, ModelMode.TEXT2VIDEO, 4, MAX_ACTION_DIM, DOMAIN_RAW_DIM, DOMAIN)


def test_resolution_and_chunk_size_come_from_the_request() -> None:
    resolution, chunk = action_module._get_action_resolution_and_chunk_size(
        SimpleNamespace(resolution="480", num_frames=17)
    )
    assert (resolution, chunk) == ("480", 16)
    with pytest.raises(ValueError, match="'resolution' is required for action-conditioned inference"):
        action_module._get_action_resolution_and_chunk_size(SimpleNamespace(resolution=None, num_frames=17))
    with pytest.raises(ValueError, match="'num_frames' must be >= 2 for action-conditioned inference"):
        action_module._get_action_resolution_and_chunk_size(SimpleNamespace(resolution="256", num_frames=1))


def test_missing_resolution_table_entry_is_rejected(clip_path: Path) -> None:
    with pytest.raises(ValueError, match="Resolution '123' not found in VIDEO_RES_SIZE_INFO"):
        _sample(ModelMode.WAM, vision_path=clip_path, resolution="123")


def test_read_media_frames_reads_videos_and_images(clip_path: Path, image_path: Path, tmp_path: Path) -> None:
    frames, fps = action_module.read_media_frames(clip_path, max_frames=CLIP_FRAMES + 5)  # [C,T,H,W]
    assert frames.shape == (3, CLIP_FRAMES, CLIP_H, CLIP_W)
    assert frames.dtype == torch.uint8
    assert fps == float(FPS)

    head, _ = action_module.read_media_frames(clip_path, max_frames=3)  # [C,3,H,W]
    assert head.shape == (3, 3, CLIP_H, CLIP_W)
    assert torch.equal(head, frames[:, :3])

    image, image_fps = action_module.read_media_frames(image_path, max_frames=3)  # [C,1,H,W]
    assert image.shape == (3, 1, CLIP_H, CLIP_W)
    assert image.dtype == torch.uint8
    assert image_fps == 1.0
    assert torch.equal(image[:, 0], torch.from_numpy(_synthetic_pixels(1)[0]).permute(2, 0, 1))

    other = tmp_path / "notes.txt"
    other.write_text("not media")
    with pytest.raises(ValueError, match=r"Unsupported media extension: \.txt"):
        action_module.read_media_frames(other, max_frames=1)


def test_content_geometry_keeps_one_latent_row_for_sources_below_the_stride() -> None:
    # The executor geometry is the original latent crop (max(orig // spatial, 1)) in pixels: an 8 x 8 source under a
    # stride-16 tokenizer keeps one latent row / column instead of a zero height the executor rejects.
    assert action_module.content_geometry(torch.tensor([[256.0, 320.0, 48.0, 64.0]]), 16) == (48, 64)
    assert action_module.content_geometry(torch.tensor([256.0, 320.0, 47.0, 63.0]), 16) == (32, 48)
    assert action_module.content_geometry(torch.tensor([[256.0, 320.0, 8.0, 8.0]]), 16) == (16, 16)
    assert action_module.content_geometry(torch.tensor([[256.0, 320.0, 8.0, 40.0]]), 16) == (16, 32)


def test_content_geometry_is_the_identity_for_the_recorded_robot_requests() -> None:
    # The GPU parity recordings (users/pzeren/rf030_action/parity_closure, ten cases exact) predate content_geometry;
    # the rule only touches the action modes, and for the three recorded robot requests (640 x 480 clip, resolution
    # 480) it reproduces the previous derivation exactly, so the recordings stay valid without a re-record.
    requests = Path(__file__).parent / "test_data" / "action_test_recorded_requests"
    for name in ("7_fd.json", "8_id.json", "9_wam.json"):
        body = json.loads((requests / name).read_text())
        sample = action_module.get_action_sample_data(
            SimpleNamespace(input_video_key="video"),
            batch_size=1,
            prompt=body["prompt"],
            vision_path=requests / body["vision_path"],
            model_mode=ModelMode(body["model_mode"]),
            action_path=(requests / body["action_path"]) if body.get("action_path") else None,
            domain_name=body["domain_name"],
            raw_action_dim=body.get("raw_action_dim"),
            view_point=body.get("view_point"),
            resolution=body["resolution"],
            action_chunk_size=body["num_frames"] - 1,
            max_action_dim=64,
            fps=body["fps"],
            device="cpu",
        )
        sizes = sample["image_size"].reshape(-1)
        previous = (int(sizes[2].item()) // 16 * 16, int(sizes[3].item()) // 16 * 16)
        assert action_module.content_geometry(sample["image_size"], 16) == previous == (480, 640), (
            name,
            sizes.tolist(),
        )


# --- the structured normalized_unified_v1 payload: the checks T's originals leave uncovered (T action.py:67-180) ---------


def _structured(tmp_path: Path, rows: list[list[float]], **overrides: Any) -> Path:
    payload: dict[str, Any] = {"action_space": "normalized_unified_v1", "action": rows, "domain_names": ["agibotworld"]}
    payload.update(overrides)
    path = tmp_path / "structured.json"
    path.write_text(json.dumps(payload))
    return path


def _load(path: Path, chunk: int, raw_action_dim: int | None = None):
    return action_module._load_actions(
        path,
        ModelMode.FORWARD_DYNAMICS,
        action_chunk_size=chunk,
        max_action_dim=64,
        raw_action_dim=raw_action_dim,
        domain_name="",
    )


def test_structured_payload_row_count_must_match_the_request_chunk(tmp_path: Path) -> None:
    """action_rows = num_frames - 1 (the Bimanual inference contract); only structured payloads are held to it, as at T."""
    path = _structured(tmp_path, [[0.0] * 59 for _ in range(3)])
    with pytest.raises(ValueError, match="has 3 rows, but num_frames requires 4 action rows"):
        _load(path, chunk=4)
    assert _load(path, chunk=3).action.shape == (3, 64)


def test_structured_payload_rejects_unknown_action_space_missing_keys_and_wrong_width(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires action_space='normalized_unified_v1'"):
        _load(_structured(tmp_path, [[0.0] * 59], action_space="raw_v0"), chunk=1)
    bad = tmp_path / "no_domains.json"
    bad.write_text(json.dumps({"action_space": "normalized_unified_v1", "action": [[0.0] * 59]}))
    with pytest.raises(ValueError, match="requires 'action' and 'domain_names'"):
        _load(bad, chunk=1)
    with pytest.raises(ValueError, match=r"must have shape \[T,59\]"):
        _load(_structured(tmp_path, [[0.0] * 57]), chunk=1)
    with pytest.raises(ValueError, match="does not match normalized_unified_v1 width"):
        _load(_structured(tmp_path, [[0.0] * 59]), chunk=1, raw_action_dim=57)


def test_structured_payload_accepts_one_scalar_domain_name(tmp_path: Path) -> None:
    """The public contract spells a single domain as a scalar string or a one-element list; both resolve identically."""
    rows = [[0.0] * 59 for _ in range(2)]
    scalar = _load(_structured(tmp_path, rows, domain_names="agibotworld"), chunk=2)
    listed = _load(_structured(tmp_path, rows, domain_names=["agibotworld"]), chunk=2)
    assert torch.equal(scalar.domain_id, listed.domain_id)
    with pytest.raises(ValueError, match="must contain only strings"):
        _load(_structured(tmp_path, rows, domain_names=[3]), chunk=2)


def test_action_payloads_must_be_finite(tmp_path: Path) -> None:
    rows = [[0.0] * 59]
    rows[0][3] = float("nan")
    with pytest.raises(ValueError, match="contains NaN or Inf"):
        _load(_structured(tmp_path, rows), chunk=1)
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps([[float("inf")] * 57]))
    with pytest.raises(ValueError, match="contains NaN or Inf"):
        action_module._load_actions(
            plain,
            ModelMode.FORWARD_DYNAMICS,
            action_chunk_size=1,
            max_action_dim=64,
            raw_action_dim=57,
            domain_name="hand_pose",
        )


def test_build_action_batch_validates_framewise_domain_ids() -> None:
    import inspect

    assert "domain_id" in inspect.signature(action_module.build_action_batch).parameters
    with pytest.raises(ValueError, match="one ID per action row"):
        action_module.build_action_batch(
            video=torch.zeros(3, 3, 8, 8, dtype=torch.uint8),
            action=torch.zeros(2, 64),
            raw_action_dim=59,
            prompt="p",
            view_point="ego_view",
            domain_name="agibotworld",
            domain_id=torch.tensor([7, 7, 7]),
            model_mode=ModelMode.FORWARD_DYNAMICS,
            action_chunk_size=2,
            fps=30,
            resolution="480",
            input_video_key="video",
            batch_size=1,
            device="cpu",
        )


def test_format_prompt_as_json_selects_the_plain_or_structured_caption() -> None:
    """D5 revised (2026-10-30): legacy formats the action caption either way (T action.py:247-275); the Bimanual recipe
    runs the plain prompt, so the request field is honoured on the action arm."""

    def batch(flag: bool) -> dict[str, Any]:
        return action_module.build_action_batch(
            video=torch.zeros(3, 3, 8, 8, dtype=torch.uint8),
            action=torch.zeros(2, 64),
            raw_action_dim=59,
            prompt="A robot arm picks up the cube.",
            view_point="ego_view",
            domain_name="agibotworld",
            model_mode=ModelMode.FORWARD_DYNAMICS,
            action_chunk_size=2,
            fps=30,
            resolution="480",
            format_prompt_as_json=flag,
            input_video_key="video",
            batch_size=1,
            device="cpu",
        )

    assert batch(False)["ai_caption"] == ["A robot arm picks up the cube."]
    structured = batch(True)["ai_caption"][0]
    assert structured != "A robot arm picks up the cube." and "A robot arm picks up the cube." in structured
    assert json.loads(structured)  # the JSON string of the formatter's dict (the declared training-side deviation)

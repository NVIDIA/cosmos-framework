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

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.callbacks import multiview_val_sample as mv_val
from cosmos_framework.callbacks.multiview_val_sample import (
    EveryNDrawMultiviewValSample,
    MultiviewValRecord,
    MultiviewValView,
    build_multiview_val_prompt_batch,
    load_multiview_val_records,
)
from cosmos_framework.datasets.generator.multiview.caption_format import (
    DEFAULT_CAPTION_PREFIXES,
    TWO_PASS_CAPTION_INSTRUCTION,
)
from cosmos_framework.datasets.generator.multiview.multiview_data_source import MADS_CAMERAS


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")


def _canonical_views(path_prefix: str) -> list[dict[str, str]]:
    return [
        {
            "camera_key": camera_key,
            "vision_path": f"{path_prefix}_{camera_index}.jpg",
        }
        for camera_index, camera_key in enumerate(MADS_CAMERAS)
    ]


@pytest.mark.L0
def test_multiview_val_callback_rejects_raw_pixel_memory_optimization() -> None:
    with pytest.raises(RuntimeError, match="not supported by the validation sampling callback"):
        EveryNDrawMultiviewValSample(
            every_n=1,
            optimize_raw_pixel_memory=True,
        )


@pytest.mark.L0
def test_load_caption_from_data_applies_exact_seven_camera_training_prefix(tmp_path: Path) -> None:
    camera_keys = MADS_CAMERAS[:7]
    views: list[dict[str, str]] = []
    for camera_index, camera_key in enumerate(camera_keys):
        caption_path = tmp_path / f"c{camera_index}.json"
        caption_path.write_text(
            json.dumps(
                {
                    "caption_structured": {
                        "chunk_0_400": {
                            "caption": f"raw caption {camera_index}",
                            "start_frame": 0,
                            "end_frame": 400,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        views.append(
            {
                "camera_key": camera_key,
                "vision_path": f"rgb/c{camera_index}.mp4",
                "control_path": f"controls/c{camera_index}.mp4",
                "caption_path": str(caption_path),
            }
        )

    prompts_path = tmp_path / "mv_val.jsonl"
    _write_jsonl(prompts_path, [{"name": "sample", "clip_id": "clip", "views": views}])
    record = load_multiview_val_records(
        str(prompts_path),
        num_prompts=1,
        load_caption_from_data=True,
    )[0]
    batch = build_multiview_val_prompt_batch(
        record,
        SimpleNamespace(input_caption_key="ai_caption", input_video_key="video"),
        mode="t2v_wsm",
        condition_frames=[],
        control_frames=[torch.zeros(3, 1, 2, 3, dtype=torch.uint8) for _ in camera_keys],  # [V][C,T,H,W]
        resolution_hw=(2, 3),
        num_video_frames_per_view=93,
        fps=30,
        device="cpu",
        use_inference_prompt_contract=True,
        separate_view_text_tokenization=True,
    )

    rig_prefix = (
        "This multiview driving sequence contains time-aligned recordings from 7 vehicle-mounted cameras: "
        "front wide-angle camera (forward-facing, 120° FOV); "
        "right-side wide-angle camera (right-facing, 120° FOV); "
        "rear-right camera (rear-right-facing, 70° FOV); "
        "rear telephoto camera (backward-facing, 30° FOV); "
        "rear-left camera (rear-left-facing, 70° FOV); "
        "left-side wide-angle camera (left-facing, 120° FOV); "
        "front telephoto camera (forward-facing, 30° FOV)."
    )
    current_camera_prefixes = (
        "front wide-angle camera mounted on the vehicle. This camera is facing forward and has a 120° field of view",
        "right-side wide-angle camera mounted on the vehicle. This camera is facing right and has a 120° field of view",
        "rear-right camera mounted on the vehicle. This camera is facing rear-right and has a 70° field of view",
        "rear telephoto camera mounted on the vehicle. This camera is facing backward and has a 30° field of view",
        "rear-left camera mounted on the vehicle. This camera is facing rear-left and has a 70° field of view",
        "left-side wide-angle camera mounted on the vehicle. This camera is facing left and has a 120° field of view",
        "front telephoto camera mounted on the vehicle. This camera is facing forward and has a 30° field of view",
    )
    assert batch["ai_caption"] == [
        [
            f"{rig_prefix}\n\nThe description below is for the {current_camera_prefix}:\n\nraw caption {index}. "
            "The video is 3.1 seconds long and is of 30 FPS. This video is of 2x3 resolution."
            for index, current_camera_prefix in enumerate(current_camera_prefixes)
        ]
    ]
    assert batch["system_prompt"] == mv_val._SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER
    assert float(batch["fps"][0].item()) == 30.0
    assert float(batch["conditioning_fps"][0].item()) == 30.0


@pytest.mark.L0
def test_load_multiview_val_records_filters_camera_keys_and_requires_control(tmp_path: Path) -> None:
    prompts_path = tmp_path / "mv_val.jsonl"
    _write_jsonl(
        prompts_path,
        [
            {
                "name": "sample_a",
                "prompt": {
                    "view_order": "The view captions are listed in the same order as the generated video views.",
                    "num_views": 3,
                    "views": [
                        {"view_index": 0, "caption": "prompt a"},
                        {"view_index": 1, "caption": "prompt b"},
                        {"view_index": 2, "caption": "prompt c"},
                    ],
                },
                "negative_prompt": "negative",
                "views": [
                    {"camera_key": "cam_a", "vision_path": "a.jpg", "gt_path": "gt_a.mp4", "control_path": "a.mp4"},
                    {"camera_key": "cam_b", "vision_path": "b.jpg", "gt_path": "gt_b.mp4", "control_path": "b.mp4"},
                    {"camera_key": "cam_c", "vision_path": "c.jpg", "gt_path": "gt_c.mp4", "control_path": "c.mp4"},
                ],
            }
        ],
    )

    records = load_multiview_val_records(
        str(prompts_path),
        num_prompts=1,
        camera_keys=["cam_b", "cam_a"],
        require_control=True,
    )

    assert len(records) == 1
    assert records[0].name == "sample_a"
    assert records[0].prompt == {
        "view_order": "The view captions are listed in the same order as the generated video views.",
        "num_views": 2,
        "views": [
            {"view_index": 0, "caption": "prompt b"},
            {"view_index": 1, "caption": "prompt a"},
        ],
    }
    assert records[0].negative_prompt == "negative"
    assert [view.camera_key for view in records[0].views] == ["cam_b", "cam_a"]
    assert [view.gt_path for view in records[0].views] == ["gt_b.mp4", "gt_a.mp4"]
    assert [view.control_path for view in records[0].views] == ["b.mp4", "a.mp4"]


@pytest.mark.L0
def test_load_multiview_val_records_rejects_missing_transfer_control(tmp_path: Path) -> None:
    prompts_path = tmp_path / "mv_val.jsonl"
    _write_jsonl(
        prompts_path,
        [
            {
                "prompt": "prompt",
                "views": [{"camera_key": "cam_a", "vision_path": "a.jpg"}],
            }
        ],
    )

    with pytest.raises(ValueError, match="missing control_path"):
        load_multiview_val_records(str(prompts_path), num_prompts=1, require_control=True)


@pytest.mark.L0
def test_load_multiview_val_records_preserves_top_level_ids_and_requires_exact_count(tmp_path: Path) -> None:
    prompts_path = tmp_path / "fixed_mv.jsonl"
    _write_jsonl(
        prompts_path,
        [
            {
                "name": "record_a",
                "sample_id": "sample-a",
                "clip_id": "clip-a",
                "prompt": "prompt a",
                "views": _canonical_views("a"),
            },
            {
                "name": "record_b",
                "clip_id": "clip-b",
                "prompt": "prompt b",
                "views": _canonical_views("b"),
            },
        ],
    )

    records = load_multiview_val_records(
        str(prompts_path),
        num_prompts=2,
        expected_record_count=2,
    )

    assert records[0].sample_id == "sample-a"
    assert records[0].clip_id == "clip-a"
    assert records[0].stable_sample_id == "sample-a"
    assert records[1].sample_id is None
    assert records[1].clip_id == "clip-b"
    assert records[1].stable_sample_id == "clip-b"
    with pytest.raises(ValueError, match="Expected exactly 3 raw multiview records"):
        load_multiview_val_records(
            str(prompts_path),
            num_prompts=3,
            expected_record_count=3,
        )


@pytest.mark.L0
@pytest.mark.parametrize(("record_count", "should_pass"), [(3, False), (4, True), (5, False)])
def test_load_fixed_multiview_records_requires_exact_raw_inventory(
    tmp_path: Path,
    record_count: int,
    should_pass: bool,
) -> None:
    prompts_path = tmp_path / f"fixed_{record_count}.jsonl"
    _write_jsonl(
        prompts_path,
        [
            {
                "name": f"record_{index}",
                "sample_id": f"sample-{index}",
                "prompt": f"prompt {index}",
                "views": _canonical_views(str(index)),
            }
            for index in range(record_count)
        ],
    )

    if should_pass:
        records = load_multiview_val_records(
            str(prompts_path),
            num_prompts=4,
            expected_record_count=4,
        )
        assert len(records) == 4
    else:
        with pytest.raises(ValueError, match="Expected exactly 4 raw multiview records"):
            load_multiview_val_records(
                str(prompts_path),
                num_prompts=4,
                expected_record_count=4,
            )


@pytest.mark.L0
@pytest.mark.parametrize(
    ("raw_camera_keys", "expected_detail"),
    [
        (MADS_CAMERAS[:-1], "count=10"),
        ((*MADS_CAMERAS, "camera_extra"), "count=12"),
        ((MADS_CAMERAS[0], *MADS_CAMERAS[:-1]), "duplicate=['camera_front_wide_120fov']"),
    ],
    ids=("missing_camera", "extra_camera", "duplicate_camera"),
)
def test_load_fixed_multiview_records_rejects_noncanonical_camera_inventory(
    tmp_path: Path,
    raw_camera_keys: tuple[str, ...],
    expected_detail: str,
) -> None:
    prompts_path = tmp_path / "invalid_camera_inventory.jsonl"
    _write_jsonl(
        prompts_path,
        [
            {
                "name": "record_0",
                "sample_id": "sample-0",
                "prompt": "prompt 0",
                "views": [
                    {"camera_key": camera_key, "vision_path": f"{camera_index}.jpg"}
                    for camera_index, camera_key in enumerate(raw_camera_keys)
                ],
            }
        ],
    )

    with pytest.raises(ValueError, match="canonical MADS cameras") as exc_info:
        load_multiview_val_records(
            str(prompts_path),
            num_prompts=1,
            camera_keys=list(MADS_CAMERAS),
            expected_record_count=1,
        )

    assert expected_detail in str(exc_info.value)


@pytest.mark.L0
def test_load_fixed_multiview_records_rejects_noncanonical_raw_camera_order(tmp_path: Path) -> None:
    prompts_path = tmp_path / "wrong_camera_order.jsonl"
    _write_jsonl(
        prompts_path,
        [
            {
                "name": "record_0",
                "sample_id": "sample-0",
                "prompt": "prompt 0",
                "views": [
                    {"camera_key": camera_key, "vision_path": f"{camera_index}.jpg"}
                    for camera_index, camera_key in enumerate(reversed(MADS_CAMERAS))
                ],
            }
        ],
    )

    with pytest.raises(ValueError, match="canonical MADS camera order"):
        load_multiview_val_records(
            str(prompts_path),
            num_prompts=1,
            camera_keys=list(MADS_CAMERAS),
            expected_record_count=1,
        )


@pytest.mark.L0
@pytest.mark.parametrize(
    ("prompt_field", "prompt_view_count"),
    [
        ("views", 10),
        ("views", 12),
        ("repeated_views", 10),
        ("repeated_views", 12),
    ],
)
def test_load_fixed_multiview_records_rejects_noncanonical_prompt_view_count(
    tmp_path: Path,
    prompt_field: str,
    prompt_view_count: int,
) -> None:
    prompts_path = tmp_path / f"invalid_{prompt_field}_{prompt_view_count}.jsonl"
    prompt: dict[str, Any] = {"views": [f"caption {index}" for index in range(len(MADS_CAMERAS))]}
    prompt[prompt_field] = [f"caption {index}" for index in range(prompt_view_count)]
    _write_jsonl(
        prompts_path,
        [
            {
                "name": "record_0",
                "sample_id": "sample-0",
                "prompt": prompt,
                "views": _canonical_views("record_0"),
            }
        ],
    )

    with pytest.raises(ValueError, match=rf"prompt '{prompt_field}' must contain exactly 11 camera captions"):
        load_multiview_val_records(
            str(prompts_path),
            num_prompts=1,
            camera_keys=list(MADS_CAMERAS),
            expected_record_count=1,
        )


@pytest.mark.L0
def test_load_fixed_multiview_records_rejects_duplicate_stable_ids(tmp_path: Path) -> None:
    prompts_path = tmp_path / "duplicate_fixed_mv.jsonl"
    _write_jsonl(
        prompts_path,
        [
            {
                "name": f"record_{index}",
                "clip_id": "same-clip",
                "prompt": f"prompt {index}",
                "views": _canonical_views(str(index)),
            }
            for index in range(2)
        ],
    )

    with pytest.raises(ValueError, match="unique stable sample IDs"):
        load_multiview_val_records(
            str(prompts_path),
            num_prompts=2,
            expected_record_count=2,
        )


@pytest.mark.L0
def test_fixed_multiview_manifest_digest_is_raw_byte_stable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_path = tmp_path / "fixed_digest.jsonl"
    _write_jsonl(
        prompts_path,
        [
            {
                "name": f"record_{index}",
                "clip_id": f"clip-{index}",
                "prompt": f"prompt {index}",
                "views": _canonical_views(str(index)),
            }
            for index in range(4)
        ],
    )
    expected_sha256 = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    monkeypatch.setattr(mv_val.EveryNDrawSample, "on_train_start", lambda self, model, iteration=0: None)

    observed_sha256: list[str | None] = []
    for _ in range(2):
        callback = EveryNDrawMultiviewValSample(
            every_n=1,
            mode="i2v",
            val_prompts_path=str(prompts_path),
            num_prompts=4,
            expected_record_count=4,
            artifact_program="dreams_auto_480p_11view",
            artifact_split="validation",
            save_s3=False,
        )
        callback.config = SimpleNamespace(job=SimpleNamespace(name="run_a"))
        callback.on_train_start(model=SimpleNamespace())
        observed_sha256.append(callback.manifest_sha256)
        assert callback._resolved_artifact_run_name == "run_a"

    assert observed_sha256 == [expected_sha256, expected_sha256]


@pytest.mark.L0
def test_fixed_artifact_contract_supports_selected_camera_subset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_path = tmp_path / "fixed_front.jsonl"
    _write_jsonl(
        prompts_path,
        [
            {
                "name": "front_record",
                "sample_id": "sample-front",
                "prompt": "front camera prompt",
                "views": [
                    {
                        "camera_key": MADS_CAMERAS[0],
                        "vision_path": "front.jpg",
                    }
                ],
            }
        ],
    )
    monkeypatch.setattr(mv_val.EveryNDrawSample, "on_train_start", lambda self, model, iteration=0: None)
    callback = EveryNDrawMultiviewValSample(
        every_n=1,
        mode="i2v",
        val_prompts_path=str(prompts_path),
        num_prompts=1,
        camera_keys=[MADS_CAMERAS[0]],
        artifact_program="dreams_auto_480p_singleview_front",
        artifact_split="validation",
        require_canonical_cameras=False,
        save_s3=False,
    )
    callback.config = SimpleNamespace(job=SimpleNamespace(name="front_run"))

    callback.on_train_start(model=SimpleNamespace())

    assert callback.manifest_sha256 == hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    assert callback._resolved_artifact_run_name == "front_run"
    assert [view.camera_key for view in callback.val_records[0].views] == [MADS_CAMERAS[0]]


@pytest.mark.L0
def test_multiview_val_missing_manifest_fails_closed_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_path = tmp_path / "missing.jsonl"
    monkeypatch.setattr(mv_val.EveryNDrawSample, "on_train_start", lambda self, model, iteration=0: None)
    callback = EveryNDrawMultiviewValSample(
        every_n=1,
        mode="i2v",
        val_prompts_path=str(prompts_path),
        num_prompts=1,
        expected_record_count=1,
        save_s3=False,
    )

    with pytest.raises(FileNotFoundError, match="missing.jsonl"):
        callback.on_train_start(model=SimpleNamespace())


@pytest.mark.L0
def test_fixed_multiview_contract_requires_top_level_sample_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_path = tmp_path / "fixed_missing_id.jsonl"
    _write_jsonl(
        prompts_path,
        [
            {
                "name": f"record_{index}",
                **({"clip_id": f"clip-{index}"} if index else {}),
                "prompt": f"prompt {index}",
                "views": _canonical_views(str(index)),
            }
            for index in range(4)
        ],
    )
    monkeypatch.setattr(mv_val.EveryNDrawSample, "on_train_start", lambda self, model, iteration=0: None)
    callback = EveryNDrawMultiviewValSample(
        every_n=1,
        mode="i2v",
        val_prompts_path=str(prompts_path),
        num_prompts=4,
        expected_record_count=4,
        artifact_program="dreams_auto_480p_11view",
        artifact_run_name="run_a",
        artifact_split="train",
        save_s3=False,
    )

    with pytest.raises(ValueError, match="top-level sample_id or clip_id"):
        callback.on_train_start(model=SimpleNamespace())


@pytest.mark.L0
def test_derive_multiview_val_gt_path_from_first_frame_path() -> None:
    gt_path = mv_val._derive_gt_path_from_condition_path(
        "s3://example-bucket/multiview/first_frame_img_rgb/clip_c0.jpg"
    )

    assert gt_path == "s3://example-bucket/multiview/rgb_video_gt/clip_c0.mp4"


@pytest.mark.L0
def test_normalize_multiview_val_gt_path_from_old_folder() -> None:
    gt_path = mv_val._normalize_gt_path("s3://example-bucket/multiview/gt/clip_c0.mp4")

    assert gt_path == "s3://example-bucket/multiview/rgb_video_gt/clip_c0.mp4"


@pytest.mark.L0
def test_load_multiview_val_condition_uses_image_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = torch.full((3, 1, 2, 3), 7, dtype=torch.uint8)
    monkeypatch.setattr(mv_val, "_load_image_pixels", lambda path, size_hw: expected)
    monkeypatch.setattr(
        mv_val,
        "_load_video_pixels",
        lambda path, size_hw, max_frames: pytest.fail("Video loader must not be used for an image condition."),
    )

    actual = mv_val._load_condition_pixels("s3://bucket/sample.JPG", (2, 3))

    assert actual is expected


@pytest.mark.L0
def test_load_multiview_val_condition_decodes_only_first_video_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = np.stack(
        [
            np.full((2, 3, 3), 11, dtype=np.uint8),
            np.full((2, 3, 3), 29, dtype=np.uint8),
        ]
    )  # [T,H,W,C]
    monkeypatch.setattr(mv_val.easy_io, "load", lambda path: (frames, {"fps": 10.0}))
    monkeypatch.setattr(
        mv_val,
        "_load_image_pixels",
        lambda path, size_hw: pytest.fail("Image loader must not be used for a video condition."),
    )

    path = "s3://example-bucket/clips/sample_c0.MP4"
    actual = mv_val._load_condition_pixels(path, (2, 3))

    assert actual.shape == (3, 1, 2, 3)
    assert actual.dtype == torch.uint8
    assert torch.all(actual == 11)


@pytest.mark.L0
def test_multiview_val_condition_cache_loads_once_and_returns_clones(monkeypatch: pytest.MonkeyPatch) -> None:
    load_calls: list[tuple[str, tuple[int, int]]] = []

    def fake_load_condition_pixels(path: str, size_hw: tuple[int, int]) -> torch.Tensor:
        load_calls.append((path, size_hw))
        return torch.full((3, 1, 2, 3), 17, dtype=torch.uint8)

    monkeypatch.setattr(mv_val, "_load_condition_pixels", fake_load_condition_pixels)
    callback = EveryNDrawMultiviewValSample(every_n=1, mode="i2v", resolution_hw=(2, 3), save_s3=False)
    record = MultiviewValRecord(
        name="same_video_two_views",
        prompt="prompt",
        views=[
            MultiviewValView(camera_key="cam_a", vision_path="same.mp4", gt_path="same.mp4"),
            MultiviewValView(camera_key="cam_b", vision_path="same.mp4", gt_path="same.mp4"),
        ],
    )

    first = callback._get_condition_frames(record, (2, 3))
    first[0].zero_()
    second = callback._get_condition_frames(record, (2, 3))

    assert load_calls == [("same.mp4", (2, 3))]
    assert torch.all(first[1] == 17)
    assert all(torch.all(frame == 17) for frame in second)
    assert first[0].data_ptr() != first[1].data_ptr()


@pytest.mark.L0
def test_view_completion_validation_indexes_are_stable_proper_subsets() -> None:
    first = mv_val._select_view_completion_indexes(record_name="sample-a", num_views=7, seed=17)
    repeat = mv_val._select_view_completion_indexes(record_name="sample-a", num_views=7, seed=17)
    other = mv_val._select_view_completion_indexes(record_name="sample-b", num_views=7, seed=17)

    assert first == repeat
    assert first == sorted(first)
    assert len(first) == 3
    assert len(set(first)) == 3
    assert all(0 <= index < 7 for index in first)
    assert other != first


@pytest.mark.L0
@pytest.mark.parametrize(("num_views", "expected_num_condition_views"), [(2, 1), (3, 2), (4, 3)])
def test_view_completion_validation_clamps_known_views_to_a_proper_subset(
    num_views: int,
    expected_num_condition_views: int,
) -> None:
    indexes = mv_val._select_view_completion_indexes(
        record_name="narrow-sample",
        num_views=num_views,
        seed=17,
        num_condition_views=3,
    )

    assert len(indexes) == expected_num_condition_views
    assert len(set(indexes)) == expected_num_condition_views
    assert all(0 <= index < num_views for index in indexes)


@pytest.mark.L0
def test_build_multiview_val_prompt_batch_view_completion_uses_full_known_videos() -> None:
    views = [
        MultiviewValView(
            camera_key=f"cam_{index}",
            vision_path=f"view_{index}.jpg",
            gt_path=f"view_{index}.mp4",
            control_path=f"control_{index}.mp4",
        )
        for index in range(7)
    ]
    record = MultiviewValRecord(name="sample", prompt="prompt", views=views)
    known_indexes = [0, 3, 5]
    condition_frames = [
        torch.full((3, 4, 2, 3), index + 1, dtype=torch.uint8) if index in known_indexes else None for index in range(7)
    ]  # list[[3,T,H,W] or None]
    control_frames = [torch.full((3, 4, 2, 3), 20 + index, dtype=torch.uint8) for index in range(7)]  # list[[3,T,H,W]]
    model = SimpleNamespace(input_caption_key="caption", input_video_key="video")

    batch = build_multiview_val_prompt_batch(
        record,
        model,
        mode="view_completion_wsm",
        condition_frames=condition_frames,
        control_frames=control_frames,
        condition_view_indexes=known_indexes,
        resolution_hw=(2, 3),
        num_video_frames_per_view=4,
        fps=10,
        device="cpu",
    )

    control_video, target_video = batch["video"]
    assert control_video.shape == (1, 3, 28, 2, 3)
    assert target_video.shape == (1, 3, 28, 2, 3)
    for view_index in range(7):
        view_slice = target_video[:, :, view_index * 4 : (view_index + 1) * 4]  # [B,C,T,H,W]
        expected = view_index + 1 if view_index in known_indexes else 128
        assert torch.all(view_slice == expected)
    plan = batch["sequence_plan"][0]
    assert plan.condition_frame_indexes_vision == []
    assert plan.condition_view_indexes_vision == known_indexes
    assert batch["num_vision_items_per_sample"] == [2]
    assert batch["control_weights"] == [[1.0]]


@pytest.mark.L0
def test_view_completion_validation_rejects_short_gt_video(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_load_video_pixels(
        path: str,
        size_hw: tuple[int, int],
        max_frames: int,
    ) -> torch.Tensor:
        del path, size_hw, max_frames
        return torch.zeros((3, 2, 1, 1), dtype=torch.uint8)  # [3,T,H,W]

    monkeypatch.setattr(mv_val, "_load_video_pixels", fake_load_video_pixels)
    callback = EveryNDrawMultiviewValSample(
        every_n=1,
        mode="view_completion_wsm",
        resolution_hw=(1, 1),
        num_video_frames_per_view=3,
        save_s3=False,
    )
    record = MultiviewValRecord(
        name="short-gt",
        prompt="prompt",
        views=[
            MultiviewValView(camera_key="cam_a", vision_path="a.jpg", gt_path="gt_a.mp4"),
        ],
    )

    with pytest.raises(ValueError, match="validation GT video is shorter than the requested clip"):
        callback._get_gt_frames(record, (1, 1))


@pytest.mark.L0
def test_build_multiview_val_prompt_batch_i2v_camera_major_layout() -> None:
    prompt = {
        "view_order": "The view captions are listed in the same order as the generated video views.",
        "num_views": 2,
        "views": [
            {"view_index": 0, "caption": "prompt a"},
            {"view_index": 1, "caption": "prompt b"},
        ],
    }
    record = MultiviewValRecord(
        name="sample",
        prompt=prompt,
        negative_prompt="negative",
        views=[
            MultiviewValView(camera_key="cam_a", vision_path="a.jpg"),
            MultiviewValView(camera_key="cam_b", vision_path="b.jpg"),
        ],
    )
    condition_frames = [
        torch.full((3, 1, 2, 3), 10, dtype=torch.uint8),  # [3,T,H,W]
        torch.full((3, 1, 2, 3), 20, dtype=torch.uint8),  # [3,T,H,W]
    ]
    model = SimpleNamespace(input_caption_key="ai_caption", input_video_key="video")

    batch = build_multiview_val_prompt_batch(
        record,
        model,
        mode="i2v",
        condition_frames=condition_frames,
        control_frames=None,
        resolution_hw=(2, 3),
        num_video_frames_per_view=3,
        fps=10,
        device="cpu",
    )

    target_video = batch["video"][0]  # [1,3,V*F,H,W]
    assert target_video.shape == (1, 3, 6, 2, 3)
    assert torch.all(target_video[:, :, :3] == 10)
    assert torch.all(target_video[:, :, 3:] == 20)
    assert batch["dataset_name"] == "video_data"
    assert batch["ai_caption"] == [prompt]
    assert batch["caption"] == [prompt]
    assert batch["neg_ai_caption"] == ["negative"]
    assert int(batch["num_frames"][0].item()) == 6
    assert int(batch["sample_n_views"][0].item()) == 2
    assert int(batch["num_video_frames_per_view"][0].item()) == 3
    assert batch["sequence_plan"][0].condition_frame_indexes_vision == [0]
    assert batch["sequence_plan"][0].share_vision_temporal_positions
    assert "num_vision_items_per_sample" not in batch

    two_pass_batch = build_multiview_val_prompt_batch(
        record,
        model,
        mode="i2v",
        condition_frames=condition_frames,
        control_frames=None,
        resolution_hw=(2, 3),
        num_video_frames_per_view=3,
        fps=10,
        device="cpu",
        use_two_pass_caption_format=True,
    )
    expected_two_pass_prompt = {
        **prompt,
        "repeated_view_caption_instruction": TWO_PASS_CAPTION_INSTRUCTION,
        "repeated_views": prompt["views"],
    }
    assert two_pass_batch["ai_caption"] == [expected_two_pass_prompt]
    assert two_pass_batch["caption"] == [expected_two_pass_prompt]


@pytest.mark.L0
def test_build_multiview_val_prompt_batch_matches_joint_inference_caption() -> None:
    camera_keys = MADS_CAMERAS[:2]
    record = MultiviewValRecord(
        name="sample",
        prompt=json.dumps(
            {
                "views": [
                    {"view_index": 0, "caption": "front caption"},
                    {"view_index": 1, "caption": "right caption"},
                ]
            }
        ),
        views=[MultiviewValView(camera_key=camera_key, vision_path=f"{camera_key}.jpg") for camera_key in camera_keys],
    )

    batch = build_multiview_val_prompt_batch(
        record,
        SimpleNamespace(input_caption_key="ai_caption", input_video_key="video"),
        mode="t2v_wsm",
        condition_frames=[],
        control_frames=[torch.zeros(3, 1, 2, 3, dtype=torch.uint8) for _ in camera_keys],  # [V][C,T,H,W]
        resolution_hw=(2, 3),
        num_video_frames_per_view=93,
        fps=10,
        device="cpu",
        use_inference_prompt_contract=True,
    )

    prompt = json.loads(batch["ai_caption"][0])
    assert prompt == {
        "views": [
            f"{DEFAULT_CAPTION_PREFIXES[camera_keys[0]]} front caption",
            f"{DEFAULT_CAPTION_PREFIXES[camera_keys[1]]} right caption",
        ],
        "duration": "9.3s",
        "fps": 10.0,
        "resolution": {"H": 2, "W": 3},
        "aspect_ratio": "16,9",
    }
    assert batch["caption"] == batch["ai_caption"]
    assert batch["system_prompt"] == mv_val._SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER


@pytest.mark.L0
def test_build_multiview_val_prompt_batch_matches_separate_view_inference_captions() -> None:
    camera_keys = MADS_CAMERAS[:2]
    record = MultiviewValRecord(
        name="sample",
        prompt={
            "views": [
                {"view_index": 0, "caption": "front caption"},
                {"view_index": 1, "caption": "right caption"},
            ]
        },
        views=[MultiviewValView(camera_key=camera_key, vision_path=f"{camera_key}.jpg") for camera_key in camera_keys],
    )

    batch = build_multiview_val_prompt_batch(
        record,
        SimpleNamespace(input_caption_key="ai_caption", input_video_key="video"),
        mode="t2v_wsm",
        condition_frames=[],
        control_frames=[torch.zeros(3, 1, 2, 3, dtype=torch.uint8) for _ in camera_keys],  # [V][C,T,H,W]
        resolution_hw=(2, 3),
        num_video_frames_per_view=93,
        fps=10,
        device="cpu",
        use_inference_prompt_contract=True,
        separate_view_text_tokenization=True,
    )

    rig_prefix = (
        "This multiview driving sequence contains time-aligned recordings from 2 vehicle-mounted cameras: "
        "front wide-angle camera (forward-facing, 120° FOV); "
        "right-side wide-angle camera (right-facing, 120° FOV)."
    )
    assert batch["ai_caption"] == [
        [
            f"{rig_prefix}\n\nThe description below is for the front wide-angle camera mounted on the vehicle. "
            "This camera is facing forward and has a 120° field of view:\n\nfront caption. "
            "The video is 9.3 seconds long and is of 10 FPS. This video is of 2x3 resolution.",
            f"{rig_prefix}\n\nThe description below is for the right-side wide-angle camera mounted on the vehicle. "
            "This camera is facing right and has a 120° field of view:\n\nright caption. "
            "The video is 9.3 seconds long and is of 10 FPS. This video is of 2x3 resolution.",
        ]
    ]
    assert batch["caption"] == batch["ai_caption"]
    assert batch["system_prompt"] == mv_val._SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER


@pytest.mark.L0
def test_build_multiview_val_prompt_batch_t2v_uses_unconditioned_camera_major_layout() -> None:
    record = MultiviewValRecord(
        name="sample",
        prompt="prompt",
        views=[
            MultiviewValView(camera_key="cam_a", vision_path="a.jpg"),
            MultiviewValView(camera_key="cam_b", vision_path="b.jpg"),
        ],
    )
    model = SimpleNamespace(input_caption_key="caption", input_video_key="video")

    batch = build_multiview_val_prompt_batch(
        record,
        model,
        mode="t2v",
        condition_frames=[],
        control_frames=None,
        resolution_hw=(2, 3),
        num_video_frames_per_view=3,
        fps=10,
        device="cpu",
    )

    target_video = batch["video"][0]  # [1,3,V*F,H,W]
    assert target_video.shape == (1, 3, 6, 2, 3)
    assert torch.all(target_video == 128)
    assert batch["dataset_name"] == "video_data"
    assert batch["caption"] == ["prompt"]
    assert batch["sequence_plan"][0].condition_frame_indexes_vision == []
    assert "num_vision_items_per_sample" not in batch
    assert "control_weights" not in batch


@pytest.mark.L0
def test_build_multiview_val_prompt_batch_i2v_wsm_packs_two_vision_items() -> None:
    record = MultiviewValRecord(
        name="sample",
        prompt="prompt",
        views=[
            MultiviewValView(camera_key="cam_a", vision_path="a.jpg", control_path="a.mp4"),
            MultiviewValView(camera_key="cam_b", vision_path="b.jpg", control_path="b.mp4"),
        ],
    )
    condition_frames = [
        torch.full((3, 1, 2, 3), 10, dtype=torch.uint8),  # [3,T,H,W]
        torch.full((3, 1, 2, 3), 20, dtype=torch.uint8),  # [3,T,H,W]
    ]
    control_frames = [
        torch.stack(
            [
                torch.full((3, 2, 3), 30, dtype=torch.uint8),  # [3,H,W]
                torch.full((3, 2, 3), 31, dtype=torch.uint8),  # [3,H,W]
            ],
            dim=1,
        ),  # [3,T,H,W]
        torch.stack(
            [
                torch.full((3, 2, 3), 40, dtype=torch.uint8),  # [3,H,W]
                torch.full((3, 2, 3), 41, dtype=torch.uint8),  # [3,H,W]
            ],
            dim=1,
        ),  # [3,T,H,W]
    ]
    model = SimpleNamespace(input_caption_key="caption", input_video_key="video")

    batch = build_multiview_val_prompt_batch(
        record,
        model,
        mode="i2v_wsm",
        condition_frames=condition_frames,
        control_frames=control_frames,
        resolution_hw=(2, 3),
        num_video_frames_per_view=3,
        fps=10,
        device="cpu",
    )

    control_video, target_video = batch["video"]
    assert control_video.shape == (1, 3, 6, 2, 3)
    assert target_video.shape == (1, 3, 6, 2, 3)
    assert torch.all(control_video[:, :, 0] == 30)
    assert torch.all(control_video[:, :, 1] == 31)
    assert torch.all(control_video[:, :, 2] == 31)
    assert torch.all(control_video[:, :, 3] == 40)
    assert torch.all(control_video[:, :, 4] == 41)
    assert torch.all(control_video[:, :, 5] == 41)
    assert batch["dataset_name"] == "video_transfer"
    assert batch["num_vision_items_per_sample"] == [2]
    assert batch["control_weights"] == [[1.0]]
    assert isinstance(batch["system_prompt"], str)


@pytest.mark.L0
def test_build_multiview_val_prompt_batch_t2v_wsm_packs_control_without_condition() -> None:
    record = MultiviewValRecord(
        name="sample",
        prompt="prompt",
        views=[
            MultiviewValView(camera_key="cam_a", vision_path="a.jpg", control_path="a.mp4"),
            MultiviewValView(camera_key="cam_b", vision_path="b.jpg", control_path="b.mp4"),
        ],
    )
    control_frames = [
        torch.full((3, 2, 2, 3), 30, dtype=torch.uint8),  # [3,T,H,W]
        torch.full((3, 2, 2, 3), 40, dtype=torch.uint8),  # [3,T,H,W]
    ]
    model = SimpleNamespace(input_caption_key="caption", input_video_key="video")

    batch = build_multiview_val_prompt_batch(
        record,
        model,
        mode="t2v_wsm",
        condition_frames=[],
        control_frames=control_frames,
        resolution_hw=(2, 3),
        num_video_frames_per_view=3,
        fps=10,
        device="cpu",
    )

    control_video, target_video = batch["video"]
    assert control_video.shape == (1, 3, 6, 2, 3)
    assert target_video.shape == (1, 3, 6, 2, 3)
    assert torch.all(control_video[:, :, :3] == 30)
    assert torch.all(control_video[:, :, 3:] == 40)
    assert torch.all(target_video == 128)
    assert batch["dataset_name"] == "video_transfer"
    assert batch["sequence_plan"][0].condition_frame_indexes_vision == []
    assert batch["num_vision_items_per_sample"] == [2]
    assert batch["control_weights"] == [[1.0]]
    assert isinstance(batch["system_prompt"], str)


@pytest.mark.L0
@pytest.mark.parametrize(
    ("mode", "condition_row_label"),
    [
        ("i2v_wsm", "1st fr cond"),
        ("view_completion_wsm", "known RGB mask"),
    ],
)
def test_multiview_val_callback_generates_decodes_and_saves_conditioned_wsm(
    monkeypatch: pytest.MonkeyPatch,
    mode: mv_val.MultiviewValMode,
    condition_row_label: str,
) -> None:
    class FakeModel:
        input_caption_key = "caption"
        input_video_key = "video"
        tensor_kwargs = {"device": "cpu"}

        def __init__(self) -> None:
            self.config = SimpleNamespace(ema=SimpleNamespace(enabled=False), resolution="480")
            self.generate_batches: list[dict[str, Any]] = []
            self.has_negative_prompts: list[bool] = []
            self.decode_input_frames: list[int] = []

        def generate_samples_from_batch(
            self,
            data_batch: dict[str, Any],
            guidance: float,
            n_sample: int,
            num_steps: int,
            has_negative_prompt: bool,
            seed: list[int],
        ) -> dict[str, list[torch.Tensor]]:
            self.generate_batches.append(data_batch)
            self.has_negative_prompts.append(has_negative_prompt)
            generated_latent = torch.tensor([1.0, -1.0]).reshape(1, 1, 2, 1, 1)  # [1,C,V*T_latent,H,W]
            return {"vision": [generated_latent]}

        def decode(self, tensor: torch.Tensor) -> torch.Tensor:  # tensor: [1,C,T,H,W], returns [1,3,F,H,W]
            self.decode_input_frames.append(int(tensor.shape[2]))
            value = tensor[:, :, :1]  # [1,C,1,H,W]
            return value.expand(-1, 3, 3, -1, -1).clone()  # [1,3,F,H,W]

    monkeypatch.setattr(
        mv_val,
        "_load_image_pixels",
        lambda path, size_hw: torch.full((3, 1, 1, 1), 10, dtype=torch.uint8),  # [3,T,H,W]
    )
    monkeypatch.setattr(
        mv_val,
        "_load_video_pixels",
        lambda path, size_hw, max_frames: torch.full((3, 3, 1, 1), 20, dtype=torch.uint8),  # [3,T,H,W]
    )

    saved: list[dict[str, Any]] = []

    def fake_run_save_multiview(
        rows: list[torch.Tensor],
        row_labels: list[str],
        base_fp_wo_ext: str,
        wandb_clip_preview: str = "grid",
    ) -> dict[str, str]:
        saved.append(
            {
                "rows": rows,
                "row_labels": row_labels,
                "base_fp_wo_ext": base_fp_wo_ext,
                "wandb_clip_preview": wandb_clip_preview,
            }
        )
        return {"frame_first": "/tmp/frame_first.jpg"}

    callback = EveryNDrawMultiviewValSample(
        every_n=1,
        mode=mode,
        resolution_hw=(1, 1),
        num_video_frames_per_view=3,
        guidance=[3.0],
        save_s3=False,
        view_completion_num_condition_views=1,
    )
    callback.rank = 0
    callback.data_parallel_id = 0
    callback.local_dir = "/tmp/multiview_val_sample_test"
    callback.val_records = [
        MultiviewValRecord(
            name="sample",
            prompt="prompt",
            negative_prompt="negative",
            views=[
                MultiviewValView(camera_key="cam_a", vision_path="a.jpg", gt_path="gt_a.mp4", control_path="a.mp4"),
                MultiviewValView(camera_key="cam_b", vision_path="b.jpg", gt_path="gt_b.mp4", control_path="b.mp4"),
            ],
        )
    ]
    monkeypatch.setattr(callback, "_run_save_labeled_multiview_rows", fake_run_save_multiview)
    model = FakeModel()

    callback.trainer = SimpleNamespace(executor=model)
    media = callback.sample_val_prompts(
        trainer=callback.trainer,
        model=model,
        data_batch={},
        output_batch=None,
        loss=None,
        iteration=7,
    )

    assert media == {"val_00_sample": {"frame_first": "/tmp/frame_first.jpg"}}
    assert len(model.generate_batches) == 1
    assert model.generate_batches[0]["num_vision_items_per_sample"] == [2]
    assert model.generate_batches[0]["control_weights"] == [[1.0]]
    assert model.generate_batches[0]["neg_caption"] == ["negative"]
    assert model.has_negative_prompts == [False]
    assert model.decode_input_frames == [1, 1]
    assert len(saved) == 1
    assert saved[0]["row_labels"] == ["control", "GT", condition_row_label, "gen"]
    assert saved[0]["wandb_clip_preview"] == "frames"
    assert len(saved[0]["rows"]) == 4
    assert all(row.shape == (2, 3, 3, 1, 1) for row in saved[0]["rows"])


@pytest.mark.L0
def test_fixed_multiview_artifacts_use_stable_seed_split_path_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    callback = EveryNDrawMultiviewValSample(
        every_n=1,
        mode="i2v",
        num_video_frames_per_view=1,
        guidance=[3.0],
        save_s3=True,
        fixed_seed_base=17,
        artifact_program="dreams_auto_480p_11view",
        artifact_run_name="run_a",
        artifact_split="train",
    )
    callback.rank = 0
    callback.data_parallel_id = 0
    callback.is_replica_leader = True
    callback.manifest_sha256 = "a" * 64
    record = MultiviewValRecord(
        name="display_name",
        sample_id="sample-123",
        clip_id="clip-123",
        prompt="prompt",
        views=[MultiviewValView(camera_key="cam_a", vision_path="a.jpg", gt_path="gt_a.mp4")],
    )
    generated_seeds: list[int] = []

    def fake_generate(
        model: Any,
        prompt_batch: dict[str, Any],
        *,
        guidance: float,
        has_negative_prompt: bool,
        seed: int,
    ) -> torch.Tensor:
        generated_seeds.append(seed)
        return torch.zeros(1, 1, 1, 1, 1)  # [B,C,T,H,W]

    saved_paths: list[str] = []

    def fake_save(
        rows: list[torch.Tensor],
        row_labels: list[str],
        base_fp_wo_ext: str,
        wandb_clip_preview: str = "grid",
    ) -> dict[str, str]:
        saved_paths.append(base_fp_wo_ext)
        return {"frame_first": "/tmp/frame_first.jpg"}

    metadata_calls: list[tuple[dict[str, Any], str]] = []

    def fake_dump(payload: dict[str, Any], path: str, **kwargs: Any) -> None:
        metadata_calls.append((payload, path))

    monkeypatch.setattr(callback, "_generate_vision_sample", fake_generate)
    monkeypatch.setattr(
        callback,
        "_get_gt_frames",
        lambda record, size_hw: [torch.zeros(3, 1, 1, 1)],  # [C,T,H,W]
    )
    monkeypatch.setattr(
        mv_val,
        "_decode_transfer_display_row",
        lambda model, latent, prompt_batch, metadata: torch.zeros(1, 3, 1, 1, 1),  # [V,C,T,H,W]
    )
    monkeypatch.setattr(callback, "_run_save_labeled_multiview_rows", fake_save)
    monkeypatch.setattr(callback, "_barrier_after_transfer_materialize", lambda: None)
    monkeypatch.setattr(mv_val.easy_io, "dump", fake_dump)
    prompt_batch = {"video": [torch.zeros(1, 3, 1, 1, 1)]}  # [B,C,T,H,W]

    for iteration in (7, 250):
        callback._sample_one_record(
            model=SimpleNamespace(),
            record=record,
            prompt_batch=prompt_batch,
            iteration=iteration,
            record_index=0,
            tag="reg",
        )

    assert generated_seeds == [17, 17]
    assert saved_paths == [
        "dreams_auto_480p_11view/run_a/train/sample-123/step_00000007/comparison",
        "dreams_auto_480p_11view/run_a/train/sample-123/step_00000250/comparison",
    ]
    assert [path for _, path in metadata_calls] == [
        "s3://rundir/EveryNDrawMultiviewValSample/"
        "dreams_auto_480p_11view/run_a/train/sample-123/step_00000007/metadata.json",
        "s3://rundir/EveryNDrawMultiviewValSample/"
        "dreams_auto_480p_11view/run_a/train/sample-123/step_00000250/metadata.json",
    ]
    first_metadata = metadata_calls[0][0]
    assert first_metadata["split"] == "train"
    assert first_metadata["sample_id"] == "sample-123"
    assert first_metadata["manifest_sample_id"] == "sample-123"
    assert first_metadata["clip_id"] == "clip-123"
    assert first_metadata["manifest_sha256"] == "a" * 64
    assert first_metadata["seeds"] == [17]
    assert first_metadata["comparison_artifact"].endswith("step_00000007/comparison.jpg")


@pytest.mark.L0
def test_fixed_multiview_media_key_includes_explicit_split(monkeypatch: pytest.MonkeyPatch) -> None:
    callback = EveryNDrawMultiviewValSample(
        every_n=1,
        mode="i2v",
        save_s3=False,
        artifact_program="dreams_auto_480p_11view",
        artifact_run_name="run_a",
        artifact_split="train",
    )
    callback.val_records = [
        MultiviewValRecord(
            name="display_name",
            sample_id="sample-123",
            prompt="prompt",
            views=[MultiviewValView(camera_key="cam_a", vision_path="a.jpg")],
        )
    ]
    monkeypatch.setattr(callback, "_make_prompt_batch", lambda record, model: {})
    monkeypatch.setattr(
        callback,
        "_sample_one_record",
        lambda model, record, prompt_batch, **kwargs: {"frame_first": "/tmp/frame_first.jpg"},
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    media = callback.sample_val_prompts(
        trainer=None,
        model=SimpleNamespace(),
        data_batch={},
        output_batch=None,
        loss=None,
        iteration=7,
    )

    assert media == {"train_00_sample_123": {"frame_first": "/tmp/frame_first.jpg"}}


@pytest.mark.L0
@pytest.mark.parametrize(
    ("artifact_split", "record_key", "caption_split"),
    [
        (None, "val_00_sample", "val"),
        ("validation", "validation_00_sample-123", "validation"),
    ],
)
def test_multiview_val_callback_logs_wandb_at_monotonic_step(
    monkeypatch: pytest.MonkeyPatch,
    artifact_split: str | None,
    record_key: str,
    caption_split: str,
) -> None:
    artifact_kwargs: dict[str, Any] = {}
    if artifact_split is not None:
        artifact_kwargs = {
            "artifact_program": "dreams_auto_480p_11view",
            "artifact_run_name": "run_a",
            "artifact_split": artifact_split,
        }
    callback = EveryNDrawMultiviewValSample(
        every_n=1,
        mode="i2v_wsm",
        resolution_hw=(1, 1),
        num_video_frames_per_view=3,
        guidance=[3.0],
        save_s3=False,
        **artifact_kwargs,
    )
    monkeypatch.setattr(
        callback,
        "sample_val_prompts",
        lambda trainer, model, data_batch, output_batch, loss, iteration: {
            record_key: {"frame_first": "/tmp/frame_first.jpg"}
        },
    )
    monkeypatch.setattr(mv_val.distributed, "is_rank0", lambda: True)
    monkeypatch.setattr(mv_val.wandb, "run", SimpleNamespace(step=7), raising=False)

    def fake_add_wandb_media(
        info: dict[str, Any],
        key_prefix: str,
        media: Any,
        caption: str,
    ) -> None:
        info[f"{key_prefix}_frame_first"] = (media["frame_first"], caption)

    logged: list[dict[str, Any]] = []

    def fake_wandb_log(info: dict[str, Any], step: int | None = None) -> None:
        logged.append({"info": dict(info), "step": step})

    monkeypatch.setattr(mv_val, "_add_wandb_media", fake_add_wandb_media)
    monkeypatch.setattr(mv_val.wandb, "log", fake_wandb_log)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    callback.every_n_impl(
        trainer=SimpleNamespace(sample_counter=123),
        model=SimpleNamespace(),
        data_batch={},
        output_batch=None,
        loss=None,
        iteration=5,
    )

    assert len(logged) == 1
    assert logged[0]["step"] == 7
    assert logged[0]["info"]["trainer/global_step"] == 5
    assert logged[0]["info"]["sample_counter"] == 123
    assert logged[0]["info"][f"EveryNDrawMultiviewValSample/reg_{record_key}_frame_first"] == (
        "/tmp/frame_first.jpg",
        f"123, fixed multiview i2v_wsm {caption_split}",
    )

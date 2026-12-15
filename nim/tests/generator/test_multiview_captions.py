# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Explicit camera captions, negative prompts, and measured LiDAR contracts."""

from types import SimpleNamespace
from typing import get_args

import pytest
from cosmos3_serving.generator import multiview
from cosmos3_serving.generator.api.mapping import _scratch_requirement
from cosmos3_serving.generator.media import MAX_VIDEO_INPUT_BYTES, MediaValidationError
from cosmos3_serving.generator.schemas import MULTIVIEW_CAMERA_KEYS
from cosmos3_serving.generator.schemas.multiview import MultiviewLidarParams, MultiviewView
from cosmos3_serving.generator.schemas.shapes import MAX_IMAGE_INPUT_BYTES, MAX_LIDAR_INPUT_BYTES
from pydantic import ValidationError


@pytest.mark.parametrize("caption", [None, "", "   "])
def test_caption_is_required_without_fallback(caption):
    values = {"camera_key": MULTIVIEW_CAMERA_KEYS[0], "control": "ctl"}
    if caption is not None:
        values["prompt"] = caption
    with pytest.raises(ValidationError):
        MultiviewView.model_validate(values)


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_lidar_sweep_count_is_positive_integer(count):
    with pytest.raises(ValidationError):
        MultiviewLidarParams(control="ctl", condition="measured", num_conditional_sweeps=count)


def test_lidar_condition_is_optional_but_required_for_count():
    assert MultiviewLidarParams(control="ctl").condition is None
    with pytest.raises(ValidationError, match="requires condition"):
        MultiviewLidarParams(control="ctl", num_conditional_sweeps=1)


def _staging_request(negative_prompt):
    views = [
        SimpleNamespace(camera_key=key, prompt="Explicit camera caption", control="ctl", vision=None)
        for key in MULTIVIEW_CAMERA_KEYS[:2]
    ]
    return SimpleNamespace(
        prompt="A road",
        negative_prompt=negative_prompt,
        model_mode="text2video",
        num_frames=93,
        fps=30.0,
        resolution="480",
        multiview=SimpleNamespace(views=views, output_modality="camera", per_view_negative_prompt=negative_prompt),
    )


def _build(monkeypatch, request):
    monkeypatch.setattr(
        multiview,
        "decode_media_input",
        lambda *_, filename, **__: SimpleNamespace(path=f"/tmp/{filename}"),
    )
    monkeypatch.setattr(multiview, "probe_video", lambda path: None)
    monkeypatch.setattr(multiview, "_require_multiview_control_video", lambda *_, **__: None)
    monkeypatch.setattr(multiview, "validate_multiview_lidar", lambda *_, **__: None)
    monkeypatch.setattr(multiview, "multiview_lidar_sweeps", lambda *_: 31)
    return multiview.build_multiview_extra_args(
        request,
        request_dir="/tmp",
        allow_url_input=False,
        max_image_input_bytes=1,
        max_video_input_bytes=1,
        max_lidar_input_bytes=1,
    )


def test_negative_prompt_is_forwarded_per_view(monkeypatch):
    extra_args = _build(monkeypatch, _staging_request("blurry"))

    assert extra_args["per_view_negative_prompt"] == "blurry"


def test_empty_negative_prompt_is_forwarded(monkeypatch):
    extra_args = _build(monkeypatch, _staging_request(""))

    assert extra_args["per_view_negative_prompt"] == ""


@pytest.mark.parametrize("count", [None, 2])
def test_measured_lidar_staged_separately(monkeypatch, count):
    request = _staging_request("")
    request.multiview.output_modality = "camera_lidar"
    request.multiview.lidar = MultiviewLidarParams(
        control="map", condition="measured", num_conditional_sweeps=count,
    )
    args = _build(monkeypatch, request)
    assert args["lidar"]["control_path"] == "/tmp/multiview_lidar_control.safetensors"
    assert args["lidar"]["condition_path"] == "/tmp/multiview_lidar_condition.safetensors"
    assert args["lidar"].get("num_conditional_sweeps") == count
    assert ("num_conditional_sweeps" in args["lidar"]) == (count is not None)
    assert all(v["prompt"] == "Explicit camera caption" for v in args["multiview"]["views"])


@pytest.mark.parametrize("count", [31, 40])
def test_conditioning_every_sweep_rejected(monkeypatch, count):
    request = _staging_request("")
    request.multiview.output_modality = "camera_lidar"
    request.multiview.lidar = MultiviewLidarParams(
        control="map", condition="measured", num_conditional_sweeps=count,
    )
    with pytest.raises(ValueError, match="must leave at least one of this request's 31 LiDAR sweeps"):
        _build(monkeypatch, request)


def _write_lidar(path, frames=None, *, header=None, sweeps=2):
    import json
    import struct

    import numpy as np

    if frames is None:
        frames = np.zeros((3, sweeps, 128, 1800), dtype="<f4")
        frames[2, :, ::2] = 1.0
    data = np.ascontiguousarray(frames, dtype="<f4").tobytes()
    if header is None:
        header = {"frames": {"dtype": "F32", "shape": list(frames.shape), "data_offsets": [0, len(data)]}}
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    return str(path)


def _lidar_header(**updates):
    info = {"dtype": "F32", "shape": [3, 2, 128, 1800], "data_offsets": [0, 3 * 2 * 128 * 1800 * 4]}
    info.update(updates)
    return info


def test_lidar_validation_accepts_contract(tmp_path):
    multiview.validate_multiview_lidar(_write_lidar(tmp_path / "ok.safetensors"), label="lidar", min_sweeps=2)


@pytest.mark.parametrize(
    ("header", "match"),
    [
        ({"samples": _lidar_header()}, "exactly one tensor named 'frames'"),
        ({"frames": _lidar_header(), "extra": _lidar_header()}, "exactly one tensor named 'frames'"),
        ({"frames": _lidar_header(dtype="F16")}, "must be F32; got 'F16'"),
        ({"frames": _lidar_header(shape=[2, 2, 128, 1800])}, r"must have shape \[3, sweeps, 128, 1800\]"),
        ({"frames": _lidar_header(shape=[3, 2, 64, 1800])}, r"must have shape \[3, sweeps, 128, 1800\]"),
        ({"frames": _lidar_header(shape=[3, 1, 128, 1800])}, "has 1 LiDAR sweeps; this request requires at least 2"),
        ({"frames": _lidar_header(data_offsets=[0, 4])}, "does not match its declared F32 shape"),
    ],
)
def test_lidar_validation_rejects_malformed_header(tmp_path, header, match):

    path = _write_lidar(tmp_path / "bad.safetensors", header=header)
    with pytest.raises(MediaValidationError, match=match):
        multiview.validate_multiview_lidar(path, label="lidar", min_sweeps=2)


@pytest.mark.parametrize(
    ("channel", "value", "match"),
    [
        (0, float("nan"), "range values must be finite"),
        (1, float("inf"), "intensity values must be finite"),
        (0, -1.0, "range values must be non-negative"),
        (1, 1.5, r"intensity values must be in \[0, 1\]"),
        (1, -0.1, r"intensity values must be in \[0, 1\]"),
        (2, 1.5, r"validity values must be in \[0, 1\]"),
        (2, -0.1, r"validity values must be in \[0, 1\]"),
    ],
)
def test_lidar_validation_rejects_invalid_values(tmp_path, channel, value, match):
    import numpy as np


    frames = np.zeros((3, 2, 128, 1800), dtype="<f4")
    frames[channel, 1, 5, 7] = value
    path = _write_lidar(tmp_path / "bad.safetensors", frames)
    with pytest.raises(MediaValidationError, match=match):
        multiview.validate_multiview_lidar(path, label="lidar", min_sweeps=2)


def test_lidar_validation_checks_only_required_sweeps(tmp_path):
    import numpy as np


    frames = np.zeros((3, 3, 128, 1800), dtype="<f4")
    frames[2, :2] = 0.5
    frames[0, 2, 0, 0] = float("nan")
    path = _write_lidar(tmp_path / "lidar.safetensors", frames)
    multiview.validate_multiview_lidar(path, label="lidar", min_sweeps=2)
    with pytest.raises(MediaValidationError, match="range values must be finite"):
        multiview.validate_multiview_lidar(path, label="lidar", min_sweeps=3)


def test_lidar_validation_rejects_truncated_file(tmp_path):

    path = tmp_path / "short.safetensors"
    path.write_bytes(b"\x01")
    with pytest.raises(MediaValidationError, match="not a safetensors file"):
        multiview.validate_multiview_lidar(str(path), label="lidar", min_sweeps=1)
    path.write_bytes((10**6).to_bytes(8, "little") + b"{}")
    with pytest.raises(MediaValidationError, match="invalid safetensors header length"):
        multiview.validate_multiview_lidar(str(path), label="lidar", min_sweeps=1)


@pytest.mark.parametrize("caption", ['{"caption": "road"}', "Follow the WSM", "camera_view front"])
def test_caption_rejects_runtime_templates(caption):
    with pytest.raises(ValidationError):
        MultiviewView(camera_key=MULTIVIEW_CAMERA_KEYS[0], control="ctl", prompt=caption)


@pytest.mark.parametrize(
    ("caption", "found"),
    [
        ("A road. Follow the WSM control.", "'follow the wsm'"),
        ("camera_view front, a road", "'camera_view'"),
        (f"A road seen by {MULTIVIEW_CAMERA_KEYS[3]}", repr(MULTIVIEW_CAMERA_KEYS[3])),
    ],
)
def test_caption_rejection_names_the_reserved_text(caption, found):
    with pytest.raises(ValidationError) as error:
        MultiviewView(camera_key=MULTIVIEW_CAMERA_KEYS[0], control="ctl", prompt=caption)
    assert f"found {found}" in str(error.value)


def test_modality_constants_follow_their_types():
    from cosmos3_serving.generator.schemas.multiview import (
        MULTIVIEW_CONTROL_MODALITY,
        MULTIVIEW_OUTPUT_MODALITIES,
        MultiviewControlModality,
        MultiviewOutputModality,
    )

    assert (MULTIVIEW_CONTROL_MODALITY,) == get_args(MultiviewControlModality) == ("wsm",)
    assert MULTIVIEW_OUTPUT_MODALITIES == get_args(MultiviewOutputModality) == ("camera", "camera_lidar")


def test_negative_is_explicit_and_shared_negative_rejected():
    from cosmos3_serving.generator.schemas import MultiviewCosmos3Request
    payload = {
        "model_mode": "text2video",
        "multiview": {"views": [{"camera_key": MULTIVIEW_CAMERA_KEYS[0], "control": "ctl", "prompt": "Road"}]},
    }
    with pytest.raises(ValidationError, match="per_view_negative_prompt"):
        MultiviewCosmos3Request.model_validate(payload)
    payload["multiview"]["per_view_negative_prompt"] = ""
    assert MultiviewCosmos3Request.model_validate(payload).root.multiview.per_view_negative_prompt == ""
    for negative in ("", "blurry", None):
        payload["negative_prompt"] = negative
        with pytest.raises(ValidationError, match="rejects negative_prompt"):
            MultiviewCosmos3Request.model_validate(payload)


@pytest.mark.parametrize("mode", ["text2video", "image2video"])
@pytest.mark.parametrize("prompt", ["Shared text cannot supply a camera caption", "", None])
def test_shared_prompt_rejected(mode, prompt):
    from cosmos3_serving.generator.schemas import MultiviewCosmos3Request
    view = {"camera_key": MULTIVIEW_CAMERA_KEYS[0], "control": "ctl", "prompt": "Road"}
    if mode != "text2video":
        view["vision"] = "media"
    with pytest.raises(ValidationError, match="rejects prompt"):
        MultiviewCosmos3Request.model_validate({
            "model_mode": mode, "prompt": prompt,
            "multiview": {"per_view_negative_prompt": "", "views": [view]},
        })


def test_multiview_does_not_require_a_shared_prompt():
    from cosmos3_serving.generator.schemas import MultiviewCosmos3Request
    request = MultiviewCosmos3Request.model_validate({
        "model_mode": "text2video",
        "multiview": {"per_view_negative_prompt": "", "views": [
            {"camera_key": MULTIVIEW_CAMERA_KEYS[0], "control": "ctl", "prompt": "Road"},
        ]},
    }).root
    assert request.multiview.views[0].prompt == "Road"
    assert request.prompt == ""


def test_measured_lidar_reserves_a_second_input_buffer():
    request = _staging_request("")
    request.multiview.output_modality = "camera_lidar"
    request.multiview.lidar = MultiviewLidarParams(control="map")
    without = _scratch_requirement(request)
    request.multiview.lidar.condition = "measured"
    assert _scratch_requirement(request) - without == MAX_LIDAR_INPUT_BYTES


def test_multiview_video2video_rejected():
    from cosmos3_serving.generator.schemas import MultiviewCosmos3Request
    with pytest.raises(ValidationError, match="'text2video', 'image2video'"):
        MultiviewCosmos3Request.model_validate({
            "model_mode": "video2video",
            "multiview": {"per_view_negative_prompt": "", "views": [
                {"camera_key": MULTIVIEW_CAMERA_KEYS[0], "control": "ctl", "vision": "media", "prompt": "Road"},
            ]},
        })


def test_multiview_image2video_reserves_the_larger_of_video_and_image_per_view():
    request = _staging_request("")
    video_only = _scratch_requirement(request)
    request.model_mode = "image2video"
    extra = _scratch_requirement(request) - video_only
    assert extra == len(request.multiview.views) * max(MAX_IMAGE_INPUT_BYTES, MAX_VIDEO_INPUT_BYTES)
    assert extra >= len(request.multiview.views) * MAX_VIDEO_INPUT_BYTES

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

"""Multiview request admission (RF-032-MV MV2b): the D20 allowlist, the route-worded refusals and the D21 validator restore.

The refusals are declared narrowings -- legacy supports every one of them (multiview_plan.md §0e, §7 D3) -- so the nodes pin
the route's own messages; what legacy refuses itself keeps legacy's message (``omni_requests._validate_multiview_options``).
The defaults-key guard (legacy ``args.py:2330-2331``, MV2a-review R6) is pinned as well.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.inference.preprocessing import (
    multiview_captions,
    multiview_requests,
    omni_requests,
)
from cosmos_framework.inference.preprocessing.control_requests import TRANSFER_REQUEST_FIELDS
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, OmniSampleOverrides
from cosmos_framework.inference.preprocessing.omni_requests_legacy_fields_test import _model_config

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

CAMERAS = ("camera_cross_left_120fov", "camera_front_wide_120fov")


def _views(
    tmp_path: Path, *, control: bool = True, vision: tuple[bool, ...] | None = None, **sidecars: Any
) -> list[dict[str, Any]]:
    views = []
    for index, camera in enumerate(CAMERAS):
        view: dict[str, Any] = {"camera_key": camera}
        if control:
            path = tmp_path / f"control_{index}.mp4"
            path.write_bytes(b"x")
            view["control_path"] = str(path)
        if vision is not None and vision[index]:
            path = tmp_path / f"vision_{index}.mp4"
            path.write_bytes(b"x")
            view["vision_path"] = str(path)
        for key, value in sidecars.items():
            if value == "FILE":
                path = tmp_path / f"{key}_{index}.bin"
                path.write_bytes(b"x")
                value = str(path)
            view[key] = value
        views.append(view)
    return views


def _request(
    tmp_path: Path, *, views: list[dict[str, Any]], block: dict[str, Any] | None = None, **fields: Any
) -> OmniSampleOverrides:
    return OmniSampleOverrides(
        name="mv",
        output_dir=tmp_path / "mv",
        prompt="A multi-camera driving scene.",
        multiview={"views": views, **(block or {})},
        **fields,
    )


def _asset(tmp_path: Path, name: str) -> str:
    path = tmp_path / name
    path.write_bytes(b"x")
    return str(path)


# --- D20 allowlist -------------------------------------------------------------------------------------------------------


def test_multiview_request_fields_include_output_fps_and_are_disjoint_from_transfer_fields() -> None:
    assert multiview_requests.MULTIVIEW_REQUEST_FIELDS == frozenset(
        {"multiview", "output_fps", "per_view_negative_prompt"}
    )
    assert not multiview_requests.MULTIVIEW_REQUEST_FIELDS & TRANSFER_REQUEST_FIELDS
    # wsm / control_guidance* / num_video_frames_per_chunk / num_conditional_frames are T1's lines (plan §7 D20), no duplicate
    for name in (
        "wsm",
        "control_guidance",
        "control_guidance_interval",
        "num_video_frames_per_chunk",
        "num_conditional_frames",
    ):
        assert name in TRANSFER_REQUEST_FIELDS and name not in multiview_requests.MULTIVIEW_REQUEST_FIELDS


# --- route-worded refusals (declared narrowings) --------------------------------------------------------------------------


def test_a_camera_only_transfer_request_passes_and_a_request_without_multiview_is_a_no_op(tmp_path: Path) -> None:
    multiview_requests.validate_multiview_request(_request(tmp_path, views=_views(tmp_path), wsm={}))
    multiview_requests.validate_multiview_request(
        _request(tmp_path, views=_views(tmp_path, vision=(True, True)), wsm={}, block={"load_caption_from_data": True})
    )
    single_view = OmniSampleOverrides(name="t2v", output_dir=tmp_path / "t2v", prompt="A red cube.", num_frames=17)
    assert single_view.multiview is None
    multiview_requests.validate_multiview_request(single_view)


def test_view_completion_is_admitted_and_legacys_own_rules_keep_their_message(tmp_path: Path) -> None:
    """A1 (2026-11-02; this node pinned the RF-032-MV D3 refusal): mixed per-view ``vision_path`` passes admission; the
    request layer's legacy body (args.py:893-897) still refuses completion without controls or without exactly one hint."""
    request = _request(tmp_path, views=_views(tmp_path, vision=(True, False)), wsm={})
    assert request.multiview is not None and request.multiview.is_view_completion
    multiview_requests.validate_multiview_request(request)
    sample = request.build_sample(model_config=_model_config())
    assert sample.model_mode == ModelMode.VIDEO2VIDEO and sample.condition_frame_indexes_vision == []
    with pytest.raises(ValueError, match="view completion without exactly one transfer hint"):
        _request(tmp_path, views=_views(tmp_path, vision=(True, False))).build_sample(model_config=_model_config())
    with pytest.raises(ValueError, match="view completion without control_path for every view"):
        _request(tmp_path, views=_views(tmp_path, control=False, vision=(True, False)), wsm={}).build_sample(
            model_config=_model_config()
        )


def test_multi_chunk_caption_inference_is_admitted_since_a2(tmp_path: Path) -> None:
    """RF-032-4 A2 (section 42.2) lifted the D3 narrowing this node used to pin: a ``use_first_chunk_only=false`` caption request
    passes the route refusals (the bidirectional path stitches every chunk, ``pipelines/multiview_chunking``); a prompt-driven
    request keeps the flag inert as legacy does (inference.py:3822 reads it on the caption path only). The autoregressive arm's
    own refusal lives in ``multiview_ar_requests``."""
    chunked = _request(
        tmp_path, views=_views(tmp_path), wsm={}, block={"load_caption_from_data": True, "use_first_chunk_only": False}
    )
    multiview_requests.validate_multiview_request(chunked)
    multiview_requests.validate_multiview_request(
        _request(tmp_path, views=_views(tmp_path), wsm={}, block={"use_first_chunk_only": False})
    )
    assert not hasattr(multiview_captions, "_FIRST_CHUNK_ONLY_REFUSAL")


def test_first_caption_paragraph_only_is_admitted(tmp_path: Path) -> None:
    request = _request(
        tmp_path,
        views=_views(tmp_path),
        wsm={},
        block={"load_caption_from_data": True, "first_caption_paragraph_only": True},
    )
    multiview_requests.validate_multiview_request(request)


def test_optimize_raw_pixel_memory_is_admitted(tmp_path: Path) -> None:
    request = _request(tmp_path, views=_views(tmp_path), wsm={}, block={"optimize_raw_pixel_memory": True})
    multiview_requests.validate_multiview_request(request)


@pytest.mark.parametrize("sensors", [("lidar",), ("radar",), ("lidar", "radar")])
def test_lidar_and_radar_hints_with_multiview_are_refused_with_the_route_message(
    tmp_path: Path, sensors: tuple[str, ...]
) -> None:
    hints = {sensor: {"control_path": _asset(tmp_path, f"{sensor}.tar")} for sensor in sensors}
    request = _request(tmp_path, views=_views(tmp_path), wsm={}, **hints)
    expected = multiview_requests.MULTIVIEW_SENSOR_HINT_REFUSAL.format(sensors=" + ".join(sensors))
    with pytest.raises(ValueError, match=re.escape(expected)):
        multiview_requests.validate_multiview_request(request)
    for sensor in sensors:
        assert sensor in expected


def test_camera_pose_is_admitted_and_standalone_geometry_is_refused(tmp_path: Path) -> None:
    refusal = re.escape(multiview_requests.MULTIVIEW_CAMERA_POSE_REFUSAL)
    multiview_requests.validate_multiview_request(
        _request(tmp_path, views=_views(tmp_path, control=False, camera_pose_path="FILE"))
    )
    multiview_requests.validate_multiview_request(
        _request(
            tmp_path,
            views=_views(tmp_path, control=False, camera_pose_path="FILE", camera_pose_stream_id="front"),
            block={"camera_pose_frame_indices": [0, 4]},
        )
    )
    with pytest.raises(ValueError, match=refusal):
        multiview_requests.validate_multiview_request(
            _request(tmp_path, views=_views(tmp_path, camera_geometry_path="FILE"), wsm={})
        )


# --- D21 validator restore ------------------------------------------------------------------------------------------------


def test_build_sample_threads_model_config_into_the_multiview_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T args.py:764-776 / :2393-2397: the validator receives build_sample's model_config (unused on the route: the
    causal-multiview and serialized action AR readers of it are Interactive, out of scope)."""
    seen: dict[str, Any] = {}
    original = omni_requests.MultiviewDataOverrides._validate_multiview_options

    def spy(self: Any, **kwargs: Any) -> None:
        seen.update(kwargs)
        original(self, **kwargs)

    monkeypatch.setattr(omni_requests.MultiviewDataOverrides, "_validate_multiview_options", spy)
    config = _model_config()
    sample = _request(tmp_path, views=_views(tmp_path), wsm={}).build_sample(model_config=config)
    assert sample.multiview is not None
    assert seen["model_config"] is config
    assert set(seen) == {"sample_meta", "requested_condition_frame_indexes_vision", "model_config"}


def test_camera_pose_reaching_build_sample_directly_meets_legacys_verbatim_requirement_branches(tmp_path: Path) -> None:
    """T :847-848, :853-864, :919-920 are restored verbatim (D21). On the route they are unreachable -- admission refuses
    camera-pose sidecars first (``validate_multiview_request``) -- so a direct build_sample call answers exactly as legacy."""
    without_action = _request(tmp_path, views=_views(tmp_path, control=False, camera_pose_path="FILE"))
    with pytest.raises(ValueError) as info:
        without_action.build_sample(model_config=_model_config())
    message = str(info.value)
    assert message.startswith("Multiview inference does not support the following option(s):")
    for entry in (
        "camera_pose_path requires action_condition=True",  # :847-848
        "camera_pose_path requires domain_name='camera_pose'",  # :853-855
        "camera_pose_path requires one initial image per view (or condition_video_as_image=True for per-view videos)",
        "camera_pose_path requires load_caption_from_data=True with per-view captions",  # :861-862
    ):
        assert entry in message, entry
    assert "- domain_name" not in message and "- action_condition=True" not in message
    # :841-845 minus the action-AR terms: action_condition is allowed with camera pose; :919-920: not with a transfer hint
    with_action = _request(
        tmp_path, views=_views(tmp_path, control=False, camera_pose_path="FILE"), action_condition=True, wsm={}
    )
    with pytest.raises(ValueError) as info:
        with_action.build_sample(model_config=_model_config())
    message = str(info.value)
    assert "- action_condition=True" not in message and "requires action_condition=True" not in message
    assert "camera_pose_path with transfer hints" in message
    assert "transfer hints without multiview.views[*].control_path" in message
    assert (
        multiview_requests.MULTIVIEW_CAMERA_POSE_REFUSAL not in message
    )  # the route message is admission's, not the validator's


def test_is_joint_sensor_transfer_skips_the_single_hint_rules_for_every_joint_sensor_mode(tmp_path: Path) -> None:
    """T :905 tests is_joint_sensor_transfer; the route tested is_joint_cam_lidar_transfer, so camera + radar fell into the
    one-hint block and was refused as 'more than one transfer hint' (route :847, fact sheet §1)."""
    request = _request(tmp_path, views=_views(tmp_path), wsm={}, radar={"control_path": _asset(tmp_path, "radar.tar")})
    assert request.is_joint_cam_radar_transfer and request.is_joint_sensor_transfer
    assert not request.is_joint_cam_lidar_transfer
    request._validate_multiview_options(
        sample_meta=request.sample_meta, requested_condition_frame_indexes_vision=None, model_config=None
    )
    # the one-hint block still fires for a camera-only request with two hints (legacy's own rule, args.py:905-918)
    two_hints = _request(tmp_path, views=_views(tmp_path), wsm={}, edge={})
    with pytest.raises(ValueError, match="more than one transfer hint"):
        two_hints._validate_multiview_options(
            sample_meta=two_hints.sample_meta, requested_condition_frame_indexes_vision=None, model_config=None
        )


def test_the_multiview_defaults_key_skips_action_modes_as_legacy_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """legacy args.py:2330-2331: `multiview is not None and not model_mode.is_action` (MV2a-review R6, route :2255)."""
    keys: list[str] = []
    original = omni_requests._load_modality_defaults

    def recording(key: str) -> dict[str, Any]:
        keys.append(key)
        return original(key)

    monkeypatch.setattr(omni_requests, "_load_modality_defaults", recording)
    actions = tmp_path / "actions.json"
    actions.write_text("[[0.0, 0.0]]")
    # T4c slice 2 (declared adaptation): the restored validator emits T's split (args.py:826-829) instead of MV2b's route-only
    # "action and reasoner model modes" line (RF-032-MV VTC-036, lifted); the serialized multiview action AR exception was
    # removed with the separate-camera multiview action conditioning layout. The defaults-key behaviour under test is unchanged
    with pytest.raises(ValueError, match="- action model modes"):
        _request(
            tmp_path, views=_views(tmp_path), model_mode=ModelMode.FORWARD_DYNAMICS, action_path=str(actions)
        ).build_sample(model_config=_model_config())
    assert keys == ["forward_dynamics"]
    keys.clear()
    _request(tmp_path, views=_views(tmp_path), wsm={}).build_sample(model_config=_model_config())
    assert keys == ["multiview"]


# --- retirement row 14: the sensor-hint refusal narrows to the sensors the checkpoint cannot decode ----------------------------


@pytest.mark.parametrize(
    ("sensors", "flags", "refused"),
    [
        (("lidar",), {"allow_joint_lidar": True}, ()),
        (("radar",), {"allow_joint_radar": True}, ()),
        (("lidar", "radar"), {"allow_joint_lidar": True, "allow_joint_radar": True}, ()),
        (("lidar", "radar"), {"allow_joint_lidar": True}, ("radar",)),
        (("lidar", "radar"), {"allow_joint_radar": True}, ("lidar",)),
    ],
)
def test_sensor_hints_are_admitted_for_the_sensors_the_checkpoint_publishes_a_tokenizer_for(
    tmp_path: Path, sensors: tuple[str, ...], flags: dict[str, bool], refused: tuple[str, ...]
) -> None:
    """Row 14 (declared change of the D6 pin): the bidirectional joint arms run when the snapshot binds the sensor's codec
    (``joint_sensor_requests.snapshot_joint_sensor_codecs``); only the sensors without one keep the refusal."""
    hints = {sensor: {"control_path": _asset(tmp_path, f"{sensor}.tar")} for sensor in sensors}
    request = _request(tmp_path, views=_views(tmp_path), wsm={}, **hints)
    if not refused:
        multiview_requests.validate_multiview_request(request, **flags)
        return
    expected = multiview_requests.MULTIVIEW_SENSOR_HINT_REFUSAL.format(sensors=" + ".join(refused))
    with pytest.raises(ValueError, match=re.escape(expected)):
        multiview_requests.validate_multiview_request(request, **flags)


def test_the_sensor_hint_refusal_names_the_missing_tokenizer_verbatim(tmp_path: Path) -> None:
    """The changed-expectation row of the old D6 text: the sentence now states the fact that refuses (no published tokenizer),
    not the retired route-wide narrowing."""
    assert multiview_requests.MULTIVIEW_SENSOR_HINT_REFUSAL.format(sensors="radar") == (
        "Joint camera + radar generation is not supported on this checkpoint: it publishes no radar tokenizer "
        "(the model config declares no radar_tokenizer / state channels); drop the radar hint for a camera-only "
        "multiview request."
    )
    request = _request(tmp_path, views=_views(tmp_path), wsm={}, radar={"control_path": _asset(tmp_path, "radar.tar")})
    with pytest.raises(ValueError, match="publishes no radar tokenizer"):
        multiview_requests.validate_multiview_request(request)

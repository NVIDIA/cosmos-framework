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

"""The standalone route and the twelve legacy request fields of ``omni_requests_legacy_fields_test.py``: admitted and
ignored at legacy's default, refused before model construction once activated (``_validate_supported``)."""

import json
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.inference import inferencer
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, OmniSampleOverrides
from cosmos_framework.inference.preprocessing.omni_requests_legacy_fields_test import (
    LEGACY_FIELDS,
    _model_config,
    _request,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _activating_value(field: str, tmp_path: Path) -> Any:
    """A request value that leaves legacy's default for ``field`` (files exist so path validation passes)."""
    asset = tmp_path / f"{field}.bin"
    asset.write_bytes(b"x")
    return {
        "per_view_negative_prompt": "no people",
        "kv_cache_frustum_path": str(asset),
        "format_prompt_as_json": False,
        "radar": {"control_path": str(asset)},
        "transfer_resize_mode": "direct_resize",
        "transfer_output_size": "original",
        "joint_generation": True,
        "save_latents": True,
        "joint_ar_use_persistent_kv": True,
        "ar_use_text_cache": True,
        "lidar_condition_path": str(asset),
        "num_lidar_condition_frames": 1,
    }[field]


@pytest.mark.parametrize("field", sorted(LEGACY_FIELDS))
def test_legacy_field_at_its_default_is_admitted_and_ignored(tmp_path: Path, field: str) -> None:
    _, _, resolved_default = LEGACY_FIELDS[field]
    explicit: OmniSampleOverrides = _request(tmp_path, **{field: resolved_default})
    inferencer._validate_supported(explicit)
    inferencer._validate_supported(_request(tmp_path))
    dumped = json.loads(explicit.build_sample(model_config=_model_config()).model_dump_json())
    assert dumped[field] == resolved_default


# The two transfer-only scalars are refused one layer earlier, by the request layer's own transfer validator
# (as in legacy: they mean nothing without a control hint); every other field reaches the route rule.
_REFUSED_BY_THE_REQUEST_LAYER = {
    "transfer_resize_mode": "transfer inference requires at least one control hint",
    "transfer_output_size": "transfer inference requires at least one control hint",
}


@pytest.mark.parametrize("field", sorted(LEGACY_FIELDS))
def test_legacy_field_activated_is_refused_before_model_construction(tmp_path: Path, field: str) -> None:
    message = _REFUSED_BY_THE_REQUEST_LAYER.get(field, f"does not support active options: {field}")
    with pytest.raises(ValueError, match=message):
        inferencer._validate_supported(_request(tmp_path, **{field: _activating_value(field, tmp_path)}))


def test_is_active_follows_the_legacy_default_table() -> None:
    assert inferencer._is_active("format_prompt_as_json", True) is False
    assert inferencer._is_active("format_prompt_as_json", False) is True
    assert inferencer._is_active("num_lidar_condition_frames", 0) is False
    assert inferencer._is_active("num_lidar_condition_frames", 1) is True
    assert inferencer._is_active("save_latents", False) is False
    assert inferencer._is_active("save_latents", True) is True
    assert inferencer._is_active("radar", {}) is True  # a transfer hint is a transfer request whatever its body
    assert inferencer._is_active("edge", {}) is True
    assert inferencer._is_active("radar", {"control_path": "x"}) is True
    assert inferencer._is_active("per_view_negative_prompt", "") is False


def _action_request(tmp_path: Path, **fields: Any) -> OmniSampleOverrides:
    """A forward_dynamics request: the only mode where legacy reads format_prompt_as_json / kv_cache_frustum_path."""
    actions = tmp_path / "actions.json"
    actions.write_text("[[0.0, 0.0]]")
    return OmniSampleOverrides(
        name="fd",
        output_dir=tmp_path / "fd",
        model_mode=ModelMode.FORWARD_DYNAMICS,
        prompt="A robot arm.",
        action_path=str(actions),
        **fields,
    )


def test_action_only_fields_on_a_forward_dynamics_request(tmp_path: Path) -> None:
    inferencer._validate_supported(_action_request(tmp_path))
    inferencer._validate_supported(_action_request(tmp_path, format_prompt_as_json=True))
    # RF-032-3 D5 revised (2026-10-30, F7): legacy honours format_prompt_as_json on the action arm (the Bimanual recipe
    # runs the plain caption), so the action modes admit it; other modes keep refusing it (legacy never reads it there)
    inferencer._validate_supported(_action_request(tmp_path, format_prompt_as_json=False))
    geometry = tmp_path / "frustum.json"
    geometry.write_text("{}")
    with pytest.raises(ValueError, match="does not support active options: kv_cache_frustum_path"):
        inferencer._validate_supported(_action_request(tmp_path, kv_cache_frustum_path=str(geometry)))
    # a causal student's request is the single-view AR dispatch that reads it (legacy inference.py:4540-4549)
    inferencer._validate_supported(
        _action_request(tmp_path, kv_cache_frustum_path=str(geometry)), allow_autoregressive=True
    )


@pytest.mark.parametrize("hint", ["radar"])
def test_an_empty_transfer_hint_on_a_video_request_is_refused(tmp_path: Path, hint: str) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x")
    request = OmniSampleOverrides(
        name="v2v",
        output_dir=tmp_path / "v2v",
        model_mode=ModelMode.VIDEO2VIDEO,
        prompt="A red cube.",
        vision_path=str(source),
        **{hint: {}},
    )
    with pytest.raises(ValueError, match=f"does not support active options: {hint}"):
        inferencer._validate_supported(request)


# RF-032-4 T1 (VTC-001): the single-view hints left this refusal; a hint is admitted with its surface, as in legacy.
@pytest.mark.parametrize("hint", ["edge", "blur", "depth", "seg", "wsm"])
def test_a_single_view_transfer_hint_on_a_video_request_is_admitted(tmp_path: Path, hint: str) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x")
    request = OmniSampleOverrides(
        name="v2v",
        output_dir=tmp_path / "v2v",
        model_mode=ModelMode.VIDEO2VIDEO,
        prompt="A red cube.",
        vision_path=str(source),
        control_guidance=1.5,
        num_video_frames_per_chunk=121,
        **{hint: {"control_path": str(source)}},
    )
    inferencer._validate_supported(request)


# RF-032-4 T1 (D-T1-10, legacy inference.py:4039): single-view Transfer admission runs only without a multiview block; a
# multiview request carrying a hint belongs to the multiview path. Until RF-032-MV MV2b admitted `multiview` this node pinned
# the field gate's generic refusal of such a request; it now pins the admitted form of the same rule (multiview_plan.md §7.2,
# RF-032-MV-VTC-041): the single-view hook neither runs nor widens the surface for a multiview request with a hint.
def test_a_multiview_request_with_a_hint_is_admitted_without_single_view_transfer_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    control = tmp_path / "c0.mp4"
    control.write_bytes(b"x")
    request = OmniSampleOverrides(
        name="mv",
        output_dir=tmp_path / "mv",
        model_mode=ModelMode.TEXT2VIDEO,
        prompt="A road.",
        wsm={},
        multiview={"views": [{"camera_key": "camera_front_wide_120fov", "control_path": str(control)}]},
    )
    single_view_calls: list[Any] = []
    monkeypatch.setattr(
        inferencer.control_requests, "validate_transfer_request", lambda *args: single_view_calls.append(args)
    )
    # admitted through MV2b's multiview allowlist (which carries T1's hint field NAMES, record §6.1 A), not through the
    # single-view hook: legacy inference.py:4039 routes a hint sample with a block away from the Transfer path
    inferencer._validate_supported(request)
    assert single_view_calls == []


# LiDAR requires its codec before checking incompatible sound; radar-only remains unsupported.
def test_sensor_refusals_precede_incompatible_sound(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x")
    for hint in ("lidar", "radar"):
        request = OmniSampleOverrides(
            name="v2v",
            output_dir=tmp_path / "v2v",
            model_mode=ModelMode.VIDEO2VIDEO,
            prompt="A red cube.",
            vision_path=str(source),
            enable_sound=True,
            **{hint: {"control_path": str(source)}},
        )
        refusal = (
            "LiDAR-only inference requires a checkpoint with a LiDAR tokenizer"
            if hint == "lidar"
            else f"does not support active options: {hint}"
        )
        with pytest.raises(ValueError, match=refusal):
            inferencer._validate_supported(request)


def test_lidar_only_refuses_autoregressive(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x")
    request = OmniSampleOverrides(
        name="lidar",
        output_dir=tmp_path / "lidar",
        prompt="A road.",
        autoregressive=True,
        lidar={"control_path": str(source)},
    )
    with pytest.raises(ValueError, match="does not support autoregressive"):
        inferencer._validate_supported(request, allow_autoregressive=True, allow_joint_lidar=True)


@pytest.mark.parametrize(
    ("field", "value", "refusal"),
    [
        pytest.param(
            "lidar",
            {"condition_path": "ASSET", "num_conditional_sweeps": 2},
            "LiDAR-only inference requires a checkpoint with a LiDAR tokenizer",
            id="lidar",
        ),
        # Multiview poses are admitted; geometry without pose conditioning still needs its own receiver.
        pytest.param(
            "multiview",
            {"views": [{"camera_key": "front", "camera_geometry_path": "ASSET"}]},
            "camera geometry without camera-pose conditioning is not supported on the standalone route",
            id="multiview",
        ),
    ],
)
def test_the_rest_of_legacy_ts_surface_is_refused_through_its_parent_key(
    tmp_path: Path, field: str, value: Any, refusal: str
) -> None:
    """Refuse LiDAR without a codec and geometry without a supported pose request."""
    asset = tmp_path / "asset.bin"
    asset.write_bytes(b"x")
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x")
    value = json.loads(json.dumps(value).replace("ASSET", str(asset)))
    request = OmniSampleOverrides(
        name="v2v",
        output_dir=tmp_path / "v2v",
        model_mode=ModelMode.VIDEO2VIDEO,
        prompt="A red cube.",
        vision_path=str(source),
        **{field: value},
    )
    with pytest.raises(ValueError, match=refusal):
        inferencer._validate_supported(request)

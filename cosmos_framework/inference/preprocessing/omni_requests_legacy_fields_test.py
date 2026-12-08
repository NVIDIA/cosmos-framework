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

"""The twelve request fields legacy ``packages/cosmos3/cosmos3/args.py`` at main ``f29a23915ed`` carries and the shadow
request schema lacked (RF-056 inference drift): they exist with legacy's defaults, reach ``sample_args.json`` like every
other field, (route admission: ``cosmos_framework/inference/inferencer_legacy_fields_test.py``)."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import pydantic
import pytest

from cosmos_framework.inference.preprocessing import requests as common_requests
from cosmos_framework.inference.preprocessing.omni_requests import (
    ActionDataArgs,
    ActionDataOverrides,
    InteractiveDataArgs,
    InteractiveDataOverrides,
    LidarTransferArgs,
    LidarTransferOverrides,
    MultiviewArgs,
    MultiviewCameraArgs,
    MultiviewCameraOverrides,
    MultiviewOverrides,
    OmniSampleOverrides,
    TeacherForcingKVImplementation,
    TextDataArgs,
    TextDataOverrides,
    TransferArgs,
    TransferDataArgs,
    TransferDataOverrides,
    TransferHintKey,
    TransferOverrides,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# field -> (resolved class, overrides class, value legacy resolves when the request omits it)
LEGACY_FIELDS: dict[str, tuple[type, type, Any]] = {
    "per_view_negative_prompt": (TextDataArgs, TextDataOverrides, None),
    "kv_cache_frustum_path": (ActionDataArgs, ActionDataOverrides, None),
    "format_prompt_as_json": (ActionDataArgs, ActionDataOverrides, True),
    "radar": (TransferDataArgs, TransferDataOverrides, None),
    "transfer_resize_mode": (TransferDataArgs, TransferDataOverrides, None),
    "transfer_output_size": (TransferDataArgs, TransferDataOverrides, None),
    "joint_generation": (InteractiveDataArgs, InteractiveDataOverrides, None),
    "save_latents": (InteractiveDataArgs, InteractiveDataOverrides, False),
    "joint_ar_use_persistent_kv": (InteractiveDataArgs, InteractiveDataOverrides, False),
    "ar_use_text_cache": (InteractiveDataArgs, InteractiveDataOverrides, False),
    "lidar_condition_path": (InteractiveDataArgs, InteractiveDataOverrides, None),
    "num_lidar_condition_frames": (InteractiveDataArgs, InteractiveDataOverrides, 0),
}


def _model_config() -> SimpleNamespace:
    return SimpleNamespace(
        action_gen=False,
        sound_gen=False,
        resolution="480",
        tokenizer=SimpleNamespace(temporal_compression_factor=4),
        video_temporal_causal=False,
        vlm_config=SimpleNamespace(model_name="Qwen/Qwen3-VL-8B-Instruct"),
    )


def _request(tmp_path: Path, **fields: Any) -> OmniSampleOverrides:
    # 17 frames: a text2video request (``num_frames=1`` would resolve to text2image).
    return OmniSampleOverrides(name="t2v", output_dir=tmp_path / "t2v", prompt="A red cube.", num_frames=17, **fields)


@pytest.mark.parametrize("field", sorted(LEGACY_FIELDS))
def test_legacy_field_exists_on_both_request_classes_with_legacy_defaults(field: str) -> None:
    resolved_cls, overrides_cls, resolved_default = LEGACY_FIELDS[field]
    assert resolved_cls.model_fields[field].default == resolved_default
    assert overrides_cls.model_fields[field].default is None


def test_radar_is_a_transfer_hint_key_like_legacy() -> None:
    assert [key.value for key in TransferHintKey] == ["edge", "blur", "depth", "seg", "wsm", "lidar", "radar"]


def test_built_sample_rejects_expanded_seed_overflow(tmp_path: Path) -> None:
    max_seed = common_requests.MAX_SEED
    valid = _request(tmp_path, seed=max_seed - 1, num_outputs=2).build_sample(model_config=_model_config())
    assert (valid.seed, valid.num_outputs) == (max_seed - 1, 2)
    with pytest.raises(pydantic.ValidationError, match="per-output seeds"):
        _request(tmp_path, seed=max_seed, num_outputs=2).build_sample(model_config=_model_config())


def test_resolved_sample_args_carry_the_legacy_fields_with_legacy_values(tmp_path: Path) -> None:
    sample_args = _request(tmp_path).build_sample(model_config=_model_config())
    dumped = json.loads(sample_args.model_dump_json())
    assert {field: dumped[field] for field in LEGACY_FIELDS} == {
        field: default for field, (_, _, default) in LEGACY_FIELDS.items()
    }


# The rest of legacy T's request surface the request-parity case (``parity/requests_parity_test.py``, now pinned at T)
# compares: classes, fields and defaults; every one of them is reached only by a request the standalone route refuses.
def test_lidar_transfer_overrides_and_args_as_in_legacy_t() -> None:
    assert issubclass(LidarTransferOverrides, TransferOverrides) and issubclass(LidarTransferArgs, TransferArgs)
    assert LidarTransferOverrides.model_fields["condition_path"].default is None
    assert LidarTransferOverrides.model_fields["num_conditional_sweeps"].default is None
    assert LidarTransferArgs.model_fields["num_conditional_sweeps"].default == 1
    assert TransferDataOverrides.model_fields["lidar"].annotation == LidarTransferOverrides | None
    assert TransferDataArgs.model_fields["lidar"].annotation == LidarTransferArgs | None
    assert TransferDataOverrides._TRANSFER_HINT_DEFAULTS[TransferHintKey.LIDAR] == {"num_conditional_sweeps": 1}


def test_multiview_camera_pose_fields_as_in_legacy_t() -> None:
    for cls in (MultiviewCameraArgs, MultiviewCameraOverrides):
        for name in ("camera_pose_path", "camera_geometry_path", "camera_pose_stream_id"):
            assert cls.model_fields[name].default is None, (cls, name)
    for cls in (MultiviewArgs, MultiviewOverrides):
        assert cls.model_fields["first_caption_paragraph_only"].default is False
        assert cls.model_fields["camera_pose_frame_indices"].default is None
    assert (
        MultiviewOverrides.model_fields["camera_pose_frame_indices"].annotation == list[pydantic.NonNegativeInt] | None
    )


def test_teacher_forcing_kv_implementation_literal_as_in_legacy_t() -> None:
    assert get_args(TeacherForcingKVImplementation) == (
        "multiview_flex_kv",
        "multiview_maskless_kv",
        "singleview_threeway_kv",
    )


def test_common_setup_and_output_fields_as_in_legacy_t() -> None:
    for cls in (common_requests.GuardrailArgs, common_requests.GuardrailOverrides):
        assert cls.model_fields["strict_guardrail_errors"].default is False
    assert common_requests.ParallelismOverrides.model_fields["use_vae_encode_compile"].default is False
    assert common_requests.ParallelismArgs.model_fields["use_vae_encode_compile"].is_required()
    # The two legacy flags leave the serialized setup when at their default (``exclude_if``), as in T.
    assert "strict_guardrail_errors" not in common_requests.GuardrailOverrides().model_dump()
    assert common_requests.SampleOutputs.model_fields["guardrail_rejection"].default is None


def test_sample_outputs_guardrail_rejection_requires_error_status() -> None:
    outputs = common_requests.SampleOutputs(args={"name": "x"}, status="error", guardrail_rejection="text_guardrail")
    assert outputs.guardrail_rejection == "text_guardrail"
    with pytest.raises(ValueError, match="requires error status"):
        common_requests.SampleOutputs(args={"name": "x"}, status="success", guardrail_rejection="video_guardrail")
    assert "guardrail_rejection" not in common_requests.SampleOutputs(args={"name": "x"}, status="success").model_dump()


def test_sample_output_dir_keeps_samples_inside_the_output_root(tmp_path: Path) -> None:
    assert common_requests.sample_output_dir(tmp_path, "cube") == tmp_path / "cube"
    for bad in ("", ".", "..", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            common_requests.sample_output_dir(tmp_path, bad)

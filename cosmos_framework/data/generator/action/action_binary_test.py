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

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.data.decoders.action_bin import action_bin_decoder
from cosmos_framework.data.generator.action.action_binary import (
    ACTION_BINARY_SPEC_BY_DATASET,
    ACTION_BINARY_SPECS,
    DEFAULT_ACT2_HEADER_SIZE_BYTES,
    MAX_ACT2_HEADER_JSON_BYTES,
    ActionBinaryDecodeError,
    ActionBinarySpec,
    ActionFieldSpec,
    action_binary_contract_fingerprint,
    assert_action_bin_frame_count,
    decode_action_bin,
    decode_action_bin_header,
    decode_action_frames,
    decode_action_per_clip,
    encode_action_bin,
    get_action_binary_spec,
    get_action_binary_spec_name,
    read_action_bin,
    slice_action_bin,
    write_action_bin,
)


def _replace_action_bin_header(payload: bytes, **updates: object) -> bytes:
    header_length = int.from_bytes(payload[4:8], "little")
    header = json.loads(payload[8 : 8 + header_length])
    header.update(updates)
    header_size_bytes = int(header["frame_data_offset"])
    encoded = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    assert len(encoded) <= header_size_bytes - 8
    return (
        b"ACT2"
        + len(encoded).to_bytes(4, "little")
        + encoded
        + bytes(header_size_bytes - 8 - len(encoded))
        + payload[header_size_bytes:]
    )


def _libero_action_data() -> dict[str, np.ndarray]:
    return {
        # Deliberately reverse registry order to verify encoding is schema-driven.
        "state": np.arange(24, dtype=np.float32).reshape(3, 8) + 100,
        "action": np.arange(21, dtype=np.float32).reshape(3, 7),
    }


def _embodiment_a_action_data() -> dict[str, np.ndarray]:
    return {
        "hand_left_cam": np.arange(2 * 63, dtype=np.float32).reshape(2, 63),
        "hand_right_cam": np.arange(2 * 63, dtype=np.float32).reshape(2, 63) + 100,
        "hand_left_cam_rotation": np.arange(2 * 84, dtype=np.float32).reshape(2, 84) + 200,
        "hand_right_cam_rotation": np.arange(2 * 84, dtype=np.float32).reshape(2, 84) + 400,
        "camera_position": np.arange(2 * 3, dtype=np.float32).reshape(2, 3) + 600,
        "camera_rotation": np.arange(2 * 4, dtype=np.float32).reshape(2, 4) + 700,
        "intrinsics": np.arange(8, dtype=np.float32) + 800,
    }


def _av_action_data(num_frames: int = 81) -> dict[str, np.ndarray]:
    route_ego = np.arange(20 * 3, dtype=np.float32).reshape(20, 3)
    route_ego[-2:] = np.nan
    route_camera = np.arange(20 * 3, dtype=np.float32).reshape(20, 3) + 100
    route_camera[-2:] = np.nan
    t_ego_camera = np.eye(4, dtype=np.float64)
    t_ego_camera[:3, 3] = [1.25, -0.5, 2.0]
    return {
        "trajectory_ego": np.arange(num_frames * 7, dtype=np.float32).reshape(num_frames, 7),
        "trajectory_camera": np.arange(num_frames * 7, dtype=np.float32).reshape(num_frames, 7) + 1_000,
        "route_ego": route_ego,
        "route_camera": route_camera,
        "t_ego_camera": t_ego_camera,
    }


def _droid_lerobot_flat_action_data() -> dict[str, np.ndarray]:
    return {
        "action": np.arange(3 * 7, dtype=np.float32).reshape(3, 7),
        "state": np.arange(3 * 7, dtype=np.float32).reshape(3, 7) + 100,
    }


def _camera_pose_action_data() -> dict[str, np.ndarray]:
    return {
        "camera_position": np.arange(3 * 3, dtype=np.float32).reshape(3, 3),
        "camera_rotation": np.arange(3 * 4, dtype=np.float32).reshape(3, 4) + 100,
    }


def _droid_lerobot_decomposed_action_data() -> dict[str, np.ndarray]:
    return {
        "action": np.arange(3 * 7, dtype=np.float32).reshape(3, 7),
        "state": np.arange(3 * 7, dtype=np.float32).reshape(3, 7) + 100,
        "action_velocity": np.arange(3 * 7, dtype=np.float32).reshape(3, 7) + 200,
        "action_joint_position": np.arange(3 * 7, dtype=np.float32).reshape(3, 7) + 300,
        "action_joint_velocity": np.arange(3 * 7, dtype=np.float32).reshape(3, 7) + 400,
        "state_joint_position": np.arange(3 * 7, dtype=np.float32).reshape(3, 7) + 500,
        "state_joint_velocity": np.arange(3 * 7, dtype=np.float32).reshape(3, 7) + 600,
        "state_joint_torques_computed": np.arange(3 * 7, dtype=np.float32).reshape(3, 7) + 700,
        "state_motor_torques_measured": np.arange(3 * 7, dtype=np.float32).reshape(3, 7) + 800,
    }


def _robomind_franka_action_data() -> dict[str, np.ndarray]:
    return {
        "action": np.arange(3 * 8, dtype=np.float32).reshape(3, 8),
        "state_joint_position": np.arange(3 * 8, dtype=np.float32).reshape(3, 8) + 100,
        "state_end_effector": np.arange(3 * 6, dtype=np.float32).reshape(3, 6) + 200,
    }


def _robomind_franka_dual_action_data() -> dict[str, np.ndarray]:
    return {
        "action": np.arange(3 * 16, dtype=np.float32).reshape(3, 16),
        "state_joint_position": np.arange(3 * 16, dtype=np.float32).reshape(3, 16) + 100,
        "state_end_effector": np.arange(3 * 12, dtype=np.float32).reshape(3, 12) + 200,
    }


def _robomind_ur_action_data() -> dict[str, np.ndarray]:
    return {
        "action": np.arange(3 * 7, dtype=np.float32).reshape(3, 7),
        "state_joint_position": np.arange(3 * 7, dtype=np.float32).reshape(3, 7) + 100,
    }


def _assert_writable_arrays(decoded: dict[str, np.ndarray]) -> None:
    for name, array in decoded.items():
        assert array.flags.writeable, name
        if array.size:
            flat = array.reshape(-1)
            flat[0] = flat[0] + np.asarray(1, dtype=array.dtype)


@pytest.mark.L0
@pytest.mark.CPU
def test_act2_roundtrip_and_layout(tmp_path: Path) -> None:
    action_data = _libero_action_data()
    path = str(tmp_path / "clip.bin")
    write_action_bin(path, action_data, source_dataset="libero_10")
    payload = Path(path).read_bytes()

    header_length = int.from_bytes(payload[4:8], "little")
    header = json.loads(payload[8 : 8 + header_length])
    assert payload[:4] == b"ACT2"
    assert header["source_dataset"] == "libero_10"
    assert header["spec_name"] == "libero"
    assert header["frame_record_size_bytes"] == 60
    assert header["per_frame_fields"] == [
        {"byte_offset": 0, "name": "action", "shape": [7]},
        {"byte_offset": 28, "name": "state", "shape": [8]},
    ]
    assert header["per_clip_offset"] == DEFAULT_ACT2_HEADER_SIZE_BYTES + 3 * 60
    assert header["per_clip_size_bytes"] == 0
    assert header["per_clip_fields"] == []
    assert not any(payload[8 + header_length : DEFAULT_ACT2_HEADER_SIZE_BYTES])

    records = np.frombuffer(payload[DEFAULT_ACT2_HEADER_SIZE_BYTES:], dtype="<f4").reshape(3, 15)
    np.testing.assert_array_equal(records[1], np.concatenate((action_data["action"][1], action_data["state"][1])))

    decoded = read_action_bin(path)
    np.testing.assert_array_equal(decoded["action"], action_data["action"])
    np.testing.assert_array_equal(decoded["state"], action_data["state"])
    assert get_action_binary_spec("libero_10") is ACTION_BINARY_SPECS["libero"]
    assert get_action_binary_spec("libero_90") is ACTION_BINARY_SPECS["libero_90"]


@pytest.mark.L0
@pytest.mark.CPU
def test_action_bin_header_frame_count_assertion_uses_header_only_range() -> None:
    payload = encode_action_bin(_libero_action_data(), source_dataset="libero_10")

    header = decode_action_bin_header(payload[:DEFAULT_ACT2_HEADER_SIZE_BYTES])

    assert header["num_frames"] == 3
    assert_action_bin_frame_count(
        payload[:DEFAULT_ACT2_HEADER_SIZE_BYTES],
        3,
        expected_source_dataset="libero_10",
        payload_size=len(payload),
        context="clip action",
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_slice_action_bin_preserves_selected_frames_and_per_clip_fields_byte_exactly() -> None:
    action_data = _embodiment_a_action_data()
    payload = encode_action_bin(action_data, source_dataset="mar_09_4000hr_lerobot")

    sliced = slice_action_bin(payload, 1, 2)
    decoded = decode_action_bin(sliced)
    header = decode_action_bin_header(sliced)

    assert header["num_frames"] == 1
    assert header["source_dataset"] == "mar_09_4000hr_lerobot"
    per_frame_names = {field["name"] for field in header["per_frame_fields"]}
    for name in action_data:
        expected = action_data[name][1:2] if name in per_frame_names else action_data[name]
        np.testing.assert_array_equal(decoded[name], expected)
    source_header = decode_action_bin_header(payload)
    record_size = int(source_header["frame_record_size_bytes"])
    source_frame_offset = int(source_header["frame_data_offset"]) + record_size
    sliced_frame_offset = int(header["frame_data_offset"])
    assert (
        sliced[sliced_frame_offset : sliced_frame_offset + record_size]
        == payload[source_frame_offset : source_frame_offset + record_size]
    )
    source_per_clip_offset = int(source_header["per_clip_offset"])
    sliced_per_clip_offset = int(header["per_clip_offset"])
    assert sliced[sliced_per_clip_offset:] == payload[source_per_clip_offset:]


@pytest.mark.L0
@pytest.mark.CPU
def test_slice_action_bin_rejects_empty_or_out_of_bounds_intervals() -> None:
    payload = encode_action_bin(_libero_action_data(), source_dataset="libero_10")

    for bounds in ((-1, 1), (1, 1), (0, 4)):
        with pytest.raises(IndexError, match="must be a non-empty interval"):
            slice_action_bin(payload, *bounds)


@pytest.mark.L0
@pytest.mark.CPU
def test_action_bin_frame_count_assertion_rejects_metadata_mismatch() -> None:
    payload = encode_action_bin(_libero_action_data(), source_dataset="libero_10")

    with pytest.raises(ValueError, match="declares 3 frame.*expected nb_frames=2"):
        assert_action_bin_frame_count(payload[:DEFAULT_ACT2_HEADER_SIZE_BYTES], 2, context="clip action")


@pytest.mark.L0
@pytest.mark.CPU
def test_action_bin_frame_count_assertion_rejects_source_dataset_mismatch() -> None:
    payload = encode_action_bin(_libero_action_data(), source_dataset="libero_10")

    with pytest.raises(ValueError, match="source_dataset is 'libero_10'; expected 'libero_90'"):
        assert_action_bin_frame_count(
            payload[:DEFAULT_ACT2_HEADER_SIZE_BYTES],
            3,
            expected_source_dataset="libero_90",
            context="clip action",
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_action_bin_frame_count_assertion_rejects_payload_size_mismatch() -> None:
    payload = encode_action_bin(_libero_action_data(), source_dataset="libero_10")

    with pytest.raises(ValueError, match="payload has .* expected"):
        assert_action_bin_frame_count(
            payload[:DEFAULT_ACT2_HEADER_SIZE_BYTES], 3, payload_size=len(payload) - 4, context="clip action"
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_action_bin_frame_count_assertion_rejects_registered_header_offset_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = encode_action_bin(_libero_action_data(), source_dataset="libero_10")
    monkeypatch.setitem(
        ACTION_BINARY_SPECS,
        "libero",
        ActionBinarySpec(
            per_frame_fields=(
                ActionFieldSpec(name="action", shape=(7,)),
                ActionFieldSpec(name="state", shape=(8,)),
            ),
            header_size_bytes=4096,
        ),
    )

    with pytest.raises(ValueError, match="frame_data_offset is 1024; expected 4096"):
        assert_action_bin_frame_count(
            payload[:DEFAULT_ACT2_HEADER_SIZE_BYTES],
            3,
            expected_source_dataset="libero_10",
            context="clip action",
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_decoder_rejects_zero_sized_dtype_as_typed_decode_error() -> None:
    payload = encode_action_bin(_libero_action_data(), source_dataset="libero_10")
    malformed = _replace_action_bin_header(payload, dtype="|V0")

    with pytest.raises(ActionBinaryDecodeError, match="fixed-width numeric dtype"):
        decode_action_bin(malformed)


@pytest.mark.L0
@pytest.mark.CPU
def test_action_bin_header_rejects_declared_json_above_protocol_limit() -> None:
    payload = b"ACT2" + (MAX_ACT2_HEADER_JSON_BYTES + 1).to_bytes(4, "little")

    with pytest.raises(ActionBinaryDecodeError, match="exceeding maximum"):
        decode_action_bin_header(payload)


@pytest.mark.L0
@pytest.mark.CPU
def test_action_bin_header_normalizes_json_integer_limit_error() -> None:
    max_digits = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else 0
    if max_digits == 0:
        pytest.skip("Python int string digit limit is disabled.")
    header_json = b'{"format_version":' + b"1" * (max_digits + 1) + b"}"
    payload = b"ACT2" + len(header_json).to_bytes(4, "little") + header_json

    with pytest.raises(ActionBinaryDecodeError, match="Invalid action-binary header JSON"):
        decode_action_bin_header(payload)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ([{"name": "action", "shape": [], "byte_offset": 0}], "shape must be a non-empty list"),
        (
            [
                {"name": "action", "shape": [7], "byte_offset": 0},
                {"name": "action", "shape": [8], "byte_offset": 28},
            ],
            "empty or duplicate name",
        ),
        (
            [
                {"name": "action", "shape": [7], "byte_offset": 0},
                {"name": "state", "shape": [8], "byte_offset": 24},
            ],
            "overlaps another field",
        ),
        ([{"name": "action", "shape": [7], "byte_offset": 2}], "byte offset is invalid"),
        ([{"name": "action", "shape": [16], "byte_offset": 0}], "ends at byte"),
    ],
)
def test_decoder_rejects_malformed_field_layouts(fields: list[dict[str, object]], message: str) -> None:
    payload = encode_action_bin(_libero_action_data(), source_dataset="libero_10")
    malformed = _replace_action_bin_header(payload, per_frame_fields=fields)

    with pytest.raises(ActionBinaryDecodeError, match=message):
        decode_action_bin(malformed)


@pytest.mark.L0
@pytest.mark.CPU
def test_embodiment_a_source_dataset_uses_camera_pose_layout() -> None:
    payload = encode_action_bin(_embodiment_a_action_data(), source_dataset="mar_09_4000hr_lerobot")

    header_length = int.from_bytes(payload[4:8], "little")
    header = json.loads(payload[8 : 8 + header_length])

    assert header["source_dataset"] == "mar_09_4000hr_lerobot"
    assert header["spec_name"] == "embodiment_a"
    assert header["frame_record_size_bytes"] == 1204
    assert header["per_frame_fields"] == [
        {"byte_offset": 0, "name": "hand_left_cam", "shape": [63]},
        {"byte_offset": 252, "name": "hand_right_cam", "shape": [63]},
        {"byte_offset": 504, "name": "hand_left_cam_rotation", "shape": [84]},
        {"byte_offset": 840, "name": "hand_right_cam_rotation", "shape": [84]},
        {"byte_offset": 1176, "name": "camera_position", "shape": [3]},
        {"byte_offset": 1188, "name": "camera_rotation", "shape": [4]},
    ]
    assert header["per_clip_offset"] == DEFAULT_ACT2_HEADER_SIZE_BYTES + 2 * 1204
    assert header["per_clip_size_bytes"] == 32
    assert header["per_clip_fields"] == [{"byte_offset": 0, "name": "intrinsics", "shape": [8]}]

    decoded = decode_action_bin(payload)
    np.testing.assert_array_equal(decoded["hand_left_cam"], _embodiment_a_action_data()["hand_left_cam"])
    np.testing.assert_array_equal(decoded["camera_rotation"], _embodiment_a_action_data()["camera_rotation"])
    np.testing.assert_array_equal(decoded["intrinsics"], _embodiment_a_action_data()["intrinsics"])


@pytest.mark.L0
@pytest.mark.CPU
def test_av_source_dataset_uses_trajectory_and_route_layout() -> None:
    action_data = _av_action_data()
    payload = encode_action_bin(action_data, source_dataset="av")
    header = decode_action_bin_header(payload)

    assert get_action_binary_spec("av") is ACTION_BINARY_SPECS["av"]
    assert header["source_dataset"] == "av"
    assert header["spec_name"] == "av"
    assert header["num_frames"] == 81
    assert header["frame_record_size_bytes"] == 56
    assert header["per_frame_fields"] == [
        {"byte_offset": 0, "name": "trajectory_ego", "shape": [7]},
        {"byte_offset": 28, "name": "trajectory_camera", "shape": [7]},
    ]
    assert header["per_clip_offset"] == DEFAULT_ACT2_HEADER_SIZE_BYTES + 81 * 56
    assert header["per_clip_size_bytes"] == 544
    assert header["per_clip_fields"] == [
        {"byte_offset": 0, "name": "route_ego", "shape": [20, 3]},
        {"byte_offset": 240, "name": "route_camera", "shape": [20, 3]},
        {"byte_offset": 480, "name": "t_ego_camera", "shape": [4, 4]},
    ]
    assert len(payload) == 6_104

    decoded = decode_action_bin(payload)
    np.testing.assert_array_equal(decoded["trajectory_ego"], action_data["trajectory_ego"])
    np.testing.assert_array_equal(decoded["trajectory_camera"], action_data["trajectory_camera"])
    np.testing.assert_allclose(decoded["route_ego"], action_data["route_ego"], equal_nan=True)
    np.testing.assert_allclose(decoded["route_camera"], action_data["route_camera"], equal_nan=True)
    np.testing.assert_allclose(decoded["t_ego_camera"], action_data["t_ego_camera"].astype(np.float32))
    assert decoded["t_ego_camera"].dtype == np.dtype("<f4")


@pytest.mark.L0
@pytest.mark.CPU
def test_av_range_decoders_match_full_decode() -> None:
    action_data = _av_action_data()
    payload = encode_action_bin(action_data, source_dataset="av")
    spec = get_action_binary_spec("av")
    frame_end = DEFAULT_ACT2_HEADER_SIZE_BYTES + 81 * spec.frame_record_size_bytes

    frames = decode_action_frames(payload[DEFAULT_ACT2_HEADER_SIZE_BYTES:frame_end], source_dataset="av")
    per_clip = decode_action_per_clip(payload[frame_end:], source_dataset="av")

    np.testing.assert_array_equal(frames["trajectory_ego"], action_data["trajectory_ego"])
    np.testing.assert_array_equal(frames["trajectory_camera"], action_data["trajectory_camera"])
    np.testing.assert_allclose(per_clip["route_ego"], action_data["route_ego"], equal_nan=True)
    np.testing.assert_allclose(per_clip["route_camera"], action_data["route_camera"], equal_nan=True)
    np.testing.assert_allclose(per_clip["t_ego_camera"], action_data["t_ego_camera"].astype(np.float32))


@pytest.mark.L0
@pytest.mark.CPU
def test_av_encoder_rejects_mismatched_frames_and_route_shape() -> None:
    action_data = _av_action_data()
    action_data["trajectory_camera"] = action_data["trajectory_camera"][:-1]
    with pytest.raises(ValueError, match="has 80 frames; expected 81"):
        encode_action_bin(action_data, source_dataset="av")

    action_data = _av_action_data()
    action_data["route_ego"] = action_data["route_ego"][:-1]
    with pytest.raises(ValueError, match="Per-clip action field 'route_ego'.*must have shape"):
        encode_action_bin(action_data, source_dataset="av")


@pytest.mark.L0
@pytest.mark.CPU
def test_droid_lerobot_source_dataset_uses_legacy_flat_layout() -> None:
    action_data = _droid_lerobot_flat_action_data()
    payload = encode_action_bin(action_data, source_dataset="droid_lerobot_20260115_no_noops")

    header_length = int.from_bytes(payload[4:8], "little")
    header = json.loads(payload[8 : 8 + header_length])

    assert header["source_dataset"] == "droid_lerobot_20260115_no_noops"
    assert header["spec_name"] == "droid_lerobot"
    assert header["frame_record_size_bytes"] == 56
    assert header["per_frame_fields"] == [
        {"byte_offset": 0, "name": "action", "shape": [7]},
        {"byte_offset": 28, "name": "state", "shape": [7]},
    ]
    assert header["per_clip_offset"] == DEFAULT_ACT2_HEADER_SIZE_BYTES + 3 * 56
    assert header["per_clip_size_bytes"] == 0
    assert header["per_clip_fields"] == []

    decoded = decode_action_bin(payload)
    for name, values in action_data.items():
        np.testing.assert_array_equal(decoded[name], values)


@pytest.mark.L0
@pytest.mark.CPU
def test_droid_lerobot_decomposed_source_dataset_uses_raw_pose_layout() -> None:
    action_data = _droid_lerobot_decomposed_action_data()
    source_dataset = "droid_lerobot__droid_plus_lerobot_640x360_20260412_success"
    payload = encode_action_bin(action_data, source_dataset=source_dataset)

    header_length = int.from_bytes(payload[4:8], "little")
    header = json.loads(payload[8 : 8 + header_length])

    assert header["source_dataset"] == source_dataset
    assert header["spec_name"] == "droid_lerobot_decomposed"
    assert header["frame_record_size_bytes"] == 252
    assert header["per_frame_fields"] == [
        {"byte_offset": 0, "name": "action", "shape": [7]},
        {"byte_offset": 28, "name": "state", "shape": [7]},
        {"byte_offset": 56, "name": "action_velocity", "shape": [7]},
        {"byte_offset": 84, "name": "action_joint_position", "shape": [7]},
        {"byte_offset": 112, "name": "action_joint_velocity", "shape": [7]},
        {"byte_offset": 140, "name": "state_joint_position", "shape": [7]},
        {"byte_offset": 168, "name": "state_joint_velocity", "shape": [7]},
        {"byte_offset": 196, "name": "state_joint_torques_computed", "shape": [7]},
        {"byte_offset": 224, "name": "state_motor_torques_measured", "shape": [7]},
    ]
    assert header["per_clip_offset"] == DEFAULT_ACT2_HEADER_SIZE_BYTES + 3 * 252
    assert header["per_clip_size_bytes"] == 0
    assert header["per_clip_fields"] == []

    decoded = decode_action_bin(payload)
    for name, values in action_data.items():
        np.testing.assert_array_equal(decoded[name], values)


@pytest.mark.L0
@pytest.mark.CPU
def test_robomind_franka_source_dataset_uses_joint_position_layout() -> None:
    payload = encode_action_bin(_robomind_franka_action_data(), source_dataset="robomind_franka")

    header_length = int.from_bytes(payload[4:8], "little")
    header = json.loads(payload[8 : 8 + header_length])

    assert header["source_dataset"] == "robomind_franka"
    assert header["spec_name"] == "robomind_franka"
    assert header["frame_record_size_bytes"] == 88
    assert header["per_frame_fields"] == [
        {"byte_offset": 0, "name": "action", "shape": [8]},
        {"byte_offset": 32, "name": "state_joint_position", "shape": [8]},
        {"byte_offset": 64, "name": "state_end_effector", "shape": [6]},
    ]
    assert header["per_clip_offset"] == DEFAULT_ACT2_HEADER_SIZE_BYTES + 3 * 88
    assert header["per_clip_size_bytes"] == 0
    assert header["per_clip_fields"] == []

    decoded = decode_action_bin(payload)
    np.testing.assert_array_equal(decoded["action"], _robomind_franka_action_data()["action"])
    np.testing.assert_array_equal(
        decoded["state_joint_position"],
        _robomind_franka_action_data()["state_joint_position"],
    )
    np.testing.assert_array_equal(decoded["state_end_effector"], _robomind_franka_action_data()["state_end_effector"])


@pytest.mark.L0
@pytest.mark.CPU
def test_robomind_franka_dual_source_dataset_uses_joint_position_layout() -> None:
    action_data = _robomind_franka_dual_action_data()
    payload = encode_action_bin(action_data, source_dataset="robomind_franka_dual")

    header_length = int.from_bytes(payload[4:8], "little")
    header = json.loads(payload[8 : 8 + header_length])

    assert header["source_dataset"] == "robomind_franka_dual"
    assert header["spec_name"] == "robomind_franka_dual"
    assert header["frame_record_size_bytes"] == 176
    assert header["per_frame_fields"] == [
        {"byte_offset": 0, "name": "action", "shape": [16]},
        {"byte_offset": 64, "name": "state_joint_position", "shape": [16]},
        {"byte_offset": 128, "name": "state_end_effector", "shape": [12]},
    ]
    assert header["per_clip_offset"] == DEFAULT_ACT2_HEADER_SIZE_BYTES + 3 * 176
    assert header["per_clip_size_bytes"] == 0
    assert header["per_clip_fields"] == []

    decoded = decode_action_bin(payload)
    np.testing.assert_array_equal(decoded["action"], action_data["action"])
    np.testing.assert_array_equal(decoded["state_joint_position"], action_data["state_joint_position"])
    np.testing.assert_array_equal(decoded["state_end_effector"], action_data["state_end_effector"])


@pytest.mark.L0
@pytest.mark.CPU
def test_robomind_ur_source_dataset_uses_joint_position_layout() -> None:
    action_data = _robomind_ur_action_data()
    payload = encode_action_bin(action_data, source_dataset="robomind_ur")

    header_length = int.from_bytes(payload[4:8], "little")
    header = json.loads(payload[8 : 8 + header_length])

    assert header["source_dataset"] == "robomind_ur"
    assert header["spec_name"] == "robomind_ur"
    assert header["frame_record_size_bytes"] == 56
    assert header["per_frame_fields"] == [
        {"byte_offset": 0, "name": "action", "shape": [7]},
        {"byte_offset": 28, "name": "state_joint_position", "shape": [7]},
    ]
    assert header["per_clip_offset"] == DEFAULT_ACT2_HEADER_SIZE_BYTES + 3 * 56
    assert header["per_clip_size_bytes"] == 0
    assert header["per_clip_fields"] == []

    decoded = decode_action_bin(payload)
    for name, values in action_data.items():
        np.testing.assert_array_equal(decoded[name], values)


@pytest.mark.L0
@pytest.mark.CPU
def test_robomind_franka_decoders_use_registered_layout() -> None:
    action_data = _robomind_franka_action_data()
    payload = encode_action_bin(action_data, source_dataset="robomind_franka")
    spec = get_action_binary_spec("robomind_franka")
    ranged_body = payload[
        DEFAULT_ACT2_HEADER_SIZE_BYTES + spec.frame_record_size_bytes : DEFAULT_ACT2_HEADER_SIZE_BYTES
        + 3 * spec.frame_record_size_bytes
    ]

    ranged = decode_action_frames(ranged_body, source_dataset="robomind_franka")
    webdataset_decoded = action_bin_decoder("uuid.bin", payload)

    np.testing.assert_array_equal(ranged["action"], action_data["action"][1:3])
    np.testing.assert_array_equal(ranged["state_joint_position"], action_data["state_joint_position"][1:3])
    assert webdataset_decoded is not None
    np.testing.assert_array_equal(webdataset_decoded["action"], action_data["action"])
    np.testing.assert_array_equal(webdataset_decoded["state_joint_position"], action_data["state_joint_position"])


@pytest.mark.L0
@pytest.mark.CPU
def test_robomind_franka_dual_decoders_use_registered_layout() -> None:
    action_data = _robomind_franka_dual_action_data()
    payload = encode_action_bin(action_data, source_dataset="robomind_franka_dual")
    spec = get_action_binary_spec("robomind_franka_dual")
    ranged_body = payload[
        DEFAULT_ACT2_HEADER_SIZE_BYTES + spec.frame_record_size_bytes : DEFAULT_ACT2_HEADER_SIZE_BYTES
        + 3 * spec.frame_record_size_bytes
    ]

    ranged = decode_action_frames(ranged_body, source_dataset="robomind_franka_dual")
    webdataset_decoded = action_bin_decoder("uuid.bin", payload)

    np.testing.assert_array_equal(ranged["action"], action_data["action"][1:3])
    np.testing.assert_array_equal(ranged["state_joint_position"], action_data["state_joint_position"][1:3])
    np.testing.assert_array_equal(ranged["state_end_effector"], action_data["state_end_effector"][1:3])
    assert webdataset_decoded is not None
    np.testing.assert_array_equal(webdataset_decoded["action"], action_data["action"])
    np.testing.assert_array_equal(webdataset_decoded["state_joint_position"], action_data["state_joint_position"])
    np.testing.assert_array_equal(webdataset_decoded["state_end_effector"], action_data["state_end_effector"])


@pytest.mark.L0
@pytest.mark.CPU
def test_robomind_ur_decoders_use_registered_layout() -> None:
    action_data = _robomind_ur_action_data()
    payload = encode_action_bin(action_data, source_dataset="robomind_ur")
    spec = get_action_binary_spec("robomind_ur")
    ranged_body = payload[
        DEFAULT_ACT2_HEADER_SIZE_BYTES + spec.frame_record_size_bytes : DEFAULT_ACT2_HEADER_SIZE_BYTES
        + 3 * spec.frame_record_size_bytes
    ]

    ranged = decode_action_frames(ranged_body, source_dataset="robomind_ur")
    webdataset_decoded = action_bin_decoder("uuid.bin", payload)

    np.testing.assert_array_equal(ranged["action"], action_data["action"][1:3])
    np.testing.assert_array_equal(ranged["state_joint_position"], action_data["state_joint_position"][1:3])
    assert webdataset_decoded is not None
    np.testing.assert_array_equal(webdataset_decoded["action"], action_data["action"])
    np.testing.assert_array_equal(webdataset_decoded["state_joint_position"], action_data["state_joint_position"])


@pytest.mark.L0
@pytest.mark.CPU
def test_fractal_source_dataset_uses_raw_pose_layout() -> None:
    source_dataset = "fractal__fractal20220817_data"
    action = np.arange(3 * 7, dtype=np.float32).reshape(3, 7)
    state = np.arange(3 * 8, dtype=np.float32).reshape(3, 8)
    payload = encode_action_bin({"action": action, "state": state}, source_dataset=source_dataset)
    header = decode_action_bin_header(payload)

    assert get_action_binary_spec_name(source_dataset) == "fractal"
    assert get_action_binary_spec(source_dataset).frame_record_size_bytes == 60
    assert header["source_dataset"] == source_dataset
    assert header["spec_name"] == "fractal"
    assert header["per_frame_fields"] == [
        {"byte_offset": 0, "name": "action", "shape": [7]},
        {"byte_offset": 28, "name": "state", "shape": [8]},
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_embodiment_a_source_dataset_aliases_share_spec() -> None:
    expected_datasets = {
        "feb_08_500hr_lerobot_no_bframes",
        "feb_15_1500hr_lerobot_no_bframes",
        "feb_23_1000hr_lerobot_no_bframes",
        "mar_02_1000hr_lerobot",
        "mar_09_4000hr_lerobot",
        "mar_16_7000hr_lerobot",
        "mar_30_9000hr_lerobot",
        "apr_03_lerobot",
        "apr_06_10000hr_lerobot",
        # Mono / no-wrist variant. Same six per-frame columns and the same len-8
        # camera_intrinsics; "mono, no wrist" describes which VIDEO views exist,
        # which does not change the action contract.
        "20260509_46000h_everyday_mono_no_wrist_lerobot",
    }

    assert {
        name for name, spec_name in ACTION_BINARY_SPEC_BY_DATASET.items() if spec_name == "embodiment_a"
    } == expected_datasets
    assert {id(get_action_binary_spec(source_dataset)) for source_dataset in expected_datasets} == {
        id(ACTION_BINARY_SPECS["embodiment_a"])
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_libero_90_keeps_joint_state_as_a_separate_contract() -> None:
    action_data = {
        "action": np.arange(3 * 7, dtype=np.float32).reshape(3, 7),
        "state": np.arange(3 * 8, dtype=np.float32).reshape(3, 8) + 100,
        "state_joint_position": np.arange(3 * 7, dtype=np.float32).reshape(3, 7) + 200,
    }

    payload = encode_action_bin(action_data, source_dataset="libero__libero_90")
    header = decode_action_bin_header(payload[:DEFAULT_ACT2_HEADER_SIZE_BYTES])

    assert header["source_dataset"] == "libero__libero_90"
    assert header["spec_name"] == "libero_90"
    assert header["frame_record_size_bytes"] == 88
    assert header["per_frame_fields"] == [
        {"byte_offset": 0, "name": "action", "shape": [7]},
        {"byte_offset": 28, "name": "state", "shape": [8]},
        {"byte_offset": 60, "name": "state_joint_position", "shape": [7]},
    ]
    assert get_action_binary_spec("libero_10") is ACTION_BINARY_SPECS["libero"]
    assert get_action_binary_spec("libero_90") is ACTION_BINARY_SPECS["libero_90"]
    assert get_action_binary_spec("libero__libero_90") is ACTION_BINARY_SPECS["libero_90"]

    decoded = decode_action_bin(payload)
    for name, values in action_data.items():
        np.testing.assert_array_equal(decoded[name], values)


@pytest.mark.L0
@pytest.mark.CPU
def test_camera_pose_source_dataset_aliases_share_spec() -> None:
    expected_datasets = {
        "camera_estimation_v2_prod",
        "camera_estimation_v2_drone_ego_prod",
    }

    assert {
        name for name, spec_name in ACTION_BINARY_SPEC_BY_DATASET.items() if spec_name == "camera_pose"
    } == expected_datasets
    assert {id(get_action_binary_spec(source_dataset)) for source_dataset in expected_datasets} == {
        id(ACTION_BINARY_SPECS["camera_pose"])
    }

    source_dataset = "camera_estimation_v2_drone_ego_prod"
    action_data = _camera_pose_action_data()
    payload = encode_action_bin(action_data, source_dataset=source_dataset)
    header = decode_action_bin_header(payload[:DEFAULT_ACT2_HEADER_SIZE_BYTES])

    assert header["spec_name"] == "camera_pose"
    assert header["frame_record_size_bytes"] == 28
    assert header["per_frame_fields"] == [
        {"byte_offset": 0, "name": "camera_position", "shape": [3]},
        {"byte_offset": 12, "name": "camera_rotation", "shape": [4]},
    ]
    assert header["per_clip_fields"] == []
    decoded = decode_action_bin(payload)
    np.testing.assert_array_equal(decoded["camera_position"], action_data["camera_position"])
    np.testing.assert_array_equal(decoded["camera_rotation"], action_data["camera_rotation"])


@pytest.mark.L0
@pytest.mark.CPU
def test_droid_lerobot_source_dataset_aliases_share_spec() -> None:
    legacy_datasets = {
        "droid_lerobot",
        "droid_lerobot_20260115_no_noops",
    }
    decomposed_datasets = {
        "droid_plus_lerobot_640x360_20260412",
        "droid_plus_lerobot_640x360_20260412_success",
        "droid_plus_lerobot_640x360_20260412_failure",
        "droid_lerobot__droid_plus_lerobot_640x360_20260412_success",
        "droid_lerobot__droid_plus_lerobot_640x360_20260412_failure",
        "droid_lerobot_decomposed__droid_plus_lerobot_640x360_20260412_success",
        "droid_lerobot_decomposed__droid_plus_lerobot_640x360_20260412_failure",
    }

    assert {
        name for name, spec_name in ACTION_BINARY_SPEC_BY_DATASET.items() if spec_name == "droid_lerobot"
    } == legacy_datasets
    assert {id(get_action_binary_spec(source_dataset)) for source_dataset in legacy_datasets} == {
        id(ACTION_BINARY_SPECS["droid_lerobot"])
    }
    assert {
        name for name, spec_name in ACTION_BINARY_SPEC_BY_DATASET.items() if spec_name == "droid_lerobot_decomposed"
    } == decomposed_datasets
    assert {id(get_action_binary_spec(source_dataset)) for source_dataset in decomposed_datasets} == {
        id(ACTION_BINARY_SPECS["droid_lerobot_decomposed"])
    }
    assert get_action_binary_spec("droid_lerobot__legacy_flat_example") is ACTION_BINARY_SPECS["droid_lerobot"]


@pytest.mark.L0
@pytest.mark.CPU
def test_robomind_franka_source_dataset_aliases_share_spec() -> None:
    expected_datasets = {"robomind-franka", "robomind_franka"}

    assert {
        name for name, spec_name in ACTION_BINARY_SPEC_BY_DATASET.items() if spec_name == "robomind_franka"
    } == expected_datasets
    assert {id(get_action_binary_spec(source_dataset)) for source_dataset in expected_datasets} == {
        id(ACTION_BINARY_SPECS["robomind_franka"])
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_robomind_franka_dual_source_dataset_aliases_share_spec() -> None:
    expected_datasets = {"robomind-franka-dual", "robomind_franka_dual"}

    assert {
        name for name, spec_name in ACTION_BINARY_SPEC_BY_DATASET.items() if spec_name == "robomind_franka_dual"
    } == expected_datasets
    assert {id(get_action_binary_spec(source_dataset)) for source_dataset in expected_datasets} == {
        id(ACTION_BINARY_SPECS["robomind_franka_dual"])
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_robomind_ur_source_dataset_aliases_share_spec() -> None:
    expected_datasets = {"robomind-ur", "robomind_ur"}

    assert {
        name for name, spec_name in ACTION_BINARY_SPEC_BY_DATASET.items() if spec_name == "robomind_ur"
    } == expected_datasets
    assert {id(get_action_binary_spec(source_dataset)) for source_dataset in expected_datasets} == {
        id(ACTION_BINARY_SPECS["robomind_ur"])
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_frame_decoder_matches_full_decode() -> None:
    action_data = _libero_action_data()
    payload = encode_action_bin(action_data, source_dataset="libero_10")
    ranged_body = payload[DEFAULT_ACT2_HEADER_SIZE_BYTES + 60 : DEFAULT_ACT2_HEADER_SIZE_BYTES + 3 * 60]

    ranged = decode_action_frames(ranged_body, source_dataset="libero_10")
    full = decode_action_bin(payload)
    np.testing.assert_array_equal(ranged["action"], full["action"][1:3])
    np.testing.assert_array_equal(ranged["state"], full["state"][1:3])


@pytest.mark.L0
@pytest.mark.CPU
def test_per_clip_data_is_packed_at_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    source_dataset = "action_with_intrinsics_test"
    spec_name = "action_with_intrinsics"
    monkeypatch.setitem(
        ACTION_BINARY_SPECS,
        spec_name,
        ActionBinarySpec(
            per_frame_fields=(ActionFieldSpec(name="action", shape=(2,)),),
            per_clip_fields=(ActionFieldSpec(name="intrinsics", shape=(4,)),),
        ),
    )
    monkeypatch.setitem(ACTION_BINARY_SPEC_BY_DATASET, source_dataset, spec_name)
    action_data = {
        "action": np.arange(6, dtype=np.float32).reshape(3, 2),
        "intrinsics": np.asarray([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
    }

    payload = encode_action_bin(action_data, source_dataset=source_dataset)
    tail_offset = DEFAULT_ACT2_HEADER_SIZE_BYTES + 3 * 2 * np.dtype("<f4").itemsize
    tail = payload[tail_offset:]

    assert len(tail) == 4 * np.dtype("<f4").itemsize
    per_clip = decode_action_per_clip(tail, source_dataset=source_dataset)
    full = decode_action_bin(payload)
    np.testing.assert_array_equal(per_clip["intrinsics"], action_data["intrinsics"])
    np.testing.assert_array_equal(full["intrinsics"], action_data["intrinsics"])


@pytest.mark.L0
@pytest.mark.CPU
def test_action_bin_supports_configured_header_size(monkeypatch: pytest.MonkeyPatch) -> None:
    source_dataset = "large_header_action_test"
    spec_name = "large_header_action"
    monkeypatch.setitem(
        ACTION_BINARY_SPECS,
        spec_name,
        ActionBinarySpec(
            per_frame_fields=(ActionFieldSpec(name="action", shape=(2,)),),
            per_clip_fields=(ActionFieldSpec(name="intrinsics", shape=(4,)),),
            header_size_bytes=4096,
        ),
    )
    monkeypatch.setitem(ACTION_BINARY_SPEC_BY_DATASET, source_dataset, spec_name)
    action_data = {
        "action": np.arange(6, dtype=np.float32).reshape(3, 2),
        "intrinsics": np.asarray([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
    }

    payload = encode_action_bin(action_data, source_dataset=source_dataset)
    spec = get_action_binary_spec(source_dataset)
    header = decode_action_bin_header(payload[: spec.header_size_bytes])

    assert spec.header_size_bytes == 4096
    assert header["frame_data_offset"] == spec.header_size_bytes
    assert header["per_clip_offset"] == spec.header_size_bytes + 3 * spec.frame_record_size_bytes
    with pytest.raises(ActionBinaryDecodeError, match="Truncated action-binary header"):
        decode_action_bin_header(payload[:DEFAULT_ACT2_HEADER_SIZE_BYTES])
    decoded = decode_action_bin(payload)
    np.testing.assert_array_equal(decoded["action"], action_data["action"])
    np.testing.assert_array_equal(decoded["intrinsics"], action_data["intrinsics"])


@pytest.mark.L0
@pytest.mark.CPU
def test_action_binary_contract_fingerprint_includes_header_size(monkeypatch: pytest.MonkeyPatch) -> None:
    source_dataset = "fingerprint_header_size_test"
    spec_name = "fingerprint_header_size"
    base_spec = ActionBinarySpec(per_frame_fields=(ActionFieldSpec(name="action", shape=(2,)),))
    monkeypatch.setitem(ACTION_BINARY_SPEC_BY_DATASET, source_dataset, spec_name)
    monkeypatch.setitem(ACTION_BINARY_SPECS, spec_name, base_spec)
    default_fingerprint = action_binary_contract_fingerprint((source_dataset,))

    monkeypatch.setitem(
        ACTION_BINARY_SPECS,
        spec_name,
        ActionBinarySpec(
            per_frame_fields=base_spec.per_frame_fields,
            header_size_bytes=4096,
        ),
    )

    assert action_binary_contract_fingerprint((source_dataset,)) != default_fingerprint


@pytest.mark.L0
@pytest.mark.CPU
def test_decoders_return_writable_owned_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    source_dataset = "single_field_writable_test"
    spec_name = "single_field_writable"
    monkeypatch.setitem(
        ACTION_BINARY_SPECS,
        spec_name,
        ActionBinarySpec(
            per_frame_fields=(ActionFieldSpec(name="action", shape=(2,)),),
            per_clip_fields=(ActionFieldSpec(name="intrinsics", shape=(4,)),),
        ),
    )
    monkeypatch.setitem(ACTION_BINARY_SPEC_BY_DATASET, source_dataset, spec_name)
    action_data = {
        "action": np.arange(6, dtype=np.float32).reshape(3, 2),
        "intrinsics": np.asarray([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
    }

    payload = encode_action_bin(action_data, source_dataset=source_dataset)
    spec = get_action_binary_spec(source_dataset)
    frame_end = DEFAULT_ACT2_HEADER_SIZE_BYTES + 3 * spec.frame_record_size_bytes

    _assert_writable_arrays(
        decode_action_frames(payload[DEFAULT_ACT2_HEADER_SIZE_BYTES:frame_end], source_dataset=source_dataset)
    )
    _assert_writable_arrays(decode_action_per_clip(payload[frame_end:], source_dataset=source_dataset))
    _assert_writable_arrays(decode_action_bin(payload))


@pytest.mark.L0
@pytest.mark.CPU
def test_webdataset_decoder_matches_bin_extension() -> None:
    payload = encode_action_bin(_libero_action_data(), source_dataset="libero_10")
    decoded = action_bin_decoder("uuid.bin", payload)

    assert decoded is not None
    np.testing.assert_array_equal(decoded["action"], _libero_action_data()["action"])
    assert action_bin_decoder("uuid.pickle", payload) is None


@pytest.mark.L0
@pytest.mark.CPU
def test_encoder_rejects_data_outside_registered_contract() -> None:
    with pytest.raises(ValueError, match="must be"):
        encode_action_bin({"action": np.zeros((2, 7))}, source_dataset="libero_10")
    with pytest.raises(ValueError, match="must have shape"):
        encode_action_bin(
            {"action": np.zeros((2, 6)), "state": np.zeros((2, 8))},
            source_dataset="libero_10",
        )


# ---------------------------------------------------------------------------
# VITRA ego4d hand-pose spec
# ---------------------------------------------------------------------------
# Replaces the earlier egoexo4d spec. Different drop, different layout: 84-dim
# QUATERNION rotations (embodiment_a's convention) rather than 189-dim flattened 3x3
# matrices, and camera_position/camera_rotation present rather than absent.
# Widths read from each resolution's own meta/info.json on 2026-07-30.


def _vitra_payload(num_frames: int) -> dict[str, np.ndarray]:
    spec = get_action_binary_spec("vitra_ego4d")
    return {
        f.name: np.arange(num_frames * f.shape[0], dtype=np.float32).reshape(num_frames, f.shape[0])
        for f in spec.per_frame_fields
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_vitra_ego4d_spec_matches_the_dataset_shapes() -> None:
    """All three resolutions report an identical feature set; this pins it."""
    widths = {f.name: f.shape[0] for f in get_action_binary_spec("vitra_ego4d").per_frame_fields}
    assert widths == {
        "hand_left_cam": 63,
        "hand_right_cam": 63,
        "hand_left_cam_rotation": 84,
        "hand_right_cam_rotation": 84,
        "hand_left_world": 63,
        "hand_right_world": 63,
        "hand_left_world_rotation": 84,
        "hand_right_world_rotation": 84,
        "camera_position": 3,
        "camera_rotation": 4,
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_vitra_ego4d_uses_quaternions_not_matrices() -> None:
    """The defect the replacement exists to prevent.

    The old egoexo4d spec declared 189-dim rotations. Encoding this drop with it
    would have mis-strided every frame -- silently, since a wrong stride
    reinterprets bytes rather than raising.
    """
    widths = {f.name: f.shape[0] for f in get_action_binary_spec("vitra_ego4d").per_frame_fields}
    assert widths["hand_left_cam_rotation"] == 84, "21 joints x 4 quaternion, not x 9 matrix"
    assert 189 not in widths.values()


@pytest.mark.L0
@pytest.mark.CPU
def test_vitra_ego4d_is_not_the_embodiment_a_spec() -> None:
    """Shares embodiment_a's quaternion convention but not its layout.

    The immutable VITRA v1 ACT2 contract has no per-clip tail, and VITRA carries
    world-frame hands that embodiment_a does not.
    """
    vitra = get_action_binary_spec("vitra_ego4d")
    embodiment_a = get_action_binary_spec("mar_09_4000hr_lerobot")
    assert vitra != embodiment_a
    assert vitra.per_clip_fields == ()
    assert embodiment_a.per_clip_fields != ()
    names = {f.name for f in vitra.per_frame_fields}
    assert {"hand_left_world", "hand_right_world_rotation"} <= names


@pytest.mark.L0
@pytest.mark.CPU
def test_vitra_ego4d_action_bin_round_trips() -> None:
    payload = _vitra_payload(4)
    decoded = decode_action_bin(encode_action_bin(payload, source_dataset="vitra_ego4d"))
    for name, arr in payload.items():
        np.testing.assert_allclose(decoded[name], arr)


@pytest.mark.L0
@pytest.mark.CPU
def test_vitra_ego4d_resolution_dirs_stay_unregistered() -> None:
    """Roots are .../processed/ego4d/<resolution>/, so the inferred name is the
    RESOLUTION. Registering "1440x1080" would hand this 595-value stride to any
    dataset with a same-named directory; --source-dataset vitra_ego4d is required.

    The old egoexo4d key must be GONE, not merely superseded: a stale plan naming
    it would otherwise cut real data with 189-dim rotations.
    """
    assert get_action_binary_spec("vitra_ego4d") is get_action_binary_spec("VITRA_ego4d")
    for never in ("1440x1080", "1920x1080", "1920x1440", "ego4d", "processed", "egoexo4d", "vitra"):
        with pytest.raises(ValueError, match="No action-binary spec registered"):
            get_action_binary_spec(never)


@pytest.mark.L0
@pytest.mark.CPU
def test_production_population_name_resolves_through_its_family() -> None:
    assert (
        get_action_binary_spec_name("robomind_franka_dual__benchmark1_1_release_franka_fr3_dual")
        == "robomind_franka_dual"
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_embodiment_a_46000h_mono_no_wrist_resolves_to_the_embodiment_a_spec() -> None:
    """Verified against the real shard_00 parquets: six per-frame columns matching
    embodiment_a exactly (84-dim quaternion rotations, camera_position 3, camera_rotation 4)
    and camera_intrinsics len 8 for the per-clip tail. Single observation.images.main
    view -- "mono, no wrist" is about which VIDEO views exist, not the action columns.
    """
    spec = get_action_binary_spec("20260509_46000h_everyday_mono_no_wrist_lerobot")

    assert spec == get_action_binary_spec("feb_08_500hr_lerobot_no_bframes")
    assert {f.name: f.shape[0] for f in spec.per_frame_fields} == {
        "hand_left_cam": 63,
        "hand_right_cam": 63,
        "hand_left_cam_rotation": 84,
        "hand_right_cam_rotation": 84,
        "camera_position": 3,
        "camera_rotation": 4,
    }
    assert [f.name for f in spec.per_clip_fields] == ["intrinsics"]


@pytest.mark.L0
@pytest.mark.CPU
def test_v0_is_not_a_registered_dataset_name() -> None:
    """That dataset's root ends in /v0/, so "v0" is the folder leaf an operator could
    copy off the input path. It must NOT resolve -- silently cutting under a bogus
    name would write clip uuids that no later run reproduces, and a version-shaped
    name is not stable enough to key the incremental ingest ledger. The cut aborts and
    the operator passes the drop's registered name instead.
    """
    with pytest.raises(ValueError, match="No action-binary spec registered"):
        get_action_binary_spec("v0")


# ---------------------------------------------------------------------------------
# The 2026-07 registration batch. Every expectation below is the width read off that
# dataset's own first data parquet via the remote footer probe, so these tests fail if
# a spec is edited to a shape the data does not have.
# ---------------------------------------------------------------------------------

_BATCH_PER_FRAME_WIDTHS: dict[str, dict[str, int]] = {
    "bridge_raw": {"action": 7, "state": 7},
    "bridge_raw_clean": {"action": 7, "state": 7},
    "bridge_orig_lerobot_20260111": {"action": 7, "state": 8},
    "ABC-130k_lerobot_20260725": {"action": 14, "state": 14},
    "MolmoAct2-BimanualYAM-Dataset": {"action": 14, "state": 14},
    "molmoact2_bimanual_yam__MolmoAct2-BimanualYAM-Dataset": {"action": 14, "state": 14},
    "x_humanoid__X-Humanoid": {"action": 14, "state": 14},
    "x_humanoid__X-Humanoid_RoboMIND2.0-Agilex-mobile_align_and_place_blue_bins_from_left_to_right": {
        "action": 14,
        "state": 14,
    },
    "x_humanoid_a18_s18__X-Humanoid_RoboMIND2.0-Franka-Part-3_place_coke_bottle_on_tray": {
        "action": 18,
        "state": 18,
    },
    "x_humanoid__X-Humanoid_RoboMIND2.0-Franka-Part-3_place_coke_bottle_on_tray": {
        "action": 18,
        "state": 18,
    },
    "x_humanoid_a16_s16__X-Humanoid_RoboMIND2.0-Franka-sim_103-right_arm_grasp_cup_and_left_arm_grasp_milk_box": {
        "action": 16,
        "state": 16,
    },
    "x_humanoid__X-Humanoid_RoboMIND2.0-Franka-sim_103-right_arm_grasp_cup_and_left_arm_grasp_milk_box": {
        "action": 16,
        "state": 16,
    },
    "x_humanoid_tienkung__X-Humanoid_RoboMIND2.0-Tienkung_release_door_handle": {
        "action": 26,
        "state": 26,
    },
    "x_humanoid__X-Humanoid_RoboMIND2.0-Tienkung_release_door_handle": {
        "action": 26,
        "state": 26,
    },
    "x_humanoid__X-Humanoid_RoboMIND2.0-Tienkung_flip_black_knob_to_close_circuit": {
        "action": 26,
        "state": 26,
    },
    "x_humanoid__X-Humanoid_RoboMIND2.0-Tienkung_open_pot_and_put_corn_in": {
        "action": 16,
        "state": 16,
    },
    "x_humanoid__X-Humanoid_RoboMIND2.0-Tienkung_pick_switch_part_from_conveyor_to_tray": {
        "action": 16,
        "state": 16,
    },
    "x_humanoid_tienkung_sim__X-Humanoid_RoboMIND2.0-Tienkung-sim_RoboMIND2.0-Tienkung-sim_101-pick_cube_into_plate": {
        "action": 26,
        "state": 38,
    },
    "x_humanoid__X-Humanoid_RoboMIND2.0-Tienkung-sim_RoboMIND2.0-Tienkung-sim_101-pick_cube_into_plate": {
        "action": 26,
        "state": 38,
    },
    "x_humanoid_ur5_dex__X-Humanoid_RoboMIND2.0-UR5-Dex_box_in_the_basket": {
        "action": 36,
        "state": 36,
    },
    "x_humanoid__X-Humanoid_RoboMIND2.0-UR5-Dex_box_in_the_basket": {
        "action": 36,
        "state": 36,
    },
    "robodojo__robodojo_20260907_sim_arx_x5": {"action": 14, "state": 14},
    "robodojo__robodojo_20260907_real_arx_x5": {"action": 14, "state": 14},
    "robodojo__robodojo_20260907_real_piper": {"action": 14, "state": 14},
    "robodojo__robodojo_20260907_real_piper_x": {"action": 14, "state": 14},
    "pusht__pusht_image_20260102": {"action": 2, "state": 2},
    "robocasa": {"action": 12, "state": 16},
    "XDOF_YAM_v5": {"action": 46, "state": 46},
    "XDOF_YAM_v5_20260625": {"action": 46, "state": 46},
    "XDOF_YAM_v5_annotated_20260429": {"action": 64, "state": 64},
    "behavior_1k_demos__behavior-1k-2026-challenge-demos": {"action": 23, "state": 61},
    "Behavior-challenge": {"action": 23, "state": 256},
    "EmbodimentCWorld_20260208": {"action": 22, "state": 32},
    "embodiment_c__EmbodimentCWorld_20260208_agibot-custom": {"action": 22, "state": 32},
    "EmbodimentCWorld_20260208_dexhand": {"action": 32, "state": 42},
    "embodiment_c_dexhand__EmbodimentCWorld_20260208_agibot-offshelf-deprecated_20251031_500h_dexhand_task_1226": {
        "action": 32,
        "state": 42,
    },
    "EmbodimentCWorld_20260208_ext": {"action": 36, "state": 94},
    "embodiment_c_gripper_ext": {"action": 36, "state": 94},
    "embodiment_c_ext__EmbodimentCWorld_20260208_agibot-custom-ext": {"action": 36, "state": 94},
    "agibot_2026_a40_s169__AgiBotWorld2026_20260727_ImitationLearning_CommercialSpaces_task_3400_313498_314085": {
        "action": 40,
        "state": 169,
    },
    "agibot_2026_a40_s162__AgiBotWorld2026_20260727_ImitationLearning_CommercialSpaces_task_3400_346206_347749": {
        "action": 40,
        "state": 162,
    },
    "agibot_2026_a44_s169__AgiBotWorld2026_20260727_RichInteraction_CommercialSpaces_task_4158_387881_388058": {
        "action": 44,
        "state": 169,
    },
    "agibot_2026_a44_s162__AgiBotWorld2026_20260727_RichInteraction_CommercialSpaces_task_4158_408907_409243": {
        "action": 44,
        "state": 162,
    },
    "agibot_2026_a44_s193__AgiBotWorld2026_20260727_ImitationLearning_CommercialSpaces_task_4542_465501_467318": {
        "action": 44,
        "state": 193,
    },
    "agibot_2026_a44_s216__AgiBotWorld2026_20260727_ReinforcementLearning_Home_task_12173_12105429_14973988": {
        "action": 44,
        "state": 216,
    },
    "human_and_robot__HumanAndRobot_lerobot": {"action": 7, "state": 8, "state_end_effector": 7},
    "umi_lerobot": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "data_scaling_law": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "data_scaling_laws": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "exumi": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_on_legs": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "maniwav": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "vitamin": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "fastumi_single_arm": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "fastumi_100k_single_arm": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "mvumi": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "touch_in_the_wild": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_lerobot__data_scaling_law": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_lerobot__data_scaling_laws": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_lerobot__exumi": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_lerobot__umi_on_legs": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_lerobot__maniwav": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_lerobot__umi": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_lerobot__vitamin": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_lerobot__fastumi_single_arm": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_lerobot__fastumi_100k_single_arm": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_lerobot__mvumi": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "umi_lerobot__touch_in_the_wild": {
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "fastumi_dual_arm__fastumi_100k_dual_arm": {
        "left_gripper_width_m": 1,
        "left_main_camera_trajectory_xyz_wxyz": 7,
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "fastumi_100k_dual_arm": {
        "left_gripper_width_m": 1,
        "left_main_camera_trajectory_xyz_wxyz": 7,
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    },
    "maniparena_sim": {"action": 28, "state": 28},
    "maniparena_real": {"action": 56, "state": 56},
    "maniparena_real_mobile": {"action": 62, "state": 62},
    "maniparena_sim__maniparena_dataset_20260727_sim": {"action": 28, "state": 28},
    "maniparena_real__maniparena_dataset_20260727_real_execution_reasoning": {"action": 56, "state": 56},
    "maniparena_real_mobile__maniparena_dataset_20260727_real_mobile_manipulation": {"action": 62, "state": 62},
}


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("dataset,widths", sorted(_BATCH_PER_FRAME_WIDTHS.items()))
def test_batch_specs_match_the_probed_parquet_widths(dataset: str, widths: dict[str, int]) -> None:
    spec = get_action_binary_spec(dataset)
    assert {f.name: f.shape[0] for f in spec.per_frame_fields} == widths


@pytest.mark.L0
@pytest.mark.CPU
def test_agibot_alpha_and_beta_group_the_source_columns_without_losing_values() -> None:
    """The source splits Alpha/Beta into 16 columns, which will not fit in the default
    1024-byte ACT2 header. They are grouped into 6 fields; the grouping must preserve
    every value, so the totals still have to match the probed source widths."""
    spec = get_action_binary_spec("AgiBotWorld-Alpha_20260319")
    assert spec == get_action_binary_spec("AgiBotWorld-Beta_20260102")
    widths = {f.name: f.shape[0] for f in spec.per_frame_fields}
    assert len(widths) == 6
    # actions.*: joint 14 + effector 2 + two end positions 2x3 + two end
    # orientations 2x4 + head 2 + waist 2 + robot.velocity 2.
    assert widths["action_joint"] == 14
    assert widths["action_end_effector"] == 22
    assert widths["action_joint"] + widths["action_end_effector"] == 14 + 2 + 2 * 3 + 2 * 4 + 2 + 2 + 2
    # observation.states.*: joint 14, joint.current_value 14, effector 2 + two
    # end positions 2x3 + two end orientations 2x4 + head 2 + waist 2, plus robot
    # position 3 + orientation 4.
    assert widths["state_joint"] == 14
    assert widths["state_joint_current"] == 14
    assert widths["state_end_effector"] == 20
    assert widths["state_robot"] == 3 + 4
    assert sum(v for k, v in widths.items() if k.startswith("state_")) == 55


@pytest.mark.L0
@pytest.mark.CPU
def test_the_agibot_drops_are_not_one_spec() -> None:
    """Sharing a family name is not evidence of sharing a layout, and a wrong stride
    reinterprets bytes instead of erroring."""
    alpha = get_action_binary_spec("AgiBotWorld-Alpha_20260319")
    gear = get_action_binary_spec("EmbodimentCWorld_20260208")
    gear_dexhand = get_action_binary_spec("EmbodimentCWorld_20260208_dexhand")
    gear_ext = get_action_binary_spec("EmbodimentCWorld_20260208_ext")
    y2026_layouts = [
        get_action_binary_spec("agibot_2026_a40_s169__AgiBotWorld2026_20260727_example"),
        get_action_binary_spec("agibot_2026_a40_s162__AgiBotWorld2026_20260727_example"),
        get_action_binary_spec("agibot_2026_a44_s169__AgiBotWorld2026_20260727_example"),
        get_action_binary_spec("agibot_2026_a44_s162__AgiBotWorld2026_20260727_example"),
        get_action_binary_spec("agibot_2026_a44_s193__AgiBotWorld2026_20260727_example"),
        get_action_binary_spec("agibot_2026_a44_s216__AgiBotWorld2026_20260727_example"),
    ]
    assert len({s.per_frame_value_count for s in (alpha, gear, gear_dexhand, gear_ext, *y2026_layouts)}) == 10
    assert gear_ext is get_action_binary_spec("embodiment_c_gripper_ext")
    with pytest.raises(ValueError, match="No action-binary spec registered"):
        get_action_binary_spec("AgiBotWorld2026_20260727")
    with pytest.raises(ValueError, match="No action-binary spec registered"):
        get_action_binary_spec("agibot_2026__AgiBotWorld2026_20260727")


@pytest.mark.L0
@pytest.mark.CPU
def test_the_two_behavior_drops_are_not_one_spec() -> None:
    """Same action width (23), 4x different state width -- must not share a spec."""
    demos = get_action_binary_spec("behavior-1k-2026-challenge-demos")
    challenge = get_action_binary_spec("Behavior-challenge")
    assert demos != challenge
    assert demos.per_frame_value_count != challenge.per_frame_value_count


@pytest.mark.L0
@pytest.mark.CPU
def test_maniparena_real_and_sim_are_not_one_spec() -> None:
    """ManipArena parents mix sim/real and real sub-layouts, so split roots."""
    sim = get_action_binary_spec("maniparena_sim__maniparena_dataset_20260727_sim")
    real = get_action_binary_spec("maniparena_real__maniparena_dataset_20260727_real_execution_reasoning")
    real_mobile = get_action_binary_spec("maniparena_real_mobile__maniparena_dataset_20260727_real_mobile_manipulation")
    assert sim != real
    assert real != real_mobile
    assert {f.name: f.shape[0] for f in sim.per_frame_fields} == {"action": 28, "state": 28}
    assert {f.name: f.shape[0] for f in real.per_frame_fields} == {"action": 56, "state": 56}
    assert {f.name: f.shape[0] for f in real_mobile.per_frame_fields} == {"action": 62, "state": 62}
    with pytest.raises(ValueError, match="No action-binary spec registered"):
        get_action_binary_spec("maniparena_dataset_20260727")
    with pytest.raises(ValueError, match="No action-binary spec registered"):
        get_action_binary_spec("maniparena_real__maniparena_dataset_20260727_real")


@pytest.mark.L0
@pytest.mark.CPU
def test_canonical_spec_prefixed_source_dataset_names_resolve_without_registering_raw_leaves() -> None:
    """The reprocessing manifest writes source_dataset as <spec>__<stable_id>.

    That explicit name may resolve through its spec prefix, but the raw inferred
    leaf names remain unregistered so accidental generic names still abort.
    """
    assert get_action_binary_spec("embodiment_a__20260509_46000h_everyday_mono_no_wrist_lerobot") is get_action_binary_spec(
        "20260509_46000h_everyday_mono_no_wrist_lerobot"
    )
    assert get_action_binary_spec("xdof_yam_v5__xdof.a1_2025-11-05_05-50-45_USA") is get_action_binary_spec(
        "XDOF_YAM_v5"
    )
    assert get_action_binary_spec("umi_lerobot__data_scaling_laws") is get_action_binary_spec("umi_lerobot")
    assert get_action_binary_spec("umi_lerobot__exumi") is get_action_binary_spec("umi_lerobot")
    assert get_action_binary_spec("abc_130k__ABC-130k_lerobot_train_realsense_20260725") is get_action_binary_spec(
        "ABC-130k_lerobot_20260725"
    )

    for raw_leaf in ("v0", "real", "sim", "success", "failure", "train"):
        with pytest.raises(ValueError, match="No action-binary spec registered"):
            get_action_binary_spec(raw_leaf)

    with pytest.raises(ValueError, match="No action-binary spec registered"):
        get_action_binary_spec("not_a_spec__some_folder")


@pytest.mark.L0
@pytest.mark.CPU
def test_registered_dataset_alias_to_unknown_spec_does_not_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    source_dataset = "x_humanoid__some_task"
    monkeypatch.setitem(ACTION_BINARY_SPEC_BY_DATASET, source_dataset, "typo_x_humanoid")

    with pytest.raises(ValueError, match="registered to unknown action-binary spec"):
        get_action_binary_spec(source_dataset)


@pytest.mark.L0
@pytest.mark.CPU
def test_unknown_legacy_x_humanoid_embodiment_does_not_use_family_prefix_fallback() -> None:
    with pytest.raises(ValueError, match="No action-binary spec registered"):
        get_action_binary_spec("x_humanoid__X-Humanoid_RoboMIND2.0-UnknownEmbodiment_some_task")


@pytest.mark.L0
@pytest.mark.CPU
def test_fastumi_dual_arm_keeps_both_arms() -> None:
    spec = get_action_binary_spec("fastumi_dual_arm__fastumi_100k_dual_arm")
    widths = {f.name: f.shape[0] for f in spec.per_frame_fields}
    assert widths == {
        "left_gripper_width_m": 1,
        "left_main_camera_trajectory_xyz_wxyz": 7,
        "right_gripper_width_m": 1,
        "right_main_camera_trajectory_xyz_wxyz": 7,
    }
    assert get_action_binary_spec("fastumi_100k_dual_arm") is spec


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("source_dataset", "spec_name", "action_width", "state_width"),
    [
        ("hf_so100_single_arm__so100-single-arm-midtrain", "hf_so100_single_arm", 6, 6),
        ("hf_so101_single_arm__so101-single-arm-midtrain", "hf_so101_single_arm", 6, 6),
        ("hf_so101_bimanual__so101-bimanual-midtrain", "hf_so101_bimanual", 12, 12),
        ("geniesim3__GenieSim3.0_filtered_20260810", "geniesim3", 40, 186),
    ],
)
def test_new_hf_so_and_geniesim3_specs_round_trip(
    source_dataset: str,
    spec_name: str,
    action_width: int,
    state_width: int,
) -> None:
    spec = get_action_binary_spec(source_dataset)
    assert spec is ACTION_BINARY_SPECS[spec_name]
    assert {field.name: field.shape[0] for field in spec.per_frame_fields} == {
        "action": action_width,
        "state": state_width,
    }

    payload = {
        "action": np.arange(3 * action_width, dtype=np.float32).reshape(3, action_width),
        "state": np.arange(3 * state_width, dtype=np.float32).reshape(3, state_width) + 1000,
    }
    blob = encode_action_bin(payload, source_dataset=source_dataset)
    header = decode_action_bin_header(blob)
    assert header["source_dataset"] == source_dataset
    assert header["spec_name"] == spec_name

    decoded = decode_action_frames(blob[spec.header_size_bytes :], source_dataset)
    np.testing.assert_allclose(decoded["action"], payload["action"])
    np.testing.assert_allclose(decoded["state"], payload["state"])


@pytest.mark.L0
@pytest.mark.CPU
def test_web_human_action_drop_name_and_family_name_agree() -> None:
    """Either spelling an operator passes as --source-dataset must resolve."""
    assert get_action_binary_spec("260522_100k_rawVideos") is get_action_binary_spec("WebHumanAction")


@pytest.mark.L0
@pytest.mark.CPU
def test_web_human_action_covers_both_the_body_and_hands_branches() -> None:
    """One spec for both branches, checked rather than assumed.

    .../260522_100k_rawVideos/ holds body/ and hands/ (plus logs/). Probing only
    one branch is how a family gets a spec that is wrong for its sibling -- as
    AgiBot and BEHAVIOR both did in this batch. Verified 2026-07-30 by reading a
    parquet from each: identical 10 columns, 854 per-frame values.
    """
    spec = get_action_binary_spec("WebHumanAction")
    assert spec.per_frame_value_count == 854
    assert len(spec.per_frame_fields) == 10


@pytest.mark.L0
@pytest.mark.CPU
def test_web_human_action_is_not_the_embodiment_a_spec() -> None:
    """The immutable WebHumanAction v1 ACT2 contract retains its empty per-clip
    tail and its body fields, so it remains distinct from embodiment_a."""
    web = get_action_binary_spec("WebHumanAction")
    embodiment_a = get_action_binary_spec("mar_02_1000hr_lerobot")
    assert web != embodiment_a
    assert web.per_clip_fields == ()
    widths = {f.name: f.shape[0] for f in web.per_frame_fields}
    assert widths["hand_left_cam_rotation"] == 84, "embodiment_a quaternions, not VITRA matrices"
    assert widths["soma_body_cam"] == 234
    assert widths["soma_body_cam_rotation"] == 312


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("legacy_source", "legacy_spec_name", "variant_source", "variant_spec_name"),
    [
        (
            "vitra_ego4d__ego4d",
            "vitra_ego4d",
            "vitra_ego4d_v2__ego4d",
            "vitra_ego4d_v2",
        ),
        (
            "web_human_action__260522_100k_rawVideos",
            "web_human_action",
            "web_human_action_v2__260522_100k_rawVideos",
            "web_human_action_v2",
        ),
    ],
)
def test_v2_variants_are_additive_and_round_trip(
    legacy_source: str,
    legacy_spec_name: str,
    variant_source: str,
    variant_spec_name: str,
) -> None:
    legacy = get_action_binary_spec(legacy_source)
    variant = get_action_binary_spec(variant_source)

    assert get_action_binary_spec_name(legacy_source) == legacy_spec_name
    assert get_action_binary_spec_name(variant_source) == variant_spec_name
    assert legacy.per_clip_fields == ()
    assert variant.per_frame_fields == legacy.per_frame_fields
    assert variant.per_clip_fields == (ActionFieldSpec(name="intrinsics", shape=(8,)),)

    payload = {
        field.name: np.arange(3 * field.value_count, dtype=np.float32).reshape(3, *field.shape)
        for field in variant.per_frame_fields
    }
    payload["intrinsics"] = np.arange(8, dtype=np.float32) + 0.5
    blob = encode_action_bin(payload, source_dataset=variant_source)
    header = decode_action_bin_header(blob)
    assert header["source_dataset"] == variant_source
    assert header["spec_name"] == variant_spec_name
    assert header["per_clip_size_bytes"] == 8 * np.dtype("<f4").itemsize
    assert [(field["name"], field["shape"]) for field in header["per_clip_fields"]] == [("intrinsics", [8])]

    decoded = decode_action_bin(blob)
    for name, expected in payload.items():
        np.testing.assert_allclose(decoded[name], expected)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "leaf",
    [
        "task_327",
        "behavior1k-task0000",
        "fold_towel",
        "20250820",
        "failure",
        # WebHumanAction nests as <drop>/{body,hands}/<res>/<fps>/shard_NN, so the
        # directory holding the shards is an fps dir. Verified 2026-07-30 against the
        # real path: "30fps", "24fps" and "260522_100k_rawVideos" are the leaf names
        # available off that path.
        # An fps or resolution directory name is about as generic as a key can be.
        "30fps",
        "24fps",
        "1280x720",
        "body",
        "hands",
        "so100-single-arm-midtrain",
        "so101-single-arm-midtrain",
        "so101-bimanual-midtrain",
        "GenieSim3.0_filtered_20260810",
    ],
)
def test_nested_root_leaf_names_stay_unregistered(leaf: str) -> None:
    """These drops nest their LeRobot root several levels down, so the leaf on the
    input path is not the drop name. Registering the leaves is impossible (35-472 per
    drop) and unsafe -- "failure" in particular would hand DROID's stride to any other
    drop with a failure/ split. The cut must abort so the operator passes the drop's
    registered name.
    """
    with pytest.raises(ValueError, match="No action-binary spec registered"):
        get_action_binary_spec(leaf)


@pytest.mark.L0
@pytest.mark.CPU
def test_embodiment_b_20260828_uses_a_larger_header_and_round_trips() -> None:
    """embodiment_b_20260828's 20 per-frame fields encode to a header over the 1024-byte
    default (1556 bytes), so the spec raises header_size_bytes to 2048 instead of
    packing fields into wider groups. Pin both the field set and the round trip."""
    source_dataset = "embodiment_b_20260828__embodiment_b_20260828"
    spec = get_action_binary_spec(source_dataset)
    assert spec is ACTION_BINARY_SPECS["embodiment_b_20260828"]
    assert spec.header_size_bytes == 2048
    assert spec.per_clip_fields == ()

    widths = {f.name: f.shape[0] for f in spec.per_frame_fields}
    assert widths == {
        "state_arm_end_position": 14,
        "state_effector_position": 2,
        "state_head_position": 7,
        "state_head_effort": 7,
        "state_head_velocity": 7,
        "state_arm_current_value": 14,
        "state_arm_position": 14,
        "state_arm_velocity": 14,
        "state_arm_effort": 14,
        "state_waist_position": 7,
        "state_waist_velocity": 7,
        "state_waist_effort": 7,
        "state_base_position": 7,
        "state_base_position_drift": 7,
        "action_arm_position": 14,
        "action_end_position": 14,
        "action_effector_position": 2,
        "action_head_position": 7,
        "action_waist_position": 7,
        "action_base_velocity": 6,
    }

    payload = {
        field.name: np.arange(3 * field.value_count, dtype=np.float32).reshape(3, *field.shape)
        for field in spec.per_frame_fields
    }
    blob = encode_action_bin(payload, source_dataset=source_dataset)
    header = decode_action_bin_header(blob)
    assert header["source_dataset"] == source_dataset
    assert header["spec_name"] == "embodiment_b_20260828"
    assert header["frame_data_offset"] == 2048

    for decoded in (decode_action_bin(blob), decode_action_frames(blob[spec.header_size_bytes :], source_dataset)):
        for name, expected in payload.items():
            np.testing.assert_allclose(decoded[name], expected)


@pytest.mark.L0
@pytest.mark.CPU
def test_batch_specs_round_trip_through_the_binary() -> None:
    """A spec that cannot encode/decode its own declared shape is not registered."""
    for dataset in (
        "AgiBotWorld-Alpha_20260319",
        "WebHumanAction",
        "umi_lerobot",
        "fastumi_dual_arm__fastumi_100k_dual_arm",
        "MolmoAct2-BimanualYAM-Dataset",
        "maniparena_real__maniparena_dataset_20260727_real_execution_reasoning",
        "maniparena_real_mobile__maniparena_dataset_20260727_real_mobile_manipulation",
        "Behavior-challenge",
        "libero__libero_90",
        "x_humanoid__X-Humanoid_RoboMIND2.0-Franka-Part-3_place_coke_bottle_on_tray",
        "x_humanoid_a16_s16__X-Humanoid_RoboMIND2.0-Franka-sim_103-right_arm_grasp_cup_and_left_arm_grasp_milk_box",
        "x_humanoid__X-Humanoid_RoboMIND2.0-Tienkung_flip_black_knob_to_close_circuit",
        "x_humanoid__X-Humanoid_RoboMIND2.0-Tienkung_pick_switch_part_from_conveyor_to_tray",
        "x_humanoid_tienkung__X-Humanoid_RoboMIND2.0-Tienkung_release_door_handle",
        "x_humanoid_tienkung_sim__X-Humanoid_RoboMIND2.0-Tienkung-sim_RoboMIND2.0-Tienkung-sim_101-pick_cube_into_plate",
        "x_humanoid_ur5_dex__X-Humanoid_RoboMIND2.0-UR5-Dex_box_in_the_basket",
    ):
        spec = get_action_binary_spec(dataset)
        payload = {
            f.name: np.arange(3 * f.shape[0], dtype=np.float32).reshape(3, f.shape[0]) for f in spec.per_frame_fields
        }
        blob = encode_action_bin(payload, source_dataset=dataset)
        # decode_action_bin takes the whole blob; decode_action_frames takes only the
        # frame records, so it needs the header stripped. Exercise both.
        for decoded in (decode_action_bin(blob), decode_action_frames(blob[spec.header_size_bytes :], dataset)):
            for name, arr in payload.items():
                np.testing.assert_allclose(decoded[name], arr)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("dataset", sorted(ACTION_BINARY_SPEC_BY_DATASET))
def test_every_registered_dataset_header_fits_the_configured_header(dataset: str) -> None:
    """Encoding must fail before cutting if a dataset's JSON header no longer fits."""
    spec = get_action_binary_spec(dataset)
    payload = {f.name: np.zeros((1, *f.shape), dtype=np.float32) for f in spec.per_frame_fields}
    payload.update({f.name: np.zeros(f.shape, dtype=np.float32) for f in spec.per_clip_fields})
    blob = encode_action_bin(payload, source_dataset=dataset)
    header_length = int.from_bytes(blob[4:8], "little")
    assert header_length <= spec.header_size_bytes - 8

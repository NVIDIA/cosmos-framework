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

"""Output contract of the standalone action modes: receipt content and the two ``--debug`` dumps.

Pins ``action_content`` to the legacy ``detach().cpu().tolist()`` expression, the ``output.safetensors`` bytes the
``action`` payload produces through ``save_data``, and the key split of an action ``sample_data`` dump (tensors
vs pickle, ``action_processing_record`` dropped) on batches built by the ported ``get_action_sample_data`` from the
synthetic clip of ``preprocessing/action_test.py``. Everything runs on the CPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import safetensors.torch
import torch

from cosmos_framework.inference.postprocessing import debug_data
from cosmos_framework.inference.postprocessing.action_outputs import (
    action_content,
    action_output_payload,
    action_sample_data,
)
from cosmos_framework.inference.postprocessing.debug_data import compare_debug_dumps, save_data
from cosmos_framework.inference.preprocessing.action_test import (
    CLIP_FRAMES,
    DOMAIN_RAW_DIM,
    FPS,
    MAX_ACTION_DIM,
    TARGET_H,
    TARGET_W,
    _sample,
    _synthetic_pixels,
    _write_actions,
)
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

CHUNK = 4
GENERATED_MODES = (ModelMode.INVERSE_DYNAMICS, ModelMode.WAM)
ALL_MODES = (ModelMode.FORWARD_DYNAMICS, *GENERATED_MODES)
# save_data's split of the legacy action batch (action_outputs.py module comment).
SAFETENSORS_KEYS = {"raw_action_dim[0]", "conditioning_fps[0]", "image_size", "domain_id[0]"}
PICKLE_KEYS = ["video", "action", "mode", "ai_caption", "prompt", "sequence_plan"]


@pytest.fixture(scope="module")
def clip_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torchvision_io = pytest.importorskip("torchvision.io")
    path = tmp_path_factory.mktemp("action_outputs_media") / "clip.mp4"
    torchvision_io.write_video(str(path), torch.from_numpy(_synthetic_pixels(CLIP_FRAMES)), fps=FPS)
    return path


def _batch(mode: ModelMode, clip_path: Path, tmp_path: Path) -> dict[str, Any]:
    action_path = None
    if mode is ModelMode.FORWARD_DYNAMICS:
        action_path = tmp_path / "actions.json"
        _write_actions(action_path, CHUNK, DOMAIN_RAW_DIM)
    return _sample(mode, vision_path=clip_path, action_path=action_path, chunk=CHUNK)


def _dump(data: dict[str, Any], directory: Path, name: str) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    return save_data(data, output_dir=directory, output_name=name)


# --- content["action"] -------------------------------------------------------------------------------------------


def test_action_content_is_the_legacy_expression_and_json_round_trips() -> None:
    action = torch.randn(16, 10, dtype=torch.float32, requires_grad=True)  # [T,D_raw]
    content = action_content(action)

    assert content == action.detach().cpu().tolist()
    assert len(content) == 16 and all(len(row) == 10 and all(type(x) is float for x in row) for row in content)
    # The receipt is JSON; float32 values survive the text round trip exactly (repr-based float encoding).
    assert json.loads(json.dumps(content)) == content
    assert torch.equal(torch.tensor(content, dtype=torch.float32), action.detach())


# --- output.* ------------------------------------------------------------------------------------------------------


def test_action_output_payload_dumps_exactly_the_action_tensor(tmp_path: Path) -> None:
    action = torch.randn(10, 16).t()  # [16,10], non-contiguous: save_data makes it contiguous as the original did
    assert not action.is_contiguous()

    files = _dump(action_output_payload(action), tmp_path / "dump", "output")

    assert files == [tmp_path / "dump" / "output.safetensors"]
    assert not (tmp_path / "dump" / "output.pickle").exists()
    reference = tmp_path / "reference.safetensors"
    safetensors.torch.save_file({"action": action.contiguous()}, str(reference))
    assert files[0].read_bytes() == reference.read_bytes()
    loaded = safetensors.torch.load_file(str(files[0]))
    assert list(loaded) == ["action"] and torch.equal(loaded["action"], action)


def test_output_dump_with_vision_holds_the_two_legacy_keys_in_either_merge_order(tmp_path: Path) -> None:
    vision = torch.rand(3, CHUNK + 1, 32, 48)  # [C,T,H,W], the guardrailed frames in [0, 1]
    action = torch.randn(CHUNK, DOMAIN_RAW_DIM)  # [T,D_raw]

    # The original's dict order was action, vision (vision popped and re-inserted, inference.py:2978, :3002); the
    # route merges the action payload into its {"vision": vision} dump. Same bytes either way.
    legacy_order = _dump({**action_output_payload(action), "vision": vision}, tmp_path / "legacy", "output")
    route_order = _dump({"vision": vision, **action_output_payload(action)}, tmp_path / "route", "output")

    assert legacy_order == [tmp_path / "legacy" / "output.safetensors"]
    assert route_order == [tmp_path / "route" / "output.safetensors"]
    assert legacy_order[0].read_bytes() == route_order[0].read_bytes()
    assert set(safetensors.torch.load_file(str(route_order[0]))) == {"action", "vision"}
    assert not (tmp_path / "route" / "output.pickle").exists()

    report = compare_debug_dumps(legacy_order[0], route_order[0])
    assert report["exact"] is True
    assert report["tensor_keys"] == {"only_in_original": [], "only_in_current": []}
    assert report["pickle"] == {"original": False, "current": False, "equal": True, "differences": []}

    # forward_dynamics returns no action: its dump is the vision-only dump the vision modes write today.
    vision_only = _dump({"vision": vision}, tmp_path / "fd", "output")
    report = compare_debug_dumps(legacy_order[0], vision_only[0])
    assert report["exact"] is False
    assert report["tensor_keys"] == {"only_in_original": ["action"], "only_in_current": []}


# --- sample_data.* -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ALL_MODES, ids=[mode.value for mode in ALL_MODES])
def test_action_sample_data_dump_key_split(mode: ModelMode, clip_path: Path, tmp_path: Path) -> None:
    batch = _batch(mode, clip_path, tmp_path)
    payload = action_sample_data(batch)

    assert list(payload) == ["video", "action", "raw_action_dim", "action_processing_record", *PICKLE_KEYS[2:4]] + [
        "prompt",
        "conditioning_fps",
        "image_size",
        "domain_id",
        "sequence_plan",
    ]
    assert list(payload) == list(batch)  # get_action_sample_data already builds the legacy order
    assert all(payload[key] is batch[key] for key in batch)

    files = _dump(payload, tmp_path / "dump", "sample_data")
    safetensors_path, pickle_path = (
        tmp_path / "dump" / "sample_data.safetensors",
        tmp_path / "dump" / "sample_data.pickle",
    )
    assert files == [safetensors_path, pickle_path]

    tensors = safetensors.torch.load_file(str(safetensors_path))
    assert set(tensors) == SAFETENSORS_KEYS
    assert tensors["raw_action_dim[0]"].dtype is torch.int64 and tensors["raw_action_dim[0]"].shape == ()
    assert int(tensors["raw_action_dim[0]"]) == DOMAIN_RAW_DIM
    assert tensors["conditioning_fps[0]"].dtype is torch.int64 and int(tensors["conditioning_fps[0]"]) == FPS
    assert tensors["domain_id[0]"].dtype is torch.int64 and int(tensors["domain_id[0]"]) == 7
    assert tensors["image_size"].dtype is torch.float32 and tensors["image_size"].shape == (1, 4)
    assert tensors["image_size"][0, :2].tolist() == [TARGET_H, TARGET_W]

    loaded = debug_data._load_pickle(pickle_path)
    assert list(loaded) == PICKLE_KEYS
    assert "action_processing_record" not in loaded and "action_processing_record[0]" not in tensors
    assert loaded["mode"] == [mode.value]
    assert loaded["prompt"] == batch["prompt"] == ["Pick up the cup"]
    # The caption is the training JSON string of the formatter's dict (legacy dumps the dataset's batch, whose caption is
    # `_format_prompt`'s return); the pickle round trip keeps it a string.
    assert isinstance(loaded["ai_caption"][0], str) and loaded["ai_caption"] == batch["ai_caption"]
    assert json.loads(loaded["ai_caption"][0])["actions"][0]["description"] == "Pick up the cup."
    # Nested tensor lists are pickled by value and rebuilt by the tolerant loader.
    assert len(loaded["video"]) == 1 and len(loaded["video"][0]) == 1
    assert torch.equal(loaded["video"][0][0], batch["video"][0][0])
    assert loaded["video"][0][0].dtype is torch.uint8 and loaded["video"][0][0].shape == (
        3,
        CHUNK + 1,
        TARGET_H,
        TARGET_W,
    )
    assert torch.equal(loaded["action"][0][0], batch["action"][0][0])
    assert loaded["action"][0][0].shape == (CHUNK, MAX_ACTION_DIM)
    if mode is ModelMode.FORWARD_DYNAMICS:
        assert torch.equal(
            loaded["action"][0][0][:, :DOMAIN_RAW_DIM], _write_actions(tmp_path / "again.json", CHUNK, 10)
        )
        assert not loaded["action"][0][0][:, DOMAIN_RAW_DIM:].any()
    else:
        assert not loaded["action"][0][0].any()
    # The plan comes back as a foreign object carrying the dataclass state (its module path differs across trees).
    plan = loaded["sequence_plan"][0]
    assert type(plan).__name__ == "SequencePlan" and isinstance(plan, debug_data._ForeignObject)
    assert plan.state == vars(batch["sequence_plan"][0])
    assert plan.state["has_action"] is True and plan.state["action_start_frame_offset"] == 1
    assert plan.state["condition_frame_indexes_vision"] == batch["sequence_plan"][0].condition_frame_indexes_vision
    assert plan.state["condition_frame_indexes_action"] == (
        list(range(CHUNK)) if mode is ModelMode.FORWARD_DYNAMICS else []
    )


def test_action_sample_data_rejects_a_batch_that_is_not_the_legacy_one(clip_path: Path, tmp_path: Path) -> None:
    batch = _batch(ModelMode.WAM, clip_path, tmp_path)

    without_mode = {key: value for key, value in batch.items() if key != "mode"}
    with pytest.raises(ValueError, match=r"missing \['mode'\]"):
        action_sample_data(without_mode)

    with pytest.raises(ValueError, match=r"unexpected \['is_preprocessed'\]"):
        action_sample_data({**batch, "is_preprocessed": True})

    # Another input_video_key renames the first entry and nothing else.
    renamed = {"images" if key == "video" else key: value for key, value in batch.items()}
    with pytest.raises(ValueError, match=r"missing \['video'\]"):
        action_sample_data(renamed)
    assert list(action_sample_data(renamed, input_video_key="images")) == ["images", *list(batch)[1:]]

    # A differently ordered dict with the legacy keys is returned in the legacy order.
    shuffled = {key: batch[key] for key in reversed(list(batch))}
    assert list(action_sample_data(shuffled)) == list(batch)


def test_compare_debug_dumps_on_action_sample_data(clip_path: Path, tmp_path: Path) -> None:
    original = action_sample_data(_batch(ModelMode.INVERSE_DYNAMICS, clip_path, tmp_path))
    current = action_sample_data(_batch(ModelMode.INVERSE_DYNAMICS, clip_path, tmp_path))
    _dump(original, tmp_path / "original", "sample_data")
    _dump(current, tmp_path / "current", "sample_data")

    report = compare_debug_dumps(
        tmp_path / "original" / "sample_data.safetensors", tmp_path / "current" / "sample_data.safetensors"
    )
    assert report["exact"] is True
    assert set(report["tensors"]) == SAFETENSORS_KEYS
    assert all(
        entry == {"compared": "bytes", "exact": True, "original": "I64[]", "current": "I64[]"}
        for key, entry in report["tensors"].items()
        if key != "image_size"
    )
    assert report["tensors"]["image_size"] == {
        "compared": "bytes",
        "exact": True,
        "original": "F32[1,4]",
        "current": "F32[1,4]",
    }
    assert report["pickle"] == {"original": True, "current": True, "equal": True, "differences": []}

    changed = dict(current)
    changed["domain_id"] = [torch.tensor(8, dtype=torch.long)]  # droid_lerobot instead of bridge_orig_lerobot
    _dump(changed, tmp_path / "changed", "sample_data")
    report = compare_debug_dumps(
        tmp_path / "original" / "sample_data.safetensors", tmp_path / "changed" / "sample_data.safetensors"
    )
    assert report["exact"] is False
    assert report["tensors"]["domain_id[0]"]["exact"] is False
    assert all(report["tensors"][key]["exact"] for key in SAFETENSORS_KEYS - {"domain_id[0]"})
    assert report["pickle"]["equal"] is True

    other_mode = dict(current)
    other_mode["mode"] = ["wam"]
    _dump(other_mode, tmp_path / "other_mode", "sample_data")
    report = compare_debug_dumps(
        tmp_path / "original" / "sample_data.safetensors", tmp_path / "other_mode" / "sample_data.safetensors"
    )
    assert report["exact"] is False
    assert all(entry["exact"] for entry in report["tensors"].values())
    assert report["pickle"]["differences"] == ["pickle['mode'][0]: 'inverse_dynamics' vs 'wam'"]

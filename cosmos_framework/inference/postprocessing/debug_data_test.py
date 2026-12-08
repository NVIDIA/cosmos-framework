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

"""The ``--debug`` dump helpers: the relocated ``save_data`` and the legacy per-sample batch, pinned to the GPU recording.

The per-mode key/dtype/shape tables below are the legacy ``sample_data.{safetensors,pickle}`` contents recorded on
2026-10-21 (job 2514586, Nano bf16, ``rf030_outputs/legacy_layout.md``); the pickle key lists are in the legacy
insertion order.
"""

from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.inference.postprocessing import debug_data
from cosmos_framework.inference.postprocessing.debug_data import (
    compare_debug_dumps,
    legacy_sample_data,
    save_data,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_H, _W = 192, 320  # the recording's 256 / 16:9 bucket
_FPS = 24.0
_CAPTIONS = ["A red ball on a wooden table. This image is of 192x320 resolution."]
_NEGATIVE = ["This image is of 192x320 resolution."]
_EDIT_CAPTIONS = ["Make the ball blue."]
_IMAGE_EDIT_PROMPT = "You are a helpful assistant who will edit images based on the user's instructions."
_VIDEO_EDIT_PROMPT = "You are a helpful assistant who will edit videos based on the user's instructions."

F32, BF16, I64 = torch.float32, torch.bfloat16, torch.int64

# mode -> (safetensors key -> (dtype, shape), pickle keys in legacy insertion order); legacy_layout.md table.
_RECORDED: dict[str, tuple[dict[str, tuple[torch.dtype, tuple[int, ...]]], list[str]]] = {
    "t2i": (
        {
            "num_frames": (I64, (1,)),
            "view_indices_selection": (I64, (1, 1)),  # legacy T' f7c4262841e: the non-rig singleton -1
            "conditioning_fps": (F32, (1,)),
            "fps": (F32, (1,)),
            "image_size[0]": (F32, (1, 4)),
            "images[0]": (F32, (1, 3, 1, _H, _W)),
            "t5_text_embeddings": (BF16, (1, 512, 1024)),
        },
        ["is_preprocessed", "ai_caption", "neg_ai_caption"],
    ),
    "t2v": (
        {
            "num_frames": (I64, (1,)),
            "view_indices_selection": (I64, (1, 1)),  # legacy T' f7c4262841e: the non-rig singleton -1
            "conditioning_fps": (F32, (1,)),
            "fps": (F32, (1,)),
            "image_size[0]": (F32, (1, 4)),
            "video[0]": (F32, (1, 3, 17, _H, _W)),
            "t5_text_embeddings": (BF16, (1, 512, 1024)),
        },
        ["is_preprocessed", "ai_caption", "neg_ai_caption"],
    ),
    "i2v": (
        {
            "num_frames": (I64, (1,)),
            "view_indices_selection": (I64, (1, 1)),  # legacy T' f7c4262841e: the non-rig singleton -1
            "conditioning_fps": (F32, (1,)),
            "fps": (F32, (1,)),
            "image_size[0]": (F32, (1, 4)),
            "video[0]": (BF16, (1, 3, 17, _H, _W)),
            "t5_text_embeddings": (BF16, (1, 512, 1024)),
        },
        ["is_preprocessed", "sequence_plan", "ai_caption", "neg_ai_caption", "_prompt_upsampling_images"],
    ),
    "v2v": (
        {
            "num_frames": (I64, (1,)),
            "view_indices_selection": (I64, (1, 1)),  # legacy T' f7c4262841e: the non-rig singleton -1
            "conditioning_fps": (F32, (1,)),
            "fps": (F32, (1,)),
            "image_size[0]": (F32, (1, 4)),
            "video[0]": (BF16, (1, 3, 17, _H, _W)),
            "t5_text_embeddings": (BF16, (1, 512, 1024)),
        },
        ["is_preprocessed", "sequence_plan", "ai_caption", "neg_ai_caption"],
    ),
    "i2i": (
        {
            "num_frames[0]": (I64, (1,)),
            "image_size[0]": (F32, (1, 4)),
            "image_size[1]": (F32, (1, 4)),
            "images[0]": (BF16, (1, 3, 1, 256, 256)),
            "images[1]": (BF16, (1, 3, 1, 256, 256)),
        },
        [
            "dataset_name",
            "num_vision_items_per_sample",
            "is_preprocessed",
            "sequence_plan",
            "system_prompt",
            "ai_caption",
        ],
    ),
    "vedit": (
        {
            "num_frames": (I64, (1,)),
            "conditioning_fps": (F32, (1,)),
            "image_size[0]": (F32, (1, 4)),
            "image_size[1]": (F32, (1, 4)),
            "video[0]": (BF16, (1, 3, 9, _H, _W)),
            "video[1]": (BF16, (1, 3, 9, _H, _W)),
        },
        [
            "dataset_name",
            "num_vision_items_per_sample",
            "is_preprocessed",
            "sequence_plan",
            "system_prompt",
            "ai_caption",
        ],
    ),
}


def _pixels(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, shape, generator=generator, dtype=torch.uint8)


def _normalized(pixels: torch.Tensor) -> torch.Tensor:
    """The legacy loaders' value space: uint8 pixels -> float32 / 127.5 - 1 (vision.py:84-85, 221, 310)."""
    return pixels.float() / 127.5 - 1.0


def _recorded_inputs(mode: str) -> dict[str, Any]:
    """The builder inputs of each recorded request, as the Inferencer holds them before generation."""
    common: dict[str, Any] = {"height": _H, "width": _W, "fps": _FPS}
    if mode == "t2i":
        return common | {"captions": _CAPTIONS, "negative_captions": _NEGATIVE, "num_frames": 1}
    if mode == "t2v":
        return common | {"captions": _CAPTIONS, "negative_captions": _NEGATIVE, "num_frames": 17}
    if mode == "i2v":
        return common | {
            "captions": _CAPTIONS,
            "negative_captions": _NEGATIVE,
            "num_frames": 17,
            "conditioning": _normalized(_pixels((3, _H, _W), seed=1)),  # [3,H,W]
            "condition_frame_indexes": [0],
        }
    if mode == "v2v":
        return common | {
            "captions": _CAPTIONS,
            "negative_captions": _NEGATIVE,
            "num_frames": 17,
            "conditioning": _normalized(_pixels((3, 5, _H, _W), seed=2)),  # [3,T,H,W], T = 1 * tcf + 1
            "condition_frame_indexes": [0, 1],
        }
    if mode == "i2i":
        return {
            "captions": _EDIT_CAPTIONS,
            "negative_captions": None,
            "height": 256,
            "width": 256,
            "num_frames": 1,
            "fps": _FPS,
            "condition_frame_indexes": [0],  # the request layer's image default; the legacy plan ignores it
            "editing_source": _normalized(_pixels((3, 1, 256, 256), seed=3)),  # [3,1,H,W]
            "system_prompt": _IMAGE_EDIT_PROMPT,
        }
    assert mode == "vedit"
    return common | {
        "captions": _EDIT_CAPTIONS,
        "negative_captions": None,
        "num_frames": 9,
        "fps": 16.0,
        "condition_frame_indexes": [],
        "editing_source": _normalized(_pixels((3, 9, _H, _W), seed=4)).to(torch.bfloat16),  # [3,T,H,W]
        "system_prompt": _VIDEO_EDIT_PROMPT,
    }


def _dump(data: dict[str, Any], directory: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None, list[Path]]:
    directory.mkdir(parents=True, exist_ok=True)
    files = save_data(data, output_dir=directory, output_name="sample_data")
    tensors = load_file(str(directory / "sample_data.safetensors"))
    pickle_path = directory / "sample_data.pickle"
    payload = None
    if pickle_path.exists():
        with pickle_path.open("rb") as handle:
            payload = pickle.load(handle)
    return tensors, payload, files


# --- save_data -----------------------------------------------------------------------------------------------------


def test_save_data_splits_tensors_tensor_lists_and_pickle_like_legacy(tmp_path: Path) -> None:
    strided = torch.arange(6.0).reshape(2, 3).t()  # non-contiguous: legacy makes it contiguous before saving
    data = {
        "scalar": strided,
        "items": [torch.zeros(1, 2), torch.ones(3)],
        "action_processing_record": {"dropped": True},
        "flag": True,
        "names": ["a", "b"],
        "empty": [],
        "mixed": [1, torch.zeros(1)],  # the list rule looks at the first element only
    }
    files = save_data(data, output_dir=tmp_path, output_name="sample_data")

    assert files == [tmp_path / "sample_data.safetensors", tmp_path / "sample_data.pickle"]
    tensors = load_file(str(files[0]))
    assert set(tensors) == {"scalar", "items[0]", "items[1]"}
    assert torch.equal(tensors["scalar"], strided)
    assert torch.equal(tensors["items[0]"], torch.zeros(1, 2))
    assert torch.equal(tensors["items[1]"], torch.ones(3))
    with files[1].open("rb") as handle:
        payload = pickle.load(handle)
    assert list(payload) == ["flag", "names", "empty", "mixed"]
    assert payload["flag"] is True
    assert payload["names"] == ["a", "b"]
    assert payload["empty"] == []
    assert payload["mixed"][0] == 1 and torch.equal(payload["mixed"][1], torch.zeros(1))


def test_save_data_writes_only_the_populated_halves(tmp_path: Path) -> None:
    only_tensors = save_data({"x": torch.zeros(2)}, output_dir=tmp_path, output_name="output")
    assert only_tensors == [tmp_path / "output.safetensors"]
    assert not (tmp_path / "output.pickle").exists()

    only_pickle = save_data({"flag": 1}, output_dir=tmp_path, output_name="meta")
    assert only_pickle == [tmp_path / "meta.pickle"]
    assert not (tmp_path / "meta.safetensors").exists()

    nothing = save_data({"action_processing_record": {"x": 1}}, output_dir=tmp_path, output_name="none")
    assert nothing == []
    assert not list(tmp_path.glob("none.*"))


# --- legacy_sample_data: the recorded key tables ---------------------------------------------------------------------


@pytest.mark.parametrize("mode", sorted(_RECORDED))
def test_legacy_sample_data_matches_the_recorded_key_table(mode: str, tmp_path: Path) -> None:
    expected_tensors, expected_pickle_keys = _RECORDED[mode]
    data = legacy_sample_data(mode=mode, **_recorded_inputs(mode))
    tensors, payload, files = _dump(data, tmp_path / mode)

    assert files == [tmp_path / mode / "sample_data.safetensors", tmp_path / mode / "sample_data.pickle"]
    assert {key: (tensor.dtype, tuple(tensor.shape)) for key, tensor in tensors.items()} == expected_tensors
    assert payload is not None
    assert list(payload) == expected_pickle_keys
    assert payload["is_preprocessed"] is True
    assert payload["ai_caption"] == _recorded_inputs(mode)["captions"]
    if "neg_ai_caption" in expected_pickle_keys:
        assert payload["neg_ai_caption"] == _NEGATIVE


def test_legacy_sample_data_unconditioned_modes_are_zero_filled() -> None:
    t2i = legacy_sample_data(mode="t2i", **_recorded_inputs("t2i"))
    t2v = legacy_sample_data(mode="t2v", **_recorded_inputs("t2v"))

    assert torch.equal(t2i["images"][0], torch.zeros(1, 3, 1, _H, _W))
    assert torch.equal(t2v["video"][0], torch.zeros(1, 3, 17, _H, _W))
    for data, num_frames in ((t2i, 1), (t2v, 17)):
        assert torch.equal(data["image_size"][0], torch.tensor([[_H, _W, _H, _W]], dtype=F32))
        assert torch.equal(data["fps"], torch.full((1,), _FPS)) and data["fps"].dtype is F32
        assert torch.equal(data["conditioning_fps"], torch.full((1,), _FPS))
        assert data["num_frames"].dtype is I64 and data["num_frames"].tolist() == [num_frames]
        assert data["t5_text_embeddings"].dtype is BF16 and tuple(data["t5_text_embeddings"].shape) == (1, 512, 1024)
        assert "sequence_plan" not in data and "_prompt_upsampling_images" not in data and "system_prompt" not in data
    # The legacy dummy embedding is an unseeded torch.randn (inference.py:1356): never constant, never repeatable.
    assert not torch.equal(t2i["t5_text_embeddings"], t2v["t5_text_embeddings"])
    assert bool((t2i["t5_text_embeddings"].float() != 0).any())


def test_legacy_sample_data_i2v_repeats_the_image_over_all_frames_and_carries_its_prompt_image() -> None:
    pixels = _pixels((3, _H, _W), seed=1)
    inputs = _recorded_inputs("i2v")
    data = legacy_sample_data(mode="i2v", **inputs)

    video = data["video"][0]
    assert video.dtype is BF16 and tuple(video.shape) == (1, 3, 17, _H, _W)
    expected_frame = inputs["conditioning"].to(BF16)
    for t in range(17):
        assert torch.equal(video[0, :, t], expected_frame)
    assert data["sequence_plan"] == [SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0])]
    assert data["sequence_plan"][0].condition_frame_indexes_vision is not inputs["condition_frame_indexes"]
    (image,) = data["_prompt_upsampling_images"]
    assert isinstance(image, Image.Image) and image.mode == "RGB" and image.size == (_W, _H)
    # The legacy PIL image is the loader's uint8 pixels (vision.py:74-78); the inversion of /127.5 - 1 is exact.
    assert image.tobytes() == pixels.permute(1, 2, 0).contiguous().numpy().tobytes()


def test_legacy_sample_data_prefers_an_explicit_prompt_upsampling_image() -> None:
    explicit = Image.new("RGB", (_W, _H), color=(1, 2, 3))
    data = legacy_sample_data(mode="i2v", prompt_upsampling_image=explicit, **_recorded_inputs("i2v"))
    (image,) = data["_prompt_upsampling_images"]
    assert image is not explicit and image.tobytes() == explicit.tobytes()


def test_legacy_sample_data_v2v_pads_the_clip_with_its_last_frame() -> None:
    inputs = _recorded_inputs("v2v")
    data = legacy_sample_data(mode="v2v", **inputs)

    video = data["video"][0]
    clip = inputs["conditioning"].to(BF16)  # [3,5,H,W]
    assert torch.equal(video[0, :, :5], clip)
    for t in range(5, 17):
        assert torch.equal(video[0, :, t], clip[:, 4])
    assert data["sequence_plan"] == [
        SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0, 1])
    ]
    assert "_prompt_upsampling_images" not in data  # legacy loads a prompt image only for image conditioning
    assert "system_prompt" not in data


def test_legacy_sample_data_v2v_truncates_a_clip_longer_than_the_request() -> None:
    inputs = _recorded_inputs("v2v") | {"conditioning": _normalized(_pixels((3, 20, _H, _W), seed=5))}
    data = legacy_sample_data(mode="v2v", **inputs)
    assert torch.equal(data["video"][0][0], inputs["conditioning"][:, :17].to(BF16))


def test_legacy_sample_data_i2i_pairs_the_source_with_itself() -> None:
    inputs = _recorded_inputs("i2i")
    data = legacy_sample_data(mode="i2i", **inputs)

    source = inputs["editing_source"].unsqueeze(0).to(BF16)
    assert len(data["images"]) == 2 and all(torch.equal(item, source) for item in data["images"])
    assert len(data["image_size"]) == 2
    assert all(torch.equal(item, torch.tensor([[256, 256, 256, 256]], dtype=F32)) for item in data["image_size"])
    assert isinstance(data["num_frames"], list) and len(data["num_frames"]) == 1
    assert torch.equal(data["num_frames"][0], torch.tensor([2], dtype=I64))
    assert data["num_vision_items_per_sample"] == [2]
    assert data["dataset_name"] == "image_data"
    assert data["system_prompt"] == _IMAGE_EDIT_PROMPT
    # build_image_edit_batch (vision.py:355-357) hardcodes an unconditioned plan whatever the request resolved.
    assert data["sequence_plan"] == [SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[])]
    for absent in ("fps", "conditioning_fps", "t5_text_embeddings", "neg_ai_caption", "video"):
        assert absent not in data


def test_legacy_sample_data_i2i_omits_a_disabled_system_prompt() -> None:
    data = legacy_sample_data(mode="i2i", **(_recorded_inputs("i2i") | {"system_prompt": None}))
    assert "system_prompt" not in data
    assert list(data)[-1] == "ai_caption"


def test_legacy_sample_data_vedit_pairs_the_source_with_a_zero_target() -> None:
    inputs = _recorded_inputs("vedit")
    data = legacy_sample_data(mode="vedit", **inputs)

    source, target = data["video"]
    assert torch.equal(source, inputs["editing_source"].unsqueeze(0).to(BF16))
    assert target.dtype is BF16 and torch.equal(target, torch.zeros_like(source))
    assert len(data["image_size"]) == 2
    assert all(torch.equal(item, torch.tensor([[_H, _W, _H, _W]], dtype=F32)) for item in data["image_size"])
    assert torch.equal(data["conditioning_fps"], torch.full((1,), 16.0)) and data["conditioning_fps"].dtype is F32
    assert data["num_frames"].dtype is I64 and data["num_frames"].tolist() == [9]
    assert data["num_vision_items_per_sample"] == [2]
    assert data["dataset_name"] == "video_editing"
    assert data["system_prompt"] == _VIDEO_EDIT_PROMPT
    assert data["sequence_plan"] == [
        SequencePlan(
            has_text=True, has_vision=True, condition_frame_indexes_vision=[], share_vision_temporal_positions=True
        )
    ]
    for absent in ("fps", "t5_text_embeddings", "neg_ai_caption", "images"):
        assert absent not in data


def test_legacy_sample_data_emits_a_negative_caption_for_editing_when_present() -> None:
    data = legacy_sample_data(mode="i2i", **(_recorded_inputs("i2i") | {"negative_captions": ["blurry"]}))
    assert list(data)[-2:] == ["ai_caption", "neg_ai_caption"]
    assert data["neg_ai_caption"] == ["blurry"]


def test_legacy_sample_data_honors_the_caption_key_names() -> None:
    data = legacy_sample_data(
        mode="t2i", caption_key="caption", negative_caption_key="neg_caption", **_recorded_inputs("t2i")
    )
    assert data["caption"] == _CAPTIONS and data["neg_caption"] == _NEGATIVE
    assert "ai_caption" not in data


def test_legacy_sample_data_repeats_per_output(tmp_path: Path) -> None:
    captions = ["one", "two"]
    t2v = legacy_sample_data(
        mode="t2v",
        captions=captions,
        negative_captions=None,
        height=_H,
        width=_W,
        num_frames=17,
        fps=_FPS,
        num_outputs=2,
    )
    assert len(t2v["video"]) == 2 and len(t2v["image_size"]) == 2
    assert tuple(t2v["fps"].shape) == (2,) and tuple(t2v["num_frames"].shape) == (2,)
    assert tuple(t2v["t5_text_embeddings"].shape) == (2, 512, 1024)
    assert t2v["ai_caption"] == captions and "neg_ai_caption" not in t2v

    i2v = legacy_sample_data(mode="i2v", num_outputs=2, **(_recorded_inputs("i2v") | {"captions": captions}))
    assert len(i2v["video"]) == 2 and len(i2v["sequence_plan"]) == 2 and len(i2v["_prompt_upsampling_images"]) == 2
    assert i2v["_prompt_upsampling_images"][0] is not i2v["_prompt_upsampling_images"][1]

    i2i = legacy_sample_data(mode="i2i", num_outputs=2, **(_recorded_inputs("i2i") | {"captions": captions}))
    assert len(i2i["images"]) == 4 and len(i2i["image_size"]) == 4 and len(i2i["num_frames"]) == 2
    assert i2i["num_vision_items_per_sample"] == [2, 2] and len(i2i["sequence_plan"]) == 2

    vedit = legacy_sample_data(mode="vedit", num_outputs=2, **(_recorded_inputs("vedit") | {"captions": captions}))
    assert len(vedit["video"]) == 4 and len(vedit["image_size"]) == 4
    assert tuple(vedit["num_frames"].shape) == (2,) and tuple(vedit["conditioning_fps"].shape) == (2,)

    # Repeated items dump as distinct, equal safetensors entries: legacy shared one CUDA tensor and relied on
    # save_data's .cpu() copies; safetensors rejects shared CPU storage, so the builder hands out copies.
    for name, data, first, second in (
        ("i2v", i2v, "video[0]", "video[1]"),
        ("i2i", i2i, "images[0]", "images[3]"),
        ("vedit", vedit, "video[0]", "video[2]"),
    ):
        tensors, _, _ = _dump(data, tmp_path / name)
        assert torch.equal(tensors[first], tensors[second])


def test_legacy_sample_data_uses_an_explicit_sequence_plan_verbatim() -> None:
    plans = [SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0, 1, 2])]
    data = legacy_sample_data(mode="i2v", sequence_plan=plans, **_recorded_inputs("i2v"))
    assert data["sequence_plan"] is plans


def test_legacy_sample_data_places_tensors_on_the_requested_device() -> None:
    data = legacy_sample_data(mode="i2i", device=torch.device("cpu"), **_recorded_inputs("i2i"))
    assert all(item.device.type == "cpu" for item in data["images"])
    data = legacy_sample_data(mode="t2v", device="cpu", **_recorded_inputs("t2v"))
    assert data["video"][0].device.type == "cpu" and data["fps"].device.type == "cpu"


@pytest.mark.parametrize(
    ("mode", "overrides", "message"),
    [
        ("t2x", {}, "mode"),
        ("i2v", {"conditioning": None}, "conditioning"),
        ("t2i", {"conditioning": torch.zeros(3, _H, _W)}, "conditioning"),
        ("i2v", {"condition_frame_indexes": None}, "condition_frame_indexes"),
        ("i2v", {"conditioning": torch.zeros(3, 2, 2)}, "height"),
        ("i2i", {"editing_source": None}, "editing_source"),
        ("i2i", {"editing_source": torch.zeros(3, 1, 8, 8)}, "height"),
        ("vedit", {"editing_source": torch.zeros(3, 4, _H, _W)}, "num_frames"),
        ("i2i", {"editing_source": torch.zeros(3, 256, 256)}, "4-D"),
    ],
)
def test_legacy_sample_data_rejects_inconsistent_inputs(mode: str, overrides: dict[str, Any], message: str) -> None:
    base = _recorded_inputs(mode if mode in _RECORDED else "t2i")
    with pytest.raises(ValueError, match=message):
        legacy_sample_data(mode=mode, **(base | overrides))


# --- compare_debug_dumps ---------------------------------------------------------------------------------------------


def test_compare_debug_dumps_treats_t5_by_shape_and_everything_else_bytewise(tmp_path: Path) -> None:
    original = legacy_sample_data(mode="t2i", **_recorded_inputs("t2i"))
    current = legacy_sample_data(mode="t2i", **_recorded_inputs("t2i"))
    assert not torch.equal(original["t5_text_embeddings"], current["t5_text_embeddings"])
    _dump(original, tmp_path / "original")
    _dump(current, tmp_path / "current")

    report = compare_debug_dumps(
        tmp_path / "original" / "sample_data.safetensors", tmp_path / "current" / "sample_data.safetensors"
    )
    assert report["exact"] is True
    assert report["tensors"]["t5_text_embeddings"] == {
        "compared": "shape_dtype",
        "exact": True,
        "original": "BF16[1,512,1024]",
        "current": "BF16[1,512,1024]",
    }
    assert report["tensors"]["images[0]"]["compared"] == "bytes" and report["tensors"]["images[0]"]["exact"] is True
    assert report["tensor_keys"] == {"only_in_original": [], "only_in_current": []}
    assert report["pickle"] == {"original": True, "current": True, "equal": True, "differences": []}

    current["images"][0][0, 0, 0, 0, 0] = 1.0
    _dump(current, tmp_path / "changed")
    report = compare_debug_dumps(
        tmp_path / "original" / "sample_data.safetensors", tmp_path / "changed" / "sample_data.safetensors"
    )
    assert report["exact"] is False
    assert report["tensors"]["images[0]"]["exact"] is False
    assert report["tensors"]["t5_text_embeddings"]["exact"] is True

    mismatched = legacy_sample_data(mode="t2i", **(_recorded_inputs("t2i") | {"height": 64, "width": 64}))
    _dump(mismatched, tmp_path / "mismatched")
    report = compare_debug_dumps(
        tmp_path / "original" / "sample_data.safetensors", tmp_path / "mismatched" / "sample_data.safetensors"
    )
    assert report["exact"] is False
    assert report["tensors"]["images[0]"] == {
        "compared": "bytes",
        "exact": False,
        "original": "F32[1,3,1,192,320]",
        "current": "F32[1,3,1,64,64]",
    }
    assert report["tensors"]["t5_text_embeddings"]["exact"] is True

    t5_shape = legacy_sample_data(mode="t2i", num_outputs=2, **(_recorded_inputs("t2i") | {"captions": ["a", "b"]}))
    _dump(t5_shape, tmp_path / "t5_shape")
    report = compare_debug_dumps(
        tmp_path / "original" / "sample_data.safetensors", tmp_path / "t5_shape" / "sample_data.safetensors"
    )
    assert report["tensors"]["t5_text_embeddings"]["exact"] is False
    assert report["tensor_keys"] == {"only_in_original": [], "only_in_current": ["image_size[1]", "images[1]"]}


def test_compare_debug_dumps_reports_the_tensor_key_sets(tmp_path: Path) -> None:
    _dump(legacy_sample_data(mode="t2i", **_recorded_inputs("t2i")), tmp_path / "t2i")
    _dump(legacy_sample_data(mode="i2i", **_recorded_inputs("i2i")), tmp_path / "i2i")
    report = compare_debug_dumps(
        tmp_path / "t2i" / "sample_data.safetensors", tmp_path / "i2i" / "sample_data.safetensors"
    )
    assert report["exact"] is False
    assert report["tensor_keys"] == {
        "only_in_original": ["conditioning_fps", "fps", "num_frames", "t5_text_embeddings", "view_indices_selection"],
        "only_in_current": ["image_size[1]", "images[1]", "num_frames[0]"],
    }
    assert set(report["tensors"]) == {"image_size[0]", "images[0]"}
    assert report["tensors"]["images[0]"] == {
        "compared": "bytes",
        "exact": False,
        "original": "F32[1,3,1,192,320]",
        "current": "BF16[1,3,1,256,256]",
    }
    assert report["pickle"]["equal"] is False
    assert any("ai_caption" in line for line in report["pickle"]["differences"])


def test_compare_debug_dumps_compares_pickles_structurally_across_class_paths(tmp_path: Path) -> None:
    # The legacy pickle names projects.cosmos3.cosmos3.sequence_packing.SequencePlan; the shadow names
    # cosmos_framework.data.sequence_packing...: a stand-in module plays the foreign class, then disappears.
    module = ModuleType("legacy_sequence_packing_stand_in")

    @dataclass
    class _ForeignSequencePlan:
        has_text: bool
        has_vision: bool = False
        condition_frame_indexes_vision: list[int] = field(default_factory=list)
        share_vision_temporal_positions: bool = False

    _ForeignSequencePlan.__name__ = _ForeignSequencePlan.__qualname__ = "SequencePlan"
    _ForeignSequencePlan.__module__ = module.__name__
    module.SequencePlan = _ForeignSequencePlan  # type: ignore[attr-defined]
    sys.modules[module.__name__] = module
    try:
        inputs = _recorded_inputs("i2v")
        original = legacy_sample_data(mode="i2v", **inputs)
        original["sequence_plan"] = [
            _ForeignSequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0])
        ]
        _dump(original, tmp_path / "original")
    finally:
        del sys.modules[module.__name__]

    current = legacy_sample_data(mode="i2v", **inputs)
    shadow_plan = current["sequence_plan"][0]
    shadow_state = {
        "has_text": True,
        "has_vision": True,
        "condition_frame_indexes_vision": [0],
        "share_vision_temporal_positions": False,
    }
    assert {key: getattr(shadow_plan, key) for key in shadow_state} == shadow_state
    _dump(current, tmp_path / "current")

    # The shadow plan carries more fields than the stand-in: the structural compare must say so, not crash.
    report = compare_debug_dumps(
        tmp_path / "original" / "sample_data.safetensors", tmp_path / "current" / "sample_data.safetensors"
    )
    assert report["pickle"]["equal"] is False
    assert any("sequence_plan" in line and "has_lidar" in line for line in report["pickle"]["differences"])
    assert all(line.startswith("pickle") for line in report["pickle"]["differences"])

    # Same state under two class paths compares equal.
    sys.modules[module.__name__] = module
    try:
        twin = dict(current)
        twin["sequence_plan"] = [
            _ForeignSequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0])
        ]
        _dump(twin, tmp_path / "twin")
    finally:
        del sys.modules[module.__name__]
    report = compare_debug_dumps(
        tmp_path / "original" / "sample_data.safetensors", tmp_path / "twin" / "sample_data.safetensors"
    )
    assert report["pickle"] == {"original": True, "current": True, "equal": True, "differences": []}
    assert report["exact"] is True


def test_compare_debug_dumps_compares_prompt_images_and_scalars(tmp_path: Path) -> None:
    inputs = _recorded_inputs("i2v")
    original = legacy_sample_data(mode="i2v", **inputs)
    _dump(original, tmp_path / "original")

    other_image = legacy_sample_data(mode="i2v", prompt_upsampling_image=Image.new("RGB", (_W, _H)), **inputs)
    _dump(other_image, tmp_path / "other_image")
    report = compare_debug_dumps(
        tmp_path / "original" / "sample_data.safetensors", tmp_path / "other_image" / "sample_data.safetensors"
    )
    assert report["exact"] is False
    assert report["tensors"]["video[0]"]["exact"] is True
    assert any("_prompt_upsampling_images" in line for line in report["pickle"]["differences"])

    other_caption = legacy_sample_data(mode="i2v", **(inputs | {"captions": ["another caption"]}))
    _dump(other_caption, tmp_path / "other_caption")
    report = compare_debug_dumps(
        tmp_path / "original" / "sample_data.safetensors", tmp_path / "other_caption" / "sample_data.safetensors"
    )
    assert report["pickle"]["equal"] is False
    assert any(line.startswith("pickle['ai_caption'][0]") for line in report["pickle"]["differences"])

    missing_pickle = {"vision": torch.zeros(3, 1, 4, 4)}
    save_data(missing_pickle, output_dir=tmp_path, output_name="output_a")
    save_data(missing_pickle, output_dir=tmp_path, output_name="output_b")
    report = compare_debug_dumps(tmp_path / "output_a.safetensors", tmp_path / "output_b.safetensors")
    assert report == {
        "exact": True,
        "tensor_keys": {"only_in_original": [], "only_in_current": []},
        "tensors": {
            "vision": {"compared": "bytes", "exact": True, "original": "F32[3,1,4,4]", "current": "F32[3,1,4,4]"}
        },
        "pickle": {"original": False, "current": False, "equal": True, "differences": []},
    }
    report = compare_debug_dumps(tmp_path / "output_a.safetensors", tmp_path / "original" / "sample_data.safetensors")
    assert report["pickle"]["original"] is False and report["pickle"]["current"] is True
    assert report["pickle"]["equal"] is False and report["exact"] is False


class _EvalReducer:
    """An object whose pickle asks the loader to call ``builtins.eval`` on load."""

    def __reduce__(self):  # type: ignore[no-untyped-def]
        return (eval, ("__import__('os').environ.setdefault('COSMOS3_PICKLE_PROBE', 'ran')",))


def test_tolerant_loader_never_materializes_builtins_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # MR tracked change review (Greptile): only data constructors, the PIL image class and the tensor/array rebuild
    # helpers are loaded as themselves; any other global — including every other builtins name — becomes
    # a stand-in, so loading a dump cannot run code from it.
    import os

    monkeypatch.delenv("COSMOS3_PICKLE_PROBE", raising=False)
    path = tmp_path / "evil.pickle"
    path.write_bytes(pickle.dumps({"payload": _EvalReducer(), "ok": {1, 2}}))
    loaded = debug_data._load_pickle(path)
    assert os.environ.get("COSMOS3_PICKLE_PROBE") is None
    assert isinstance(loaded["payload"], debug_data._ForeignObject)
    assert loaded["payload"].args[0].startswith("__import__")
    assert loaded["ok"] == {1, 2}
    with path.open("rb") as handle:
        loader = debug_data._TolerantUnpickler(handle)
        assert loader.find_class("builtins", "eval") is not eval
        assert loader.find_class("builtins", "set") is set
        assert loader.find_class("PIL.Image", "Image").__name__ == "Image"
        assert loader.find_class("torch", "float32") is torch.float32
        assert issubclass(loader.find_class("os", "system"), debug_data._ForeignObject)


def test_legacy_sample_data_reuses_a_supplied_placeholder_without_drawing() -> None:
    """RF-032-7 S4 (REVIEW-15483 M2): with the sample's placeholder supplied the dump draws nothing from the default generator
    (the original saved the batch it had drawn); without it the vision batch draws its own, as before."""
    placeholder = torch.full((2, 512, 1024), 0.25, dtype=torch.bfloat16)
    torch.manual_seed(0)
    before = torch.get_rng_state()
    out = debug_data.legacy_sample_data(
        mode="t2v",
        captions=["a", "b"],
        height=8,
        width=8,
        num_frames=5,
        fps=4.0,
        num_outputs=2,
        t5_text_embeddings=placeholder,
    )
    assert out["t5_text_embeddings"] is placeholder
    assert torch.equal(torch.get_rng_state(), before)
    drawn = debug_data.legacy_sample_data(
        mode="t2v", captions=["a", "b"], height=8, width=8, num_frames=5, fps=4.0, num_outputs=2
    )
    assert not torch.equal(torch.get_rng_state(), before) and tuple(drawn["t5_text_embeddings"].shape) == (2, 512, 1024)
    with pytest.raises(ValueError, match="bfloat16 tensor of shape"):
        debug_data.legacy_sample_data(
            mode="t2v", captions=["a"], height=8, width=8, num_frames=5, fps=4.0, t5_text_embeddings=placeholder
        )

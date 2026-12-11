# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Variant-aware one-JSON warmup contracts with installed PyTriton."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pytriton")
pytest.importorskip("vllm_omni")
from PIL import Image

from cosmos3_serving.generator.runtime import warmup


def variant(model_variant, allowed_mode, steps=None, flow_shift=None):
    return SimpleNamespace(
        core=SimpleNamespace(model_variant=model_variant),
        allowed_mode=allowed_mode,
        default_steps=steps,
        default_flow_shift=flow_shift,
    )


def payload(tmp_path, resolution, config):
    path = warmup._write_warmup_request(str(tmp_path), resolution, config)
    return json.loads(np.load(path).item())


@pytest.mark.parametrize(
    ("resolution", "config", "mode", "sampling", "expects_image"),
    [
        ("256_1_1", variant("nano", "any"), "text2video", (5, 5, 6.0, 10.0), False),
        ("480_1_1", variant("super-t2i-4step", "text2image", 4, 1.0), "text2image", (1, 4, 1.0, 1.0), False),
        ("480_16_9", variant("super-i2v-4step", "image2video", 4, 1.0), "image2video", (5, 4, 1.0, 1.0), True),
        ("480_16_9", variant("super-i2v", "image2video", flow_shift=1.0), "image2video", (5, 5, 6.0, 1.0), True),
    ],
)
def test_warmup_json_matches_variant_contract(
    tmp_path, resolution, config, mode, sampling, expects_image
):
    data = payload(tmp_path, resolution, config)
    assert data["model_mode"] == mode
    assert (
        data["num_frames"],
        data["num_inference_steps"],
        data["guidance_scale"],
        data["flow_shift"],
    ) == sampling
    assert data["request_dir"] == ""
    assert data["warmup"] is True
    if not expects_image:
        assert data["input_path"] == ""
    else:
        with Image.open(Path(data["input_path"])) as image:
            assert image.size == warmup.SUPPORTED_RESOLUTIONS[resolution]


@pytest.mark.parametrize("model_variant", ["edge-droid", "nano-droid"])
def test_droid_warmup_uses_production_contract(tmp_path, model_variant):
    data = payload(tmp_path, "480_16_9", variant(model_variant, "action"))
    assert data["model_mode"] == "policy"
    assert (
        data["num_frames"],
        data["num_inference_steps"],
        data["guidance_scale"],
        data["flow_shift"],
        data["fps"],
    ) == (33, 4, 3.0, 5.0, 15.0)
    with Image.open(Path(data["input_path"])) as image:
        assert image.size == (640, 540)
    assert data["action_args"]["observation"] == {
        "observation/joint_position": [0.0] * 7,
        "observation/gripper_position": 0.0,
        "prompt": warmup._PROMPT,
    }
    assert data["action_args"]["seed"] == warmup._SEED


@pytest.mark.parametrize(
    ("resolution", "tier", "aspect"), [("480_16_9", "480", "16,9"), ("720_16_9", "720", "16,9")]
)
def test_multiview_warmup_runs_three_cameras_and_lidar(tmp_path, resolution, tier, aspect):
    pytest.importorskip("safetensors")
    from cosmos3_serving.generator.media import probe_video
    from cosmos3_serving.generator.multiview import multiview_lidar_sweeps, validate_multiview_lidar

    data = payload(tmp_path, resolution, variant("multiview", "any"))
    assert data["model_mode"] == "text2video"
    assert data["warmup"] is True
    assert (data["height"], data["width"], data["num_frames"], data["fps"]) == (None, None, 17, 30.0)
    multiview = data["video_args"]["multiview"]
    assert (multiview["resolution"], multiview["aspect_ratio"], multiview["num_frames"]) == (tier, aspect, 17)
    assert [view["camera_key"] for view in multiview["views"]] == list(warmup._MULTIVIEW_VIEWS)
    assert len(multiview["views"]) == 3
    assert data["video_args"]["wsm"] == {}
    for view in multiview["views"]:
        info = probe_video(view["control_path"])
        assert info.frame_count >= 17
        assert (info.width, info.height) == warmup.SUPPORTED_RESOLUTIONS[resolution]
    lidar = data["video_args"]["lidar"]
    assert lidar["return_output"] is True
    validate_multiview_lidar(
        lidar["control_path"], label="warmup lidar", min_sweeps=multiview_lidar_sweeps(17, 30.0)
    )


def test_multiview_warmup_builds_one_entry_per_resolution():
    pytest.importorskip("safetensors")
    entries = warmup.build_warmup_models(True, variant("multiview", "any"))
    assert [entry.name for entry in entries] == [
        "cosmos3_warmup_multiview_480_16_9",
        "cosmos3_warmup_multiview_720_16_9",
    ]

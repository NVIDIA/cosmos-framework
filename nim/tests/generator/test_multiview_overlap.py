# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Concurrent multiview staging; runtime-dependent overlap tests live in runtime/."""

import threading
import time
from types import SimpleNamespace

import pytest
from cosmos3_serving.generator import multiview
from cosmos3_serving.generator.schemas import MULTIVIEW_CAMERA_KEYS


def _request(count):
    views = [
        SimpleNamespace(camera_key=key, prompt="caption", control="ctl", vision=None)
        for key in MULTIVIEW_CAMERA_KEYS[:count]
    ]
    return SimpleNamespace(
        model_mode="text2video",
        num_frames=93,
        fps=30.0,
        resolution="480",
        multiview=SimpleNamespace(views=views, output_modality="camera", per_view_negative_prompt=""),
    )


def _build(request):
    return multiview.build_multiview_extra_args(
        request,
        request_dir="/tmp",
        allow_url_input=False,
        max_image_input_bytes=1,
        max_video_input_bytes=1,
        max_lidar_input_bytes=1,
    )


def test_views_stage_concurrently_in_camera_order(monkeypatch):
    barrier = threading.Barrier(3, timeout=10)

    def probe(path):
        barrier.wait()  # Deadlocks unless all three views probe at once.

    monkeypatch.setattr(
        multiview, "decode_media_input", lambda *_, filename, **__: SimpleNamespace(path=f"/tmp/{filename}")
    )
    monkeypatch.setattr(multiview, "probe_video", probe)
    monkeypatch.setattr(multiview, "_require_multiview_control_video", lambda *_, **__: None)
    views = _build(_request(3))["multiview"]["views"]
    assert [v["camera_key"] for v in views] == list(MULTIVIEW_CAMERA_KEYS[:3])
    assert [v["control_path"] for v in views] == [f"/tmp/multiview_control_{i:02d}.mp4" for i in range(3)]


def test_first_failing_view_in_camera_order_is_reported(monkeypatch):
    def probe(path):
        index = int(path[-6:-4])
        if index == 0:
            time.sleep(0.2)  # The earlier view fails last.
        if index in (0, 2):
            raise ValueError(f"bad control {index}")

    monkeypatch.setattr(
        multiview, "decode_media_input", lambda *_, filename, **__: SimpleNamespace(path=f"/tmp/{filename}")
    )
    monkeypatch.setattr(multiview, "probe_video", probe)
    monkeypatch.setattr(multiview, "_require_multiview_control_video", lambda *_, **__: None)
    with pytest.raises(ValueError, match="bad control 0"):
        _build(_request(3))



def test_multiview_predicates_agree_on_each_representation():
    assert multiview.is_multiview_request(_request(1))
    assert not multiview.is_multiview_request(SimpleNamespace(multiview=None))
    assert not multiview.is_multiview_request(SimpleNamespace())
    assert multiview.is_multiview_video_args({"multiview": {"views": []}})
    assert not multiview.is_multiview_video_args({"multiview": None})
    assert not multiview.is_multiview_video_args({"wsm": {}})
    assert not multiview.is_multiview_video_args(None)
    assert multiview.is_multiview_variant(SimpleNamespace(model_variant="multiview"))
    assert not multiview.is_multiview_variant(SimpleNamespace(model_variant="nano"))
    assert not multiview.is_multiview_variant(SimpleNamespace())


def test_staging_takes_no_frame_size():
    import inspect

    params = inspect.signature(multiview.build_multiview_extra_args).parameters
    assert "width" not in params and "height" not in params

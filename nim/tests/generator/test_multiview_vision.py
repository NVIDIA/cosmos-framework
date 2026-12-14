# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Image2video vision staging: one read per input, error of the matching interpretation."""

import base64
import io

import pytest
from PIL import Image
from cosmos3_serving.generator import media, multiview


def _png(size=(4, 4)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (9, 8, 7)).save(buffer, format="PNG")
    return buffer.getvalue()


def _stage(reference, tmp_path, *, image_cap=1_000_000, video_cap=1_000_000, allow_url=False):
    return multiview._decode_first_frame_vision(
        reference,
        request_dir=str(tmp_path),
        index=0,
        allow_url_input=allow_url,
        max_image_input_bytes=image_cap,
        max_video_input_bytes=video_cap,
    )


def _b64(data):
    return base64.b64encode(data).decode()


class _Response:
    def __init__(self, body, content_type):
        self.headers = {"Content-Type": content_type, "Content-Length": str(len(body))}
        self.url = "https://example.test/vision"
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self._body


def test_url_image_is_fetched_once(tmp_path, monkeypatch):
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        return _Response(_png(), "image/png")

    monkeypatch.setattr(media.requests, "get", get)
    path = _stage("https://example.test/vision", tmp_path, allow_url=True)
    assert len(calls) == 1
    assert Image.open(path).size == (4, 4)


def test_url_video_is_fetched_once_and_yields_its_first_frame(tmp_path, monkeypatch):
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        return _Response(b"video bytes", "video/mp4")

    monkeypatch.setattr(media.requests, "get", get)
    monkeypatch.setattr(
        multiview,
        "decode_video_frames",
        lambda path, **kwargs: [Image.new("RGB", (6, 6))],
    )
    path = _stage("https://example.test/vision", tmp_path, allow_url=True)
    assert len(calls) == 1
    assert Image.open(path).size == (6, 6)


def test_url_with_other_content_type_is_rejected_after_one_fetch(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        media.requests,
        "get",
        lambda url, **kwargs: calls.append(url) or _Response(b"<html>", "text/html"),
    )
    with pytest.raises(ValueError, match="image or video"):
        _stage("https://example.test/vision", tmp_path, allow_url=True)
    assert len(calls) == 1


def test_corrupt_image_reports_the_image_error(tmp_path):
    data = _png()[:-20]
    with pytest.raises(ValueError, match="valid image"):
        _stage(_b64(data), tmp_path)


def test_oversized_image_reports_the_image_limit_not_the_video_one(tmp_path):
    with pytest.raises(ValueError, match="Image input exceeds the 10 byte"):
        _stage(_b64(_png()), tmp_path, image_cap=10)


def test_invalid_video_reports_the_video_error(tmp_path, monkeypatch):
    def fail(path, **kwargs):
        raise media.MediaValidationError("Provided data does not contain a valid video: bad")

    monkeypatch.setattr(multiview, "decode_video_frames", fail)
    monkeypatch.setattr(multiview, "_is_video_container", lambda path: True)
    with pytest.raises(ValueError, match="valid video"):
        _stage(_b64(b"not an image"), tmp_path)


def test_oversized_video_reports_the_video_limit(tmp_path):
    with pytest.raises(ValueError, match="exceeds the 8 byte"):
        _stage(_b64(b"x" * 20), tmp_path, image_cap=4, video_cap=8)


def test_bytes_that_are_neither_report_the_image_error(tmp_path, monkeypatch):
    def fail(path, **kwargs):
        raise media.MediaValidationError("no video stream")

    monkeypatch.setattr(multiview, "decode_video_frames", fail)
    monkeypatch.setattr(multiview, "_is_video_container", lambda path: False)
    with pytest.raises(ValueError, match="valid image"):
        _stage(_b64(b"garbage"), tmp_path)


def test_video_without_frames_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(multiview, "decode_video_frames", lambda path, **kwargs: [])
    with pytest.raises(ValueError, match="no decodable frames"):
        _stage(_b64(b"video"), tmp_path)

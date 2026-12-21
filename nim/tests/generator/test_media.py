# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import base64
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cosmos3_serving.generator import media

from cosmos3_serving.generator.media import (
    VideoInfo,
    decode_media_input,
    decode_video_frames,
    encode_video_frames,
    probe_video,
    require_conditioning_frames,
    require_transfer_video,
)


@pytest.fixture(scope="module")
def asset_video(tmp_path_factory):
    import av
    path = tmp_path_factory.mktemp("video") / "test.mp4"
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libvpx-vp9", rate=24)
        stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
        for color in range(8):
            frame = av.VideoFrame.from_ndarray(np.full((24, 32, 3), color * 30, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return path



@pytest.fixture
def nvdec_library_missing(monkeypatch):
    def _cdll(name):
        raise OSError(f"{name}: cannot open shared object file")

    media.nvdec_load_error.cache_clear()
    monkeypatch.setattr(media, "ctypes", SimpleNamespace(CDLL=_cdll))
    yield
    media.nvdec_load_error.cache_clear()


def _stream_for_codec(codec_name: str):
    codec = SimpleNamespace(canonical_name=codec_name, name=codec_name)
    return SimpleNamespace(
        codec_name=codec_name,
        codec_context=SimpleNamespace(codec=codec),
    )


def _streams_with_best(stream):
    return SimpleNamespace(
        video=[] if stream is None else [stream],
        best=lambda media_type: stream if media_type == "video" else None,
    )


def test_patched_stream_descriptor_identifies_h264_without_decoder_context():
    stream = SimpleNamespace(codec_name="h264", codec_context=None)

    assert (
        media._canonical_video_codec(stream, source="h264.mp4")
        == "h264"
    )


def test_generator_classifies_the_best_video_stream_not_the_first_declared():
    first = _stream_for_codec("mpeg4")
    best = _stream_for_codec("vp9")
    selections = []
    streams = SimpleNamespace(
        video=[first, best],
        best=lambda media_type: (
            selections.append(media_type) or best
        ),
    )
    container = SimpleNamespace(streams=streams)

    selected = media._video_stream(container, source="multi-stream.mkv")

    assert selected is best
    assert media._canonical_video_codec(
        selected, source="multi-stream.mkv"
    ) == "vp9"
    assert selections == ["video"]


@pytest.mark.host_only  # needs a software VP9 encoder
def test_probe_and_decode_valid_mp4(asset_video):
    info = probe_video(str(asset_video))
    assert info.frame_count >= 5
    assert info.width > 0
    assert info.height > 0
    frames = decode_video_frames(str(asset_video), max_frames=2, keep="first")
    assert len(frames) == 2
    assert all(frame.mode == "RGB" for frame in frames)


@pytest.mark.host_only  # needs a software VP9 encoder
def test_valid_mp4_data_url_is_written_and_probeable(tmp_path, asset_video):
    payload = base64.b64encode(asset_video.read_bytes()).decode()
    decoded = decode_media_input(
        f"data:video/mp4;base64,{payload}",
        media_type="video",
        temp_dir=str(tmp_path),
        filename="input.mp4",
        allow_url=True,
        max_bytes=75_000_000,
    )
    assert probe_video(decoded.path).frame_count >= 5


@pytest.mark.parametrize("prefix", ["", "data:application/octet-stream;base64,"])
def test_lidar_input_stages_binary_bytes(tmp_path, prefix):
    # Tensor validation belongs to the backend; ingestion preserves the bytes.
    contents = b"\x00\xffnumeric lidar payload"
    decoded = decode_media_input(
        prefix + base64.b64encode(contents).decode(),
        media_type="lidar",
        temp_dir=str(tmp_path),
        filename="control.safetensors",
        allow_url=False,
        max_bytes=len(contents),
    )
    assert Path(decoded.path).read_bytes() == contents
    assert decoded.image_size is None


@pytest.mark.parametrize(
    ("media_type", "mime_type"),
    [
        ("image", "application/octet-stream"),
        ("video", "application/octet-stream"),
        ("lidar", "image/png"),
        ("lidar", "video/mp4"),
        ("lidar", "lidar/safetensors"),
    ],
)
def test_data_url_rejects_mismatched_mime_type(tmp_path, media_type, mime_type):
    with pytest.raises(ValueError, match="data URL MIME type"):
        decode_media_input(
            f"data:{mime_type};base64,aGVsbG8=",
            media_type=media_type,
            temp_dir=str(tmp_path),
            filename="input.bin",
            allow_url=False,
        )


def test_decode_media_input_returns_validated_dimensions(tmp_path, monkeypatch):
    verified = []

    class _Image:
        size = (17, 11)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def verify(self):
            verified.append(True)

    monkeypatch.setitem(
        __import__("sys").modules,
        "PIL",
        SimpleNamespace(
            Image=SimpleNamespace(open=lambda _data: _Image()),
            UnidentifiedImageError=OSError,
        ),
    )
    image_bytes = b"validated image bytes"
    payload = base64.b64encode(image_bytes).decode()

    decoded = decode_media_input(
        payload,
        media_type="image",
        temp_dir=str(tmp_path),
        filename="input.png",
        allow_url=False,
    )

    assert Path(decoded.path).read_bytes() == image_bytes
    assert decoded.image_size == (17, 11)
    assert verified == [True]


@pytest.mark.host_only  # needs a software VP9 encoder
def test_first_and_last_selection_choose_video_ends(asset_video):
    first = decode_video_frames(str(asset_video), max_frames=1, keep="first")
    last = decode_video_frames(str(asset_video), max_frames=1, keep="last")
    assert len(first) == len(last) == 1
    assert first[0].size == last[0].size
    assert first[0].tobytes() != last[0].tobytes()


@pytest.mark.parametrize("codec_name", ["h264", "mpeg4"])
def test_probe_falls_back_to_reasoner_nvdec_when_pyav_decoder_is_missing(
    monkeypatch, codec_name
):
    class _Container:
        streams = _streams_with_best(_stream_for_codec(codec_name))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, _stream):
            raise RuntimeError(
                "Invalid argument: 'avcodec_open2(\"h264_v4l2m2m\", {})' returned 22"
            )

    monkeypatch.setitem(
        __import__("sys").modules,
        "av",
        SimpleNamespace(open=lambda *_args, **_kwargs: _Container()),
    )
    calls = []

    def _decode(path, **kwargs):
        calls.append((path, kwargs))
        return np.empty((0, 24, 32, 3), dtype=np.uint8), {
            "total_num_frames": 17,
            "width": 32,
            "height": 24,
        }

    monkeypatch.setattr(media, "_decode_with_nvdec", _decode)

    source = f"{codec_name}.mp4"
    assert probe_video(source) == VideoInfo(17, 32, 24)
    assert calls == [(source, {"validate_only": True})]


@pytest.mark.parametrize("codec_name", ["h264", "mpeg4"])
@pytest.mark.parametrize("keep", ["first", "last"])
def test_frame_decode_falls_back_to_reasoner_nvdec_with_exact_selection(
    monkeypatch, keep, codec_name
):
    class _Container:
        streams = _streams_with_best(_stream_for_codec(codec_name))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, _stream):
            raise RuntimeError(
                "Invalid argument: 'avcodec_open2(\"h264_v4l2m2m\", {})' returned 22"
            )

    monkeypatch.setitem(
        __import__("sys").modules,
        "av",
        SimpleNamespace(open=lambda *_args, **_kwargs: _Container()),
    )
    calls = []

    def _decode(path, **kwargs):
        calls.append((path, kwargs))
        return np.full((2, 3, 4, 3), 127, dtype=np.uint8), {}

    monkeypatch.setattr(media, "_decode_with_nvdec", _decode)

    source = f"{codec_name}.mp4"
    frames = decode_video_frames(source, max_frames=2, keep=keep)

    assert len(frames) == 2
    assert all(frame.mode == "RGB" and frame.size == (4, 3) for frame in frames)
    assert calls == [(source, {"max_frames": 2, "keep": keep})]


def _hw_codec_without_software_decoder(monkeypatch, codec_name="h264"):
    class _Container:
        streams = _streams_with_best(_stream_for_codec(codec_name))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, _stream):
            raise RuntimeError("no software decoder for this codec")

    monkeypatch.setitem(
        __import__("sys").modules,
        "av",
        SimpleNamespace(open=lambda *_args, **_kwargs: _Container()),
    )


def _probe(source):
    return probe_video(source)


def _decode_frames(source):
    return decode_video_frames(source, max_frames=2, keep="first")


@pytest.mark.parametrize("read", [_probe, _decode_frames])
def test_nvdec_decode_without_libnvcuvid_is_a_deployment_error(
    monkeypatch, nvdec_library_missing, read
):
    _hw_codec_without_software_decoder(monkeypatch)

    def _decode(path, **kwargs):
        # PyNvVideoCodec's SimpleDecoder error when the runtime omits libnvcuvid.
        raise ValueError(
            "Video resolution or format not supported on this GPU. Error: "
            "SimpleDecoder constructor failed: Failed to open dynamic library: "
            "cuvid: libnvcuvid.so.1: cannot open shared object file"
        )

    monkeypatch.setattr(media, "_decode_with_nvdec", _decode)

    with pytest.raises(media.MediaDecoderUnavailableError) as raised:
        read("h264.mp4")

    # Not a ValueError, so the HTTP layer maps it to 500 instead of 422.
    assert not isinstance(raised.value, ValueError)


@pytest.mark.parametrize("read", [_probe, _decode_frames])
def test_nvdec_rejection_before_decode_stays_a_validation_error(
    monkeypatch, nvdec_library_missing, read
):
    _hw_codec_without_software_decoder(monkeypatch)

    def _decode(path, **kwargs):
        raise ValueError(
            "Hardware decoding is disabled and codec 'h264' has no software fallback."
        )

    monkeypatch.setattr(media, "_decode_with_nvdec", _decode)

    with pytest.raises(
        media.MediaValidationError, match="Hardware decoding is disabled"
    ):
        read("h264.mp4")


@pytest.mark.host_only  # needs a software VP9 encoder
def test_software_decoded_video_does_not_need_nvdec(nvdec_library_missing, asset_video):
    assert media.nvdec_load_error() is not None

    assert probe_video(str(asset_video)).frame_count >= 5
    assert len(_decode_frames(str(asset_video))) == 2


@pytest.mark.parametrize("read", [_probe, _decode_frames])
def test_malformed_software_codec_without_libnvcuvid_stays_a_validation_error(
    monkeypatch, nvdec_library_missing, read
):
    _hw_codec_without_software_decoder(monkeypatch, codec_name="vp9")
    monkeypatch.setattr(media, "_decode_with_nvdec", None)

    with pytest.raises(
        media.MediaValidationError, match="software decode of 'vp9' failed"
    ):
        read("vp9.webm")


@pytest.mark.parametrize("codec_name", ["vp8", "vp9", "av1"])
def test_probe_never_falls_back_to_nvdec_for_software_codecs(
    monkeypatch,
    codec_name,
):
    class _Container:
        streams = _streams_with_best(_stream_for_codec(codec_name))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, _stream):
            raise RuntimeError("software decoder rejected malformed payload")

    monkeypatch.setitem(
        __import__("sys").modules,
        "av",
        SimpleNamespace(open=lambda *_args, **_kwargs: _Container()),
    )
    nvdec_calls = []
    monkeypatch.setattr(
        media,
        "_decode_with_nvdec",
        lambda *args, **kwargs: nvdec_calls.append((args, kwargs)),
    )

    with pytest.raises(
        media.MediaValidationError,
        match=rf"software decode of '{codec_name}' failed",
    ):
        probe_video(f"{codec_name}.webm")

    assert nvdec_calls == []


def test_frame_decode_never_falls_back_to_nvdec_for_software_codec(
    monkeypatch,
):
    class _Container:
        streams = _streams_with_best(_stream_for_codec("vp9"))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, _stream):
            raise RuntimeError("software decoder rejected malformed payload")

    monkeypatch.setitem(
        __import__("sys").modules,
        "av",
        SimpleNamespace(open=lambda *_args, **_kwargs: _Container()),
    )
    nvdec_calls = []
    monkeypatch.setattr(
        media,
        "_decode_with_nvdec",
        lambda *args, **kwargs: nvdec_calls.append((args, kwargs)),
    )

    with pytest.raises(
        media.MediaValidationError,
        match=r"software decode of 'vp9' failed",
    ):
        decode_video_frames("vp9.webm", max_frames=2, keep="first")

    assert nvdec_calls == []


@pytest.mark.parametrize(
    ("codec_name", "source"),
    [("h263", "h263.mp4"), ("mjpeg", "mjpeg.avi")],
)
def test_unapproved_codec_is_rejected_before_decode_or_nvdec(
    monkeypatch, codec_name, source
):
    decode_calls = []

    class _Container:
        streams = _streams_with_best(_stream_for_codec(codec_name))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, _stream):
            decode_calls.append(True)
            return iter(())

    monkeypatch.setitem(
        __import__("sys").modules,
        "av",
        SimpleNamespace(open=lambda *_args, **_kwargs: _Container()),
    )
    nvdec_calls = []
    monkeypatch.setattr(
        media,
        "_decode_with_nvdec",
        lambda *args, **kwargs: nvdec_calls.append((args, kwargs)),
    )

    with pytest.raises(
        media.MediaValidationError,
        match=rf"Unsupported video codec '{codec_name}'",
    ):
        probe_video(source)

    assert decode_calls == []
    assert nvdec_calls == []


def test_unidentified_codec_is_rejected_without_nvdec_fallback(monkeypatch):
    class _BrokenCodecContext:
        @property
        def codec(self):
            raise RuntimeError("no codec descriptor")

    broken_stream = SimpleNamespace(codec_context=_BrokenCodecContext())

    class _Container:
        streams = _streams_with_best(broken_stream)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setitem(
        __import__("sys").modules,
        "av",
        SimpleNamespace(open=lambda *_args, **_kwargs: _Container()),
    )
    nvdec_calls = []
    monkeypatch.setattr(
        media,
        "_decode_with_nvdec",
        lambda *args, **kwargs: nvdec_calls.append((args, kwargs)),
    )

    with pytest.raises(
        media.MediaValidationError,
        match="cannot be routed safely",
    ):
        probe_video("unknown.mp4")

    assert nvdec_calls == []


def test_malformed_base64_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Invalid base64 encoding for video"):
        decode_media_input(
            "data:video/mp4;base64,not-base64!",
            media_type="video",
            temp_dir=str(tmp_path),
            filename="input.mp4",
            allow_url=True,
            max_bytes=75_000_000,
        )


def test_oversized_decoded_video_is_rejected(tmp_path):
    payload = base64.b64encode(b"1234").decode()
    with pytest.raises(ValueError, match="decoded-size limit"):
        decode_media_input(
            payload,
            media_type="video",
            temp_dir=str(tmp_path),
            filename="input.mp4",
            allow_url=True,
            max_bytes=3,
        )


def test_video_url_is_streamed_and_requires_video_content_type(
    tmp_path, monkeypatch
):
    class _Response:
        headers = {"Content-Type": "video/mp4", "Content-Length": "4"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            yield b"12"
            yield b"34"

    monkeypatch.setattr(media.requests, "get", lambda *a, **k: _Response())
    decoded = decode_media_input(
        "https://example.com/clip.mp4",
        media_type="video",
        temp_dir=str(tmp_path),
        filename="input.mp4",
        allow_url=True,
        max_bytes=4,
    )
    assert Path(decoded.path).read_bytes() == b"1234"


@pytest.mark.parametrize(
    ("content_type", "accepted"),
    [
        ("application/octet-stream", True),
        ("application/octet-stream; charset=binary", True),
        ("lidar/safetensors", False),
        ("video/mp4", False),
    ],
)
def test_lidar_url_accepts_the_same_mime_type_as_base64(
    tmp_path, monkeypatch, content_type, accepted
):
    contents = b"\x00\xffnumeric lidar payload"

    class _Response:
        headers = {"Content-Type": content_type}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            yield contents

    monkeypatch.setattr(media.requests, "get", lambda *a, **k: _Response())

    def _decode():
        return decode_media_input(
            "https://example.com/control.safetensors",
            media_type="lidar",
            temp_dir=str(tmp_path),
            filename="control.safetensors",
            allow_url=True,
            max_bytes=len(contents),
        )

    if accepted:
        assert Path(_decode().path).read_bytes() == contents
    else:
        with pytest.raises(ValueError, match="expected application/octet-stream"):
            _decode()


def test_mp4_url_accepts_generic_octet_stream_content_type(tmp_path, monkeypatch):
    class _Response:
        headers = {"Content-Type": "application/octet-stream"}
        url = "https://raw.githubusercontent.com/example/robot_pouring.mp4"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            yield b"mp4-bytes"

    monkeypatch.setattr(media.requests, "get", lambda *a, **k: _Response())
    decoded = decode_media_input(
        "https://github.com/example/download/robot_pouring.mp4",
        media_type="video",
        temp_dir=str(tmp_path),
        filename="input.mp4",
        allow_url=True,
        max_bytes=75_000_000,
    )
    assert Path(decoded.path).read_bytes() == b"mp4-bytes"


def test_octet_stream_without_mp4_name_is_rejected(tmp_path, monkeypatch):
    class _Response:
        headers = {"Content-Type": "application/octet-stream"}
        url = "https://example.com/download/opaque"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            yield b"unknown"

    monkeypatch.setattr(media.requests, "get", lambda *a, **k: _Response())
    with pytest.raises(ValueError, match=r"expected video/\*"):
        decode_media_input(
            "https://example.com/download/opaque",
            media_type="video",
            temp_dir=str(tmp_path),
            filename="input.mp4",
            allow_url=True,
            max_bytes=75_000_000,
        )


def test_video_url_honors_allow_url_input(tmp_path):
    with pytest.raises(ValueError, match="URL inputs are not allowed for video"):
        decode_media_input(
            "https://example.com/clip.mp4",
            media_type="video",
            temp_dir=str(tmp_path),
            filename="input.mp4",
            allow_url=False,
            max_bytes=75_000_000,
        )


def test_corrupt_video_is_rejected(tmp_path):
    path = tmp_path / "corrupt.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="does not contain a valid video"):
        probe_video(str(path))


def test_audio_only_media_is_rejected(monkeypatch):
    class _Container:
        streams = _streams_with_best(None)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    class _Av:
        @staticmethod
        def open(*args, **kwargs):
            return _Container()

    monkeypatch.setitem(__import__("sys").modules, "av", _Av())
    with pytest.raises(ValueError, match="valid video stream"):
        probe_video("audio-only.mp4")


def test_insufficient_conditioning_frames_are_rejected():
    with pytest.raises(ValueError, match="requires at least 9.*got 8"):
        require_conditioning_frames(
            VideoInfo(frame_count=8, width=32, height=24),
            [0, 2],
            temporal_compression_factor=4,
        )


def test_conditioning_frame_requirement_is_returned():
    required = require_conditioning_frames(
        VideoInfo(frame_count=9, width=32, height=24),
        [2, 0, 1],
        temporal_compression_factor=4,
    )
    assert required == 9


@pytest.mark.parametrize(
    ("source_width", "source_height", "target_width", "target_height"),
    [
        (1280, 720, 832, 480),
        (1104, 832, 736, 544),
        (105, 100, 100, 100),
    ],
    ids=("16:9", "4:3", "five-percent-boundary"),
)
def test_transfer_video_accepts_current_fixture_aspect_ratio_at_480p(
    source_width,
    source_height,
    target_width,
    target_height,
):
    require_transfer_video(
        VideoInfo(
            frame_count=121,
            width=source_width,
            height=source_height,
        ),
        num_output_frames=121,
        target_width=target_width,
        target_height=target_height,
        label="Transfer control video",
    )


def test_transfer_video_rejects_aspect_ratio_difference_above_five_percent():
    with pytest.raises(ValueError, match="does not match requested output"):
        require_transfer_video(
            VideoInfo(frame_count=121, width=1280, height=720),
            num_output_frames=121,
            target_width=736,
            target_height=544,
            label="Edge control video",
        )


def test_transfer_video_still_requires_enough_frames():
    with pytest.raises(ValueError, match="requires at least 121, got 120"):
        require_transfer_video(
            VideoInfo(frame_count=120, width=1280, height=720),
            num_output_frames=121,
            target_width=832,
            target_height=480,
            label="Edge control video",
        )


def test_encoded_generator_video_roundtrips(tmp_path):
    frames = [np.full((32, 32, 3), color, dtype=np.uint8) for color in (30, 90, 150)]
    encoded = encode_video_frames(
        iter(frames), width=32, height=32, fps=24, crf=15,
        timeout=10, max_encoded_bytes=1000000,
    )
    path = tmp_path / "generated.mp4"
    path.write_bytes(encoded)
    info = probe_video(str(path))
    assert (info.width, info.height, info.frame_count) == (32, 32, 3)
    decoded = decode_video_frames(str(path), max_frames=3, keep="first")
    assert len(decoded) == 3
    assert np.asarray(decoded[0]).mean() < np.asarray(decoded[-1]).mean()


def test_video_encoder_starts_ffmpeg_without_preexec_fn(monkeypatch):
    import subprocess

    started = []
    popen = subprocess.Popen

    def spy(*args, **kwargs):
        started.append(kwargs)
        return popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy)
    frames = [np.zeros((64, 64, 3), dtype=np.uint8)] * 2
    encoded = media.encode_video_frames(
        frames, width=64, height=64, fps=24, crf=40, timeout=60, max_encoded_bytes=1 << 20
    )

    assert encoded
    # preexec_fn runs Python in a forked child of the multithreaded server and can deadlock.
    assert [kwargs.get("preexec_fn") for kwargs in started] == [None]


def test_decoded_byte_limits_are_the_data_model_limits():
    from cosmos3_serving.generator.schemas import shapes

    assert media.MAX_VIDEO_INPUT_BYTES == shapes.MAX_VIDEO_INPUT_BYTES


DEFAULT_DOCKER_SHM = 64 * 1024 * 1024


def shm_free(monkeypatch, free_bytes):
    monkeypatch.setattr(media, "_warned_scratch_fallback", False)
    monkeypatch.delenv(media.SCRATCH_DIR_ENV, raising=False)
    monkeypatch.setattr(media.os, "statvfs", lambda _path: SimpleNamespace(f_bavail=free_bytes, f_frsize=1))


def test_roomy_shm_is_preferred(monkeypatch):
    shm_free(monkeypatch, 16 * 1024**3)
    assert media.scratch_dir(media.MAX_VIDEO_INPUT_BYTES) == media.SHM_DIR


def test_default_container_shm_falls_back_to_disk(monkeypatch):
    # One input video may be larger than the whole default /dev/shm.
    shm_free(monkeypatch, DEFAULT_DOCKER_SHM)
    assert media.scratch_dir(media.MAX_VIDEO_INPUT_BYTES) == tempfile.gettempdir()


def test_missing_shm_falls_back_to_disk(monkeypatch):
    shm_free(monkeypatch, 0)

    def missing(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(media.os, "statvfs", missing)
    assert media.scratch_dir(0) == tempfile.gettempdir()


def test_env_override_skips_the_probe(monkeypatch, tmp_path):
    monkeypatch.setattr(media.os, "statvfs", lambda _path: pytest.fail("probed despite an override"))
    monkeypatch.setenv(media.SCRATCH_DIR_ENV, str(tmp_path))
    assert media.scratch_dir(media.MAX_VIDEO_INPUT_BYTES) == str(tmp_path)

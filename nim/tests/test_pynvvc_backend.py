# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""PyNvVideoCodec error handling with the real vLLM runtime installed."""

from fractions import Fraction
from io import BytesIO
import os
from pathlib import Path
from queue import LifoQueue
import struct
import subprocess
import threading
from types import SimpleNamespace

import pytest

nvc = pytest.importorskip("PyNvVideoCodec")
import av  # noqa: E402
import torch  # noqa: E402
from cosmos3_serving.generator.media import (  # noqa: E402
    MediaValidationError,
    VideoInfo,
    decode_video_frames,
    probe_video,
)
from PIL import Image  # noqa: E402
from vllm.multimodal import pynvvc_backend  # noqa: E402
from vllm.multimodal.pynvvc_backend import PyNVVideoBackend  # noqa: E402
from vllm.multimodal.media.connector import merge_media_io_kwargs  # noqa: E402
from vllm.multimodal.media.image import ImageMediaIO  # noqa: E402
from vllm.multimodal.media.video import VideoMediaIO  # noqa: E402


_H264_FIXTURE = Path(
    os.environ.get(
        "COSMOS3_H264_TEST_FIXTURE",
        Path(__file__).resolve().parents[3]
        / "examples"
        / "assets"
        / "video_caption.mp4",
    )
)


def _avi_bytes(packets, fourcc, width, height, fps):
    """Build the indexed, single-stream AVI subset needed by these tests."""
    def chunk(tag, payload):
        return tag + struct.pack("<I", len(payload)) + payload + b"\0" * (len(payload) % 2)

    fps = Fraction(fps)
    max_size = max(len(data) for data, _keyframe in packets)
    avih = struct.pack(
        "<14I", round(1_000_000 / fps), 0, 0, 0x10, len(packets), 0, 1,
        max_size, width, height, 0, 0, 0, 0,
    )
    strh = struct.pack(
        "<4s4sIHH8I4h", b"vids", fourcc, 0, 0, 0, 0, fps.denominator,
        fps.numerator, 0, len(packets), max_size, 0xFFFFFFFF, 0, 0, 0, width, height,
    )
    strf = struct.pack(
        "<IiiHH4sIiiII", 40, width, height, 1, 24, fourcc, width * height * 3, 0, 0, 0, 0,
    )
    headers = chunk(b"avih", avih) + chunk(
        b"LIST", b"strl" + chunk(b"strh", strh) + chunk(b"strf", strf)
    )
    movi, index = bytearray(b"movi"), bytearray()
    for data, keyframe in packets:
        index += struct.pack("<4sIII", b"00dc", 0x10 if keyframe else 0, len(movi), len(data))
        movi += chunk(b"00dc", data)
    return chunk(
        b"RIFF", b"AVI " + chunk(b"LIST", b"hdrl" + headers)
        + chunk(b"LIST", movi) + chunk(b"idx1", index),
    )


@pytest.fixture(scope="module")
def avi_videos(tmp_path_factory):
    directory = tmp_path_factory.mktemp("avi")
    videos = {}
    info = probe_video(str(_H264_FIXTURE))
    with av.open(str(_H264_FIXTURE)) as container:
        stream = container.streams.best("video")
        fps = stream.average_rate
        # Uses codecpar, so H.264 needs no software decoder or encoder.
        bsf = av.BitStreamFilterContext("h264_mp4toannexb", stream)
        packets = []
        for packet in container.demux(stream):
            if packet.size:
                packets.extend((bytes(p), p.is_keyframe) for p in bsf.filter(packet))
        packets.extend((bytes(p), p.is_keyframe) for p in bsf.filter())
    path = directory / "h264.avi"
    path.write_bytes(_avi_bytes(packets, b"H264", info.width, info.height, fps))
    videos["h264"] = path, info

    info = VideoInfo(frame_count=8, width=128, height=96)
    rgb = b"".join(
        bytes((255 * (7 - i) // 7, 32, 255 * i // 7)) * (info.width * info.height)
        for i in range(info.frame_count)
    )
    vp9 = directory / "vp9.mp4"
    subprocess.run(
        [
            "/usr/local/bin/ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "128x96", "-r", "4",
            "-i", "-", "-an", "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p",
            "-f", "mp4", "-y", str(vp9),
        ],
        input=rgb,
        check=True,
    )
    with av.open(str(vp9)) as container:
        packets = [(bytes(p), p.is_keyframe) for p in container.demux(video=0) if p.size]
    path = directory / "vp9.avi"
    path.write_bytes(_avi_bytes(packets, b"VP90", info.width, info.height, 4))
    videos["vp9"] = path, info

    jpeg = BytesIO()
    Image.new("RGB", (info.width, info.height), "red").save(jpeg, format="JPEG")
    packets = [(jpeg.getvalue(), True)] * info.frame_count
    path = directory / "mjpeg.avi"
    path.write_bytes(_avi_bytes(packets, b"MJPG", info.width, info.height, 4))
    videos["mjpeg"] = path, info
    return videos


def test_decoder_is_reused_after_success(monkeypatch):
    monkeypatch.setattr(PyNVVideoBackend, "_idle_decoders", LifoQueue())
    create_decoder = PyNVVideoBackend._create_decoder
    calls = []

    def counted_create(cls, *args, **kwargs):
        calls.append(1)
        return create_decoder(*args, **kwargs)

    monkeypatch.setattr(PyNVVideoBackend, "_create_decoder", classmethod(counted_create))
    video = _H264_FIXTURE.read_bytes()
    first, _ = PyNVVideoBackend.load_bytes(video, num_frames=4)
    second, _ = PyNVVideoBackend.load_bytes(video, num_frames=4)

    assert len(calls) == 1
    assert first.shape == second.shape


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_cuda_stream_is_created_for_each_decoder_device():
    original_device = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        first = PyNVVideoBackend.get_cuda_stream(torch.cuda.current_device())

        torch.cuda.set_device(1)
        second = PyNVVideoBackend.get_cuda_stream(torch.cuda.current_device())

        assert first.device == torch.device("cuda:0")
        assert second.device == torch.device("cuda:1")
        assert second is not first
    finally:
        torch.cuda.set_device(original_device)


class _IndexMismatchDecoder:
    def __len__(self):
        return 2

    @staticmethod
    def get_stream_metadata():
        return SimpleNamespace(average_fps=30.0, width=16, height=16)

    @staticmethod
    def get_batch_frames_by_index(_indices):
        raise IndexError("list index out of range")


class _DelayedMpeg4Decoder:
    def __init__(self):
        self.calls = []

    def __len__(self):
        return 121

    @staticmethod
    def get_stream_metadata():
        return SimpleNamespace(average_fps=30.0, width=1920, height=1080)

    def get_batch_frames_by_index(self, indices):
        self.calls.append(indices)
        if 120 in indices and indices != [120]:
            raise IndexError("delayed final frame was requested in a batch")
        return [object() for _ in indices]


def test_h264_descriptor_and_demux_work_without_software_decoder():
    data = _H264_FIXTURE.read_bytes()

    with av.open(BytesIO(data), mode="r") as container:
        stream = container.streams.best("video")
        assert stream is not None
        assert stream.codec_name == "h264"
        assert stream.codec_context is None

    codec, container, demuxed = PyNVVideoBackend._sniff_codec_and_container(data)
    assert codec == "h264"
    assert container == "mov,mp4,m4a,3gp,3g2,mj2"
    assert demuxed > 0


def test_cookbook_h264_decodes_through_nvdec():
    frames, metadata = PyNVVideoBackend.load_bytes(
        _H264_FIXTURE.read_bytes(),
        num_frames=4,
        fps=4.0,
    )

    assert metadata["video_backend"] == "pynvvc"
    assert frames.ndim == 4
    assert frames.shape[0] == 4
    assert frames.shape[-1] == 3
    assert frames.dtype.name == "uint8"


def test_mps_decode_workers_return_the_in_process_frames(monkeypatch, tmp_path):
    data = _H264_FIXTURE.read_bytes()
    expected, expected_metadata = PyNVVideoBackend.load_bytes(data, num_frames=8)
    # Without a running daemon, CUDA clients fall back to ordinary contexts.
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("COSMOS3_VIDEO_DECODE_PROCESSES", "2")
    # Other tests may leave it pointing at a deleted logging config.
    monkeypatch.delenv("VLLM_LOGGING_CONFIG_PATH", raising=False)
    monkeypatch.setattr(pynvvc_backend, "_pool", None)

    frames, metadata = PyNVVideoBackend.load_bytes(data, num_frames=8)

    assert frames.nbytes >= pynvvc_backend._INLINE_FRAME_BYTES
    assert (frames == expected).all()
    assert metadata == expected_metadata
    with pytest.raises(ValueError, match="failed to identify"):
        PyNVVideoBackend.load_bytes(b"not a video")


def test_h264_avi_descriptor_and_demux_work_without_software_decoder(avi_videos):
    path, info = avi_videos["h264"]
    data = path.read_bytes()

    with av.open(BytesIO(data), mode="r") as container:
        stream = container.streams.best("video")
        assert stream is not None
        assert container.format.name == "avi"
        assert stream.codec_name == "h264"
        assert stream.codec_context is None

    assert PyNVVideoBackend._sniff_codec_and_container(data) == ("h264", "avi", info.frame_count)


@pytest.mark.parametrize("codec, backend", [("h264", "pynvvc"), ("vp9", "opencv")])
def test_reasoner_avi_media_io_decodes_with_the_approved_backend(avi_videos, codec, backend):
    path, info = avi_videos[codec]
    frames, metadata = VideoMediaIO(
        ImageMediaIO(), video_backend="pynvvc", num_frames=4
    ).load_bytes(path.read_bytes()).media

    assert metadata["video_backend"] == backend
    assert frames.shape == (4, info.height, info.width, 3)
    assert frames.dtype.name == "uint8"


def test_generator_h264_avi_probes_and_decodes_with_mp4_filename(avi_videos, tmp_path):
    path, info = avi_videos["h264"]
    # Generator requests stage video bytes under this name regardless of format.
    source = tmp_path / "input_video.mp4"
    source.write_bytes(path.read_bytes())
    with av.open(str(source), mode="r") as container:
        assert container.format.name == "avi"
        stream = container.streams.best("video")
        assert stream is not None
        assert stream.codec_name == "h264"
        assert stream.codec_context is None

    assert probe_video(str(source)) == info
    first = decode_video_frames(str(source), max_frames=1, keep="first")
    last = decode_video_frames(str(source), max_frames=1, keep="last")

    assert len(first) == len(last) == 1
    assert first[0].size == last[0].size == (info.width, info.height)
    assert first[0].mode == last[0].mode == "RGB"


@pytest.mark.parametrize("codec", ["malformed", "mjpeg"])
def test_avi_rejects_malformed_or_unapproved_codec_before_decoding(
    avi_videos, monkeypatch, tmp_path, codec
):
    data = (
        b"RIFF\x04\x00\x00\x00AVI "
        if codec == "malformed"
        else avi_videos["mjpeg"][0].read_bytes()
    )
    detected_codec, container, _ = PyNVVideoBackend._sniff_codec_and_container(data)
    assert container == "avi"
    assert detected_codec == ("" if codec == "malformed" else "mjpeg")

    def unexpected_decoder(*args, **kwargs):
        pytest.fail("malformed or unapproved AVI reached a decoder")

    monkeypatch.setattr(PyNVVideoBackend, "_nvdec_decode", unexpected_decoder)
    monkeypatch.setattr(pynvvc_backend.VIDEO_LOADER_REGISTRY, "load", unexpected_decoder)

    with pytest.raises(ValueError, match="Unsupported"):
        PyNVVideoBackend.load_bytes(data, num_frames=1)

    source = tmp_path / "input_video.mp4"
    source.write_bytes(data)
    with pytest.raises(MediaValidationError):
        probe_video(str(source))
    with pytest.raises(MediaValidationError):
        decode_video_frames(str(source), max_frames=1, keep="first")


@pytest.mark.parametrize(
    ("source_frames", "requested", "expected_indices"),
    [(2, -1, [0, 1]), (2, 1, [0]), (3, -1, [0, 1])],
)
def test_tail_trim_preserves_a_complete_short_clip(
    monkeypatch, source_frames, requested, expected_indices
):
    class Decoder:
        def __len__(self):
            return source_frames

        def get_stream_metadata(self):
            return SimpleNamespace(average_fps=10 / 3, width=16, height=16)

        def get_batch_frames_by_index(self, indices):
            return [torch.full((16, 16, 3), i, dtype=torch.uint8) for i in indices]

    monkeypatch.setattr(PyNVVideoBackend, "DELETE_LAST_FRAMES", 1)
    monkeypatch.setattr(PyNVVideoBackend, "_idle_decoders", LifoQueue())
    monkeypatch.setattr(PyNVVideoBackend, "_create_decoder", lambda *a, **kw: Decoder())
    monkeypatch.setattr(
        PyNVVideoBackend, "_sniff_codec_and_container",
        lambda data: ("h264", "mov,mp4,m4a,3gp,3g2,mj2", source_frames),
    )
    frames, metadata = PyNVVideoBackend.load_bytes(b"video", num_frames=requested)
    assert metadata["frames_indices"] == expected_indices
    assert frames[:, 0, 0, 0].tolist() == expected_indices


@pytest.mark.parametrize("fps", [4, 8, 16])
def test_fps_only_video_decodes_full_duration_and_explicit_cap_wins(monkeypatch, fps):
    # Keep real media option merging and frame selection, replacing only the
    # demuxer/decoder boundary with a 20-second source. Native H.264 decoding
    # is exercised separately above.
    class Decoder:
        def __len__(self):
            return 480

        def get_stream_metadata(self):
            return SimpleNamespace(average_fps=24.0, width=16, height=16)

        def get_batch_frames_by_index(self, indices):
            return [torch.full((16, 16, 3), index % 256, dtype=torch.uint8) for index in indices]

    monkeypatch.setattr(PyNVVideoBackend, "_create_decoder", lambda *args, **kwargs: Decoder())
    monkeypatch.setattr(PyNVVideoBackend, "_sniff_codec_and_container", lambda data: ("h264", "mov,mp4,m4a,3gp,3g2,mj2", 480))
    data = b"video"
    defaults = {"video": {"video_backend": "pynvvc", "num_frames": 8}}
    options = merge_media_io_kwargs(defaults, {"video": {"fps": fps}})
    full = VideoMediaIO(ImageMediaIO(), **options["video"]).load_bytes(data).media
    capped = VideoMediaIO(ImageMediaIO(), **{**options["video"], "num_frames": 8}).load_bytes(data).media
    assert full[0].shape[0] > 32
    assert full[0].shape[0] == len(full[1]["frames_indices"])
    assert full[0].shape[0] == 20 * fps
    assert full[1]["frames_indices"][-1] >= full[1]["total_num_frames"] - 2
    assert capped[0].shape[0] == 8
    assert VideoMediaIO(ImageMediaIO(), video_backend="pynvvc").num_frames == 32


def test_nvdec_memory_exhaustion_is_not_reported_as_unsupported_video(monkeypatch):
    semaphore = threading.Semaphore(1)
    monkeypatch.setattr(PyNVVideoBackend, "_sem", semaphore)
    monkeypatch.setattr(PyNVVideoBackend, "_create_decoder", lambda *args, **kwargs: _IndexMismatchDecoder())

    def fail(*args):
        raise RuntimeError("HandleVideoSequence : \nError code : 2\nError Type : cuvidCreateDecoder")

    monkeypatch.setattr(PyNVVideoBackend, "_get_batch_frames_by_index", fail)
    with pytest.raises(RuntimeError, match="NVDEC ran out of GPU memory"):
        PyNVVideoBackend._nvdec_decode(b"video", num_frames=1)
    assert semaphore.acquire(blocking=False)
    semaphore.release()


def test_cookbook_frames_roundtrip_as_vp9_software_decode(tmp_path):
    source_frames, _ = PyNVVideoBackend.load_bytes(
        _H264_FIXTURE.read_bytes(),
        num_frames=4,
        fps=4.0,
    )
    height, width = source_frames.shape[1:3]
    encoded = tmp_path / "video-caption-vp9.mp4"
    subprocess.run(
        [
            "/usr/local/bin/ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            "4",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mp4",
            "-y",
            str(encoded),
        ],
        input=source_frames.tobytes(),
        check=True,
    )

    frames, metadata = PyNVVideoBackend.load_bytes(
        encoded.read_bytes(),
        num_frames=2,
        fps=2.0,
    )
    assert metadata["video_backend"] == "opencv"
    assert frames.ndim == 4
    assert frames.shape[0] == 2
    assert frames.shape[-1] == 3
    assert frames.dtype.name == "uint8"


def test_sniff_classifies_and_demuxes_the_best_video_stream(monkeypatch):
    first = SimpleNamespace(type="video", codec_name="h264")
    best = SimpleNamespace(type="video", codec_name="vp9")
    selections = []
    demuxed_streams = []

    class _Streams:
        @staticmethod
        def best(media_type):
            selections.append(media_type)
            return best

    class _Container:
        format = SimpleNamespace(name="matroska,webm")
        streams = _Streams()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        @staticmethod
        def demux(stream):
            demuxed_streams.append(stream)
            return iter(
                (
                    SimpleNamespace(dts=0, pts=None),
                    SimpleNamespace(dts=None, pts=1),
                    SimpleNamespace(dts=None, pts=None),
                )
            )

    fake_logging = SimpleNamespace(FATAL=0, set_level=lambda _level: None)
    monkeypatch.setattr(
        pynvvc_backend,
        "av",
        SimpleNamespace(
            logging=fake_logging,
            open=lambda *_args, **_kwargs: _Container(),
        ),
    )

    codec, container, packet_count = (
        PyNVVideoBackend._sniff_codec_and_container(b"multi-stream")
    )

    assert (codec, container, packet_count) == ("vp9", "matroska,webm", 2)
    assert selections == ["video"]
    assert demuxed_streams == [best]
    assert demuxed_streams[0] is not first


@pytest.mark.parametrize("codec", ["mpeg4", "h264", "hevc"])
def test_video_uses_stream_sized_decoder_allocation(monkeypatch, codec):
    calls = []
    monkeypatch.setattr(nvc, "SimpleDecoder", lambda path, **kwargs: calls.append((path, kwargs)))
    PyNVVideoBackend._create_decoder(
        "video.mp4", 0, 123, codec=codec
    )

    assert "max_width" not in calls[0][1]
    assert "max_height" not in calls[0][1]


def test_mpeg4_prefetches_delayed_final_frame_before_validation(monkeypatch):
    semaphore = threading.Semaphore(1)
    decoder = _DelayedMpeg4Decoder()
    monkeypatch.setattr(PyNVVideoBackend, "_sem", semaphore)
    monkeypatch.setattr(
        PyNVVideoBackend,
        "_create_decoder",
        classmethod(lambda cls, *args, **kwargs: decoder),
    )

    frames, metadata = PyNVVideoBackend._nvdec_decode(
        b"mpeg4-delayed-frame-fixture",
        n_demuxed=121,
        codec="mpeg4",
        discard_frames=True,
    )

    assert frames.shape == (0, 1080, 1920, 3)
    assert metadata["total_num_frames"] == 121
    assert decoder.calls[0] == [120]
    assert [index for batch in decoder.calls[1:] for index in batch] == list(
        range(120)
    )
    assert all(len(batch) <= 16 for batch in decoder.calls[1:])


def test_index_mismatch_is_reported_as_invalid_video(monkeypatch):
    semaphore = threading.Semaphore(1)
    monkeypatch.setattr(PyNVVideoBackend, "_sem", semaphore)
    monkeypatch.setattr(
        PyNVVideoBackend,
        "_create_decoder",
        classmethod(
            lambda cls, path, gpu_id, cuda_stream_handle, use_cvcuda=False,
            codec="": _IndexMismatchDecoder()
        ),
    )

    with pytest.raises(
        ValueError,
        match=r"^Invalid or unsupported video file\.$",
    ) as exc_info:
        PyNVVideoBackend._nvdec_decode(
            b"decoder-boundary-fixture",
            n_demuxed=2,
            discard_frames=True,
        )

    assert isinstance(exc_info.value.__cause__, IndexError)
    assert semaphore.acquire(blocking=False)
    semaphore.release()


@pytest.mark.parametrize("codec_name", ["vp8", "vp9", "av1"])
def test_approved_software_codecs_route_only_to_opencv(monkeypatch, codec_name):
    expected = (object(), {"video_backend": "opencv"})
    cpu_calls = []

    class _CpuLoader:
        @staticmethod
        def load_bytes(data, num_frames=-1, **kwargs):
            cpu_calls.append((data, num_frames, kwargs))
            return expected

    monkeypatch.setattr(
        PyNVVideoBackend,
        "_sniff_codec_and_container",
        staticmethod(
            lambda _data: (codec_name, "matroska,webm", 3)
        ),
    )
    monkeypatch.setattr(
        pynvvc_backend.VIDEO_LOADER_REGISTRY,
        "load",
        lambda name: _CpuLoader() if name == "opencv" else None,
    )
    monkeypatch.setattr(
        PyNVVideoBackend,
        "_nvdec_decode",
        classmethod(
            lambda cls, *args, **kwargs: pytest.fail(
                "software codec reached NVDEC"
            )
        ),
    )

    assert PyNVVideoBackend.load_bytes(
        b"open-codec", num_frames=2, fps=4.0
    ) is expected
    assert cpu_calls == [(b"open-codec", 2, {"fps": 4.0})]


@pytest.mark.parametrize(
    "codec_name", ["h264", "avc1", "hevc", "hvc1", "mpeg4"]
)
def test_hardware_codecs_route_only_to_nvdec(monkeypatch, codec_name):
    expected = (object(), {"video_backend": "pynvvc"})
    nvdec_calls = []

    monkeypatch.delenv("COSMOS3_DISABLE_HW_DECODING", raising=False)
    monkeypatch.setattr(
        PyNVVideoBackend,
        "_sniff_codec_and_container",
        staticmethod(
            lambda _data: (codec_name, "mov,mp4,m4a,3gp,3g2,mj2", 7)
        ),
    )
    monkeypatch.setattr(
        PyNVVideoBackend,
        "_nvdec_decode",
        classmethod(
            lambda cls, data, **kwargs: (
                nvdec_calls.append((data, kwargs)) or expected
            )
        ),
    )
    monkeypatch.setattr(
        pynvvc_backend.VIDEO_LOADER_REGISTRY,
        "load",
        lambda _name: pytest.fail("hardware codec reached OpenCV"),
    )

    assert PyNVVideoBackend.load_bytes(
        b"hardware-codec", num_frames=4
    ) is expected
    assert nvdec_calls == [
        (
            b"hardware-codec",
            {"num_frames": 4, "n_demuxed": 7, "codec": codec_name},
        )
    ]


@pytest.mark.parametrize(
    ("codec_name", "container"),
    [
        ("h263", "mov,mp4,m4a,3gp,3g2,mj2"),
        ("mpeg2video", "mov,mp4,m4a,3gp,3g2,mj2"),
        ("mjpeg", "avi"),
        ("vp9", "ogg"),
        ("", "mov,mp4,m4a,3gp,3g2,mj2"),
    ],
)
def test_unknown_or_unapproved_codecs_fail_before_any_decoder(
    monkeypatch,
    codec_name,
    container,
):
    monkeypatch.setattr(
        PyNVVideoBackend,
        "_sniff_codec_and_container",
        staticmethod(lambda _data: (codec_name, container, 0)),
    )
    monkeypatch.setattr(
        PyNVVideoBackend,
        "_nvdec_decode",
        classmethod(
            lambda cls, *args, **kwargs: pytest.fail(
                "unapproved codec reached NVDEC"
            )
        ),
    )
    monkeypatch.setattr(
        pynvvc_backend.VIDEO_LOADER_REGISTRY,
        "load",
        lambda _name: pytest.fail("unapproved codec reached OpenCV"),
    )

    with pytest.raises(ValueError, match="Unsupported"):
        PyNVVideoBackend.load_bytes(b"unsupported")


def test_disable_hw_decoding_rejects_h264_without_cpu_fallback(monkeypatch):
    monkeypatch.setenv("COSMOS3_DISABLE_HW_DECODING", "1")
    monkeypatch.setattr(
        PyNVVideoBackend,
        "_sniff_codec_and_container",
        staticmethod(
            lambda _data: ("h264", "mov,mp4,m4a,3gp,3g2,mj2", 1)
        ),
    )
    monkeypatch.setattr(
        PyNVVideoBackend,
        "_nvdec_decode",
        classmethod(
            lambda cls, *args, **kwargs: pytest.fail(
                "disabled hardware route reached NVDEC"
            )
        ),
    )
    monkeypatch.setattr(
        pynvvc_backend.VIDEO_LOADER_REGISTRY,
        "load",
        lambda _name: pytest.fail("hardware codec fell back to OpenCV"),
    )

    with pytest.raises(ValueError, match="no software fallback"):
        PyNVVideoBackend.load_bytes(b"h264")


def test_disable_hw_decoding_rejects_generator_fallback(
    monkeypatch,
    tmp_path,
):
    source = tmp_path / "h264.mp4"
    source.write_bytes(b"descriptor-only-h264")
    monkeypatch.setenv("COSMOS3_DISABLE_HW_DECODING", "1")
    monkeypatch.setattr(
        PyNVVideoBackend,
        "_sniff_codec_and_container",
        staticmethod(
            lambda _data: ("h264", "mov,mp4,m4a,3gp,3g2,mj2", 1)
        ),
    )
    monkeypatch.setattr(
        PyNVVideoBackend,
        "_nvdec_decode",
        classmethod(
            lambda cls, *args, **kwargs: pytest.fail(
                "generator fallback bypassed the hardware-disable switch"
            )
        ),
    )

    with pytest.raises(ValueError, match="no software fallback"):
        PyNVVideoBackend.decode_generator_video(str(source))

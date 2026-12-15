# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Media handling shared by the API and runtime processes.

Inputs are decoded from base64, data URLs or HTTP(S), validated, and staged as
files; videos are probed and decoded with PyAV. Outputs are encoded with FFmpeg.
"""

import base64
import binascii
import ctypes
import functools
import logging
import os
import tempfile
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlparse

import numpy as np
import requests

from .schemas.shapes import MAX_VIDEO_INPUT_BYTES  # noqa: F401  (re-exported)

logger = logging.getLogger(__name__)

# imageio-ffmpeg starts FFmpeg with preexec_fn=os.setpgrp. That runs Python in a forked
# child of this multithreaded process, which can deadlock before exec and hang the request.
# This switch drops the preexec_fn, so subprocess uses vfork.
os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")

MAX_TRANSFER_INPUT_BYTES = 225_000_000
MAX_TRANSFER_ASPECT_RATIO_RELATIVE_ERROR = 0.05
_URL_CHUNK_BYTES = 1024 * 1024

# Keep validation aligned with the Reasoner's video backend and the minimal
# FFmpeg build: H.264/H.265 and MPEG-4 Part 2 may use NVDEC after an identified
# PyAV decode failure; VP8/VP9/AV1 stay on the software path. No other codec is
# sent to either decoder.
_HW_VIDEO_CODECS = frozenset({"h264", "hevc", "mpeg4"})
_SW_VIDEO_CODECS = frozenset({"vp8", "vp9", "av1"})
_VIDEO_CODEC_ALIASES = {"avc": "h264", "avc1": "h264", "h265": "hevc", "hvc1": "hevc"}


class MediaValidationError(ValueError):
    """A caller-correctable malformed-media error."""


class MediaDecoderUnavailableError(RuntimeError):
    """The deployment lacks the decoder for a supported codec."""


_NVDEC_LIBRARY = "libnvcuvid.so.1"


@functools.cache
def nvdec_load_error() -> str | None:
    """Return why the NVDEC user-mode library cannot load, or None."""
    try:
        ctypes.CDLL(_NVDEC_LIBRARY)
    except OSError as exc:
        return str(exc)
    return None


def _nvdec_fallback_error(codec_name: str, pyav_exc: Exception, nvdec_exc: Exception) -> Exception:
    # Only a decoder that failed to load libnvcuvid is a deployment fault;
    # routing and malformed-input rejections stay caller-correctable.
    reason = nvdec_load_error()
    if reason is not None and _NVDEC_LIBRARY in str(nvdec_exc):
        return MediaDecoderUnavailableError(
            f"Cannot decode {codec_name!r} video: it requires NVDEC, but "
            f"{_NVDEC_LIBRARY} is not available in the container ({reason}). "
            "Run the container with the NVIDIA container runtime, "
            "NVIDIA_DRIVER_CAPABILITIES including 'video', and a host driver "
            "that provides libnvcuvid, or supply VP8/VP9/AV1 video instead."
        )
    return MediaValidationError(
        "Provided data does not contain a valid video "
        f"(could not decode identified {codec_name!r} input): "
        f"{pyav_exc}; NVDEC fallback failed: {nvdec_exc}"
    )


@dataclass(frozen=True)
class VideoInfo:
    frame_count: int
    width: int
    height: int


class DecodedMediaInput(NamedTuple):
    path: str
    image_size: tuple[int, int] | None = None


# Pseudo media type for inputs that may be either an image or a video.
IMAGE_OR_VIDEO = "image or video"


def _expected_mime_type(media_type: str) -> str:
    # LiDAR controls carry numeric safetensors bytes, not image/video media.
    if media_type == IMAGE_OR_VIDEO:
        return "image/* or video/*"
    return "application/octet-stream" if media_type == "lidar" else f"{media_type}/*"


def _is_media_mime_type(mime_type: str, *, media_type: str) -> bool:
    if media_type == "lidar":
        return mime_type == _expected_mime_type(media_type)
    if media_type == IMAGE_OR_VIDEO:
        return mime_type.startswith(("image/", "video/"))
    return mime_type.startswith(f"{media_type}/")


def _decode_base64_media(data: str, *, media_type: str) -> bytes:
    payload = data
    if data.startswith("data:"):
        header, separator, payload = data.partition(",")
        if not separator or ";base64" not in header.lower():
            raise ValueError(f"Invalid {media_type} data URL; expected a base64 data URL.")
        mime_type = header[5:].split(";", 1)[0].strip().lower()
        if not _is_media_mime_type(mime_type, media_type=media_type):
            raise ValueError(f"Invalid {media_type} data URL MIME type {mime_type!r}.")
    if not payload:
        raise ValueError(f"Invalid base64 data provided for {media_type}.")
    # JSON payloads sometimes contain line-wrapped base64. Ignore ASCII
    # whitespace, but validate every remaining character and all padding.
    try:
        return base64.b64decode("".join(payload.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 encoding for {media_type}: {exc}") from exc


def _download_media(url: str, *, media_type: str, max_bytes: int | None) -> bytes:
    try:
        with requests.get(url, timeout=30, stream=True) as response:
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "")
            normalized_content_type = content_type.split(";", 1)[0].strip().lower()
            # GitHub raw/download endpoints commonly serve MP4 files as
            # application/octet-stream. Accept that only when the requested or
            # redirected URL clearly names an MP4; PyAV still fully probes it.
            names_mp4 = any(
                urlparse(candidate).path.lower().endswith(".mp4")
                for candidate in (url, str(getattr(response, "url", "") or ""))
                if candidate
            ) or ".mp4" in response.headers.get("Content-Disposition", "").lower()
            generic_mp4 = (
                media_type in ("video", IMAGE_OR_VIDEO)
                and normalized_content_type == "application/octet-stream"
                and names_mp4
            )
            if not (_is_media_mime_type(normalized_content_type, media_type=media_type) or generic_mp4):
                raise ValueError(
                    f"URL does not contain a valid {media_type} "
                    f"(expected {_expected_mime_type(media_type)}, got {content_type!r})"
                )
            content_length = response.headers.get("Content-Length")
            if max_bytes is not None and content_length and content_length.isdigit():
                if int(content_length) > max_bytes:
                    raise ValueError(
                        f"{media_type.capitalize()} input exceeds the {max_bytes} byte decoded-size limit."
                    )
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=_URL_CHUNK_BYTES):
                total += len(chunk)
                if max_bytes is not None and total > max_bytes:
                    raise ValueError(
                        f"{media_type.capitalize()} input exceeds the {max_bytes} byte decoded-size limit."
                    )
                chunks.append(chunk)
            return b"".join(chunks)
    except requests.RequestException as exc:
        raise ValueError(f"Failed to fetch {media_type} from URL: {exc}") from exc


def read_media_bytes(
    data: str,
    *,
    media_type: str,
    allow_url: bool,
    max_bytes: int | None = None,
) -> bytes:
    """Fetch (URL) or decode (base64/data URL) media bytes once, within ``max_bytes``."""
    if urlparse(data).scheme.lower() in {"http", "https"}:
        if not allow_url:
            raise ValueError(
                f"URL inputs are not allowed for {media_type}. Use base64-encoded data instead."
            )
        media_bytes = _download_media(data, media_type=media_type, max_bytes=max_bytes)
    else:
        media_bytes = _decode_base64_media(data, media_type=media_type)
    if max_bytes is not None and len(media_bytes) > max_bytes:
        raise ValueError(
            f"{media_type.capitalize()} input exceeds the {max_bytes} byte decoded-size limit."
        )
    return media_bytes


def stage_media_bytes(
    media_bytes: bytes,
    *,
    media_type: str,
    temp_dir: str,
    filename: str,
    max_bytes: int | None = None,
) -> DecodedMediaInput:
    """Validate already-read media bytes and write them under ``temp_dir``."""
    if max_bytes is not None and len(media_bytes) > max_bytes:
        raise ValueError(
            f"{media_type.capitalize()} input exceeds the {max_bytes} byte decoded-size limit."
        )

    image_size = None
    if media_type == "image":
        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(BytesIO(media_bytes)) as image:
                image_size = image.size
                image.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(
                f"Provided data does not contain a valid image (could not decode as JPEG/PNG/WebP): {exc}"
            ) from exc

    path = Path(temp_dir) / filename
    path.write_bytes(media_bytes)
    return DecodedMediaInput(path=str(path), image_size=image_size)


def decode_media_input(
    data: str,
    *,
    media_type: str,
    temp_dir: str,
    filename: str,
    allow_url: bool,
    max_bytes: int | None = None,
) -> DecodedMediaInput:
    """Decode base64/data-URL/HTTP(S) media, validate it, and write it under ``temp_dir``."""
    media_bytes = read_media_bytes(
        data, media_type=media_type, allow_url=allow_url, max_bytes=max_bytes
    )
    return stage_media_bytes(
        media_bytes,
        media_type=media_type,
        temp_dir=temp_dir,
        filename=filename,
        max_bytes=max_bytes,
    )


def _video_stream(container: Any, *, source: str) -> Any:
    # Match libavformat and PyNvVideoCodec's av_find_best_stream selection, so
    # the codec classified here is the stream NVDEC would decode.
    stream = container.streams.best("video")
    if stream is None:
        raise MediaValidationError(f"Provided data does not contain a valid video stream: {source}.")
    return stream


def _canonical_video_codec(stream: Any, *, source: str) -> str:
    """Return a canonical codec name without opening a software decoder.

    The FFmpeg build omits H.264/H.265 software decoders, so the patched PyAV
    wheel exposes ``Stream.codec_name`` from the container's codec descriptor.
    Stock development builds fall back to the codec object's names.
    """
    unidentified = MediaValidationError(
        f"Could not identify the video codec for {source}; the input cannot be routed safely."
    )
    try:
        codec_name = (getattr(stream, "codec_name", "") or "").lower()
        if not codec_name:
            codec = stream.codec_context.codec
            codec_name = (getattr(codec, "canonical_name", "") or getattr(codec, "name", "") or "").lower()
    except Exception as exc:
        raise unidentified from exc
    codec_name = _VIDEO_CODEC_ALIASES.get(codec_name, codec_name)
    if not codec_name:
        raise unidentified
    if codec_name not in _HW_VIDEO_CODECS | _SW_VIDEO_CODECS:
        raise MediaValidationError(
            f"Unsupported video codec {codec_name!r}; supported codecs are "
            "h264/hevc/mpeg4 (NVDEC fallback) and vp8/vp9/av1 (software)."
        )
    return codec_name


def _decode_with_nvdec(
    path: str, *, max_frames: int = -1, keep: str = "first", validate_only: bool = False
) -> tuple[Any, dict[str, Any]]:
    """Decode with the NVDEC backend that the image installs into vLLM."""
    from vllm.multimodal.pynvvc_backend import PyNVVideoBackend

    return PyNVVideoBackend.decode_generator_video(
        path, max_frames=max_frames, keep=keep, validate_only=validate_only
    )


def _read_video(path: str, software: Callable[[Any, Any], Any], nvdec: Callable[[], Any]) -> Any:
    """Decode with PyAV; only an identified hardware-routed codec may fall back to NVDEC.

    Arbitrary PyAV failures must not widen the NVDEC input surface, so VP8/VP9/AV1
    errors and unknown codecs stay caller-visible.
    """
    try:
        import av

        with av.open(path, mode="r") as container:
            stream = _video_stream(container, source=path)
            codec_name = _canonical_video_codec(stream, source=path)
            try:
                return software(container, stream)
            except MediaValidationError:
                raise
            except Exception as pyav_exc:
                if codec_name not in _HW_VIDEO_CODECS:
                    raise MediaValidationError(
                        "Provided data does not contain a valid video "
                        f"(software decode of {codec_name!r} failed): {pyav_exc}"
                    ) from pyav_exc
                try:
                    return nvdec()
                except Exception as nvdec_exc:
                    raise _nvdec_fallback_error(codec_name, pyav_exc, nvdec_exc) from nvdec_exc
    except (MediaValidationError, MediaDecoderUnavailableError):
        raise
    except Exception as exc:
        raise MediaValidationError(
            f"Provided data does not contain a valid video (could not identify or inspect the input): {exc}"
        ) from exc


def probe_video(path: str) -> VideoInfo:
    """Fully decode a video to reject corrupt, audio-only, or empty inputs."""

    def software(container, stream) -> VideoInfo:
        frame_count = width = height = 0
        for frame in container.decode(stream):
            frame_count += 1
            if frame_count == 1:
                width, height = int(frame.width), int(frame.height)
        if frame_count == 0:
            raise MediaValidationError("Provided data does not contain any decodable video frames.")
        return VideoInfo(frame_count=frame_count, width=width, height=height)

    def nvdec() -> VideoInfo:
        _, metadata = _decode_with_nvdec(path, validate_only=True)
        return VideoInfo(
            frame_count=int(metadata["total_num_frames"]),
            width=int(metadata["width"]),
            height=int(metadata["height"]),
        )

    return _read_video(path, software, nvdec)


def decode_video_frames(path: str, *, max_frames: int, keep: str) -> list[Any]:
    """Decode at most ``max_frames`` RGB PIL frames from the first or last end of a video."""
    if max_frames <= 0:
        raise MediaValidationError("max_frames must be positive.")
    if keep not in {"first", "last"}:
        raise MediaValidationError("keep must be either 'first' or 'last'.")

    def software(container, stream) -> list[Any]:
        frames: deque[Any] = deque(maxlen=None if keep == "first" else max_frames)
        for frame in container.decode(stream):
            frames.append(frame.to_image().convert("RGB"))
            if keep == "first" and len(frames) == max_frames:
                break
        return list(frames)

    def nvdec() -> list[Any]:
        from PIL import Image

        frames, _ = _decode_with_nvdec(path, max_frames=max_frames, keep=keep)
        return [Image.fromarray(frame).convert("RGB") for frame in frames]

    return _read_video(path, software, nvdec)


def require_conditioning_frames(
    video_info: VideoInfo,
    condition_frame_indexes_vision: list[int],
    *,
    temporal_compression_factor: int,
) -> int:
    """Validate V2V source length and return the required pixel-frame count."""
    required = max(condition_frame_indexes_vision) * temporal_compression_factor + 1
    if video_info.frame_count < required:
        raise ValueError(
            "Conditioning video has insufficient frames: "
            f"requires at least {required} for "
            f"condition_frame_indexes_vision={condition_frame_indexes_vision}, "
            f"got {video_info.frame_count}."
        )
    return required


def require_transfer_video(
    video_info: VideoInfo,
    *,
    num_output_frames: int,
    target_width: int,
    target_height: int,
    label: str,
    allow_last_frame_padding: bool = False,
) -> None:
    """Validate the frame budget and aspect ratio of a transfer video."""
    required_frames = num_output_frames - int(allow_last_frame_padding)
    if video_info.frame_count < required_frames:
        raise ValueError(
            f"{label} has insufficient frames: requires at least "
            f"{required_frames}, got {video_info.frame_count}."
        )
    ratio_difference = abs(video_info.width * target_height - target_width * video_info.height)
    if ratio_difference / (video_info.height * target_width) > MAX_TRANSFER_ASPECT_RATIO_RELATIVE_ERROR:
        raise ValueError(
            f"{label} aspect ratio {video_info.width}:{video_info.height} does "
            f"not match requested output {target_width}:{target_height} within 5%."
        )


def write_media_file(data: bytes) -> str:
    """Stage encoded media for the API process, which reads and deletes it."""
    fd, path = tempfile.mkstemp(prefix="cosmos3-out-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
    except Exception:
        os.unlink(path)
        raise
    return path


def encode_video_frames(
    frames: Iterable[np.ndarray],
    *,
    width: int,
    height: int,
    fps: float,
    crf: int,
    timeout: float,
    max_encoded_bytes: int,
) -> bytes:
    """Encode RGB frames as VP9 in MP4 and return the file bytes.

    ``max_encoded_bytes`` bounds the output size and selects the staging directory;
    the raw frame size is a true bound for a lossy codec.
    """
    from imageio_ffmpeg import write_frames

    with tempfile.NamedTemporaryFile(dir=scratch_dir(max_encoded_bytes)) as output:
        writer = write_frames(
            output.name,
            (width, height),
            fps=fps,
            codec="libvpx-vp9",
            quality=None,
            bitrate=0,
            output_params=["-f", "mp4", "-crf", str(crf), "-deadline", "realtime", "-cpu-used", "4", "-row-mt", "1"],
            ffmpeg_timeout=timeout,
        )
        writer.send(None)
        for frame in frames:
            writer.send(frame)
        writer.close()
        return Path(output.name).read_bytes()


SHM_DIR = "/dev/shm"
SCRATCH_DIR_ENV = "COSMOS3_SCRATCH_DIR"
_warned_scratch_fallback = False


def scratch_dir(min_free_bytes: int) -> str:
    """A temp dir for short-lived media files with room for ``min_free_bytes``, preferring RAM.

    ``/dev/shm`` is fastest but small by default (Docker gives 64 MB without
    ``--shm-size``) or unavailable, and a single input may be 75 MB. The files are
    opened by path only, so the ordinary temp dir is a correct, slower fallback.
    ``COSMOS3_SCRATCH_DIR`` forces a directory. The check is a pre-flight guess:
    concurrent requests can still consume the measured headroom.
    """
    global _warned_scratch_fallback

    if override := os.environ.get(SCRATCH_DIR_ENV):
        return override
    fallback = tempfile.gettempdir()
    try:
        stat = os.statvfs(SHM_DIR)
        available = stat.f_bavail * stat.f_frsize
    except OSError as exc:
        reason = f"unusable ({exc})"
    else:
        if available >= min_free_bytes:
            return SHM_DIR
        reason = f"has {available / 1e6:.1f} MB free, need {min_free_bytes / 1e6:.1f} MB"
    # One line per process is a diagnostic; one per request is noise.
    if not _warned_scratch_fallback:
        _warned_scratch_fallback = True
        logger.info(
            "%s %s; staging media in %s. Use a larger --shm-size or set %s to keep it in RAM.",
            SHM_DIR, reason, fallback, SCRATCH_DIR_ENV,
        )
    return fallback

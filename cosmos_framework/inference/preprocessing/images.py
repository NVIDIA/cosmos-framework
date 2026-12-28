# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Original image resize, crop, quantization and normalization for I2V, and the original conditioning
video/audio loaders and media readers of ``packages/cosmos3/cosmos3/vision.py`` (M-10.6), with
:func:`read_video_frames`, the TorchCodec decode in place of the ``torchvision.io.read_video`` those readers call."""

import math
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from cosmos_framework.runtime.device import host_threads_per_local_rank, torch_host_threads
from cosmos_framework.runtime.io.torchcodec_dependencies import load_torchcodec
from cosmos_framework.runtime.logging import log


def _video_decoder_class() -> Any:
    return load_torchcodec().decoders.VideoDecoder


def _first_video_stream_index(path: Path) -> int | None:
    """Return the container stream index of the first video stream (matching PyAV's ``streams.video[0]``)."""
    torchcodec = load_torchcodec()
    get_header = getattr(getattr(torchcodec, "decoders", None), "get_container_metadata", None)
    try:
        metadata_module = import_module("torchcodec._core._metadata")
    except ImportError:
        metadata_module = None
    if get_header is None:
        if metadata_module is None:
            raise RuntimeError("TorchCodec exposes no container metadata reader")
        get_header = metadata_module.get_container_metadata_from_header
    video_types: tuple[type[Any], ...] = ()
    if metadata_module is not None:
        video_types = tuple(
            cls
            for name in ("VideoStreamMetadata", "VideoStreamHeaderMetadata")
            if (cls := getattr(metadata_module, name, None)) is not None
        )
    container = get_header(path)
    for stream in container.streams:
        if getattr(stream, "media_type", None) == "video" or (video_types and isinstance(stream, video_types)):
            return int(stream.stream_index)
    return None


def _open_video_decoder(path: Path, **kwargs: Any) -> Any:
    return _video_decoder_class()(path, **kwargs)


def _open_audio_decoder(path: Path) -> Any:
    return load_torchcodec().decoders.AudioDecoder(path)


def _resize_and_center_crop(frames: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Aspect-ratio-preserving resize followed by center crop."""
    orig_h, orig_w = frames.shape[2], frames.shape[3]
    scaling_ratio = max(target_w / orig_w, target_h / orig_h)
    resize_h = int(math.ceil(scaling_ratio * orig_h))
    resize_w = int(math.ceil(scaling_ratio * orig_w))
    frames = TF.resize(frames, [resize_h, resize_w])  # [...,resize_h,resize_w]
    frames = TF.center_crop(frames, [target_h, target_w])  # [...,target_h,target_w]
    return frames


def load_conditioning_image_pixels(image_path: Path, target_h: int, target_w: int) -> torch.Tensor:
    """Load an image as resized/cropped uint8 pixels in ``[3, H, W]``."""
    with image_path.open("rb") as f:
        img = Image.open(f).convert("RGB")
    img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().unsqueeze(0)  # [1,3,H,W]
    img_tensor = _resize_and_center_crop(img_tensor, target_h, target_w)  # [1,3,target_h,target_w]
    return img_tensor.squeeze(0).round().clamp(0, 255).to(torch.uint8)  # [3,target_h,target_w]


def load_prompt_upsampling_image(image_path: Path, target_h: int, target_w: int) -> Image.Image:
    """Load an image as resized/cropped RGB PIL pixels for VLM prompt upsampling."""
    img_tensor = load_conditioning_image_pixels(image_path, target_h, target_w)  # [3,target_h,target_w]
    img_array = img_tensor.permute(1, 2, 0).contiguous().cpu().numpy()  # [target_h,target_w,3]
    return Image.fromarray(img_array, mode="RGB")


def load_conditioning_image(image_path: Path, target_h: int, target_w: int) -> torch.Tensor:
    """Load an image as conditioning frames from local or remote path; returns (3, 1, H, W) in [-1, 1]."""
    img_tensor = load_conditioning_image_pixels(image_path, target_h, target_w).float()  # [3,target_h,target_w]
    img_tensor = img_tensor / 127.5 - 1.0  # [3,target_h,target_w]
    return img_tensor.unsqueeze(1)  # [3,1,target_h,target_w]


class ConditioningMedia(NamedTuple):
    """Processed conditioning frames plus their synchronized soundtrack and metadata."""

    frames: torch.Tensor  # [3,T,H,W] conditioning frames in [-1, 1]
    audio: torch.Tensor  # [C,N] soundtrack over the frames' playback window; numel() == 0 without an audio stream
    info: dict[str, Any]  # media metadata (video_fps, audio_fps, ...)


def _decode_conditioning_video(
    video_path: Path,
    target_h: int,
    target_w: int,
    max_frames: int,
    *,
    keep: Literal["first", "last"] = "first",
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Range-decode and preprocess conditioning frames with TorchCodec.

    Returns the frames, their presentation timestamps in seconds, and the video FPS.
    """
    num_threads = host_threads_per_local_rank()
    decoder = _open_video_decoder(video_path, device="cpu", dimension_order="NHWC", num_ffmpeg_threads=num_threads)
    frame_count = len(decoder)
    start = max(0, frame_count - max_frames) if keep == "last" else 0
    stop = frame_count if keep == "last" else min(max_frames, frame_count)
    frame_batch = decoder.get_frames_in_range(start, stop)
    with torch_host_threads(num_threads):
        frames_tchw = frame_batch.data.permute(0, 3, 1, 2).float()  # [T,3,H,W]
        frames_resized = _resize_and_center_crop(frames_tchw, target_h, target_w)  # [T,3,target_h,target_w]
        frames_normalized = frames_resized / 127.5 - 1.0  # [T,3,target_h,target_w]
    frames = frames_normalized.permute(1, 0, 2, 3)  # [3,T,target_h,target_w]
    return frames, frame_batch.pts_seconds, decoder.metadata.average_fps  # [3,T,target_h,target_w], [T]


def _align_audio_to_window(
    audio: torch.Tensor,
    audio_pts_seconds: float,
    start_seconds: float,
    stop_seconds: float,
    sample_rate: int,
) -> torch.Tensor:
    """Place decoded samples on the video timeline; a late audio start or early end becomes silence.

    Same arithmetic as the training augmentor (``VideoParsingWithFullFrames._extract_audio_chunk``).
    """
    target_num_samples = round((stop_seconds - start_seconds) * sample_rate)
    offset = round((audio_pts_seconds - start_seconds) * sample_rate)
    source_start = max(-offset, 0)
    destination_start = max(offset, 0)
    copy_num_samples = min(audio.shape[-1] - source_start, target_num_samples - destination_start)
    aligned = audio.new_zeros((audio.shape[0], target_num_samples))  # [C,N]
    if copy_num_samples > 0:
        aligned[:, destination_start : destination_start + copy_num_samples] = audio[
            :, source_start : source_start + copy_num_samples
        ]  # [C,N_overlap]
    return aligned  # [C,N]


def load_conditioning_media(
    video_path: Path,
    target_h: int,
    target_w: int,
    max_frames: int,
    *,
    keep: Literal["first", "last"] = "first",
) -> ConditioningMedia:
    """Load conditioning frames and the soundtrack of exactly their playback window.

    Audio is range-decoded over ``[first_frame_pts, last_frame_pts + 1/fps)`` and aligned on
    the media timeline, matching the training augmentor, so the result is the synchronized
    audio prefix for either ``keep`` mode.
    """
    frames, pts_seconds, video_fps = _decode_conditioning_video(video_path, target_h, target_w, max_frames, keep=keep)
    start_seconds = float(pts_seconds[0])
    stop_seconds = float(pts_seconds[-1]) + 1.0 / video_fps
    try:
        audio_decoder = _open_audio_decoder(video_path)
    except ValueError as error:
        # TorchCodec (0.10.0 and 0.14.0, the two pins in this repo) raises ValueError from
        # AudioDecoder() only when the container has no decodable audio stream; open and
        # decode failures are RuntimeError and propagate. The message ends with TorchCodec's
        # "please report an issue" boilerplate, so only its first line is logged.
        reason = str(error).partition("\n")[0].strip()
        log.warning(
            f"No audio stream in {video_path}; returning empty conditioning audio ({reason})",
            rank0_only=False,
        )
        audio = torch.empty(0)
        audio_fps = None
    else:
        try:
            audio_samples = audio_decoder.get_samples_played_in_range(start_seconds, stop_seconds)
        except RuntimeError as error:
            # TorchCodec raises instead of returning zero samples when the window does not
            # overlap the audio stream at all (e.g. a soundtrack shorter than the video with
            # keep="last"). The training augmentor zero-fills that window, so do the same.
            if "No audio frames were decoded" not in str(error):
                raise
            audio_fps = audio_decoder.metadata.sample_rate
            decoded = torch.zeros(audio_decoder.metadata.num_channels, 0)  # [C,0]
            decoded_pts_seconds = start_seconds
        else:
            audio_fps = audio_samples.sample_rate
            decoded = audio_samples.data  # [C,N_decoded]
            decoded_pts_seconds = audio_samples.pts_seconds
        audio = _align_audio_to_window(decoded, decoded_pts_seconds, start_seconds, stop_seconds, audio_fps)  # [C,N]
    info = {"video_fps": video_fps, "audio_fps": audio_fps}
    return ConditioningMedia(frames, audio, info)


def load_conditioning_video(
    video_path: Path,
    target_h: int,
    target_w: int,
    max_frames: int,
    *,
    keep: Literal["first", "last"] = "first",
) -> torch.Tensor:
    """Load video frames for conditioning; returns (3, T, H, W) in [-1, 1].

    This path uses TorchCodec because concurrent multi-rank
    ``torchvision.io.read_video`` calls could fail inside FFmpeg/PyAV with
    ``BlockingIOError: [Errno 11] Resource temporarily unavailable``.
    ``keep`` selects which ``max_frames`` to take when the input is longer.
    TorchCodec range decoding avoids decoding the entire video. FFmpeg and the
    CPU resize each use this rank's share of the host CPUs
    (``host_threads_per_local_rank``), so concurrent ranks do not contend.
    """
    frames, _, _ = _decode_conditioning_video(video_path, target_h, target_w, max_frames, keep=keep)
    return frames


_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def read_video_frames(path: str) -> tuple[torch.Tensor, dict[str, float]]:
    """Decode every frame of a video's first video stream into a uint8 ``[T,H,W,3]`` RGB tensor with TorchCodec.

    Stands in for ``torchvision.io.read_video(path, pts_unit="sec")`` over the whole clip, which the original readers
    call and torchvision 0.26 removed. It selects the container's first video stream (matching :func:`probe_media_hw`
    even when another track is marked default or audio precedes video), keeps frames in their stored orientation, and
    returns no frames for a file TorchCodec cannot open or a container with no video stream, as in the original.
    TorchCodec's RGB conversion differs from ``read_video``'s PyAV decode by a few levels, and an error while decoding
    raises instead of keeping the frames decoded so far. ``info`` holds ``video_fps``, the stream's average rate over
    its frames, when TorchCodec reports one.
    """
    # Resolve TorchCodec outside the open-error guard so a broken libtorchcodec load still raises RuntimeError.
    video_decoder = _video_decoder_class()
    media_path = Path(path)
    try:
        stream_index = _first_video_stream_index(media_path)
        if stream_index is None:
            return torch.empty((0, 1, 1, 3), dtype=torch.uint8), {}
        decoder = video_decoder(
            media_path,
            stream_index=stream_index,
            device="cpu",
            dimension_order="NHWC",
            num_ffmpeg_threads=host_threads_per_local_rank(),
        )
    except RuntimeError:
        return torch.empty((0, 1, 1, 3), dtype=torch.uint8), {}
    except ValueError as error:
        if "video stream" not in str(error).lower():
            raise
        return torch.empty((0, 1, 1, 3), dtype=torch.uint8), {}
    frames = decoder.get_frames_in_range(0, len(decoder)).data  # [T,H,W,3]
    # TorchCodec 0.11+ applies display rotation and exposes ``metadata.rotation``; TorchCodec 0.10 omits the field and
    # returns stored orientation directly, matching probe_media_hw and the direct Transfer reader.
    rotation = getattr(decoder.metadata, "rotation", None)
    if rotation:
        frames = torch.rot90(frames, -round(rotation / 90), dims=(1, 2)).contiguous()  # [T,H,W,3]
    average_fps = decoder.metadata.average_fps
    info = {} if average_fps is None else {"video_fps": float(average_fps)}
    return frames, info


def read_media_frames(path: Path, max_frames: int) -> tuple[torch.Tensor, float]:
    """Read an image or video into a uint8 tensor of shape (C, T, H, W)."""
    ext = path.suffix.lower()
    if ext in _IMAGE_EXTENSIONS:
        with path.open("rb") as f:
            image = Image.open(f).convert("RGB")
        frames = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(1)
        return frames, 1.0
    if ext not in _VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported media extension: {ext}")
    frames, info = read_video_frames(str(path))
    frames = frames[:max_frames].permute(0, 3, 1, 2).permute(1, 0, 2, 3)
    fps = float(info.get("video_fps", 24.0))
    return frames, fps


def probe_media_hw(path: Path) -> tuple[int, int]:
    """Return ``(height, width)`` of a media file, decoding as little as possible.

    Images read the header only; videos decode up to the first presentable frame
    (``pts >= 0``, the same filter ``torchvision.io.read_video`` applied) and return
    its RGB shape, which is exactly the shape every frame of
    :func:`read_media_frames` has, without decoding the whole clip.
    """
    ext = path.suffix.lower()
    if ext in _IMAGE_EXTENSIONS:
        with path.open("rb") as f:
            width, height = Image.open(f).size
        return height, width
    if ext not in _VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported media extension: {ext}")
    # PyAV bundles FFmpeg. Import it only to read a video, so that a deployment without PyAV can import this module.
    import av

    with av.open(str(path), metadata_errors="ignore") as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {path}")
        for frame in container.decode(video=0):
            if frame.pts is not None and frame.pts >= 0:
                height, width, _ = frame.to_rgb().to_ndarray().shape  # [H,W,3]
                return height, width
    raise ValueError(f"Decoded zero video frames from {path}")

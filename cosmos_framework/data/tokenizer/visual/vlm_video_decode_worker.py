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

"""Hard-bounded video decoding service for tokenizer Lance VQA workers.

Torchcodec can block while constructing a decoder, before its existing
thread-level timeout begins. The service process preloads decoder code once,
then forks one disposable child for each request. A timed-out child is killed,
so a malformed video cannot strand the DataLoader worker or leak a native
decoder thread into later samples.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import random
import stat
import sys
import time
from collections.abc import Callable
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

# Direct path execution otherwise places this directory first on ``sys.path``,
# where tokenizer's legacy ``webdataset.py`` can shadow the external package
# imported by transitive dependencies. The service needs the repository root,
# never the dataset directory itself, as its import base.
_SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path = [entry for entry in sys.path if Path(entry or ".").resolve() != _SCRIPT_DIRECTORY]
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

_VIDEO_DECODE_TIMEOUT_SECONDS = 60.0
_VIDEO_DECODE_CHILD_SHUTDOWN_SECONDS = 2.0
_VIDEO_DECODE_FRAME_CHUNK_SIZE = 64
_VIDEO_DECODE_MAX_SOURCE_CHUNK_BYTES = 512 * 1024**2
_VIDEO_DECODE_FFMPEG_THREADS = 2
_VIDEO_EXTENSIONS = {".avi", ".mov", ".mp4", ".webm"}
_TORCHCODEC_DETERMINISTIC_CONTENT_ERRORS: frozenset[str] = frozenset(
    {
        "Requested next frame while there are no more frames left to decode.",
    }
)
_PROCESSOR_FIELDS = {
    "merge_size",
    "min_height_width",
    "name",
    "patch_size",
    "temporal_patch_size",
    "use_smart_resize",
}


def _require_positive_int(value: Any, *, field_name: str) -> int:
    """Return one required positive request integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Video decode request {field_name} must be a positive integer, got {value!r}.")
    return value


def _validate_request(request: dict[str, Any]) -> None:
    """Fail closed on malformed decode requests before forking."""
    expected_fields = {
        "frame_count_random_range",
        "max_video_token_length",
        "max_result_bytes",
        "media_ref",
        "min_fps_thres",
        "operation",
        "payload",
        "processor",
        "python_random_state",
        "random_augmentation",
        "target_fps",
    }
    if set(request) != expected_fields:
        raise ValueError(
            "Video decode request fields do not match the contract: "
            f"missing={sorted(expected_fields - set(request))}, "
            f"unexpected={sorted(set(request) - expected_fields)}."
        )
    if request["operation"] != "decode":
        raise ValueError(f"Unsupported video decode operation {request['operation']!r}.")
    if not isinstance(request["media_ref"], str) or not request["media_ref"]:
        raise ValueError("Video decode request media_ref must be a non-empty string.")
    if not isinstance(request["payload"], bytes) or not request["payload"]:
        raise ValueError("Video decode request payload must be non-empty bytes.")
    processor = request["processor"]
    if not isinstance(processor, dict) or set(processor) != _PROCESSOR_FIELDS:
        raise ValueError("Video decode request processor fields do not match the contract.")
    if not isinstance(processor["name"], str) or not processor["name"]:
        raise ValueError("Video decode processor name must be a non-empty string.")
    for field_name in ("min_height_width", "patch_size", "temporal_patch_size", "merge_size"):
        _require_positive_int(processor[field_name], field_name=f"processor.{field_name}")
    if not isinstance(processor["use_smart_resize"], bool):
        raise ValueError("Video decode processor use_smart_resize must be a boolean.")
    _require_positive_int(request["min_fps_thres"], field_name="min_fps_thres")
    _require_positive_int(request["max_video_token_length"], field_name="max_video_token_length")
    max_result_bytes = _require_positive_int(request["max_result_bytes"], field_name="max_result_bytes")
    target_fps = request["target_fps"]
    if (
        isinstance(target_fps, bool)
        or not isinstance(target_fps, int | float)
        or not math.isfinite(target_fps)
        or target_fps <= 0
    ):
        raise ValueError(f"Video decode target_fps must be finite and positive, got {target_fps!r}.")
    if not isinstance(request["random_augmentation"], bool):
        raise ValueError("Video decode random_augmentation must be a boolean.")
    frame_count_random_range = request["frame_count_random_range"]
    if frame_count_random_range is not None:
        if (
            not isinstance(frame_count_random_range, list)
            or len(frame_count_random_range) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in frame_count_random_range
            )
            or frame_count_random_range[0] > frame_count_random_range[1]
        ):
            raise ValueError("Video decode frame_count_random_range must be two ordered positive integers.")
    try:
        probe_rng = random.Random()
        probe_rng.setstate(request["python_random_state"])
    except (TypeError, ValueError) as error:
        raise ValueError("Video decode python_random_state is invalid.") from error
    expected_max_result_bytes = _maximum_result_bytes(request)
    if max_result_bytes != expected_max_result_bytes:
        raise ValueError(
            "Video decode max_result_bytes differs from the exact protocol bound: "
            f"observed={max_result_bytes}, expected={expected_max_result_bytes}."
        )


def _maximum_result_bytes(request: dict[str, Any]) -> int:
    """Return the exact conservative byte bound for decoder RGB output."""
    processor = request["processor"]
    token_limit = int(request["max_video_token_length"])
    if request["random_augmentation"]:
        token_limit = math.ceil(token_limit * 1.25)
    patch_size = int(processor["patch_size"])
    temporal_patch_size = int(processor["temporal_patch_size"])
    merge_size = int(processor["merge_size"])
    min_height_width = int(processor["min_height_width"])
    merged_patch_size = patch_size * merge_size
    max_pixels = token_limit * merged_patch_size**2 * temporal_patch_size
    min_pixels_per_frame = 16 * merged_patch_size**2 * temporal_patch_size
    max_frames = max_pixels // min_height_width**2 // temporal_patch_size
    max_total_pixels = max(max_pixels, max_frames * min_pixels_per_frame)
    return max_total_pixels * 3


def _normalize_decoder_frames(video: Any) -> np.ndarray:
    """Convert the decoder's CTHW tensor to canonical RGB uint8 THWC."""
    import torch

    if not isinstance(video, torch.Tensor) or video.ndim != 4:
        raise TypeError(f"Video decoder must return one rank-4 tensor, got {type(video).__name__}.")
    if int(video.shape[0]) not in {1, 3, 4} or min(int(dimension) for dimension in video.shape) <= 0:
        raise ValueError(f"Video decoder returned invalid CTHW frame shape {tuple(video.shape)}.")
    frames = video.detach().cpu().permute(1, 2, 3, 0)  # [T,H,W,C]
    if frames.shape[-1] == 1:
        frames = frames.expand(-1, -1, -1, 3)  # [T,H,W,3]
    elif frames.shape[-1] == 4:
        frames = frames[..., :3]  # [T,H,W,3]
    if frames.dtype == torch.bool:
        frames = frames.to(torch.uint8) * 255
    elif frames.dtype.is_floating_point or frames.dtype.is_complex:
        if frames.dtype.is_complex:
            raise TypeError(f"Complex video decoder frames are unsupported, got dtype={frames.dtype}.")
        frames = frames.float()
        if float(frames.max()) <= 1.0:
            frames = frames * 255.0
        frames = frames.clamp(0, 255).to(torch.uint8)
    else:
        frames = frames.clamp(0, 255).to(torch.uint8)
    return np.asarray(frames.contiguous().numpy(), dtype=np.uint8)


def _write_frames(output_fd: int, frames: np.ndarray, *, max_result_bytes: int) -> dict[str, Any]:
    """Write canonical frames through the inherited anonymous result file."""
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3 or not frames.flags.c_contiguous:
        raise ValueError("Video decode worker can only publish contiguous RGB uint8 THWC frames.")
    frame_bytes = int(frames.nbytes)
    if frame_bytes <= 0 or frame_bytes > max_result_bytes:
        raise ValueError(
            f"Video decode output exceeds its protocol byte bound: observed={frame_bytes}, maximum={max_result_bytes}."
        )
    os.ftruncate(output_fd, frame_bytes)
    payload = memoryview(frames).cast("B")
    written = 0
    while written < frame_bytes:
        chunk_size = os.pwrite(output_fd, payload[written:], written)
        if chunk_size <= 0:
            raise OSError(f"Video decode result write stopped at {written}/{frame_bytes} bytes.")
        written += chunk_size
    return {
        "nbytes": frame_bytes,
        "shape": [int(dimension) for dimension in frames.shape],
    }


def _is_deterministic_torchcodec_content_error(error: RuntimeError) -> bool:
    """Return whether TorchCodec proved the immutable payload cannot satisfy its own metadata."""
    return str(error).strip() in _TORCHCODEC_DETERMINISTIC_CONTENT_ERRORS


def _decode_qwen_video_in_chunks(
    request: dict[str, Any],
    *,
    decoder_factory: Callable[..., Any] | None = None,
) -> tuple[np.ndarray, float, dict[str, int | float]] | None:
    """Decode the Qwen frame plan without materializing full-resolution frames together.

    TorchCodec returns selected frames at source resolution before Qwen's smart
    resize. A long 4K video can therefore allocate tens of GiB even when its
    final visual-token budget is small. Reusing one decoder and resizing small,
    ordered frame chunks preserves the same sampling and resize recipe while
    bounding peak decoded-frame memory.
    """
    import torch
    from qwen_vl_utils.vision_process import smart_resize
    from torchcodec.decoders import VideoDecoder
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as transforms_functional

    from cosmos_framework.data.generator.processors.video_frame_sampling import (
        smart_nframes_with_factor,
    )

    if Path(request["media_ref"]).suffix.lower() not in _VIDEO_EXTENSIONS:
        return None
    if decoder_factory is None:
        decoder_factory = VideoDecoder
    decode_started = time.monotonic()
    decoder_init_started = time.monotonic()
    decoder = decoder_factory(
        request["payload"],
        num_ffmpeg_threads=_VIDEO_DECODE_FFMPEG_THREADS,
    )
    decoder_init_seconds = time.monotonic() - decoder_init_started
    planning_started = time.monotonic()
    total_frames_raw = decoder.metadata.num_frames
    source_fps_raw = decoder.metadata.average_fps
    if total_frames_raw is None or source_fps_raw is None:
        raise ValueError(
            f"torchcodec missing metadata (num_frames={total_frames_raw}, average_fps={source_fps_raw}), skipping"
        )
    total_frames = int(total_frames_raw)
    source_fps = float(source_fps_raw)
    if total_frames < 1:
        raise ValueError(f"Video frame count must be positive, got {total_frames}.")
    if source_fps < 1:
        raise ValueError("Video fps lower than 1, skipping")
    if source_fps < int(request["min_fps_thres"]):
        raise ValueError(f"Video fps {source_fps} lower than {request['min_fps_thres']}, skipping")
    if source_fps > 60:
        raise ValueError(f"Video fps {source_fps} higher than 60, skipping")

    target_fps = float(request["target_fps"])
    max_video_token_length = int(request["max_video_token_length"])
    if request["random_augmentation"]:
        frame_count_random_range = request["frame_count_random_range"]
        if frame_count_random_range is not None:
            min_frames = min(int(frame_count_random_range[0]), total_frames)
            max_frames = min(int(frame_count_random_range[1]), total_frames)
            target_frames = random.uniform(min_frames, max_frames)
            target_fps = target_frames / total_frames * source_fps
        elif random.random() < 0.5:
            target_fps = random.uniform(0.5, 1.5) * target_fps
        max_video_token_length = int(random.uniform(0.75, 1.25) * max_video_token_length)

    processor = request["processor"]
    patch_size = int(processor["patch_size"])
    merge_size = int(processor["merge_size"])
    min_height_width = int(processor["min_height_width"])
    temporal_patch_size = int(processor["temporal_patch_size"])
    merged_patch_size = patch_size * merge_size
    min_pixels = 16 * merged_patch_size**2 * temporal_patch_size
    max_pixels = max_video_token_length * merged_patch_size**2 * temporal_patch_size
    max_frames = max_pixels // min_height_width**2 // temporal_patch_size
    sampled_frame_count = smart_nframes_with_factor(
        {"fps": target_fps, "max_frames": max_frames},
        total_frames=total_frames,
        video_fps=source_fps,
        frame_factor=temporal_patch_size,
    )
    sampled_indices_tensor = torch.linspace(0, total_frames - 1, sampled_frame_count).round().long()  # [T]
    sampled_indices = sampled_indices_tensor.tolist()
    if not sampled_indices:
        raise ValueError("Qwen video sampling produced no frame indices.")
    planning_seconds = time.monotonic() - planning_started

    resized_frames: np.ndarray | None = None
    resized_height: int | None = None
    resized_width: int | None = None
    source_height: int | None = None
    source_width: int | None = None
    source_chunk_size = 1
    chunk_start = 0
    chunk_count = 0
    frame_fetch_seconds = 0.0
    resize_copy_seconds = 0.0
    while chunk_start < sampled_frame_count:
        chunk_indices = sampled_indices[chunk_start : chunk_start + source_chunk_size]
        frame_fetch_started = time.monotonic()
        try:
            frame_batch = decoder.get_frames_at(indices=chunk_indices)
        except RuntimeError as error:
            if _is_deterministic_torchcodec_content_error(error):
                raise ValueError(
                    "TorchCodec exhausted the immutable payload before reaching its metadata-bound frame plan."
                ) from error
            raise
        frame_fetch_seconds += time.monotonic() - frame_fetch_started
        chunk_frames = frame_batch.data  # [Tc,C,H,W]
        if (
            not isinstance(chunk_frames, torch.Tensor)
            or chunk_frames.ndim != 4
            or int(chunk_frames.shape[0]) != len(chunk_indices)
            or int(chunk_frames.shape[1]) != 3
            or any(int(dimension) <= 0 for dimension in chunk_frames.shape)
        ):
            raise ValueError("TorchCodec returned malformed RGB TCHW frames.")
        if chunk_frames.dtype != torch.uint8:
            raise TypeError(f"TorchCodec returned {chunk_frames.dtype}, expected torch.uint8 frames.")
        resize_copy_started = time.monotonic()
        if resized_frames is None:
            source_height = int(chunk_frames.shape[2])
            source_width = int(chunk_frames.shape[3])
            source_frame_bytes = source_height * source_width * 3
            source_chunk_size = max(
                1,
                min(
                    _VIDEO_DECODE_FRAME_CHUNK_SIZE,
                    _VIDEO_DECODE_MAX_SOURCE_CHUNK_BYTES // source_frame_bytes,
                ),
            )
            if bool(processor["use_smart_resize"]):
                max_pixels_per_frame = max(max_pixels // sampled_frame_count, min_pixels)
                resized_height, resized_width = smart_resize(
                    source_height,
                    source_width,
                    factor=patch_size * merge_size,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels_per_frame,
                )
            else:
                resized_height, resized_width = source_height, source_width
            result_bytes = sampled_frame_count * resized_height * resized_width * 3
            if result_bytes > int(request["max_result_bytes"]):
                raise ValueError(
                    "Decoded video exceeds its protocol byte bound after resize planning: "
                    f"observed={result_bytes}, maximum={request['max_result_bytes']}."
                )
            resized_frames = np.empty(
                (sampled_frame_count, resized_height, resized_width, 3),
                dtype=np.uint8,
            )  # [T,H',W',3]
        if resized_height is None or resized_width is None or resized_frames is None:
            raise AssertionError("Video resize geometry was not initialized.")
        if (int(chunk_frames.shape[2]), int(chunk_frames.shape[3])) != (resized_height, resized_width):
            chunk_frames = transforms_functional.resize(
                chunk_frames,
                [resized_height, resized_width],
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )  # [Tc,3,H',W']
        chunk_frames_thwc = chunk_frames.permute(0, 2, 3, 1).contiguous()  # [Tc,H',W',3]
        chunk_end = chunk_start + len(chunk_indices)
        resized_frames[chunk_start:chunk_end] = chunk_frames_thwc.numpy()  # [Tc,H',W',3]
        resize_copy_seconds += time.monotonic() - resize_copy_started
        chunk_count += 1
        chunk_start = chunk_end

    if resized_frames is None or source_height is None or source_width is None:
        raise AssertionError("Video decoder produced no resized frame buffer.")
    sampled_fps = sampled_frame_count / total_frames * source_fps
    timing: dict[str, int | float] = {
        "chunk_count": chunk_count,
        "decoder_init_seconds": decoder_init_seconds,
        "frame_fetch_seconds": frame_fetch_seconds,
        "planning_seconds": planning_seconds,
        "resize_copy_seconds": resize_copy_seconds,
        "sampled_frame_count": sampled_frame_count,
        "source_chunk_size": source_chunk_size,
        "source_frame_count": total_frames,
        "source_height": source_height,
        "source_width": source_width,
        "total_seconds": time.monotonic() - decode_started,
    }
    return resized_frames, sampled_fps, timing


def _decode_request(connection: Connection, request: dict[str, Any], output_fd: int) -> None:
    """Decode one request in a disposable process and return result metadata."""
    try:
        os.ftruncate(output_fd, 0)
        random.setstate(request["python_random_state"])
        decoded = _decode_qwen_video_in_chunks(request)
        if decoded is None:
            connection.send({"ok": True, "decoded": None, "python_random_state": random.getstate()})
            return
        frames, fps, timing = decoded
        result_write_started = time.monotonic()
        frame_metadata = _write_frames(
            output_fd,
            frames,
            max_result_bytes=int(request["max_result_bytes"]),
        )
        timing["result_write_seconds"] = time.monotonic() - result_write_started
        connection.send(
            {
                "ok": True,
                "decoded": {"fps": float(fps), "timing": timing, **frame_metadata},
                "python_random_state": random.getstate(),
            }
        )
    except Exception as error:
        os.ftruncate(output_fd, 0)
        connection.send({"ok": False, "error": str(error), "error_type": type(error).__name__})
    finally:
        connection.close()


def _stop_decode_child(process: Any) -> None:
    """Terminate and then kill one unresponsive decoder child."""
    if not process.is_alive():
        process.join(timeout=_VIDEO_DECODE_CHILD_SHUTDOWN_SECONDS)
        return
    process.terminate()
    process.join(timeout=_VIDEO_DECODE_CHILD_SHUTDOWN_SECONDS)
    if process.is_alive():
        process.kill()
        process.join(timeout=_VIDEO_DECODE_CHILD_SHUTDOWN_SECONDS)


def _run_decode_with_timeout(request: dict[str, Any], output_fd: int) -> dict[str, Any]:
    """Run one decode in a killable child with a wall-clock timeout."""
    context = multiprocessing.get_context("fork")
    parent_connection, child_connection = context.Pipe(duplex=False)
    process = context.Process(target=_decode_request, args=(child_connection, request, output_fd), daemon=False)
    process.start()
    child_connection.close()
    try:
        if not parent_connection.poll(_VIDEO_DECODE_TIMEOUT_SECONDS):
            _stop_decode_child(process)
            return {
                "ok": False,
                "error": f"Video decoding exceeded {_VIDEO_DECODE_TIMEOUT_SECONDS:.0f} seconds.",
                "error_type": "TimeoutError",
            }
        try:
            response = parent_connection.recv()
        except EOFError:
            response = {
                "ok": False,
                "error": f"Video decoder child exited with code {process.exitcode!r} before responding.",
                "error_type": "ChildProcessError",
            }
        process.join(timeout=_VIDEO_DECODE_CHILD_SHUTDOWN_SECONDS)
        if process.is_alive():
            _stop_decode_child(process)
            return {
                "ok": False,
                "error": "Video decoder child did not exit after returning its payload.",
                "error_type": "TimeoutError",
            }
        if not isinstance(response, dict):
            return {
                "ok": False,
                "error": f"Video decoder child returned {type(response).__name__}, expected a dictionary.",
                "error_type": "TypeError",
            }
        return response
    finally:
        parent_connection.close()
        if process.is_alive():
            _stop_decode_child(process)


def serve_video_decode_requests(connection: Connection, output_fd: int) -> None:
    """Serve bounded decode requests until the parent closes the channel."""
    try:
        while True:
            try:
                message = connection.recv()
            except EOFError:
                return
            if not isinstance(message, dict):
                try:
                    connection.send({"ok": False, "error": "Request must be a dictionary.", "error_type": "TypeError"})
                except (BrokenPipeError, EOFError, OSError):
                    return
                continue
            if message.get("operation") == "shutdown":
                return
            try:
                _validate_request(message)
            except Exception as error:
                try:
                    connection.send(
                        {
                            "ok": False,
                            "error": f"{type(error).__name__}: {error}",
                            "error_type": "RequestValidationError",
                        }
                    )
                except (BrokenPipeError, EOFError, OSError):
                    return
                continue
            try:
                connection.send(_run_decode_with_timeout(message, output_fd))
            except (BrokenPipeError, EOFError, OSError):
                return
    finally:
        connection.close()


def _preload_decoder_dependencies() -> None:
    """Load decoder modules once so disposable children inherit them cheaply."""
    import torch as _torch
    from qwen_vl_utils.vision_process import smart_resize as _smart_resize
    from torchcodec.decoders import VideoDecoder as _VideoDecoder
    from torchvision.transforms import functional as _transforms_functional

    from cosmos_framework.data.generator.processors.video_frame_sampling import (
        smart_nframes_with_factor as _smart_nframes_with_factor,
    )

    del _VideoDecoder, _smart_nframes_with_factor, _smart_resize, _torch, _transforms_functional


def _parse_args() -> argparse.Namespace:
    """Parse the private worker command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection-fd", required=True, type=int)
    parser.add_argument("--output-fd", required=True, type=int)
    return parser.parse_args()


def main() -> None:
    """Preload decoder code and serve requests on an inherited socket."""
    args = _parse_args()
    if args.connection_fd < 0 or args.output_fd < 0:
        raise ValueError("--connection-fd and --output-fd must be nonnegative.")
    if not stat.S_ISREG(os.fstat(args.output_fd).st_mode):
        raise ValueError("--output-fd must refer to a regular anonymous result file.")
    _preload_decoder_dependencies()
    try:
        serve_video_decode_requests(Connection(args.connection_fd), args.output_fd)
    finally:
        os.close(args.output_fd)


if __name__ == "__main__":
    main()

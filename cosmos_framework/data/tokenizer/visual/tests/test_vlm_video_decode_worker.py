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

"""Tests for hard-bounded Lance VQA video decoding."""

from __future__ import annotations

import os
import random
import tempfile
import time
from multiprocessing.connection import Connection
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter, vlm_video_decode_worker

pytestmark = [pytest.mark.L0, pytest.mark.filterwarnings("ignore:lance is not fork-safe")]


def _valid_request() -> dict[str, Any]:
    """Return one structurally valid worker request without real media."""
    return {
        "operation": "decode",
        "payload": b"video bytes",
        "media_ref": "sample.mp4",
        "processor": {
            "name": "TokenizerEncoder",
            "min_height_width": 64,
            "patch_size": 16,
            "temporal_patch_size": 1,
            "merge_size": 2,
            "use_smart_resize": True,
        },
        "min_fps_thres": 2,
        "target_fps": 4.0,
        "max_video_token_length": 8192,
        "max_result_bytes": 100_663_296,
        "random_augmentation": False,
        "frame_count_random_range": None,
        "python_random_state": random.Random(42).getstate(),
    }


def _stall_decode(connection: Connection, request: dict[str, Any], output_fd: int) -> None:
    """Stand in for a native constructor that never reaches its own timeout."""
    del request, output_fd
    try:
        time.sleep(60)
    finally:
        connection.close()


def _successful_decode(connection: Connection, request: dict[str, Any], output_fd: int) -> None:
    """Return a minimal child response for process-lifecycle coverage."""
    os.ftruncate(output_fd, 0)
    connection.send({"ok": True, "decoded": None, "python_random_state": request["python_random_state"]})
    connection.close()


def _successful_large_decode(connection: Connection, request: dict[str, Any], output_fd: int) -> None:
    """Publish large frames through the result file and only metadata on the pipe."""
    frames = np.zeros((16, 512, 512, 3), dtype=np.uint8)
    metadata = vlm_video_decode_worker._write_frames(
        output_fd,
        frames,
        max_result_bytes=request["max_result_bytes"],
    )
    connection.send(
        {
            "ok": True,
            "decoded": {"fps": 4.0, **metadata},
            "python_random_state": request["python_random_state"],
        }
    )
    connection.close()


def test_video_decode_request_validation_is_exact() -> None:
    """Unknown fields and malformed geometry fail before decoder execution."""
    request = _valid_request()
    vlm_video_decode_worker._validate_request(request)

    request["unexpected"] = True
    with pytest.raises(ValueError, match="unexpected"):
        vlm_video_decode_worker._validate_request(request)


def test_video_decode_child_timeout_is_process_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stuck native decoder is killed instead of leaking a background thread."""
    monkeypatch.setattr(vlm_video_decode_worker, "_decode_request", _stall_decode)
    monkeypatch.setattr(vlm_video_decode_worker, "_VIDEO_DECODE_TIMEOUT_SECONDS", 0.05)

    with tempfile.TemporaryFile() as output_file:
        response = vlm_video_decode_worker._run_decode_with_timeout(_valid_request(), output_file.fileno())

    assert response["ok"] is False
    assert response["error_type"] == "TimeoutError"


def test_video_decode_child_success_joins_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """A completed child returns its exact response without remaining alive."""
    monkeypatch.setattr(vlm_video_decode_worker, "_decode_request", _successful_decode)

    with tempfile.TemporaryFile() as output_file:
        response = vlm_video_decode_worker._run_decode_with_timeout(_valid_request(), output_file.fileno())

    assert response["ok"] is True
    assert response["decoded"] is None


def test_video_decode_large_frames_bypass_control_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Large frame tensors use the inherited result file, so metadata cannot deadlock the pipe."""
    monkeypatch.setattr(vlm_video_decode_worker, "_decode_request", _successful_large_decode)

    with tempfile.TemporaryFile() as output_file:
        response = vlm_video_decode_worker._run_decode_with_timeout(_valid_request(), output_file.fileno())
        assert os.fstat(output_file.fileno()).st_size == 16 * 512 * 512 * 3

    assert response["ok"] is True
    assert response["decoded"] == {"fps": 4.0, "nbytes": 16 * 512 * 512 * 3, "shape": [16, 512, 512, 3]}


class _FakeVideoFrameBatch:
    """Minimal TorchCodec frame batch carrying deterministic source frames."""

    data: torch.Tensor

    def __init__(self, data: torch.Tensor) -> None:  # data: [T,3,H,W]
        self.data = data


class _FakeChunkedVideoDecoder:
    """Record indexed decode calls and reject an oversized single request."""

    metadata: SimpleNamespace
    calls: list[list[int]]

    def __init__(self) -> None:
        self.metadata = SimpleNamespace(num_frames=1200, average_fps=24.0)
        self.calls = []

    def get_frames_at(self, *, indices: list[int]) -> _FakeVideoFrameBatch:
        self.calls.append(list(indices))
        if len(indices) > vlm_video_decode_worker._VIDEO_DECODE_FRAME_CHUNK_SIZE:
            raise AssertionError("Tokenizer decoder requested too many full-resolution frames together.")
        values = torch.tensor([index % 256 for index in indices], dtype=torch.uint8).reshape(-1, 1, 1, 1)  # [T,1,1,1]
        frames = values.expand(-1, 3, 256, 512).contiguous()  # [T,3,H,W]
        return _FakeVideoFrameBatch(frames)


class _FakeFailedFrameFetchVideoDecoder:
    """Expose valid metadata while failing during immutable frame retrieval."""

    metadata: SimpleNamespace
    error_message: str

    def __init__(self, error_message: str) -> None:
        self.metadata = SimpleNamespace(num_frames=1200, average_fps=24.0)
        self.error_message = error_message

    def get_frames_at(self, *, indices: list[int]) -> _FakeVideoFrameBatch:
        del indices
        raise RuntimeError(self.error_message)


def test_qwen_video_decode_resizes_bounded_frame_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Long source videos are resized incrementally under the exact token budget."""
    source_frame_bytes = 256 * 512 * 3
    monkeypatch.setattr(
        vlm_video_decode_worker,
        "_VIDEO_DECODE_MAX_SOURCE_CHUNK_BYTES",
        10 * source_frame_bytes,
    )
    request = _valid_request()
    request["max_video_token_length"] = 512
    request["max_result_bytes"] = vlm_video_decode_worker._maximum_result_bytes(request)
    decoder = _FakeChunkedVideoDecoder()
    observed_factory_args: list[tuple[bytes, int]] = []

    def decoder_factory(payload: bytes, *, num_ffmpeg_threads: int) -> _FakeChunkedVideoDecoder:
        observed_factory_args.append((payload, num_ffmpeg_threads))
        return decoder

    decoded = vlm_video_decode_worker._decode_qwen_video_in_chunks(
        request,
        decoder_factory=decoder_factory,
    )

    assert decoded is not None
    frames, sampled_fps, timing = decoded
    assert frames.dtype == np.uint8
    assert frames.ndim == 4 and frames.shape[-1] == 3
    assert frames.nbytes <= request["max_result_bytes"]
    assert sampled_fps == pytest.approx(frames.shape[0] / 1200 * 24.0)
    assert len(decoder.calls) >= 2
    assert sum(len(indices) for indices in decoder.calls) == frames.shape[0]
    assert len(decoder.calls[0]) == 1
    assert all(len(indices) <= vlm_video_decode_worker._VIDEO_DECODE_FRAME_CHUNK_SIZE for indices in decoder.calls)
    assert all(len(indices) * source_frame_bytes <= 10 * source_frame_bytes for indices in decoder.calls[1:])
    assert observed_factory_args == [(request["payload"], vlm_video_decode_worker._VIDEO_DECODE_FFMPEG_THREADS)]
    assert timing["chunk_count"] == len(decoder.calls)
    assert timing["sampled_frame_count"] == frames.shape[0]
    assert timing["source_chunk_size"] == 10
    assert timing["source_frame_count"] == 1200
    assert timing["source_height"] == 256
    assert timing["source_width"] == 512
    for field_name in (
        "decoder_init_seconds",
        "frame_fetch_seconds",
        "planning_seconds",
        "resize_copy_seconds",
        "total_seconds",
    ):
        assert isinstance(timing[field_name], float)
        assert timing[field_name] >= 0.0


def test_qwen_video_decode_classifies_metadata_eof_as_deterministic_content() -> None:
    """A repeatable metadata/payload EOF rejects the exact row instead of aborting training."""
    decoder = _FakeFailedFrameFetchVideoDecoder("Requested next frame while there are no more frames left to decode.")

    def decoder_factory(payload: bytes, *, num_ffmpeg_threads: int) -> _FakeFailedFrameFetchVideoDecoder:
        del payload, num_ffmpeg_threads
        return decoder

    with pytest.raises(ValueError, match="exhausted the immutable payload"):
        vlm_video_decode_worker._decode_qwen_video_in_chunks(
            _valid_request(),
            decoder_factory=decoder_factory,
        )


def test_qwen_video_decode_preserves_unknown_runtime_failure() -> None:
    """Unknown decoder runtime failures remain operational and fail closed."""
    decoder = _FakeFailedFrameFetchVideoDecoder("decoder backend lost its worker")

    def decoder_factory(payload: bytes, *, num_ffmpeg_threads: int) -> _FakeFailedFrameFetchVideoDecoder:
        del payload, num_ffmpeg_threads
        return decoder

    with pytest.raises(RuntimeError, match="decoder backend lost its worker"):
        vlm_video_decode_worker._decode_qwen_video_in_chunks(
            _valid_request(),
            decoder_factory=decoder_factory,
        )


class _FakeDecodeProcess:
    """Minimal live service process for client result-file coverage."""

    exit_code: int | None = None

    def poll(self) -> int | None:
        return self.exit_code

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        self.exit_code = 0
        return 0

    def terminate(self) -> None:
        self.exit_code = -15

    def kill(self) -> None:
        self.exit_code = -9


class _FakeDecodeConnection:
    """Write one deterministic result into the client's inherited result file."""

    def __init__(self, output_fd: int) -> None:
        self.output_fd = output_fd
        self.request: dict[str, Any] | None = None
        self.response: dict[str, Any] = {}

    def send(self, request: dict[str, Any]) -> None:
        if request.get("operation") == "shutdown":
            return
        self.request = request
        frames = np.arange(2 * 4 * 4 * 3, dtype=np.uint8).reshape(2, 4, 4, 3)
        metadata = vlm_video_decode_worker._write_frames(
            self.output_fd,
            frames,
            max_result_bytes=request["max_result_bytes"],
        )
        self.response = {
            "ok": True,
            "decoded": {
                "fps": 4.0,
                "timing": {
                    "chunk_count": 1,
                    "decoder_init_seconds": 0.01,
                    "frame_fetch_seconds": 0.02,
                    "planning_seconds": 0.01,
                    "resize_copy_seconds": 0.01,
                    "result_write_seconds": 0.01,
                    "sampled_frame_count": 2,
                    "source_chunk_size": 2,
                    "source_frame_count": 2,
                    "source_height": 4,
                    "source_width": 4,
                    "total_seconds": 0.05,
                },
                **metadata,
            },
            "python_random_state": request["python_random_state"],
        }

    def poll(self, timeout: float | None = None) -> bool:
        del timeout
        return True

    def recv(self) -> dict[str, Any]:
        return self.response

    def close(self) -> None:
        return


class _FakeFailureDecodeConnection:
    """Return one explicit decoder failure while recording the exact request."""

    response: dict[str, Any]
    requests: list[dict[str, Any]]

    def __init__(self, *, error_type: str, error: str) -> None:
        self.response = {"ok": False, "error": error, "error_type": error_type}
        self.requests = []

    def send(self, request: dict[str, Any]) -> None:
        if request.get("operation") != "shutdown":
            self.requests.append(request)

    def poll(self, timeout: float | None = None) -> bool:
        del timeout
        return True

    def recv(self) -> dict[str, Any]:
        return self.response

    def close(self) -> None:
        return


def _valid_client_processor() -> SimpleNamespace:
    """Return the production-shaped processor namespace used by client tests."""
    return SimpleNamespace(
        name="TokenizerEncoder",
        min_height_width=64,
        patch_size=16,
        temporal_patch_size=1,
        merge_size=2,
        use_smart_resize=True,
    )


def _plain_video_sample() -> dict[str, Any]:
    """Return one adapter-shaped video VQA row backed by immutable bytes."""
    return {
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0.mp4"},
                    {"type": "text", "text": "What happens?"},
                ],
            },
            {"role": "assistant", "content": "An object moves."},
        ],
        "media": {"video_0.mp4": b"\x00\x00\x00\x18ftyp" + bytes(64)},
    }


def test_video_decode_client_reads_exact_anonymous_result(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The DataLoader-side client validates metadata and copies exact THWC bytes."""
    result_fd = vlm_image_vqa_adapter._open_isolated_video_result_fd()
    process = _FakeDecodeProcess()
    connection = _FakeDecodeConnection(result_fd)
    monkeypatch.setattr(
        vlm_image_vqa_adapter,
        "_start_isolated_video_decode_worker",
        lambda: (process, connection, result_fd),
    )
    monkeypatch.setattr(vlm_image_vqa_adapter, "_ISOLATED_VIDEO_DECODE_SLOW_WARNING_SECONDS", 0.0)
    client = vlm_image_vqa_adapter._IsolatedVideoDecodeClient()
    processor = _valid_client_processor()

    decoded = client.decode(
        b"video bytes",
        media_ref="sample.mp4",
        processor=processor,
        min_fps_thres=2,
        target_fps=4.0,
        max_video_token_length=8192,
        random_augmentation=False,
        frame_count_random_range=None,
    )
    client.close()

    assert decoded is not None
    assert decoded["fps"] == 4.0
    assert torch.equal(
        decoded["videos"],
        torch.from_numpy(np.arange(2 * 4 * 4 * 3, dtype=np.uint8).reshape(2, 4, 4, 3)).permute(3, 0, 1, 2),
    )
    assert connection.request is not None
    assert connection.request["max_result_bytes"] == vlm_video_decode_worker._maximum_result_bytes(connection.request)
    assert "TOKENIZER_SLOW_ISOLATED_VIDEO_DECODE" in caplog.text
    assert '"media_ref_fingerprint"' in caplog.text
    assert "sample.mp4" not in caplog.text


def test_video_decode_client_retries_exact_payload_and_rng_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A node-speed timeout retries identical bytes and augmentation state, never a new row."""
    first_fd = vlm_image_vqa_adapter._open_isolated_video_result_fd()
    second_fd = vlm_image_vqa_adapter._open_isolated_video_result_fd()
    first_connection = _FakeFailureDecodeConnection(error_type="TimeoutError", error="decode exceeded bound")
    second_connection = _FakeDecodeConnection(second_fd)
    workers = [
        (_FakeDecodeProcess(), first_connection, first_fd),
        (_FakeDecodeProcess(), second_connection, second_fd),
    ]

    def start_worker() -> tuple[_FakeDecodeProcess, Any, int]:
        return workers.pop(0)

    monkeypatch.setattr(vlm_image_vqa_adapter, "_start_isolated_video_decode_worker", start_worker)
    client = vlm_image_vqa_adapter._IsolatedVideoDecodeClient()
    payload = b"immutable video bytes"

    decoded = client.decode(
        payload,
        media_ref="sample.mp4",
        processor=_valid_client_processor(),
        min_fps_thres=2,
        target_fps=4.0,
        max_video_token_length=8192,
        random_augmentation=True,
        frame_count_random_range=[8, 16],
    )
    client.close()

    assert decoded is not None
    assert len(first_connection.requests) == 1
    assert second_connection.request is not None
    assert first_connection.requests[0]["payload"] == second_connection.request["payload"] == payload
    assert first_connection.requests[0]["python_random_state"] == second_connection.request["python_random_state"]
    assert "TOKENIZER_RETRY_ISOLATED_VIDEO_DECODE" in caplog.text
    assert "sample.mp4" not in caplog.text


def test_video_decode_client_fails_closed_after_repeated_operational_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated operational failures abort training rather than selecting a replacement sample."""
    result_fds = [vlm_image_vqa_adapter._open_isolated_video_result_fd() for _ in range(2)]
    connections = [
        _FakeFailureDecodeConnection(error_type="TimeoutError", error=f"timeout {attempt}") for attempt in range(2)
    ]
    workers = [
        (_FakeDecodeProcess(), connection, result_fd)
        for connection, result_fd in zip(connections, result_fds, strict=True)
    ]

    def start_worker() -> tuple[_FakeDecodeProcess, _FakeFailureDecodeConnection, int]:
        return workers.pop(0)

    monkeypatch.setattr(vlm_image_vqa_adapter, "_start_isolated_video_decode_worker", start_worker)
    client = vlm_image_vqa_adapter._IsolatedVideoDecodeClient()

    with pytest.raises(RuntimeError, match="refusing to advance the dataset sample"):
        client.decode(
            b"immutable video bytes",
            media_ref="sample.mp4",
            processor=_valid_client_processor(),
            min_fps_thres=2,
            target_fps=4.0,
            max_video_token_length=8192,
            random_augmentation=False,
            frame_count_random_range=None,
        )

    assert len(connections[0].requests) == len(connections[1].requests) == 1
    assert connections[0].requests[0]["payload"] == connections[1].requests[0]["payload"]
    assert connections[0].requests[0]["python_random_state"] == connections[1].requests[0]["python_random_state"]


def test_video_decode_client_does_not_retry_deterministic_media_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exact malformed payload remains a deterministic skip instead of an operational retry."""
    result_fd = vlm_image_vqa_adapter._open_isolated_video_result_fd()
    connection = _FakeFailureDecodeConnection(error_type="ValueError", error="malformed media")
    start_count = 0

    def start_worker() -> tuple[_FakeDecodeProcess, _FakeFailureDecodeConnection, int]:
        nonlocal start_count
        start_count += 1
        return _FakeDecodeProcess(), connection, result_fd

    monkeypatch.setattr(vlm_image_vqa_adapter, "_start_isolated_video_decode_worker", start_worker)
    client = vlm_image_vqa_adapter._IsolatedVideoDecodeClient()

    with pytest.raises(ValueError, match="rejected the exact payload"):
        client.decode(
            b"malformed video bytes",
            media_ref="sample.mp4",
            processor=_valid_client_processor(),
            min_fps_thres=2,
            target_fps=4.0,
            max_video_token_length=8192,
            random_augmentation=False,
            frame_count_random_range=None,
        )
    client.close()

    assert start_count == 1
    assert len(connection.requests) == 1


def test_video_adapter_propagates_operational_decode_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """An operational decode failure cannot be converted into a dropped Lance row."""

    def fail_decode(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise TimeoutError("node-speed-dependent timeout")

    monkeypatch.setattr(vlm_image_vqa_adapter, "_decode_plain_video_payload_like_vlm", fail_decode)

    with pytest.raises(TimeoutError, match="node-speed-dependent timeout"):
        vlm_image_vqa_adapter.adapt_vlm_image_vqa_sample(
            _plain_video_sample(),
            plain_video_decode_like_vlm=True,
        )


def test_video_adapter_skips_deterministic_media_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed immutable media remains a deterministic row rejection."""

    def reject_decode(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise ValueError("malformed immutable media")

    monkeypatch.setattr(vlm_image_vqa_adapter, "_decode_plain_video_payload_like_vlm", reject_decode)

    assert (
        vlm_image_vqa_adapter.adapt_vlm_image_vqa_sample(
            _plain_video_sample(),
            plain_video_decode_like_vlm=True,
        )
        is None
    )

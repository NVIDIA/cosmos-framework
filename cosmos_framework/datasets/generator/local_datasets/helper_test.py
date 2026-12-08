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

"""download_s3_range and download_from_s3 report every failed read, on every rank, with the HTTP status."""

from __future__ import annotations

import io
import ssl
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import boto3
import pytest
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError, ReadTimeoutError
from botocore.httpchecksum import Crc32Checksum, StreamingChecksumBody
from urllib3.response import HTTPResponse

from cosmos_framework.datasets.generator.lance import progress_logging as progress
from cosmos_framework.datasets.generator.local_datasets import helper

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def memory_range_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scheduling/retry tests use in-memory bodies; HTTP tests exercise the real deadline."""
    monkeypatch.setattr(helper, "_read_range_body", lambda response, *_: response["Body"].read())


def test_a_failed_range_read_is_logged_on_every_rank_with_its_http_status(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[tuple[str, bool]] = []
    monkeypatch.setattr(helper.log, "error", lambda message, rank0_only=True: logged.append((message, rank0_only)))
    monkeypatch.setattr(helper.time, "sleep", lambda seconds: None)

    class Client:
        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            # An error response without an XML body: botocore leaves the error code empty.
            raise ClientError(
                {"Error": {"Code": "", "Message": ""}, "ResponseMetadata": {"HTTPStatusCode": 503}}, "GetObject"
            )

    assert helper.download_s3_range(Client(), "s3r://bucket/shard.tar:1536-4", max_tries=2) is None
    assert len(logged) == 2
    for message, rank0_only in logged:
        assert rank0_only is False  # a failure on any rank is visible, not only on rank 0
        assert "http=503" in message and "ClientError" in message


_URL = "s3://bucket/path/to/file.mp4"


@pytest.mark.parametrize("stage", ["range_get_object", "range_read_body"])
@pytest.mark.parametrize("fails", [False, True])
def test_a_blocked_range_read_identifies_the_phase_before_returning(
    monkeypatch: pytest.MonkeyPatch, stage: str, fails: bool
) -> None:
    messages: list[str] = []
    requests: list[dict[str, Any]] = []
    monkeypatch.setattr(progress.log, "warning", lambda message, **kwargs: messages.append(message))
    watchdog = progress._Watchdog()
    monkeypatch.setattr(progress, "_watchdog", watchdog)
    entered = threading.Event()
    release = threading.Event()

    def block_at(current_stage: str) -> None:
        if current_stage == stage:
            entered.set()
            assert release.wait(5)
            if fails:
                raise OSError("storage read failed")

    class Body:
        def read(self) -> bytes:
            block_at("range_read_body")
            return b"clip"

        def close(self) -> None:
            pass

    class Client:
        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            requests.append(kwargs)
            block_at("range_get_object")
            return {"Body": Body()}

    uri = "s3r://bucket/shard.tar:1536-4"
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(helper.download_s3_range, Client(), uri, max_tries=1)
        try:
            assert entered.wait(5)
            watchdog.report()
            assert not messages  # Fast operations do not emit progress warnings.
            with watchdog.lock:
                for op in watchdog.active.values():
                    op.started -= 61
            watchdog.report()
            assert not future.done()
            assert len(messages) == 1
            assert f"stage={stage}" in messages[0]
            assert f"url={uri}" in messages[0]
        finally:
            release.set()
        assert future.result(timeout=5) == (None if fails else b"clip")
    assert requests == [{"Bucket": "bucket", "Key": "shard.tar", "Range": "bytes=1536-1539"}]
    assert not watchdog.active
    assert len(messages) == 2
    assert f"Slow operation {'failed' if fails else 'completed'}" in messages[1]


@pytest.mark.parametrize("failure", ["short_read", "read_timeout", "http_503"])
@pytest.mark.usefixtures("memory_range_body")
def test_chunked_range_preserves_bytes_and_retries_only_the_failed_part(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    size = 4 * 1024 * 1024
    offset = 1536
    payload = b"A" * size + b"B" * size + b"last-part"
    shard = b"prefix".ljust(offset, b"_") + payload + b"outside-clip"
    calls: Counter[int] = Counter()
    bodies: list[io.BytesIO] = []
    waits: list[float] = []
    lock = threading.Lock()
    second_started = threading.Event()
    active = 0
    peak_active = 0
    monkeypatch.setattr(helper, "time", SimpleNamespace(sleep=waits.append))

    class Body(io.BytesIO):
        def __init__(self, start: int, end: int, fail: bool) -> None:
            nonlocal active, peak_active
            super().__init__(shard[start : end + 1])
            self.start: int = start
            self.fail: bool = fail
            with lock:
                active += 1
                peak_active = max(peak_active, active)
                bodies.append(self)

        def read(self, size: int | None = -1) -> bytes:
            if self.start == offset:
                assert second_started.wait(5)
            else:
                second_started.set()
            if self.fail and failure == "read_timeout":
                raise ReadTimeoutError(endpoint_url="https://test.invalid")
            data = super().read(size)
            return data[:-1] if self.fail else data

        def close(self) -> None:
            nonlocal active
            with lock:
                if not self.closed:
                    active -= 1
                super().close()

    class Client:
        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["Bucket"] == "bucket" and kwargs["Key"] == "shard.tar"
            start, end = map(int, kwargs["Range"].removeprefix("bytes=").split("-"))
            assert offset <= start <= end < offset + len(payload)
            assert end - start + 1 <= size
            with lock:
                calls[start] += 1
                fail = start == offset + size and calls[start] == 1
            if fail and failure == "http_503":
                second_started.set()
                raise ClientError(
                    {"Error": {"Code": "SlowDown"}, "ResponseMetadata": {"HTTPStatusCode": 503}}, "GetObject"
                )
            return {"Body": Body(start, end, fail)}

    result = helper.download_s3_range(
        Client(),
        f"s3r://bucket/shard.tar:{offset}-{len(payload)}",
        max_tries=3,
        chunked=True,
        backoff_s=lambda attempt: 2.0**attempt,
    )
    assert result == payload
    assert calls == {offset: 1, offset + size: 2, offset + 2 * size: 1}
    assert waits == [1.0]
    assert peak_active <= 2 and active == 0
    assert bodies and all(body.closed for body in bodies)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.usefixtures("memory_range_body")
def test_range_failure_returns_no_partial_clip_and_closes_bodies(
    monkeypatch: pytest.MonkeyPatch, chunked: bool
) -> None:
    calls: Counter[int] = Counter()
    bodies: list[io.BytesIO] = []
    monkeypatch.setattr(helper, "time", SimpleNamespace(sleep=lambda _: None, monotonic=time.monotonic))
    size = 4 * 1024 * 1024

    class Client:
        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            start, end = map(int, kwargs["Range"].removeprefix("bytes=").split("-"))
            calls[start] += 1
            body = io.BytesIO(b"x" * (end - start))  # One byte short on every attempt.
            bodies.append(body)
            return {"Body": body}

    assert (
        helper.download_s3_range(Client(), f"s3r://bucket/shard.tar:0-{3 * size}", max_tries=2, chunked=chunked) is None
    )
    assert calls[0] == 2
    assert set(calls) <= ({0, size} if chunked else {0})
    assert all(body.closed for body in bodies)


@pytest.mark.parametrize("failure", ["truncated", "wrong_range", "chunked"])
def test_chunked_boto_download_retries_bad_partial_responses(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Exercise real botocore StreamingBody errors and exact range assembly against an HTTP server."""
    offset = 512
    size = 4 * 1024 * 1024
    payload = b"A" * size + b"second part" * 10000
    shard = b"_" * offset + payload + b"not requested"
    both_headers_pending = threading.Barrier(2)
    calls: Counter[int] = Counter()
    lock = threading.Lock()
    monkeypatch.setattr(helper, "time", SimpleNamespace(sleep=lambda _: None, monotonic=time.monotonic))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            assert self.path == "/bucket/shard.tar"
            start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            with lock:
                calls[start] += 1
                first_attempt = calls[start] == 1
                bad_part = start == offset + size and first_attempt
            if first_attempt:
                # Both GETs must reach the server before either receives its headers.
                both_headers_pending.wait(timeout=2)
            data = shard[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(data)))
            shift = int(bad_part and failure == "wrong_range")
            self.send_header("Content-Range", f"bytes {start - shift}-{end - shift}/{len(shard)}")
            if bad_part and failure == "chunked":
                self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            if bad_part and failure == "chunked":
                self.wfile.write(b"0\r\ntrailer: unfinished")
            elif bad_part and failure == "wrong_range":
                self.wfile.write(shard[start - 1 : end])
            else:
                self.wfile.write(data[: len(data) // 2] if bad_part else data)
            self.close_connection = True

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = boto3.client(
                "s3",
                endpoint_url=f"http://127.0.0.1:{server.server_port}",
                region_name="us-east-1",
                config=Config(
                    signature_version=UNSIGNED,
                    retries={"total_max_attempts": 1},
                    connect_timeout=1,
                    read_timeout=2,
                    s3={"addressing_style": "path"},
                ),
            )
            try:
                uri = f"s3r://bucket/shard.tar:{offset}-{len(payload)}"
                assert helper.download_s3_range(client, uri, max_tries=2, chunked=True) == payload
                assert calls == {offset: 1, offset + size: 2}
            finally:
                client.close()
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.usefixtures("memory_range_body")
def test_fast_chunks_continue_while_first_chunk_is_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep both the request count and completed buffers bounded without an ordered wait."""
    size = 16
    offset = 1536
    payload = bytes(range(8 * size))
    monkeypatch.setattr(helper, "_RANGE_CHUNK_BYTES", size)
    first_started = threading.Event()
    last_finished = threading.Event()
    release_first = threading.Event()
    bodies: list[io.BytesIO] = []

    class Body(io.BytesIO):
        def __init__(self, start: int, data: bytes) -> None:
            super().__init__(data)
            self.start: int = start
            bodies.append(self)

        def read(self, size: int | None = -1) -> bytes:
            if self.start == 0:
                first_started.set()
                assert release_first.wait(5)
            if self.start == len(payload) - 16:
                last_finished.set()
            return super().read(size)

    class Client:
        def get_object(self, **kwargs: Any) -> dict[str, Body]:
            start, end = map(int, kwargs["Range"].removeprefix("bytes=").split("-"))
            start -= offset
            end -= offset
            return {"Body": Body(start, payload[start : end + 1])}

    with ThreadPoolExecutor(max_workers=1) as caller:
        future = caller.submit(
            helper.download_s3_range, Client(), f"s3r://bucket/shard.tar:{offset}-{len(payload)}", chunked=True
        )
        try:
            assert first_started.wait(5)
            assert last_finished.wait(5), "the fast worker was blocked behind the first chunk"
            assert not future.done()
        finally:
            release_first.set()
        assert future.result(timeout=5) == payload
    assert all(body.closed for body in bodies)


def test_media_reconnect_guards_ca_loading_and_allows_overlapping_handshakes(monkeypatch: pytest.MonkeyPatch) -> None:
    from botocore.awsrequest import AWSHTTPSConnection

    from cosmos_framework.datasets.generator.lance.media_ssl_init import guard_media_https_connections

    client = boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED))
    guard_media_https_connections(client)
    pool = client._endpoint.http_session._manager.connection_from_url("https://test.invalid")
    stalled = threading.Event()
    release = threading.Event()
    loading = threading.Lock()
    contexts: list[ssl.SSLContext] = []

    def load_ca(context: ssl.SSLContext, cafile: str) -> None:
        assert cafile == "custom-ca.pem"
        assert loading.acquire(blocking=False), "concurrent OpenSSL CA loads"
        try:
            contexts.append(context)
            time.sleep(0.02)
        finally:
            loading.release()

    def connect(connection: Any) -> None:
        connection.ssl_context.load_verify_locations(cafile="custom-ca.pem")
        if connection.host == "slow.invalid":
            stalled.set()
            assert release.wait(10)

    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", load_ca)
    monkeypatch.setattr(AWSHTTPSConnection, "connect", connect)
    slow, healthy = (pool.ConnectionCls(host) for host in ("slow.invalid", "healthy.invalid"))
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            for _ in range(2):
                stalled.clear()
                release.clear()
                first = executor.submit(slow.connect)
                try:
                    assert stalled.wait(5)
                    executor.submit(healthy.connect).result(timeout=5)
                finally:
                    release.set()
                first.result()
            # Two simultaneous setup calls still protect the CA parser.
            futures = [executor.submit(connection.connect) for connection in (slow, healthy)]
            for future in futures:
                future.result()
        assert len(set(contexts)) == 6
    finally:
        client.close()


@pytest.mark.parametrize(("failure", "max_tries"), [("trickle", 2), ("silent", 2), ("trickle", 1)])
def test_range_body_deadline_interrupts_and_retries_on_a_different_connection(
    monkeypatch: pytest.MonkeyPatch, failure: str, max_tries: int
) -> None:
    """A packet trickle must not evade the deadline; a silent read must use the remaining budget."""
    size = 4 * 1024 * 1024
    payload = b"A" * size + b"tail"
    budget = 0.3
    monkeypatch.setattr(helper, "_RANGE_PART_READ_TIMEOUT_S", budget)
    monkeypatch.setattr(helper, "time", SimpleNamespace(sleep=lambda _: None, monotonic=time.monotonic))
    ports: dict[int, list[int]] = {}
    lock = threading.Lock()
    stop_server = threading.Event()
    slow_handler_finished = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version: str = "HTTP/1.1"

        def do_GET(self) -> None:
            start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            with lock:
                ports.setdefault(start, []).append(self.client_address[1])
                slow = start == 0 and len(ports[start]) == 1
            data = payload[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
            self.end_headers()
            if not slow:
                self.wfile.write(data)
                self.wfile.flush()
                return
            try:
                if failure == "silent":
                    stop_server.wait(5)
                else:
                    for offset in range(0, len(data), 1024):
                        self.wfile.write(data[offset : offset + 1024])
                        self.wfile.flush()
                        if stop_server.wait(0.01):
                            break
            except OSError:
                pass  # The timed-out client must close this unfinished response.
            finally:
                self.close_connection = True
                slow_handler_finished.set()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = boto3.client(
            "s3",
            endpoint_url=f"http://127.0.0.1:{server.server_port}",
            region_name="us-east-1",
            config=Config(
                signature_version=UNSIGNED,
                retries={"total_max_attempts": 1},
                connect_timeout=1,
                read_timeout=3,
                s3={"addressing_style": "path"},
            ),
        )
        try:
            started = time.monotonic()
            result = helper.download_s3_range(
                client, f"s3r://bucket/shard.tar:0-{len(payload)}", chunked=True, max_tries=max_tries
            )
            assert result == (payload if max_tries == 2 else None)
            elapsed = time.monotonic() - started
            assert budget <= elapsed < 2, "the configured 3s inactivity timeout must not govern this read"
            assert len(ports[0]) == max_tries
            if max_tries == 2:
                assert ports[0][0] != ports[0][1]
            assert len(ports[size]) == 1  # The already successful chunk was retained.
            if failure == "trickle":
                assert slow_handler_finished.wait(2)
        finally:
            stop_server.set()
            client.close()
            server.shutdown()
            thread.join()
        assert slow_handler_finished.wait(2)


@pytest.mark.parametrize(
    ("framing", "valid_checksum"),
    [
        ("valid", True),
        ("valid", False),
        ("wrong_range", True),
        ("chunked", True),
        ("missing_length", True),
        ("short_total", True),
    ],
)
def test_deadline_reader_preserves_botocore_checksum_validation(
    monkeypatch: pytest.MonkeyPatch, valid_checksum: bool, framing: str
) -> None:
    from botocore.exceptions import FlexibleChecksumError

    payload = b"radar bytes"
    checksum = Crc32Checksum()
    checksum.update(payload if valid_checksum else b"other bytes")
    raw = HTTPResponse(body=io.BytesIO(payload), headers={"Content-Length": str(len(payload))}, preload_content=False)
    body = StreamingChecksumBody(raw, len(payload), Crc32Checksum(), checksum.b64digest())
    monkeypatch.setattr(body, "set_socket_timeout", lambda _: None)  # In-memory response has no socket.
    rng = helper.S3Range.from_uri(f"s3r://bucket/shard:1-{len(payload)}")
    response: dict[str, Any] = {
        "Body": body,
        "ContentRange": f"bytes 1-{len(payload)}/{len(payload) + 1}",
        "ContentLength": len(payload),
        "ResponseMetadata": {"HTTPStatusCode": 206, "HTTPHeaders": {}},
    }
    if framing == "wrong_range":
        response["ContentRange"] = f"bytes 0-{len(payload) - 1}/{len(payload) + 1}"
    elif framing == "short_total":
        response["ContentRange"] = f"bytes 1-{len(payload)}/{len(payload)}"
    elif framing == "chunked":
        response["ResponseMetadata"]["HTTPHeaders"]["transfer-encoding"] = "chunked"
    elif framing == "missing_length":
        del response["ContentLength"]
    try:
        if framing != "valid":
            with pytest.raises(ValueError, match="Content-Range|fixed-length"):
                helper._read_range_body(response, rng, 30)
            assert body.tell() == 0
        elif valid_checksum:
            assert helper._read_range_body(response, rng, 30) == payload
        else:
            with pytest.raises(FlexibleChecksumError):
                helper._read_range_body(response, rng, 30)
        assert body._raw_stream is raw
    finally:
        body.close()


class _FakeS3Client:
    """Raises each queued exception in order, then writes ``payload``."""

    def __init__(self, errors: list[Exception] | None = None, payload: bytes = b"video-bytes") -> None:
        self.errors = list(errors or [])
        self.payload = payload
        self.calls = 0

    def download_fileobj(self, Bucket: str, Key: str, Fileobj: io.BytesIO, Config: object) -> None:  # noqa: N803
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        Fileobj.write(self.payload)


class _LogRecorder:
    def __init__(self) -> None:
        self.records: list[tuple[str, str, bool]] = []

    def _record(self, level: str, message: str, rank0_only: bool = True) -> None:
        self.records.append((level, message, rank0_only))

    def error(self, message: str, rank0_only: bool = True) -> None:
        self._record("error", message, rank0_only)

    def info(self, message: str, rank0_only: bool = True) -> None:
        self._record("info", message, rank0_only)

    def messages(self, level: str) -> list[str]:
        return [message for lvl, message, _ in self.records if lvl == level]


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _LogRecorder:
    recorder = _LogRecorder()
    monkeypatch.setattr(helper, "log", SimpleNamespace(error=recorder.error, info=recorder.info))
    monkeypatch.setattr(helper.time, "sleep", lambda _: None)
    return recorder


def _client_error(code: str, status: int) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": "boom"},
            "ResponseMetadata": {"HTTPStatusCode": status, "RequestId": "REQ123", "HostId": "HOST456"},
        },
        "HeadObject",
    )


def test_describe_s3_error_includes_client_error_fields() -> None:
    description = helper._describe_s3_error(_client_error("NoSuchKey", 404))

    assert "ClientError" in description
    assert "code='NoSuchKey'" in description
    assert "http=404" in description
    assert "request_id=REQ123" in description
    assert "host_id=HOST456" in description


def test_describe_s3_error_handles_plain_exception() -> None:
    assert helper._describe_s3_error(RuntimeError("nope")) == "RuntimeError message=nope"


def test_describe_s3_error_never_raises_on_malformed_response() -> None:
    exc = RuntimeError("bad")
    exc.response = {"Error": 5, "ResponseMetadata": "oops"}  # type: ignore[attr-defined]

    assert "RuntimeError" in helper._describe_s3_error(exc)


def test_failure_log_has_try_count_code_status_and_request_id(recorder: _LogRecorder) -> None:
    client = _FakeS3Client(errors=[_client_error("NoSuchKey", 404)] * 2)

    assert helper.download_from_s3(client, _URL, max_tries=2) is None

    first = recorder.messages("error")[0]
    assert "try 1/2" in first
    assert _URL in first
    assert "code='NoSuchKey'" in first
    assert "http=404" in first
    assert "request_id=REQ123" in first


def test_failure_logs_are_not_rank0_only(recorder: _LogRecorder) -> None:
    helper.download_from_s3(_FakeS3Client(errors=[RuntimeError("x")]), _URL, max_tries=1)

    assert recorder.records
    assert all(rank0_only is False for _, _, rank0_only in recorder.records)


def test_timeout_logs_exception_type(recorder: _LogRecorder) -> None:
    timeout = ReadTimeoutError(endpoint_url="https://s3.example.com")
    helper.download_from_s3(_FakeS3Client(errors=[timeout]), _URL, max_tries=1)

    assert "ReadTimeoutError" in recorder.messages("error")[0]


def test_gives_up_with_single_summary_and_unchanged_attempt_count(recorder: _LogRecorder) -> None:
    client = _FakeS3Client(errors=[_client_error("SlowDown", 503)] * 3)

    assert helper.download_from_s3(client, _URL, max_tries=3) is None

    assert client.calls == 3
    errors = recorder.messages("error")
    assert len(errors) == 4  # three per-try lines plus one summary
    summary = [m for m in errors if m.startswith("Giving up")]
    assert len(summary) == 1
    assert "after 3 tries" in summary[0]
    assert "code='SlowDown'" in summary[0]


def test_success_after_retries_logs_recovery(recorder: _LogRecorder) -> None:
    client = _FakeS3Client(errors=[RuntimeError("flaky")], payload=b"abc")

    assert helper.download_from_s3(client, _URL) == b"abc"

    assert client.calls == 2
    (info,) = recorder.messages("info")
    assert "succeeded after 2 tries" in info
    assert "3 bytes" in info
    assert not any(m.startswith("Giving up") for m in recorder.messages("error"))


def test_first_try_success_logs_nothing(recorder: _LogRecorder) -> None:
    assert helper.download_from_s3(_FakeS3Client(), _URL) == b"video-bytes"

    assert recorder.records == []


def test_missing_local_path_still_returns_none(recorder: _LogRecorder, tmp_path: Path) -> None:
    missing = tmp_path / "missing.mp4"

    assert helper.download_from_s3(_FakeS3Client(), str(missing)) is None

    assert str(missing) in recorder.messages("error")[0]

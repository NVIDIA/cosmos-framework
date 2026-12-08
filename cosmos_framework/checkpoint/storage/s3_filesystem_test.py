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

"""Checkpoint writes survive GCS's ``409 FolderAlreadyExists`` race.

Both writers a DCP save uses are run against a local fake S3 that rejects chosen requests: ``S3FileSystem`` (the DCP
shards) and ``MSCBackend.put`` (``easy_io.dump``, e.g. the per-rank dataloader state). ``S3FileSystem`` is also run on
a multipart upload, with each of its stages rejected in turn.
"""

import json
import math
import random
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from botocore.config import Config as S3Config
from botocore.exceptions import ClientError

from cosmos_framework.checkpoint.storage import s3_filesystem
from cosmos_framework.runtime.io import transient_retry
from cosmos_framework.runtime.io.transient_retry import (
    FOLDER_RACE_MAX_ATTEMPTS,
    GCS_THROTTLE_MAX_ATTEMPTS,
    is_folder_already_exists,
    is_retryable_exception,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

FOLDER_RACE = (409, "FolderAlreadyExists")
GCS_THROTTLE = (429, "TooManyRequests")
SMALL_KEY = "ckpt/trainer/__1_0.distcp"
LARGE_KEY = "ckpt/model/__1_0.distcp"
# boto3's default TransferConfig sends anything of 8 MiB or more as a multipart upload with 8 MiB parts.
MULTIPART_CHUNK = 8 * 1024 * 1024
LARGE_DATA = random.Random(0).randbytes(20 * 1024 * 1024)
LARGE_PARTS = math.ceil(len(LARGE_DATA) / MULTIPART_CHUNK)
MULTIPART_STAGES = ["CreateMultipartUpload", "UploadPart", "CompleteMultipartUpload"]
Writer = Callable[[str, bytes], None]


class FakeS3:
    """S3 server for PutObject and multipart uploads.

    ``rejections[(operation, key)]`` lists the errors to answer, one per request, before handling that operation
    normally; ``counts[(operation, key)]`` counts every request received, rejected or not.
    """

    def __init__(self) -> None:
        self.rejections: dict[tuple[str, str], list[tuple[int, str]]] = {}
        self.counts: Counter[tuple[str, str]] = Counter()
        self.stored: dict[str, bytes] = {}
        self.parts: dict[str, dict[int, bytes]] = {}
        lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: object) -> None:
                pass

            def do_PUT(self) -> None:
                key, query = self._parse()
                body = self._read_body()
                operation = "UploadPart" if "partNumber" in query else "PutObject"
                if self._reject(operation, key):
                    return
                with lock:
                    if operation == "UploadPart":
                        fake.parts[query["uploadId"][0]][int(query["partNumber"][0])] = body
                    else:
                        fake.stored[key] = body
                self._reply(200, b"", {"ETag": '"etag"'})

            def do_POST(self) -> None:
                key, query = self._parse()
                self._read_body()
                if "uploads" in query:
                    if self._reject("CreateMultipartUpload", key):
                        return
                    with lock:
                        upload_id = f"upload-{len(fake.parts)}"
                        fake.parts[upload_id] = {}
                    result = f"<InitiateMultipartUploadResult><Bucket>bucket</Bucket><Key>{key}</Key>"
                    result += f"<UploadId>{upload_id}</UploadId></InitiateMultipartUploadResult>"
                else:
                    if self._reject("CompleteMultipartUpload", key):
                        return
                    with lock:
                        parts = fake.parts[query["uploadId"][0]]
                        fake.stored[key] = b"".join(parts[number] for number in sorted(parts))
                    result = f"<CompleteMultipartUploadResult><Bucket>bucket</Bucket><Key>{key}</Key>"
                    result += '<ETag>"etag"</ETag></CompleteMultipartUploadResult>'
                self._reply(200, result.encode(), {"Content-Type": "application/xml"})

            def do_DELETE(self) -> None:
                key, _query = self._parse()
                self._read_body()
                with lock:
                    fake.counts[("AbortMultipartUpload", key)] += 1
                self._reply(204, b"", {})

            def _parse(self) -> tuple[str, dict[str, list[str]]]:
                url = urlparse(self.path)
                return url.path.split("/", 2)[2], parse_qs(url.query, keep_blank_values=True)

            def _read_body(self) -> bytes:
                return self.rfile.read(int(self.headers.get("Content-Length", "0")))

            def _reject(self, operation: str, key: str) -> bool:
                """Count the request and answer it with its next queued rejection, if any; return whether it did."""
                with lock:
                    fake.counts[(operation, key)] += 1
                    pending = fake.rejections.get((operation, key))
                    rejection = pending.pop(0) if pending else None
                if rejection is None:
                    return False
                status, code = rejection
                error = f"<?xml version='1.0' encoding='UTF-8'?><Error><Code>{code}</Code><Message>x</Message></Error>"
                self._reply(status, error.encode(), {"Content-Type": "application/xml"})
                return True

            def _reply(self, status: int, body: bytes, headers: dict[str, str]) -> None:
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.endpoint_url = f"http://127.0.0.1:{self.server.server_address[1]}"


@pytest.fixture
def fake_s3(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeS3]:
    # Both botocore's resend delay and ``retry_on_transient_error`` sleep through ``time.sleep``.
    monkeypatch.setattr(transient_retry.time, "sleep", lambda _seconds: None)
    fake = FakeS3()
    thread = threading.Thread(target=fake.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    yield fake
    fake.server.shutdown()
    thread.join()
    fake.server.server_close()


@pytest.fixture
def credential_path(fake_s3: FakeS3, tmp_path: Path) -> str:
    path = tmp_path / "s3.secret"
    path.write_text(
        json.dumps(
            {
                "endpoint_url": fake_s3.endpoint_url,
                "region_name": "us-east-1",
                "aws_access_key_id": "test",
                "aws_secret_access_key": "test",
            }
        )
    )
    return str(path)


@pytest.fixture
def write_with_s3_filesystem(credential_path: str, monkeypatch: pytest.MonkeyPatch) -> Writer:
    # The fake server is addressed by IP, so it can only serve path-style bucket URLs.
    monkeypatch.setattr(
        s3_filesystem, "S3Config", lambda **kwargs: S3Config(**{**kwargs, "s3": {"addressing_style": "path"}})
    )
    filesystem = s3_filesystem.S3FileSystem(credential_path)

    def write(key: str, data: bytes) -> None:
        with filesystem.create_stream(f"s3://bucket/{key}", "wb") as stream:
            stream.write(data)

    return write


@pytest.fixture(params=["s3_filesystem", "msc_backend"])
def write(request: pytest.FixtureRequest, credential_path: str) -> Writer:
    if request.param == "s3_filesystem":
        return request.getfixturevalue("write_with_s3_filesystem")
    pytest.importorskip("multistorageclient")  # MSC is an optional dependency of the framework.
    from cosmos_framework.runtime.io.backends.msc_backend import MSCBackend

    backend = MSCBackend(config_path=None, s3_credential_path=credential_path)
    return lambda key, data: backend.put(data, f"s3://bucket/{key}")


def test_folder_race_is_resent(fake_s3: FakeS3, write: Writer) -> None:
    fake_s3.rejections[("PutObject", SMALL_KEY)] = [FOLDER_RACE]
    write(SMALL_KEY, b"shard")
    assert fake_s3.counts[("PutObject", SMALL_KEY)] == 2
    assert fake_s3.stored[SMALL_KEY] == b"shard"


def test_persistent_folder_race_gives_up(fake_s3: FakeS3, write: Writer) -> None:
    fake_s3.rejections[("PutObject", SMALL_KEY)] = [FOLDER_RACE] * (FOLDER_RACE_MAX_ATTEMPTS + 1)
    with pytest.raises(Exception) as raised:
        write(SMALL_KEY, b"shard")
    assert is_folder_already_exists(raised.value)
    assert fake_s3.counts[("PutObject", SMALL_KEY)] == FOLDER_RACE_MAX_ATTEMPTS


def test_other_conflict_is_not_resent(fake_s3: FakeS3, write: Writer) -> None:
    fake_s3.rejections[("PutObject", SMALL_KEY)] = [(409, "OperationAborted")]
    with pytest.raises(Exception):
        write(SMALL_KEY, b"shard")
    assert fake_s3.counts[("PutObject", SMALL_KEY)] == 1


@pytest.mark.parametrize("stage", MULTIPART_STAGES)
def test_multipart_folder_race_is_resent(fake_s3: FakeS3, write_with_s3_filesystem: Writer, stage: str) -> None:
    fake_s3.rejections[(stage, LARGE_KEY)] = [FOLDER_RACE]
    write_with_s3_filesystem(LARGE_KEY, LARGE_DATA)
    expected = {"CreateMultipartUpload": 1, "UploadPart": LARGE_PARTS, "CompleteMultipartUpload": 1}
    expected[stage] += 1
    assert {s: fake_s3.counts[(s, LARGE_KEY)] for s in MULTIPART_STAGES} == expected
    assert fake_s3.counts[("PutObject", LARGE_KEY)] == 0
    assert fake_s3.stored[LARGE_KEY] == LARGE_DATA


@pytest.mark.parametrize("stage", MULTIPART_STAGES)
def test_persistent_multipart_folder_race_gives_up(
    fake_s3: FakeS3, write_with_s3_filesystem: Writer, stage: str
) -> None:
    # Queue enough rejections that every part could exhaust its attempts, whichever part arrives first.
    fake_s3.rejections[(stage, LARGE_KEY)] = [FOLDER_RACE] * (FOLDER_RACE_MAX_ATTEMPTS * LARGE_PARTS)
    with pytest.raises(Exception) as raised:
        write_with_s3_filesystem(LARGE_KEY, LARGE_DATA)
    assert is_folder_already_exists(raised.value)
    assert LARGE_KEY not in fake_s3.stored
    if stage != "UploadPart":  # Parts are sent concurrently, so a failing upload may stop the others mid-way.
        assert fake_s3.counts[(stage, LARGE_KEY)] == FOLDER_RACE_MAX_ATTEMPTS


def test_multipart_other_conflict_is_not_resent(fake_s3: FakeS3, write_with_s3_filesystem: Writer) -> None:
    fake_s3.rejections[("CreateMultipartUpload", LARGE_KEY)] = [(409, "OperationAborted")]
    with pytest.raises(Exception):
        write_with_s3_filesystem(LARGE_KEY, LARGE_DATA)
    assert fake_s3.counts[("CreateMultipartUpload", LARGE_KEY)] == 1


def test_gcs_429_put_is_resent(fake_s3: FakeS3, write_with_s3_filesystem: Writer) -> None:
    fake_s3.rejections[("PutObject", SMALL_KEY)] = [GCS_THROTTLE, (429, "429")]
    write_with_s3_filesystem(SMALL_KEY, b"shard")
    assert fake_s3.counts[("PutObject", SMALL_KEY)] == 3
    assert fake_s3.stored[SMALL_KEY] == b"shard"


def test_persistent_gcs_429_put_gives_up(fake_s3: FakeS3, write_with_s3_filesystem: Writer) -> None:
    fake_s3.rejections[("PutObject", SMALL_KEY)] = [GCS_THROTTLE] * (GCS_THROTTLE_MAX_ATTEMPTS + 1)
    with pytest.raises(Exception) as raised:
        write_with_s3_filesystem(SMALL_KEY, b"shard")
    assert is_retryable_exception(raised.value)
    assert fake_s3.counts[("PutObject", SMALL_KEY)] == GCS_THROTTLE_MAX_ATTEMPTS


@pytest.mark.parametrize("stage", MULTIPART_STAGES)
def test_multipart_gcs_429_is_resent(fake_s3: FakeS3, write_with_s3_filesystem: Writer, stage: str) -> None:
    fake_s3.rejections[(stage, LARGE_KEY)] = [GCS_THROTTLE]
    write_with_s3_filesystem(LARGE_KEY, LARGE_DATA)
    expected = {"CreateMultipartUpload": 1, "UploadPart": LARGE_PARTS, "CompleteMultipartUpload": 1}
    expected[stage] += 1
    assert {s: fake_s3.counts[(s, LARGE_KEY)] for s in MULTIPART_STAGES} == expected
    assert fake_s3.stored[LARGE_KEY] == LARGE_DATA


def test_read_stream_retries_gcs_429_and_logs_throughput(credential_path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    filesystem = s3_filesystem.S3FileSystem(credential_path, initial_backoff=0.0, max_backoff=0.0)
    attempts = {"count": 0}
    info_logs: list[str] = []

    def _flaky_get(*, filepath: str) -> bytes:
        del filepath
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ClientError(
                {"Error": {"Code": "429", "Message": "rate limited"}, "ResponseMetadata": {"HTTPStatusCode": 429}},
                "GetObject",
            )
        return b"checkpoint-bytes"

    monkeypatch.setattr(filesystem.easy_io_backend, "get", _flaky_get)
    monkeypatch.setattr(s3_filesystem.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(s3_filesystem.log, "info", lambda msg, **_kwargs: info_logs.append(str(msg)))

    with filesystem.create_stream(f"s3://bucket/{SMALL_KEY}", "rb") as stream:
        assert stream.read() == b"checkpoint-bytes"

    assert attempts["count"] == 2
    assert any("Download complete" in msg and "2 attempts" in msg and "MiB/s" in msg for msg in info_logs)

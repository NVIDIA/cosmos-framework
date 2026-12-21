# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""SFT S3/GCS JSONL loading, resource cleanup, and cluster-independent text identity."""

from __future__ import annotations

import gc
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import IncompleteReadError
from botocore.response import StreamingBody

from cosmos_framework.posttrain.config.sft import SFTDatasetConfig
from cosmos_framework.posttrain.data.datasets import sft
from cosmos_framework.posttrain.data.datasets.sft import (
    build_sft_dataset,
    normalize_row,
    require_disjoint_datasets,
    source_overlap,
)
from cosmos_framework.posttrain.roles.env.sft import build_sft_env
from cosmos_framework.posttrain.tests.helpers.object_store_fake import FakeS3Client
from cosmos_framework.posttrain.utils import object_store

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
_URI = "s3://example-bucket/obj1k/train.jsonl"


def _install_client(
    monkeypatch: pytest.MonkeyPatch, payload: bytes, media: dict[str, bytes] | None = None
) -> tuple[list[str], list[io.BytesIO]]:
    client = FakeS3Client()
    client.plant("obj1k/train.jsonl", payload)
    for key, data in (media or {}).items():
        client.plant(key, data)
    credentials: list[str] = []
    streams: list[io.BytesIO] = []
    get_object = client.get_object

    def get(**kwargs: Any) -> dict[str, Any]:
        result = get_object(**kwargs)
        raw = result["Body"]
        streams.append(raw)
        # Exercise botocore's actual response wrapper rather than only BytesIO's TextIO compatibility.
        result["Body"] = StreamingBody(raw, result["ContentLength"])
        return result

    def build(path: str) -> FakeS3Client:
        credentials.append(path)
        return client

    monkeypatch.setattr(client, "get_object", get)
    monkeypatch.setattr(object_store, "build_s3_client", build)
    return credentials, streams


def _payload(answer: str = "pass") -> bytes:
    return (
        "\n".join(
            json.dumps({"messages": [{"role": "user", "content": str(i)}, {"role": "assistant", "content": answer}]})
            for i in range(4)
        )
        + "\n"
    ).encode()


def test_s3_text_matches_local_source_and_cursor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _payload()
    local = tmp_path / "train.jsonl"
    local.write_bytes(payload)
    credentials, streams = _install_client(monkeypatch, payload)
    config = SFTDatasetConfig(path=_URI, credentials="/mounted/gcs.json")
    remote_env = build_sft_env(config, 42, rank=0, world_size=2)
    local_env = build_sft_env(SFTDatasetConfig(path=str(local)), 42, rank=0, world_size=2)
    assert remote_env.source_fingerprint == local_env.source_fingerprint
    assert remote_env.get_samples(1) == local_env.get_samples(1)
    state = remote_env.state_dict()
    local_env.load_state_dict(state)
    assert remote_env.get_samples(3) == local_env.get_samples(3)
    assert credentials == ["/mounted/gcs.json"]
    assert len(streams) == 1 and streams[0].closed


def test_s3_changed_content_is_not_hidden_by_a_size_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_client(monkeypatch, _payload("pass"))
    config = SFTDatasetConfig(path=_URI)
    original = build_sft_env(config, 42)
    state = original.state_dict()
    _install_client(monkeypatch, _payload("stop"))  # same byte count, different content
    changed = build_sft_env(config, 42)
    assert original.source_fingerprint != changed.source_fingerprint
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        changed.load_state_dict(state)


def test_s3_parse_failure_closes_response(monkeypatch: pytest.MonkeyPatch) -> None:
    _, streams = _install_client(monkeypatch, b"\nnot json\n")
    with pytest.raises(ValueError, match=r"s3://example-bucket/obj1k/train.jsonl:2: invalid JSON"):
        build_sft_dataset(SFTDatasetConfig(path=_URI))
    assert len(streams) == 1 and streams[0].closed


def test_s3_media_requires_explicit_local_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Local-only media still needs an explicit root; S3-relative lookup must not find it.

    Retain this existing required-test node ID. Automatic S3 media support changes the default
    lookup, not the explicit local override or the rule against silently using unrelated files.
    """
    image = tmp_path / "frame.png"
    image.write_bytes(b"local media; not decoded by this source")
    payload = json.dumps(
        {
            "messages": [
                {"role": "user", "content": [{"type": "image", "image": image.name}]},
                {"role": "assistant", "content": "a frame"},
            ]
        }
    ).encode()
    _, streams = _install_client(monkeypatch, payload)
    # The object is absent under the JSONL's S3 prefix: do not fall back to a local file.
    with pytest.raises(ValueError, match=r"cannot load image s3://example-bucket/obj1k/frame\.png"):
        build_sft_dataset(SFTDatasetConfig(path=_URI))
    dataset = build_sft_dataset(SFTDatasetConfig(path=_URI, media_root=str(tmp_path)))
    assert dataset[0]["messages"][0]["content"][0]["image"] == str(image)
    assert image.read_bytes() == b"local media; not decoded by this source"
    assert all(stream.closed for stream in streams)
    dataset.close()


@pytest.mark.parametrize("uri", ["s3://", "s3://bucket", "s3://bucket/", "s3://bucket/prefix/", "s3:///file.jsonl"])
def test_s3_config_requires_an_object_uri(uri: str) -> None:
    with pytest.raises(ValueError, match="object URI"):
        SFTDatasetConfig(path=uri).require_source()


def test_s3_config_requires_credentials() -> None:
    with pytest.raises(ValueError, match="credentials path"):
        SFTDatasetConfig(path=_URI, credentials="").require_source()


def _media_row(kind: str, reference: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": [{"type": kind, kind: reference}]},
            {"role": "assistant", "content": "a frame"},
        ]
    }


@pytest.mark.parametrize("kind,extension", [("image", ".png"), ("video", ".mp4")])
@pytest.mark.parametrize("explicit", [False, True])
def test_s3_media_downloads_once_and_preserves_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, extension: str, explicit: bool
) -> None:
    reference = f"media/frame{extension}"
    uri = f"s3://example-bucket/obj1k/{reference}"
    row = _media_row(kind, uri if explicit else reference)
    payload = (json.dumps(row) + "\n") * 2
    data = b"encoded media; HF owns decoding"
    credentials, streams = _install_client(monkeypatch, payload.encode(), {f"obj1k/{reference}": data})
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    config = SFTDatasetConfig(path=_URI, credentials="/mounted/media.json")
    first = build_sft_dataset(config)
    cached = Path(first[0]["messages"][0]["content"][0][kind])
    assert cached.is_relative_to(tmp_path) and cached.suffix == extension
    assert cached.read_bytes() == data
    assert first[1]["messages"][0]["content"][0][kind] == str(cached)
    assert first.rows[0]["messages"][0]["content"][0][kind] == uri
    assert first.media_hashes == {uri: hashlib.sha256(data).hexdigest()}
    assert credentials == ["/mounted/media.json", "/mounted/media.json"]
    assert len(streams) == 2 and all(stream.closed for stream in streams)
    second = build_sft_dataset(config)
    second_cached = Path(second[0]["messages"][0]["content"][0][kind])
    assert second_cached != cached
    assert first.cursor_fingerprint() == second.cursor_fingerprint()
    env = build_sft_env(config, 42)
    state = env.state_dict()
    restored = build_sft_env(config, 42)
    assert restored.load_state_dict(state)
    first.close()
    second.close()
    env.dataset.close()
    restored.dataset.close()
    assert not cached.exists() and not second_cached.exists()
    assert not list(tmp_path.glob("sft-media-*"))


def test_local_jsonl_supports_s3_media_and_s3_media_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    relative = _media_row("image", "frame.png")
    explicit = _media_row("image", "s3://my-bucket/assets/frame.png")
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(relative) + "\n" + json.dumps(explicit))
    _, streams = _install_client(monkeypatch, b"", {"assets/frame.png": b"original image"})
    dataset = build_sft_dataset(
        SFTDatasetConfig(path=str(path), media_root="s3://my-bucket/assets", credentials="/mounted/s3.json")
    )
    assert dataset[0] == dataset[1]
    assert len(streams) == 1 and streams[0].closed
    dataset.close()


def test_s3_media_changed_bytes_refuse_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps(_media_row("image", "frame.png")).encode()
    config = SFTDatasetConfig(path=_URI)
    _install_client(monkeypatch, payload, {"obj1k/frame.png": b"image-a"})
    original = build_sft_env(config, 42)
    state = original.state_dict()
    _install_client(monkeypatch, payload, {"obj1k/frame.png": b"image-b"})
    changed = build_sft_env(config, 42)
    assert original.source_fingerprint != changed.source_fingerprint
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        changed.load_state_dict(state)
    original.dataset.close()
    changed.dataset.close()


def test_s3_and_local_media_cannot_bypass_held_out_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = b"identical media at different locations"
    image = tmp_path / "local.png"
    image.write_bytes(data)
    local = tmp_path / "validation.jsonl"
    local.write_text(json.dumps(_media_row("image", image.name)))
    payload = json.dumps(_media_row("image", "frame.png")).encode()
    _install_client(monkeypatch, payload, {"obj1k/frame.png": data})
    training = build_sft_dataset(SFTDatasetConfig(path=_URI))
    validation = build_sft_dataset(SFTDatasetConfig(path=str(local)))
    assert source_overlap(training, validation)["shared_rows"] == 1
    with pytest.raises(ValueError, match="not held out"):
        require_disjoint_datasets(training, validation)
    training.close()


def test_s3_media_missing_object_names_row_and_cleans_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps(_media_row("image", "present.png")) + "\n" + json.dumps(_media_row("video", "missing.mp4"))
    _, streams = _install_client(monkeypatch, payload.encode(), {"obj1k/present.png": b"image"})
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    with pytest.raises(ValueError, match=r"train.jsonl:2: cannot load video .*missing.mp4"):
        build_sft_dataset(SFTDatasetConfig(path=_URI))
    assert all(stream.closed for stream in streams)
    assert not list(tmp_path.glob("sft-media-*"))


@pytest.mark.parametrize("failure", ["parse", "identity"])
def test_s3_media_setup_failure_removes_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    row = _media_row("image", "frame.png")
    if failure == "identity":
        row["meta"] = {"value": float("nan")}
    payload = json.dumps(row) + ("\nnot json" if failure == "parse" else "")
    _, streams = _install_client(monkeypatch, payload.encode(), {"obj1k/frame.png": b"image"})
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    with pytest.raises(ValueError if failure == "parse" else TypeError):
        build_sft_dataset(SFTDatasetConfig(path=_URI))
    assert all(stream.closed for stream in streams)
    assert not list(tmp_path.glob("sft-media-*"))


def test_s3_media_partial_download_closes_body_and_removes_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeS3Client()
    raw = io.BytesIO(b"short image")
    body = StreamingBody(raw, len(raw.getvalue()) + 1)
    monkeypatch.setattr(client, "get_object", lambda **kwargs: {"Body": body})
    monkeypatch.setattr(object_store, "build_s3_client", lambda credentials: client)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    local = tmp_path / "train.jsonl"
    local.write_text(json.dumps(_media_row("image", "s3://bucket/truncated.png")))
    with pytest.raises(ValueError, match="cannot load image") as error:
        build_sft_dataset(SFTDatasetConfig(path=str(local)))
    assert isinstance(error.value.__cause__, IncompleteReadError)
    assert raw.closed and not list(tmp_path.glob("sft-media-*"))


def test_s3_media_cache_is_removed_when_dataset_is_collected(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps(_media_row("image", "frame.png")).encode()
    _install_client(monkeypatch, payload, {"obj1k/frame.png": b"image"})
    dataset = build_sft_dataset(SFTDatasetConfig(path=_URI))
    path = Path(dataset[0]["messages"][0]["content"][0]["image"])
    assert path.exists()
    del dataset
    gc.collect()
    assert not path.exists()


@pytest.mark.parametrize("uri", ["s3://", "s3://bucket", "s3://bucket/", "s3:///frame.png", "https://host/frame.png"])
def test_invalid_s3_media_uri_is_refused(uri: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sample-7: image requires"):
        normalize_row(_media_row("image", uri), tmp_path, label="sample-7")


def test_s3_factory_media_is_materialized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Source:
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> dict[str, Any]:
            assert index == 0
            return _media_row("image", "frame.png")

        def cursor_fingerprint(self) -> str:
            return hashlib.sha256(b"immutable source including frame.png").hexdigest()

    _, streams = _install_client(monkeypatch, b"", {"assets/frame.png": b"image"})
    monkeypatch.setattr(sft, "build_custom_dataset", lambda factory, kwargs: Source())
    config = SFTDatasetConfig(factory="example.source", media_root="s3://bucket/assets")
    dataset = build_sft_dataset(config)
    assert not streams, "factory media remains lazy"
    first = dataset[0]
    assert Path(first["messages"][0]["content"][0]["image"]).read_bytes() == b"image"
    assert dataset[0] == first
    assert len(streams) == 1 and streams[0].closed
    restored = build_sft_dataset(config)
    assert restored.cursor_fingerprint() == dataset.cursor_fingerprint()
    dataset.close()
    restored.close()


@pytest.mark.parametrize(
    "interruption",
    [
        lambda: __import__("botocore.exceptions", fromlist=["ReadTimeoutError"]).ReadTimeoutError(
            endpoint_url="https://storage.googleapis.com"
        ),
        lambda: __import__("botocore.exceptions", fromlist=["ResponseStreamingError"]).ResponseStreamingError(
            error=OSError("connection reset by peer")
        ),
    ],
    ids=["read_timeout", "response_streaming_error"],
)
def test_s3_body_read_resumes_by_byte_range(monkeypatch: pytest.MonkeyPatch, interruption: Any) -> None:
    """A response stream that stalls (``ReadTimeoutError``) or breaks (``ResponseStreamingError``, botocore's wrapper
    of a urllib3 reset/incomplete read mid-body) part-way is resumed from the received offset, not restarted or
    failed."""
    payload = _payload()
    client = FakeS3Client()
    client.plant("obj1k/train.jsonl", payload)
    ranges: list[str | None] = []
    bodies: list[io.BytesIO] = []
    get_object = client.get_object

    class Stalling(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            if self.tell() >= 20:
                raise interruption()
            return super().read(20 - self.tell() if size < 0 else min(size, 20 - self.tell()))

    def get(**kwargs: Any) -> dict[str, Any]:
        ranges.append(kwargs.get("Range"))
        result = get_object(**kwargs)
        raw = Stalling(result["Body"].read()) if len(ranges) == 1 else result["Body"]
        bodies.append(raw)
        result["Body"] = StreamingBody(raw, result["ContentLength"])
        return result

    monkeypatch.setattr(client, "get_object", get)
    monkeypatch.setattr(object_store, "build_s3_client", lambda path: client)
    remote = build_sft_dataset(SFTDatasetConfig(path=_URI))
    assert ranges == [None, "bytes=20-"]
    assert all(body.closed for body in bodies)
    assert [row["messages"][0]["content"] for row in remote.rows] == [str(i) for i in range(4)]


def test_s3_resumed_read_refuses_an_object_replaced_during_the_stall(monkeypatch: pytest.MonkeyPatch) -> None:
    """A same-size replacement of the object between the stall and the resumed range must not be spliced into a
    plausible JSONL: the resume is pinned to the first response's ETag and refused when it changed."""
    from botocore.exceptions import ReadTimeoutError

    client = FakeS3Client()
    client.plant("obj1k/train.jsonl", _payload("pass"))
    requests: list[dict[str, Any]] = []
    get_object = client.get_object

    class Stalling(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            if self.tell() >= 20:
                raise ReadTimeoutError(endpoint_url="https://storage.googleapis.com")
            return super().read(20 - self.tell() if size < 0 else min(size, 20 - self.tell()))

    def get(**kwargs: Any) -> dict[str, Any]:
        requests.append(dict(kwargs))
        if len(requests) == 2:
            client.plant("obj1k/train.jsonl", _payload("stop"))  # same byte count, different content, new ETag
        result = get_object(**kwargs)
        raw = Stalling(result["Body"].read()) if len(requests) == 1 else result["Body"]
        result["Body"] = StreamingBody(raw, result["ContentLength"])
        return result

    monkeypatch.setattr(client, "get_object", get)
    monkeypatch.setattr(object_store, "build_s3_client", lambda path: client)
    with pytest.raises(OSError, match="object changed during the download"):
        build_sft_dataset(SFTDatasetConfig(path=_URI))
    first_etag = client.head_object(Bucket="example-bucket", Key="obj1k/train.jsonl")["ETag"]
    assert requests[1]["Range"] == "bytes=20-" and requests[1]["IfMatch"] and requests[1]["IfMatch"] != first_etag

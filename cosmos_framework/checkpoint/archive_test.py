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

"""CPU tests for the checkpoint archive: the copy goes through easy_io, the marker is written last with the
destination identity and the file inventory, and the marker readers accept exactly the protocol marker."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_framework.checkpoint import archive

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _credentials(tmp_path: Path) -> str:
    path = tmp_path / "creds.json"
    path.write_text(json.dumps({"endpoint_url": "https://storage.googleapis.com", "aws_access_key_id": "k"}))
    return str(path)


def _checkpoint(tmp_path: Path) -> Path:
    directory = tmp_path / "checkpoints" / "iter_000000004"
    (directory / "model").mkdir(parents=True)
    (directory / "model" / ".metadata").write_bytes(b"meta")
    (directory / "model" / "__0_0.distcp").write_bytes(b"x" * 100)
    (directory / "trainer.pt").write_bytes(b"t" * 10)
    return directory


def test_destination_identity_is_non_secret_and_endpoint_bound(tmp_path: Path) -> None:
    identity = archive.destination_identity("bucket", "/proj/run/checkpoints/", _credentials(tmp_path))
    assert identity == {
        "kind": "object_store",
        "endpoint_authority": "storage.googleapis.com",
        "bucket": "bucket",
        "prefix": "proj/run/checkpoints",
    }
    with pytest.raises(ValueError, match="bucket and a prefix"):
        archive.destination_identity("", "p", _credentials(tmp_path))


def test_upload_copies_the_directory_then_writes_the_marker_last(tmp_path: Path, monkeypatch) -> None:
    directory = _checkpoint(tmp_path)
    remote_root = tmp_path / "remote"
    order: list[str] = []

    def fake_copyfile(src, dst, backend_key=None):
        # One PUT per object, each replacing whatever is there (a retry must repair the remote copy).
        assert backend_key == "fake-key" and dst.startswith("s3://bucket/proj/run/checkpoints/iter_000000004/")
        assert not str(src).endswith(archive.MARKER_NAME)  # the marker is not part of the upload
        relative = dst[len("s3://bucket/proj/run/checkpoints/iter_000000004/") :]
        order.append(relative)
        target = remote_root / "iter_000000004" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)

    monkeypatch.setattr(archive, "_upload_file", fake_copyfile)
    monkeypatch.setattr(archive, "archive_backend_key", lambda credentials: "fake-key")
    result = archive.upload_checkpoint_dir(
        str(directory),
        bucket="bucket",
        prefix="proj/run/checkpoints/iter_000000004",
        credentials=_credentials(tmp_path),
    )
    assert sorted(order) == ["model/.metadata", "model/__0_0.distcp", "trainer.pt"]
    # A retry (an interrupted upload, or a re-archive after the checkpoint was rewritten) replaces every object
    # instead of failing on the existing destination, and the marker is rewritten last.
    (directory / "trainer.pt").write_bytes(b"u" * 10)
    archive.upload_checkpoint_dir(
        str(directory),
        bucket="bucket",
        prefix="proj/run/checkpoints/iter_000000004",
        credentials=_credentials(tmp_path),
    )
    assert (remote_root / "iter_000000004" / "trainer.pt").read_bytes() == b"u" * 10
    assert len(order) == 6
    marker = archive.read_upload_marker(str(directory))
    assert marker is not None and marker.destination == result["destination"]
    assert marker.files == {
        "model/.metadata": {"size": 4, "sha256": None},
        "model/__0_0.distcp": {"size": 100, "sha256": None},
        "trainer.pt": {"size": 10, "sha256": None},
    }
    assert archive.upload_marker_covers(str(directory), marker.destination)
    assert not archive.upload_marker_covers(str(directory), {**marker.destination, "bucket": "other"})
    # The marker file itself is excluded from the inventory and the raw JSON follows the v1 protocol.
    raw = json.loads((directory / archive.MARKER_NAME).read_text())
    assert raw["protocol"] == archive.MARKER_PROTOCOL and set(raw) == {
        "protocol",
        "destination",
        "files",
        "manifest_sha256",
    }
    # Pruned optimizer state after the archive does not break coverage; a grown file does.
    (directory / "trainer.pt").write_bytes(b"t" * 11)
    assert not archive.upload_marker_covers(str(directory), marker.destination)


def test_hashed_inventory_and_marker_readers(tmp_path: Path, monkeypatch) -> None:
    directory = _checkpoint(tmp_path)
    monkeypatch.setattr(archive, "_upload_file", lambda src, dst, backend_key=None: None)
    monkeypatch.setattr(archive, "archive_backend_key", lambda credentials: None)
    result = archive.upload_checkpoint_dir(
        str(directory), bucket="b", prefix="p/iter_000000004", credentials=_credentials(tmp_path), hash_files=True
    )
    digest = result["files"]["trainer.pt"]["sha256"]
    assert digest == archive.file_sha256(str(directory / "trainer.pt")) and len(digest) == 64
    # A legacy one-line marker or a foreign JSON object is not a protocol marker.
    (directory / archive.MARKER_NAME).write_text("done\n")
    assert archive.read_upload_marker(str(directory)) is None
    (directory / archive.MARKER_NAME).write_text(json.dumps({"protocol": "other", "x": 1}))
    assert archive.read_upload_marker(str(directory)) is None
    assert archive.read_upload_marker(str(tmp_path / "absent")) is None


def test_upload_of_a_missing_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        archive.upload_checkpoint_dir(
            str(tmp_path / "nope"), bucket="b", prefix="p", credentials=_credentials(tmp_path)
        )


def test_a_marker_covers_only_the_bytes_it_was_written_for_and_can_be_invalidated(tmp_path: Path) -> None:
    """A checkpoint directory rewritten in place (a fallback resume re-saving the same iteration) must not keep the
    marker of its previous bytes: coverage fails as soon as the inventory or a size changed, and the callback drops the
    marker before the rewrite for the case where every size stays the same."""
    directory = _checkpoint(tmp_path)
    files = {
        relative: {"size": size, "sha256": None} for relative, size in archive.payload_inventory(str(directory)).items()
    }
    archive.write_upload_marker(
        str(directory), destination={"kind": "object_store", "bucket": "b", "prefix": "p"}, files=files
    )
    assert archive.upload_marker_covers(str(directory))
    (directory / "optim").mkdir()
    (directory / "optim" / "__0_0.distcp").write_bytes(b"o" * 8)  # the rewrite added a component
    assert not archive.upload_marker_covers(str(directory))
    assert archive.invalidate_upload_marker(str(directory)) and archive.read_upload_marker(str(directory)) is None
    assert not archive.invalidate_upload_marker(str(directory))
    # A hashed artifact publication (posttrain's) records its manifest digest in the same marker.
    digest = "a" * 64
    archive.write_upload_marker(
        str(directory),
        destination={"kind": "object_store", "bucket": "b", "prefix": "p"},
        files={},
        manifest_sha256=digest,
    )
    marker = archive.read_upload_marker(str(directory))
    assert marker is not None and marker.manifest_sha256 == digest


def test_files_are_streamed_from_disk_through_the_backend_client_not_read_into_memory(
    tmp_path: Path, monkeypatch
) -> None:
    """Both object-store backends own a client that uploads from a path; the generic copy (a whole-file read) is
    only the fallback for a backend without one."""
    source = tmp_path / "optim.distcp"
    source.write_bytes(b"o" * 64)
    calls: list[tuple] = []

    class _MscLike:
        _storage_client = SimpleNamespace(
            upload_file=lambda remote_path, local_path: calls.append(("msc", remote_path, local_path))
        )

        def _translate_filepath(self, filepath, translate_url=True):
            return str(filepath).replace("s3://", "")

    class _Boto3Like:
        _client = SimpleNamespace(put=lambda obj, filepath: calls.append(("boto3", filepath, obj)))

        def _map_path(self, filepath):
            return str(filepath)

        def _format_path(self, filepath):
            return str(filepath).replace("s3://", "")

    class _Other:
        pass

    backends = {"msc": _MscLike(), "boto3": _Boto3Like(), "other": _Other()}
    monkeypatch.setattr(archive.easy_io, "get_file_backend", lambda uri, backend_key=None: backends[backend_key])
    monkeypatch.setattr(
        archive.easy_io, "copyfile_from_local", lambda src, dst, backend_key=None: calls.append(("copy", dst, src))
    )
    archive._upload_file(str(source), "s3://bucket/p/optim.distcp", "msc")
    archive._upload_file(str(source), "s3://bucket/p/optim.distcp", "boto3")
    archive._upload_file(str(source), "s3://bucket/p/optim.distcp", "other")
    assert calls == [
        ("msc", "bucket/p/optim.distcp", str(source)),
        ("boto3", "bucket/p/optim.distcp", str(source)),
        ("copy", "s3://bucket/p/optim.distcp", str(source)),
    ]


def test_the_marker_write_tolerates_only_an_unsupported_directory_fsync(tmp_path: Path, monkeypatch) -> None:
    """A strict publisher (posttrain's marker writer) must see a real failure of the directory fsync (EIO); a
    filesystem that merely does not support fsync on directories (EINVAL / ENOTSUP) is not a failure."""
    import errno
    import os

    real_fsync = os.fsync
    failures: list[int] = []

    def fsync(fd: int) -> None:
        if os.fstat(fd).st_mode & 0o040000 and failures:  # a directory descriptor
            raise OSError(failures.pop(), "fsync")
        real_fsync(fd)

    monkeypatch.setattr(archive.os, "fsync", fsync)
    directory = tmp_path / "iter_000000001"
    directory.mkdir()
    destination = {"kind": "object_store", "bucket": "b", "prefix": "p"}
    failures.append(errno.EINVAL)
    assert archive.write_upload_marker(str(directory), destination=destination, files={}).endswith(archive.MARKER_NAME)
    failures.append(errno.EIO)
    with pytest.raises(OSError):
        archive.write_upload_marker(str(directory), destination=destination, files={})
    assert archive.read_upload_marker(str(directory)) is not None, "the first, successful marker is still there"

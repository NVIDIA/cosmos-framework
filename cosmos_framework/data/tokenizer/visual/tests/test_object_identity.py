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

"""Tests for tokenizer run-wide object-version identities."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from cosmos_framework.data.tokenizer.visual.object_identity import (
    OBJECT_IDENTITY_MANIFEST_ID_ENV,
    OBJECT_IDENTITY_MANIFEST_ROOT_ENV,
    OBJECT_IDENTITY_REQUIRE_FINALIZED_ENV,
    OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV,
    OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV,
    FinalizedObjectIdentityError,
    ObjectIdentity,
    ObjectIdentitySnapshot,
    PinnedObjectIdentityManifest,
    clear_process_object_identity_manifests,
    get_configured_object_identity_manifest,
)

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


@pytest.fixture(autouse=True)
def clear_manifest_environment() -> Iterator[None]:
    """Isolate process handles and manifest environment variables."""
    previous_root = os.environ.get(OBJECT_IDENTITY_MANIFEST_ROOT_ENV)
    previous_id = os.environ.get(OBJECT_IDENTITY_MANIFEST_ID_ENV)
    previous_require_finalized = os.environ.get(OBJECT_IDENTITY_REQUIRE_FINALIZED_ENV)
    previous_snapshot_entry_count = os.environ.get(OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV)
    previous_snapshot_sha256 = os.environ.get(OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV)
    os.environ.pop(OBJECT_IDENTITY_MANIFEST_ROOT_ENV, None)
    os.environ.pop(OBJECT_IDENTITY_MANIFEST_ID_ENV, None)
    os.environ.pop(OBJECT_IDENTITY_REQUIRE_FINALIZED_ENV, None)
    os.environ.pop(OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV, None)
    os.environ.pop(OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV, None)
    clear_process_object_identity_manifests()
    yield
    clear_process_object_identity_manifests()
    if previous_root is None:
        os.environ.pop(OBJECT_IDENTITY_MANIFEST_ROOT_ENV, None)
    else:
        os.environ[OBJECT_IDENTITY_MANIFEST_ROOT_ENV] = previous_root
    if previous_id is None:
        os.environ.pop(OBJECT_IDENTITY_MANIFEST_ID_ENV, None)
    else:
        os.environ[OBJECT_IDENTITY_MANIFEST_ID_ENV] = previous_id
    if previous_require_finalized is None:
        os.environ.pop(OBJECT_IDENTITY_REQUIRE_FINALIZED_ENV, None)
    else:
        os.environ[OBJECT_IDENTITY_REQUIRE_FINALIZED_ENV] = previous_require_finalized
    if previous_snapshot_entry_count is None:
        os.environ.pop(OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV, None)
    else:
        os.environ[OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV] = previous_snapshot_entry_count
    if previous_snapshot_sha256 is None:
        os.environ.pop(OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV, None)
    else:
        os.environ[OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV] = previous_snapshot_sha256


def test_manifest_pins_first_version_without_raw_path(tmp_path: Path) -> None:
    """The first atomic writer must win without persisting a raw object path."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    object_path = "private-bucket/sensitive/source/000001.tar"
    first = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    replacement = ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102")

    assert manifest.pin(object_path, first) == first
    assert manifest.pin(object_path, replacement) == first
    assert manifest.get(object_path) == first
    assert object_path.encode("utf-8") not in b"".join(path.read_bytes() for path in root.rglob("*.json"))


def test_manifest_concurrent_pin_has_one_complete_winner(tmp_path: Path) -> None:
    """Concurrent workers must observe one complete immutable entry."""
    root = tmp_path / "manifest"
    object_path = "bucket/source/000001.tar"
    candidates = [
        ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101"),
        ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102"),
    ]

    def pin(identity: ObjectIdentity) -> ObjectIdentity:
        return PinnedObjectIdentityManifest(root).pin(object_path, identity)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(pin, candidates))

    assert results[0] == results[1]
    assert results[0] in candidates
    assert PinnedObjectIdentityManifest(root).get(object_path) == results[0]


def test_manifest_entry_read_retries_transient_short_lustre_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A transient post-publication short read must not abort a shared manifest pin."""
    import cosmos_framework.data.tokenizer.visual.object_identity as object_identity_module

    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    original_read = object_identity_module.os.read
    short_read_injected = False

    def read_once_short(descriptor: int, size: int) -> bytes:
        nonlocal short_read_injected
        if not short_read_injected:
            short_read_injected = True
            return b""
        return original_read(descriptor, size)

    monkeypatch.setattr(object_identity_module.os, "read", read_once_short)

    assert manifest.pin("bucket/source/000001.tar", identity) == identity
    assert short_read_injected


def test_configured_manifest_reuses_stable_id(tmp_path: Path) -> None:
    """Independent process handles must identify the same persisted manifest."""
    root = tmp_path / "manifest"
    os.environ[OBJECT_IDENTITY_MANIFEST_ROOT_ENV] = str(root)

    first = get_configured_object_identity_manifest()
    assert first is not None
    first_id = first.manifest_id
    assert os.environ[OBJECT_IDENTITY_MANIFEST_ID_ENV] == first_id

    clear_process_object_identity_manifests()
    second = get_configured_object_identity_manifest()
    assert second is not None
    assert second.manifest_id == first_id


def test_configured_manifest_rejects_expected_id_mismatch(tmp_path: Path) -> None:
    """A worker must not silently attach to a different run manifest directory."""
    root = tmp_path / "manifest"
    persisted = PinnedObjectIdentityManifest(root)
    os.environ[OBJECT_IDENTITY_MANIFEST_ROOT_ENV] = str(root)
    os.environ[OBJECT_IDENTITY_MANIFEST_ID_ENV] = "0" * 32

    with pytest.raises(RuntimeError, match="expected run manifest"):
        get_configured_object_identity_manifest()

    assert persisted.manifest_id != "0" * 32


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("content_length", True),
        ("content_length", -1),
        ("etag", ""),
        ("version_id", ""),
        ("version_id", None),
    ],
)
def test_manifest_rejects_invalid_identity_fields(tmp_path: Path, field: str, value: object) -> None:
    """Persisted identities must not use coercive scalar validation."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    values: dict[str, object] = {
        "content_length": 8,
        "etag": '"etag-v1"',
        "version_id": "101",
    }
    values[field] = value

    with pytest.raises(RuntimeError, match=field):
        manifest.pin("bucket/source/000001.tar", ObjectIdentity(**values))


def test_manifest_rejects_non_private_root(tmp_path: Path) -> None:
    """A shared manifest must not expose object-version metadata to other users."""
    root = tmp_path / "manifest"
    root.mkdir(mode=0o755)
    root.chmod(0o755)

    with pytest.raises(RuntimeError, match="private"):
        PinnedObjectIdentityManifest(root)


def test_manifest_rejects_mutated_entry(tmp_path: Path) -> None:
    """Malformed or overwritten entry content must fail closed."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    object_path = "bucket/source/000001.tar"
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    manifest.pin(object_path, identity)
    entry_path = next((root / "entries").rglob("*.json"))
    payload = json.loads(entry_path.read_text(encoding="utf-8"))
    payload["content_length"] = "8"
    entry_path.write_text(json.dumps(payload), encoding="utf-8")

    clear_process_object_identity_manifests()
    with pytest.raises(RuntimeError, match="content_length"):
        PinnedObjectIdentityManifest(root).get(object_path)


def test_checkpoint_snapshot_rejects_deleted_and_repinned_entry(tmp_path: Path) -> None:
    """A stable manifest ID must not hide deletion and replacement of a checkpointed entry."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    object_path = "bucket/source/000001.tar"
    first = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    replacement = ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102")
    manifest.pin(object_path, first)
    snapshot = manifest.create_snapshot()

    entry_path = next((root / "entries").rglob("*.json"))
    entry_path.unlink()
    clear_process_object_identity_manifests()
    replacement_manifest = PinnedObjectIdentityManifest(root)
    assert replacement_manifest.manifest_id == manifest.manifest_id
    assert replacement_manifest.pin(object_path, replacement) == replacement

    with pytest.raises(RuntimeError, match="entry content changed"):
        replacement_manifest.validate_snapshot(snapshot)


def test_checkpoint_snapshot_allows_later_append_only_entries(tmp_path: Path) -> None:
    """A checkpoint snapshot binds its saved set without rejecting later legitimate pins."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    first = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    second = ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102")
    manifest.pin("bucket/source/000001.tar", first)
    snapshot = manifest.create_snapshot()
    manifest.pin("bucket/source/000002.tar", second)

    manifest.validate_snapshot(snapshot)
    snapshot_path = root / "snapshots" / f"{snapshot.content_sha256}.bin"
    assert snapshot.entry_count == 1
    assert snapshot_path.stat().st_mode & 0o077 == 0


def test_configured_snapshot_validates_checkpoint_entries_lazily(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Resume startup must read the compact index, then verify only entries selected by a worker."""
    import cosmos_framework.data.tokenizer.visual.object_identity as object_identity_module

    root = tmp_path / "manifest"
    writer = PinnedObjectIdentityManifest(root)
    first_path = "bucket/source/000001.tar"
    second_path = "bucket/source/000002.tar"
    first = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    second = ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102")
    writer.pin(first_path, first)
    snapshot = writer.create_snapshot()
    writer.pin(second_path, second)
    entry_reads: list[Path] = []
    original_read = object_identity_module._read_bounded_bytes

    def counting_read(path: Path) -> bytes:
        if path.parent.parent == writer.entries_root:
            entry_reads.append(path)
        return original_read(path)

    monkeypatch.setattr(object_identity_module, "_read_bounded_bytes", counting_read)
    monkeypatch.setenv(OBJECT_IDENTITY_MANIFEST_ROOT_ENV, str(root))
    monkeypatch.setenv(OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV, str(snapshot.entry_count))
    monkeypatch.setenv(OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV, snapshot.content_sha256)
    clear_process_object_identity_manifests()

    manifest = get_configured_object_identity_manifest()

    assert manifest is not None
    assert entry_reads == []
    assert manifest.get(first_path) == first
    assert len(entry_reads) == 1
    assert manifest.get(first_path) == first
    assert len(entry_reads) == 1
    assert manifest.get(second_path) == second
    assert len(entry_reads) == 2


def test_configured_snapshot_rejects_changed_entry_when_first_accessed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Lazy resume validation must defer I/O without accepting changed checkpoint-bound bytes."""
    root = tmp_path / "manifest"
    writer = PinnedObjectIdentityManifest(root)
    object_path = "bucket/source/000001.tar"
    writer.pin(object_path, ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101"))
    snapshot = writer.create_snapshot()
    entry_path = next(writer.entries_root.rglob("*.json"))
    entry_path.unlink()
    PinnedObjectIdentityManifest(root).pin(
        object_path,
        ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102"),
    )
    monkeypatch.setenv(OBJECT_IDENTITY_MANIFEST_ROOT_ENV, str(root))
    monkeypatch.setenv(OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV, str(snapshot.entry_count))
    monkeypatch.setenv(OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV, snapshot.content_sha256)
    clear_process_object_identity_manifests()

    manifest = get_configured_object_identity_manifest()

    assert manifest is not None
    with pytest.raises(RuntimeError, match="checkpoint entry content changed"):
        manifest.get(object_path)


def test_checkpoint_snapshot_waits_for_inflight_pin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The snapshot boundary must include a pin that already owns the shared writer lock."""
    import cosmos_framework.data.tokenizer.visual.object_identity as object_identity_module

    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    pin_entered = threading.Event()
    release_pin = threading.Event()
    snapshot_finished = threading.Event()
    original_publish = object_identity_module._publish_json_once

    def blocking_publish(path: Path, payload: dict[str, object]) -> None:
        if path.parent.parent == manifest.entries_root:
            pin_entered.set()
            assert release_pin.wait(timeout=5)
        original_publish(path, payload)

    monkeypatch.setattr(object_identity_module, "_publish_json_once", blocking_publish)

    def create_snapshot() -> object:
        snapshot = manifest.create_snapshot()
        snapshot_finished.set()
        return snapshot

    with ThreadPoolExecutor(max_workers=2) as executor:
        pin_future = executor.submit(manifest.pin, "bucket/source/000001.tar", identity)
        assert pin_entered.wait(timeout=5)
        snapshot_future = executor.submit(create_snapshot)
        assert not snapshot_finished.wait(timeout=0.05)
        release_pin.set()
        assert pin_future.result(timeout=5) == identity
        snapshot = snapshot_future.result(timeout=5)

    assert isinstance(snapshot, object_identity_module.ObjectIdentitySnapshot)
    assert snapshot.entry_count == 1


def test_successor_snapshot_keeps_parent_validation_and_creation_atomic(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A cooperative pin cannot enter between parent validation and successor creation."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    first = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    second = ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102")
    manifest.pin("bucket/source/000001.tar", first)
    parent = manifest.create_snapshot()
    parent_validated = threading.Event()
    release_successor = threading.Event()
    pin_finished = threading.Event()
    original_validate = manifest._validated_snapshot_path

    def blocking_validate(snapshot: ObjectIdentitySnapshot) -> Path:
        result = original_validate(snapshot)
        if snapshot == parent:
            parent_validated.set()
            assert release_successor.wait(timeout=5)
        return result

    monkeypatch.setattr(manifest, "_validated_snapshot_path", blocking_validate)

    def pin_second() -> ObjectIdentity:
        result = manifest.pin("bucket/source/000002.tar", second)
        pin_finished.set()
        return result

    with ThreadPoolExecutor(max_workers=2) as executor:
        successor_future = executor.submit(manifest.create_successor_snapshot, parent)
        assert parent_validated.wait(timeout=5)
        pin_future = executor.submit(pin_second)
        assert not pin_finished.wait(timeout=0.05)
        release_successor.set()
        successor = successor_future.result(timeout=5)
        assert pin_future.result(timeout=5) == second

    assert successor.entry_count == 1
    manifest.validate_snapshot(successor)


def test_successor_snapshot_reads_only_new_entries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Successor checkpointing must consume journals without reopening entry files."""
    import cosmos_framework.data.tokenizer.visual.object_identity as object_identity_module

    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    for index in range(20):
        manifest.pin(f"bucket/source/parent-{index:06d}.tar", identity)
    parent = manifest.create_snapshot()

    for index in range(3):
        manifest.pin(f"bucket/source/new-{index:06d}.tar", identity)
    original_read = object_identity_module._read_bounded_bytes
    read_entry_paths: list[Path] = []

    def counting_read(path: Path) -> bytes:
        if path.parent.parent == manifest.entries_root:
            read_entry_paths.append(path)
        return original_read(path)

    monkeypatch.setattr(object_identity_module, "_read_bounded_bytes", counting_read)

    successor = manifest.create_successor_snapshot(parent)

    assert successor.entry_count == 23
    assert read_entry_paths == []
    monkeypatch.setattr(object_identity_module, "_read_bounded_bytes", original_read)
    manifest.validate_snapshot(successor)


def test_initial_snapshot_reads_complete_journal_without_reopening_entries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A new-format manifest must build its first snapshot from sequential journals."""
    import cosmos_framework.data.tokenizer.visual.object_identity as object_identity_module

    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    for index in range(20):
        manifest.pin(f"bucket/source/{index:06d}.tar", identity)
    original_read = object_identity_module._read_bounded_bytes
    read_entry_paths: list[Path] = []

    def counting_read(path: Path) -> bytes:
        if path.parent.parent == manifest.entries_root:
            read_entry_paths.append(path)
        return original_read(path)

    monkeypatch.setattr(object_identity_module, "_read_bounded_bytes", counting_read)

    snapshot = manifest.create_snapshot()

    assert snapshot.entry_count == 20
    assert read_entry_paths == []


def test_journaled_manifest_requires_explicit_journal_format(tmp_path: Path) -> None:
    """A v2 manifest must never silently treat incomplete journal metadata as authoritative."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    manifest.close()
    metadata_path = root / "manifest.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    del metadata["journal_format"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(RuntimeError, match="missing its journal format"):
        PinnedObjectIdentityManifest(root)


def test_previous_journal_format_uses_initial_full_scan_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A v2 manifest created before checksummed journals must not trust its old journal as complete."""
    root = tmp_path / "manifest"
    writer = PinnedObjectIdentityManifest(root)
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    for index in range(3):
        writer.pin(f"bucket/source/{index:06d}.tar", identity)
    writer.close()
    metadata_path = root / "manifest.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["journal_format"] = "cosmos3_tokenizer_object_identity_journal_v1"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    manifest = PinnedObjectIdentityManifest(root)
    original_snapshot_record = manifest._snapshot_record
    read_entry_paths: list[Path] = []

    def counting_snapshot_record(entry_path: Path) -> bytes:
        read_entry_paths.append(entry_path)
        return original_snapshot_record(entry_path)

    monkeypatch.setattr(manifest, "_snapshot_record", counting_snapshot_record)

    snapshot = manifest.create_snapshot()

    assert snapshot.entry_count == 3
    assert len(read_entry_paths) == 3


def test_snapshot_rejects_partial_journal_record(tmp_path: Path) -> None:
    """A torn journal append must fail closed instead of silently dropping an entry."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    manifest.pin("bucket/source/000001.tar", identity)
    journal_path = next((root / "journals").glob("*.bin"))
    with journal_path.open("ab") as file:
        file.write(b"torn")

    with pytest.raises(RuntimeError, match="invalid fixed-record size"):
        manifest.create_snapshot()


def test_snapshot_rejects_aligned_journal_record_corruption(tmp_path: Path) -> None:
    """A same-size journal mutation must fail before corrupt bytes reach a checkpoint."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    manifest.pin("bucket/source/000001.tar", identity)
    journal_path = next((root / "journals").glob("*.bin"))
    journal_bytes = bytearray(journal_path.read_bytes())
    journal_bytes[64 + 40] ^= 0x01
    journal_path.write_bytes(journal_bytes)

    with pytest.raises(RuntimeError, match="record checksum mismatch"):
        manifest.create_snapshot()


def test_snapshot_rejects_complete_journal_record_truncation(tmp_path: Path) -> None:
    """The committed record count must detect loss of an aligned final record."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    manifest.pin("bucket/source/000001.tar", identity)
    manifest.pin("bucket/source/000002.tar", identity)
    journal_path = next((root / "journals").glob("*.bin"))
    original_size = journal_path.stat().st_size
    with journal_path.open("r+b") as file:
        file.truncate(original_size - 96)

    with pytest.raises(RuntimeError, match="committed record count"):
        manifest.create_snapshot()


def test_legacy_manifest_first_snapshot_keeps_full_scan_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A pre-journal manifest must still bind every pre-existing entry on its first snapshot."""
    root = tmp_path / "manifest"
    writer = PinnedObjectIdentityManifest(root)
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    for index in range(3):
        writer.pin(f"bucket/source/{index:06d}.tar", identity)
    writer.close()
    metadata_path = root / "manifest.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["format"] = "cosmos3_tokenizer_object_identity_manifest_v1"
    del metadata["journal_format"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    manifest = PinnedObjectIdentityManifest(root)
    original_snapshot_record = manifest._snapshot_record
    read_entry_paths: list[Path] = []

    def counting_snapshot_record(entry_path: Path) -> bytes:
        read_entry_paths.append(entry_path)
        return original_snapshot_record(entry_path)

    monkeypatch.setattr(manifest, "_snapshot_record", counting_snapshot_record)

    snapshot = manifest.create_snapshot()

    assert snapshot.entry_count == 3
    assert len(read_entry_paths) == 3


def test_legacy_successor_snapshots_only_parent_and_entries_accessed_after_resume(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A resumed legacy run must journal reused surplus entries before its next checkpoint."""
    import cosmos_framework.data.tokenizer.visual.object_identity as object_identity_module

    root = tmp_path / "manifest"
    writer = PinnedObjectIdentityManifest(root)
    parent_path = "bucket/source/parent.tar"
    surplus_path = "bucket/source/surplus-from-failed-attempt.tar"
    parent_identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    surplus_identity = ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102")
    writer.pin(parent_path, parent_identity)
    parent = writer.create_snapshot()
    writer.pin(surplus_path, surplus_identity)
    writer.close()
    for journal_path in (root / "journals").glob("*.bin"):
        journal_path.unlink()
    metadata_path = root / "manifest.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["format"] = "cosmos3_tokenizer_object_identity_manifest_v1"
    del metadata["journal_format"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    resumed = PinnedObjectIdentityManifest(root)
    resumed.configure_lazy_snapshot_validation(parent)
    assert resumed.get(surplus_path) == surplus_identity
    original_read = object_identity_module._read_bounded_bytes
    read_entry_paths: list[Path] = []

    def counting_read(path: Path) -> bytes:
        if path.parent.parent == resumed.entries_root:
            read_entry_paths.append(path)
        return original_read(path)

    monkeypatch.setattr(object_identity_module, "_read_bounded_bytes", counting_read)

    successor = resumed.create_successor_snapshot(parent)

    assert successor.entry_count == 2
    assert read_entry_paths == []


def test_successor_snapshot_preserves_parent_digest_after_replacement(tmp_path: Path) -> None:
    """Incremental snapshotting must never re-bless changed bytes at a checkpoint-bound path."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    object_path = "bucket/source/000001.tar"
    manifest.pin(object_path, ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101"))
    parent = manifest.create_snapshot()

    entry_path = next((root / "entries").rglob("*.json"))
    entry_path.unlink()
    PinnedObjectIdentityManifest(root).pin(
        object_path,
        ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102"),
    )
    successor = manifest.create_successor_snapshot(parent)

    with pytest.raises(RuntimeError, match="entry content changed"):
        manifest.validate_snapshot(successor)


def test_finalized_manifest_reuses_existing_entries_and_rejects_new_paths(tmp_path: Path) -> None:
    """Finalization must make the complete path set immutable."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    first_path = "bucket/source/000001.tar"
    first = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    second = ObjectIdentity(content_length=12, etag='"etag-v2"', version_id="102")
    manifest.pin(first_path, first)

    finalized = manifest.finalize()

    assert finalized.entry_count == 1
    assert manifest.is_finalized()
    assert manifest.validate_finalized() == finalized
    assert manifest.get(first_path) == first
    assert manifest.pin(first_path, second) == first
    with pytest.raises(RuntimeError, match="Finalized object identity manifest has no entry"):
        manifest.pin("bucket/source/000002.tar", second)


def test_finalized_manifest_rejects_surplus_entry(tmp_path: Path) -> None:
    """A finalized entry set must reject out-of-band additions."""
    root = tmp_path / "manifest"
    manifest = PinnedObjectIdentityManifest(root)
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    manifest.pin("bucket/source/000001.tar", identity)
    manifest.finalize()

    finalized_path = root / "finalized.json"
    finalized_path.rename(root / "finalized.saved.json")
    PinnedObjectIdentityManifest(root).pin("bucket/source/000002.tar", identity)
    (root / "finalized.saved.json").rename(finalized_path)

    with pytest.raises(FinalizedObjectIdentityError, match="has no entry"):
        manifest.get("bucket/source/000002.tar")
    with pytest.raises(RuntimeError, match="entry count changed"):
        PinnedObjectIdentityManifest(root).validate_finalized()


def test_finalized_manifest_validates_once_and_checks_selected_entry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Repeated finalized lookups use only the parsed PID-local identity cache."""
    import cosmos_framework.data.tokenizer.visual.object_identity as object_identity_module

    root = tmp_path / "manifest"
    object_path = "bucket/source/000001.tar"
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    writer = PinnedObjectIdentityManifest(root)
    writer.pin(object_path, identity)
    writer.finalize()
    manifest = PinnedObjectIdentityManifest(root)
    validation_calls = 0
    bounded_read_calls = 0
    original_validate = manifest._validate_snapshot_entries
    original_read = object_identity_module._read_bounded_bytes

    def counting_validate(
        snapshot: ObjectIdentitySnapshot,
        *,
        parsed_identities: dict[str, ObjectIdentity] | None = None,
    ) -> dict[str, bytes]:
        nonlocal validation_calls
        validation_calls += 1
        return original_validate(snapshot, parsed_identities=parsed_identities)

    def counting_read(path: Path) -> bytes:
        nonlocal bounded_read_calls
        bounded_read_calls += 1
        return original_read(path)

    monkeypatch.setattr(manifest, "_validate_snapshot_entries", counting_validate)
    monkeypatch.setattr(object_identity_module, "_read_bounded_bytes", counting_read)

    assert manifest.get(object_path) == identity
    first_lookup_reads = bounded_read_calls
    assert manifest.get(object_path) == identity
    assert validation_calls == 1
    assert first_lookup_reads > 0
    assert bounded_read_calls == first_lookup_reads


def test_finalized_validation_cache_is_pid_aware(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A forked worker must not trust finalized validation inherited from its parent PID."""
    import cosmos_framework.data.tokenizer.visual.object_identity as object_identity_module

    root = tmp_path / "manifest"
    object_path = "bucket/source/000001.tar"
    identity = ObjectIdentity(content_length=8, etag='"etag-v1"', version_id="101")
    writer = PinnedObjectIdentityManifest(root)
    writer.pin(object_path, identity)
    writer.finalize()
    manifest = PinnedObjectIdentityManifest(root)
    current_pid = 100
    validation_calls = 0
    original_validate = manifest._validate_snapshot_entries

    def counting_validate(
        snapshot: ObjectIdentitySnapshot,
        *,
        parsed_identities: dict[str, ObjectIdentity] | None = None,
    ) -> dict[str, bytes]:
        nonlocal validation_calls
        validation_calls += 1
        return original_validate(snapshot, parsed_identities=parsed_identities)

    monkeypatch.setattr(object_identity_module.os, "getpid", lambda: current_pid)
    monkeypatch.setattr(manifest, "_validate_snapshot_entries", counting_validate)

    assert manifest.get(object_path) == identity
    assert manifest.get(object_path) == identity
    current_pid = 101
    assert manifest.get(object_path) == identity
    assert validation_calls == 2


def test_configured_manifest_can_require_finalized_entry_set(tmp_path: Path) -> None:
    """Strict experiment arms must fail before using an unfinalized manifest."""
    root = tmp_path / "manifest"
    os.environ[OBJECT_IDENTITY_MANIFEST_ROOT_ENV] = str(root)
    os.environ[OBJECT_IDENTITY_REQUIRE_FINALIZED_ENV] = "true"

    with pytest.raises(RuntimeError, match="not finalized"):
        get_configured_object_identity_manifest()

    manifest = PinnedObjectIdentityManifest(root)
    manifest.finalize()
    clear_process_object_identity_manifests()
    assert get_configured_object_identity_manifest() is not None


def test_configured_manifest_rejects_invalid_finalized_flag(tmp_path: Path) -> None:
    """The strict finalized switch must not use permissive string truthiness."""
    os.environ[OBJECT_IDENTITY_MANIFEST_ROOT_ENV] = str(tmp_path / "manifest")
    os.environ[OBJECT_IDENTITY_REQUIRE_FINALIZED_ENV] = "sometimes"

    with pytest.raises(RuntimeError, match="must be a boolean flag"):
        get_configured_object_identity_manifest()

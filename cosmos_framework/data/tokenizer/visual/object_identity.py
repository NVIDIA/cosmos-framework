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

"""Append-only object-version identities shared by tokenizer data workers."""

from __future__ import annotations

import fcntl
import hashlib
import json
import mmap
import os
import stat
import struct
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

OBJECT_IDENTITY_MANIFEST_ROOT_ENV = "TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT"
OBJECT_IDENTITY_MANIFEST_ID_ENV = "TOKENIZER_OBJECT_IDENTITY_MANIFEST_ID"
OBJECT_IDENTITY_REQUIRE_FINALIZED_ENV = "TOKENIZER_REQUIRE_FINALIZED_OBJECT_IDENTITY_MANIFEST"
OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV = "TOKENIZER_OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT"
OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV = "TOKENIZER_OBJECT_IDENTITY_SNAPSHOT_SHA256"

_LEGACY_MANIFEST_FORMAT = "cosmos3_tokenizer_object_identity_manifest_v1"
_MANIFEST_FORMAT = "cosmos3_tokenizer_object_identity_manifest_v2"
_ENTRY_FORMAT = "cosmos3_tokenizer_object_identity_v1"
_FINALIZED_FORMAT = "cosmos3_tokenizer_object_identity_finalized_v1"
_LEGACY_JOURNAL_FORMAT = "cosmos3_tokenizer_object_identity_journal_v1"
_JOURNAL_FORMAT = "cosmos3_tokenizer_object_identity_journal_v2"
_MANIFEST_METADATA_FILENAME = "manifest.json"
_MANIFEST_FINALIZED_FILENAME = "finalized.json"
_MANIFEST_LOCK_FILENAME = ".snapshot.lock"
_JOURNAL_DIRECTORY_NAME = "journals"
_JOURNAL_FORMAT_FIELD = "journal_format"
_LEGACY_JOURNAL_MAGIC = b"C3OIJNL1"
_LEGACY_JOURNAL_HEADER = struct.Struct(">8s16s")
_JOURNAL_MAGIC = b"C3OIJNL2"
_JOURNAL_HEADER_PREFIX = struct.Struct(">8s16sQ")
_JOURNAL_HEADER = struct.Struct(">8s16sQ32s")
_JOURNAL_RECORD = struct.Struct(">64s32s")
_SNAPSHOT_MAGIC = b"C3OISNP1"
_SNAPSHOT_HEADER = struct.Struct(">8s16sQ")
_SNAPSHOT_RECORD_BYTES = 64
_JOURNAL_READ_BYTES = 1 << 20
_MAX_JSON_BYTES = 4096
_MANIFEST_READ_ATTEMPTS = 10
_MANIFEST_READ_RETRY_SECONDS = 0.01
_PROCESS_MANIFESTS: dict[tuple[int, str], PinnedObjectIdentityManifest] = {}
_PROCESS_MANIFESTS_LOCK: threading.Lock = threading.Lock()


class FinalizedObjectIdentityError(RuntimeError):
    """An immutable manifest cannot authorize the requested object path."""


def _require_nonempty_string(value: Any, *, field_name: str) -> str:
    """Return one strict non-empty string."""
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"Object identity {field_name} must be a non-empty string, got {value!r}.")
    return value


def _require_nonnegative_int(value: Any, *, field_name: str) -> int:
    """Return one strict nonnegative integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeError(f"Object identity {field_name} must be a nonnegative integer, got {value!r}.")
    return value


def _require_boolean_environment_flag(name: str) -> bool:
    """Return one strict optional boolean environment flag."""
    value = os.environ.get(name)
    if value is None:
        return False
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise RuntimeError(f"{name} must be a boolean flag, got {value!r}.")


def _configured_snapshot_from_environment() -> ObjectIdentitySnapshot | None:
    """Return strict checkpoint snapshot metadata exported to data workers."""
    content_sha256 = os.environ.get(OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV)
    entry_count_text = os.environ.get(OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV)
    if content_sha256 is None and entry_count_text is None:
        return None
    if content_sha256 is None or entry_count_text is None:
        raise RuntimeError(
            "Tokenizer object identity snapshot environment must configure both content digest and entry count."
        )
    if not entry_count_text.isascii() or not entry_count_text.isdecimal():
        raise RuntimeError(
            f"{OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV} must be a nonnegative integer, got {entry_count_text!r}."
        )
    return ObjectIdentitySnapshot(
        entry_count=int(entry_count_text),
        content_sha256=content_sha256,
    )


@dataclass(frozen=True)
class ObjectIdentity:
    """One immutable object version address and validation tuple."""

    content_length: int
    etag: str
    version_id: str | None = None

    def __post_init__(self) -> None:
        _require_nonnegative_int(self.content_length, field_name="content_length")
        _require_nonempty_string(self.etag, field_name="etag")
        if self.version_id is not None:
            _require_nonempty_string(self.version_id, field_name="version_id")


@dataclass(frozen=True)
class ObjectIdentitySnapshot:
    """Content-addressed immutable manifest-entry snapshot stored beside a checkpoint."""

    entry_count: int
    content_sha256: str

    def __post_init__(self) -> None:
        _require_nonnegative_int(self.entry_count, field_name="snapshot entry_count")
        digest = _require_nonempty_string(self.content_sha256, field_name="snapshot content_sha256")
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise RuntimeError("Object identity snapshot content_sha256 must be 64 lowercase hexadecimal characters.")

    def to_dict(self) -> dict[str, Any]:
        """Return strict checkpoint-safe scalar metadata."""
        return {
            "content_sha256": self.content_sha256,
            "entry_count": self.entry_count,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> ObjectIdentitySnapshot:
        """Parse strict checkpoint snapshot metadata without scalar coercion."""
        if not isinstance(payload, dict) or set(payload) != {"content_sha256", "entry_count"}:
            raise RuntimeError("Object identity snapshot checkpoint metadata has unexpected fields.")
        return cls(
            entry_count=_require_nonnegative_int(payload.get("entry_count"), field_name="snapshot entry_count"),
            content_sha256=_require_nonempty_string(
                payload.get("content_sha256"),
                field_name="snapshot content_sha256",
            ),
        )


class _ObjectIdentitySnapshotIndex:
    """Memory-mapped fixed-record index for lazy checkpoint-bound entry validation."""

    def __init__(self, snapshot_path: Path, snapshot: ObjectIdentitySnapshot) -> None:
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(snapshot_path, flags)
        except OSError as error:
            raise RuntimeError(f"Could not open object identity snapshot index: {snapshot_path}") from error
        try:
            file_stat = os.fstat(descriptor)
            if not stat.S_ISREG(file_stat.st_mode):
                raise RuntimeError(f"Object identity snapshot index must be a regular file: {snapshot_path}")
            expected_size = _SNAPSHOT_HEADER.size + snapshot.entry_count * _SNAPSHOT_RECORD_BYTES
            if file_stat.st_size != expected_size:
                raise RuntimeError(
                    "Object identity snapshot index size changed after validation: "
                    f"expected={expected_size}, actual={file_stat.st_size}."
                )
            self._mapping = mmap.mmap(descriptor, length=0, access=mmap.ACCESS_READ)
        finally:
            os.close(descriptor)
        self.snapshot = snapshot

    def close(self) -> None:
        """Release this process's read-only snapshot mapping."""
        self._mapping.close()

    def expected_entry_sha256(self, object_path_sha256: str) -> bytes | None:
        """Return the checkpoint-bound entry digest using binary search over sorted records."""
        target = bytes.fromhex(object_path_sha256)
        lower = 0
        upper = self.snapshot.entry_count
        while lower < upper:
            middle = (lower + upper) // 2
            offset = _SNAPSHOT_HEADER.size + middle * _SNAPSHOT_RECORD_BYTES
            candidate = self._mapping[offset : offset + 32]
            if candidate < target:
                lower = middle + 1
            else:
                upper = middle
        if lower >= self.snapshot.entry_count:
            return None
        offset = _SNAPSHOT_HEADER.size + lower * _SNAPSHOT_RECORD_BYTES
        if self._mapping[offset : offset + 32] != target:
            return None
        return self._mapping[offset + 32 : offset + _SNAPSHOT_RECORD_BYTES]


def _require_private_directory(path: Path) -> None:
    """Create one private directory or validate its existing permissions."""
    if path.is_symlink():
        raise RuntimeError(f"Object identity manifest directory must not be a symlink: {path}")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise RuntimeError(f"Object identity manifest directory must be private (0700), got {mode:04o}: {path}")


def _read_bounded_bytes(path: Path) -> bytes:
    """Read one small regular manifest file without following a final symlink."""
    last_short_read: tuple[int, int] | None = None
    for attempt in range(_MANIFEST_READ_ATTEMPTS):
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(path, flags)
        except OSError as error:
            if path.is_symlink():
                raise RuntimeError(f"Object identity manifest file must not be a symlink: {path}") from error
            raise
        try:
            file_stat = os.fstat(descriptor)
            if not stat.S_ISREG(file_stat.st_mode):
                raise RuntimeError(f"Object identity manifest file must be regular: {path}")
            size = file_stat.st_size
            if size < 2 or size > _MAX_JSON_BYTES:
                raise RuntimeError(f"Object identity manifest entry has invalid size {size}: {path}")
            chunks: list[bytes] = []
            remaining = size
            while remaining:
                chunk = os.read(descriptor, remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            payload = b"".join(chunks)
        finally:
            os.close(descriptor)
        if len(payload) == size:
            return payload
        last_short_read = (size, len(payload))
        if attempt + 1 < _MANIFEST_READ_ATTEMPTS:
            # Lustre can briefly expose the hard-linked directory entry before
            # a different client observes all bytes of the fsynced source inode.
            time.sleep(_MANIFEST_READ_RETRY_SECONDS * (attempt + 1))
    assert last_short_read is not None
    expected_size, observed_size = last_short_read
    raise RuntimeError(
        "Object identity manifest entry remained incomplete after bounded retries: "
        f"expected {expected_size} bytes, read {observed_size}: {path}"
    )


def _read_bounded_json(path: Path) -> dict[str, Any]:
    """Read one small strict JSON object from the manifest."""
    payload = json.loads(_read_bounded_bytes(path))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Object identity manifest entry must contain a JSON object: {path}")
    return payload


def _publish_json_once(path: Path, payload: dict[str, Any]) -> None:
    """Atomically publish one immutable JSON file without replacing a winner."""
    serialized = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(serialized) > _MAX_JSON_BYTES:
        raise RuntimeError(f"Object identity manifest payload exceeds {_MAX_JSON_BYTES} bytes.")
    descriptor, temporary_name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as file:
            descriptor = -1
            file.write(serialized)
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(temporary_path, path)
        except FileExistsError:
            pass
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary_path.unlink(missing_ok=True)


def _write_all(descriptor: int, payload: bytes) -> None:
    """Write every byte or raise instead of accepting a partial regular-file write."""
    offset = 0
    while offset < len(payload):
        written = os.write(descriptor, payload[offset:])
        if written <= 0:
            raise RuntimeError("Object identity journal write made no progress.")
        offset += written


def _write_all_at(descriptor: int, payload: bytes, file_offset: int) -> None:
    """Write every byte at one explicit offset or raise on a partial write."""
    payload_offset = 0
    while payload_offset < len(payload):
        written = os.pwrite(descriptor, payload[payload_offset:], file_offset + payload_offset)
        if written <= 0:
            raise RuntimeError("Object identity journal positional write made no progress.")
        payload_offset += written


def _journal_header(manifest_id: str, record_count: int) -> bytes:
    """Return one integrity-protected journal header."""
    prefix = _JOURNAL_HEADER_PREFIX.pack(
        _JOURNAL_MAGIC,
        bytes.fromhex(manifest_id),
        record_count,
    )
    return _JOURNAL_HEADER.pack(
        _JOURNAL_MAGIC,
        bytes.fromhex(manifest_id),
        record_count,
        hashlib.sha256(prefix).digest(),
    )


class PinnedObjectIdentityManifest:
    """Shared append-only path-hash to object-version mapping."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        configured_root = Path(root)
        if not configured_root.is_absolute():
            raise RuntimeError(f"Object identity manifest root must be absolute, got {configured_root}.")
        # Canonicalize ``..`` without resolving the final component: an explicitly
        # configured manifest symlink must still fail the private-directory check.
        root_path = Path(os.path.abspath(configured_root))
        _require_private_directory(root_path)
        self.root: Path = root_path
        self.entries_root: Path = root_path / "entries"
        _require_private_directory(self.entries_root)
        self.snapshots_root: Path = root_path / "snapshots"
        _require_private_directory(self.snapshots_root)
        self.journals_root: Path = root_path / _JOURNAL_DIRECTORY_NAME
        _require_private_directory(self.journals_root)
        self.lock_path: Path = root_path / _MANIFEST_LOCK_FILENAME
        self._process_id: int = os.getpid()
        self._cache: dict[str, ObjectIdentity] = {}
        self._cache_lock: threading.Lock = threading.Lock()
        self._journal_lock: threading.Lock = threading.Lock()
        self._journal_descriptor: int | None = None
        self._journal_record_count: int = 0
        self._journaled_records: set[bytes] = set()
        self._finalized_validation_lock: threading.Lock = threading.Lock()
        self._finalized_validation_pid: int | None = None
        self._finalized_validation_snapshot: ObjectIdentitySnapshot | None = None
        self._finalized_entry_digests: Mapping[str, bytes] | None = None
        self._lazy_snapshot_index: _ObjectIdentitySnapshotIndex | None = None
        self._lazy_validated_entry_digests: set[str] = set()
        manifest_id, journal_covers_all_entries = self._load_or_create_manifest_metadata()
        self.manifest_id: str = manifest_id
        self._journal_covers_all_entries: bool = journal_covers_all_entries

    def _ensure_process_owner(self) -> None:
        """Discard inherited process-local state after a fork."""
        current_pid = os.getpid()
        if self._process_id == current_pid:
            return
        # POSIX fork retains only the calling thread. Tokenizer DataLoader
        # workers therefore perform this lazy reset before starting any child
        # threads; sharing an inherited manifest with newly created child
        # threads before its first access is unsupported.
        if self._journal_descriptor is not None:
            os.close(self._journal_descriptor)
        self._process_id = current_pid
        self._cache = {}
        self._cache_lock = threading.Lock()
        self._journal_lock = threading.Lock()
        self._journal_descriptor = None
        self._journal_record_count = 0
        self._journaled_records = set()
        self._finalized_validation_lock = threading.Lock()
        self._finalized_validation_pid = None
        self._finalized_validation_snapshot = None
        self._finalized_entry_digests = None
        if self._lazy_snapshot_index is not None:
            self._lazy_snapshot_index.close()
        self._lazy_snapshot_index = None
        self._lazy_validated_entry_digests = set()

    def _load_or_create_manifest_metadata(self) -> tuple[str, bool]:
        """Return the stable manifest identity and whether journals cover every entry."""
        metadata_path = self.root / _MANIFEST_METADATA_FILENAME
        if not metadata_path.exists():
            _publish_json_once(
                metadata_path,
                {
                    "format": _MANIFEST_FORMAT,
                    _JOURNAL_FORMAT_FIELD: _JOURNAL_FORMAT,
                    "manifest_id": uuid.uuid4().hex,
                },
            )
        payload = _read_bounded_json(metadata_path)
        manifest_format = payload.get("format")
        if manifest_format not in {_LEGACY_MANIFEST_FORMAT, _MANIFEST_FORMAT}:
            raise RuntimeError(f"Unsupported object identity manifest format in {metadata_path}.")
        manifest_id = _require_nonempty_string(payload.get("manifest_id"), field_name="manifest_id")
        if len(manifest_id) != 32 or any(character not in "0123456789abcdef" for character in manifest_id):
            raise RuntimeError(f"Object identity manifest_id must be 32 lowercase hexadecimal characters.")
        journal_format = payload.get(_JOURNAL_FORMAT_FIELD)
        if journal_format is not None and journal_format not in {_LEGACY_JOURNAL_FORMAT, _JOURNAL_FORMAT}:
            raise RuntimeError(f"Unsupported object identity journal format in {metadata_path}.")
        if manifest_format == _MANIFEST_FORMAT and journal_format not in {_LEGACY_JOURNAL_FORMAT, _JOURNAL_FORMAT}:
            raise RuntimeError(f"Journaled object identity manifest is missing its journal format in {metadata_path}.")
        return manifest_id, manifest_format == _MANIFEST_FORMAT and journal_format == _JOURNAL_FORMAT

    @staticmethod
    def _object_path_sha256(object_path: str) -> str:
        """Return the privacy-safe lookup key for one resolved object path."""
        return hashlib.sha256(object_path.encode("utf-8")).hexdigest()

    def _entry_path(self, object_path_sha256: str, *, create_shard: bool = True) -> Path:
        """Return one sharded entry path, optionally creating its private shard directory."""
        shard_path = self.entries_root / object_path_sha256[:2]
        if create_shard:
            _require_private_directory(shard_path)
        return shard_path / f"{object_path_sha256}.json"

    def configure_lazy_snapshot_validation(self, snapshot: ObjectIdentitySnapshot | None) -> None:
        """Arm one process to validate checkpoint-bound entry bytes only when accessed."""
        self._ensure_process_owner()
        current_snapshot = None if self._lazy_snapshot_index is None else self._lazy_snapshot_index.snapshot
        if current_snapshot == snapshot:
            return
        if self._lazy_snapshot_index is not None:
            self._lazy_snapshot_index.close()
        self._lazy_snapshot_index = None
        self._lazy_validated_entry_digests = set()
        with self._cache_lock:
            self._cache = {}
        if snapshot is None:
            return
        snapshot_path = self._snapshot_path_with_valid_structure(snapshot)
        self._lazy_snapshot_index = _ObjectIdentitySnapshotIndex(snapshot_path, snapshot)

    def _checkpoint_bound_identity(self, object_path_sha256: str) -> ObjectIdentity | None:
        """Validate and return one lazily accessed checkpoint-bound identity, if present."""
        snapshot_index = self._lazy_snapshot_index
        if snapshot_index is None:
            return None
        expected_entry_sha256 = snapshot_index.expected_entry_sha256(object_path_sha256)
        if expected_entry_sha256 is None:
            return None
        with self._cache_lock:
            if object_path_sha256 in self._lazy_validated_entry_digests:
                cached = self._cache.get(object_path_sha256)
                if cached is None:
                    raise RuntimeError("Validated checkpoint-bound object identity is missing from the process cache.")
                return cached

        entry_path = self._entry_path(object_path_sha256, create_shard=False)
        if not entry_path.is_file() or entry_path.is_symlink():
            raise RuntimeError(f"Object identity checkpoint entry is missing: {entry_path}")
        serialized = _read_bounded_bytes(entry_path)
        if hashlib.sha256(serialized).digest() != expected_entry_sha256:
            raise RuntimeError(f"Object identity checkpoint entry content changed: {entry_path}")
        payload = json.loads(serialized)
        if not isinstance(payload, dict):
            raise RuntimeError(f"Object identity manifest entry must contain a JSON object: {entry_path}")
        identity = self._parse_identity(payload, object_path_sha256=object_path_sha256, path=entry_path)
        with self._cache_lock:
            self._cache[object_path_sha256] = identity
            self._lazy_validated_entry_digests.add(object_path_sha256)
        return identity

    @contextmanager
    def _manifest_lock(self, *, exclusive: bool) -> Iterator[None]:
        """Coordinate first-writer entry publication with checkpoint snapshots."""
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(self.lock_path, flags, 0o600)
        except OSError as error:
            raise RuntimeError(f"Could not open private object identity snapshot lock: {self.lock_path}") from error
        try:
            lock_stat = os.fstat(descriptor)
            if not stat.S_ISREG(lock_stat.st_mode):
                raise RuntimeError(f"Object identity snapshot lock must be a regular file: {self.lock_path}")
            mode = stat.S_IMODE(lock_stat.st_mode)
            if mode & 0o077:
                raise RuntimeError(
                    f"Object identity snapshot lock must be private (0600), got {mode:04o}: {self.lock_path}"
                )
            fcntl.flock(descriptor, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            yield
        finally:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    def _open_journal_descriptor_locked(self) -> int:
        """Return this process's private integrity-protected fixed-record journal."""
        if self._journal_descriptor is not None:
            return self._journal_descriptor
        descriptor, temporary_name = tempfile.mkstemp(prefix=".pending-", dir=self.journals_root)
        temporary_path = Path(temporary_name)
        journal_path = self.journals_root / f"{uuid.uuid4().hex}.bin"
        self._journal_record_count = 0
        try:
            os.fchmod(descriptor, 0o600)
            _write_all(descriptor, _journal_header(self.manifest_id, 0))
            os.fsync(descriptor)
            os.link(temporary_path, journal_path)
        finally:
            os.close(descriptor)
            temporary_path.unlink(missing_ok=True)
        flags = os.O_WRONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            self._journal_descriptor = os.open(journal_path, flags)
        except OSError as error:
            raise RuntimeError(f"Could not open object identity journal: {journal_path}") from error
        return self._journal_descriptor

    def _append_journal_record(self, record: bytes) -> None:
        """Commit one checksummed entry digest to this process's checkpoint journal."""
        if len(record) != _SNAPSHOT_RECORD_BYTES:
            raise RuntimeError(f"Object identity journal record must be {_SNAPSHOT_RECORD_BYTES} bytes.")
        with self._journal_lock:
            if record in self._journaled_records:
                return
            descriptor = self._open_journal_descriptor_locked()
            protected_record = _JOURNAL_RECORD.pack(record, hashlib.sha256(record).digest())
            record_offset = _JOURNAL_HEADER.size + self._journal_record_count * _JOURNAL_RECORD.size
            # The caller holds the shared manifest lock through the record and header
            # commit. Snapshot creation takes the exclusive form of that lock, so it
            # cannot observe a cooperative writer between these two positional writes.
            _write_all_at(descriptor, protected_record, record_offset)
            next_record_count = self._journal_record_count + 1
            _write_all_at(descriptor, _journal_header(self.manifest_id, next_record_count), 0)
            self._journal_record_count = next_record_count
            self._journaled_records.add(record)

    def close(self) -> None:
        """Release process-local snapshot mappings and journal descriptors."""
        if self._lazy_snapshot_index is not None:
            self._lazy_snapshot_index.close()
            self._lazy_snapshot_index = None
        with self._journal_lock:
            if self._journal_descriptor is not None:
                os.close(self._journal_descriptor)
                self._journal_descriptor = None

    @staticmethod
    def _identity_payload(object_path_sha256: str, identity: ObjectIdentity) -> dict[str, Any]:
        """Serialize one pinned version without retaining its raw object path."""
        if identity.version_id is None:
            raise RuntimeError("Persistent object identity pinning requires a non-empty version_id.")
        return {
            "content_length": identity.content_length,
            "etag": identity.etag,
            "format": _ENTRY_FORMAT,
            "object_path_sha256": object_path_sha256,
            "version_id": identity.version_id,
        }

    @staticmethod
    def _parse_identity(payload: dict[str, Any], *, object_path_sha256: str, path: Path) -> ObjectIdentity:
        """Validate and deserialize one immutable entry."""
        expected_keys = {"content_length", "etag", "format", "object_path_sha256", "version_id"}
        if set(payload) != expected_keys:
            raise RuntimeError(f"Object identity manifest entry has unexpected fields: {path}")
        if payload.get("format") != _ENTRY_FORMAT:
            raise RuntimeError(f"Unsupported object identity entry format: {path}")
        if payload.get("object_path_sha256") != object_path_sha256:
            raise RuntimeError(f"Object identity path digest mismatch: {path}")
        return ObjectIdentity(
            content_length=_require_nonnegative_int(payload.get("content_length"), field_name="content_length"),
            etag=_require_nonempty_string(payload.get("etag"), field_name="etag"),
            version_id=_require_nonempty_string(payload.get("version_id"), field_name="version_id"),
        )

    def _identity_and_snapshot_record(self, entry_path: Path) -> tuple[ObjectIdentity, bytes]:
        """Return one validated identity and its fixed-size snapshot record."""
        object_path_sha256 = self._entry_object_path_sha256(entry_path)
        serialized = _read_bounded_bytes(entry_path)
        payload = json.loads(serialized)
        if not isinstance(payload, dict):
            raise RuntimeError(f"Object identity manifest entry must contain a JSON object: {entry_path}")
        identity = self._parse_identity(payload, object_path_sha256=object_path_sha256, path=entry_path)
        record = bytes.fromhex(object_path_sha256) + hashlib.sha256(serialized).digest()
        return identity, record

    def _snapshot_record(self, entry_path: Path) -> bytes:
        """Return one validated binary snapshot record for an immutable entry."""
        return self._identity_and_snapshot_record(entry_path)[1]

    @staticmethod
    def _entry_object_path_sha256(entry_path: Path) -> str:
        """Return the validated path digest encoded by one canonical entry path."""
        object_path_sha256 = entry_path.stem
        if (
            entry_path.suffix != ".json"
            or len(object_path_sha256) != 64
            or any(character not in "0123456789abcdef" for character in object_path_sha256)
            or entry_path.parent.name != object_path_sha256[:2]
        ):
            raise RuntimeError(f"Object identity manifest contains a noncanonical entry path: {entry_path}")
        return object_path_sha256

    def _iter_journal_records(self, journal_path: Path) -> Iterator[tuple[str, bytes, bool]]:
        """Yield validated fixed records and whether they use the legacy format."""
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(journal_path, flags)
        except OSError as error:
            raise RuntimeError(f"Could not open object identity journal: {journal_path}") from error
        try:
            journal_stat = os.fstat(descriptor)
            if not stat.S_ISREG(journal_stat.st_mode):
                raise RuntimeError(f"Object identity journal must be a regular file: {journal_path}")
            mode = stat.S_IMODE(journal_stat.st_mode)
            if mode & 0o077:
                raise RuntimeError(f"Object identity journal must be private (0600), got {mode:04o}: {journal_path}")
            with os.fdopen(descriptor, "rb") as file:
                descriptor = -1
                magic = file.read(8)
                file.seek(0)
                if magic == _LEGACY_JOURNAL_MAGIC:
                    header_size = _LEGACY_JOURNAL_HEADER.size
                    header = file.read(header_size)
                    if len(header) != header_size:
                        raise RuntimeError(f"Object identity journal header is incomplete: {journal_path}")
                    _, manifest_id_bytes = _LEGACY_JOURNAL_HEADER.unpack(header)
                    record_size = _SNAPSHOT_RECORD_BYTES
                    committed_record_count: int | None = None
                    is_legacy = True
                elif magic == _JOURNAL_MAGIC:
                    header_size = _JOURNAL_HEADER.size
                    header = file.read(header_size)
                    if len(header) != header_size:
                        raise RuntimeError(f"Object identity journal header is incomplete: {journal_path}")
                    _, manifest_id_bytes, committed_record_count, header_sha256 = _JOURNAL_HEADER.unpack(header)
                    prefix = _JOURNAL_HEADER_PREFIX.pack(
                        _JOURNAL_MAGIC,
                        manifest_id_bytes,
                        committed_record_count,
                    )
                    if hashlib.sha256(prefix).digest() != header_sha256:
                        raise RuntimeError(f"Object identity journal header checksum mismatch: {journal_path}")
                    record_size = _JOURNAL_RECORD.size
                    is_legacy = False
                else:
                    raise RuntimeError(f"Unsupported object identity journal format: {journal_path}")
                payload_size = journal_stat.st_size - header_size
                if payload_size < 0 or payload_size % record_size != 0:
                    raise RuntimeError(f"Object identity journal has an invalid fixed-record size: {journal_path}")
                actual_record_count = payload_size // record_size
                if committed_record_count is not None and actual_record_count != committed_record_count:
                    raise RuntimeError(
                        "Object identity journal size does not match its committed record count: "
                        f"committed={committed_record_count}, actual={actual_record_count}: {journal_path}"
                    )
                if manifest_id_bytes.hex() != self.manifest_id:
                    raise RuntimeError(f"Object identity journal belongs to a different manifest: {journal_path}")
                remaining = payload_size
                pending = b""
                while remaining:
                    chunk = file.read(min(_JOURNAL_READ_BYTES, remaining))
                    if not chunk:
                        raise RuntimeError(f"Object identity journal ended before its declared size: {journal_path}")
                    remaining -= len(chunk)
                    pending += chunk
                    complete_bytes = len(pending) - len(pending) % record_size
                    for offset in range(0, complete_bytes, record_size):
                        stored_record = pending[offset : offset + record_size]
                        if is_legacy:
                            record = stored_record
                        else:
                            record, record_sha256 = _JOURNAL_RECORD.unpack(stored_record)
                            if hashlib.sha256(record).digest() != record_sha256:
                                raise RuntimeError(f"Object identity journal record checksum mismatch: {journal_path}")
                        yield record[:32].hex(), record[32:], is_legacy
                    pending = pending[complete_bytes:]
                if pending:
                    raise RuntimeError(f"Object identity journal ended with a partial record: {journal_path}")
        finally:
            if descriptor >= 0:
                os.close(descriptor)

    def _journal_entry_digests(self, *, include_legacy: bool) -> dict[str, bytes | None]:
        """Return deduplicated journal records, marking conflicting digests explicitly."""
        records: dict[str, bytes | None] = {}
        for journal_path in sorted(self.journals_root.glob("*.bin")):
            for object_path_sha256, entry_sha256, is_legacy in self._iter_journal_records(journal_path):
                if is_legacy and not include_legacy:
                    continue
                if object_path_sha256 not in records:
                    records[object_path_sha256] = entry_sha256
                elif records[object_path_sha256] != entry_sha256:
                    records[object_path_sha256] = None
        return records

    def _snapshot_records_locked(
        self,
        *,
        parent_records: Iterator[tuple[str, bytes]] | None,
    ) -> list[tuple[str, bytes]]:
        """Return sorted snapshot records without reopening journal-covered entries."""
        if parent_records is None and not self._journal_covers_all_entries:
            records: list[tuple[str, bytes]] = []
            for entry_path in sorted(self.entries_root.rglob("*.json"), key=lambda path: path.name):
                record = self._snapshot_record(entry_path)
                records.append((record[:32].hex(), record[32:]))
            return records

        journal_records = self._journal_entry_digests(include_legacy=False)
        if parent_records is not None:
            for object_path_sha256, entry_sha256 in parent_records:
                # Preserve the parent's entry digest instead of re-reading and potentially
                # re-blessing a same-name file replacement. Each resumed access still checks
                # its referenced entry byte-for-byte against this inherited digest.
                journal_records[object_path_sha256] = entry_sha256
        records = []
        for object_path_sha256, entry_sha256 in sorted(journal_records.items()):
            if entry_sha256 is None:
                raise RuntimeError(
                    "Object identity journals contain conflicting entry digests for an uncheckpointed path: "
                    f"{object_path_sha256}."
                )
            records.append((object_path_sha256, entry_sha256))
        return records

    def _create_snapshot_locked(
        self,
        *,
        parent_records: Iterator[tuple[str, bytes]] | None = None,
    ) -> ObjectIdentitySnapshot:
        """Create one immutable snapshot from sequential journals and trusted parent digests."""
        records = self._snapshot_records_locked(parent_records=parent_records)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".pending-", dir=self.snapshots_root)
        temporary_path = Path(temporary_name)
        hasher = hashlib.sha256()
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "wb") as file:
                descriptor = -1
                header = _SNAPSHOT_HEADER.pack(
                    _SNAPSHOT_MAGIC,
                    bytes.fromhex(self.manifest_id),
                    len(records),
                )
                file.write(header)
                hasher.update(header)
                for object_path_sha256, entry_sha256 in records:
                    record = bytes.fromhex(object_path_sha256) + entry_sha256
                    file.write(record)
                    hasher.update(record)
                file.flush()
                os.fsync(file.fileno())
            content_sha256 = hasher.hexdigest()
            snapshot_path = self.snapshots_root / f"{content_sha256}.bin"
            try:
                os.link(temporary_path, snapshot_path)
            except FileExistsError:
                pass
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            temporary_path.unlink(missing_ok=True)
        snapshot = ObjectIdentitySnapshot(entry_count=len(records), content_sha256=content_sha256)
        return snapshot

    def create_snapshot(self) -> ObjectIdentitySnapshot:
        """Freeze and content-address every entry visible at one checkpoint boundary."""
        with self._manifest_lock(exclusive=True):
            snapshot = self._create_snapshot_locked()
        self._validated_snapshot_path(snapshot)
        return snapshot

    def create_successor_snapshot(self, parent: ObjectIdentitySnapshot) -> ObjectIdentitySnapshot:
        """Create a digest-preserving successor without re-reading every parent entry."""
        with self._manifest_lock(exclusive=True):
            parent_path = self._validated_snapshot_path(parent)
            snapshot = self._create_snapshot_locked(parent_records=self._iter_snapshot_records(parent_path, parent))
        self._validated_snapshot_path(snapshot)
        return snapshot

    def _load_finalized_snapshot(self) -> ObjectIdentitySnapshot | None:
        """Load the immutable finalized marker without validating its entry set."""
        finalized_path = self.root / _MANIFEST_FINALIZED_FILENAME
        if not finalized_path.exists():
            return None
        payload = _read_bounded_json(finalized_path)
        if set(payload) != {"format", "manifest_id", "snapshot"}:
            raise RuntimeError("Object identity finalized marker has unexpected fields.")
        if payload.get("format") != _FINALIZED_FORMAT:
            raise RuntimeError("Unsupported object identity finalized marker format.")
        if payload.get("manifest_id") != self.manifest_id:
            raise RuntimeError("Object identity finalized marker belongs to a different manifest.")
        return ObjectIdentitySnapshot.from_dict(payload.get("snapshot"))

    def is_finalized(self) -> bool:
        """Return whether this manifest has an immutable finalized marker."""
        return self._load_finalized_snapshot() is not None

    def _validated_finalized_membership(
        self,
    ) -> tuple[ObjectIdentitySnapshot, Mapping[str, bytes]] | None:
        """Return one PID-local validated finalized membership index, if sealed."""
        self._ensure_process_owner()
        current_pid = os.getpid()
        with self._finalized_validation_lock:
            if (
                self._finalized_validation_pid == current_pid
                and self._finalized_validation_snapshot is not None
                and self._finalized_entry_digests is not None
            ):
                return self._finalized_validation_snapshot, self._finalized_entry_digests
        snapshot = self._load_finalized_snapshot()
        if snapshot is None:
            return None
        with self._finalized_validation_lock:
            if (
                self._finalized_validation_pid == current_pid
                and self._finalized_validation_snapshot == snapshot
                and self._finalized_entry_digests is not None
            ):
                return snapshot, self._finalized_entry_digests
            parsed_identities: dict[str, ObjectIdentity] = {}
            entry_digests = self._validate_snapshot_entries(snapshot, parsed_identities=parsed_identities)
            current_entry_count = sum(1 for _path in self.entries_root.rglob("*.json"))
            if current_entry_count != snapshot.entry_count:
                raise RuntimeError(
                    "Object identity finalized manifest entry count changed: "
                    f"finalized={snapshot.entry_count}, current={current_entry_count}."
                )
            immutable_entry_digests = MappingProxyType(entry_digests)
            self._finalized_validation_pid = current_pid
            self._finalized_validation_snapshot = snapshot
            self._finalized_entry_digests = immutable_entry_digests
            with self._cache_lock:
                self._cache.update(parsed_identities)
            return snapshot, immutable_entry_digests

    def validate_finalized(self) -> ObjectIdentitySnapshot:
        """Validate the finalized snapshot once per process and reject surplus entries."""
        validated = self._validated_finalized_membership()
        if validated is None:
            raise RuntimeError("Object identity manifest is not finalized.")
        return validated[0]

    def finalize(self) -> ObjectIdentitySnapshot:
        """Seal the complete current entry set and reject all future path additions."""
        finalized_path = self.root / _MANIFEST_FINALIZED_FILENAME
        with self._manifest_lock(exclusive=True):
            snapshot = self._load_finalized_snapshot()
            if snapshot is None:
                snapshot = self._create_snapshot_locked()
                _publish_json_once(
                    finalized_path,
                    {
                        "format": _FINALIZED_FORMAT,
                        "manifest_id": self.manifest_id,
                        "snapshot": snapshot.to_dict(),
                    },
                )
        finalized_snapshot = self.validate_finalized()
        if finalized_snapshot != snapshot:
            raise RuntimeError("Object identity manifest finalized concurrently with a different snapshot.")
        return finalized_snapshot

    def _snapshot_path_with_valid_structure(self, snapshot: ObjectIdentitySnapshot) -> Path:
        """Validate one snapshot's regular-file metadata and fixed binary structure."""
        snapshot_path = self.snapshots_root / f"{snapshot.content_sha256}.bin"
        if snapshot_path.is_symlink() or not snapshot_path.is_file():
            raise RuntimeError(f"Object identity checkpoint snapshot is missing or invalid: {snapshot_path}")
        snapshot_mode = stat.S_IMODE(snapshot_path.stat().st_mode)
        if snapshot_mode & 0o077:
            raise RuntimeError(
                f"Object identity checkpoint snapshot must be private (0600), got {snapshot_mode:04o}: {snapshot_path}"
            )
        expected_size = _SNAPSHOT_HEADER.size + snapshot.entry_count * _SNAPSHOT_RECORD_BYTES
        actual_size = snapshot_path.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(
                f"Object identity checkpoint snapshot size mismatch: expected={expected_size}, actual={actual_size}."
            )
        with snapshot_path.open("rb") as file:
            header = file.read(_SNAPSHOT_HEADER.size)
        magic, manifest_id_bytes, entry_count = _SNAPSHOT_HEADER.unpack(header)
        if magic != _SNAPSHOT_MAGIC:
            raise RuntimeError("Unsupported object identity checkpoint snapshot format.")
        if manifest_id_bytes.hex() != self.manifest_id:
            raise RuntimeError("Object identity checkpoint snapshot belongs to a different manifest.")
        if entry_count != snapshot.entry_count:
            raise RuntimeError("Object identity checkpoint snapshot entry count mismatch.")
        return snapshot_path

    def _validated_snapshot_path(self, snapshot: ObjectIdentitySnapshot) -> Path:
        """Validate one immutable snapshot envelope and return its regular-file path."""
        snapshot_path = self._snapshot_path_with_valid_structure(snapshot)
        hasher = hashlib.sha256()
        with snapshot_path.open("rb") as file:
            while chunk := file.read(1024 * 1024):
                hasher.update(chunk)
        if hasher.hexdigest() != snapshot.content_sha256:
            raise RuntimeError("Object identity checkpoint snapshot content digest mismatch.")
        return snapshot_path

    def _iter_snapshot_records(
        self,
        snapshot_path: Path,
        snapshot: ObjectIdentitySnapshot,
    ) -> Iterator[tuple[str, bytes]]:
        """Yield a validated snapshot's records in strict path-digest order."""
        previous_object_path_sha256: str | None = None
        with snapshot_path.open("rb") as file:
            header = file.read(_SNAPSHOT_HEADER.size)
            magic, manifest_id_bytes, entry_count = _SNAPSHOT_HEADER.unpack(header)
            if magic != _SNAPSHOT_MAGIC:
                raise RuntimeError("Unsupported object identity checkpoint snapshot format.")
            if manifest_id_bytes.hex() != self.manifest_id:
                raise RuntimeError("Object identity checkpoint snapshot belongs to a different manifest.")
            if entry_count != snapshot.entry_count:
                raise RuntimeError("Object identity checkpoint snapshot entry count mismatch.")
            for _ in range(entry_count):
                record = file.read(_SNAPSHOT_RECORD_BYTES)
                object_path_sha256 = record[:32].hex()
                expected_entry_sha256 = record[32:]
                if previous_object_path_sha256 is not None and object_path_sha256 <= previous_object_path_sha256:
                    raise RuntimeError("Object identity checkpoint snapshot path digests are not strictly ordered.")
                previous_object_path_sha256 = object_path_sha256
                yield object_path_sha256, expected_entry_sha256

    def _validate_snapshot_entries(
        self,
        snapshot: ObjectIdentitySnapshot,
        *,
        parsed_identities: dict[str, ObjectIdentity] | None = None,
    ) -> dict[str, bytes]:
        """Verify one snapshot and return its path-hash to entry-digest index."""
        snapshot_path = self._validated_snapshot_path(snapshot)
        entry_digests: dict[str, bytes] = {}
        for object_path_sha256, expected_entry_sha256 in self._iter_snapshot_records(snapshot_path, snapshot):
            entry_path = self._entry_path(object_path_sha256, create_shard=False)
            if not entry_path.is_file() or entry_path.is_symlink():
                raise RuntimeError(f"Object identity checkpoint entry is missing: {entry_path}")
            serialized = _read_bounded_bytes(entry_path)
            if hashlib.sha256(serialized).digest() != expected_entry_sha256:
                raise RuntimeError(f"Object identity checkpoint entry content changed: {entry_path}")
            payload = json.loads(serialized)
            if not isinstance(payload, dict):
                raise RuntimeError(f"Object identity manifest entry must contain a JSON object: {entry_path}")
            identity = self._parse_identity(payload, object_path_sha256=object_path_sha256, path=entry_path)
            if parsed_identities is not None:
                parsed_identities[object_path_sha256] = identity
            entry_digests[object_path_sha256] = expected_entry_sha256
        return entry_digests

    def validate_snapshot(self, snapshot: ObjectIdentitySnapshot) -> None:
        """Verify one checkpoint-bound entry set and every referenced entry byte-for-byte."""
        self._validate_snapshot_entries(snapshot)

    def validate_snapshot_envelope(self, snapshot: ObjectIdentitySnapshot) -> None:
        """Verify the compact snapshot itself without reopening referenced entry files."""
        snapshot_path = self._validated_snapshot_path(snapshot)
        for _record in self._iter_snapshot_records(snapshot_path, snapshot):
            pass

    def get(self, object_path: str) -> ObjectIdentity | None:
        """Return an existing pinned version without contacting object storage."""
        self._ensure_process_owner()
        object_path_sha256 = self._object_path_sha256(object_path)
        checkpoint_bound_identity = self._checkpoint_bound_identity(object_path_sha256)
        if checkpoint_bound_identity is not None:
            return checkpoint_bound_identity
        with self._cache_lock:
            cached = self._cache.get(object_path_sha256)
        if cached is not None:
            return cached
        finalized_membership = self._validated_finalized_membership()
        if finalized_membership is not None:
            if object_path_sha256 not in finalized_membership[1]:
                raise FinalizedObjectIdentityError(
                    "Finalized object identity manifest has no entry for the requested object path; "
                    "refusing to resolve a new generation."
                )
            with self._cache_lock:
                identity = self._cache.get(object_path_sha256)
            if identity is None:
                raise RuntimeError("Validated finalized object identity is missing from the process cache.")
            return identity
        entry_path = self._entry_path(object_path_sha256, create_shard=False)
        if not entry_path.exists():
            return None
        with self._manifest_lock(exclusive=False):
            if not entry_path.exists():
                return None
            identity, record = self._identity_and_snapshot_record(entry_path)
            self._append_journal_record(record)
        with self._cache_lock:
            self._cache.setdefault(object_path_sha256, identity)
            return self._cache[object_path_sha256]

    def pin(self, object_path: str, identity: ObjectIdentity) -> ObjectIdentity:
        """Publish one first-seen version or return the concurrent winner."""
        self._ensure_process_owner()
        object_path_sha256 = self._object_path_sha256(object_path)
        checkpoint_bound_identity = self._checkpoint_bound_identity(object_path_sha256)
        if checkpoint_bound_identity is not None:
            return checkpoint_bound_identity
        with self._cache_lock:
            cached = self._cache.get(object_path_sha256)
        if cached is not None:
            return cached
        finalized_membership = self._validated_finalized_membership()
        if finalized_membership is not None:
            with self._cache_lock:
                pinned = self._cache.get(object_path_sha256)
            if pinned is None:
                raise FinalizedObjectIdentityError(
                    "Finalized object identity manifest has no entry for the requested object path; "
                    "refusing to pin a new generation."
                )
            return pinned
        entry_path = self._entry_path(object_path_sha256)
        with self._manifest_lock(exclusive=False):
            if not entry_path.exists() and self._load_finalized_snapshot() is not None:
                raise FinalizedObjectIdentityError(
                    "Finalized object identity manifest has no entry for the requested object path; "
                    "refusing to pin a new generation."
                )
            if not entry_path.exists():
                _publish_json_once(entry_path, self._identity_payload(object_path_sha256, identity))
            pinned, record = self._identity_and_snapshot_record(entry_path)
            self._append_journal_record(record)
        with self._cache_lock:
            self._cache[object_path_sha256] = pinned
        return pinned


def get_configured_object_identity_manifest() -> PinnedObjectIdentityManifest | None:
    """Return the process-local handle for the configured shared manifest."""
    root = os.environ.get(OBJECT_IDENTITY_MANIFEST_ROOT_ENV)
    if root is None:
        return None
    if not root:
        raise RuntimeError(f"{OBJECT_IDENTITY_MANIFEST_ROOT_ENV} must not be empty when configured.")
    configured_root = Path(root)
    if not configured_root.is_absolute():
        raise RuntimeError(f"{OBJECT_IDENTITY_MANIFEST_ROOT_ENV} must be an absolute path, got {root!r}.")
    resolved_root = os.path.abspath(configured_root)
    process_key = (os.getpid(), resolved_root)
    with _PROCESS_MANIFESTS_LOCK:
        manifest = _PROCESS_MANIFESTS.get(process_key)
        if manifest is None:
            manifest = PinnedObjectIdentityManifest(resolved_root)
            _PROCESS_MANIFESTS[process_key] = manifest
    expected_manifest_id = os.environ.get(OBJECT_IDENTITY_MANIFEST_ID_ENV)
    if expected_manifest_id is not None and expected_manifest_id != manifest.manifest_id:
        raise RuntimeError(
            "Configured object identity manifest does not match the expected run manifest: "
            f"expected={expected_manifest_id}, actual={manifest.manifest_id}."
        )
    os.environ[OBJECT_IDENTITY_MANIFEST_ID_ENV] = manifest.manifest_id
    manifest.configure_lazy_snapshot_validation(_configured_snapshot_from_environment())
    if _require_boolean_environment_flag(OBJECT_IDENTITY_REQUIRE_FINALIZED_ENV):
        manifest.validate_finalized()
    return manifest


def clear_process_object_identity_manifests() -> None:
    """Clear process handles for isolated tests without deleting persisted entries."""
    with _PROCESS_MANIFESTS_LOCK:
        for manifest in _PROCESS_MANIFESTS.values():
            manifest.close()
        _PROCESS_MANIFESTS.clear()


def _reset_process_object_identity_manifests_after_fork() -> None:
    """Reset inherited process handles and locks in a forked data worker."""
    global _PROCESS_MANIFESTS, _PROCESS_MANIFESTS_LOCK
    _PROCESS_MANIFESTS = {}
    _PROCESS_MANIFESTS_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_process_object_identity_manifests_after_fork)


__all__ = [
    "OBJECT_IDENTITY_MANIFEST_ID_ENV",
    "OBJECT_IDENTITY_MANIFEST_ROOT_ENV",
    "OBJECT_IDENTITY_REQUIRE_FINALIZED_ENV",
    "OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV",
    "OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV",
    "FinalizedObjectIdentityError",
    "ObjectIdentity",
    "ObjectIdentitySnapshot",
    "PinnedObjectIdentityManifest",
    "clear_process_object_identity_manifests",
    "get_configured_object_identity_manifest",
]

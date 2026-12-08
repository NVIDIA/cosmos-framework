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

"""Archive a locally written checkpoint directory to an object store and record it with a marker.

A DCP checkpoint saves either to local disk or straight to the object store (``save_to_object_store``); this module
adds the third shape every production trainer ends up wanting -- write locally (fast, resumable from the node), then
copy the finished directory to a bucket -- together with the one artifact that makes the copy usable by retention:
an ``.uploaded`` marker written into the local directory LAST, after every object is in, recording the destination
and the per-file inventory (sizes; SHA-256 digests where the caller asked for them). Retention trusts the marker's
existence as "an archive copy exists", so a torn upload never produces one.

The marker JSON follows the protocol already used across posttrain runs (``posttrain.archive-marker.v1``: keys
``protocol``, ``destination``, ``files{size, sha256|None}``, ``manifest_sha256``), so existing readers and existing
markers on disk keep working; the destination identity is non-secret (endpoint authority, bucket, prefix).
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log

MARKER_NAME = ".uploaded"
MARKER_PROTOCOL = "posttrain.archive-marker.v1"
_MARKER_KEYS = frozenset({"protocol", "destination", "files", "manifest_sha256"})


@dataclass(frozen=True)
class UploadMarker:
    destination: dict[str, str]
    files: dict[str, dict[str, Any]]
    manifest_sha256: str | None


def destination_identity(bucket: str, prefix: str, credentials: str) -> dict[str, str]:
    """The non-secret identity of an archive destination: endpoint authority (from the credentials file), bucket and
    prefix. Two runs that share a prefix but not an endpoint are different destinations."""
    if not bucket or not prefix:
        raise ValueError("an archive destination needs a bucket and a prefix")
    with open(credentials, encoding="utf-8") as handle:
        payload = json.load(handle)
    endpoint_url = str(payload.get("endpoint_url") or "https://s3.amazonaws.com")
    parsed = urlsplit(endpoint_url if "://" in endpoint_url else f"https://{endpoint_url}")
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        raise ValueError(f"archive credentials have no endpoint authority: {credentials!r}")
    authority = f"{hostname}:{parsed.port}" if parsed.port is not None else hostname
    return {"kind": "object_store", "endpoint_authority": authority, "bucket": bucket, "prefix": prefix.strip("/")}


def archive_backend_key(credentials: str) -> str:
    """An easy_io S3 backend registered for ``credentials`` (idempotent)."""
    key = f"_ckpt_archive_{hashlib.md5(credentials.encode()).hexdigest()[:12]}"
    if key not in easy_io.backend_instances:
        easy_io.set_s3_backend(key=key, backend_args={"backend": "s3", "s3_credential_path": credentials})
    return key


def payload_inventory(local_dir: str) -> dict[str, int]:
    """Size of every file below ``local_dir`` that an archive must cover (the marker itself excluded)."""
    inventory: dict[str, int] = {}
    for root, _dirs, names in os.walk(local_dir):
        for name in names:
            path = os.path.join(root, name)
            relative = os.path.relpath(path, local_dir).replace(os.sep, "/")
            if relative in (MARKER_NAME, MARKER_NAME + ".tmp"):
                continue
            inventory[relative] = os.path.getsize(path)
    return inventory


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_upload_marker(
    local_dir: str,
    *,
    destination: Mapping[str, str],
    files: Mapping[str, Mapping[str, Any]],
    manifest_sha256: str | None = None,
) -> str:
    """Atomically write the marker (same-directory temporary, fsync, rename, fsync of the directory) and return its path.

    ``manifest_sha256`` is the digest of a hashed artifact manifest when the archived directory is a published
    artifact (posttrain's publication path writes it); a full checkpoint archive leaves it ``None``.
    """
    payload = {
        "protocol": MARKER_PROTOCOL,
        "destination": dict(destination),
        "files": {relative: dict(entry) for relative, entry in sorted(files.items())},
        "manifest_sha256": manifest_sha256,
    }
    path = os.path.join(local_dir, MARKER_NAME)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    # The rename is durable only once the directory entry is: fsync the directory as well. A filesystem that does not
    # support directory fsync says so (EINVAL / ENOTSUP) and that is not a failure of the marker; any other error
    # (EIO, a vanished directory) is one, and a strict publisher must see it.
    directory = os.open(local_dir, os.O_RDONLY)
    try:
        os.fsync(directory)
    except OSError as error:
        if error.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
    finally:
        os.close(directory)
    return path


def read_upload_marker(local_dir: str) -> UploadMarker | None:
    """The protocol marker of ``local_dir``, or ``None`` when there is none or it is not a protocol marker."""
    path = os.path.join(local_dir, MARKER_NAME)
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(value, dict) or value.get("protocol") != MARKER_PROTOCOL or set(value) != _MARKER_KEYS:
        return None
    destination, files = value["destination"], value["files"]
    if not isinstance(destination, dict) or not isinstance(files, dict):
        return None
    return UploadMarker(destination=dict(destination), files=dict(files), manifest_sha256=value["manifest_sha256"])


def upload_marker_covers(local_dir: str, destination: Mapping[str, str] | None = None) -> bool:
    """Whether the marker lists every payload file on disk at its current size (entries without a local file --
    optimizer state pruned after the archive -- are fine) and, when ``destination`` is given, binds exactly it.

    A marker left behind when a checkpoint directory was rewritten in place (a fallback resume re-saving the same
    iteration) stops covering as soon as a file's inventory or size changed; a rewrite that keeps every size is only
    caught by ``hash_files`` digests, which is why :class:`~...callbacks.checkpoint_archive.ArchiveCheckpoints`
    removes the marker before the checkpointer rewrites a directory.
    """
    marker = read_upload_marker(local_dir)
    if marker is None or (destination is not None and marker.destination != dict(destination)):
        return False
    for relative, size in payload_inventory(local_dir).items():
        entry = marker.files.get(relative)
        if entry is None or entry.get("size") != size:
            return False
    return True


def invalidate_upload_marker(local_dir: str) -> bool:
    """Remove the ``.uploaded`` marker of ``local_dir`` (and a half-written one); True when one was removed.

    Called before a checkpoint directory is rewritten in place, so a marker from the previous bytes can never vouch
    for the new ones; the new upload writes a fresh marker."""
    removed = False
    for name in (MARKER_NAME, MARKER_NAME + ".tmp"):
        path = os.path.join(local_dir, name)
        try:
            os.remove(path)
            removed = True
        except FileNotFoundError:
            pass
    return removed


def _upload_file(source: str, destination: str, backend_key: str | None) -> None:
    """Stream one local file to ``destination`` (an ``s3://`` URI) without reading it into memory.

    The generic ``easy_io.copyfile_from_local`` reads the whole file into a bytes object before the PUT, which for a
    multi-GB optimizer shard is a multi-GB host allocation on the archive thread. The object-store backends both own
    a client that uploads from a path (MSC's ``StorageClient.upload_file``; boto3's ``upload_file`` through the
    client's ``put`` when handed a path), so the file is streamed from disk; anything else falls back to the copy.
    """
    backend = easy_io.get_file_backend(destination, backend_key=backend_key)
    storage_client = getattr(backend, "_storage_client", None)
    translate = getattr(backend, "_translate_filepath", None)
    if storage_client is not None and hasattr(storage_client, "upload_file") and callable(translate):
        storage_client.upload_file(remote_path=translate(destination), local_path=source)  # MSC backend
        return
    client = getattr(backend, "_client", None)
    format_path, map_path = getattr(backend, "_format_path", None), getattr(backend, "_map_path", None)
    if client is not None and hasattr(client, "put") and callable(format_path) and callable(map_path):
        client.put(str(source), format_path(map_path(destination)))  # boto3 backend: a path selects upload_file
        return
    easy_io.copyfile_from_local(source, destination, backend_key=backend_key)


def upload_checkpoint_dir(
    local_dir: str,
    *,
    bucket: str,
    prefix: str,
    credentials: str,
    hash_files: bool = False,
) -> dict[str, Any]:
    """Copy ``local_dir`` to ``s3://bucket/prefix/`` and write the ``.uploaded`` marker last.

    Every object is written (never skipped for a same-size one already there: that may be another run's bytes, and
    the marker would then vouch for them). ``hash_files`` adds SHA-256 digests to the inventory, at the cost of
    reading every file twice; bulk model/optimizer archives usually leave it off. Raises on any failure; the caller
    decides whether an upload failure is fatal.
    """
    if not os.path.isdir(local_dir):
        raise FileNotFoundError(f"archive source is not a directory: {local_dir!r}")
    identity = destination_identity(bucket, prefix, credentials)
    key = archive_backend_key(credentials)
    uri = f"s3://{bucket}/{identity['prefix']}"
    log.info(f"[archive] uploading {local_dir} -> {uri}")
    # Object by object, each a plain PUT that replaces whatever is there: a retry after an interrupted upload, or a
    # re-archive after a fallback resume rewrote the checkpoint, must repair the remote copy (the backends'
    # ``copytree_from_local`` refuses an existing destination). The marker, written last, vouches only for this pass.
    files: dict[str, dict[str, Any]] = {}
    for relative, size in payload_inventory(local_dir).items():
        source = os.path.join(local_dir, relative)
        _upload_file(source, f"{uri}/{relative}", key)
        files[relative] = {"size": size, "sha256": file_sha256(source) if hash_files else None}
    marker = write_upload_marker(local_dir, destination=identity, files=files)
    log.info(f"[archive] {len(files)} objects archived to {uri}; marker {marker}")
    return {"destination": identity, "uri": uri, "files": files, "marker": marker}

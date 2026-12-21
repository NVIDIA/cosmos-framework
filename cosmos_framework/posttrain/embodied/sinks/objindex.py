# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Episode packages published to a :class:`~embodied.campaign_store.CampaignStore`.

``PackageSink`` writes each episode to local scratch with its usual publish protocol. On commit the
package's files are uploaded to ``_blobs/<task>/<package_id>/<publication>/`` and then an index
record is created at ``_index/<task>/<package_id>.json``. The index record is the publish event:

- it is created only if absent, so of several workers that ran one episode exactly one publishes;
- the outcome is a field of the record, never part of a key, so one episode cannot be filed
  under both outcomes by workers that disagreed;
- it is written after every blob is uploaded and verified, so a reader that sees it finds the bytes.

``already_landed`` answers from the index alone: local scratch only knows this worker's episodes.
A publish that fails raises from ``commit``, so the episode stays uncovered and its unit is handed
back; a lookup that fails reads as "not landed", which costs at most a re-run.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from cosmos_framework.posttrain.embodied.campaign_store import CampaignStore
from cosmos_framework.posttrain.embodied.registry import register_sink
from cosmos_framework.posttrain.embodied.sink import package_files, package_id_for, sha256_file
from cosmos_framework.posttrain.embodied.sinks.package import PackageEpisodeWriter, PackageSink
from cosmos_framework.posttrain.embodied.unit import EpisodeKey, Outcome

INDEX = "_index"
BLOBS = "_blobs"
SCHEMA = 1

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexEntry:
    """One published episode. ``files`` maps each uploaded name to its sha256."""

    schema: int
    package_id: str
    task: str
    suite: str
    instance: int
    seed: int
    attempt: int
    outcome: str
    success: bool
    length: int
    unit_id: str
    owner: str
    publication: str
    blob_prefix: str
    files: dict[str, str]

    def to_bytes(self) -> bytes:
        return (json.dumps(asdict(self), sort_keys=True, separators=(",", ":")) + "\n").encode()

    @classmethod
    def from_bytes(cls, payload: bytes) -> IndexEntry:
        raw = json.loads(payload)
        # Unknown keys are dropped so a newer writer's record stays readable; a missing one raises.
        return cls(**{name: raw[name] for name in cls.__dataclass_fields__})


def index_key(key: EpisodeKey) -> str:
    return f"{INDEX}/{key.task}/{package_id_for(key)}.json"


class PublishError(RuntimeError):
    """A committed episode could not be uploaded or indexed; it is not in the campaign."""


class _PublishingWriter:
    """A ``PackageEpisodeWriter`` whose commit also publishes the package."""

    def __init__(self, inner: PackageEpisodeWriter, sink: ObjIndexSink) -> None:
        self._inner = inner
        self._sink = sink

    def append(self, frame: Any) -> None:
        self._inner.append(frame)

    def abort(self, reason: str) -> None:
        self._inner.abort(reason)

    def commit(self, outcome: Outcome, metrics: Mapping[str, Any]) -> str:
        local = self._inner.commit(outcome, metrics)
        return self._sink.publish(self._inner.key, local.removeprefix("file://"))


class ObjIndexSink:
    """``PackageSink`` on local scratch plus publication to a campaign store. Registered as ``objindex``.

    ``root`` is local scratch; each process writes under its own ``<root>/<publication>`` so a
    restarted worker never publishes a predecessor's partial files.
    """

    wants_extrinsics = PackageSink.wants_extrinsics

    def __init__(self, root: str, *, store: CampaignStore, owner: str = "", **package_options: Any) -> None:
        self.publication = f"p{uuid.uuid4().hex[:16]}"
        self.owner = owner or f"{os.uname().nodename}-{self.publication}"
        self._store = store
        self._inner = PackageSink(os.path.join(root, self.publication), **package_options)
        self.root = self._inner.root
        self.published = 0
        self.lost = 0
        self._landed: dict[str, str] = {}
        self._lookup_failures = 0

    def open_episode(self, key: EpisodeKey, meta: Mapping[str, Any]) -> _PublishingWriter:
        writer = self._inner.open_episode(key, meta)
        assert isinstance(writer, PackageEpisodeWriter)
        return _PublishingWriter(writer, self)

    def already_landed(self, key: EpisodeKey) -> str | None:
        """The index record's URI, or ``None``. Never raises; see the module docstring."""
        ikey = index_key(key)
        if ikey in self._landed:
            return self._landed[ikey]
        try:
            found = self._store.read(ikey) is not None
        except Exception as exc:  # noqa: BLE001 -- a failed question reads as "not landed"
            self._lookup_failures += 1
            if self._lookup_failures == 1:
                log.warning("index lookup failed for %s (%s: %s); treated as not landed", ikey, type(exc).__name__, exc)
            return None
        if not found:
            return None
        self._landed[ikey] = self._store.uri(ikey)
        return self._landed[ikey]

    def publish(self, key: EpisodeKey, pkg_dir: str) -> str:
        """Upload ``pkg_dir`` and create its index record; return the URI of the winning record."""
        try:
            with open(os.path.join(pkg_dir, "episode.json"), "rb") as f:
                meta = json.load(f)
            names = [*package_files(meta["cameras"]), "READY"]
            files = {name: sha256_file(os.path.join(pkg_dir, name)) for name in names}
            blob_prefix = f"{BLOBS}/{key.task}/{package_id_for(key)}/{self.publication}"
            self._store.upload(pkg_dir, files, blob_prefix)
            entry = IndexEntry(
                schema=SCHEMA,
                package_id=package_id_for(key),
                task=key.task,
                suite=key.suite,
                instance=key.instance,
                seed=key.seed,
                attempt=key.attempt,
                outcome=str(meta["outcome"]),
                success=bool(meta["success"]),
                length=int(meta["length"]),
                unit_id=str(meta.get("unit_id", "")),
                owner=self.owner,
                publication=self.publication,
                blob_prefix=blob_prefix,
                files=files,
            )
            ikey = index_key(key)
            won = self._store.create(ikey, entry.to_bytes())
        except Exception as exc:
            raise PublishError(f"{package_id_for(key)}: {type(exc).__name__}: {exc}") from exc
        if won:
            self.published += 1
        else:
            self.lost += 1  # another worker published this episode first; ours is redundant
        # Published (by us or another worker): the local copy is no longer the only one.
        shutil.rmtree(pkg_dir, ignore_errors=True)
        self._landed[ikey] = self._store.uri(ikey)
        return self._landed[ikey]

    def heartbeat(self, snapshot: Mapping[str, Any]) -> None:
        self._inner.heartbeat(snapshot)

    def close(self) -> None:
        self._inner.close()


register_sink("objindex", ObjIndexSink)

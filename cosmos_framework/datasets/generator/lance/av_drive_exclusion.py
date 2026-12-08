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

"""Checked-in lists of whole AV drives held out of Lance training pools.

A drive is the recording UUID at the start of a MADS clip key, which ends the row's
``source_sample_id``: ``...tar:<drive_uuid>_<start>_<end>``; ``mads_clip_keys`` is the one parser
for it, shared with the radar tokenizer's drive exclusions. Excluding a drive removes
every clip of it, so a re-cut window of a held-out drive cannot come back into training.

A multiview spec opts in by naming one list (``LanceMultiviewDatasetSpec.drive_exclusion``).
The row-index cache builder then drops the drives' rows and records the list's SHA-256 in the
cache metadata, and the loader refuses a cache whose recorded SHA-256 differs from the spec's.

The radar tokenizer applies the same list through its own pinned exclusion caches
(``tools/tokenizer/radar/build_radar_lance_exclusion_cache.py``), which read it with
:func:`load_av_drive_exclusion_file`, so one list, one reader and one parser serve both.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from cosmos_framework.datasets.generator.lance.mads_clip_keys import drive_ids_of

DRIVE_EXCLUSION_SHA256_KEY = "drive_exclusion_sha256"
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_NAME_PATTERN = re.compile(r"^[a-z0-9_]+$")
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_DRIVE_ID_PATTERN = re.compile(rf"^{_UUID}$")
_GROUP_STATUSES = ("active", "placeholder")
_REPO_ROOT = Path(__file__).resolve().parents[6]


@dataclass
class AvDriveExclusion:
    """One pinned, versioned drive list: a repository-relative path and the file's SHA-256.

    Not frozen, like ``MultiviewRig``: it travels inside the spec in the training config, and the
    trainer's config save (``LazyConfig.save_yaml``) rewrites every config leaf, which a frozen
    dataclass (a read-only config node) refuses.
    """

    name: str
    path: str
    sha256: str

    def __post_init__(self) -> None:
        if _NAME_PATTERN.fullmatch(self.name) is None:
            raise ValueError(f"Drive exclusion name {self.name!r} must contain only a-z, 0-9 and '_'.")
        if _SHA256_PATTERN.fullmatch(self.sha256) is None:
            raise ValueError("Drive exclusion sha256 must be a lowercase SHA-256 digest.")


@dataclass(frozen=True)
class LoadedAvDriveExclusion:
    """The validated contents of one drive list."""

    drive_ids: frozenset[str]
    dataset_ids: tuple[str, ...]


def load_av_drive_exclusion_file(
    path: str | Path, sha256: str | None = None
) -> tuple[AvDriveExclusion, LoadedAvDriveExclusion]:
    """Read a drive list by path (repository-relative or absolute) and return its pin and contents.

    The list's name comes from the file. ``sha256`` (of the file bytes), when given, must match; when
    omitted the file's own digest is used, as the radar loader does for its lists.
    """
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = _REPO_ROOT / resolved
    payload = resolved.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if sha256 is not None and sha256 != digest:
        raise ValueError(f"Drive exclusion {str(resolved)!r} has sha256={digest}; expected {sha256}.")
    document = json.loads(payload)
    name = document.get("name") if isinstance(document, dict) else None
    if not isinstance(name, str):
        raise ValueError(f"{str(resolved)!r} is not a drive exclusion list (no name).")
    exclusion = AvDriveExclusion(name=name, path=str(path), sha256=digest)
    return exclusion, load_av_drive_exclusion(exclusion)


def load_av_drive_exclusion(exclusion: AvDriveExclusion) -> LoadedAvDriveExclusion:
    """Read the list, verify its pinned checksum and schema, and return the active drives (memoized)."""
    return _load_av_drive_exclusion(exclusion.name, exclusion.path, exclusion.sha256)


@lru_cache(maxsize=None)
def _load_av_drive_exclusion(name: str, path: str, sha256: str) -> LoadedAvDriveExclusion:
    exclusion = AvDriveExclusion(name=name, path=path, sha256=sha256)
    manifest_path = Path(exclusion.path)
    if not manifest_path.is_absolute():
        manifest_path = _REPO_ROOT / manifest_path
    payload = manifest_path.read_bytes()
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    if observed_sha256 != exclusion.sha256:
        raise ValueError(
            f"Drive exclusion {str(manifest_path)!r} has sha256={observed_sha256}; expected {exclusion.sha256}."
        )
    document = json.loads(payload)
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError("Drive exclusion requires schema_version=1.")
    if document.get("name") != exclusion.name:
        raise ValueError(f"Drive exclusion name {document.get('name')!r} does not match {exclusion.name!r}.")
    dataset_ids = document.get("dataset_ids")
    if not isinstance(dataset_ids, list) or not dataset_ids or not all(isinstance(d, str) and d for d in dataset_ids):
        raise ValueError("Drive exclusion requires a nonempty dataset_ids list.")
    groups = document.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Drive exclusion requires a nonempty groups list.")

    drive_ids: set[str] = set()
    pending_ids: set[str] = set()
    group_names: set[str] = set()
    for group in groups:
        name = group.get("name") if isinstance(group, dict) else None
        if not isinstance(name, str) or not name or name in group_names:
            raise ValueError("Drive exclusion groups need unique nonempty names.")
        group_names.add(name)
        status = group.get("status")
        drives = group.get("drives")
        if status not in _GROUP_STATUSES or not isinstance(drives, list):
            raise ValueError(f"Drive exclusion group {name!r} needs a status in {_GROUP_STATUSES} and a drives list.")
        if status == "placeholder" and drives:
            raise ValueError(f"Placeholder group {name!r} must not list drives; mark it active first.")
        pending = group.get("pending_drives", [])
        if not isinstance(pending, list) or (pending and status != "placeholder"):
            raise ValueError(f"Group {name!r}: pending_drives is a list that only a placeholder group may carry.")
        for drive in pending:
            pending_id = drive.get("drive_id") if isinstance(drive, dict) else None
            if not isinstance(pending_id, str) or _DRIVE_ID_PATTERN.fullmatch(pending_id) is None:
                raise ValueError(f"Placeholder group {name!r} has an invalid pending drive_id {pending_id!r}.")
            pending_ids.add(pending_id)
        if status == "active" and not drives:
            raise ValueError(f"Active group {name!r} must list at least one drive.")
        if group.get("drive_count") != len(drives):
            raise ValueError(f"Drive exclusion group {name!r} drive_count does not match its drives.")
        for drive in drives:
            drive_id = drive.get("drive_id") if isinstance(drive, dict) else None
            if not isinstance(drive_id, str) or _DRIVE_ID_PATTERN.fullmatch(drive_id) is None:
                raise ValueError(f"Drive exclusion group {name!r} has an invalid drive_id {drive_id!r}.")
            if drive_id in drive_ids:
                raise ValueError(f"Drive {drive_id} is listed more than once.")
            drive_ids.add(drive_id)
    if pending_ids & drive_ids:
        raise ValueError("A drive cannot be both pending sign-off and listed by an active group.")
    if document.get("excluded_drive_count") != len(drive_ids):
        raise ValueError("Drive exclusion excluded_drive_count does not match the listed drives.")
    return LoadedAvDriveExclusion(drive_ids=frozenset(drive_ids), dataset_ids=tuple(dataset_ids))


def drive_exclusion_keep_mask(
    source_sample_ids: pa.Array | pa.ChunkedArray,
    dataset_ids: pa.Array | pa.ChunkedArray,
    exclusion: LoadedAvDriveExclusion,
) -> tuple[pa.Array, list[str], dict[str, int]]:
    """Return a keep mask that drops every row of a listed drive.

    Also returns the drive ID of each removed row and, per dataset, the rows outside the list's
    datasets: those are kept unchecked, and the cache metadata reports them. A covered row whose ``source_sample_id`` is not a MADS clip key
    fails the build, because its drive cannot be checked. A row outside the list's datasets (including
    a null ``dataset_id``) whose ``source_sample_id`` is a clip key of a listed drive also fails the
    build: a held-out drive under a renamed or missing dataset ID means the list's scope no longer
    describes the table, and keeping the row would put the drive back into training.
    """
    source_sample_ids = (
        pa.chunked_array([source_sample_ids]) if isinstance(source_sample_ids, pa.Array) else source_sample_ids
    )
    dataset_ids = pa.chunked_array([dataset_ids]) if isinstance(dataset_ids, pa.Array) else dataset_ids
    in_scope = pc.fill_null(
        pc.is_in(dataset_ids, value_set=pa.array(exclusion.dataset_ids, type=dataset_ids.type)), False
    )
    parsed_drive_ids = drive_ids_of(source_sample_ids)
    unparsed = pc.and_(in_scope, pc.is_null(parsed_drive_ids))
    unparsed_rows = int(pc.sum(pc.cast(unparsed, pa.int64())).as_py() or 0)
    if unparsed_rows:
        example = source_sample_ids.filter(unparsed)[0].as_py()
        raise ValueError(
            f"{unparsed_rows} row(s) of datasets {exclusion.dataset_ids} do not end in a MADS clip key; "
            f"for example {example!r}. Their drives cannot be checked against the exclusion."
        )
    listed = pc.fill_null(
        pc.is_in(parsed_drive_ids, value_set=pa.array(sorted(exclusion.drive_ids), type=pa.string())), False
    )
    out_of_scope_listed = pc.and_(pc.invert(in_scope), listed)
    out_of_scope_listed_rows = int(pc.sum(pc.cast(out_of_scope_listed, pa.int64())).as_py() or 0)
    if out_of_scope_listed_rows:
        examples = source_sample_ids.filter(out_of_scope_listed)[:3].to_pylist()
        found_in = sorted({str(d) for d in dataset_ids.filter(out_of_scope_listed).to_pylist()})
        raise ValueError(
            f"{out_of_scope_listed_rows} row(s) outside datasets {exclusion.dataset_ids} (dataset_id in {found_in}) "
            f"are clips of listed held-out drives; for example {examples}. Publish a new list version whose "
            "dataset_ids cover them, or narrow the spec filter, so these drives cannot train."
        )
    excluded = pc.and_(in_scope, listed)
    unchecked = pc.value_counts(dataset_ids.filter(pc.invert(in_scope))).to_pylist()
    unchecked_rows = {str(entry["values"]): int(entry["counts"]) for entry in unchecked}
    return pc.invert(excluded).combine_chunks(), parsed_drive_ids.filter(excluded).to_pylist(), unchecked_rows


def sample_ids_sha256(sample_ids: list[str]) -> str:
    """Hash sorted sample IDs, each followed by LF: the multiview selection-pin convention."""
    digest = hashlib.sha256()
    for sample_id in sorted(sample_ids):
        digest.update(sample_id.encode("utf-8") + b"\n")
    return digest.hexdigest()


def drive_exclusion_cache_metadata(
    exclusion: AvDriveExclusion,
    loaded: LoadedAvDriveExclusion,
    *,
    rows_before: int,
    excluded_drive_ids: list[str],
    unchecked_rows: dict[str, int],
) -> dict[str, str]:
    """Schema metadata that makes a drive-excluded cache self-describing and verifiable."""
    return {
        "drive_exclusion_name": exclusion.name,
        "drive_exclusion_path": exclusion.path,
        DRIVE_EXCLUSION_SHA256_KEY: exclusion.sha256,
        "drive_exclusion_drive_count": str(len(loaded.drive_ids)),
        "drive_exclusion_dataset_ids": ",".join(loaded.dataset_ids),
        "drive_exclusion_rows_before": str(rows_before),
        "drive_exclusion_excluded_rows": str(len(excluded_drive_ids)),
        "drive_exclusion_excluded_drives_present": str(len(set(excluded_drive_ids))),
        # Rows of datasets outside the list's scope, by dataset: kept without a drive check.
        "drive_exclusion_unchecked_rows": json.dumps(dict(sorted(unchecked_rows.items()))),
    }

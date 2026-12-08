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

"""Benchmark bundle resolution for the vision reconstruction quality benchmark.

The benchmark inputs live in one versioned, self-contained bundle::

    <bundle>/manifest.json                      # index + codec params + palettes
    <bundle>/depth/<bench>/<key>.npz            # depth, [mask], min_depth, max_depth, crop
    <bundle>/depth_completed/<bench>/<key>.npz  # refined, sp_valid (KITTI / ETH3D)
    <bundle>/normal/<bench>/<key>.npz           # normal, mask
    <bundle>/seg/<bench>/<key>.npz              # label
    <bundle>/sha256_manifest.json               # sizes + digests of every payload file

The canonical copy lives on the GB200 benchmark bucket:
``s3://<benchmark-bucket>/tokenizer/vision_reconstruction/v1/``
(credential ``operator-provided credential file``, the same one used for the
tokenizer checkpoints). ``resolve_bundle`` either uses an explicit local
``--data_root`` or syncs the required files from the mirror into the shared
tokenizer cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cosmos_framework.runtime.io.tokenizer.uniae_paths import resolve_cache_root
from cosmos_framework.runtime.logging import log

REMOTE_BUCKET = os.environ.get("COSMOS_TOKENIZER_BENCHMARK_BUCKET", "")
REMOTE_PREFIX = "tokenizer/vision_reconstruction/v1"
MANIFEST_FILENAME = "manifest.json"
SHA256_MANIFEST_FILENAME = "sha256_manifest.json"
BUNDLE_MANIFEST_SHA256 = "5b9cf3d905f74b7ac2c68071f2b07da922b119da84a35eb4e8649b04ec99cd27"
BUNDLE_SHA256_MANIFEST_SHA256 = "540fc7b5baee1758425d18ebc5d8fc5dba3c6a2bbe0526454ed84099c4b854f2"
DOWNLOAD_WORKERS = 16

TASKS = ("depth", "normal", "seg")
# Depth benchmarks whose sensor GT is sparse (LiDAR / sparse SfM). Their raw
# reconstruction scores measure GT sparsity artifacts, not the tokenizer; the
# benchmark substitutes the densely completed protocol where available.
SPARSE_DEPTH_BENCHMARKS = ("kitti", "eth3d", "nuscenes")


def default_data_credential_path() -> str:
    """Default credential path for benchmark data (same bucket family as checkpoints)."""
    return str(Path(__file__).resolve().parents[5] / "credentials" / "gcp_training.secret")


@dataclass(frozen=True)
class BundleItem:
    """One benchmark sample: a GT payload file within the bundle."""

    task: str
    benchmark: str
    key: str

    @property
    def relpath(self) -> str:
        return f"{self.task}/{self.benchmark}/{self.key}.npz"


class VisionBenchmarkBundle:
    """A locally materialized benchmark bundle."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        manifest_path = self.root / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Bundle manifest not found: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as f:
            self.manifest: dict[str, Any] = json.load(f)
        if int(self.manifest.get("schema", 0)) != 1:
            raise ValueError(f"Unsupported bundle schema: {self.manifest.get('schema')!r}")

    # ------------------------------------------------------------------ index
    def benchmarks(self, task: str) -> list[str]:
        return sorted(self.manifest["items"][task])

    def items(self, task: str, benchmarks: list[str] | None = None, limit: int = 0) -> list[BundleItem]:
        """Deterministically ordered items for one task (optionally a benchmark subset)."""
        index = self.manifest["items"][task]
        selected = sorted(index) if benchmarks is None else benchmarks
        unknown = [b for b in selected if b not in index]
        if unknown:
            raise ValueError(f"Unknown {task} benchmarks {unknown}; bundle has {sorted(index)}")
        out: list[BundleItem] = []
        for bench in selected:
            keys = index[bench]
            if limit > 0:
                keys = keys[:limit]
            out.extend(BundleItem(task, bench, key) for key in keys)
        return out

    def has_completed_depth(self, benchmark: str) -> bool:
        return benchmark in self.manifest.get("completed_depth_benchmarks", [])

    @property
    def depth_codec_params(self) -> dict[str, float | str]:
        return dict(self.manifest["depth_codec"])

    def seg_palette(self, benchmark: str) -> np.ndarray:
        return np.asarray(self.manifest["seg_palette"][benchmark], dtype=np.float64)

    # ---------------------------------------------------------------- loaders
    def _npz(self, relpath: str) -> Path:
        path = self.root / relpath
        if not path.is_file():
            raise FileNotFoundError(f"Bundle payload missing: {path}")
        return path

    def load_depth(self, item: BundleItem) -> dict[str, Any]:
        with np.load(self._npz(item.relpath), allow_pickle=False) as z:
            return {
                "depth": z["depth"].astype(np.float64),
                "mask": z["mask"].astype(bool) if "mask" in z.files else None,
                "min_depth": float(z["min_depth"]),
                "max_depth": float(z["max_depth"]),
                "crop": str(z["crop"]),
            }

    def load_depth_completed(self, item: BundleItem) -> dict[str, Any]:
        """Densely completed depth field + the mask of surviving sensor pixels."""
        relpath = f"depth_completed/{item.benchmark}/{item.key}.npz"
        with np.load(self._npz(relpath), allow_pickle=False) as z:
            return {
                "refined": z["refined"].astype(np.float64),
                "sp_valid": z["sp_valid"].astype(bool),
            }

    def load_normal(self, item: BundleItem) -> dict[str, Any]:
        with np.load(self._npz(item.relpath), allow_pickle=False) as z:
            return {
                "normal": z["normal"].astype(np.float32),
                "mask": z["mask"].astype(bool),
            }

    def load_seg(self, item: BundleItem) -> np.ndarray:
        with np.load(self._npz(item.relpath), allow_pickle=False) as z:
            return z["label"].astype(np.int32)


# --------------------------------------------------------------------- mirror
def _s3_client(credential_path: str | None) -> Any:
    import boto3
    from botocore.config import Config

    resolved = credential_path or default_data_credential_path()
    if not Path(resolved).expanduser().is_file():
        raise FileNotFoundError(
            f"vision reconstruction quality benchmark data requires S3 credentials at {resolved}. "
            "Mount the repo credentials directory before running, or pass --data_root "
            "pointing at a locally staged bundle."
        )
    with open(resolved, "r") as f:
        credentials = json.load(f)
    # GCS's S3-compatibility layer rejects AWS flexible checksums / aws-chunked
    # uploads that recent boto3 sends by default; restrict both to required-only.
    config = Config(request_checksum_calculation="when_required", response_checksum_validation="when_required")
    return boto3.client("s3", config=config, **credentials)


def _sha256_file(path: Path) -> str:
    """Return the SHA256 digest of one local file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_matches_digest(path: Path, expected_sha256: str, expected_size: int | None = None) -> bool:
    """Return whether one cached file has the exact expected size and digest."""
    if not path.is_file():
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    return _sha256_file(path) == expected_sha256


def _download_verified_file(
    s3_client: Any,
    relpath: str,
    local_path: Path,
    *,
    expected_sha256: str,
    expected_size: int | None = None,
) -> None:
    """Atomically materialize one file and require its exact pinned identity."""
    if _file_matches_digest(local_path, expected_sha256, expected_size):
        return
    local_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{local_path.name}.", dir=local_path.parent)
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        s3_client.download_file(REMOTE_BUCKET, f"{REMOTE_PREFIX}/{relpath}", str(temporary_path))
        if not _file_matches_digest(temporary_path, expected_sha256, expected_size):
            actual_size = temporary_path.stat().st_size
            actual_sha256 = _sha256_file(temporary_path)
            raise ValueError(
                f"Vision benchmark payload identity mismatch for {relpath}: expected "
                f"size={expected_size}, sha256={expected_sha256}; got size={actual_size}, sha256={actual_sha256}."
            )
        temporary_path.replace(local_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _load_checksum_entries(
    cache_root: Path,
    *,
    expected_manifest_sha256: str,
) -> dict[str, dict[str, int | str]]:
    """Load the pinned bundle checksum manifest and validate its schema."""
    checksum_manifest_path = cache_root / SHA256_MANIFEST_FILENAME
    if not _file_matches_digest(checksum_manifest_path, expected_manifest_sha256):
        raise ValueError(
            "Vision benchmark checksum-manifest digest mismatch: "
            f"expected {expected_manifest_sha256}, got "
            f"{_sha256_file(checksum_manifest_path) if checksum_manifest_path.is_file() else 'missing'}."
        )
    with checksum_manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("manifest_version") != "1.0" or not isinstance(payload.get("files"), dict):
        raise ValueError(f"Unsupported vision benchmark checksum manifest: {checksum_manifest_path}.")
    return payload["files"]


def _selected_payload_relpaths(bundle: VisionBenchmarkBundle, items: list[BundleItem]) -> list[str]:
    """Validate selected keys and return their complete payload path set."""
    manifest_items = bundle.manifest["items"]
    wanted: list[str] = []
    for item in items:
        benchmark_items = manifest_items.get(item.task, {}).get(item.benchmark)
        if not isinstance(benchmark_items, list) or item.key not in benchmark_items:
            raise ValueError(f"Vision canary item is absent from the source manifest: {item!r}.")
        wanted.append(item.relpath)
        if item.task == "depth" and bundle.has_completed_depth(item.benchmark):
            wanted.append(f"depth_completed/{item.benchmark}/{item.key}.npz")
    return wanted


def _selected_payload_identities(
    checksum_entries: dict[str, dict[str, int | str]],
    wanted: list[str],
) -> dict[str, tuple[int, str]]:
    """Resolve and validate size/SHA identities for every selected payload."""
    identities: dict[str, tuple[int, str]] = {}
    for relpath in wanted:
        entry = checksum_entries.get(relpath)
        if not isinstance(entry, dict):
            raise ValueError(f"Vision benchmark checksum manifest has no entry for selected payload {relpath}.")
        size_bytes = entry.get("size_bytes")
        sha256 = entry.get("sha256")
        if not isinstance(size_bytes, int) or size_bytes <= 0:
            raise ValueError(f"Vision benchmark checksum manifest has invalid size for {relpath}: {size_bytes!r}.")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError(f"Vision benchmark checksum manifest has invalid SHA256 for {relpath}: {sha256!r}.")
        identities[relpath] = (size_bytes, sha256)
    return identities


def validate_bundle_items(
    cache_root: Path,
    items: list[BundleItem],
    *,
    source_manifest_sha256: str,
    source_sha256_manifest_sha256: str,
) -> None:
    """Fail closed unless both manifests and every selected payload are pinned."""
    manifest_path = cache_root / MANIFEST_FILENAME
    if not _file_matches_digest(manifest_path, source_manifest_sha256):
        raise ValueError(
            f"Vision benchmark source manifest digest mismatch: expected {source_manifest_sha256}, got "
            f"{_sha256_file(manifest_path) if manifest_path.is_file() else 'missing'}."
        )
    bundle = VisionBenchmarkBundle(cache_root)
    wanted = _selected_payload_relpaths(bundle, items)
    checksum_entries = _load_checksum_entries(
        cache_root,
        expected_manifest_sha256=source_sha256_manifest_sha256,
    )
    identities = _selected_payload_identities(checksum_entries, wanted)
    mismatches = [
        relpath
        for relpath, (size_bytes, sha256) in identities.items()
        if not _file_matches_digest(cache_root / relpath, sha256, size_bytes)
    ]
    if mismatches:
        raise ValueError(f"Vision benchmark selected payload identity mismatch: {mismatches}.")


def sync_bundle_from_mirror(
    cache_root: Path,
    credential_path: str | None,
    tasks: list[str],
    benchmarks: list[str] | None = None,
) -> Path:
    """Materialize the bundle files needed by ``tasks`` into ``cache_root``.

    Every manifest and payload is checked against the pinned bundle SHA256
    identities. Call from a single process (rank 0) and barrier before other
    ranks read the cache.
    """
    client = _s3_client(credential_path)
    _download_verified_file(
        client,
        MANIFEST_FILENAME,
        cache_root / MANIFEST_FILENAME,
        expected_sha256=BUNDLE_MANIFEST_SHA256,
    )
    _download_verified_file(
        client,
        SHA256_MANIFEST_FILENAME,
        cache_root / SHA256_MANIFEST_FILENAME,
        expected_sha256=BUNDLE_SHA256_MANIFEST_SHA256,
    )
    bundle = VisionBenchmarkBundle(cache_root)

    selected_items: list[BundleItem] = []
    for task in tasks:
        selected_items.extend(bundle.items(task, benchmarks=_intersect(benchmarks, bundle.benchmarks(task))))

    wanted = _selected_payload_relpaths(bundle, selected_items)
    checksum_entries = _load_checksum_entries(
        cache_root,
        expected_manifest_sha256=BUNDLE_SHA256_MANIFEST_SHA256,
    )
    identities = _selected_payload_identities(checksum_entries, wanted)
    stale = [
        relpath
        for relpath, (size_bytes, sha256) in identities.items()
        if not _file_matches_digest(cache_root / relpath, sha256, size_bytes)
    ]
    if stale:
        log.info(f"Vision benchmark bundle: downloading {len(stale)} files from s3://{REMOTE_BUCKET}/{REMOTE_PREFIX}")
        with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            futures = [
                pool.submit(
                    _download_verified_file,
                    client,
                    relpath,
                    cache_root / relpath,
                    expected_sha256=identities[relpath][1],
                    expected_size=identities[relpath][0],
                )
                for relpath in stale
            ]
            for future in futures:
                future.result()
    validate_bundle_items(
        cache_root,
        selected_items,
        source_manifest_sha256=BUNDLE_MANIFEST_SHA256,
        source_sha256_manifest_sha256=BUNDLE_SHA256_MANIFEST_SHA256,
    )
    return cache_root


def sync_bundle_items_from_mirror(
    cache_root: Path,
    credential_path: str | None,
    items: list[BundleItem],
    *,
    source_manifest_sha256: str,
    source_sha256_manifest_sha256: str,
) -> Path:
    """Materialize only an explicitly pinned subset of bundle items.

    The manifest digest prevents a tracked canary selection from being applied
    to a different bundle revision. Call this on rank zero, then synchronize
    before other ranks open the selected payloads.
    """
    client = _s3_client(credential_path)
    _download_verified_file(
        client,
        MANIFEST_FILENAME,
        cache_root / MANIFEST_FILENAME,
        expected_sha256=source_manifest_sha256,
    )
    _download_verified_file(
        client,
        SHA256_MANIFEST_FILENAME,
        cache_root / SHA256_MANIFEST_FILENAME,
        expected_sha256=source_sha256_manifest_sha256,
    )
    bundle = VisionBenchmarkBundle(cache_root)
    wanted = _selected_payload_relpaths(bundle, items)
    checksum_entries = _load_checksum_entries(
        cache_root,
        expected_manifest_sha256=source_sha256_manifest_sha256,
    )
    identities = _selected_payload_identities(checksum_entries, wanted)
    stale = [
        relpath
        for relpath, (size_bytes, sha256) in identities.items()
        if not _file_matches_digest(cache_root / relpath, sha256, size_bytes)
    ]
    if stale:
        log.info(
            f"Vision online canary: downloading {len(stale)} selected files from s3://{REMOTE_BUCKET}/{REMOTE_PREFIX}"
        )
        with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            futures = [
                pool.submit(
                    _download_verified_file,
                    client,
                    relpath,
                    cache_root / relpath,
                    expected_sha256=identities[relpath][1],
                    expected_size=identities[relpath][0],
                )
                for relpath in stale
            ]
            for future in futures:
                future.result()
    validate_bundle_items(
        cache_root,
        items,
        source_manifest_sha256=source_manifest_sha256,
        source_sha256_manifest_sha256=source_sha256_manifest_sha256,
    )
    return cache_root


def _intersect(requested: list[str] | None, available: list[str]) -> list[str] | None:
    if requested is None:
        return None
    return [benchmark for benchmark in requested if benchmark in available]


def resolve_bundle(
    data_root: str | None,
    credential_path: str | None,
    tasks: list[str],
    benchmarks: list[str] | None = None,
    download: bool = True,
) -> VisionBenchmarkBundle:
    """Return a usable, cryptographically verified local benchmark bundle."""
    cache_root = Path(data_root).expanduser() if data_root else resolve_cache_root() / "vision_benchmark" / "v1"
    if download and data_root is None:
        sync_bundle_from_mirror(cache_root, credential_path, tasks, benchmarks)
    bundle = VisionBenchmarkBundle(cache_root)
    selected_items: list[BundleItem] = []
    for task in tasks:
        selected_items.extend(bundle.items(task, benchmarks=_intersect(benchmarks, bundle.benchmarks(task))))
    validate_bundle_items(
        cache_root,
        selected_items,
        source_manifest_sha256=BUNDLE_MANIFEST_SHA256,
        source_sha256_manifest_sha256=BUNDLE_SHA256_MANIFEST_SHA256,
    )
    return bundle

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

from __future__ import annotations

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cosmos_framework.checkpoint.uniae.checkpoint_io import load_local_torch_checkpoint
from cosmos_framework.data.tokenizer.visual.dataset_identity import build_dataset_identity
from cosmos_framework.evaluation.tokenizer.model_runners import Wan2pt2EvalRunner
from cosmos_framework.evaluation.tokenizer.visual.offline.common import (
    _DTYPE_MAP,
    DEFAULT_VIDEO_ENCODE_CHUNK_SIZE_BEFORE_PADDING,
    DEFAULT_VIDEO_PAD_FRAMES,
    DEFAULT_VIDEO_PIXEL_TRIM,
    MOVIREC_FRAMES_PER_VIDEO,
    MOVIREC_OFFICIAL_FPS,
    build_model_phase_speed_results,
    dist,
    logging,
    tqdm,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction import (
    _build_dense_eval_runtime,
    _new_model_timing_stats,
    _reconstruct_uniae_dense_media,
    _reconstruct_video_with_boundary_padding,
    _reduce_model_timing_stats,
    _timed_model_call,
)
from cosmos_framework.evaluation.tokenizer.visual.sample_coverage import (
    batch_sample_keys,
    build_executed_sample_manifest,
    gather_sample_keys,
)
from cosmos_framework.runtime.io.tokenizer.uniae_paths import resolve_checkpoint_cache_root

MOVIREC_REMOTE_BUCKET: str = "bucket"
MOVIREC_REMOTE_PREFIX: str = "datasets/movirec_fps15_256p/v1"
MOVIREC_REMOTE_MANIFEST_FILENAME: str = "sha256_manifest.json"
MOVIREC_MANIFEST_VERSION: str = "1.0"
MOVIREC_CACHE_SYNC_TIMEOUT_SECONDS: float = 3600.0
MOVIREC_CACHE_SYNC_POLL_SECONDS: float = 2.0
MOVIREC_DOWNLOAD_WORKERS: int = 8
MOVIREC_VIDEO_PATCH_DIRNAME: str = "video-patches"
MOVIREC_EXPECTED_FRAMES: int = MOVIREC_FRAMES_PER_VIDEO
MOVIREC_SOURCE_FPS: int = MOVIREC_OFFICIAL_FPS
MOVIREC_EXPECTED_HEIGHT: int = 256
MOVIREC_EXPECTED_WIDTH: int = 256
MOVIREC_WAN_TEMPORAL_ALIGNMENT: int = 4
MOVIREC_JEDI_CONFIG_FILENAME: str = "vith16_ssv2_16x2x3.yaml"
MOVIREC_JEDI_ENCODER_FILENAME: str = "vith16.pth.tar"
MOVIREC_JEDI_PROBE_FILENAME: str = "ssv2-probe.pth.tar"
MOVIREC_JEDI_DIRNAME: str = "jedi_vjepa_h16"


def _align_up(value: int, multiple: int) -> int:
    """Round ``value`` up to the nearest positive multiple."""
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}.")
    return int(math.ceil(value / multiple) * multiple)


def _target_4n_plus_1_frames(num_frames: int, temporal_alignment: int = MOVIREC_WAN_TEMPORAL_ALIGNMENT) -> int:
    """Return the smallest ``1 + k * temporal_alignment`` length covering ``num_frames``."""
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")
    remaining_frames = max(num_frames - 1, 0)
    return 1 + _align_up(remaining_frames, temporal_alignment)


def _movirec_jedi_dtype(precision: str, device: torch.device) -> torch.dtype:
    """Return the JEDi scorer dtype for a requested eval precision."""
    if device.type != "cuda":
        return torch.float32
    return _DTYPE_MAP[precision]


def _normalize_movirec_frame_count(
    video: torch.Tensor,
    *,
    video_path: Path,
    expected_frames: int = MOVIREC_EXPECTED_FRAMES,
) -> torch.Tensor:
    """Make one decoded MoViRec video exactly 75 frames without fabricating missing content."""
    if video.ndim != 4:
        raise ValueError(f"Expected decoded MoViRec video with shape [T,H,W,C], got {tuple(video.shape)}.")

    num_frames = int(video.shape[0])
    if num_frames == expected_frames:
        return video

    logging.warning(
        f"MoViRec decode frame count mismatch for {video_path}: got {num_frames}, expected {expected_frames}."
    )
    if num_frames > expected_frames:
        return video[:expected_frames].contiguous()  # [75,H,W,C]

    raise ValueError(
        f"MoViRec source clip {video_path} decoded only {num_frames} frames; "
        f"the official protocol requires at least {expected_frames}."
    )


def read_movirec_video_with_metadata(video_path: Path) -> tuple[torch.Tensor, int, int]:
    """Decode one MoViRec MP4 and return normalized frames plus decode metadata."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open MoViRec video: {video_path}")

    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # [H,W,3]
            frames.append(frame_rgb)
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"MoViRec video decoded to zero frames: {video_path}")

    video = torch.from_numpy(np.stack(frames, axis=0))  # [T,H,W,3]
    decoded_frames = int(video.shape[0])
    decode_mismatch = int(decoded_frames != MOVIREC_EXPECTED_FRAMES)
    video = _normalize_movirec_frame_count(video, video_path=video_path)  # [75,H,W,3]
    height, width = int(video.shape[1]), int(video.shape[2])
    if (height, width) != (MOVIREC_EXPECTED_HEIGHT, MOVIREC_EXPECTED_WIDTH):
        raise ValueError(
            "MoViRec official evaluation does not resize videos. "
            f"Expected {MOVIREC_EXPECTED_WIDTH}x{MOVIREC_EXPECTED_HEIGHT}, got {width}x{height} for {video_path}."
        )
    return video.contiguous(), decode_mismatch, decoded_frames  # [75,256,256,3], int, int


def _default_movirec_credential_path() -> str:
    """Return the default S3-compatible GCS credential path for MoViRec assets."""
    return str(Path(__file__).resolve().parents[5] / "credentials" / "team_gcs_cosmos.secret")


def _get_movirec_s3_client(credential_path: str | None) -> Any:
    """Build an S3-compatible client for the internal MoViRec GCS mirror."""
    import boto3

    resolved_credential_path = credential_path or _default_movirec_credential_path()
    if not Path(resolved_credential_path).expanduser().is_file():
        raise FileNotFoundError(
            f"MoViRec requires GCS credentials at {resolved_credential_path}. "
            "Mount the repo credentials directory on the cluster before running this task."
        )
    with open(resolved_credential_path, "r") as credential_file:
        credentials = json.load(credential_file)
    return boto3.client("s3", **credentials)


def _movirec_remote_uri() -> str:
    """Return the pinned GCS URI for this MoViRec artifact version."""
    return f"s3://{MOVIREC_REMOTE_BUCKET}/{MOVIREC_REMOTE_PREFIX}/"


def _movirec_remote_key(relative_path: str) -> str:
    """Return the PBSS object key for one MoViRec mirror-relative path."""
    return f"{MOVIREC_REMOTE_PREFIX}/{relative_path}"


def _movirec_manifest_error(manifest: Mapping[str, Any]) -> str | None:
    """Return a validation error for a MoViRec manifest, or ``None`` when valid."""
    if manifest.get("benchmark") != "rec_movirec_fps15_256p":
        return f"benchmark={manifest.get('benchmark')!r}"
    if manifest.get("version") != MOVIREC_MANIFEST_VERSION:
        return f"version={manifest.get('version')!r}"
    if manifest.get("remote_prefix") != _movirec_remote_uri():
        return f"remote_prefix={manifest.get('remote_prefix')!r}"
    if int(manifest.get("file_count", -1)) != len(manifest.get("files", [])):
        return "file_count does not match files length"
    return None


def _manifest_entry_size(entry: Mapping[str, Any]) -> int:
    """Read a manifest entry's file size across manifest schema revisions."""
    size = entry.get("size_bytes", entry.get("size"))
    if size is None:
        raise KeyError(f"MoViRec manifest entry is missing size_bytes/size: {entry}")
    return int(size)


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest for one local file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_manifest_entry_file(local_path: Path, entry: Mapping[str, Any], *, verify_sha256: bool) -> bool:
    """Return whether one local file matches its manifest size and optional SHA-256."""
    if not local_path.is_file() or local_path.stat().st_size != _manifest_entry_size(entry):
        return False
    if verify_sha256 and _sha256_file(local_path) != str(entry["sha256"]):
        return False
    return True


def _download_movirec_remote_file(
    *,
    s3_client: Any,
    relative_path: str,
    local_path: Path,
    download: bool,
) -> Path:
    """Download one mirrored MoViRec file unless it is already cached."""
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path
    if not download:
        raise FileNotFoundError(f"Required MoViRec mirrored file is missing from cache: {local_path}")

    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_suffix(f"{local_path.suffix}.tmp")
    s3_client.download_file(MOVIREC_REMOTE_BUCKET, _movirec_remote_key(relative_path), str(tmp_path))
    tmp_path.replace(local_path)
    return local_path


def _load_movirec_remote_manifest(
    *,
    cache_root: Path,
    s3_client: Any,
    download: bool,
) -> dict[str, Any]:
    """Load the internal MoViRec checksum manifest from local cache or GCS."""
    manifest_path = cache_root / MOVIREC_REMOTE_MANIFEST_FILENAME
    _download_movirec_remote_file(
        s3_client=s3_client,
        relative_path=MOVIREC_REMOTE_MANIFEST_FILENAME,
        local_path=manifest_path,
        download=download,
    )
    with manifest_path.open("r") as manifest_file:
        manifest = json.load(manifest_file)
    manifest_error = _movirec_manifest_error(manifest)
    if manifest_error is not None and download:
        manifest_path.unlink(missing_ok=True)
        _download_movirec_remote_file(
            s3_client=s3_client,
            relative_path=MOVIREC_REMOTE_MANIFEST_FILENAME,
            local_path=manifest_path,
            download=download,
        )
        with manifest_path.open("r") as manifest_file:
            manifest = json.load(manifest_file)
        manifest_error = _movirec_manifest_error(manifest)
    if manifest_error is not None:
        raise ValueError(f"Invalid MoViRec manifest in {manifest_path}: {manifest_error}.")
    return manifest


def _manifest_file_entries(manifest: Mapping[str, Any], prefix: str) -> list[dict[str, Any]]:
    """Return sorted manifest entries under one relative-path prefix."""
    entries = [entry for entry in manifest["files"] if str(entry["path"]).startswith(prefix)]
    return sorted(entries, key=lambda entry: str(entry["path"]))


def _manifest_file_entry(manifest: Mapping[str, Any], relative_path: str) -> Mapping[str, Any]:
    """Return one manifest entry by relative path."""
    for entry in manifest["files"]:
        if str(entry["path"]) == relative_path:
            return entry
    raise KeyError(f"MoViRec manifest does not contain {relative_path!r}.")


def _list_movirec_remote_keys(s3_client: Any, prefix: str) -> set[str]:
    """List all GCS keys under one MoViRec object prefix."""
    keys: set[str] = set()
    kwargs: dict[str, Any] = {"Bucket": MOVIREC_REMOTE_BUCKET, "Prefix": prefix}
    while True:
        response = s3_client.list_objects_v2(**kwargs)
        keys.update(str(item["Key"]) for item in response.get("Contents", []))
        if not response.get("IsTruncated"):
            return keys
        kwargs["ContinuationToken"] = response["NextContinuationToken"]


def _assert_remote_video_prefix_matches_manifest(s3_client: Any, manifest: Mapping[str, Any]) -> None:
    """Fail if GCS contains video MP4s outside the pinned manifest contract."""
    manifest_keys = {
        _movirec_remote_key(str(entry["path"]))
        for entry in _manifest_file_entries(manifest, f"{MOVIREC_VIDEO_PATCH_DIRNAME}/")
    }
    remote_keys = {
        key
        for key in _list_movirec_remote_keys(s3_client, _movirec_remote_key(f"{MOVIREC_VIDEO_PATCH_DIRNAME}/"))
        if key.endswith(".mp4")
    }
    missing_keys = manifest_keys - remote_keys
    extra_keys = remote_keys - manifest_keys
    if missing_keys or extra_keys:
        raise ValueError(
            "MoViRec PBSS video prefix does not match sha256_manifest.json: "
            f"missing={sorted(missing_keys)[:5]}, extra={sorted(extra_keys)[:5]}."
        )


def _assert_local_video_prefix_matches_manifest(video_dir: Path, video_paths: list[Path]) -> None:
    """Fail if a local MoViRec cache contains non-manifest MP4 files."""
    expected_paths = {path.resolve() for path in video_paths}
    actual_paths = {path.resolve() for path in video_dir.glob("*.mp4") if not path.name.startswith(".")}
    extra_paths = actual_paths - expected_paths
    missing_paths = expected_paths - actual_paths
    if missing_paths or extra_paths:
        raise ValueError(
            "Local MoViRec video cache does not match sha256_manifest.json: "
            f"missing={sorted(str(path) for path in missing_paths)[:5]}, "
            f"extra={sorted(str(path) for path in extra_paths)[:5]}."
        )


def _is_movirec_cache_complete(
    cache_root: Path,
    manifest: Mapping[str, Any],
    prefix: str,
    *,
    verify_sha256: bool = True,
) -> bool:
    """Return whether cached files under ``prefix`` match the manifest sizes."""
    for entry in _manifest_file_entries(manifest, prefix):
        local_path = cache_root / str(entry["path"])
        if not _verify_manifest_entry_file(local_path, entry, verify_sha256=verify_sha256):
            return False
    return True


def _download_movirec_manifest_entries(
    *,
    cache_root: Path,
    manifest: Mapping[str, Any],
    prefix: str,
    s3_client: Any,
    download: bool,
    verify_sha256: bool,
) -> None:
    """Populate local cache files for one manifest prefix."""
    entries_to_download: list[dict[str, Any]] = []
    for entry in _manifest_file_entries(manifest, prefix):
        relative_path = str(entry["path"])
        local_path = cache_root / relative_path
        if _verify_manifest_entry_file(local_path, entry, verify_sha256=verify_sha256):
            continue
        if local_path.exists():
            if not download:
                raise ValueError(f"Cached MoViRec file does not match manifest entry: {local_path}")
            local_path.unlink()
        entries_to_download.append(entry)

    if not entries_to_download:
        return

    def download_entry(entry: Mapping[str, Any]) -> Path:
        relative_path = str(entry["path"])
        local_path = cache_root / relative_path
        _download_movirec_remote_file(
            s3_client=s3_client,
            relative_path=relative_path,
            local_path=local_path,
            download=download,
        )
        if not _verify_manifest_entry_file(local_path, entry, verify_sha256=verify_sha256):
            raise ValueError(f"Downloaded MoViRec file does not match manifest entry: {local_path}")
        return local_path

    max_workers = min(MOVIREC_DOWNLOAD_WORKERS, len(entries_to_download))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(download_entry, entry) for entry in entries_to_download]
        for future in as_completed(futures):
            future.result()


def _resolve_local_movirec_video_paths(
    local_dir: str | None,
) -> list[Path]:
    """Return lexicographically sorted local MoViRec paths for tests and explicit overrides."""
    if local_dir is None:
        raise ValueError("local_dir must be set for local MoViRec path resolution.")
    candidate = Path(local_dir).expanduser()
    video_dir = candidate / MOVIREC_VIDEO_PATCH_DIRNAME
    if not video_dir.is_dir():
        video_dir = candidate
    video_paths = sorted((path for path in video_dir.glob("*.mp4") if not path.name.startswith(".")), key=str)
    if not video_paths:
        raise ValueError(f"No MoViRec MP4 files found under {video_dir}.")
    return video_paths


def _resolve_movirec_manifest_video_paths(
    *,
    cache_dir: str | None,
    download: bool,
    s3_credential: str | None,
    verify_sha256: bool,
) -> list[Path]:
    """Resolve MoViRec video paths from the pinned PBSS manifest."""
    cache_root = Path(cache_dir).expanduser() if cache_dir is not None else resolve_checkpoint_cache_root() / "movirec"
    mirror_video_dir = cache_root / MOVIREC_VIDEO_PATCH_DIRNAME
    s3_client = _get_movirec_s3_client(s3_credential)
    manifest = _load_movirec_remote_manifest(cache_root=cache_root, s3_client=s3_client, download=download)
    if download:
        _assert_remote_video_prefix_matches_manifest(s3_client, manifest)
    if not _is_movirec_cache_complete(
        cache_root,
        manifest,
        f"{MOVIREC_VIDEO_PATCH_DIRNAME}/",
        verify_sha256=verify_sha256,
    ):
        _download_movirec_manifest_entries(
            cache_root=cache_root,
            manifest=manifest,
            prefix=f"{MOVIREC_VIDEO_PATCH_DIRNAME}/",
            s3_client=s3_client,
            download=download,
            verify_sha256=verify_sha256,
        )
    video_paths = [
        cache_root / str(entry["path"]) for entry in _manifest_file_entries(manifest, f"{MOVIREC_VIDEO_PATCH_DIRNAME}/")
    ]
    _assert_local_video_prefix_matches_manifest(mirror_video_dir, video_paths)
    return video_paths


def resolve_movirec_video_paths(
    *,
    local_dir: str | None,
    cache_dir: str | None,
    max_videos: int | None = None,
    download: bool = True,
    s3_credential: str | None = None,
    verify_sha256: bool = True,
) -> list[Path]:
    """Return lexicographically sorted MoViRec video patch paths."""
    if local_dir is not None:
        video_paths = _resolve_local_movirec_video_paths(local_dir)
    else:
        video_paths = _resolve_movirec_manifest_video_paths(
            cache_dir=cache_dir,
            download=download,
            s3_credential=s3_credential,
            verify_sha256=verify_sha256,
        )
    if max_videos is not None:
        video_paths = video_paths[:max_videos]
    return video_paths


def _wait_for_movirec_video_cache(
    *,
    local_dir: str | None,
    cache_dir: str | None,
    max_videos: int | None,
    s3_credential: str | None,
    verify_sha256: bool,
) -> list[Path]:
    """Wait for rank 0 to populate the shared MoViRec video cache without using NCCL."""
    deadline = time.monotonic() + MOVIREC_CACHE_SYNC_TIMEOUT_SECONDS
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            return resolve_movirec_video_paths(
                local_dir=local_dir,
                cache_dir=cache_dir,
                max_videos=max_videos,
                download=False,
                s3_credential=s3_credential,
                verify_sha256=verify_sha256,
            )
        except (FileNotFoundError, ValueError) as exc:
            last_error = exc
            time.sleep(MOVIREC_CACHE_SYNC_POLL_SECONDS)
    raise TimeoutError(
        f"Timed out waiting for MoViRec video cache after {MOVIREC_CACHE_SYNC_TIMEOUT_SECONDS} seconds."
    ) from last_error


class MoViRecVideoDataset(Dataset):
    """Small local MoViRec MP4 dataset."""

    video_paths: list[Path]

    def __init__(self, video_paths: list[Path]) -> None:
        super().__init__()
        self.video_paths = list(video_paths)

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        video_path = self.video_paths[index]
        frames, decode_mismatch, decoded_frames = read_movirec_video_with_metadata(
            video_path
        )  # [75,256,256,3], int, int
        return {
            "__key__": video_path.name,
            "frames": frames,
            "decode_mismatch": decode_mismatch,
            "decoded_frames": decoded_frames,
        }


def _resolve_jedi_file(
    explicit_path: str | None,
    *,
    cache_dir: Path,
    filename: str,
    download: bool,
    s3_client: Any,
) -> Path:
    """Resolve one JEDi scorer asset from an explicit path or local cache."""
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"MoViRec JEDi asset does not exist: {path}")
        return path
    return _download_movirec_remote_file(
        s3_client=s3_client,
        relative_path=f"{MOVIREC_JEDI_DIRNAME}/{filename}",
        local_path=cache_dir / filename,
        download=download,
    )


def resolve_movirec_jedi_paths(
    *,
    cache_dir: str | None,
    config_path: str | None,
    encoder_weights_path: str | None,
    probe_weights_path: str | None,
    download: bool,
    s3_credential: str | None = None,
    verify_sha256: bool = True,
) -> tuple[Path, Path, Path]:
    """Resolve all JEDi V-JEPA assets used by the MoViRec notebook."""
    cache_root = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else resolve_checkpoint_cache_root() / "movirec" / MOVIREC_JEDI_DIRNAME
    )
    if config_path is not None and encoder_weights_path is not None and probe_weights_path is not None:
        explicit_paths = (
            Path(config_path).expanduser(),
            Path(encoder_weights_path).expanduser(),
            Path(probe_weights_path).expanduser(),
        )
        missing_paths = [str(path) for path in explicit_paths if not path.exists()]
        if missing_paths:
            raise FileNotFoundError(f"MoViRec JEDi assets do not exist: {missing_paths}")
        return explicit_paths

    default_paths = (
        cache_root / MOVIREC_JEDI_CONFIG_FILENAME,
        cache_root / MOVIREC_JEDI_ENCODER_FILENAME,
        cache_root / MOVIREC_JEDI_PROBE_FILENAME,
    )
    if (
        config_path is None
        and encoder_weights_path is None
        and probe_weights_path is None
        and all(path.is_file() and path.stat().st_size > 0 for path in default_paths)
    ):
        if not verify_sha256:
            return default_paths
        manifest_cache_root = cache_root.parent if cache_root.name == MOVIREC_JEDI_DIRNAME else cache_root
        s3_client = _get_movirec_s3_client(s3_credential)
        manifest = _load_movirec_remote_manifest(
            cache_root=manifest_cache_root,
            s3_client=s3_client,
            download=download,
        )
        if _is_movirec_cache_complete(
            manifest_cache_root,
            manifest,
            f"{MOVIREC_JEDI_DIRNAME}/",
            verify_sha256=True,
        ):
            return default_paths

    manifest_cache_root = cache_root.parent if cache_root.name == MOVIREC_JEDI_DIRNAME else cache_root
    s3_client = _get_movirec_s3_client(s3_credential)
    manifest = _load_movirec_remote_manifest(cache_root=manifest_cache_root, s3_client=s3_client, download=download)
    if config_path is None and encoder_weights_path is None and probe_weights_path is None:
        _download_movirec_manifest_entries(
            cache_root=manifest_cache_root,
            manifest=manifest,
            prefix=f"{MOVIREC_JEDI_DIRNAME}/",
            s3_client=s3_client,
            download=download,
            verify_sha256=verify_sha256,
        )
        return default_paths

    resolved_config_path = _resolve_jedi_file(
        config_path,
        cache_dir=cache_root,
        filename=MOVIREC_JEDI_CONFIG_FILENAME,
        download=download,
        s3_client=s3_client,
    )
    resolved_encoder_weights = _resolve_jedi_file(
        encoder_weights_path,
        cache_dir=cache_root,
        filename=MOVIREC_JEDI_ENCODER_FILENAME,
        download=download,
        s3_client=s3_client,
    )
    resolved_probe_weights = _resolve_jedi_file(
        probe_weights_path,
        cache_dir=cache_root,
        filename=MOVIREC_JEDI_PROBE_FILENAME,
        download=download,
        s3_client=s3_client,
    )
    for path in (resolved_config_path, resolved_encoder_weights, resolved_probe_weights):
        if not path.is_relative_to(manifest_cache_root):
            continue
        relative_path = str(path.relative_to(manifest_cache_root))
        entry = _manifest_file_entry(manifest, relative_path)
        if not _verify_manifest_entry_file(path, entry, verify_sha256=verify_sha256):
            raise ValueError(f"MoViRec JEDi file does not match manifest entry: {path}")
    return resolved_config_path, resolved_encoder_weights, resolved_probe_weights


def _wait_for_movirec_jedi_paths(
    *,
    cache_dir: str | None,
    config_path: str | None,
    encoder_weights_path: str | None,
    probe_weights_path: str | None,
    s3_credential: str | None,
    verify_sha256: bool,
) -> tuple[Path, Path, Path]:
    """Wait for rank 0 to populate shared JEDi files without using NCCL."""
    deadline = time.monotonic() + MOVIREC_CACHE_SYNC_TIMEOUT_SECONDS
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            return resolve_movirec_jedi_paths(
                cache_dir=cache_dir,
                config_path=config_path,
                encoder_weights_path=encoder_weights_path,
                probe_weights_path=probe_weights_path,
                download=False,
                s3_credential=s3_credential,
                verify_sha256=verify_sha256,
            )
        except (FileNotFoundError, ValueError) as exc:
            last_error = exc
            time.sleep(MOVIREC_CACHE_SYNC_POLL_SECONDS)
    raise TimeoutError(
        f"Timed out waiting for MoViRec JEDi cache after {MOVIREC_CACHE_SYNC_TIMEOUT_SECONDS} seconds."
    ) from last_error


def _clean_jedi_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip JEDi checkpoint prefixes used by the notebook loader."""
    return {key.replace("module.", "").replace("backbone.", ""): value for key, value in state_dict.items()}


def _torch_load_weights(path: Path) -> dict[str, Any]:
    """Load a PyTorch checkpoint with the safest arguments available in this environment."""
    checkpoint = load_local_torch_checkpoint(path, map_location="cpu", mmap=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected checkpoint dict in {path}, got {type(checkpoint)!r}.")
    return checkpoint


def _read_config_key(mapping: Mapping[str, Any], *names: str) -> Any:
    """Read one config value while tolerating upstream key-case drift."""
    for name in names:
        if name in mapping:
            return mapping[name]
    raise KeyError(f"None of the config keys {names} were found.")


def _load_jedi_state(
    module: torch.nn.Module,
    checkpoint_path: Path,
    checkpoint_key: str,
    *,
    fallback_checkpoint_keys: tuple[str, ...] = (),
    allowed_missing_keys: set[str] | None = None,
    allowed_unexpected_keys: set[str] | None = None,
) -> None:
    """Load one JEDi state dict into a local module."""
    checkpoint = _torch_load_weights(checkpoint_path)
    selected_checkpoint_key = checkpoint_key
    if selected_checkpoint_key not in checkpoint:
        for fallback_key in fallback_checkpoint_keys:
            if fallback_key in checkpoint:
                selected_checkpoint_key = fallback_key
                break
        else:
            candidate_keys = (checkpoint_key, *fallback_checkpoint_keys)
            raise KeyError(f"Checkpoint {checkpoint_path} does not contain any of keys {candidate_keys}.")

    state = _clean_jedi_state_dict(checkpoint[selected_checkpoint_key])
    module_state = module.state_dict()
    for key, value in state.items():
        if key not in module_state:
            continue
        if tuple(value.shape) != tuple(module_state[key].shape):
            raise ValueError(
                f"Shape mismatch while loading {checkpoint_path}:{selected_checkpoint_key} for key {key}: "
                f"checkpoint has {tuple(value.shape)}, module expects {tuple(module_state[key].shape)}."
            )

    result = module.load_state_dict(state, strict=False)
    missing_keys = set(result.missing_keys)
    unexpected_keys = set(result.unexpected_keys)
    allowed_missing = allowed_missing_keys or set()
    allowed_unexpected = allowed_unexpected_keys or set()
    unallowed_missing = missing_keys - allowed_missing
    unallowed_unexpected = unexpected_keys - allowed_unexpected
    if unallowed_missing or unallowed_unexpected:
        raise ValueError(
            f"Unexpected JEDi load result for {checkpoint_path}:{selected_checkpoint_key}: "
            f"missing={sorted(missing_keys)}, unexpected={sorted(unexpected_keys)}."
        )
    logging.info(f"Loaded MoViRec JEDi checkpoint {checkpoint_path}: {result}")


class MoViRecJediVjepaScorer(torch.nn.Module):
    """JEDi V-JEPA-H/16 pooled feature scorer used by the MoViRec notebook."""

    encoder: torch.nn.Module
    classifier: torch.nn.Module

    def __init__(
        self,
        *,
        config_path: Path,
        encoder_weights_path: Path,
        probe_weights_path: Path,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()

        import yaml

        # The V-JEPA probe models live in the internal cosmos_embed1 project; the public release raises here.
        raise RuntimeError("the MoViRec V-JEPA probe is not available in the public release")


    @torch.inference_mode()
    def forward(self, video: torch.Tensor) -> torch.Tensor:  # video: [B,3,T,H,W], returns [B,D]
        if video.ndim != 5 or int(video.shape[1]) != 3:
            raise ValueError(f"Expected JEDi input with shape [B,3,T,H,W], got {tuple(video.shape)}.")
        tokens = self.encoder(video)  # [B,N,D]
        pooled = self.classifier.pooler(tokens).squeeze(1)  # [B,D]
        return pooled  # [B,D]


def build_movirec_jedi_scorer(
    *,
    cache_dir: str | None,
    config_path: str | None,
    encoder_weights_path: str | None,
    probe_weights_path: str | None,
    device: torch.device,
    rank: int,
    world_size: int,
    s3_credential: str | None,
    verify_sha256: bool = True,
    dtype: torch.dtype = torch.bfloat16,
) -> MoViRecJediVjepaScorer:
    """Build the local JEDi scorer, coordinating downloads across ranks."""
    if world_size == 1:
        resolved_paths = resolve_movirec_jedi_paths(
            cache_dir=cache_dir,
            config_path=config_path,
            encoder_weights_path=encoder_weights_path,
            probe_weights_path=probe_weights_path,
            download=True,
            s3_credential=s3_credential,
            verify_sha256=verify_sha256,
        )
    else:
        if rank == 0:
            resolved_paths = resolve_movirec_jedi_paths(
                cache_dir=cache_dir,
                config_path=config_path,
                encoder_weights_path=encoder_weights_path,
                probe_weights_path=probe_weights_path,
                download=True,
                s3_credential=s3_credential,
                verify_sha256=verify_sha256,
            )
        else:
            resolved_paths = _wait_for_movirec_jedi_paths(
                cache_dir=cache_dir,
                config_path=config_path,
                encoder_weights_path=encoder_weights_path,
                probe_weights_path=probe_weights_path,
                s3_credential=s3_credential,
                verify_sha256=verify_sha256,
            )
    return MoViRecJediVjepaScorer(
        config_path=resolved_paths[0],
        encoder_weights_path=resolved_paths[1],
        probe_weights_path=resolved_paths[2],
        device=device,
        dtype=dtype,
    )


def _align_movirec_media_for_wan2pt2(media: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pad dense Wan media to the ``1 + 4N`` temporal contract."""
    if media.ndim != 5:
        raise ValueError(f"Expected dense media with shape [B,C,T,H,W], got {tuple(media.shape)}.")

    original_frames = int(media.shape[2])
    target_frames = _target_4n_plus_1_frames(original_frames)
    temporal_padding = target_frames - original_frames
    if temporal_padding == 0:
        return media, original_frames

    last_frame = media[:, :, -1:].repeat(1, 1, temporal_padding, 1, 1)  # [B,C,P,H,W]
    padded_media = torch.cat([media, last_frame], dim=2).contiguous()  # [B,C,T_pad,H,W]
    return padded_media, original_frames


def _align_movirec_media_for_uniae(media: torch.Tensor, patch_size: tuple[int, int, int]) -> tuple[torch.Tensor, int]:
    """Pad dense UniAE media to the tokenizer patch grid without changing the official source clip."""
    if media.ndim != 5:
        raise ValueError(f"Expected dense media with shape [B,T,H,W,C], got {tuple(media.shape)}.")

    patch_frames, patch_height, patch_width = patch_size
    if patch_frames <= 0 or patch_height <= 0 or patch_width <= 0:
        raise ValueError(f"patch_size entries must be positive, got {patch_size}.")
    if int(media.shape[2]) % patch_height != 0 or int(media.shape[3]) % patch_width != 0:
        raise ValueError(
            "MoViRec official evaluation does not resize videos for UniAE. "
            f"Input shape {tuple(media.shape)} is not divisible by patch_size={patch_size}."
        )

    original_frames = int(media.shape[1])
    target_frames = _align_up(original_frames, patch_frames)
    temporal_padding = target_frames - original_frames
    if temporal_padding == 0:
        return media, original_frames

    last_frame = media[:, -1:].repeat(1, temporal_padding, 1, 1, 1)  # [B,P,H,W,C]
    padded_media = torch.cat([media, last_frame], dim=1).contiguous()  # [B,T_pad,H,W,C]
    return padded_media, original_frames


def shard_movirec_video_paths(video_paths: list[Path], rank: int, world_size: int) -> list[Path]:
    """Shard sorted MoViRec paths with the same deterministic policy as TokenBench-style evals."""
    if rank < 0:
        raise ValueError(f"rank must be non-negative, got {rank}.")
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    if rank >= world_size:
        raise ValueError(f"rank={rank} must be smaller than world_size={world_size}.")
    return list(video_paths[rank::world_size])


def _reconstruct_movirec_wan2pt2(
    model: Wan2pt2EvalRunner,
    video_0_1: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    model_timing: dict[str, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, int]:
    """Run Wan 2.2 reconstruction for one MoViRec batch."""
    source_0_1 = video_0_1.to(device=device, dtype=torch.float32, non_blocking=True)  # [B,3,75,256,256]
    media = source_0_1.to(dtype=dtype).mul(2.0).sub(1.0)  # [B,3,75,256,256]
    padded_media, original_frames = _align_movirec_media_for_wan2pt2(media)  # [B,3,T_pad,256,256], int

    local_timing = model_timing if model_timing is not None else _new_model_timing_stats()
    start_total_seconds = float(local_timing["model_total_seconds"])
    latent = _timed_model_call(local_timing, "encode", device, lambda: model.encode(padded_media))  # [B,Z,Tz,Hz,Wz]
    reconstruction = _timed_model_call(
        local_timing, "decode", device, lambda: model.decode(latent)
    )  # [B,3,T_pad,256,256]
    elapsed_seconds = float(local_timing["model_total_seconds"]) - start_total_seconds

    reconstruction_frames = int(reconstruction.shape[2])
    if reconstruction_frames < original_frames:
        raise ValueError(
            f"Wan 2.2 MoViRec reconstruction returned {reconstruction_frames} frames; "
            f"the official protocol requires {original_frames}."
        )
    actual_scored_frames = original_frames

    reconstruction = reconstruction[:, :, :actual_scored_frames].contiguous()  # [B,3,T_score,256,256]
    reconstruction_0_1 = reconstruction.float().clamp(-1.0, 1.0).add(1.0).mul(0.5)  # [B,3,T_score,256,256]
    source_0_1 = source_0_1[:, :, :actual_scored_frames].float().contiguous()  # [B,3,T_score,256,256]
    return source_0_1, reconstruction_0_1, elapsed_seconds, actual_scored_frames


def _reconstruct_movirec_uniae(
    model: Any,
    dense_runtime: Any | None,
    video_0_1: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    pad_frames: int = DEFAULT_VIDEO_PAD_FRAMES,
    encode_chunk_size_before_padding: int = DEFAULT_VIDEO_ENCODE_CHUNK_SIZE_BEFORE_PADDING,
    pixel_trim: bool = DEFAULT_VIDEO_PIXEL_TRIM,
    model_timing: dict[str, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, int]:
    """Run UniAE reconstruction for one MoViRec batch."""
    if pad_frames < 0:
        raise ValueError(f"pad_frames must be non-negative, got {pad_frames}.")

    source_0_1 = video_0_1.to(device=device, dtype=torch.float32, non_blocking=True)  # [B,3,75,256,256]
    dense_media = source_0_1.permute(0, 2, 3, 4, 1).contiguous()  # [B,75,256,256,3]
    media = dense_media.to(dtype=dtype).mul(2.0).sub(1.0)  # [B,75,256,256,3]
    original_frames = int(media.shape[1])

    local_timing = model_timing if model_timing is not None else _new_model_timing_stats()
    start_total_seconds = float(local_timing["model_total_seconds"])
    if pad_frames > 0:
        reconstruction = _reconstruct_video_with_boundary_padding(
            model=model,
            dense_runtime=dense_runtime,
            dense_input=media,
            pad_frames=pad_frames,
            encode_chunk_size_before_padding=encode_chunk_size_before_padding,
            pixel_trim=pixel_trim,
            model_timing=local_timing,
        )  # [B,75,256,256,3]
    else:
        padded_media, original_frames = _align_movirec_media_for_uniae(
            media,
            tuple(model.network.patch_size),
        )  # [B,T_pad,256,256,3], int
        reconstruction = _reconstruct_uniae_dense_media(
            model,
            dense_runtime,
            padded_media,
            local_timing,
        )  # [B,T_pad,256,256,3]
    elapsed_seconds = float(local_timing["model_total_seconds"]) - start_total_seconds

    reconstruction_frames = int(reconstruction.shape[1])
    if reconstruction_frames < original_frames:
        raise ValueError(
            f"UniAE MoViRec reconstruction returned {reconstruction_frames} frames; "
            f"the official protocol requires {original_frames}."
        )
    actual_scored_frames = original_frames

    reconstruction = reconstruction[:, :actual_scored_frames].contiguous()  # [B,T_score,256,256,3]
    reconstruction_0_1 = reconstruction.float().clamp(-1.0, 1.0).add(1.0).mul(0.5)  # [B,T_score,256,256,3]
    reconstruction_0_1 = reconstruction_0_1.permute(0, 4, 1, 2, 3).contiguous()  # [B,3,T_score,256,256]
    source_0_1 = source_0_1[:, :, :actual_scored_frames].float().contiguous()  # [B,3,T_score,256,256]
    return source_0_1, reconstruction_0_1, elapsed_seconds, actual_scored_frames


def _accumulate_movirec_feature_mse(
    source_features: torch.Tensor,
    reconstruction_features: torch.Tensor,
) -> tuple[float, int]:
    """Return fp64 squared-error sum and element count for one feature batch."""
    if source_features.shape != reconstruction_features.shape:
        raise ValueError(
            "MoViRec feature shapes must match before MSE accumulation, "
            f"got {tuple(source_features.shape)} and {tuple(reconstruction_features.shape)}."
        )
    diff = source_features.to(torch.float64) - reconstruction_features.to(torch.float64)  # [B,D]
    squared_error_sum = float(diff.square().sum().item())
    return squared_error_sum, int(diff.numel())


def _resolve_movirec_paths_for_rank(
    *,
    local_dir: str | None,
    cache_dir: str | None,
    max_videos: int | None,
    rank: int,
    world_size: int,
    s3_credential: str | None,
    verify_sha256: bool,
) -> list[Path]:
    """Resolve MoViRec paths once on rank 0, then shard deterministically."""
    if world_size == 1:
        video_paths = resolve_movirec_video_paths(
            local_dir=local_dir,
            cache_dir=cache_dir,
            max_videos=max_videos,
            download=True,
            s3_credential=s3_credential,
            verify_sha256=verify_sha256,
        )
    else:
        if rank == 0:
            video_paths = resolve_movirec_video_paths(
                local_dir=local_dir,
                cache_dir=cache_dir,
                max_videos=max_videos,
                download=True,
                s3_credential=s3_credential,
                verify_sha256=verify_sha256,
            )
        else:
            video_paths = _wait_for_movirec_video_cache(
                local_dir=local_dir,
                cache_dir=cache_dir,
                max_videos=max_videos,
                s3_credential=s3_credential,
                verify_sha256=verify_sha256,
            )
    return shard_movirec_video_paths(video_paths, rank, world_size)


def _evaluate_movirec_feature_mse(
    *,
    video_paths: list[Path],
    reconstruct_batch: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, float, int]],
    jedi_scorer: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_batches: int | None,
    rank: int,
    world_size: int,
    jedi_dtype: torch.dtype,
    model_timing: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run the MoViRec decode/reconstruct/JEDi scoring loop for one reconstruction backend."""
    if hasattr(jedi_scorer, "eval"):
        jedi_scorer.eval()
    if model_timing is None:
        model_timing = _new_model_timing_stats()

    local_dataset_entries = [
        {
            "key": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in video_paths
    ]
    if world_size == 1:
        gathered_dataset_entries: list[list[dict[str, object]] | None] = [local_dataset_entries]
    else:
        gathered_dataset_entries = [None] * world_size
        dist.all_gather_object(gathered_dataset_entries, local_dataset_entries)
    dataset_entries = sorted(
        [entry for rank_entries in gathered_dataset_entries if rank_entries is not None for entry in rank_entries],
        key=lambda entry: str(entry["key"]),
    )
    dataset_entries_sha256 = hashlib.sha256(
        json.dumps(dataset_entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    movirec_dataset_identity = build_dataset_identity(
        "movirec_selected_videos_v1",
        selected_video_count=len(dataset_entries),
        selected_videos_sha256=dataset_entries_sha256,
    )

    dataset = MoViRecVideoDataset(video_paths)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        shuffle=False,
        drop_last=False,
    )

    local_squared_error_sum = 0.0
    local_feature_elements = 0
    local_samples = 0
    local_vae_time_seconds = 0.0
    local_decode_mismatch_count = 0
    local_min_scored_frames = 1_000_000_000
    local_max_scored_frames = 0
    local_sample_keys: list[str] = []
    local_sample_key_errors: list[str] = []

    dataloader_iter = iter(dataloader)
    batch_idx = 0
    if rank == 0:
        pbar = tqdm(total=len(dataloader), desc="MoViRec")

    while True:
        if max_batches is not None and batch_idx >= max_batches:
            break
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            break

        try:
            local_sample_keys.extend(batch_sample_keys(batch))
        except (TypeError, UnicodeDecodeError, ValueError) as error:
            local_sample_key_errors.append(f"batch {batch_idx}: {error}")

        frames = batch["frames"]  # [B,75,256,256,3]
        video_0_1 = frames.to(device=device, dtype=torch.float32, non_blocking=True).div(255.0)  # [B,75,256,256,3]
        video_0_1 = video_0_1.permute(0, 4, 1, 2, 3).contiguous()  # [B,3,75,256,256]

        source_0_1, reconstruction_0_1, vae_elapsed, actual_scored_frames = reconstruct_batch(
            video_0_1
        )  # [B,3,T_score,256,256], [B,3,T_score,256,256], float, int

        source_features = jedi_scorer(source_0_1.to(dtype=jedi_dtype))  # [B,D]
        reconstruction_features = jedi_scorer(reconstruction_0_1.to(dtype=jedi_dtype))  # [B,D]
        squared_error_sum, feature_elements = _accumulate_movirec_feature_mse(
            source_features,
            reconstruction_features,
        )

        local_squared_error_sum += squared_error_sum
        local_feature_elements += feature_elements
        local_samples += int(source_0_1.shape[0])
        local_vae_time_seconds += vae_elapsed
        local_decode_mismatch_count += int(batch["decode_mismatch"].sum().item())
        local_min_scored_frames = min(local_min_scored_frames, actual_scored_frames)
        local_max_scored_frames = max(local_max_scored_frames, actual_scored_frames)
        batch_idx += 1
        if rank == 0:
            pbar.update(1)

    if rank == 0:
        pbar.close()

    float_stats = torch.tensor(
        [local_squared_error_sum, local_vae_time_seconds],
        device=device,
        dtype=torch.float64,
    )  # [2]
    int_stats = torch.tensor(
        [local_feature_elements, local_samples, local_decode_mismatch_count, len(video_paths)],
        device=device,
        dtype=torch.int64,
    )  # [4]
    min_scored_frames = torch.tensor([local_min_scored_frames], device=device, dtype=torch.int64)  # [1]
    max_scored_frames = torch.tensor([local_max_scored_frames], device=device, dtype=torch.int64)  # [1]
    model_timing = _reduce_model_timing_stats(model_timing, device, world_size)
    if world_size > 1:
        dist.all_reduce(float_stats, op=dist.ReduceOp.SUM)
        dist.all_reduce(int_stats, op=dist.ReduceOp.SUM)
        dist.all_reduce(min_scored_frames, op=dist.ReduceOp.MIN)
        dist.all_reduce(max_scored_frames, op=dist.ReduceOp.MAX)

    global_squared_error_sum = float(float_stats[0].item())
    global_vae_time_seconds = float(float_stats[1].item())
    global_feature_elements = int(int_stats[0].item())
    global_samples = int(int_stats[1].item())
    global_decode_mismatch_count = int(int_stats[2].item())
    protocol_sample_count = int(int_stats[3].item())
    global_min_scored_frames = int(min_scored_frames[0].item())
    global_max_scored_frames = int(max_scored_frames[0].item())
    executed_keys = gather_sample_keys(local_sample_keys, local_sample_key_errors, world_size)
    if global_samples == 0 or global_feature_elements == 0:
        raise ValueError("MoViRec evaluation produced no samples.")
    if rank == 0 and global_decode_mismatch_count > 0:
        logging.warning(
            f"MoViRec decoded {global_decode_mismatch_count}/{global_samples} clips with a non-"
            f"{MOVIREC_EXPECTED_FRAMES} frame count before deterministic normalization."
        )
    if global_min_scored_frames != MOVIREC_EXPECTED_FRAMES or global_max_scored_frames != MOVIREC_EXPECTED_FRAMES:
        raise ValueError(
            f"MoViRec scored frame range is [{global_min_scored_frames}, {global_max_scored_frames}], "
            f"expected {MOVIREC_EXPECTED_FRAMES}."
        )

    safe_vae_time_seconds = max(global_vae_time_seconds, 1e-12)
    results = {
        "movirec_jedi_vjepa_probe_mse": global_squared_error_sum / float(global_feature_elements),
        "movirec_reconstruction_samples": global_samples,
        "movirec_feature_elements": global_feature_elements,
        "movirec_vae_time_seconds": global_vae_time_seconds,
        "movirec_vae_videos_per_second": global_samples / safe_vae_time_seconds,
        "movirec_decode_mismatch_count": global_decode_mismatch_count,
        "movirec_min_scored_frames": global_min_scored_frames,
        "movirec_max_scored_frames": global_max_scored_frames,
        "movirec_video_frames": MOVIREC_EXPECTED_FRAMES,
        "movirec_effective_jedi_frames": (MOVIREC_EXPECTED_FRAMES // 2) * 2,
        "movirec_source_fps": MOVIREC_SOURCE_FPS,
        "movirec_resolution": MOVIREC_EXPECTED_WIDTH,
        "movirec_protocol_samples": protocol_sample_count,
        "movirec_dataset_identity": movirec_dataset_identity,
        "movirec_sample_manifest": build_executed_sample_manifest(
            "rec_movirec_fps15_256p",
            executed_keys,
            global_samples if max_batches is not None else protocol_sample_count,
            protocol_expected_sample_count=protocol_sample_count,
        ),
    }
    results.update(
        build_model_phase_speed_results(
            result_prefix="movirec_",
            sample_count=global_samples,
            sample_unit="videos",
            model_timing=model_timing,
        )
    )
    return results


@torch.inference_mode()
def evaluate_movirec_wan2pt2(
    model: Wan2pt2EvalRunner,
    device: torch.device,
    *,
    local_dir: str | None = None,
    cache_dir: str | None = None,
    jedi_cache_dir: str | None = None,
    jedi_config_path: str | None = None,
    jedi_encoder_weights: str | None = None,
    jedi_probe_weights: str | None = None,
    batch_size: int = 1,
    num_workers: int = 4,
    max_videos: int | None = None,
    max_batches: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    precision: str = "bfloat16",
    s3_credential: str | None = None,
    verify_sha256: bool = True,
    jedi_scorer: torch.nn.Module | None = None,
    video_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Evaluate Wan 2.2 on the official MoViRec 256x256 reconstruction benchmark."""
    dtype = _DTYPE_MAP[precision]
    jedi_dtype = _movirec_jedi_dtype(precision, device)
    if video_paths is None:
        video_paths = _resolve_movirec_paths_for_rank(
            local_dir=local_dir,
            cache_dir=cache_dir,
            max_videos=max_videos,
            rank=rank,
            world_size=world_size,
            s3_credential=s3_credential,
            verify_sha256=verify_sha256,
        )
    else:
        if max_videos is not None:
            video_paths = video_paths[:max_videos]
        video_paths = shard_movirec_video_paths(video_paths, rank, world_size)

    if jedi_scorer is None:
        jedi_scorer = build_movirec_jedi_scorer(
            cache_dir=jedi_cache_dir,
            config_path=jedi_config_path,
            encoder_weights_path=jedi_encoder_weights,
            probe_weights_path=jedi_probe_weights,
            device=device,
            rank=rank,
            world_size=world_size,
            s3_credential=s3_credential,
            verify_sha256=verify_sha256,
            dtype=jedi_dtype,
        )

    model_timing = _new_model_timing_stats()

    def reconstruct_batch(video_0_1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, int]:
        return _reconstruct_movirec_wan2pt2(
            model,
            video_0_1,
            device=device,
            dtype=dtype,
            model_timing=model_timing,
        )

    return _evaluate_movirec_feature_mse(
        video_paths=video_paths,
        reconstruct_batch=reconstruct_batch,
        jedi_scorer=jedi_scorer,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        max_batches=max_batches,
        rank=rank,
        world_size=world_size,
        jedi_dtype=jedi_dtype,
        model_timing=model_timing,
    )


@torch.inference_mode()
def evaluate_movirec_uniae(
    model: Any,
    device: torch.device,
    *,
    local_dir: str | None = None,
    cache_dir: str | None = None,
    jedi_cache_dir: str | None = None,
    jedi_config_path: str | None = None,
    jedi_encoder_weights: str | None = None,
    jedi_probe_weights: str | None = None,
    batch_size: int = 1,
    num_workers: int = 4,
    max_videos: int | None = None,
    max_batches: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    inference_backend: str = "sparse",
    compile_dense_runtime: bool = False,
    dense_runtime_compile_fullgraph: bool = False,
    dense_runtime_compile_target: str = "all",
    pad_frames: int = DEFAULT_VIDEO_PAD_FRAMES,
    encode_chunk_size_before_padding: int = DEFAULT_VIDEO_ENCODE_CHUNK_SIZE_BEFORE_PADDING,
    pixel_trim: bool = DEFAULT_VIDEO_PIXEL_TRIM,
    precision: str = "bfloat16",
    s3_credential: str | None = None,
    verify_sha256: bool = True,
    jedi_scorer: torch.nn.Module | None = None,
    video_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Evaluate UniAE on the official MoViRec 256x256 reconstruction benchmark."""
    dtype = _DTYPE_MAP[precision]
    jedi_dtype = _movirec_jedi_dtype(precision, device)
    dense_runtime = _build_dense_eval_runtime(
        model,
        inference_backend,
        compile_runtime=compile_dense_runtime,
        compile_fullgraph=dense_runtime_compile_fullgraph,
        compile_target=dense_runtime_compile_target,
    )
    if video_paths is None:
        video_paths = _resolve_movirec_paths_for_rank(
            local_dir=local_dir,
            cache_dir=cache_dir,
            max_videos=max_videos,
            rank=rank,
            world_size=world_size,
            s3_credential=s3_credential,
            verify_sha256=verify_sha256,
        )
    else:
        if max_videos is not None:
            video_paths = video_paths[:max_videos]
        video_paths = shard_movirec_video_paths(video_paths, rank, world_size)

    if jedi_scorer is None:
        jedi_scorer = build_movirec_jedi_scorer(
            cache_dir=jedi_cache_dir,
            config_path=jedi_config_path,
            encoder_weights_path=jedi_encoder_weights,
            probe_weights_path=jedi_probe_weights,
            device=device,
            rank=rank,
            world_size=world_size,
            s3_credential=s3_credential,
            verify_sha256=verify_sha256,
            dtype=jedi_dtype,
        )

    model_timing = _new_model_timing_stats()

    def reconstruct_batch(video_0_1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, int]:
        return _reconstruct_movirec_uniae(
            model,
            dense_runtime,
            video_0_1,
            device=device,
            dtype=dtype,
            pad_frames=pad_frames,
            encode_chunk_size_before_padding=encode_chunk_size_before_padding,
            pixel_trim=pixel_trim,
            model_timing=model_timing,
        )

    return _evaluate_movirec_feature_mse(
        video_paths=video_paths,
        reconstruct_batch=reconstruct_batch,
        jedi_scorer=jedi_scorer,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        max_batches=max_batches,
        rank=rank,
        world_size=world_size,
        jedi_dtype=jedi_dtype,
        model_timing=model_timing,
    )


__all__ = [
    "MOVIREC_CACHE_SYNC_POLL_SECONDS",
    "MOVIREC_CACHE_SYNC_TIMEOUT_SECONDS",
    "MOVIREC_DOWNLOAD_WORKERS",
    "MOVIREC_EXPECTED_FRAMES",
    "MOVIREC_EXPECTED_HEIGHT",
    "MOVIREC_EXPECTED_WIDTH",
    "MOVIREC_JEDI_CONFIG_FILENAME",
    "MOVIREC_JEDI_DIRNAME",
    "MOVIREC_JEDI_ENCODER_FILENAME",
    "MOVIREC_JEDI_PROBE_FILENAME",
    "MOVIREC_MANIFEST_VERSION",
    "MOVIREC_REMOTE_BUCKET",
    "MOVIREC_REMOTE_MANIFEST_FILENAME",
    "MOVIREC_REMOTE_PREFIX",
    "MOVIREC_SOURCE_FPS",
    "MOVIREC_VIDEO_PATCH_DIRNAME",
    "MOVIREC_WAN_TEMPORAL_ALIGNMENT",
    "MoViRecJediVjepaScorer",
    "MoViRecVideoDataset",
    "build_movirec_jedi_scorer",
    "evaluate_movirec_uniae",
    "evaluate_movirec_wan2pt2",
    "read_movirec_video_with_metadata",
    "resolve_movirec_jedi_paths",
    "resolve_movirec_video_paths",
    "shard_movirec_video_paths",
]

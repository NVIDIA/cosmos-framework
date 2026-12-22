# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Load radar_bev clip tars into tokenizer clips ``[6, T, H, W]``."""

from __future__ import annotations  # noqa: I001

import contextlib
import io
import json
import math
import tarfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import torch
from cosmos_framework.data.tokenizer.radar.grid import (
    MASK,
    NUM_CHANNELS,
    SENSOR_KEY,
    unpack_occupied,
)
from cosmos_framework.data.tokenizer.radar.ranged_clip_tar import RangedClipTar
from cosmos_framework.runtime.io.tokenizer.radar_paths import is_remote_uri

TOKENIZER_SAMPLE_FRAMES = 8
Modality = Literal["radar", "map"]


def prepend_first_frame(video: torch.Tensor) -> torch.Tensor:
    """Duplicate frame 0, matching the LiDAR tokenizer's 8+1 clip."""
    if video.ndim != 4:
        raise ValueError(f"Expected video [C,T,H,W], got {tuple(video.shape)}")
    return torch.cat((video[:, :1], video), dim=1)


def enforce_tokenizer_clip_length(
    video: torch.Tensor,
    frame_ids: list[int],
    *,
    num_source_frames: int,
    prepend: bool = True,
) -> tuple[torch.Tensor, list[int]]:
    """Pad/truncate to source frames plus the optional prepended duplicate."""
    if num_source_frames < 1:
        raise ValueError(f"num_source_frames must be positive, got {num_source_frames}")
    if video.ndim != 4:
        raise ValueError(f"Expected video [C,T,H,W], got {tuple(video.shape)}")
    want_t = int(num_source_frames) + int(prepend)
    if video.shape[1] > want_t:
        video = video[:, :want_t]
        frame_ids = list(frame_ids)[:num_source_frames]
    elif video.shape[1] < want_t:
        pad_t = want_t - video.shape[1]
        video = torch.cat([video, video[:, -1:].expand(-1, pad_t, -1, -1)], dim=1)
        last = frame_ids[-1] if frame_ids else 0
        frame_ids = list(frame_ids) + [last] * pad_t
    else:
        frame_ids = list(frame_ids)
    return video, frame_ids


def unpack_scan_npz(payload: bytes | np.lib.npyio.NpzFile, *, modality: Modality) -> np.ndarray:
    """Dense ``[6,H,W]`` grid from one flat ``scan_*.npz`` member."""
    close = False
    if isinstance(payload, (bytes, bytearray)):
        npz = np.load(io.BytesIO(payload))
        close = True
    else:
        npz = payload
    try:
        range_bins = int(np.asarray(npz["range_bins"]).reshape(-1)[0])
        azimuth_cols = int(np.asarray(npz["azimuth_cols"]).reshape(-1)[0])
        prefix = "radar" if modality == "radar" else "map"
        return unpack_occupied(
            np.asarray(npz[f"{prefix}_row"]),
            np.asarray(npz[f"{prefix}_col"]),
            np.asarray(npz[f"{prefix}_values"]),
            range_bins=range_bins,
            azimuth_cols=azimuth_cols,
        )
    finally:
        if close:
            npz.close()


def _tar_member_bytes(tar: tarfile.TarFile, name: str) -> bytes:
    member = tar.extractfile(name)
    if member is None:
        raise FileNotFoundError(f"radar_bev tar is missing {name!r}")
    return member.read()


# A processed radar_bev clip: the whole TAR in memory, or a RangedClipTar that range-reads only the members it is asked for.
RadarBevSource = bytes | bytearray | RangedClipTar


class _ClipMembers(Protocol):
    def read_many(self, names: Sequence[str]) -> list[bytes]: ...


class _InMemoryTarMembers:
    def __init__(self, tar: tarfile.TarFile) -> None:
        self.tar = tar

    def read_many(self, names: Sequence[str]) -> list[bytes]:
        return [_tar_member_bytes(self.tar, str(name)) for name in names]


@contextlib.contextmanager
def _clip_members(source: RadarBevSource) -> Iterator[_ClipMembers]:
    if isinstance(source, RangedClipTar):
        yield source
        return
    with tarfile.open(fileobj=io.BytesIO(source), mode="r:*") as tar:
        yield _InMemoryTarMembers(tar)


def _manifest_of(source: RadarBevSource, members: Any) -> dict[str, Any]:
    """The clip's manifest, read through ``members`` (an open ``_clip_members`` of ``source``)."""
    if isinstance(source, RangedClipTar):
        return source.manifest()
    return json.loads(members.read_many(["manifest.json"])[0])


def load_radar_bev_manifest(tar_bytes: RadarBevSource) -> dict[str, Any]:
    with _clip_members(tar_bytes) as members:
        return _manifest_of(tar_bytes, members)


def list_scans(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Manifest scan records for the one ARS 620 sensor."""
    if manifest.get("sensor") == SENSOR_KEY:
        scans = manifest.get("scans") or []
    else:
        # Compatibility with probe archives created before the flat-tar layout.
        sensors = manifest.get("sensors") or {}
        sensor = sensors.get(SENSOR_KEY) or {}
        scans = sensor.get("scans") or []
    return [scan for scan in scans if scan.get("file")]


def list_scan_members(manifest: dict[str, Any]) -> list[str]:
    """Scan member names for the one radar sensor a ``radar_bev`` tar carries."""
    return [str(scan["file"]) for scan in list_scans(manifest)]


def count_scans(tar_bytes: RadarBevSource) -> int:
    """Number of packed scans in a ``radar_bev`` tar.

    One scan per ARS 620 cycle, including cycles whose scan row held no
    detections: the rasterizer still writes those as an empty radar grid so the
    clip stays a contiguous, gap-free time series.
    """
    return len(list_scan_members(load_radar_bev_manifest(tar_bytes)))


def pad_to_resolution(grid: np.ndarray, resolution: tuple[int, int]) -> np.ndarray:
    """Top-left paste the native grid onto the tokenizer canvas."""
    height, width = resolution
    if grid.shape[0] != NUM_CHANNELS:
        raise ValueError(f"Expected grid [6,H,W], got {tuple(grid.shape)}")
    if grid.shape[1] > height or grid.shape[2] > width:
        raise ValueError(f"grid {tuple(grid.shape[1:])} does not fit canvas {resolution}")
    if tuple(grid.shape[1:]) == resolution:
        return grid
    canvas = np.zeros((NUM_CHANNELS, height, width), dtype=np.float32)
    canvas[:, : grid.shape[1], : grid.shape[2]] = grid
    return canvas


def prepare_radar_video(
    frames: np.ndarray,
    *,
    prepend: bool = True,
    resolution: tuple[int, int] | None = None,
) -> torch.Tensor:
    """``[T,6,H,W]`` numpy stacks → tokenizer video ``[6,T,H,W]``."""
    if frames.ndim != 4 or frames.shape[1] != NUM_CHANNELS:
        raise ValueError(f"Expected frames [T,6,H,W], got {tuple(frames.shape)}")
    stacked = np.stack(
        [pad_to_resolution(frame, resolution) if resolution is not None else frame for frame in frames],
        axis=0,
    )  # [T,6,H,W]
    video = torch.from_numpy(np.ascontiguousarray(stacked)).permute(1, 0, 2, 3).contiguous()  # [6,T,H,W]
    video[MASK] = (video[MASK] > 0.0).to(dtype=video.dtype)
    if prepend:
        video = prepend_first_frame(video)
    return video


def load_radar_bev_bytes(path: str | Path, *, backend_args: dict[str, Any] | None = None) -> bytes:
    """Read one ``radar_bev`` tar from a local path or object store URI."""
    path_str = str(path)
    if is_remote_uri(path_str):
        from cosmos_framework.runtime.io import easy_io

        payload = easy_io.get(path_str, backend_args=backend_args)
        return payload if isinstance(payload, (bytes, bytearray)) else bytes(payload)
    return Path(path_str).read_bytes()


def find_radar_bev_samples(
    data_root: str | Path,
    *,
    backend_args: dict[str, Any] | None = None,
) -> list[str]:
    """List ``radar_bev`` clip tars under a local directory or S3 prefix."""
    root = str(data_root)
    if is_remote_uri(root):
        from cosmos_framework.runtime.io import easy_io

        prefix = root if root.endswith("/") else f"{root}/"
        names = list(
            easy_io.list_dir_or_file(
                prefix,
                list_dir=False,
                list_file=True,
                suffix=".tar",
                recursive=False,
                backend_args=backend_args,
            )
        )
        samples: list[str] = []
        for name in sorted(names):
            samples.append(name if str(name).startswith("s3://") else f"{prefix.rstrip('/')}/{str(name).lstrip('/')}")
        return samples
    path = Path(root)
    if not path.is_dir():
        return []
    for tar_dir in (path / "radar_bev", path):
        tars = sorted(tar_dir.glob("*.tar"))
        if tars:
            return [str(candidate) for candidate in tars]
    return []


def load_prepared_radar_video(
    tar_bytes: RadarBevSource,
    *,
    modality: Modality = "radar",
    num_source_frames: int = TOKENIZER_SAMPLE_FRAMES,
    start_index: int = 0,
    prepend: bool = True,
    resolution: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, list[int], torch.Tensor]:
    """Load a contiguous window of scans from one ``radar_bev`` tar.

    Returns tokenizer video ``[6,T,H,W]``, source scan ids (not counting the
    prepended duplicate), and Doppler ambiguity ``[T]`` aligned to the video.
    ``tar_bytes`` may be a ``RangedClipTar``: then only the manifest and the window's scans are read.
    """
    if num_source_frames < 1:
        raise ValueError(f"num_source_frames must be positive, got {num_source_frames}")
    # One open of the clip for the manifest and the scans: a whole-clip tar is indexed (and decompressed) once.
    with _clip_members(tar_bytes) as members:
        scans = list_scans(_manifest_of(tar_bytes, members))
        if not scans:
            raise FileNotFoundError(f"no {SENSOR_KEY} scans in radar_bev tar")
        start = max(0, int(start_index))
        chosen = scans[start : start + int(num_source_frames)]
        if not chosen:
            raise IndexError(f"start_index {start} is outside a {len(scans)}-scan radar_bev tar")
        payloads = members.read_many([str(scan["file"]) for scan in chosen])
    frames = [unpack_scan_npz(payload, modality=modality) for payload in payloads]
    scan_ids = [int(scan["scan_index"]) for scan in chosen]
    ambiguities = [float(scan["doppler_ambiguity"]) for scan in chosen]
    if not np.all(np.isfinite(ambiguities)) or any(value <= 0.0 for value in ambiguities):
        raise ValueError("manifest doppler_ambiguity values must be finite and positive")
    video = prepare_radar_video(np.stack(frames, axis=0), prepend=prepend, resolution=resolution)  # [6,T,H,W]
    video, scan_ids = enforce_tokenizer_clip_length(
        video, scan_ids, num_source_frames=num_source_frames, prepend=prepend
    )
    ambiguities = ambiguities[: len(scan_ids)]
    if len(ambiguities) < len(scan_ids):
        ambiguities.extend([ambiguities[-1]] * (len(scan_ids) - len(ambiguities)))
    if prepend:
        ambiguities = [ambiguities[0], *ambiguities]
    ambiguity = torch.tensor(ambiguities, dtype=torch.float32)
    if ambiguity.shape[0] != video.shape[1]:
        raise RuntimeError(f"ambiguity length {ambiguity.shape[0]} does not match video length {video.shape[1]}")
    return video, scan_ids, ambiguity  # [6,T,H,W], [N], [T]


def select_scans_for_camera_window(
    manifest: dict[str, Any], *, min_camera_frame_id: int, max_camera_frame_id: int
) -> list[dict[str, Any]]:
    """The manifest's scan records whose camera frame falls inside a source-frame window.

    Generation cuts both sensors from one window on the 30 fps camera clock, so
    scans are chosen by the ``camera_frame_id`` preprocessing already resolved
    per cycle rather than by scan index, which is what lets the joint sample
    start both streams on an instant they share. The 20 Hz cycle means those ids
    advance by 1 or 2 alternately, so the window is a range test rather than the
    fixed stride a 10 Hz LiDAR sweep permits.

    Reads the manifest only, so a caller can choose its window before paying for
    the grids (:func:`decode_scan_grids`). Raises when the window holds no scan,
    when the archive predates per-scan camera frame ids, or when a chosen scan's
    Doppler ambiguity is not finite and positive.
    """
    if min_camera_frame_id > max_camera_frame_id:
        raise ValueError(f"empty camera window [{min_camera_frame_id}, {max_camera_frame_id}]")
    scans = list_scans(manifest)
    if not scans:
        raise FileNotFoundError(f"no {SENSOR_KEY} scans in radar_bev tar")
    # Archives written before the camera clock was resolved per scan carry no
    # such id. Refuse them rather than fall back to scan index, which would
    # misplace the window by a growing offset instead of failing.
    missing = [scan for scan in scans if scan.get("camera_frame_id") is None]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(scans)} scans carry no camera_frame_id; "
            f"format_version={manifest.get('format_version')!r} predates camera-clock alignment"
        )
    chosen = [scan for scan in scans if min_camera_frame_id <= int(scan["camera_frame_id"]) <= max_camera_frame_id]
    if not chosen:
        raise IndexError(
            f"no scan lands on camera frames [{min_camera_frame_id}, {max_camera_frame_id}] "
            f"of a {len(scans)}-scan radar_bev tar"
        )
    ambiguities = [float(scan["doppler_ambiguity"]) for scan in chosen]
    if not np.all(np.isfinite(ambiguities)) or any(value <= 0.0 for value in ambiguities):
        raise ValueError("manifest doppler_ambiguity values must be finite and positive")
    return chosen


def scan_video_frames_for_camera_window(
    manifest: dict[str, Any], *, min_camera_frame_id: int, max_camera_frame_id: int
) -> torch.Tensor:
    """Each selected scan's unrounded camera-frame position ``[T]`` float64 (the manifest's ``video_frame``).

    The scans are exactly those :func:`select_scans_for_camera_window` picks for the same window, in the same order,
    so row ``i`` belongs to scan ``i`` of :func:`load_radar_video_for_camera_window`. Raises when any is missing or
    not finite: a measured scan time cannot be filled in.
    """
    chosen = select_scans_for_camera_window(
        manifest, min_camera_frame_id=min_camera_frame_id, max_camera_frame_id=max_camera_frame_id
    )
    try:
        video_frames = torch.tensor(
            [math.nan if scan.get("video_frame") is None else float(scan["video_frame"]) for scan in chosen],
            dtype=torch.float64,
        )  # [T]
    except (TypeError, ValueError) as error:
        raise ValueError(f"radar manifest has a non-numeric video_frame ({error})") from error
    if not bool(torch.isfinite(video_frames).all()):
        raise ValueError("radar manifest has no finite video_frame for every scan in the window")
    return video_frames


def decode_scan_grids(
    tar_bytes: bytes,
    scan_files: Sequence[str],
    *,
    modalities: Sequence[Modality],
    resolution: tuple[int, int] | None = None,
    dtype: torch.dtype = torch.float32,
) -> list[torch.Tensor]:
    """One ``[6,T,H,W]`` video per modality from the named ``scan_*.npz`` members.

    Matches :func:`prepare_radar_video` on the stacked scans (no prepended frame).
    Each member is read and opened once for every modality, so the HD-map control
    and the radar target of one clip cost a single pass over its scans, and each
    scan is written straight into its video: a ~2.6 GB clip is held once rather
    than as frames, a stack and a transposed copy. ``dtype`` is the videos' dtype;
    a lower one rounds each scan as it is written, as a later cast would.
    """
    if not scan_files:
        raise ValueError("decode_scan_grids needs at least one scan")
    videos: dict[str, torch.Tensor] = {}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tar:
        for index, name in enumerate(scan_files):
            with np.load(io.BytesIO(_tar_member_bytes(tar, name))) as npz:
                for modality in modalities:
                    grid = unpack_scan_npz(npz, modality=modality)  # [6,H,W]
                    if resolution is not None:
                        grid = pad_to_resolution(grid, resolution)
                    if modality not in videos:
                        videos[modality] = torch.empty(
                            (NUM_CHANNELS, len(scan_files), *grid.shape[1:]), dtype=dtype
                        )  # [6,T,H,W]
                    videos[modality][:, index] = torch.from_numpy(grid)  # [6,H,W]
    for video in videos.values():
        video[MASK] = (video[MASK] > 0.0).to(dtype=video.dtype)
    return [videos[modality] for modality in modalities]


def load_radar_video_for_camera_window(
    tar_bytes: bytes,
    *,
    modality: Modality = "radar",
    min_camera_frame_id: int,
    max_camera_frame_id: int,
    resolution: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, list[int], torch.Tensor]:
    """Load the scans whose camera frame falls inside a source-frame window.

    See :func:`select_scans_for_camera_window` for how the scans are chosen.
    Returns the video ``[6,T,H,W]``, the camera frame ids actually found, and
    Doppler ambiguity ``[T]`` aligned to the video. Frame zero is not
    duplicated: here the window is the clip, unlike the tokenizer's 8+1 sample.
    """
    chosen = select_scans_for_camera_window(
        load_radar_bev_manifest(tar_bytes),
        min_camera_frame_id=min_camera_frame_id,
        max_camera_frame_id=max_camera_frame_id,
    )
    (video,) = decode_scan_grids(
        tar_bytes, [str(scan["file"]) for scan in chosen], modalities=(modality,), resolution=resolution
    )  # [6,T,H,W]
    camera_frame_ids = [int(scan["camera_frame_id"]) for scan in chosen]
    ambiguity = torch.tensor([float(scan["doppler_ambiguity"]) for scan in chosen], dtype=torch.float32)  # [T]
    return video, camera_frame_ids, ambiguity  # [6,T,H,W], [T], [T]

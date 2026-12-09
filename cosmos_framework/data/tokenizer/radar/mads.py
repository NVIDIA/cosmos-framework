# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Load MADS webdataset shards and pack radar BEV outputs back into webdataset.

The mads-large webdataset stores one modality per directory tree, with shard
files aligned across keys by `{part}/{shard}.tar`. Each tar holds one member
per clip, named `{clip_key}.{ext}`.

Inputs consumed by the radar BEV pipeline (mads-large-dm/v1 today):

  rig_json/{part}/{shard}.tar       -> `{clip_key}.json`
  radar_raw/{part}/{shard}.tar      -> `{clip_key}.tar` (parquet inside)
  vehicle_pose/{part}/{shard}.tar   -> `{clip_key}.tar` (npy frames)
  metas_camera_front_wide_120fov/   -> `{clip_key}.json` (nb_frames, framerate)

Optional curated labels in the configured object store:

  all_object_info/{clip_key}.tar, 3d_*/{clip_key}.tar

Optional alignment input (webdataset v1 when present):

  front_camera_timestamp/{part}/{shard}.tar -> `{clip_key}.tar`

Output modality:

  radar_processed/front_radar_ars620/{part}/{shard}.tar
                                    -> `{clip_key}.tar` (manifest + ARS 620 npz)
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

MADS_WEBDATASET_BUCKET = os.environ.get("MADS_WEBDATASET_BUCKET", "")
MADS_CURATED_BUCKET = os.environ.get("MADS_CURATED_BUCKET", "")
MADS_CURATED_ENDPOINT = os.environ.get("MADS_CURATED_ENDPOINT", "")
MADS_WEBDATASET_PROFILE = os.environ.get("MADS_WEBDATASET_PROFILE", "")
MADS_CURATED_PROFILE = os.environ.get("MADS_CURATED_PROFILE", "")

REFERENCE_METAS_KEY = "metas_camera_front_wide_120fov"
INPUT_RIG_JSON_KEY = "rig_json"
INPUT_RADAR_RAW_KEY = "radar_raw"
INPUT_VEHICLE_POSE_KEY = "vehicle_pose"
INPUT_FRONT_CAMERA_TIMESTAMP_KEY = "front_camera_timestamp"
OUTPUT_RADAR_BEV_KEY = "radar_bev"
# The original rasterization, whose shards emit their real clips before their missing-clip
# markers rather than in the reference shard's order. The loader zips a shard's per-key tars
# positionally, so those shards pair radar with the wrong clip's frames and captions. Read
# only by the republisher; slated for deletion.
OUTPUT_RADAR_BEV_PREFIX_LEGACY = "radar_proc/front_radar_ars620"
# The corrected republication, holding the same payloads with members in the reference
# shard's clip order. This is what the dataloader and new writes use.
OUTPUT_RADAR_BEV_PREFIX = "radar_processed/front_radar_ars620"
# Scans placed at the ARS 620 sensor (PTP measurement) time instead of host arrival time:
# ego pose/velocity, map control, object boxes and camera_frame_id all move with it, so
# these payloads are not interchangeable with the host-time prefixes above and live
# under their own versioned prefix.
OUTPUT_RADAR_BEV_PREFIX_SENSOR_TIME = "radar_processed_sensortime_v1/front_radar_ars620"
HOST_TIME_OUTPUT_PREFIXES = (OUTPUT_RADAR_BEV_PREFIX_LEGACY, OUTPUT_RADAR_BEV_PREFIX)
# Every sensor-time destination names its clock with this token in its path, and no host-time
# destination may contain it, so one prefix only ever holds one clock (custom roots included).
SENSOR_TIME_PATH_TOKEN = "sensortime"


def check_output_prefix_matches_time_source(output_root: str, time_source: str) -> None:
    """Refuse to mix sensor-time and host-time payloads under one output prefix.

    The two differ in every pose-derived value (map channels, Doppler phase of
    the map, ``ego_speed_mps``, ``camera_frame_id``), so writing one over the
    other (or resuming one with the other under ``--skip-existing``) would
    silently corrupt a dataset. A destination's clock is read from its path:
    sensor time needs ``SENSOR_TIME_PATH_TOKEN`` in it, host time must not have it.
    """
    root = output_root.rstrip("/")
    names_sensor_time = SENSOR_TIME_PATH_TOKEN in root.lower()
    if time_source == "sensor" and not names_sensor_time:
        raise ValueError(
            f"refusing to write sensor-time radar to {output_root!r}: its path must contain "
            f"{SENSOR_TIME_PATH_TOKEN!r}, e.g. .../{OUTPUT_RADAR_BEV_PREFIX_SENSOR_TIME}"
        )
    if time_source == "host" and names_sensor_time:
        raise ValueError(f"refusing to write host-time radar into sensor-time prefix {output_root!r}")


CURATED_OBJECT_INFO_KEY = "all_object_info"
CURATED_MAP_LABEL_KEYS = (
    "3d_lanelines",
    "3d_road_boundaries",
    "3d_wait_lines",
    "3d_road_markings",
    "3d_crosswalks",
    "3d_poles",
    "3d_traffic_lights",
    "3d_traffic_signs",
)
CURATED_LABEL_KEYS = (CURATED_OBJECT_INFO_KEY, *CURATED_MAP_LABEL_KEYS)
# Curated PBSS clips were never rewritten for shard order; keep the original prefix.
OUTPUT_CURATED_RADAR_BEV_KEY = OUTPUT_RADAR_BEV_PREFIX_LEGACY


def curated_radar_bev_kind(time_source: str) -> str:
    """Curated ``mads-large/<kind>`` prefix holding processed radar for one time source."""
    return OUTPUT_RADAR_BEV_PREFIX_SENSOR_TIME if time_source == "sensor" else OUTPUT_CURATED_RADAR_BEV_KEY


WDINFO_BASE_V0 = "wdinfo/mads-large/v0"
WDINFO_BASE_V1 = "wdinfo/mads-large/v1_all_modalities_tars_exist"


@dataclass(frozen=True, slots=True)
class MadsPartition:
    """One country/duration/resolution partition of mads-large."""

    country_duration: str
    resolution: str = "resolution_720"
    aspect_ratio: str = "aspect_ratio_16_9"
    frames: str = "frames_10_30"
    version: str = "v0"

    @property
    def suffix(self) -> str:
        return f"{self.country_duration}/{self.resolution}/{self.aspect_ratio}/{self.frames}"

    @property
    def data_root(self) -> str:
        return f"mads-large-dm/{self.version}/{self.suffix}"

    @property
    def wdinfo_uri(self) -> str:
        base = WDINFO_BASE_V1 if self.version == "v1" else WDINFO_BASE_V0
        return f"s3://{MADS_WEBDATASET_BUCKET}/{base}/{self.suffix}/wdinfo_full.json"


@dataclass(frozen=True, slots=True)
class ShardCoordinate:
    """One aligned shard across modalities."""

    part: str
    shard: str

    @property
    def rel_path(self) -> str:
        return f"{self.part}/{self.shard}"

    @classmethod
    def from_rel(cls, rel: str) -> ShardCoordinate:
        part, shard = rel.split("/", 1)
        return cls(part=part, shard=shard)


def s3_uri(bucket: str, key: str) -> str:
    return f"s3://{bucket}/{key.lstrip('/')}"


def modality_shard_uri(root: str, modality: str, coord: ShardCoordinate) -> str:
    return s3_uri(MADS_WEBDATASET_BUCKET, f"{root}/{modality}/{coord.rel_path}")


def curated_uri(kind: str, clip_key: str, ext: str = "tar") -> str:
    """Per-clip object in the configured curated bucket."""
    return s3_uri(MADS_CURATED_BUCKET, f"mads-large/{kind}/{clip_key}.{ext.lstrip('.')}")


def curated_label_uri(label_kind: str, clip_key: str) -> str:
    return curated_uri(label_kind, clip_key, "tar")


def list_curated_stems(kind: str, *, suffix: str = ".tar") -> list[str]:
    """List clip keys present under one curated prefix."""
    prefix = s3_uri(MADS_CURATED_BUCKET, f"mads-large/{kind}/")
    command = [
        "aws",
        "s3",
        "ls",
        prefix,
        "--profile",
        MADS_CURATED_PROFILE,
        "--endpoint-url",
        MADS_CURATED_ENDPOINT,
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        return []
    stems: list[str] = []
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        name = parts[-1]
        if name.endswith(suffix):
            stems.append(name[: -len(suffix)])
    return stems


def curated_object_exists(kind: str, clip_key: str, ext: str = "tar") -> bool:
    """Return True if one curated object exists (HEAD, no download)."""
    uri = curated_uri(kind, clip_key, ext)
    command = [
        "aws",
        "s3api",
        "head-object",
        "--profile",
        MADS_CURATED_PROFILE,
        "--endpoint-url",
        MADS_CURATED_ENDPOINT,
        "--bucket",
        MADS_CURATED_BUCKET,
        "--key",
        f"mads-large/{kind}/{clip_key}.{ext.lstrip('.')}",
    ]
    result = subprocess.run(command, capture_output=True)
    del uri
    return result.returncode == 0


def webdataset_object_exists(key: str) -> bool:
    """Return True if one object exists in the webdataset bucket (HEAD, no download)."""
    command = [
        "aws",
        "s3api",
        "head-object",
        "--profile",
        MADS_WEBDATASET_PROFILE,
        "--bucket",
        MADS_WEBDATASET_BUCKET,
        "--key",
        key.lstrip("/"),
    ]
    result = subprocess.run(command, capture_output=True)
    return result.returncode == 0


def fetch_bytes(
    uri: str,
    *,
    profile: str = MADS_WEBDATASET_PROFILE,
    endpoint_url: str | None = None,
) -> bytes:
    """Download one S3 object to memory."""
    command = ["aws", "s3", "cp", "--profile", profile]
    if endpoint_url is not None:
        command.extend(["--endpoint-url", endpoint_url])
    command.extend([uri, "-"])
    result = subprocess.run(command, check=True, capture_output=True)
    return result.stdout


def put_bytes(
    data: bytes,
    uri: str,
    *,
    profile: str = MADS_WEBDATASET_PROFILE,
    endpoint_url: str | None = None,
) -> None:
    """Upload bytes to one S3 object."""
    command = ["aws", "s3", "cp", "--profile", profile]
    if endpoint_url is not None:
        command.extend(["--endpoint-url", endpoint_url])
    command.extend(["-", uri])
    subprocess.run(command, check=True, input=data)


def load_wdinfo(partition: MadsPartition, *, local_cache: Path | None = None) -> dict:
    """Fetch and parse wdinfo_full.json for one partition."""
    if local_cache is not None:
        cached = local_cache / f"_wdinfo_{partition.version}_{partition.country_duration.replace('/', '_')}.json"
        if cached.exists():
            return json.loads(cached.read_text())
    payload = fetch_bytes(partition.wdinfo_uri)
    parsed = json.loads(payload)
    if local_cache is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(payload)
    return parsed


def list_shard_coordinates(wdinfo: dict) -> list[ShardCoordinate]:
    """Return every shard path listed in a wdinfo manifest."""
    return [ShardCoordinate.from_rel(rel) for rel in wdinfo["data_list"]]


def read_tar_member(tar_bytes: bytes, member_suffix: str) -> bytes | None:
    """Extract one member from an in-memory tar, matched by filename suffix."""
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tar:
        for member in tar.getmembers():
            if member.name.endswith(member_suffix) or member.name == member_suffix:
                payload = tar.extractfile(member)
                if payload is None:
                    return None
                return payload.read()
    return None


def list_tar_members(tar_bytes: bytes) -> list[str]:
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tar:
        return [member.name for member in tar.getmembers()]


def clip_keys_in_shard(tar_bytes: bytes) -> list[str]:
    """Return clip keys present in one reference shard (strip file extension)."""
    keys: list[str] = []
    for name in list_tar_members(tar_bytes):
        if name.endswith(".missing"):
            continue
        stem = PurePosixPath(name).stem
        if stem:
            keys.append(stem)
    return keys


def fetch_modality_shard(root: str, modality: str, coord: ShardCoordinate) -> bytes:
    return fetch_bytes(modality_shard_uri(root, modality, coord))


def fetch_clip_member(shard_bytes: bytes, clip_key: str, ext: str) -> bytes | None:
    """Read `{clip_key}.{ext}` from one modality shard tar."""
    return read_tar_member(shard_bytes, f"{clip_key}.{ext}")


def load_front_camera_timestamps_from_bytes(timestamp_tar_bytes: bytes) -> tuple[list[int], list[float], list[float]]:
    """Load per-frame front-camera exposure bounds from one in-memory clip tar.

    Returns ``(frame_index, start_us, end_us)`` using ``start/end_microseconds_system``.
    Pose is interpolated at the starting timestamp (see the clip readme).
    """
    import re

    import numpy as np

    frame_indices: list[int] = []
    start_us: list[float] = []
    end_us: list[float] = []
    with tarfile.open(fileobj=io.BytesIO(timestamp_tar_bytes), mode="r:*") as tar:
        for member in tar.getmembers():
            if not member.name.endswith(".start_end_timestamp.json"):
                continue
            payload = tar.extractfile(member)
            assert payload is not None
            record = json.loads(payload.read())
            match = re.search(r"\.(\d+)\.", member.name)
            assert match is not None
            frame_indices.append(int(match.group(1)))
            start_us.append(float(record["start_microseconds_system"]))
            end_us.append(float(record["end_microseconds_system"]))

    order = np.argsort(frame_indices)
    indices = np.asarray(frame_indices, dtype=np.int64)[order]
    starts = np.asarray(start_us, dtype=np.float64)[order]
    ends = np.asarray(end_us, dtype=np.float64)[order]

    # Callers consume the bounds by position, so a missing frame shifts every
    # later frame by one (33 ms, ~0.6 m of ego motion at speed) and the result
    # still passes every finite / ordered / monotonic check downstream. Reject
    # it here, where the ids are known, instead of handing back a list whose
    # index no longer means the frame number.
    frame_ids = indices.tolist()
    if frame_ids != list(range(len(frame_ids))):
        missing = sorted(set(range(len(frame_ids))) - set(frame_ids))
        raise ValueError(
            f"front_camera_timestamp frame ids are not contiguous from 0 "
            f"({len(frame_ids)} members, missing {missing[:8]})"
        )
    return frame_ids, starts.tolist(), ends.tolist()


def load_front_camera_timestamps(timestamp_tar: Path) -> tuple[list[int], list[float], list[float]]:
    """Load per-frame front-camera exposure bounds from one clip tar on disk."""
    return load_front_camera_timestamps_from_bytes(timestamp_tar.read_bytes())


def fetch_curated_tar(label_kind: str, clip_key: str) -> bytes | None:
    """Best-effort fetch of one curated label tar from PBSS."""
    uri = curated_label_uri(label_kind, clip_key)
    try:
        return fetch_bytes(uri, profile=MADS_CURATED_PROFILE, endpoint_url=MADS_CURATED_ENDPOINT)
    except subprocess.CalledProcessError:
        return None


def write_member_to_temp(member_bytes: bytes, filename: str, directory: Path) -> Path:
    path = directory / filename
    path.write_bytes(member_bytes)
    return path


def materialize_clip_inputs(
    *,
    clip_key: str,
    rig_shard: bytes,
    radar_shard: bytes,
    pose_shard: bytes,
    metas_shard: bytes,
    timestamp_shard: bytes | None = None,
    label_shards: Mapping[str, bytes] | None = None,
    label_root: Path | None = None,
    fetch_labels: bool = False,
) -> dict[str, Path | bytes | dict | int | float | None]:
    """Extract per-clip inputs from aligned shard bytes for the rasterizer.

    Radar, pose, and rig stay in memory. Labels are staged on disk only when
    fetched or copied from a local tree. Missing required inputs raise
    ``FileNotFoundError``; missing optional labels are omitted silently.
    """
    rig_bytes = fetch_clip_member(rig_shard, clip_key, "json")
    radar_bytes = fetch_clip_member(radar_shard, clip_key, "tar")
    pose_bytes = fetch_clip_member(pose_shard, clip_key, "tar")
    metas_bytes = fetch_clip_member(metas_shard, clip_key, "json")
    if rig_bytes is None or radar_bytes is None or pose_bytes is None or metas_bytes is None:
        missing = [
            name
            for name, payload in (
                ("rig_json", rig_bytes),
                ("radar_raw", radar_bytes),
                ("vehicle_pose", pose_bytes),
                ("metas", metas_bytes),
            )
            if payload is None
        ]
        raise FileNotFoundError(f"{clip_key}: missing shard members: {missing}")

    metas = json.loads(metas_bytes)
    num_frames = int(metas["nb_frames"])
    # No default: framerate scales the whole symmetric frame axis twice (video
    # duration and frame scale), so guessing 30 for a clip recorded at another
    # rate misplaces every scan by seconds and the output still looks normal.
    if "framerate" not in metas:
        raise KeyError(f"{clip_key}: metas has no framerate")
    framerate = float(metas["framerate"])

    timestamp_bytes: bytes | None = None
    if timestamp_shard is not None:
        timestamp_bytes = fetch_clip_member(timestamp_shard, clip_key, "tar")

    staging: Path | None = None
    label_dir: Path | None = None
    label_names = CURATED_LABEL_KEYS
    if label_shards:
        fetched: dict[str, bytes | None] = {}
        for name in label_names:
            shard = label_shards.get(name)
            if shard is None:
                fetched[name] = None
                continue
            try:
                fetched[name] = fetch_clip_member(shard, clip_key, "tar")
            except FileNotFoundError:
                fetched[name] = None
        if any(payload is not None for payload in fetched.values()):
            staging = Path(tempfile.mkdtemp(prefix=f"radar_bev_{clip_key[:16]}_"))
            label_dir = staging / "labels"
            label_dir.mkdir()
            for name, payload in fetched.items():
                if payload is not None:
                    (label_dir / f"{name}.tar").write_bytes(payload)
    elif label_root is not None and label_root.is_dir():
        staging = Path(tempfile.mkdtemp(prefix=f"radar_bev_{clip_key[:16]}_"))
        label_dir = staging / "labels"
        label_dir.mkdir()
        for name in label_names:
            src = label_root / f"{name}.tar"
            if src.exists():
                (label_dir / f"{name}.tar").write_bytes(src.read_bytes())
    elif fetch_labels:
        fetched = {name: fetch_curated_tar(name, clip_key) for name in label_names}
        if any(payload is not None for payload in fetched.values()):
            staging = Path(tempfile.mkdtemp(prefix=f"radar_bev_{clip_key[:16]}_"))
            label_dir = staging / "labels"
            label_dir.mkdir()
            for name, payload in fetched.items():
                if payload is not None:
                    (label_dir / f"{name}.tar").write_bytes(payload)

    return {
        "staging_dir": staging,
        "clip_key": clip_key,
        "radar_bytes": radar_bytes,
        "vehicle_pose_bytes": pose_bytes,
        "timestamp_bytes": timestamp_bytes,
        "rig_json": json.loads(rig_bytes),
        "label_src": label_dir if label_dir is not None and any(label_dir.iterdir()) else None,
        "num_frames": num_frames,
        "framerate": framerate,
    }


def pack_directory_to_tar_bytes(root: Path, arcname_prefix: str = "") -> bytes:
    """Tar every file under ``root`` preserving relative paths."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            arcname = f"{arcname_prefix}/{rel}" if arcname_prefix else rel
            tar.add(path, arcname=arcname)
    return buffer.getvalue()


def build_output_shard(
    samples: list[tuple[str, bytes]],
    *,
    missing_clip_keys: Sequence[str] = (),
    clip_key_order: Sequence[str],
) -> bytes:
    """Build one aligned webdataset shard with inner tars or missing markers.

    Members follow *clip_key_order*, which must be the source shard's clip
    order. Alignment is positional, not by key: the loader opens one tar per
    data key and zips the iterators together, pairing member *i* of every tar
    into one sample without comparing their names. A shard ordered differently
    from its siblings therefore hands each clip another clip's camera frames
    and captions, and the key grouping downstream splits the mismatched members
    into samples that are each missing whatever the other tar contributed.

    Writing the rasterized clips and the placeholders as two blocks satisfies
    this only when every clip is one or the other, so the ordering has to be
    restored from the reference shard rather than from either group.
    """
    payloads = dict(samples)
    markers = set(missing_clip_keys)
    ordered = [clip_key for clip_key in clip_key_order if clip_key in payloads or clip_key in markers]
    if len(ordered) != len(payloads) + len(markers):
        unplaced = sorted((set(payloads) | markers).difference(clip_key_order))
        raise ValueError(f"clip_key_order is missing {len(unplaced)} of the shard's clips: {unplaced[:5]}")

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for clip_key in ordered:
            inner_tar = payloads.get(clip_key)
            if inner_tar is None:
                tarinfo = tarfile.TarInfo(name=f"{clip_key}.missing")
                tarinfo.size = 0
                tar.addfile(tarinfo, io.BytesIO(b""))
                continue
            tarinfo = tarfile.TarInfo(name=f"{clip_key}.tar")
            tarinfo.size = len(inner_tar)
            tar.addfile(tarinfo, io.BytesIO(inner_tar))
    return buffer.getvalue()


def write_missing_shard(clip_keys: list[str]) -> bytes:
    """Build a shard whose clips are all ``.missing`` placeholders."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for clip_key in clip_keys:
            tarinfo = tarfile.TarInfo(name=f"{clip_key}.missing")
            tarinfo.size = 0
            tar.addfile(tarinfo, io.BytesIO(b""))
    return buffer.getvalue()


def iter_processable_clips(
    reference_shard: bytes,
    radar_shard: bytes,
) -> Iterator[str]:
    """Yield clip keys that have both a reference entry and radar data."""
    radar_keys = set(clip_keys_in_shard(radar_shard))
    for clip_key in clip_keys_in_shard(reference_shard):
        if clip_key in radar_keys:
            yield clip_key


def build_radar_bev_wdinfo(reference_wdinfo: dict, *, output_root: str) -> dict:
    """Derive wdinfo for the ``radar_bev`` modality from a reference manifest.

    Shard coordinates are copied verbatim. ``output_root`` points at the full
    modality directory, while WebDataset wdinfo stores its parent partition
    root and resolves the nested storage key separately.
    """
    root_suffix = output_root
    if root_suffix.startswith(f"s3://{MADS_WEBDATASET_BUCKET}/"):
        root_suffix = root_suffix.removeprefix(f"s3://{MADS_WEBDATASET_BUCKET}/")
    elif root_suffix.startswith("gs://"):
        root_suffix = root_suffix.split("://", 1)[1].split("/", 1)[1]
    modality_suffix = f"/{OUTPUT_RADAR_BEV_PREFIX}"
    if not root_suffix.endswith(modality_suffix):
        raise ValueError(f"output_root must end with {modality_suffix!r}, got {output_root!r}")
    partition_root = root_suffix[: -len(modality_suffix)]

    return {
        "data_keys": [OUTPUT_RADAR_BEV_PREFIX],
        "chunk_size": reference_wdinfo.get("chunk_size", 1000),
        "data_list": reference_wdinfo["data_list"],
        "root": partition_root.rstrip("/"),
        "data_list_key_count": reference_wdinfo.get("data_list_key_count"),
        "total_key_count": reference_wdinfo.get("total_key_count"),
    }

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Process one aligned MADS webdataset shard into the ``radar_bev`` modality.

Each worker handles one ``{part}/{shard}.tar`` coordinate. Clips that lack
radar, rig, or pose data are skipped; clips that fail rasterization are logged
and omitted from the output shard.

Example (single shard, local output):

    uv run python -m projects.cosmos3.tokenizer.radar_tokenizer.tools.process_shard \\
        --partition Germany_20s \\
        --version v1 \\
        --resolution resolution_1080 \\
        --shard part_000000/000000.tar \\
        --output-root /tmp/radar_processed/front_radar_ars620 \\
        --constants-dir projects/cosmos3/tokenizer/radar_tokenizer/data/constants

Example (upload to GCS):

    uv run python -m projects.cosmos3.tokenizer.radar_tokenizer.tools.process_shard \\
        --partition Germany_20s --version v1 --resolution resolution_1080 \\
        --shard part_000000/000000.tar \\
        --output-root gs://your-bucket/radar_processed/front_radar_ars620 \\
        --fetch-labels
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

from cosmos_framework.data.tokenizer.radar import alignment as radar_alignment
from cosmos_framework.data.tokenizer.radar import mads as M
from cosmos_framework.data.tokenizer.radar import rasterizer as R
from cosmos_framework.data.tokenizer.radar.ars620 import (
    DEFAULT_TIME_SOURCE,
    TIME_SOURCES,
    TimeSource,
    validate_ars620_rig,
)
from cosmos_framework.data.tokenizer.radar.mads import (
    INPUT_FRONT_CAMERA_TIMESTAMP_KEY,
    INPUT_RADAR_RAW_KEY,
    INPUT_RIG_JSON_KEY,
    INPUT_VEHICLE_POSE_KEY,
    REFERENCE_METAS_KEY,
    ShardCoordinate,
    build_output_shard,
    clip_keys_in_shard,
    fetch_clip_member,
    fetch_modality_shard,
    iter_processable_clips,
    materialize_clip_inputs,
    modality_shard_uri,
    put_bytes,
    s3_uri,
)


def _is_remote(path: str) -> bool:
    return path.startswith("gs://") or path.startswith("s3://")


def _output_shard_uri(output_root: str, coord: ShardCoordinate) -> str:
    root = output_root.rstrip("/")
    if _is_remote(root):
        scheme, _, remainder = root.partition("://")
        bucket, _, prefix = remainder.partition("/")
        key = f"{prefix}/{coord.rel_path}" if prefix else coord.rel_path
        return s3_uri(bucket, key)
    return str(Path(root) / coord.rel_path)


def _output_exists(path: str) -> bool:
    if not _is_remote(path):
        return Path(path).is_file()
    _, _, remainder = path.partition("://")
    bucket, _, key = remainder.partition("/")
    result = subprocess.run(
        [
            "aws",
            "s3api",
            "head-object",
            "--profile",
            M.MADS_WEBDATASET_PROFILE,
            "--bucket",
            bucket,
            "--key",
            key,
        ],
        check=False,
        capture_output=True,
    )
    return result.returncode == 0


def process_one_shard(
    *,
    partition: M.MadsPartition,
    coord: ShardCoordinate,
    output_root: str,
    constants_dir: Path,
    fetch_labels: bool,
    alignment: radar_alignment.AlignmentMode,
    stride: int,
    dry_run: bool,
    skip_existing: bool,
    verbose: bool,
    workers: int,
    time_source: TimeSource = DEFAULT_TIME_SOURCE,
) -> dict[str, int]:
    """Rasterize every processable clip in one shard coordinate."""
    M.check_output_prefix_matches_time_source(output_root, time_source)
    destination = _output_shard_uri(output_root, coord)
    if skip_existing and _output_exists(destination):
        print(f"skip existing {destination}")
        return {"planned": 0, "written": 0, "failed": 0, "skipped": 0}

    root = partition.data_root
    reference_shard = fetch_modality_shard(root, REFERENCE_METAS_KEY, coord)
    rig_shard = fetch_modality_shard(root, INPUT_RIG_JSON_KEY, coord)
    radar_shard = fetch_modality_shard(root, INPUT_RADAR_RAW_KEY, coord)
    pose_shard = fetch_modality_shard(root, INPUT_VEHICLE_POSE_KEY, coord)

    timestamp_shard: bytes | None = None
    if alignment != "symmetric":
        try:
            timestamp_shard = fetch_modality_shard(root, INPUT_FRONT_CAMERA_TIMESTAMP_KEY, coord)
        except subprocess.CalledProcessError as error:
            if alignment == "camera_timestamp":
                raise RuntimeError(
                    f"{coord.rel_path}: front_camera_timestamp shard required for --alignment camera_timestamp"
                ) from error

    reference_keys = clip_keys_in_shard(reference_shard)
    candidates = list(iter_processable_clips(reference_shard, radar_shard))
    clip_keys: list[str] = []
    for clip_key in candidates:
        try:
            rig_bytes = fetch_clip_member(rig_shard, clip_key, "json")
            if rig_bytes is None:
                raise FileNotFoundError(f"{clip_key}: missing rig_json shard member")
            rig_json = json.loads(rig_bytes)
            validate_ars620_rig(rig_json, clip_key=clip_key)
            clip_keys.append(clip_key)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
            print(f"  skip {clip_key}: {error}")
    print(f"{coord.rel_path}: {len(clip_keys)}/{len(candidates)} clips on ARS 620 platforms")

    if dry_run:
        return {"planned": len(clip_keys), "written": 0, "failed": 0, "skipped": len(reference_keys) - len(clip_keys)}

    norms, codes = R.load_constants(constants_dir)
    del norms, codes
    label_shards = (
        {key: fetch_modality_shard(root, key, coord) for key in M.CURATED_LABEL_KEYS}
        if fetch_labels and clip_keys
        else None
    )

    samples: list[tuple[str, bytes]] = []
    failed = 0
    for index, clip_key in enumerate(clip_keys):
        staging_dir: Path | None = None
        try:
            staged = materialize_clip_inputs(
                clip_key=clip_key,
                rig_shard=rig_shard,
                radar_shard=radar_shard,
                pose_shard=pose_shard,
                metas_shard=reference_shard,
                timestamp_shard=timestamp_shard,
                label_shards=label_shards,
            )
            staging_dir = staged["staging_dir"]
            inner_tar = R.process_clip(
                radar_tar=staged["radar_bytes"],
                vehicle_pose_tar=staged["vehicle_pose_bytes"],
                rig_json=staged["rig_json"],
                clip_key=clip_key,
                num_frames=int(staged["num_frames"]),
                framerate=float(staged["framerate"]),
                constants_dir=constants_dir,
                label_src=staged["label_src"],
                timestamp_tar=staged["timestamp_bytes"],
                alignment=alignment,
                stride=stride,
                verbose=verbose,
                workers=workers,
                time_source=time_source,
            )
            samples.append((clip_key, inner_tar))
        # ``tarfile.TarError`` does not derive from ``OSError``, so without it a
        # single unreadable clip tar escapes and discards the whole shard's work.
        except (FileNotFoundError, ValueError, KeyError, OSError, tarfile.TarError) as error:
            failed += 1
            print(f"  skip {clip_key}: {type(error).__name__}: {error}")
        finally:
            if staging_dir is not None:
                shutil.rmtree(staging_dir, ignore_errors=True)

        if (index + 1) % 10 == 0 or index + 1 == len(clip_keys):
            print(f"  progress {index + 1}/{len(clip_keys)} written={len(samples)} failed={failed}")

    if not samples and failed:
        # Every clip failed, so the shard would be written as nothing but
        # zero-byte ``.missing`` markers. The loader treats those as "this clip
        # has no radar", making a systematic failure (bad constants, a rig
        # schema change, ``--stride 0``) indistinguishable from absent data --
        # and permanent, because ``--skip-existing`` would skip the key later.
        raise RuntimeError(
            f"{coord.rel_path}: all {failed} clips failed; refusing to write a shard of only missing markers"
        )

    written_keys = {clip_key for clip_key, _ in samples}
    missing_clip_keys = [clip_key for clip_key in reference_keys if clip_key not in written_keys]
    shard_bytes = build_output_shard(samples, missing_clip_keys=missing_clip_keys, clip_key_order=reference_keys)
    if _is_remote(destination):
        put_bytes(shard_bytes, destination)
    else:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(shard_bytes)

    print(
        f"wrote {destination} "
        f"({len(samples)} radar clips, {len(missing_clip_keys)} missing markers, {len(shard_bytes) / 1e6:.1f} MB)"
    )
    return {
        "planned": len(clip_keys),
        "written": len(samples),
        "failed": failed,
        "skipped": len(missing_clip_keys),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partition",
        required=True,
        help="country_duration folder, e.g. Germany_20s or Germany_20s/resolution_720/...",
    )
    parser.add_argument("--version", default="v1", choices=("v0", "v1"))
    parser.add_argument("--resolution", default="resolution_720")
    parser.add_argument("--aspect-ratio", default="aspect_ratio_16_9")
    parser.add_argument("--frames", default="frames_10_30")
    parser.add_argument("--shard", required=True, help="part/shard.tar, e.g. part_000000/000000.tar")
    parser.add_argument(
        "--output-root",
        required=True,
        help="local directory or object-store prefix for radar_processed/front_radar_ars620",
    )
    parser.add_argument(
        "--constants-dir",
        type=Path,
        default=R.DEFAULT_CONSTANTS_DIR,
        help="directory holding normalization.json and class_codes.json",
    )
    parser.add_argument(
        "--fetch-labels",
        action="store_true",
        help="load aligned object/map label shards from the MADS partition",
    )
    parser.add_argument(
        "--alignment",
        choices=("auto", "camera_timestamp", "symmetric"),
        default="auto",
        help="radar-to-video sync: auto uses camera timestamps when present, else symmetric heuristic",
    )
    parser.add_argument(
        "--time-source",
        choices=TIME_SOURCES,
        default=DEFAULT_TIME_SOURCE,
        help=(
            "per-scan clock for every time lookup: sensor (ARS 620 PTP measurement time) or host "
            "(Ethernet arrival; reproduces radar_processed/front_radar_ars620)"
        ),
    )
    parser.add_argument("--stride", type=int, default=1, help="keep every Nth radar cycle")
    parser.add_argument("--dry-run", action="store_true", help="count clips only, do not rasterize")
    parser.add_argument("--skip-existing", action="store_true", help="do not replace an existing output shard")
    parser.add_argument("--verbose", action="store_true", help="per-cycle rasterization logs")
    parser.add_argument(
        "--workers",
        type=int,
        default=R.DEFAULT_WORKERS,
        help="parallel cycle workers per clip (default: cpu count, override with RADAR_BEV_WORKERS)",
    )
    parser.add_argument("--list-input-keys", action="store_true", help="print modality URIs and exit")
    args = parser.parse_args()

    if "/" in args.partition and args.partition.count("/") >= 3:
        country_duration, resolution, aspect_ratio, frames = args.partition.split("/", 3)
        partition = M.MadsPartition(
            country_duration=country_duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            frames=frames,
            version=args.version,
        )
    else:
        partition = M.MadsPartition(
            country_duration=args.partition,
            resolution=args.resolution,
            aspect_ratio=args.aspect_ratio,
            frames=args.frames,
            version=args.version,
        )

    coord = ShardCoordinate.from_rel(args.shard)
    root = partition.data_root

    if args.list_input_keys:
        for key in (
            REFERENCE_METAS_KEY,
            INPUT_RIG_JSON_KEY,
            INPUT_RADAR_RAW_KEY,
            INPUT_VEHICLE_POSE_KEY,
            INPUT_FRONT_CAMERA_TIMESTAMP_KEY,
        ):
            print(modality_shard_uri(root, key, coord))
        print(_output_shard_uri(args.output_root, coord))
        return

    stats = process_one_shard(
        partition=partition,
        coord=coord,
        output_root=args.output_root,
        constants_dir=args.constants_dir,
        fetch_labels=args.fetch_labels,
        alignment=args.alignment,
        stride=args.stride,
        dry_run=args.dry_run,
        skip_existing=args.skip_existing,
        verbose=args.verbose,
        workers=args.workers,
        time_source=args.time_source,
    )
    print(
        f"done {coord.rel_path}: planned={stats['planned']} written={stats['written']} "
        f"failed={stats['failed']} skipped={stats.get('skipped', 0)}"
    )


if __name__ == "__main__":
    main()

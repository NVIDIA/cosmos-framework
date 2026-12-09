# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Rasterize curated clips into sensor-specific processed-radar tars.

The curated bucket is a flat per-clip layout (not webdataset shards). While
``mads-large-dm`` is still being backfilled, this worker reads radar, pose, rig,
and labels from PBSS and writes
``radar_proc/front_radar_ars620/{clip_key}.tar``.

Inputs stay in memory except optional label tars, which land in a short-lived
``/tmp`` directory. Nothing is copied onto Lustre.

Example (one clip):

    uv run python -m projects.cosmos3.tokenizer.radar_tokenizer.tools.process_curated --clip-key CLIP

Example (all radar clips, skip already-written outputs):

    uv run python -m projects.cosmos3.tokenizer.radar_tokenizer.tools.process_curated --jobs 24 --skip-existing
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

from cosmos_framework.data.tokenizer.radar import alignment as radar_alignment
from cosmos_framework.data.tokenizer.radar import mads as M
from cosmos_framework.data.tokenizer.radar import rasterizer as R
from cosmos_framework.data.tokenizer.radar.ars620 import DEFAULT_TIME_SOURCE, TIME_SOURCES, TimeSource

DEFAULT_FRAMERATE = 30.0
REQUIRED_FETCH_ATTEMPTS = 4


def _s3_missing(error: subprocess.CalledProcessError) -> bool:
    blob = error.stderr or error.stdout or b""
    text = blob.decode("utf-8", "replace") if isinstance(blob, bytes) else blob
    return "404" in text or "Not Found" in text or "NoSuchKey" in text


def _fetch_curated(kind: str, clip_key: str, ext: str = "tar") -> bytes:
    uri = M.curated_uri(kind, clip_key, ext)
    last_error: subprocess.CalledProcessError | None = None
    for attempt in range(REQUIRED_FETCH_ATTEMPTS):
        try:
            return M.fetch_bytes(uri, profile=M.MADS_CURATED_PROFILE, endpoint_url=M.MADS_CURATED_ENDPOINT)
        except subprocess.CalledProcessError as error:
            if _s3_missing(error):
                raise
            last_error = error
            time.sleep(1.5**attempt)
    assert last_error is not None
    raise last_error


def _fetch_curated_optional(kind: str, clip_key: str, ext: str = "tar") -> bytes | None:
    uri = M.curated_uri(kind, clip_key, ext)
    try:
        return M.fetch_bytes(uri, profile=M.MADS_CURATED_PROFILE, endpoint_url=M.MADS_CURATED_ENDPOINT)
    except subprocess.CalledProcessError:
        return None


def _count_tar_files(payload: bytes) -> int:
    with tarfile.open(fileobj=BytesIO(payload), mode="r:*") as tar:
        return sum(1 for member in tar.getmembers() if member.isfile())


def _stage_labels(clip_key: str) -> Path | None:
    staging = Path(tempfile.mkdtemp(prefix=f"radar_bev_{clip_key[:16]}_", dir="/tmp"))
    label_dir = staging / "labels"
    label_dir.mkdir()
    wrote = False
    with ThreadPoolExecutor(max_workers=len(M.CURATED_LABEL_KEYS)) as pool:
        pending = {pool.submit(_fetch_curated_optional, kind, clip_key, "tar"): kind for kind in M.CURATED_LABEL_KEYS}
        for future, kind in pending.items():
            payload = future.result()
            if payload is None:
                continue
            (label_dir / f"{kind}.tar").write_bytes(payload)
            wrote = True
    if not wrote:
        shutil.rmtree(staging, ignore_errors=True)
        return None
    return staging


def process_one_clip(
    clip_key: str,
    *,
    constants_dir: Path,
    output_prefix: str,
    alignment: radar_alignment.AlignmentMode,
    stride: int,
    skip_existing: bool,
    fetch_labels: bool,
    dry_run: bool,
    verbose: bool,
    time_source: TimeSource = DEFAULT_TIME_SOURCE,
) -> dict[str, str | int]:
    """Rasterize one curated clip and upload its processed ARS 620 tar."""
    M.check_output_prefix_matches_time_source(output_prefix, time_source)
    destination = f"{output_prefix.rstrip('/')}/{clip_key}.tar"
    if skip_existing and M.curated_object_exists(M.curated_radar_bev_kind(time_source), clip_key, "tar"):
        return {"clip_key": clip_key, "status": "skipped_existing"}

    radar_bytes = _fetch_curated("radar_raw", clip_key, "tar")
    pose_bytes = _fetch_curated("vehicle_pose", clip_key, "tar")
    rig_bytes = _fetch_curated("rig", clip_key, "json")
    num_frames = _count_tar_files(pose_bytes)
    if num_frames < 3:
        raise ValueError(f"{clip_key}: vehicle_pose has {num_frames} frames")

    if dry_run:
        return {"clip_key": clip_key, "status": "planned", "num_frames": num_frames}

    staging: Path | None = None
    try:
        if fetch_labels:
            staging = _stage_labels(clip_key)
        label_src = (staging / "labels") if staging is not None else None
        inner_tar = R.process_clip(
            radar_tar=radar_bytes,
            vehicle_pose_tar=pose_bytes,
            rig_json=json.loads(rig_bytes),
            clip_key=clip_key,
            num_frames=num_frames,
            framerate=DEFAULT_FRAMERATE,
            constants_dir=constants_dir,
            label_src=label_src,
            alignment=alignment,
            stride=stride,
            verbose=verbose,
            workers=1,
            time_source=time_source,
        )
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)

    if destination.startswith("s3://"):
        M.put_bytes(inner_tar, destination, profile=M.MADS_CURATED_PROFILE, endpoint_url=M.MADS_CURATED_ENDPOINT)
    else:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(inner_tar)
    return {
        "clip_key": clip_key,
        "status": "written",
        "num_frames": num_frames,
        "bytes": len(inner_tar),
        "destination": destination,
    }


def _worker(payload: dict) -> dict[str, str | int]:
    clip_key = str(payload["clip_key"])
    try:
        return process_one_clip(
            clip_key,
            constants_dir=Path(str(payload["constants_dir"])),
            output_prefix=str(payload["output_prefix"]),
            alignment=payload["alignment"],  # type: ignore[arg-type]
            stride=int(payload["stride"]),
            skip_existing=bool(payload["skip_existing"]),
            fetch_labels=bool(payload["fetch_labels"]),
            dry_run=bool(payload["dry_run"]),
            verbose=bool(payload["verbose"]),
            time_source=payload["time_source"],  # type: ignore[arg-type]
        )
    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        OSError,
        # ``tarfile.TarError`` does not derive from ``OSError``; without it a
        # corrupt input tar escapes ``future.result()`` and ends the whole run.
        tarfile.TarError,
        subprocess.CalledProcessError,
        json.JSONDecodeError,
    ) as error:
        return {"clip_key": clip_key, "status": "failed", "error": f"{type(error).__name__}: {error}"}


def _load_clip_keys(args: argparse.Namespace) -> list[str]:
    if args.clip_key:
        return [args.clip_key]
    if args.keys_file is not None:
        return [line.strip() for line in args.keys_file.read_text().splitlines() if line.strip()]
    return M.list_curated_stems("radar_raw", suffix=".tar")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-key", help="process a single clip key")
    parser.add_argument("--keys-file", type=Path, help="text file of clip keys, one per line")
    parser.add_argument("--offset", type=int, default=0, help="skip the first N keys")
    parser.add_argument("--limit", type=int, default=0, help="process at most this many keys (0 = all)")
    parser.add_argument("--shard-index", type=int, default=0, help="this worker's shard in 0..num-shards-1")
    parser.add_argument("--num-shards", type=int, default=1, help="split the key list across this many workers")
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="destination prefix for {clip_key}.tar (default: the curated prefix for --time-source)",
    )
    parser.add_argument(
        "--constants-dir",
        type=Path,
        default=R.DEFAULT_CONSTANTS_DIR,
    )
    parser.add_argument("--alignment", choices=("auto", "camera_timestamp", "symmetric"), default="symmetric")
    parser.add_argument("--time-source", choices=TIME_SOURCES, default=DEFAULT_TIME_SOURCE)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1, help="parallel clip workers")
    parser.add_argument("--skip-existing", action="store_true", help="skip clips that already have processed radar")
    parser.add_argument("--no-labels", action="store_true", help="skip map/object labels (radar-only grids)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must be in 0..num-shards-1")

    if args.output_prefix is None:
        args.output_prefix = f"s3://{M.MADS_CURATED_BUCKET}/mads-large/{M.curated_radar_bev_kind(args.time_source)}"
    keys = _load_clip_keys(args)
    keys = keys[args.offset :]
    if args.limit > 0:
        keys = keys[: args.limit]
    if args.num_shards > 1:
        keys = [key for index, key in enumerate(keys) if index % args.num_shards == args.shard_index]
    print(
        f"planned {len(keys)} clips  jobs={args.jobs}  shard={args.shard_index}/{args.num_shards}  "
        f"output={args.output_prefix}"
    )

    if args.skip_existing and not args.clip_key:
        done = set(M.list_curated_stems(M.curated_radar_bev_kind(args.time_source), suffix=".tar"))
        before = len(keys)
        keys = [key for key in keys if key not in done]
        print(f"skip-existing: {before - len(keys)} already written, {len(keys)} remaining")

    payloads = [
        {
            "clip_key": key,
            "constants_dir": str(args.constants_dir),
            "output_prefix": args.output_prefix,
            "alignment": args.alignment,
            "stride": args.stride,
            "skip_existing": bool(args.skip_existing),
            "fetch_labels": not args.no_labels,
            "dry_run": args.dry_run,
            "verbose": args.verbose,
            "time_source": args.time_source,
        }
        for key in keys
    ]

    counts = {"written": 0, "failed": 0, "skipped_existing": 0, "planned": 0}

    def consume(result: dict[str, str | int]) -> None:
        status = str(result.get("status", "failed"))
        counts[status] = counts.get(status, 0) + 1
        if status == "failed":
            print(f"  fail {result['clip_key']}: {result.get('error')}", flush=True)
        elif status == "written":
            done = counts["written"]
            if done == 1 or done % 10 == 0 or done == len(keys):
                print(
                    f"  wrote {result['clip_key']} ({result.get('bytes', 0)} bytes)  {done}/{len(keys)}",
                    flush=True,
                )

    jobs = max(1, args.jobs)
    if jobs == 1:
        for payload in payloads:
            consume(_worker(payload))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(_worker, payload): str(payload["clip_key"]) for payload in payloads}
            for future in as_completed(futures):
                try:
                    consume(future.result())
                except Exception as error:  # noqa: BLE001 - one dead worker must not end the run
                    # An OOM-killed child raises BrokenProcessPool here, which
                    # would otherwise discard the counters and every remaining
                    # clip. Count it against the clip and keep going.
                    consume(
                        {
                            "clip_key": futures[future],
                            "status": "failed",
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )

    print(
        f"done planned={len(keys)} written={counts.get('written', 0)} "
        f"failed={counts.get('failed', 0)} skipped={counts.get('skipped_existing', 0)}"
    )


if __name__ == "__main__":
    main()

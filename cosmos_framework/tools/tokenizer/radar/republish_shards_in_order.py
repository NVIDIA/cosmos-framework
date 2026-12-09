# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Republish ``radar_bev`` shards with their members in the reference shard's clip order.

The first backfill wrote each shard as two blocks -- every rasterized clip, then every
``.missing`` placeholder -- while every other modality's tar for the same coordinate lists
its clips in the reference shard's order. The loader aligns modalities positionally: it
opens one tar per data key and zips the iterators, pairing member *i* of each into one
sample without comparing names. A shard in block order therefore hands each radar clip
another clip's camera frames and captions, and the key grouping downstream splits the
mismatched members into samples that are each missing what the other tar contributed. A
radar-only recipe never notices, because one tar has nothing to align against.

The payloads themselves are correct, so this rewrites the sequence rather than
re-rasterizing. The bucket is immutable -- an overwrite is answered with success but
ignored, and DeleteObject is refused -- so corrected shards go to a second prefix and the
original is left to be deleted by someone who holds that permission.

Every shard is republished, including the ones that happen to already be in order, because
the loader reads one prefix and that prefix has to be complete. Resume state is the
destination object itself, so re-running skips what has already landed.

Example (one shard):

    uv run python -m projects.cosmos3.tokenizer.radar_tokenizer.tools.republish_shards_in_order \\
        --partition Germany_20s --version v1 --resolution resolution_1080 \\
        --shard part_000000/000000.tar

Example (a slice of a shard list, as a Slurm array task):

    uv run python -m projects.cosmos3.tokenizer.radar_tokenizer.tools.republish_shards_in_order \\
        --shards-file shards.tsv --shard-index "${SLURM_ARRAY_TASK_ID}" --shard-stride 256
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cosmos_framework.data.tokenizer.radar import mads as M
from cosmos_framework.data.tokenizer.radar.mads import (
    OUTPUT_RADAR_BEV_PREFIX,
    OUTPUT_RADAR_BEV_PREFIX_LEGACY,
    REFERENCE_METAS_KEY,
    MadsPartition,
    ShardCoordinate,
    clip_keys_in_shard,
    fetch_modality_shard,
    modality_shard_uri,
)


def _source_uri(root: str, coord: ShardCoordinate) -> str:
    return modality_shard_uri(root, OUTPUT_RADAR_BEV_PREFIX_LEGACY, coord)


def _destination_uri(root: str, coord: ShardCoordinate) -> str:
    return modality_shard_uri(root, OUTPUT_RADAR_BEV_PREFIX, coord)


def _object_size(uri: str) -> int | None:
    """Return one object's size, or None when it does not exist."""
    _, _, remainder = uri.partition("://")
    bucket, _, key = remainder.partition("/")
    done = subprocess.run(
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
            "--query",
            "ContentLength",
            "--output",
            "text",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        return None
    return int(done.stdout.strip())


def _download(uri: str, dest: Path) -> None:
    subprocess.run(
        ["aws", "s3", "cp", "--profile", M.MADS_WEBDATASET_PROFILE, "--quiet", uri, str(dest)],
        check=True,
    )


def _upload(src: Path, uri: str) -> None:
    subprocess.run(
        ["aws", "s3", "cp", "--profile", M.MADS_WEBDATASET_PROFILE, "--quiet", str(src), uri],
        check=True,
    )


def _member_sizes(path: Path) -> dict[str, int]:
    with tarfile.open(path, mode="r:") as archive:
        return {member.name: member.size for member in archive.getmembers() if member.isfile()}


def _member_names(path: Path) -> list[str]:
    with tarfile.open(path, mode="r:") as archive:
        return [member.name for member in archive.getmembers() if member.isfile()]


def _rewrite_in_reference_order(source: Path, dest: Path, order: list[str]) -> None:
    """Re-emit *source*'s members into *dest* following *order*.

    Members are streamed one at a time, so peak memory is the copy buffer
    rather than the clip, which matters because a rasterized clip runs to
    hundreds of megabytes.
    """
    with tarfile.open(source, mode="r:") as reader, tarfile.open(dest, mode="w") as writer:
        by_stem = {member.name.split(".")[0]: member for member in reader.getmembers() if member.isfile()}
        for stem in order:
            member = by_stem.get(stem)
            if member is None:
                continue
            payload = reader.extractfile(member)
            if payload is None:
                raise ValueError(f"{source.name}: member {member.name} has no payload")
            writer.addfile(member, payload)


def ordered_stems(stems: Sequence[str], reference_order: Sequence[str], *, rel_path: str) -> list[str]:
    """Return ``reference_order`` if the shard has exactly those clips.

    Extra members (not in the reference) and missing members both desynchronize
    the positional zip, so either is a hard error. Placeholders must stay, in
    their reference positions.
    """
    stem_set = set(stems)
    unknown = sorted(stem_set.difference(reference_order))
    if unknown:
        raise ValueError(f"{rel_path}: {len(unknown)} members absent from the reference order: {unknown[:3]}")
    missing = [stem for stem in reference_order if stem not in stem_set]
    if missing:
        raise ValueError(f"{rel_path}: {len(missing)} reference clips missing from the shard: {missing[:3]}")
    return list(reference_order)


def republish_one_shard(
    *,
    partition: MadsPartition,
    coord: ShardCoordinate,
    scratch_root: Path,
    dry_run: bool,
    force: bool,
) -> dict[str, int | str]:
    """Republish one shard in reference order, or report why it was left alone."""
    root = partition.data_root
    source_uri = _source_uri(root, coord)
    destination_uri = _destination_uri(root, coord)

    if not force and _object_size(destination_uri) is not None:
        return {"state": "already-published", "bytes": 0}

    reference_order = clip_keys_in_shard(fetch_modality_shard(root, REFERENCE_METAS_KEY, coord))

    scratch = Path(tempfile.mkdtemp(prefix="republish_", dir=scratch_root))
    try:
        source = scratch / "source.tar"
        _download(source_uri, source)
        original = _member_sizes(source)
        names = list(original)
        stems = [name.split(".")[0] for name in names]
        target = ordered_stems(stems, reference_order, rel_path=coord.rel_path)

        if dry_run:
            return {
                "state": "would-publish" if stems != target else "would-copy-in-order",
                "bytes": source.stat().st_size,
                "members": len(names),
            }

        dest = scratch / "ordered.tar"
        _rewrite_in_reference_order(source, dest, target)

        # A truncated or reordered-but-lossy rewrite would be indistinguishable from the
        # original bug once uploaded, so refuse to publish unless every member survived at
        # its original size and the sequence now matches.
        rewritten = _member_sizes(dest)
        if rewritten != original:
            raise ValueError(f"{coord.rel_path}: member set or sizes changed during rewrite")
        if [name.split(".")[0] for name in _member_names(dest)] != target:
            raise ValueError(f"{coord.rel_path}: rewrite did not land in reference order")

        _upload(dest, destination_uri)

        # The bucket answers an ignored write with success, so confirm the object landed at
        # the expected size rather than trusting the upload's exit status.
        local_size = dest.stat().st_size
        published = _object_size(destination_uri)
        if published != local_size:
            raise ValueError(f"{coord.rel_path}: published {published} bytes, expected {local_size}")

        return {"state": "published", "bytes": local_size, "members": len(rewritten)}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _read_shards_file(path: Path) -> list[tuple[str, str]]:
    """Read ``partition<TAB>part/shard.tar`` rows, ignoring blanks and comments."""
    rows: list[tuple[str, str]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t") if "\t" in line else line.split()
        if len(fields) != 2:
            raise ValueError(f"{path}: expected 'partition<TAB>part/shard.tar', got {line!r}")
        rows.append((fields[0], fields[1]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--partition", help="country_duration folder, e.g. Germany_20s")
    parser.add_argument("--version", default="v1", choices=("v0", "v1"))
    parser.add_argument("--resolution", default="resolution_1080")
    parser.add_argument("--aspect-ratio", default="aspect_ratio_16_9")
    parser.add_argument("--frames", default="frames_10_30")
    parser.add_argument("--shard", help="part/shard.tar, e.g. part_000000/000000.tar")
    parser.add_argument("--shards-file", type=Path, help="TSV of 'partition<TAB>part/shard.tar' rows")
    parser.add_argument("--shard-index", type=int, default=0, help="offset into --shards-file")
    parser.add_argument("--shard-stride", type=int, default=1, help="take every Nth row from --shard-index")
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=Path("/tmp"),
        help="Local staging for the download and the rewrite; needs twice the largest shard.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Shards handled concurrently; each needs its own disk.")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be published without writing.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild and re-upload even when the destination exists. The bucket ignores overwrites, "
        "so this only helps for destinations that are absent or were never completed.",
    )
    args = parser.parse_args()

    if args.shards_file is None and (args.partition is None or args.shard is None):
        parser.error("pass either --shards-file or both --partition and --shard")

    if args.shards_file is not None:
        rows = _read_shards_file(args.shards_file)[args.shard_index :: args.shard_stride]
    else:
        rows = [(args.partition, args.shard)]

    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    print(f"republishing {len(rows)} shards with {args.workers} worker(s) into {OUTPUT_RADAR_BEV_PREFIX}")

    def run(row: tuple[str, str]) -> dict[str, int | str]:
        partition_name, rel = row
        partition = MadsPartition(
            country_duration=partition_name,
            resolution=args.resolution,
            aspect_ratio=args.aspect_ratio,
            frames=args.frames,
            version=args.version,
        )
        coord = ShardCoordinate.from_rel(rel)
        started = time.monotonic()
        try:
            result = republish_one_shard(
                partition=partition,
                coord=coord,
                scratch_root=args.scratch_dir,
                dry_run=args.dry_run,
                force=args.force,
            )
        except Exception as error:  # noqa: BLE001 - one bad shard must not end the task
            print(f"FAIL {partition_name}/{rel}: {type(error).__name__}: {error}", flush=True)
            return {"state": "failed", "bytes": 0}
        megabytes = int(result.get("bytes", 0)) / 1e6
        elapsed = time.monotonic() - started
        rate = megabytes / elapsed if elapsed > 0 and megabytes else 0.0
        print(
            f"{result['state']:19s} {partition_name}/{rel} ({megabytes:.0f} MB, {elapsed:.1f}s, {rate:.0f} MB/s)",
            flush=True,
        )
        return result

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run, rows))
    else:
        results = [run(row) for row in rows]

    tally: dict[str, int] = {}
    moved = 0
    for result in results:
        state = str(result["state"])
        tally[state] = tally.get(state, 0) + 1
        moved += int(result.get("bytes", 0))
    print(f"\n{' '.join(f'{state}={count}' for state, count in sorted(tally.items()))} published={moved / 1e9:.1f} GB")


if __name__ == "__main__":
    main()

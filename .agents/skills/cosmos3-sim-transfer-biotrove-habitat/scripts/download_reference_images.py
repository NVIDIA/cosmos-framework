#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Download the seven mapped BioTrove photographs for this recipe.

reference_images.json pairs each filename id with its BioTrove photo_id and
photo_url. This script saves that original photograph. It does not copy the
photographs into the recipe repository.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    # Skill note (not in the source): --local-ids limits the download to the named filename ids, so that
    # one photograph can be fetched by its licence. Without it the script downloads every row, as before.
    parser.add_argument(
        "--local-ids",
        nargs="*",
        help="Filename ids to download. Omit to download every image in the manifest.",
    )
    return parser.parse_args()


def suffix_for(url: str) -> str:
    path = url.split("?", 1)[0].rstrip("/").lower()
    for suffix in (".jpeg", ".jpg", ".png", ".webp"):
        if path.endswith(suffix):
            return suffix
    return ".jpg"


def download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "biotrove-cosmos-recipe/2.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        destination.write_bytes(response.read())


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    images = manifest["images"]
    if args.local_ids:
        wanted = list(dict.fromkeys(args.local_ids))
        known = {str(row["local_id"]) for row in images}
        missing = [local_id for local_id in wanted if local_id not in known]
        if missing:
            raise RuntimeError(f"local_id not in {args.manifest}: {', '.join(missing)}")
        images = [row for row in images if str(row["local_id"]) in wanted]
    seen: set[str] = set()
    args.output.mkdir(parents=True, exist_ok=True)
    for row in images:
        local_id = str(row["local_id"])
        if local_id in seen:
            raise RuntimeError(f"Duplicate local_id {local_id}")
        seen.add(local_id)
        photo_url = str(row["photo_url"]).strip()
        if not photo_url:
            raise RuntimeError(f"{local_id} has an empty photo_url")
        destination = args.output / f"biotrove_{local_id}{suffix_for(photo_url)}"
        if not destination.exists():
            download(photo_url, destination)
        print(
            f"{destination.name}  photo_id={row['photo_id']}  "
            f"{row['scientificName']}"
        )

    print(f"Downloaded {len(images)} reference images to {args.output}")


if __name__ == "__main__":
    main()

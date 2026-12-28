# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Materialize a pinned public multimodal instruction subset as local SFT conversations."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Keep the dataset identity and its exact revision together for provenance checks.
DATASET_URL = "https://huggingface.co/datasets/HuggingFaceH4/llava-instruct-mix-vsft/tree/4c04c8302cb25a9c7ee48d2dfda99308d432f87c"
DATASET, REVISION = DATASET_URL.removeprefix("https://huggingface.co/datasets/").split("/tree/")


def convert_messages(messages: list[dict[str, Any]], media: list[str]) -> list[dict[str, Any]]:
    """Preserve turns and image placement while resolving dataset-local image indices."""
    result = []
    for message in messages:
        content = []
        for item in message["content"]:
            if item["type"] == "image":
                index = item["index"]
                if type(index) is not int or not 0 <= index < len(media):
                    raise ValueError("LLaVA image index is outside the row's media list")
                content.append({"type": "image", "image": media[index]})
            elif item["type"] == "text" and isinstance(item["text"], str):
                content.append({"type": "text", "text": item["text"]})
            else:
                raise ValueError("LLaVA content must be text or an indexed image")
        result.append({"role": message["role"], "content": content})
    return result


def read_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def materialize_row(item: dict[str, Any], output: Path, split: str) -> tuple[dict[str, Any], set[str]]:
    media, hashes = [], set()
    for image in item["row"]["images"]:
        url = image["src"]
        parsed = urllib.parse.urlparse(url)
        if parsed.hostname != "datasets-server.huggingface.co" or REVISION not in parsed.path.split("/"):
            raise ValueError("Dataset viewer image does not belong to the pinned revision")
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
        digest = hashlib.sha256(payload).hexdigest()
        relative = f"media/{digest}{Path(parsed.path).suffix}"
        path = output / relative
        if not path.exists():
            path.write_bytes(payload)
        media.append(relative)
        hashes.add(digest)
    return {
        "id": f"llava-{split}-{item['row_idx']}",
        "messages": convert_messages(item["row"]["messages"], media),
    }, hashes


def prepare(output: Path, train_samples: int, validation_samples: int) -> None:
    """Refuse overwrites and keep validation images disjoint from training images."""
    if min(train_samples, validation_samples) < 1:
        raise ValueError("Both splits need at least one row")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing to overwrite non-empty output directory {output}")
    if read_json(f"https://huggingface.co/api/datasets/{DATASET}")["sha"] != REVISION:
        raise ValueError("Dataset viewer no longer serves the pinned source revision")
    (output / "media").mkdir(parents=True, exist_ok=True)
    train_images: set[str] = set()
    manifest: dict[str, Any] = {"dataset": DATASET, "revision": REVISION, "splits": {}}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for split, source_split, count in (
            ("train", "train", train_samples),
            ("validation", "test", validation_samples),
        ):
            accepted, offset, indices = 0, 0, []
            with (output / f"{split}.jsonl").open("x", encoding="utf-8") as stream:
                while accepted < count:
                    query = urllib.parse.urlencode(
                        {
                            "dataset": DATASET,
                            "config": "default",
                            "split": source_split,
                            "offset": offset,
                            "length": min(100, count - accepted),
                        }
                    )
                    page = read_json("https://datasets-server.huggingface.co/rows?" + query)["rows"]
                    if not page or offset > max(1000, count * 20):
                        raise ValueError("Insufficient disjoint rows in the bounded dataset subset")
                    futures = [pool.submit(materialize_row, item, output, source_split) for item in page]
                    for item, future in zip(page, futures, strict=True):
                        row, images = future.result()
                        if split == "validation" and images & train_images:
                            continue
                        if split == "train":
                            train_images.update(images)
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        indices.append(item["row_idx"])
                        accepted += 1
                        if accepted == count:
                            break
                    offset += len(page)
            manifest["splits"][split] = {
                "source_split": source_split,
                "row_indices": indices,
                "sha256": hashlib.sha256((output / f"{split}.jsonl").read_bytes()).hexdigest(),
            }
    manifest["media_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((output / "media").iterdir())
    }
    (output / "source.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-samples", type=int, default=512)
    parser.add_argument("--validation-samples", type=int, default=64)
    args = parser.parse_args()
    prepare(args.output, args.train_samples, args.validation_samples)
    print(f"Prepared {args.output}; source revision, row indices and checksums are in source.json")


if __name__ == "__main__":
    main()

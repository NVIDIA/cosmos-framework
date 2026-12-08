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

import argparse
import io
import json
import os
import re
import sys
import tarfile
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import webdataset as wds
from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image

SUPPORTED_IMAGE_EXTENSIONS: set[str] = {"jpg", "jpeg", "png", "webp", "tiff", "bmp"}
DEFAULT_REPO_ID = "ILSVRC/imagenet-1k"
DEFAULT_SPLIT = "train"
DEFAULT_SHARD_PREFIX = "imagenet-train"
DEFAULT_SAMPLES_PER_SHARD = 4096


@dataclass(slots=True)
class CuratedSample:
    key: str
    image_ext: str
    image_bytes: bytes
    metadata: dict[str, Any] | None = None


@dataclass(slots=True)
class CurationSummary:
    dataset_name: str
    split: str
    sample_count: int
    shard_count: int
    samples_per_shard: int
    include_json: bool
    tar_files: list[str]
    extension_counts: dict[str, int]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stream Hugging Face ImageNet-1K train data and write WebDataset shards "
            "compatible with tokenizer iFID reconstruction evaluation."
        )
    )
    parser.add_argument("--output_dir", type=Path, required=True, help="Local directory for output tar shards.")
    parser.add_argument("--repo_id", type=str, default=DEFAULT_REPO_ID, help="Hugging Face dataset repo id.")
    parser.add_argument("--split", type=str, default=DEFAULT_SPLIT, help="Dataset split to export.")
    parser.add_argument(
        "--samples_per_shard",
        type=int,
        default=DEFAULT_SAMPLES_PER_SHARD,
        help="Maximum number of samples per tar shard.",
    )
    parser.add_argument(
        "--shard_prefix",
        type=str,
        default=DEFAULT_SHARD_PREFIX,
        help="Tar shard filename prefix. Shards are written as <prefix>-%%06d.tar.",
    )
    parser.add_argument(
        "--include_json",
        action="store_true",
        help="Also emit per-sample JSON metadata with label and class-name fields.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional limit for smoke tests or partial exports.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing tar shards and manifest in output_dir before writing.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify output tar shards after writing by checking sample grouping and counts.",
    )
    parser.add_argument(
        "--hf_token_env_var",
        type=str,
        default="HF_TOKEN",
        help="Environment variable used to resolve the Hugging Face access token.",
    )
    return parser


def sanitize_sample_stem(stem: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return sanitized or "sample"


def normalize_image_extension(image_path: str | None) -> str:
    if image_path:
        suffix = Path(image_path).suffix.lower().lstrip(".")
        if suffix in SUPPORTED_IMAGE_EXTENSIONS:
            return suffix
    return "jpeg"


def build_sample_key(index: int, split: str, image_path: str | None) -> str:
    path_stem = Path(image_path).stem if image_path else f"{index:09d}"
    return f"{split}-{index:09d}-{sanitize_sample_stem(path_stem)}"


def reencode_image_bytes(image_bytes: bytes, image_ext: str) -> tuple[bytes, str]:
    with Image.open(io.BytesIO(image_bytes)) as image:
        converted = image.convert("RGB")
        output = io.BytesIO()
        target_ext = image_ext if image_ext in SUPPORTED_IMAGE_EXTENSIONS else "jpeg"
        save_format = "JPEG" if target_ext in {"jpg", "jpeg"} else target_ext.upper()
        converted.save(output, format=save_format, quality=95)
        return output.getvalue(), target_ext


def build_sample_metadata(
    *,
    repo_id: str,
    split: str,
    label_idx: int,
    label_name: str,
    image_path: str | None,
) -> dict[str, Any]:
    return {
        "label": int(label_idx),
        "clip_label": label_name,
        "simple_label": label_name.split(",")[0].strip(),
        "split": split,
        "source": f"hf://{repo_id}",
        "path": image_path,
    }


def build_curated_sample(
    *,
    repo_id: str,
    index: int,
    split: str,
    sample: dict[str, Any],
    label_names: list[str],
    include_json: bool,
) -> CuratedSample:
    image_record = sample["image"]
    if not isinstance(image_record, dict):
        raise TypeError(f"Expected decoded=False image record dict, got {type(image_record)!r}")

    image_bytes = image_record.get("bytes")
    image_path = image_record.get("path")
    if image_bytes is None:
        raise ValueError(f"Missing image bytes for sample index {index}, path={image_path!r}")

    image_ext = normalize_image_extension(image_path)
    if image_ext not in SUPPORTED_IMAGE_EXTENSIONS:
        image_bytes, image_ext = reencode_image_bytes(image_bytes, image_ext)

    label_idx = int(sample["label"])
    label_name = label_names[label_idx]
    metadata = None
    if include_json:
        metadata = build_sample_metadata(
            repo_id=repo_id,
            split=split,
            label_idx=label_idx,
            label_name=label_name,
            image_path=image_path,
        )

    return CuratedSample(
        key=build_sample_key(index=index, split=split, image_path=image_path),
        image_ext=image_ext,
        image_bytes=image_bytes,
        metadata=metadata,
    )


def iter_hf_curated_samples(
    *,
    repo_id: str,
    split: str,
    include_json: bool,
    max_samples: int | None,
    hf_token_env_var: str,
) -> tuple[Iterator[CuratedSample], list[str]]:
    token = os.environ.get(hf_token_env_var)
    dataset = load_dataset(repo_id, split=split, streaming=True, token=token)
    label_feature = dataset.features["label"]
    label_names = [str(name) for name in label_feature.names]
    raw_dataset = dataset.cast_column("image", HFImage(decode=False))

    def generator() -> Iterator[CuratedSample]:
        for index, sample in enumerate(raw_dataset):
            if max_samples is not None and index >= max_samples:
                break
            yield build_curated_sample(
                repo_id=repo_id,
                index=index,
                split=split,
                sample=sample,
                label_names=label_names,
                include_json=include_json,
            )

    return generator(), label_names


def cleanup_output_dir(output_dir: Path) -> None:
    for path in output_dir.glob("*.tar"):
        path.unlink()
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()


def write_manifest(output_dir: Path, summary: CurationSummary) -> Path:
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(asdict(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def write_samples_to_webdataset(
    *,
    samples: Iterable[CuratedSample],
    output_dir: Path,
    dataset_name: str,
    split: str,
    shard_prefix: str,
    samples_per_shard: int,
    include_json: bool,
    overwrite: bool,
) -> CurationSummary:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_tars = sorted(output_dir.glob("*.tar"))
    if existing_tars and not overwrite:
        raise FileExistsError(
            f"Output directory {output_dir} already contains {len(existing_tars)} tar shards. "
            "Use --overwrite to replace them."
        )
    if overwrite:
        cleanup_output_dir(output_dir)

    pattern = str(output_dir / f"{shard_prefix}-%06d.tar")
    extension_counts: dict[str, int] = {}
    sample_count = 0
    shard_rollover_count = 0

    with wds.ShardWriter(pattern, maxcount=samples_per_shard, maxsize=int(8e9)) as sink:
        for curated_sample in samples:
            sample_payload: dict[str, Any] = {
                "__key__": curated_sample.key,
                curated_sample.image_ext: curated_sample.image_bytes,
            }
            if curated_sample.metadata is not None:
                sample_payload["json"] = json.dumps(curated_sample.metadata, sort_keys=True).encode("utf-8")
            sink.write(sample_payload)

            sample_count += 1
            shard_rollover_count += 1
            extension_counts[curated_sample.image_ext] = extension_counts.get(curated_sample.image_ext, 0) + 1
            if shard_rollover_count == samples_per_shard:
                shard_rollover_count = 0

    tar_files = sorted(path.name for path in output_dir.glob("*.tar"))
    if sample_count == 0:
        raise RuntimeError("No samples were written. Refusing to create an empty ImageNet train export.")

    summary = CurationSummary(
        dataset_name=dataset_name,
        split=split,
        sample_count=sample_count,
        shard_count=len(tar_files),
        samples_per_shard=samples_per_shard,
        include_json=include_json,
        tar_files=tar_files,
        extension_counts=dict(sorted(extension_counts.items())),
    )
    write_manifest(output_dir, summary)
    return summary


def verify_webdataset_shards(
    *,
    output_dir: Path,
    expected_sample_count: int,
    include_json: bool,
) -> None:
    sample_count = 0
    for tar_path in sorted(output_dir.glob("*.tar")):
        sample_members: dict[str, set[str]] = {}
        with tarfile.open(tar_path, "r") as tar_file:
            for member in tar_file.getmembers():
                if not member.isfile():
                    continue
                member_path = Path(member.name)
                sample_members.setdefault(member_path.stem, set()).add(member_path.suffix.lower().lstrip("."))

        if not sample_members:
            raise RuntimeError(f"Verification failed: {tar_path} contains no samples.")

        for sample_key, suffixes in sample_members.items():
            if not suffixes.intersection(SUPPORTED_IMAGE_EXTENSIONS):
                raise RuntimeError(f"Verification failed: {tar_path} sample {sample_key} has no supported image entry.")
            if include_json and "json" not in suffixes:
                raise RuntimeError(f"Verification failed: {tar_path} sample {sample_key} is missing json metadata.")
        sample_count += len(sample_members)

    if sample_count != expected_sample_count:
        raise RuntimeError(
            f"Verification failed: expected {expected_sample_count} samples, found {sample_count} across shard tar files."
        )


def run(args: argparse.Namespace) -> CurationSummary:
    samples, _ = iter_hf_curated_samples(
        repo_id=args.repo_id,
        split=args.split,
        include_json=args.include_json,
        max_samples=args.max_samples,
        hf_token_env_var=args.hf_token_env_var,
    )
    summary = write_samples_to_webdataset(
        samples=samples,
        output_dir=args.output_dir,
        dataset_name=args.repo_id,
        split=args.split,
        shard_prefix=args.shard_prefix,
        samples_per_shard=args.samples_per_shard,
        include_json=args.include_json,
        overwrite=args.overwrite,
    )
    if args.verify:
        verify_webdataset_shards(
            output_dir=args.output_dir,
            expected_sample_count=summary.sample_count,
            include_json=args.include_json,
        )
    return summary


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    summary = run(args)
    print(json.dumps(asdict(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
    # Work around an environment-specific interpreter teardown abort seen after
    # successful HF streaming exports in this repo's runtime.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

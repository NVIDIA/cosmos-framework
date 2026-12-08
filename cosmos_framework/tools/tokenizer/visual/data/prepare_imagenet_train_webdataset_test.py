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

from __future__ import annotations  # noqa: I001

import io
import tarfile
from pathlib import Path

import pytest
from PIL import Image

from cosmos_framework.tools.tokenizer.visual.data.prepare_imagenet_train_webdataset import (
    CuratedSample,
    build_sample_key,
    normalize_image_extension,
    verify_webdataset_shards,
    write_samples_to_webdataset,
)

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def make_image_bytes(color: tuple[int, int, int]) -> bytes:
    image = Image.new("RGB", (8, 8), color=color)
    output = io.BytesIO()
    image.save(output, format="JPEG")
    return output.getvalue()


def test_build_sample_key_uses_split_index_and_path_stem() -> None:
    key = build_sample_key(index=7, split="train", image_path="n03954731_53652_n03954731.JPEG")
    assert key == "train-000000007-n03954731_53652_n03954731"


def test_normalize_image_extension_handles_uppercase_jpeg_suffix() -> None:
    assert normalize_image_extension("n03954731_53652_n03954731.JPEG") == "jpeg"


def test_write_samples_to_webdataset_and_verify(tmp_path: Path) -> None:
    samples = [
        CuratedSample(
            key="train-000000000-sample-a",
            image_ext="jpeg",
            image_bytes=make_image_bytes((255, 0, 0)),
            metadata={"label": 0, "clip_label": "tench"},
        ),
        CuratedSample(
            key="train-000000001-sample-b",
            image_ext="jpeg",
            image_bytes=make_image_bytes((0, 255, 0)),
            metadata={"label": 1, "clip_label": "goldfish"},
        ),
    ]

    summary = write_samples_to_webdataset(
        samples=samples,
        output_dir=tmp_path,
        dataset_name="ILSVRC/imagenet-1k",
        split="train",
        shard_prefix="imagenet-train",
        samples_per_shard=1,
        include_json=True,
        overwrite=False,
    )

    assert summary.sample_count == 2
    assert summary.shard_count == 2
    assert summary.tar_files == ["imagenet-train-000000.tar", "imagenet-train-000001.tar"]
    assert (tmp_path / "manifest.json").exists()

    verify_webdataset_shards(output_dir=tmp_path, expected_sample_count=2, include_json=True)

    with tarfile.open(tmp_path / "imagenet-train-000000.tar", "r") as tar_file:
        names = sorted(member.name for member in tar_file.getmembers() if member.isfile())
    assert names == [
        "train-000000000-sample-a.jpeg",
        "train-000000000-sample-a.json",
    ]

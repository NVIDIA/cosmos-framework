# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU tests for the LanceDB image loader against ``LanceSFTImageDataset``."""

from __future__ import annotations

import io
import json
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from cosmos_framework.callbacks.cosmos_dataloader_state import CosmosDataLoaderStateCallback
from cosmos_framework.datasets.generator.joint_dataloader import PackingDataLoader, custom_collate_fn
from cosmos_framework.datasets.generator.lance.sample_rng import derive_lance_sample_seed, isolated_sample_rng
from cosmos_framework.datasets.generator.local_datasets.sft_recipes.lance_sft_image import LanceSFTImageDataset
from cosmos_framework.datasets.generator.local_datasets.sft_recipes.lancedb_sft_image import (
    LanceDBSFTImageDataset,
    get_lancedb_sft_image_dataset,
)

lancedb = pytest.importorskip("lancedb")
pa = pytest.importorskip("pyarrow")

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_NUM_ROWS = 40
_NO_CAPTION, _NO_IMAGE, _ZERO_WEIGHT, _DOUBLE_WEIGHT = 3, 4, 5, 6


class _Tokenizer:
    def tokenize_text(self, text: str, **_: object) -> list[int]:
        return list(text.encode())


def _png(index: int) -> bytes:
    pixels = np.random.default_rng(index).integers(0, 256, (30 + index, 48, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def _rows(start: int, stop: int):
    rows = range(start, stop)
    weights = {_ZERO_WEIGHT: 0.0, _DOUBLE_WEIGHT: 2.0, 7: None}
    return pa.table(
        {
            "uuid": [f"set/{i}" for i in rows],
            "caption_short": [None if i == _NO_CAPTION else f"short {i}" for i in rows],
            "caption_dense": [None if i == _NO_CAPTION else f"dense caption {i}" for i in rows],
            "sample_weight": pa.array([weights.get(i, 1.0) for i in rows], pa.float32()),
            "image": pa.array([None if i == _NO_IMAGE else _png(i) for i in rows], pa.large_binary()),
        }
    )


@pytest.fixture
def table_args(tmp_path: Path) -> dict[str, str]:
    credentials = tmp_path / "credentials.json"
    credentials.write_text(json.dumps({"aws_access_key_id": "unused", "aws_secret_access_key": "unused"}))
    rows = _rows(0, _NUM_ROWS)
    schema = pa.schema([*list(rows.schema)[:-1], lancedb.blob("image")])
    lancedb.connect(str(tmp_path)).create_table("images", data=rows, schema=schema)
    return {"lance_uri": f"{tmp_path}/images.lance", "credential_path": str(credentials)}


def _reader(table_args: dict[str, str], rank: int = 0, world_size: int = 1, **kwargs) -> LanceDBSFTImageDataset:
    reader = get_lancedb_sft_image_dataset(
        **table_args, resolution="256", read_batch_size=4, num_download_threads=2, **kwargs
    )
    reader._processor = _Tokenizer()
    reader.shard_world_size, reader.shard_rank = world_size, rank
    return reader


def _assert_same(actual: dict, expected: dict) -> None:
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(actual[key], value), key
        else:
            assert actual[key] == value, key


def _one_pass(reader: LanceDBSFTImageDataset) -> list[dict]:
    samples = []
    for sample in reader:
        if sample["sample_epoch"] > 0:
            return samples
        samples.append(sample)
    return samples


def test_shards_match_lance_sft(table_args: dict[str, str]) -> None:
    pytest.importorskip("lance")
    for rank in range(3):
        reader = _reader(table_args, rank, 3)
        reference = LanceSFTImageDataset(**table_args, resolution="256")
        reference.shard_world_size, reference.shard_rank = 3, rank
        np.testing.assert_array_equal(reader._open_shard()[1], reference._open_shard()[1])


def test_one_pass_reads_every_usable_row(table_args: dict[str, str]) -> None:
    keys = [s["__key__"] for rank in range(3) for s in _one_pass(_reader(table_args, rank, 3))]
    expected = [f"set/{i}" for i in range(_NUM_ROWS) if i not in (_NO_CAPTION, _NO_IMAGE, _ZERO_WEIGHT)]
    assert sorted(keys) == sorted([*expected, f"set/{_DOUBLE_WEIGHT}"])


def test_samples_match_lance_sft(table_args: dict[str, str], tmp_path: Path) -> None:
    reader = _reader(table_args)
    reference = LanceSFTImageDataset(**table_args, resolution="256", cfg_dropout_rate=reader.cfg_dropout_rate)
    reference._processor = _Tokenizer()
    for sample in _one_pass(reader):
        index = int(sample["__key__"].removeprefix("set/"))
        path = tmp_path / "image.png"
        path.write_bytes(_png(index))
        seed = derive_lance_sample_seed(
            base_seed=1234,
            pass_index=0,
            slot=sample.pop("sample_index"),
            source_name="lance_sft_image",
            source_variant="",
            sample_id=sample["__key__"],
        )
        row = {"caption_short": f"short {index}", "caption_dense": f"dense caption {index}"}
        with isolated_sample_rng(seed):
            expected = reference.process_one_sample(sample["__key__"], row, str(path))
        assert expected is not None
        assert sample.pop("__url__") == f"{table_args['lance_uri']}#set/{index}"
        expected.pop("__url__")
        _assert_same(sample, {**expected, "sample_worker_id": 0, "sample_epoch": 0})


@pytest.mark.parametrize("consumed", [1, 17, 50])
def test_resume_continues_after_the_table_changes(table_args: dict[str, str], consumed: int) -> None:
    uninterrupted = list(islice(_reader(table_args, table_version=1), consumed + 45))
    callback = CosmosDataLoaderStateCallback()
    for sample in uninterrupted[:consumed]:
        callback._update_state_from_batch(custom_collate_fn([sample]))
    state = callback.state_dict()

    table = lancedb.connect(str(Path(table_args["lance_uri"]).parent)).open_table("images")
    table.add(_rows(_NUM_ROWS, _NUM_ROWS + 10))
    table.delete("uuid = 'set/8'")

    CosmosDataLoaderStateCallback().load_state_dict(state)
    resumed = list(islice(_reader(table_args, table_version=1), 45))
    for actual, expected in zip(resumed, uninterrupted[consumed:], strict=True):
        _assert_same(actual, expected)


def test_resume_through_packing_dataloader(table_args: dict[str, str]) -> None:
    def _packed():
        return PackingDataLoader(
            torch.utils.data.DataLoader(_reader(table_args, table_version=1), collate_fn=custom_collate_fn),
            tokenizer_spatial_compression_factor=16,
            tokenizer_temporal_compression_factor=4,
            patch_spatial=2,
            max_sequence_length=400,
            lookahead_limit=1,
        )

    uninterrupted = list(islice(_packed(), 12))
    # Two images fit; the third is read, does not fit, and waits for the next batch.
    assert all(len(batch["images"]) == 2 for batch in uninterrupted)
    callback = CosmosDataLoaderStateCallback()
    for batch in uninterrupted[:5]:
        callback._update_state_from_batch(batch)

    CosmosDataLoaderStateCallback().load_state_dict(callback.state_dict())
    for actual, expected in zip(islice(_packed(), 7), uninterrupted[5:], strict=True):
        assert actual["ai_caption"] == expected["ai_caption"]
        assert actual["sample_index"] == expected["sample_index"]
        for actual_image, expected_image in zip(actual["images"], expected["images"], strict=True):
            assert torch.equal(actual_image[0], expected_image[0])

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

"""Tests for cosmos3 tokenizer datasets module.

Key config parameters being tested:
- patch_size: [1, 16, 16]
- min_resolution: [64, 64]
- max_resolution: [512, 512]
- size_factor: 16
- temporal_padding_to: 1
- text_context_length: 64
- collate_key: ["text_inputs", "text_targets"]
- concat_key: ["feats", "coords"]
"""

import ctypes
import hashlib
import io
import json
import os
import random
import re
import signal
import tarfile
import threading
import time
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from pytest import MonkeyPatch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_no_replace_shardlist_basic_iterates_weighted_epoch_without_replacement(monkeypatch: MonkeyPatch) -> None:
    """NoReplaceShardlistBasic should expand source weights and attach resume metadata."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 0, 1))
    source_a = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source_a",
    )
    source_b = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source_b",
    )
    urls = [
        TarSample(path="a0.tar", root="root", keys=[], meta=source_a, dset_id="a", num_samples=10),
        TarSample(path="a1.tar", root="root", keys=[], meta=source_a, dset_id="a", num_samples=10),
        TarSample(path="b0.tar", root="root", keys=[], meta=source_b, dset_id="b", num_samples=10),
        TarSample(path="b1.tar", root="root", keys=[], meta=source_b, dset_id="b", num_samples=10),
    ]
    distributor = distributors.NoReplaceShardlistBasic(
        data_weight_dict={"source_a": 1.0, "source_b": 0.5},
        shuffle=True,
        shuffle_seed_offset=1994,
    )
    distributor.set_urls(urls)
    distributor.set_chunk_size(10)

    iterator = iter(distributor)
    first_epoch = [next(iterator)["url"] for _ in range(3)]
    first_epoch_paths = {url.path for url in first_epoch}

    assert len(first_epoch_paths) == 3
    assert sum(url.meta.source == "source_a" for url in first_epoch) == 2
    assert sum(url.meta.source == "source_b" for url in first_epoch) == 1
    assert [url.sample_meta.sample_index for url in first_epoch] == [1, 2, 3]
    assert all(url.sample_meta.sample_worker_id == 0 for url in first_epoch)
    assert all(url.sample_meta.sample_stream_name == "default" for url in first_epoch)


def test_no_replace_shardlist_basic_uses_stable_fractional_subset_across_epochs() -> None:
    """Fractional source weights should select the same shards before epoch reshuffling."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source_b",
    )
    urls = [
        TarSample(path=f"b{idx}.tar", root="root", keys=[], meta=source, dset_id="b", num_samples=10)
        for idx in range(4)
    ]
    distributor = distributors.NoReplaceShardlistBasic(
        data_weight_dict={"source_b": 0.5},
        shuffle=True,
        shuffle_seed_offset=0,
    )
    distributor.set_urls(urls)

    epoch0_paths = {url.path for url in distributor._expand_epoch_urls(0)}
    epoch1_paths = {url.path for url in distributor._expand_epoch_urls(1)}

    assert len(epoch0_paths) == 2
    assert epoch1_paths == epoch0_paths


def test_no_replace_shardlist_basic_coherent_source_groups_preserve_weighted_epoch() -> None:
    """Global worker blocks should share a source without changing weighted exposure."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    sources = {
        source_name: DatasetInfo(
            object_store_config=ObjectStoreConfig(enabled=False),
            wdinfo=[],
            source=source_name,
        )
        for source_name in ("source_a", "source_b")
    }
    urls = [
        TarSample(
            path=f"{source_name}-{index}.tar",
            root="root",
            keys=[],
            meta=sources[source_name],
            dset_id=source_name,
            num_samples=10,
        )
        for source_name in sources
        for index in range(8)
    ]
    distributor = distributors.NoReplaceShardlistBasic(
        data_weight_dict={"source_a": 1.0, "source_b": 1.0},
        shuffle=True,
        shuffle_seed_offset=1994,
        coherent_source_groups=True,
    )
    distributor.set_urls(urls)

    epoch_urls = distributor._expand_epoch_urls(0, total_workers=4)
    assert sorted(url.path for url in epoch_urls) == sorted(url.path for url in urls)
    assert all(
        len({url.meta.source for url in epoch_urls[start_idx : start_idx + 4]}) == 1
        for start_idx in range(0, len(epoch_urls), 4)
    )

    rank_urls = [
        distributor._shard_epoch_urls(
            epoch_urls,
            rank=rank,
            world_size=4,
            worker_id=0,
            num_workers=1,
        )
        for rank in range(4)
    ]
    assert all(
        len({rank_urls[rank][local_index].meta.source for rank in range(4)}) == 1
        for local_index in range(len(rank_urls[0]))
    )


def test_no_replace_shardlist_basic_per_worker_source_groups_align_each_worker_stream() -> None:
    """Each worker ID may use a different source while remaining coherent across ranks."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    sources = {
        source_name: DatasetInfo(
            object_store_config=ObjectStoreConfig(enabled=False),
            wdinfo=[],
            source=source_name,
        )
        for source_name in ("source_a", "source_b", "source_c", "source_d")
    }
    urls = [
        TarSample(
            path=f"{source_name}-{index}.tar",
            root="root",
            keys=[],
            meta=sources[source_name],
            dset_id=source_name,
            num_samples=10,
        )
        for source_name in sources
        for index in range(8)
    ]
    distributor = distributors.NoReplaceShardlistBasic(
        shuffle=True,
        shuffle_seed_offset=1994,
        coherent_source_groups_per_worker=True,
    )
    distributor.set_urls(urls)

    epoch_urls = distributor._expand_epoch_urls(
        0,
        total_workers=8,
        world_size=4,
        num_workers=2,
    )
    assert sorted(url.path for url in epoch_urls) == sorted(url.path for url in urls)
    rank_worker_urls = {
        (rank, worker_id): distributor._shard_epoch_urls(
            epoch_urls,
            rank=rank,
            world_size=4,
            worker_id=worker_id,
            num_workers=2,
        )
        for rank in range(4)
        for worker_id in range(2)
    }
    local_length = len(rank_worker_urls[(0, 0)])
    assert all(
        len({rank_worker_urls[(rank, worker_id)][index].meta.source for rank in range(4)}) == 1
        for worker_id in range(2)
        for index in range(local_length)
    )


def test_no_replace_shardlist_basic_per_worker_rank_subgroups_preserve_weighted_epoch() -> None:
    """Rank subgroups should retain exposure while restoring global-batch source diversity."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    sources = {
        source_name: DatasetInfo(
            object_store_config=ObjectStoreConfig(enabled=False),
            wdinfo=[],
            source=source_name,
        )
        for source_name in ("source_a", "source_b", "source_c", "source_d")
    }
    urls = [
        TarSample(
            path=f"{source_name}-{index}.tar",
            root="root",
            keys=[],
            meta=sources[source_name],
            dset_id=source_name,
            num_samples=10,
        )
        for source_name in sources
        for index in range(8)
    ]
    distributor = distributors.NoReplaceShardlistBasic(
        data_weight_dict={"source_a": 1.0, "source_b": 0.5, "source_c": 1.0, "source_d": 0.5},
        shuffle=True,
        shuffle_seed_offset=1994,
        coherent_source_groups_per_worker=True,
        coherent_source_group_size=2,
    )
    distributor.set_urls(urls)

    epoch_urls = distributor._expand_epoch_urls(
        0,
        total_workers=8,
        world_size=4,
        num_workers=2,
    )
    expected_paths = sorted(url.path for url in distributor._build_weighted_url_repetition())
    assert sorted(url.path for url in epoch_urls) == expected_paths
    rank_worker_urls = {
        (rank, worker_id): distributor._shard_epoch_urls(
            epoch_urls,
            rank=rank,
            world_size=4,
            worker_id=worker_id,
            num_workers=2,
        )
        for rank in range(4)
        for worker_id in range(2)
    }
    local_length = len(rank_worker_urls[(0, 0)])
    assert all(
        len(
            {
                rank_worker_urls[(rank, worker_id)][index].meta.source
                for rank in range(rank_group_start, rank_group_start + 2)
            }
        )
        == 1
        for worker_id in range(2)
        for rank_group_start in (0, 2)
        for index in range(local_length)
    )
    assert any(
        len({rank_worker_urls[(rank, worker_id)][index].meta.source for rank in range(4)}) > 1
        for worker_id in range(2)
        for index in range(local_length)
    )


def test_no_replace_shardlist_basic_rejects_invalid_coherent_rank_group_size() -> None:
    """Rank subgroup sizing should be explicit, positive, and no larger than the topology."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    with pytest.raises(ValueError, match="requires coherent_source_groups_per_worker"):
        distributors.NoReplaceShardlistBasic(coherent_source_group_size=2)
    with pytest.raises(ValueError, match="must be positive"):
        distributors.NoReplaceShardlistBasic(
            coherent_source_groups_per_worker=True,
            coherent_source_group_size=0,
        )
    with pytest.raises(ValueError, match="requires coherent_source_groups_per_worker"):
        distributors.NoReplaceShardlistBasic(coherent_source_random_block_interval=2)
    with pytest.raises(ValueError, match="must be at least 2"):
        distributors.NoReplaceShardlistBasic(
            coherent_source_groups_per_worker=True,
            coherent_source_random_block_interval=1,
        )
    with pytest.raises(ValueError, match="requires coherent_source_random_block_interval"):
        distributors.NoReplaceShardlistBasic(
            coherent_source_groups_per_worker=True,
            coherent_source_alternate_group_size=2,
        )
    with pytest.raises(ValueError, match="must be positive"):
        distributors.NoReplaceShardlistBasic(
            coherent_source_groups_per_worker=True,
            coherent_source_random_block_interval=2,
            coherent_source_alternate_group_size=0,
        )
    distributor = distributors.NoReplaceShardlistBasic(
        coherent_source_groups_per_worker=True,
        coherent_source_group_size=5,
    )
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    distributor.set_urls(
        [TarSample(path=f"{index}.tar", root="root", keys=[], meta=source, dset_id="source") for index in range(8)]
    )
    with pytest.raises(ValueError, match="cannot exceed world_size"):
        distributor._expand_epoch_urls(0, total_workers=8, world_size=4, num_workers=2)


def test_no_replace_shardlist_basic_uneven_rank_subgroups_preserve_weighted_epoch() -> None:
    """A final smaller rank subgroup should preserve exposure and coherent prefixes."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    sources = {
        source_name: DatasetInfo(
            object_store_config=ObjectStoreConfig(enabled=False),
            wdinfo=[],
            source=source_name,
        )
        for source_name in ("source_a", "source_b", "source_c", "source_d")
    }
    urls = [
        TarSample(
            path=f"{source_name}-{index}.tar",
            root="root",
            keys=[],
            meta=sources[source_name],
            dset_id=source_name,
            num_samples=10,
        )
        for source_name in sources
        for index in range(96)
    ]
    distributor = distributors.NoReplaceShardlistBasic(
        data_weight_dict={"source_a": 1.0, "source_b": 0.5, "source_c": 1.0, "source_d": 0.5},
        shuffle=True,
        shuffle_seed_offset=1994,
        coherent_source_groups_per_worker=True,
        coherent_source_group_size=3,
    )
    distributor.set_urls(urls)

    epoch_urls = distributor._expand_epoch_urls(
        0,
        total_workers=8,
        world_size=4,
        num_workers=2,
    )
    expected_paths = sorted(url.path for url in distributor._build_weighted_url_repetition())
    assert sorted(url.path for url in epoch_urls) == expected_paths
    rank_worker_urls = {
        (rank, worker_id): distributor._shard_epoch_urls(
            epoch_urls,
            rank=rank,
            world_size=4,
            worker_id=worker_id,
            num_workers=2,
        )
        for rank in range(4)
        for worker_id in range(2)
    }
    coherent_prefix_length = min(10, *(len(urls) for urls in rank_worker_urls.values()))
    assert all(
        len({rank_worker_urls[(rank, worker_id)][index].meta.source for rank in range(3)}) == 1
        for worker_id in range(2)
        for index in range(coherent_prefix_length)
    )
    assert any(
        len({rank_worker_urls[(rank, worker_id)][index].meta.source for rank in range(4)}) > 1
        for worker_id in range(2)
        for index in range(coherent_prefix_length)
    )


def test_no_replace_shardlist_basic_mixes_coherent_and_random_worker_blocks() -> None:
    """Mixed layout should alternate coherent and random blocks without changing exposure."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    sources = {
        source_name: DatasetInfo(
            object_store_config=ObjectStoreConfig(enabled=False),
            wdinfo=[],
            source=source_name,
        )
        for source_name in ("source_a", "source_b", "source_c", "source_d")
    }
    urls = [
        TarSample(
            path=f"{source_name}-{index}.tar",
            root="root",
            keys=[],
            meta=sources[source_name],
            dset_id=source_name,
            num_samples=10,
        )
        for source_name in sources
        for index in range(64)
    ]
    distributor = distributors.NoReplaceShardlistBasic(
        data_weight_dict={"source_a": 1.0, "source_b": 0.5, "source_c": 1.5, "source_d": 2.0},
        shuffle=True,
        shuffle_seed_offset=1994,
        coherent_source_groups_per_worker=True,
        coherent_source_group_size=2,
        coherent_source_random_block_interval=2,
    )
    distributor.set_urls(urls)

    epoch_urls = distributor._expand_epoch_urls(
        0,
        total_workers=8,
        world_size=4,
        num_workers=2,
    )
    expected_paths = sorted(url.path for url in distributor._build_weighted_url_repetition())
    assert sorted(url.path for url in epoch_urls) == expected_paths
    assert epoch_urls == distributor._expand_epoch_urls(
        0,
        total_workers=8,
        world_size=4,
        num_workers=2,
    )
    rank_worker_urls = {
        (rank, worker_id): distributor._shard_epoch_urls(
            epoch_urls,
            rank=rank,
            world_size=4,
            worker_id=worker_id,
            num_workers=2,
        )
        for rank in range(4)
        for worker_id in range(2)
    }
    assert all(
        len({rank_worker_urls[(rank, worker_id)][0].meta.source for rank in rank_group}) == 1
        for worker_id in range(2)
        for rank_group in ((0, 1), (2, 3))
    )
    assert any(
        len({rank_worker_urls[(rank, worker_id)][1].meta.source for rank in rank_group}) > 1
        for worker_id in range(2)
        for rank_group in ((0, 1), (2, 3))
    )


def test_no_replace_shardlist_basic_alternates_coherent_rank_group_sizes() -> None:
    """Alternate blocks should use their own coherent rank-group size and preserve exposure."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    sources = {
        source_name: DatasetInfo(
            object_store_config=ObjectStoreConfig(enabled=False),
            wdinfo=[],
            source=source_name,
        )
        for source_name in ("source_a", "source_b", "source_c", "source_d")
    }
    urls = [
        TarSample(
            path=f"{source_name}-{index}.tar",
            root="root",
            keys=[],
            meta=sources[source_name],
            dset_id=source_name,
            num_samples=10,
        )
        for source_name in sources
        for index in range(64)
    ]
    distributor = distributors.NoReplaceShardlistBasic(
        data_weight_dict={"source_a": 1.0, "source_b": 0.5, "source_c": 1.5, "source_d": 2.0},
        shuffle=True,
        shuffle_seed_offset=1994,
        coherent_source_groups_per_worker=True,
        coherent_source_group_size=4,
        coherent_source_random_block_interval=2,
        coherent_source_alternate_group_size=2,
    )
    distributor.set_urls(urls)

    epoch_urls = distributor._expand_epoch_urls(
        0,
        total_workers=8,
        world_size=4,
        num_workers=2,
    )
    expected_paths = sorted(url.path for url in distributor._build_weighted_url_repetition())
    assert sorted(url.path for url in epoch_urls) == expected_paths
    assert epoch_urls == distributor._expand_epoch_urls(
        0,
        total_workers=8,
        world_size=4,
        num_workers=2,
    )
    rank_worker_urls = {
        (rank, worker_id): distributor._shard_epoch_urls(
            epoch_urls,
            rank=rank,
            world_size=4,
            worker_id=worker_id,
            num_workers=2,
        )
        for rank in range(4)
        for worker_id in range(2)
    }
    assert all(
        len({rank_worker_urls[(rank, worker_id)][0].meta.source for rank in range(4)}) == 1 for worker_id in range(2)
    )
    assert all(
        len({rank_worker_urls[(rank, worker_id)][1].meta.source for rank in rank_group}) == 1
        for worker_id in range(2)
        for rank_group in ((0, 1), (2, 3))
    )
    assert any(
        len({rank_worker_urls[(rank, worker_id)][1].meta.source for rank in range(4)}) > 1 for worker_id in range(2)
    )


def test_no_replace_shardlist_basic_rejects_multiple_coherent_source_scopes() -> None:
    """Only one source-coherence layout may control an epoch."""
    from cosmos_framework.data.tokenizer.visual import distributors

    with pytest.raises(ValueError, match="mutually exclusive"):
        distributors.NoReplaceShardlistBasic(
            coherent_source_groups=True,
            coherent_source_groups_per_worker=True,
        )


def test_no_replace_shardlist_basic_source_coverage_promotes_shortest_worker_prefix() -> None:
    """Coverage-first ordering should preserve exposure while reaching every source promptly."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    source_names = tuple(f"source_{source_index}" for source_index in range(10))
    sources = {
        source_name: DatasetInfo(
            object_store_config=ObjectStoreConfig(enabled=False),
            wdinfo=[],
            source=source_name,
        )
        for source_name in source_names
    }
    urls = [
        TarSample(
            path=f"{source_name}-{suffix}.tar",
            root="root",
            keys=[],
            meta=sources[source_name],
            dset_id=source_name,
            num_samples=sample_count,
        )
        for source_name in source_names
        for suffix, sample_count in (("small", 1), ("large", 100))
    ]
    distributor = distributors.NoReplaceShardlistBasic(
        shuffle=True,
        shuffle_seed_offset=1994,
        coherent_source_groups_per_worker=True,
        coherent_source_group_size=2,
        coherent_source_random_block_interval=2,
        source_coverage_first=True,
        source_coverage_expected_sources=source_names,
    )
    distributor.set_urls(urls)

    epoch_urls = distributor._expand_epoch_urls(
        0,
        total_workers=4,
        world_size=2,
        num_workers=2,
    )
    repeated_epoch_urls = distributor._expand_epoch_urls(
        0,
        total_workers=4,
        world_size=2,
        num_workers=2,
    )

    assert epoch_urls == repeated_epoch_urls
    assert sorted(url.path for url in epoch_urls) == sorted(url.path for url in urls)
    coverage_prefix = epoch_urls[:12]
    assert {url.meta.source for url in coverage_prefix} == set(source_names)
    assert {url.path for url in coverage_prefix if url.path.endswith("-small.tar")} == {
        f"{source_name}-small.tar" for source_name in source_names
    }
    worker_prefixes = [coverage_prefix[worker_index::4] for worker_index in range(4)]
    assert all(len(worker_prefix) == 3 for worker_prefix in worker_prefixes)


def test_no_replace_shardlist_basic_source_coverage_fails_closed_on_manifest_drift() -> None:
    """Coverage-first ordering should reject invalid or drifted frozen source manifests."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    with pytest.raises(ValueError, match="requires a non-empty"):
        distributors.NoReplaceShardlistBasic(source_coverage_first=True)
    with pytest.raises(ValueError, match="requires source_coverage_first"):
        distributors.NoReplaceShardlistBasic(source_coverage_expected_sources=("source_a",))
    with pytest.raises(ValueError, match="must not contain duplicates"):
        distributors.NoReplaceShardlistBasic(
            source_coverage_first=True,
            source_coverage_expected_sources=("source_a", "source_a"),
        )

    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source_a",
    )
    url = TarSample(path="a.tar", root="root", keys=[], meta=source, dset_id="source_a", num_samples=1)
    missing_distributor = distributors.NoReplaceShardlistBasic(
        source_coverage_first=True,
        source_coverage_expected_sources=("source_a", "source_b"),
    )
    with pytest.raises(ValueError, match=r"missing=\['source_b'\]"):
        missing_distributor.set_urls([url])

    inactive_distributor = distributors.NoReplaceShardlistBasic(
        data_weight_dict={"source_a": 0.0},
        source_coverage_first=True,
        source_coverage_expected_sources=("source_a",),
    )
    with pytest.raises(ValueError, match=r"inactive=\['source_a'\]"):
        inactive_distributor.set_urls([url])

    baseline_distributor = distributors.NoReplaceShardlistBasic(shuffle=False)
    baseline_distributor.set_urls([url])
    covered_distributor = distributors.NoReplaceShardlistBasic(
        shuffle=False,
        source_coverage_first=True,
        source_coverage_expected_sources=("source_a",),
    )
    covered_distributor.set_urls([url])
    assert baseline_distributor._topology_fingerprint(
        world_size=1, num_workers=1
    ) != covered_distributor._topology_fingerprint(world_size=1, num_workers=1)


def _next_resumed_no_replace_sample(distributor: Any) -> dict[str, Any]:
    """Expand synthetic TAR rows and return the first post-resume sample."""
    from cosmos_framework.data.tokenizer.visual.webdataset_runtime import (
        annotate_no_replace_sample_state,
    )

    def raw_samples() -> Iterator[dict[str, Any]]:
        for item in distributor:
            url = item["url"]
            for sample_index in range(int(url.num_samples)):
                yield {
                    "__key__": f"{url.path}:{sample_index}",
                    "__url__": url,
                }

    return next(annotate_no_replace_sample_state(raw_samples()))


def test_no_replace_recovery_quarantine_skips_across_shuffle_windows(monkeypatch: MonkeyPatch) -> None:
    """A native-worker quarantine must advance beyond one bounded-shuffle window exactly."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual.distributors import (
        NO_REPLACE_RECOVERY_SKIP_ENV,
        NoReplaceSampleInfo,
    )
    from cosmos_framework.data.tokenizer.visual.webdataset_runtime import (
        resumable_no_replace_sample_shuffle,
    )

    stream_name = "native_worker_recovery"
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="synthetic",
    )

    def build_samples() -> list[dict[str, Any]]:
        sample_meta = NoReplaceSampleInfo(
            dataset_name="synthetic",
            sample_rank=0,
            sample_worker_id=0,
            sample_epoch=0,
            sample_index=1,
            sample_stream_name=stream_name,
            sample_resume_anchor_epoch=0,
            sample_resume_anchor_index=0,
            sample_resume_anchor_sample_offset=0,
            sample_resume_offset=3,
            sample_topology_fingerprint="topology",
        )
        url = TarSample(
            path="shard.tar",
            root="root",
            keys=[],
            meta=source,
            dset_id="synthetic",
            num_samples=12,
            sample_meta=sample_meta,
        )
        return [{"__key__": f"sample_{index}", "__url__": url} for index in range(12)]

    monkeypatch.delenv(NO_REPLACE_RECOVERY_SKIP_ENV, raising=False)
    baseline = list(resumable_no_replace_sample_shuffle(build_samples(), buffer_size=4, seed=17))
    monkeypatch.setenv(NO_REPLACE_RECOVERY_SKIP_ENV, json.dumps({stream_name: {"0": 6}}))
    recovered = list(resumable_no_replace_sample_shuffle(build_samples(), buffer_size=4, seed=17))

    assert [sample["__key__"] for sample in recovered] == [sample["__key__"] for sample in baseline[6:]]


def test_no_replace_shardlist_basic_honors_wds_start_index(monkeypatch: MonkeyPatch) -> None:
    """NoReplaceShardlistBasic should resume rebuilt child iterators from WDS_START_INDEX."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 0, 1))
    monkeypatch.setenv("WDS_START_INDEX", "25")
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    urls = [
        TarSample(path=f"{idx}.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=10)
        for idx in range(4)
    ]
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False)
    distributor.set_urls(urls)
    distributor.set_chunk_size(10)

    sample = _next_resumed_no_replace_sample(distributor)

    assert sample["__url__"].path == "2.tar"
    assert sample["__key__"] == "2.tar:5"
    assert sample["__url__"].sample_meta.sample_index == 26
    assert sample["__url__"].sample_meta.sample_resume_legacy_stream_offset is True


def test_no_replace_shardlist_basic_rejects_wds_offset_for_legacy_average_counts(
    monkeypatch: MonkeyPatch,
) -> None:
    """Legacy global offsets cannot be mapped through filtered shards with unknown row positions."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors
    from cosmos_framework.data.tokenizer.visual.wdinfo_integrity import (
        WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT,
    )

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 0, 1))
    monkeypatch.setenv("WDS_START_INDEX", "1")
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=["legacy.json"],
        opts={WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT: {"legacy.json": "0" * 64}},
        source="source",
    )
    urls = [TarSample(path="0.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=2)]
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False)
    distributor.set_urls(urls)
    distributor.set_chunk_size(2)

    with pytest.raises(RuntimeError, match="WDS_START_INDEX cannot map"):
        next(iter(distributor))


def test_no_replace_shardlist_basic_exact_state_supports_legacy_average_counts(
    monkeypatch: MonkeyPatch,
) -> None:
    """Anchor-based state replays actual emitted rows without relying on estimated shard counts."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors
    from cosmos_framework.data.tokenizer.visual.wdinfo_integrity import (
        WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT,
    )

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 0, 1))
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=["legacy.json"],
        opts={WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT: {"legacy.json": "0" * 64}},
        source="source",
    )
    urls = [TarSample(path="0.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=3)]
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False, state_namespace="vqa")
    distributor.set_urls(urls)
    topology_fingerprint = distributor._topology_fingerprint(world_size=1, num_workers=1)
    monkeypatch.setenv(
        "NSL_STATE_JSON",
        json.dumps(
            {
                "vqa": {
                    "0": {
                        "epoch": 0,
                        "anchor_epoch": 0,
                        "anchor_index": 0,
                        "anchor_sample_offset": 0,
                        "sample_offset": 1,
                        "topology_fingerprint": topology_fingerprint,
                    }
                }
            }
        ),
    )

    sample = _next_resumed_no_replace_sample(distributor)

    assert sample["__key__"] == "0.tar:1"
    assert sample["__url__"].sample_meta.sample_index == 2


def test_no_replace_shardlist_basic_rotates_physical_worker_to_saved_logical_phase(
    monkeypatch: MonkeyPatch,
) -> None:
    """VQA resume must retain worker scheduling phase as well as each worker cursor."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    physical_worker_id = [1]
    monkeypatch.setattr(
        distributors,
        "pytorch_worker_info",
        lambda: (0, 1, physical_worker_id[0], 2),
    )
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    urls = [
        TarSample(path=f"{idx}.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=3)
        for idx in range(4)
    ]

    logical_worker_one = distributors.NoReplaceShardlistBasic(shuffle=False, state_namespace="vqa")
    logical_worker_one.set_urls(urls)
    logical_worker_one.set_chunk_size(3)
    logical_worker_one_sample = next(iter(logical_worker_one))["url"]

    physical_worker_id[0] = 0
    monkeypatch.setenv(
        "NSL_STATE_JSON",
        json.dumps(
            {
                "vqa": {
                    "__next_worker_id__": 1,
                    "1": {
                        "epoch": 0,
                        "anchor_epoch": 0,
                        "anchor_index": 0,
                        "anchor_sample_offset": 0,
                        "sample_offset": 0,
                        "topology_fingerprint": "",
                    },
                }
            }
        ),
    )
    rotated_worker = distributors.NoReplaceShardlistBasic(shuffle=False, state_namespace="vqa")
    rotated_worker.set_urls(urls)
    rotated_worker.set_chunk_size(3)
    rotated_worker_sample = next(iter(rotated_worker))["url"]

    assert rotated_worker_sample.path == logical_worker_one_sample.path
    assert rotated_worker_sample.sample_meta.sample_worker_id == 1


def test_no_replace_shardlist_basic_resumes_exact_post_shuffle_sample(monkeypatch: MonkeyPatch) -> None:
    """V2 callback state should replay its anchor and skip exactly the trained sample stream."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 0, 1))
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    urls = [
        TarSample(path=f"{idx}.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=3)
        for idx in range(2)
    ]
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False, state_namespace="vqa")
    distributor.set_urls(urls)
    topology_fingerprint = distributor._topology_fingerprint(world_size=1, num_workers=1)
    monkeypatch.setenv(
        "NSL_STATE_JSON",
        json.dumps(
            {
                "vqa": {
                    "0": {
                        "epoch": 0,
                        "anchor_epoch": 0,
                        "anchor_index": 0,
                        "sample_offset": 2,
                        "topology_fingerprint": topology_fingerprint,
                    }
                }
            }
        ),
    )

    sample = _next_resumed_no_replace_sample(distributor)

    assert sample["__key__"] == "0.tar:2"
    assert sample["__url__"].sample_meta.sample_index == 3
    assert sample["__url__"].sample_meta.sample_resume_anchor_epoch == 0
    assert sample["__url__"].sample_meta.sample_topology_fingerprint == topology_fingerprint


def test_no_replace_shardlist_basic_resume_matches_deterministic_shuffle_stream(monkeypatch: MonkeyPatch) -> None:
    """Rebuilding distributor and detshuffle should reproduce the exact next emitted samples."""
    from webdataset import filters  # noqa: I001

    from cosmos_framework.configs.core.config import ObjectStoreConfig
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors
    from cosmos_framework.data.tokenizer.visual.webdataset_runtime import (
        annotate_no_replace_sample_state,
    )

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 0, 1))
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    urls = [
        TarSample(path=f"{idx}.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=3)
        for idx in range(3)
    ]

    def build_shuffled_stream(distributor: Any) -> Iterator[dict[str, Any]]:
        def raw_samples() -> Iterator[dict[str, Any]]:
            for item in distributor:
                url = item["url"]
                for sample_index in range(int(url.num_samples)):
                    yield {
                        "__key__": f"{url.sample_meta.sample_epoch}:{url.path}:{sample_index}",
                        "__url__": url,
                    }

        shuffled = filters.detshuffle(bufsize=4, initial=4, seed=17).run(raw_samples())
        return annotate_no_replace_sample_state(shuffled)

    continuous_distributor = distributors.NoReplaceShardlistBasic(shuffle=True, shuffle_seed_offset=23)
    continuous_distributor.set_urls(urls)
    continuous_samples = list(islice(build_shuffled_stream(continuous_distributor), 10))
    topology_fingerprint = continuous_distributor._topology_fingerprint(world_size=1, num_workers=1)

    monkeypatch.setenv(
        "NSL_STATE_JSON",
        json.dumps(
            {
                "default": {
                    "0": {
                        "epoch": 0,
                        "anchor_epoch": 0,
                        "anchor_index": 0,
                        "sample_offset": 5,
                        "topology_fingerprint": topology_fingerprint,
                    }
                }
            }
        ),
    )
    resumed_distributor = distributors.NoReplaceShardlistBasic(shuffle=True, shuffle_seed_offset=23)
    resumed_distributor.set_urls(urls)
    resumed_samples = list(islice(build_shuffled_stream(resumed_distributor), 5))

    assert [sample["__key__"] for sample in resumed_samples] == [sample["__key__"] for sample in continuous_samples[5:]]
    assert [sample["__url__"].sample_meta.sample_index for sample in resumed_samples] == [6, 7, 8, 9, 10]


def test_no_replace_shardlist_basic_rejects_resume_topology_drift(monkeypatch: MonkeyPatch) -> None:
    """A changed manifest or rank/worker topology must not silently remap a saved cursor."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 0, 1))
    monkeypatch.setenv(
        "NSL_STATE_JSON",
        json.dumps(
            {
                "vqa": {
                    "0": {
                        "epoch": 0,
                        "anchor_epoch": 0,
                        "anchor_index": 0,
                        "sample_offset": 2,
                        "topology_fingerprint": "0" * 64,
                    }
                }
            }
        ),
    )
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False, state_namespace="vqa")
    distributor.set_urls([TarSample(path="0.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=3)])

    with pytest.raises(RuntimeError, match="topology changed"):
        next(iter(distributor))


@pytest.mark.parametrize(
    ("worker_state", "error_match"),
    [
        ({"epoch": True, "index": 0}, "nonnegative integer epoch"),
        ({"epoch": 0, "index": "1"}, "nonnegative integer index"),
        (
            {"epoch": 0, "sample_offset": 1, "topology_fingerprint": ""},
            "missing its topology fingerprint",
        ),
        (
            {"epoch": 0, "sample_offset": 1, "topology_fingerprint": "not-a-digest"},
            "Invalid topology fingerprint",
        ),
        (
            {"epoch": 0, "index": 1, "sample_offset": 1, "topology_fingerprint": "0" * 64},
            "Ambiguous exact and coarse",
        ),
    ],
)
def test_no_replace_shardlist_basic_rejects_malformed_cursor_state(
    monkeypatch: MonkeyPatch,
    worker_state: dict[str, object],
    error_match: str,
) -> None:
    """Basic no-replace streams must reject coercible or ambiguous checkpoint state."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 0, 1))
    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({"vqa": {"0": worker_state}}))
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False, state_namespace="vqa")
    distributor.set_urls([TarSample(path="0.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=3)])

    with pytest.raises(RuntimeError, match=error_match):
        next(iter(distributor))


def test_no_replace_topology_fingerprint_reuses_streamed_manifest_hash() -> None:
    """Worker topology hashes should not rebuild the resolved TAR manifest payload."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False)
    distributor.set_urls(
        [
            TarSample(path=f"{idx}.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=3)
            for idx in range(4)
        ]
    )
    manifest_fingerprint = distributor._manifest_fingerprint

    class _UrlsMustNotBeReiterated(list[TarSample]):
        def __iter__(self) -> Iterator[TarSample]:
            raise AssertionError("topology fingerprint must reuse the cached manifest hash")

    distributor.urls = _UrlsMustNotBeReiterated(distributor.urls)

    assert len(manifest_fingerprint) == 64
    assert len(distributor._topology_fingerprint(world_size=8, num_workers=4)) == 64


def test_no_replace_shardlist_basic_honors_stream_scoped_state(monkeypatch: MonkeyPatch) -> None:
    """NoReplaceShardlistBasic should prefer stream-scoped callback state over generic WDS offsets."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 0, 1))
    monkeypatch.setenv(
        "NSL_STATE_JSON",
        json.dumps(
            {
                "stream_a": {"0": {"epoch": 0, "index": 1}},
                "stream_b": {"0": {"epoch": 0, "index": 3}},
            }
        ),
    )
    monkeypatch.setenv("WDS_START_INDEX", "0")
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    urls = [
        TarSample(path=f"{idx}.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=10)
        for idx in range(5)
    ]
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False, state_namespace="stream_b")
    distributor.set_urls(urls)
    distributor.set_chunk_size(10)

    sample = next(iter(distributor))

    assert sample["url"].path == "3.tar"
    assert sample["url"].sample_meta.sample_stream_name == "stream_b"


def test_no_replace_shardlist_basic_prefers_wds_for_lazy_rebuild(monkeypatch: MonkeyPatch) -> None:
    """In-process lazy rebuilds should keep sample-granular WDS offsets."""
    try:
        from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
        from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
        from cosmos_framework.data.tokenizer.visual import distributors
    except ModuleNotFoundError as exc:
        pytest.skip(f"Optional WebDataset dependency unavailable: {exc}")

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 0, 1))
    monkeypatch.setenv(
        "NSL_STATE_JSON",
        json.dumps({"default": {"0": {"epoch": 0, "index": 3}}}),
    )
    monkeypatch.setenv("WDS_START_INDEX", "25")
    monkeypatch.setenv(distributors.NO_REPLACE_PREFER_WDS_START_INDEX_ENV, "1")
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    urls = [
        TarSample(path=f"{idx}.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=10)
        for idx in range(5)
    ]
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False)
    distributor.set_urls(urls)
    distributor.set_chunk_size(10)

    sample = _next_resumed_no_replace_sample(distributor)

    assert sample["__url__"].path == "2.tar"
    assert sample["__key__"] == "2.tar:5"
    assert sample["__url__"].sample_meta.sample_index == 26


def test_no_replace_shardlist_basic_wds_rebuild_is_worker_aware(monkeypatch: MonkeyPatch) -> None:
    """WDS lazy-rebuild offsets should be split across DataLoader workers."""
    try:
        from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
        from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
        from cosmos_framework.data.tokenizer.visual import distributors
    except ModuleNotFoundError as exc:
        pytest.skip(f"Optional WebDataset dependency unavailable: {exc}")

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 1, 2))
    monkeypatch.delenv("NSL_STATE_JSON", raising=False)
    monkeypatch.delenv("WDS_EPOCH_NUM", raising=False)
    monkeypatch.setenv("WDS_START_INDEX", "25")
    monkeypatch.setenv(distributors.NO_REPLACE_PREFER_WDS_START_INDEX_ENV, "1")
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    urls = [
        TarSample(path=f"{idx}.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=10)
        for idx in range(6)
    ]
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False)
    distributor.set_urls(urls)
    distributor.set_chunk_size(10)

    sample = _next_resumed_no_replace_sample(distributor)

    assert sample["__url__"].path == "3.tar"
    assert sample["__key__"] == "3.tar:2"
    assert sample["__url__"].sample_meta.sample_index == 13


def test_no_replace_shardlist_basic_wds_rebuild_rejects_empty_worker_shard(monkeypatch: MonkeyPatch) -> None:
    """WDS lazy rebuild should fail fast when the current worker receives no TARs."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (1, 2, 0, 1))
    monkeypatch.delenv("NSL_STATE_JSON", raising=False)
    monkeypatch.delenv("WDS_EPOCH_NUM", raising=False)
    monkeypatch.setenv("WDS_START_INDEX", "0")
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False)
    distributor.set_urls([TarSample(path="0.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=10)])
    distributor.set_chunk_size(10)

    with pytest.raises(ValueError, match=r"assigned no URLs to rank=1, worker=0"):
        next(iter(distributor))


def test_no_replace_shardlist_basic_wds_rebuild_preserves_epoch_remainder(monkeypatch: MonkeyPatch) -> None:
    """WDS lazy-rebuild offsets should carry overflow into worker-local epochs."""
    try:
        from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
        from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
        from cosmos_framework.data.tokenizer.visual import distributors
    except ModuleNotFoundError as exc:
        pytest.skip(f"Optional WebDataset dependency unavailable: {exc}")

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 1, 2))
    monkeypatch.delenv("NSL_STATE_JSON", raising=False)
    monkeypatch.delenv("WDS_EPOCH_NUM", raising=False)
    monkeypatch.setenv("WDS_START_INDEX", "85")
    monkeypatch.setenv(distributors.NO_REPLACE_PREFER_WDS_START_INDEX_ENV, "1")
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    urls = [
        TarSample(path=f"{idx}.tar", root="root", keys=[], meta=source, dset_id="source", num_samples=10)
        for idx in range(4)
    ]
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False)
    distributor.set_urls(urls)
    distributor.set_chunk_size(10)

    sample = _next_resumed_no_replace_sample(distributor)

    assert sample["__url__"].path == "1.tar"
    assert sample["__url__"].sample_meta.sample_epoch == 2
    assert sample["__key__"] == "1.tar:2"
    assert sample["__url__"].sample_meta.sample_index == 3


def test_no_replace_shardlist_basic_wds_rebuild_handles_variable_epoch_mass(monkeypatch: MonkeyPatch) -> None:
    """Absolute WDS offsets should subtract each worker epoch's actual sample mass."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample
    from cosmos_framework.data.tokenizer.visual import distributors

    monkeypatch.setenv("WDS_START_INDEX", "11")
    monkeypatch.delenv("WDS_EPOCH_NUM", raising=False)
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[],
        source="source",
    )
    epoch_sample_counts = {
        0: [2, 3],
        1: [4, 4],
        2: [1, 2],
    }

    def fake_expand_epoch_urls(
        self: object,
        epoch: int,
        total_workers: int = 1,
        world_size: int | None = None,
        num_workers: int | None = None,
    ) -> list[TarSample]:
        del self, total_workers, world_size, num_workers
        return [
            TarSample(
                path=f"epoch_{epoch}_{index}.tar",
                root="root",
                keys=[],
                meta=source,
                dset_id="source",
                num_samples=sample_count,
            )
            for index, sample_count in enumerate(epoch_sample_counts[epoch])
        ]

    monkeypatch.setattr(distributors.NoReplaceShardlistBasic, "_expand_epoch_urls", fake_expand_epoch_urls)
    distributor = distributors.NoReplaceShardlistBasic(shuffle=False)

    distributor._load_wds_start_state(rank=0, world_size=1, worker_id=0, num_workers=1)

    assert distributor.epoch == 1
    assert distributor._resume_anchor_epoch == 1
    assert distributor._resume_sample_offset == 6


# ============================================================================
# Test: PatternDataloader
# ============================================================================


class _PatternValidationDataLoader:
    """Minimal child loader for multitask-constructor validation tests."""

    batch_size: int
    dataset: list[dict[str, str]]

    def __init__(self, batch_size: int = 1) -> None:
        self.batch_size = batch_size
        self.dataset = [{"data": "sample"}]

    def __iter__(self) -> Iterator[dict[str, str]]:
        return iter(self.dataset)


class _FirstWorkerPoolHangsDataset(torch.utils.data.IterableDataset):
    """Hang the first worker-pool incarnation and let later pools produce."""

    marker_path: str
    first_pool_delay_seconds: float

    def __init__(self, marker_path: str, first_pool_delay_seconds: float) -> None:
        super().__init__()
        self.marker_path = marker_path
        self.first_pool_delay_seconds = first_pool_delay_seconds

    def __iter__(self) -> Iterator[dict[str, str]]:
        try:
            marker_fd = os.open(self.marker_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            pass
        else:
            os.close(marker_fd)
            time.sleep(self.first_pool_delay_seconds)

        sample_index = 0
        while True:
            yield {"data": f"sample_{sample_index}"}
            sample_index += 1


class _FirstWorkerPoolSegfaultsExactDataset(torch.utils.data.IterableDataset):
    """Segfault after one exact-cursor batch, then honor parent recovery skips."""

    marker_path: str
    state_namespace: str
    topology_fingerprint: str

    def __init__(self, marker_path: str, state_namespace: str, topology_fingerprint: str) -> None:
        super().__init__()
        from cosmos_framework.data.tokenizer.visual.distributors import NO_REPLACE_STATE_NAMESPACE_ATTR

        self.marker_path = marker_path
        self.state_namespace = state_namespace
        self.topology_fingerprint = topology_fingerprint
        self.config = SimpleNamespace(
            distributor=SimpleNamespace(state_namespace=state_namespace),
            no_replace_resumable_shuffle=True,
        )
        setattr(self, NO_REPLACE_STATE_NAMESPACE_ATTR, state_namespace)

    def __iter__(self) -> Iterator[dict[str, object]]:
        from cosmos_framework.data.tokenizer.visual.distributors import NO_REPLACE_RECOVERY_SKIP_ENV

        worker_info = torch.utils.data.get_worker_info()
        assert worker_info is not None
        state_payload = json.loads(os.environ.get("NSL_STATE_JSON", "{}"))
        worker_state = state_payload.get(self.state_namespace, {}).get(str(worker_info.id), {})
        sample_index = int(worker_state.get("sample_offset", 0))
        recovery_payload = json.loads(os.environ.get(NO_REPLACE_RECOVERY_SKIP_ENV, "{}"))
        sample_index += int(recovery_payload.get(self.state_namespace, {}).get(str(worker_info.id), 0))

        first_pool = False
        try:
            marker_fd = os.open(self.marker_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            pass
        else:
            os.close(marker_fd)
            first_pool = True

        while True:
            sample_index += 1
            yield {
                "sample_epoch": 0,
                "sample_index": sample_index,
                "sample_rank": 0,
                "sample_resume_anchor_epoch": 0,
                "sample_resume_anchor_index": 0,
                "sample_resume_anchor_sample_offset": 0,
                "sample_stream_name": self.state_namespace,
                "sample_topology_fingerprint": self.topology_fingerprint,
                "sample_worker_id": worker_info.id,
            }
            if first_pool:
                ctypes.string_at(0)


class _WorkerInitFails:
    """Record the inherited signal mask and exit during worker startup."""

    marker_path: str

    def __init__(self, marker_path: str) -> None:
        self.marker_path = marker_path

    def __call__(self, _worker_id: int) -> None:
        inherited_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
        Path(self.marker_path).write_text(
            f"sigchld_blocked={int(signal.SIGCHLD in inherited_mask)}",
            encoding="utf-8",
        )
        os._exit(1)


class _ExactPerWorkerCursorDataset(torch.utils.data.IterableDataset):
    """Small exact-resume stream that mirrors logical worker rotation."""

    state_namespace: str
    topology_fingerprint: str

    def __init__(self, state_namespace: str, topology_fingerprint: str) -> None:
        super().__init__()
        self.state_namespace = state_namespace
        self.topology_fingerprint = topology_fingerprint
        self.config = SimpleNamespace(distributor=SimpleNamespace(state_namespace=state_namespace))

    def __iter__(self) -> Iterator[dict[str, object]]:
        worker_info = torch.utils.data.get_worker_info()
        assert worker_info is not None
        payload = json.loads(os.environ["NSL_STATE_JSON"])
        stream_state = payload[self.state_namespace]
        next_worker_id = int(stream_state.get("__next_worker_id__", 0))
        logical_worker_id = (worker_info.id + next_worker_id) % worker_info.num_workers
        worker_state = stream_state[str(logical_worker_id)]
        sample_index = int(worker_state["sample_offset"])
        while True:
            sample_index += 1
            yield {
                "physical_worker_id": worker_info.id,
                "sample_epoch": 0,
                "sample_index": sample_index,
                "sample_rank": 0,
                "sample_resume_anchor_epoch": 0,
                "sample_resume_anchor_index": logical_worker_id,
                "sample_resume_anchor_sample_offset": 0,
                "sample_stream_name": self.state_namespace,
                "sample_topology_fingerprint": self.topology_fingerprint,
                "sample_worker_id": logical_worker_id,
            }


class _HangFirstBoundedShuffleWorkerPool:
    """Hang logical worker one once after the real WebDataset pipeline emits a sample."""

    worker_zero_batch_ready_path: str
    marker_path: str
    first_pool_delay_seconds: float
    emitted_samples: int

    def __init__(
        self,
        worker_zero_batch_ready_path: str,
        marker_path: str,
        first_pool_delay_seconds: float,
    ) -> None:
        self.worker_zero_batch_ready_path = worker_zero_batch_ready_path
        self.marker_path = marker_path
        self.first_pool_delay_seconds = first_pool_delay_seconds
        self.emitted_samples = 0

    def __call__(self, data: Iterator[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        for sample in data:
            worker_id = int(sample["sample_worker_id"])
            if worker_id == 0:
                self.emitted_samples += 1
                if self.emitted_samples == 4:
                    try:
                        ready_fd = os.open(
                            self.worker_zero_batch_ready_path,
                            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                        )
                    except FileExistsError:
                        pass
                    else:
                        os.close(ready_fd)
            elif worker_id == 1:
                while not os.path.exists(self.worker_zero_batch_ready_path):
                    time.sleep(0.01)
                try:
                    marker_fd = os.open(self.marker_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:
                    pass
                else:
                    os.close(marker_fd)
                    time.sleep(self.first_pool_delay_seconds)
            yield sample


def _collate_exact_resume_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate raw rows while retaining the production exact-resume sample count."""
    batch = torch.utils.data.default_collate(samples)  # metadata tensors: [N]
    batch["collate_raw_samples"] = torch.tensor(len(samples), dtype=torch.long)  # []
    return batch


def _write_local_text_tar(path: Path, *, sample_count: int) -> None:
    """Write one small local WebDataset shard with stable sample identities."""
    with tarfile.open(path, mode="w") as archive:
        for sample_index in range(sample_count):
            payload = f"{path.stem}:{sample_index}".encode("utf-8")
            member = tarfile.TarInfo(name=f"{sample_index:06d}.txt")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


@pytest.mark.parametrize(
    ("dataloaders", "pattern", "error_match"),
    [
        ({}, [], "at least one child"),
        ({"task": _PatternValidationDataLoader()}, [], "non-empty pattern"),
        ({"task": _PatternValidationDataLoader()}, {"task": -1}, "non-negative integer"),
        ({"task": _PatternValidationDataLoader()}, ["unknown"], "unknown task"),
        ({"task": _PatternValidationDataLoader()}, [{"task": 0.0}], "positive total"),
    ],
)
def test_pattern_dataloader_rejects_invalid_configuration(
    dataloaders: dict[str, Any],
    pattern: dict[str, int] | list[Any],
    error_match: str,
) -> None:
    """Invalid task patterns should fail before any child iterator is created."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    with pytest.raises((TypeError, ValueError), match=error_match):
        PatternDataloader(dataloaders=dataloaders, pattern=pattern)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("child_worker_failure_retries", True),
        ("child_worker_failure_retries", -1),
        ("child_worker_failure_quarantine_outputs", True),
        ("child_worker_failure_quarantine_outputs", -1),
    ],
)
def test_pattern_dataloader_rejects_invalid_native_worker_recovery_bounds(field_name: str, value: Any) -> None:
    """Native worker recovery limits must be explicit non-negative integers."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    kwargs = {field_name: value}
    with pytest.raises(ValueError, match=field_name):
        PatternDataloader(
            dataloaders={"task": _PatternValidationDataLoader()},
            pattern=["task"],
            **kwargs,
        )


@pytest.mark.parametrize(
    ("ratios", "error_match"),
    [
        ({}, "must match dataloader keys"),
        ({"task": -1.0}, "finite and non-negative"),
        ({"task": 0.0}, "positive total"),
        ({"unknown": 1.0}, "must match dataloader keys"),
    ],
)
def test_ratio_dataloader_rejects_invalid_configuration(ratios: dict[str, float], error_match: str) -> None:
    """Invalid task ratios should fail before random sampling starts."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import RatioDataloader

    with pytest.raises(ValueError, match=error_match):
        RatioDataloader(dataloaders={"task": _PatternValidationDataLoader()}, ratios=ratios)


def test_multitask_dataloaders_require_positive_integer_batch_sizes() -> None:
    """Resume accounting requires explicit positive child batch sizes."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    with pytest.raises(ValueError, match="positive integer batch_size"):
        PatternDataloader(
            dataloaders={"task": _PatternValidationDataLoader(batch_size=0)},
            pattern=["task"],
        )


def test_pattern_dataloader_basic():
    """Test PatternDataloader pattern-based mixing."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    # Create mock dataloaders
    class MockDataLoader:
        def __init__(self, name, batch_size=8):
            self.name = name
            self.batch_size = batch_size
            self.dataset = [{"data": f"{name}_{i}"} for i in range(100)]

        def __iter__(self):
            return iter(self.dataset)

    dataloaders = {
        "image_text_p16": MockDataLoader("image_text"),
        "image_rec_p16": MockDataLoader("image_rec"),
    }

    # Standard config pattern
    pattern = {"image_text_p16": 1, "image_rec_p16": 1}

    loader = PatternDataloader(dataloaders=dataloaders, pattern=pattern, seed=42)

    # Get some batches and track task types
    task_counts = {"image_text_p16": 0, "image_rec_p16": 0}
    for i, batch in enumerate(loader):
        if i >= 10:
            break
        task_counts[batch["task_type"]] += 1

    # With 1:1 ratio, should be roughly equal
    assert task_counts["image_text_p16"] > 0, "image_text_p16 should have samples"
    assert task_counts["image_rec_p16"] > 0, "image_rec_p16 should have samples"

    print(f"Task distribution: {task_counts}")
    print("test_pattern_dataloader_basic PASSED!")


def test_pattern_dataloader_ratio():
    """Test PatternDataloader with different ratios."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class MockDataLoader:
        def __init__(self, name, batch_size=8):
            self.name = name
            self.batch_size = batch_size
            self.dataset = [{"data": f"{name}_{i}"} for i in range(1000)]

        def __iter__(self):
            return iter(self.dataset)

    dataloaders = {
        "task_a": MockDataLoader("a"),
        "task_b": MockDataLoader("b"),
    }

    # 3:1 ratio
    pattern = {"task_a": 3, "task_b": 1}

    loader = PatternDataloader(dataloaders=dataloaders, pattern=pattern, seed=42)

    # Get batches and count
    task_counts = {"task_a": 0, "task_b": 0}
    for i, batch in enumerate(loader):
        if i >= 100:
            break
        task_counts[batch["task_type"]] += 1

    # With 3:1 ratio, task_a should be ~75%
    ratio = task_counts["task_a"] / (task_counts["task_a"] + task_counts["task_b"])
    assert 0.65 < ratio < 0.85, f"Expected ~0.75 ratio for task_a, got {ratio}"

    print(f"Task distribution: {task_counts}, ratio: {ratio:.2f}")
    print("test_pattern_dataloader_ratio PASSED!")


def test_pattern_dataloader_preserves_explicit_order() -> None:
    """PatternDataloader should respect explicit ordered task schedules."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class MockDataLoader:
        def __init__(self, name: str) -> None:
            self.name = name
            self.batch_size = 1
            self.dataset = [{"data": f"{name}_{i}"} for i in range(8)]

        def __iter__(self):
            return iter(self.dataset)

    dataloaders = {
        "caption": MockDataLoader("caption"),
        "image_rec": MockDataLoader("image_rec"),
        "vqa": MockDataLoader("vqa"),
        "video_rec": MockDataLoader("video_rec"),
    }
    ordered_pattern = [
        "caption",
        "image_rec",
        "vqa",
        "video_rec",
        "caption",
        "video_rec",
        "vqa",
        "image_rec",
    ]

    loader = PatternDataloader(dataloaders=dataloaders, pattern=ordered_pattern, seed=0)

    observed_tasks = [next(loader)["task_type"] for _ in range(len(ordered_pattern))]

    assert observed_tasks == ordered_pattern


def test_pattern_dataloader_fails_closed_when_one_production_shape_child_is_empty() -> None:
    """One exhausted task must fail the mixed stream instead of being silently omitted forever."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class MockDataLoader:
        batch_size: int = 4
        num_workers: int = 4

        def __init__(self, samples: list[dict[str, str]]) -> None:
            self.dataset = samples

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(self.dataset)

    loader = PatternDataloader(
        dataloaders={
            "live": MockDataLoader([{"data": "sample"}]),
            "empty": MockDataLoader([]),
        },
        pattern=["live", "empty"],
        seed=0,
    )

    assert next(loader) == {"data": "sample", "task_type": "live"}
    with pytest.raises(RuntimeError, match="'empty'.*remained exhausted.*silently omit"):
        next(loader)


def test_multisource_task_dataloader_cycle_shuffle_and_metadata() -> None:
    """MultiSourceTaskDataloader should expose one task while cycling exact bucket counts."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import MultiSourceTaskDataloader

    class MockDataLoader:
        def __init__(self, name: str) -> None:
            self.name = name
            self.batch_size = 1
            self.dataset = [{"data": f"{name}_{i}"} for i in range(20)]

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(self.dataset)

    weights = {"480": 2, "256": 1, "720": 1}
    resolved_task_types = {
        "480": "video_rec_480_p16",
        "256": "video_rec_256_p16",
        "720": "video_rec_720_p16",
    }
    dataloaders = {bucket: MockDataLoader(bucket) for bucket in weights}
    loader = MultiSourceTaskDataloader(
        dataloaders=dataloaders,
        weights=weights,
        task_type="video_rec_p16",
        resolved_task_types=resolved_task_types,
        seed=13,
    )

    cycle_batches = [next(loader) for _ in range(sum(weights.values()))]
    observed_bucket_counts = {bucket: 0 for bucket in weights}
    for batch in cycle_batches:
        observed_bucket_counts[batch["bucket_kind"]] += 1
        assert batch["task_type"] == "video_rec_p16"
        assert batch["resolved_task_type"] == resolved_task_types[batch["bucket_kind"]]

    assert observed_bucket_counts == weights

    second_loader = MultiSourceTaskDataloader(
        dataloaders={bucket: MockDataLoader(bucket) for bucket in weights},
        weights=weights,
        task_type="video_rec_p16",
        resolved_task_types=resolved_task_types,
        seed=13,
    )
    first_sequence = [batch["bucket_kind"] for batch in cycle_batches]
    second_sequence = [next(second_loader)["bucket_kind"] for _ in range(sum(weights.values()))]

    assert second_sequence == first_sequence


def test_multisource_task_dataloader_can_reset_on_iter_for_validation() -> None:
    """Validation multisource wrappers should restart their fixed slice each pass."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import MultiSourceTaskDataloader

    class MockDataLoader:
        def __init__(self) -> None:
            self.batch_size = 1
            self.dataset = [{"data": f"sample_{i}"} for i in range(4)]

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(self.dataset)

    train_loader = MultiSourceTaskDataloader(
        dataloaders={"bucket": MockDataLoader()},
        weights={"bucket": 1},
        task_type="image_vqa_p16",
    )
    assert next(iter(train_loader))["data"] == "sample_0"
    assert next(iter(train_loader))["data"] == "sample_1"

    val_loader = MultiSourceTaskDataloader(
        dataloaders={"bucket": MockDataLoader()},
        weights={"bucket": 1},
        task_type="s4_vlm_image_vqa_guardrail",
        reset_on_iter=True,
    )
    assert next(iter(val_loader))["data"] == "sample_0"
    assert next(iter(val_loader))["data"] == "sample_0"


def test_multisource_task_dataloader_resume_sets_bucket_offsets(monkeypatch: MonkeyPatch) -> None:
    """MultiSourceTaskDataloader should reconstruct per-bucket child offsets on resume."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import MultiSourceTaskDataloader

    class ResumeAwareDataLoader:
        def __init__(self, name: str, batch_size: int) -> None:
            self.name = name
            self.batch_size = batch_size
            self.dataset = [{"data": f"{name}_{i}"} for i in range(100)]
            self.iter_calls: list[int] = []

        def __iter__(self) -> Iterator[dict[str, str]]:
            start_samples = int(os.environ.get("WDS_START_INDEX", "0"))
            self.iter_calls.append(start_samples)
            start_batch = start_samples // self.batch_size
            return iter([{"data": f"{self.name}_{i}"} for i in range(start_batch, start_batch + 100)])

    weights = {"480": 2, "256": 1, "720": 1}
    dataloaders = {
        "480": ResumeAwareDataLoader("480", batch_size=3),
        "256": ResumeAwareDataLoader("256", batch_size=5),
        "720": ResumeAwareDataLoader("720", batch_size=7),
    }
    loader = MultiSourceTaskDataloader(
        dataloaders=dataloaders,
        weights=weights,
        task_type="video_rec_p16",
        resolved_task_types={bucket: f"video_rec_{bucket}_p16" for bucket in weights},
        seed=5,
    )
    resume_iteration = 9

    expected_bucket_counts = loader._count_buckets_before(resume_iteration)
    next_bucket = loader._select_bucket(resume_iteration)

    monkeypatch.setenv("WDS_START_INDEX", "555")
    loader.set_start_iteration(resume_iteration)
    assert dataloaders["480"].iter_calls == []
    assert dataloaders["256"].iter_calls == []
    assert dataloaders["720"].iter_calls == []

    batch = next(loader)

    assert os.environ["WDS_START_INDEX"] == "555"
    assert batch["task_type"] == "video_rec_p16"
    assert batch["bucket_kind"] == next_bucket
    assert batch["resolved_task_type"] == f"video_rec_{next_bucket}_p16"
    assert batch["data"] == f"{next_bucket}_{expected_bucket_counts[next_bucket]}"
    for bucket, dataloader in dataloaders.items():
        expected_start = expected_bucket_counts[bucket] * dataloader.batch_size
        if bucket == next_bucket:
            assert dataloader.iter_calls == [expected_start]
        else:
            assert dataloader.iter_calls == []
            assert loader._pending_start_indices[bucket] == expected_start


def test_multisource_first_build_defers_to_nsl_then_prefers_wds_on_rebuild() -> None:
    """First child build after resume defers to NSL_STATE_JSON; only rebuilds prefer WDS.

    Regression guard: ``_build_iterator`` must not set
    ``TOKENIZER_PREFER_WDS_START_INDEX`` on the first build of a child (which, on
    a checkpoint resume, would clobber the exact per-worker ``NSL_STATE_JSON``
    state with the coarse, worker-unaware sample offset). Only true in-process
    lazy rebuilds (post-eviction) may prefer the sample-granular WDS offset.
    """
    from cosmos_framework.data.tokenizer.visual.distributors import (
        NO_REPLACE_PREFER_WDS_START_INDEX_ENV,
    )
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import MultiSourceTaskDataloader

    captured_prefer: list[str | None] = []

    class _PreferRecordingLoader:
        def __init__(self) -> None:
            self.batch_size = 2
            self.dataset = [{"data": "x"}]

        def __iter__(self) -> Iterator[dict[str, str]]:
            captured_prefer.append(os.environ.get(NO_REPLACE_PREFER_WDS_START_INDEX_ENV))
            return iter([{"data": "x"}])

    loader = MultiSourceTaskDataloader(
        dataloaders={"bucket": _PreferRecordingLoader()},
        weights={"bucket": 1},
        task_type="video_rec_p16",
    )

    # Simulate a checkpoint resume leaving a positive pending child offset.
    loader._pending_start_indices["bucket"] = 8

    # First build (post-resume): NSL must win -> prefer flag NOT set.
    first_iterator = loader._build_iterator("bucket")
    assert captured_prefer[-1] is None
    assert NO_REPLACE_PREFER_WDS_START_INDEX_ENV not in os.environ

    # Return one batch and evict its iterator to create a true live rebuild.
    loader.iterators["bucket"] = first_iterator
    loader._next_child_batch("bucket")
    loader._shutdown_task_iterator("bucket")

    # A loader without exact cursor metadata uses the coarse offset only when
    # its worker/sample mapping is exact.
    loader._build_iterator("bucket")
    assert captured_prefer[-1] == "1"
    # Env is restored after the build context exits.
    assert NO_REPLACE_PREFER_WDS_START_INDEX_ENV not in os.environ

    # A reset (new resume boundary) makes the next build a "first build" again.
    loader._reset_lazy_child_iterators({"bucket": 8})
    loader._build_iterator("bucket")
    assert captured_prefer[-1] is None


def test_multisource_task_dataloader_rejects_duplicate_no_replace_state_namespace() -> None:
    """MultiSourceTaskDataloader should fail fast on colliding no_replace resume namespaces."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import MultiSourceTaskDataloader

    class MockDistributor:
        def __init__(self, state_namespace: str) -> None:
            self.state_namespace = state_namespace

    class MockDatasetConfig:
        def __init__(self, state_namespace: str) -> None:
            self.distributor = MockDistributor(state_namespace)

    class MockDataset:
        def __init__(self, state_namespace: str) -> None:
            self.config = MockDatasetConfig(state_namespace)

    class MockDataLoader:
        def __init__(self, state_namespace: str) -> None:
            self.batch_size = 1
            self.dataset = MockDataset(state_namespace)

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter([{"data": "sample"}])

    with pytest.raises(ValueError, match="state_namespace 'shared_stream'"):
        MultiSourceTaskDataloader(
            dataloaders={
                "temporal": MockDataLoader("shared_stream"),
                "multi_image": MockDataLoader("shared_stream"),
            },
            weights={"temporal": 1, "multi_image": 1},
            task_type="image_vqa",
        )


def test_multisource_task_dataloader_allows_unique_no_replace_state_namespace() -> None:
    """Distinct no_replace state namespaces should pass wrapper construction."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import MultiSourceTaskDataloader

    class MockDistributor:
        def __init__(self, state_namespace: str) -> None:
            self.state_namespace = state_namespace

    class MockDatasetConfig:
        def __init__(self, state_namespace: str) -> None:
            self.distributor = MockDistributor(state_namespace)

    class MockDataset:
        def __init__(self, state_namespace: str) -> None:
            self.config = MockDatasetConfig(state_namespace)

    class MockDataLoader:
        def __init__(self, state_namespace: str) -> None:
            self.batch_size = 1
            self.dataset = MockDataset(state_namespace)

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter([{"data": "sample"}])

    loader = MultiSourceTaskDataloader(
        dataloaders={
            "temporal": MockDataLoader("s4_vlm_temporal"),
            "multi_image": MockDataLoader("s4_vlm_multi_image"),
        },
        weights={"temporal": 1, "multi_image": 1},
        task_type="image_vqa",
    )

    assert loader.task_type == "image_vqa"


def test_pattern_dataloader_resume_delegates_logical_child_offsets() -> None:
    """PatternDataloader should pass logical-task occurrence counts to self-resuming children."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class SelfResumingDataLoader:
        def __init__(self, name: str) -> None:
            self.name = name
            self.batch_size = 1
            self.dataset = [{"data": name}]
            self.start_iterations: list[int] = []

        def set_start_iteration(self, start_iteration: int) -> None:
            self.start_iterations.append(start_iteration)

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(self.dataset)

    dataloaders = {
        "video_rec_p16": SelfResumingDataLoader("video"),
        "image_caption_p16": SelfResumingDataLoader("caption"),
    }
    pattern = [
        "video_rec_p16",
        "image_caption_p16",
        "video_rec_p16",
        "video_rec_p16",
    ]
    loader = PatternDataloader(dataloaders=dataloaders, pattern=pattern, seed=0)
    resume_iteration = 7

    expected_counts = {name: 0 for name in dataloaders}
    for batch_idx in range(resume_iteration):
        expected_counts[pattern[batch_idx % len(pattern)]] += 1

    loader.set_start_iteration(resume_iteration)

    assert dataloaders["video_rec_p16"].start_iterations == [expected_counts["video_rec_p16"]]
    assert dataloaders["image_caption_p16"].start_iterations == [expected_counts["image_caption_p16"]]
    assert loader._pending_start_indices == {"video_rec_p16": 0, "image_caption_p16": 0}


def test_pattern_dataloader_resume_replays_nested_multisource_offsets(monkeypatch: MonkeyPatch) -> None:
    """Pattern resume should propagate through logical tasks to bucket child offsets."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import (
        MultiSourceTaskDataloader,
        PatternDataloader,
    )

    class ResumeAwareDataLoader:
        def __init__(self, name: str, batch_size: int) -> None:
            self.name = name
            self.batch_size = batch_size
            self.dataset = [{"data": f"{name}_{i}"} for i in range(100)]
            self.iter_calls: list[int] = []

        def __iter__(self) -> Iterator[dict[str, object]]:
            start_samples = int(os.environ.get("WDS_START_INDEX", "0"))
            self.iter_calls.append(start_samples)
            start_batch = start_samples // self.batch_size
            return iter(
                [
                    {
                        "data": f"{self.name}_{i}",
                        "collate_raw_samples": self.batch_size,
                    }
                    for i in range(start_batch, start_batch + 100)
                ]
            )

    weights = {"480": 2, "256": 1, "720": 1}
    video_leaf_loaders = {
        "480": ResumeAwareDataLoader("480", batch_size=3),
        "256": ResumeAwareDataLoader("256", batch_size=5),
        "720": ResumeAwareDataLoader("720", batch_size=7),
    }
    video_loader = MultiSourceTaskDataloader(
        dataloaders=video_leaf_loaders,
        weights=weights,
        task_type="video_rec_p16",
        resolved_task_types={bucket: f"video_rec_{bucket}_p16" for bucket in weights},
        seed=17,
    )
    caption_loader = ResumeAwareDataLoader("caption", batch_size=11)
    pattern = [
        "video_rec_p16",
        "image_caption_p16",
        "video_rec_p16",
        "video_rec_p16",
        "image_caption_p16",
    ]
    loader = PatternDataloader(
        dataloaders={
            "video_rec_p16": video_loader,
            "image_caption_p16": caption_loader,
        },
        pattern=pattern,
        seed=0,
    )
    optimizer_iteration = 4
    grad_accum_iter = 2
    resume_microbatches = optimizer_iteration * grad_accum_iter

    expected_task_counts = {task_name: 0 for task_name in loader.dataloaders}
    for batch_idx in range(resume_microbatches):
        expected_task_counts[pattern[batch_idx % len(pattern)]] += 1
    expected_video_occurrences = expected_task_counts["video_rec_p16"]
    expected_bucket_counts = video_loader._count_buckets_before(expected_video_occurrences)
    expected_next_bucket = video_loader._select_bucket(expected_video_occurrences)

    monkeypatch.setenv("WDS_START_INDEX", "888")
    loader.set_start_iteration(resume_microbatches)
    assert video_loader._occurrence == expected_video_occurrences
    assert all(leaf_loader.iter_calls == [] for leaf_loader in video_leaf_loaders.values())
    assert caption_loader.iter_calls == []
    assert loader._pending_start_indices["image_caption_p16"] == expected_task_counts["image_caption_p16"] * 11

    batch = next(loader)

    assert os.environ["WDS_START_INDEX"] == "888"
    assert batch["task_type"] == "video_rec_p16"
    assert batch["bucket_kind"] == expected_next_bucket
    assert batch["resolved_task_type"] == f"video_rec_{expected_next_bucket}_p16"
    assert batch["data"] == f"{expected_next_bucket}_{expected_bucket_counts[expected_next_bucket]}"
    assert video_loader._occurrence == expected_video_occurrences + 1
    for bucket, leaf_loader in video_leaf_loaders.items():
        expected_start = expected_bucket_counts[bucket] * leaf_loader.batch_size
        if bucket == expected_next_bucket:
            assert leaf_loader.iter_calls == [expected_start]
        else:
            assert leaf_loader.iter_calls == []
            assert video_loader._pending_start_indices[bucket] == expected_start


def test_pattern_dataloader_resume_sets_child_offsets_and_pattern_position(monkeypatch):
    """PatternDataloader should restore child offsets before spawning iterators."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class ResumeAwareDataLoader:
        def __init__(self, name: str, batch_size: int) -> None:
            self.name = name
            self.batch_size = batch_size
            self.dataset = [{"data": f"{name}_{i}"} for i in range(100)]
            self.iter_calls: list[int] = []

        def __iter__(self):
            start_samples = int(os.environ.get("WDS_START_INDEX", "0"))
            self.iter_calls.append(start_samples)
            start_batch = start_samples // self.batch_size
            return iter([{"data": f"{self.name}_{i}"} for i in range(start_batch, start_batch + 100)])

    dataloaders = {
        "task_a": ResumeAwareDataLoader("task_a", batch_size=4),
        "task_b": ResumeAwareDataLoader("task_b", batch_size=2),
    }
    loader = PatternDataloader(dataloaders=dataloaders, pattern={"task_a": 2, "task_b": 1}, seed=0)
    resume_iteration = 5

    expected_task_counts = {name: 0 for name in dataloaders}
    for batch_idx in range(resume_iteration):
        expected_task = loader.pattern[batch_idx % len(loader.pattern)]
        expected_task_counts[expected_task] += 1
    next_task = loader.pattern[resume_iteration % len(loader.pattern)]

    monkeypatch.setenv("WDS_START_INDEX", "777")
    assert dataloaders["task_a"].iter_calls == []
    assert dataloaders["task_b"].iter_calls == []

    loader.set_start_iteration(resume_iteration)
    assert dataloaders["task_a"].iter_calls == []
    assert dataloaders["task_b"].iter_calls == []

    batch = next(loader)

    assert os.environ["WDS_START_INDEX"] == "777"
    assert batch["task_type"] == next_task
    assert batch["data"] == f"{next_task}_{expected_task_counts[next_task]}"
    if next_task == "task_a":
        assert dataloaders["task_a"].iter_calls == [expected_task_counts["task_a"] * 4]
        assert dataloaders["task_b"].iter_calls == []
        assert loader._pending_start_indices["task_b"] == expected_task_counts["task_b"] * 2
    else:
        assert dataloaders["task_a"].iter_calls == []
        assert dataloaders["task_b"].iter_calls == [expected_task_counts["task_b"] * 2]
        assert loader._pending_start_indices["task_a"] == expected_task_counts["task_a"] * 4


def test_pattern_dataloader_resume_derives_leaf_worker_phase_from_batch_count(
    monkeypatch: MonkeyPatch,
) -> None:
    """A resumed leaf must spawn physical worker zero on the deterministic next logical worker stream."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    captured_phases: list[int] = []

    class PhaseRecordingDataLoader:
        batch_size = 4
        num_workers = 4

        def __init__(self) -> None:
            self.dataset = SimpleNamespace(
                config=SimpleNamespace(distributor=SimpleNamespace(state_namespace="vqa")),
            )

        def __iter__(self) -> Iterator[dict[str, str]]:
            payload = json.loads(os.environ["NSL_STATE_JSON"])
            captured_phases.append(payload["vqa"]["__next_worker_id__"])
            return iter([{"data": "vqa"}])

    loader = PatternDataloader(
        dataloaders={"vqa": PhaseRecordingDataLoader()},
        pattern=["vqa"],
    )
    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({"vqa": {}}))

    loader.set_start_iteration(6)
    batch = next(loader)

    assert batch["data"] == "vqa"
    assert captured_phases == [2]
    assert json.loads(os.environ["NSL_STATE_JSON"]) == {"vqa": {}}
    assert loader._pending_batch_counts["vqa"] == 7


def test_pattern_dataloader_single_process_leaf_skips_worker_phase(monkeypatch: MonkeyPatch) -> None:
    """An in-process leaf has one replay lane but no DataLoader worker phase."""
    from cosmos_framework.data.tokenizer.visual.distributors import NO_REPLACE_STATE_NAMESPACE_ATTR
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    captured_payloads: list[dict[str, Any]] = []

    class SingleProcessDataLoader:
        batch_size = 1
        num_workers = 0

        def __init__(self) -> None:
            self.dataset = SimpleNamespace()
            setattr(self.dataset, NO_REPLACE_STATE_NAMESPACE_ATTR, "vqa")

        def __iter__(self) -> Iterator[dict[str, str]]:
            captured_payloads.append(json.loads(os.environ["NSL_STATE_JSON"]))
            return iter([{"data": "vqa"}])

    loader = PatternDataloader(dataloaders={"vqa": SingleProcessDataLoader()}, pattern=["vqa"])
    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({"vqa": {}}))

    batch = next(loader)

    assert batch["data"] == "vqa"
    assert captured_payloads == [{"vqa": {}}]
    assert json.loads(os.environ["NSL_STATE_JSON"]) == {"vqa": {}}


def test_multisource_resume_derives_selected_bucket_worker_phase_from_batch_count(
    monkeypatch: MonkeyPatch,
) -> None:
    """Nested bucket resume must use the bucket-local batch count for worker phase."""
    from cosmos_framework.data.tokenizer.visual.distributors import NO_REPLACE_STATE_NAMESPACE_ATTR
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import MultiSourceTaskDataloader

    captured_phases: dict[str, int] = {}

    class PhaseRecordingDataLoader:
        batch_size = 1
        num_workers = 2

        def __init__(self, bucket_name: str) -> None:
            self.bucket_name = bucket_name
            self.state_namespace = f"image_rec_{bucket_name}_p16"
            self.dataset = SimpleNamespace()
            setattr(self.dataset, NO_REPLACE_STATE_NAMESPACE_ATTR, self.state_namespace)

        def __iter__(self) -> Iterator[dict[str, str]]:
            payload = json.loads(os.environ["NSL_STATE_JSON"])
            captured_phases[self.bucket_name] = payload[self.state_namespace]["__next_worker_id__"]
            return iter([{"data": self.bucket_name}])

    weights = {"256": 1, "480": 2, "720": 1}
    dataloaders = {bucket_name: PhaseRecordingDataLoader(bucket_name) for bucket_name in weights}
    loader = MultiSourceTaskDataloader(
        dataloaders=dataloaders,
        weights=weights,
        task_type="image_rec_p16",
        seed=5,
    )
    resume_occurrence = 9
    expected_bucket_counts = loader._count_buckets_before(resume_occurrence)
    next_bucket = loader._select_bucket(resume_occurrence)
    monkeypatch.setenv(
        "NSL_STATE_JSON",
        json.dumps({dataloader.state_namespace: {} for dataloader in dataloaders.values()}),
    )

    loader.set_start_iteration(resume_occurrence)
    batch = next(loader)

    assert batch["bucket_kind"] == next_bucket
    assert captured_phases == {next_bucket: expected_bucket_counts[next_bucket] % 2}
    assert all(
        "__next_worker_id__" not in stream_payload
        for stream_payload in json.loads(os.environ["NSL_STATE_JSON"]).values()
    )


def test_pattern_dataloader_delays_child_iterator_creation():
    """PatternDataloader should not build child iterators in __init__."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class MockDataLoader:
        def __init__(self, name: str) -> None:
            self.name = name
            self.batch_size = 1
            self.dataset = [{"data": f"{name}_0"}]
            self.iter_calls = 0

        def __iter__(self):
            self.iter_calls += 1
            return iter(self.dataset)

    dataloaders = {
        "task_a": MockDataLoader("a"),
        "task_b": MockDataLoader("b"),
    }

    loader = PatternDataloader(dataloaders=dataloaders, pattern={"task_a": 1, "task_b": 1}, seed=0)
    first_task = loader.pattern[0]

    assert dataloaders["task_a"].iter_calls == 0
    assert dataloaders["task_b"].iter_calls == 0

    next(loader)

    assert dataloaders[first_task].iter_calls == 1
    other_task = "task_b" if first_task == "task_a" else "task_a"
    assert dataloaders[other_task].iter_calls == 0


def test_pattern_dataloader_can_evict_inactive_iterators() -> None:
    """PatternDataloader should release least-recently-used inactive iterators when capped."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class _FakeIterator:
        def __init__(self, name: str) -> None:
            self.name = name
            self.index = 0
            self.shutdown_calls = 0

        def __iter__(self) -> "_FakeIterator":
            return self

        def __next__(self) -> dict[str, str]:
            value = {"data": f"{self.name}_{self.index}"}
            self.index += 1
            return value

        def _shutdown_workers(self) -> None:
            self.shutdown_calls += 1

    class _FakeLoader:
        def __init__(self, name: str) -> None:
            self.name = name
            self.batch_size = 1
            self.dataset = [{"data": name}]
            self._iterator = None
            self.iterators: list[_FakeIterator] = []

        def __iter__(self) -> _FakeIterator:
            iterator = _FakeIterator(self.name)
            self._iterator = iterator
            self.iterators.append(iterator)
            return iterator

    dataloaders = {
        "task_a": _FakeLoader("a"),
        "task_b": _FakeLoader("b"),
    }
    loader = PatternDataloader(
        dataloaders=dataloaders,
        pattern={"task_a": 1, "task_b": 1},
        seed=0,
        max_active_iterators=1,
    )

    first = next(loader)
    second = next(loader)

    assert first["task_type"] == "task_a"
    assert second["task_type"] == "task_b"
    assert dataloaders["task_a"].iterators[0].shutdown_calls == 1
    assert loader.iterators["task_a"] is None
    assert loader.iterators["task_b"] is not None


def test_pattern_dataloader_recovers_timeout_from_last_returned_batch_offset() -> None:
    """A timed-out worker pool should rebuild without duplicating the last returned batch."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class _FakeIterator:
        def __init__(self, outcomes: list[dict[str, str] | RuntimeError]) -> None:
            self.outcomes = iter(outcomes)
            self.shutdown_calls = 0

        def __iter__(self) -> "_FakeIterator":
            return self

        def __next__(self) -> dict[str, str]:
            outcome = next(self.outcomes)
            if isinstance(outcome, RuntimeError):
                raise outcome
            return outcome

        def _shutdown_workers(self) -> None:
            self.shutdown_calls += 1

    class _FakeLoader:
        batch_size = 1
        timeout = 120

        def __init__(self) -> None:
            self.dataset = [{"data": "sample"}]
            self._iterator: _FakeIterator | None = None
            self.iterators: list[_FakeIterator] = []
            self.start_indices: list[int] = []

        def __iter__(self) -> _FakeIterator:
            start_index = int(os.environ.get("WDS_START_INDEX", "0"))
            self.start_indices.append(start_index)
            if len(self.iterators) == 0:
                outcomes: list[dict[str, str] | RuntimeError] = [
                    {"data": "sample_0"},
                    RuntimeError("DataLoader timed out after 120 seconds"),
                ]
            else:
                outcomes = [{"data": f"sample_{start_index}"}]
            iterator = _FakeIterator(outcomes)
            self._iterator = iterator
            self.iterators.append(iterator)
            return iterator

    child_loader = _FakeLoader()
    loader = PatternDataloader(
        dataloaders={"vqa": child_loader},
        pattern=["vqa"],
        child_timeout_retries=1,
    )

    first_batch = next(loader)
    recovered_batch = next(loader)

    assert first_batch["data"] == "sample_0"
    assert recovered_batch["data"] == "sample_1"
    assert child_loader.start_indices == [0, 1]
    assert child_loader.iterators[0].shutdown_calls == 1
    assert loader._pending_start_indices == {"vqa": 2}
    assert loader._pending_batch_counts == {"vqa": 2}


def test_pattern_dataloader_preserves_cursor_across_two_consecutive_timeouts() -> None:
    """Repeated exact-resume rebuilds must not advance the cursor until a batch returns."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class _FakeIterator:
        def __init__(self, outcomes: list[dict[str, str] | RuntimeError]) -> None:
            self.outcomes = iter(outcomes)
            self.shutdown_calls = 0

        def __iter__(self) -> "_FakeIterator":
            return self

        def __next__(self) -> dict[str, str]:
            outcome = next(self.outcomes)
            if isinstance(outcome, RuntimeError):
                raise outcome
            return outcome

        def _shutdown_workers(self) -> None:
            self.shutdown_calls += 1

    class _FakeLoader:
        batch_size = 1
        timeout = 100

        def __init__(self) -> None:
            self.dataset = [{"data": "sample"}]
            self._iterator: _FakeIterator | None = None
            self.iterators: list[_FakeIterator] = []
            self.start_indices: list[int] = []

        def __iter__(self) -> _FakeIterator:
            start_index = int(os.environ.get("WDS_START_INDEX", "0"))
            self.start_indices.append(start_index)
            if len(self.iterators) == 0:
                outcomes: list[dict[str, str] | RuntimeError] = [
                    {"data": "sample_0"},
                    RuntimeError("DataLoader timed out after 100 seconds"),
                ]
            elif len(self.iterators) == 1:
                outcomes = [RuntimeError("DataLoader timed out after 100 seconds")]
            else:
                outcomes = [{"data": f"sample_{start_index}"}]
            iterator = _FakeIterator(outcomes)
            self._iterator = iterator
            self.iterators.append(iterator)
            return iterator

    child_loader = _FakeLoader()
    loader = PatternDataloader(
        dataloaders={"vqa": child_loader},
        pattern=["vqa"],
        child_timeout_retries=2,
    )

    first_batch = next(loader)
    recovered_batch = next(loader)

    assert first_batch["data"] == "sample_0"
    assert recovered_batch["data"] == "sample_1"
    assert child_loader.start_indices == [0, 1, 1]
    assert [iterator.shutdown_calls for iterator in child_loader.iterators] == [1, 1, 0]
    assert loader._pending_start_indices == {"vqa": 2}
    assert loader._pending_batch_counts == {"vqa": 2}


def test_pattern_dataloader_uses_longer_timeout_only_for_rebuilt_worker_pool() -> None:
    """Cold-pool recovery should get its own timeout without mutating the leaf loader."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class _FakeIterator:
        def __init__(self, outcome: dict[str, str] | RuntimeError, timeout: float) -> None:
            self.outcome = outcome
            self.returned = False
            self._timeout = timeout

        def __iter__(self) -> "_FakeIterator":
            return self

        def __next__(self) -> dict[str, str]:
            if self.returned:
                raise StopIteration
            self.returned = True
            if isinstance(self.outcome, RuntimeError):
                raise self.outcome
            return self.outcome

        def _shutdown_workers(self) -> None:
            return

    class _FakeLoader:
        batch_size = 1
        num_workers = 1

        def __init__(self) -> None:
            self.dataset = [{"data": "sample"}]
            self.timeout = 100.0
            self._iterator: _FakeIterator | None = None
            self.iterator_timeouts: list[float] = []

        def __iter__(self) -> _FakeIterator:
            self.iterator_timeouts.append(self.timeout)
            outcome: dict[str, str] | RuntimeError
            if len(self.iterator_timeouts) == 1:
                outcome = RuntimeError("DataLoader timed out after 100 seconds")
            else:
                outcome = {"data": "sample_0"}
            iterator = _FakeIterator(outcome, self.timeout)
            self._iterator = iterator
            return iterator

    child_loader = _FakeLoader()
    loader = PatternDataloader(
        dataloaders={"vqa": child_loader},
        pattern=["vqa"],
        child_timeout_retries=1,
        child_timeout_recovery_timeout_seconds=240,
    )

    assert next(loader)["data"] == "sample_0"
    assert child_loader.iterator_timeouts == [100.0, 240.0]
    assert child_loader.timeout == 100.0


@pytest.mark.serial
def test_pattern_dataloader_resets_queue_wait_deadline_after_pool_rebuild(monkeypatch: MonkeyPatch) -> None:
    """Each replacement pool must receive its full timeout after construction."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader

    class _FakeClock:
        def __init__(self) -> None:
            self.now: float = 0.0

        def monotonic(self) -> float:
            return self.now

        def advance(self, seconds: float) -> None:
            self.now += seconds

    class _LiveWorker:
        pid: int = 9123
        exitcode: None = None

        def is_alive(self) -> bool:
            return True

    class _TimeoutIterator:
        def __init__(self, timeout: float, clock: _FakeClock) -> None:
            self._timeout: float = timeout
            self._workers: list[_LiveWorker] = [_LiveWorker()]
            self.clock: _FakeClock = clock
            self.poll_timeouts: list[float] = []
            self.shutdown_calls: int = 0

        def __iter__(self) -> "_TimeoutIterator":
            return self

        def __next__(self) -> dict[str, str]:
            self.poll_timeouts.append(self._timeout)
            self.clock.advance(self._timeout)
            raise RuntimeError(f"DataLoader timed out after {self._timeout} seconds")

        def _shutdown_workers(self) -> None:
            self.shutdown_calls += 1

    class _TimeoutLoader:
        batch_size: int = 1
        num_workers: int = 1

        def __init__(self, clock: _FakeClock) -> None:
            self.clock: _FakeClock = clock
            self.dataset: list[dict[str, str]] = [{"data": "sample"}]
            self.timeout: float = 10.0
            self._iterator: _TimeoutIterator | None = None
            self.iterators: list[_TimeoutIterator] = []
            self.iterator_timeouts: list[float] = []

        def __iter__(self) -> _TimeoutIterator:
            self.clock.advance(3.0)
            self.iterator_timeouts.append(self.timeout)
            iterator = _TimeoutIterator(self.timeout, self.clock)
            self._iterator = iterator
            self.iterators.append(iterator)
            return iterator

    clock = _FakeClock()
    monkeypatch.setattr(pattern_dataloader.time, "monotonic", clock.monotonic)
    child_loader = _TimeoutLoader(clock)
    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"vqa": child_loader},
        pattern=["vqa"],
        child_timeout_retries=1,
        child_timeout_recovery_timeout_seconds=24.0,
        child_worker_failure_retries=1,
    )

    try:
        with pytest.raises(RuntimeError, match="timeout recovery exhausted"):
            next(loader)
    finally:
        loader.shutdown_worker_pools()

    assert child_loader.iterator_timeouts == [10.0, 24.0]
    assert [iterator.poll_timeouts for iterator in child_loader.iterators] == [
        [5.0, 5.0],
        [5.0, 5.0, 5.0, 5.0, 4.0],
    ]
    assert clock.now == 40.0


@pytest.mark.serial
def test_nested_sibling_recovery_preserves_healthy_leaf_deadline(monkeypatch: MonkeyPatch) -> None:
    """A deferred nested retry must keep the retained leaf's original deadline."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader
    from cosmos_framework.data.tokenizer.visual.distributors import NO_REPLACE_STATE_NAMESPACE_ATTR

    class _FakeClock:
        def __init__(self) -> None:
            self.now: float = 0.0

        def monotonic(self) -> float:
            return self.now

        def advance(self, seconds: float) -> None:
            self.now += seconds

    class _DeadWorker:
        pid: int = 9124
        exitcode: int = -signal.SIGSEGV

        def is_alive(self) -> bool:
            return False

    class _DeadIterator:
        _workers: list[_DeadWorker] = [_DeadWorker()]

        def _shutdown_workers(self) -> None:
            return

    class _RecoverableLoader:
        batch_size: int = 1
        in_order: bool = False
        num_workers: int = 1

        def __init__(self) -> None:
            self.dataset: SimpleNamespace = SimpleNamespace(config=SimpleNamespace(no_replace_resumable_shuffle=True))
            setattr(self.dataset, NO_REPLACE_STATE_NAMESPACE_ATTR, "nested_deadline_sibling")
            self._iterator: _DeadIterator | None = None

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(())

    class _LiveWorker:
        pid: int = 9125
        exitcode: None = None

        def is_alive(self) -> bool:
            return True

    class _TimeoutIterator:
        def __init__(self, clock: _FakeClock, timeout: float) -> None:
            self.clock: _FakeClock = clock
            self._timeout: float = timeout
            self._workers: list[_LiveWorker] = [_LiveWorker()]
            self.poll_timeouts: list[float] = []

        def __iter__(self) -> "_TimeoutIterator":
            return self

        def __next__(self) -> dict[str, str]:
            self.poll_timeouts.append(self._timeout)
            self.clock.advance(self._timeout)
            if len(self.poll_timeouts) == 1:
                pattern_dataloader._sigchld_worker_exit_pending = True
            raise RuntimeError(f"DataLoader timed out after {self._timeout} seconds")

        def _shutdown_workers(self) -> None:
            return

    class _TimeoutLoader:
        batch_size: int = 1
        num_workers: int = 1

        def __init__(self, clock: _FakeClock) -> None:
            self.clock: _FakeClock = clock
            self.dataset: list[dict[str, str]] = [{"data": "sample"}]
            self.timeout: float = 10.0
            self._iterator: _TimeoutIterator | None = None
            self.iterators: list[_TimeoutIterator] = []

        def __iter__(self) -> _TimeoutIterator:
            iterator = _TimeoutIterator(self.clock, self.timeout)
            self._iterator = iterator
            self.iterators.append(iterator)
            return iterator

    clock = _FakeClock()
    monkeypatch.setattr(pattern_dataloader.time, "monotonic", clock.monotonic)
    crashing_loader = _RecoverableLoader()
    healthy_leaf_loader = _TimeoutLoader(clock)
    healthy_nested_loader = pattern_dataloader.MultiSourceTaskDataloader(
        dataloaders={"healthy": healthy_leaf_loader},
        weights={"healthy": 1},
        task_type="caption",
        child_worker_failure_retries=2,
    )
    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"vqa": crashing_loader, "caption": healthy_nested_loader},
        pattern=["caption"],
        child_worker_failure_retries=2,
        child_worker_failure_quarantine_outputs=64,
    )
    dead_iterator = _DeadIterator()
    crashing_loader._iterator = dead_iterator
    loader.iterators["vqa"] = dead_iterator
    loader._child_iterator_built_once.add("vqa")
    loader._live_returned_batches["vqa"] = 1
    loader._exact_resume_states["vqa"] = {"0": {"sample_offset": 1}}

    try:
        with pytest.raises(RuntimeError, match="timeout recovery exhausted"):
            next(loader)
    finally:
        pattern_dataloader._sigchld_worker_exit_pending = False
        loader.shutdown_worker_pools()

    assert len(healthy_leaf_loader.iterators) == 1
    assert healthy_leaf_loader.iterators[0].poll_timeouts == [5.0, 5.0]
    assert healthy_nested_loader._active_fetch_transactions["healthy"] is None
    assert clock.now == 10.0


def test_pattern_dataloader_restores_steady_timeout_before_a_later_stall() -> None:
    """Independent stalls must each follow the 100 -> 240 timeout sequence."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    next_timeouts: list[float] = []

    class _FakeIterator:
        def __init__(self, outcomes: list[dict[str, str] | RuntimeError], timeout: float) -> None:
            self.outcomes = iter(outcomes)
            self._timeout = timeout

        def __iter__(self) -> "_FakeIterator":
            return self

        def __next__(self) -> dict[str, str]:
            next_timeouts.append(self._timeout)
            outcome = next(self.outcomes)
            if isinstance(outcome, RuntimeError):
                raise outcome
            return outcome

        def _shutdown_workers(self) -> None:
            return

    class _FakeLoader:
        batch_size = 1
        num_workers = 1

        def __init__(self) -> None:
            self.dataset = [{"data": "sample"}]
            self.timeout = 100.0
            self._iterator: _FakeIterator | None = None
            self.iterator_timeouts: list[float] = []

        def __iter__(self) -> _FakeIterator:
            self.iterator_timeouts.append(self.timeout)
            pool_index = len(self.iterator_timeouts)
            outcomes: list[dict[str, str] | RuntimeError]
            if pool_index == 1:
                outcomes = [RuntimeError("DataLoader timed out after 100 seconds")]
            elif pool_index == 2:
                outcomes = [
                    {"data": "sample_0"},
                    RuntimeError("DataLoader timed out after 100 seconds"),
                ]
            else:
                outcomes = [{"data": "sample_1"}]
            iterator = _FakeIterator(outcomes, self.timeout)
            self._iterator = iterator
            return iterator

    child_loader = _FakeLoader()
    loader = PatternDataloader(
        dataloaders={"vqa": child_loader},
        pattern=["vqa"],
        child_timeout_retries=1,
        child_timeout_recovery_timeout_seconds=240,
    )

    assert next(loader)["data"] == "sample_0"
    assert next(loader)["data"] == "sample_1"
    assert child_loader.iterator_timeouts == [100.0, 240.0, 240.0]
    assert next_timeouts == [100.0, 240.0, 100.0, 240.0]
    assert child_loader.timeout == 100.0
    assert loader.iterators["vqa"] is not None
    assert getattr(loader.iterators["vqa"], "_timeout") == 100.0


def test_pattern_dataloader_fails_closed_when_pytorch_timeout_contract_changes() -> None:
    """A missing live-iterator timeout field must not silently retain the recovery timeout."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class _FakeIterator:
        def __init__(self, outcome: dict[str, str] | RuntimeError) -> None:
            self.outcome = outcome

        def __iter__(self) -> "_FakeIterator":
            return self

        def __next__(self) -> dict[str, str]:
            if isinstance(self.outcome, RuntimeError):
                raise self.outcome
            return self.outcome

        def _shutdown_workers(self) -> None:
            return

    class _FakeLoader:
        batch_size = 1
        num_workers = 1

        def __init__(self) -> None:
            self.dataset = [{"data": "sample"}]
            self.timeout = 100.0
            self._iterator: _FakeIterator | None = None
            self.iterator_count = 0

        def __iter__(self) -> _FakeIterator:
            self.iterator_count += 1
            outcome: dict[str, str] | RuntimeError
            if self.iterator_count == 1:
                outcome = RuntimeError("DataLoader timed out after 100 seconds")
            else:
                outcome = {"data": "sample_0"}
            iterator = _FakeIterator(outcome)
            self._iterator = iterator
            return iterator

    loader = PatternDataloader(
        dataloaders={"vqa": _FakeLoader()},
        pattern=["vqa"],
        child_timeout_retries=1,
        child_timeout_recovery_timeout_seconds=240,
    )

    with pytest.raises(RuntimeError, match="expected the captured timeout field '_timeout'"):
        next(loader)


def test_pattern_dataloader_records_final_cursor_from_mixed_anchor_batch() -> None:
    """A batch crossing shuffle windows should resume after its final consumed occurrence."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class _ExactLoader:
        batch_size = 4
        num_workers = 4

        def __init__(self) -> None:
            self.dataset = SimpleNamespace(
                config=SimpleNamespace(distributor=SimpleNamespace(state_namespace="s4_vlm")),
            )

        def __iter__(self) -> Iterator[dict[str, object]]:
            return iter(())

    loader = PatternDataloader(
        dataloaders={"image_vqa_p16": _ExactLoader()},
        pattern=["image_vqa_p16"],
        child_timeout_retries=1,
    )
    batch = {
        "collate_raw_samples": torch.tensor(4),  # []
        "sample_worker_id": torch.tensor([2, 2, 2, 2]),  # [N]
        "sample_resume_anchor_epoch": torch.tensor([0, 0, 0, 0]),  # [N]
        "sample_resume_anchor_index": torch.tensor([7, 7, 8, 8]),  # [N]
        "sample_resume_anchor_sample_offset": torch.tensor([3, 3, 0, 0]),  # [N]
        "sample_index": torch.tensor([99, 100, 1, 3]),  # [N]
        "sample_stream_name": ["s4_vlm"] * 4,
        "sample_topology_fingerprint": ["topology-v1"] * 4,
    }

    loader._record_exact_resume_state("image_vqa_p16", batch)

    assert loader._exact_resume_states["image_vqa_p16"] == {
        "2": {
            "epoch": 0,
            "anchor_epoch": 0,
            "anchor_index": 8,
            "anchor_sample_offset": 0,
            "sample_offset": 3,
            "topology_fingerprint": "topology-v1",
        }
    }
    assert loader._exact_next_worker_ids["image_vqa_p16"] == 3
    assert loader._exact_resume_unavailable_reasons["image_vqa_p16"] is None

    loader._reset_child_live_resume_state("image_vqa_p16")
    noncontiguous_anchor_batch = dict(batch)
    noncontiguous_anchor_batch["sample_resume_anchor_index"] = torch.tensor([7, 8, 7, 8])  # [N]
    noncontiguous_anchor_batch["sample_resume_anchor_sample_offset"] = torch.tensor([3, 0, 3, 0])  # [N]
    noncontiguous_anchor_batch["sample_index"] = torch.tensor([99, 1, 100, 2])  # [N]

    loader._record_exact_resume_state("image_vqa_p16", noncontiguous_anchor_batch)

    assert loader._exact_resume_states["image_vqa_p16"] is None
    assert "returns to an earlier exact cursor anchor" in str(loader._exact_resume_unavailable_reasons["image_vqa_p16"])


def test_pattern_dataloader_unordered_resume_keeps_logical_worker_identity(monkeypatch: MonkeyPatch) -> None:
    """Unordered recovery must resume each logical stream on the same physical worker."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class _UnorderedExactLoader:
        batch_size = 4
        in_order = False
        num_workers = 4

        def __init__(self) -> None:
            self.dataset = SimpleNamespace(
                config=SimpleNamespace(distributor=SimpleNamespace(state_namespace="s4_vlm")),
            )
            self.resume_payloads: list[dict[str, object]] = []

        def __iter__(self) -> Iterator[dict[str, object]]:
            self.resume_payloads.append(json.loads(os.environ["NSL_STATE_JSON"]))
            return iter(
                [
                    {
                        "collate_raw_samples": torch.tensor(4),  # []
                        "sample_worker_id": torch.tensor([2, 2, 2, 2]),  # [N]
                        "sample_resume_anchor_epoch": torch.tensor([0, 0, 0, 0]),  # [N]
                        "sample_resume_anchor_index": torch.tensor([4, 4, 4, 4]),  # [N]
                        "sample_resume_anchor_sample_offset": torch.tensor([0, 0, 0, 0]),  # [N]
                        "sample_index": torch.tensor([1, 2, 3, 4]),  # [N]
                        "sample_stream_name": ["s4_vlm"] * 4,
                        "sample_topology_fingerprint": ["topology-v1"] * 4,
                    }
                ]
            )

    initial_worker_state = {
        str(worker_id): {
            "anchor_epoch": 0,
            "anchor_index": worker_id,
            "anchor_sample_offset": 0,
            "epoch": 0,
            "sample_offset": 8,
            "topology_fingerprint": "topology-v1",
        }
        for worker_id in range(4)
    }
    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({"s4_vlm": initial_worker_state}))
    child_loader = _UnorderedExactLoader()
    loader = PatternDataloader(
        dataloaders={"image_vqa_p16": child_loader},
        pattern=["image_vqa_p16"],
    )
    loader.set_start_iteration(5)

    next(loader)

    captured_stream_state = child_loader.resume_payloads[0]["s4_vlm"]
    assert isinstance(captured_stream_state, dict)
    assert captured_stream_state["__next_worker_id__"] == 0
    assert loader._exact_next_worker_ids["image_vqa_p16"] == 0


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "multisource"])
def test_unordered_real_multiworker_checkpoint_resume_has_no_cursor_loss_or_replay(
    monkeypatch: MonkeyPatch,
    nested: bool,
) -> None:
    """A fresh unordered pool must continue every logical worker after its last returned row."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import (
        MultiSourceTaskDataloader,
        PatternDataloader,
    )

    state_namespace = "unordered_exact_resume"
    topology_fingerprint = "topology-v1"
    initial_worker_state = {
        str(worker_id): {
            "anchor_epoch": 0,
            "anchor_index": worker_id,
            "anchor_sample_offset": 0,
            "epoch": 0,
            "sample_offset": 0,
            "topology_fingerprint": topology_fingerprint,
        }
        for worker_id in range(4)
    }
    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({state_namespace: initial_worker_state}))

    def build_loader() -> tuple[PatternDataloader, Any, str]:
        leaf_loader = torch.utils.data.DataLoader(
            _ExactPerWorkerCursorDataset(state_namespace, topology_fingerprint),
            batch_size=2,
            num_workers=4,
            prefetch_factor=2,
            persistent_workers=True,
            multiprocessing_context="fork",
            in_order=False,
            collate_fn=_collate_exact_resume_samples,
        )
        if not nested:
            pattern_loader = PatternDataloader(
                dataloaders={"image_vqa_p16": leaf_loader},
                pattern=["image_vqa_p16"],
            )
            return pattern_loader, pattern_loader, "image_vqa_p16"
        multisource_loader = MultiSourceTaskDataloader(
            dataloaders={"existing": leaf_loader},
            weights={"existing": 1},
            task_type="image_vqa_p16",
        )
        pattern_loader = PatternDataloader(
            dataloaders={"image_vqa_p16": multisource_loader},
            pattern=["image_vqa_p16"],
        )
        return pattern_loader, multisource_loader, "existing"

    def batch_occurrences(batch: dict[str, Any]) -> list[tuple[int, int, int]]:
        return list(
            zip(
                batch["physical_worker_id"].tolist(),
                batch["sample_worker_id"].tolist(),
                batch["sample_index"].tolist(),
                strict=True,
            )
        )

    reference, reference_state_owner, state_child_name = build_loader()
    try:
        before_batches = [next(reference) for _ in range(16)]
        before_occurrences = [occurrence for batch in before_batches for occurrence in batch_occurrences(batch)]
        exact_worker_states = reference_state_owner._exact_resume_states[state_child_name]
        assert exact_worker_states is not None
        assert set(exact_worker_states) == {"0", "1", "2", "3"}
        consumed_batches = reference._pending_batch_counts["image_vqa_p16"]
    finally:
        reference.reset()

    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({state_namespace: exact_worker_states}))
    resumed, _, _ = build_loader()
    resumed.set_start_iteration(consumed_batches)
    try:
        after_batches = [next(resumed) for _ in range(16)]
        after_occurrences = [occurrence for batch in after_batches for occurrence in batch_occurrences(batch)]
    finally:
        resumed.reset()

    assert all(
        physical_worker_id == logical_worker_id for physical_worker_id, logical_worker_id, _ in after_occurrences
    )
    before_identities = {(logical_worker_id, sample_index) for _, logical_worker_id, sample_index in before_occurrences}
    after_identities = {(logical_worker_id, sample_index) for _, logical_worker_id, sample_index in after_occurrences}
    assert before_identities.isdisjoint(after_identities)
    for worker_id in range(4):
        before_worker_indices = [
            sample_index for _, logical_worker_id, sample_index in before_occurrences if logical_worker_id == worker_id
        ]
        after_worker_indices = [
            sample_index for _, logical_worker_id, sample_index in after_occurrences if logical_worker_id == worker_id
        ]
        assert before_worker_indices
        assert after_worker_indices
        assert min(after_worker_indices) == max(before_worker_indices) + 1


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("DataLoader timed out after 120 seconds", True),
        ("DataLoader timed out after 60.0 seconds", True),
        ("DataLoader timed out after 1 second.", True),
        ("DataLoader timed out after worker decode stalled for 60 seconds", False),
        ("DataLoader timed out after inf seconds", False),
        ("sample decode failed after 60 seconds", False),
    ],
)
def test_dataloader_timeout_message_fallback_is_narrow(message: str, expected: bool) -> None:
    """Synthetic timeout recognition should accept numeric variants without hiding dataset failures."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import _is_dataloader_timeout

    assert _is_dataloader_timeout(RuntimeError(message)) is expected


def test_dataloader_timeout_recognizes_torch_origin_after_wording_change(monkeypatch: MonkeyPatch) -> None:
    """Parent-side timeout recovery should not depend solely on PyTorch's exception wording."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader

    monkeypatch.setattr(pattern_dataloader, "_TORCH_DATALOADER_MODULE", __name__)

    def _get_data(message: str) -> None:
        raise RuntimeError(message)

    try:
        _get_data("DataLoader wait timeout expired after 60.0 seconds")
    except RuntimeError as error:
        assert pattern_dataloader._is_dataloader_timeout(error)

    try:
        _get_data("Pin memory thread exited unexpectedly")
    except RuntimeError as error:
        assert not pattern_dataloader._is_dataloader_timeout(error)


@pytest.mark.parametrize(
    ("message", "expected_pids"),
    [
        ("DataLoader worker (pid 1234) exited unexpectedly", {1234}),
        ("DataLoader workers (pid(s) 1234, 5678) exited unexpectedly", {1234, 5678}),
        ("DataLoader worker pids: [1234, 5678] exited unexpectedly", {1234, 5678}),
        ("DataLoader worker processes exited unexpectedly", set()),
    ],
)
def test_native_worker_pid_parser_accepts_bounded_pytorch_wording(
    message: str,
    expected_pids: set[int],
) -> None:
    """PID attribution should cover known variants and fail closed without identifiers."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import _worker_pids_from_error

    assert _worker_pids_from_error(RuntimeError(message)) == expected_pids


@pytest.mark.serial
def test_first_worker_spawn_installs_guard_before_real_background_thread_child_exit(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A startup crash must be deferred without passing a blocked mask to the worker."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader

    marker_path = tmp_path / "startup_worker_exit"
    original_iterator_init = torch.utils.data.dataloader._MultiProcessingDataLoaderIter.__init__

    def delayed_iterator_init(iterator: Any, dataloader: torch.utils.data.DataLoader) -> None:
        original_iterator_init(iterator, dataloader)
        deadline = time.monotonic() + 5.0
        while not marker_path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker_path.exists()
        while not pattern_dataloader._sigchld_worker_exit_pending and time.monotonic() < deadline:
            time.sleep(0.01)
        # This assertion runs before DataLoader iterator construction returns.
        # With PyTorch's raising handler still installed, the worker exit would
        # instead interrupt this loop asynchronously.
        assert pattern_dataloader._sigchld_worker_exit_pending

    monkeypatch.setattr(
        torch.utils.data.dataloader._MultiProcessingDataLoaderIter,
        "__init__",
        delayed_iterator_init,
    )
    background_stop = threading.Event()
    background_thread = threading.Thread(target=background_stop.wait, daemon=True)
    child_loader = torch.utils.data.DataLoader(
        [{"data": "sample"}],
        batch_size=1,
        num_workers=1,
        persistent_workers=True,
        multiprocessing_context="fork",
        worker_init_fn=_WorkerInitFails(str(marker_path)),
    )
    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"vqa": child_loader},
        pattern=["vqa"],
        child_worker_failure_retries=1,
    )
    background_thread.start()
    try:
        iterator = loader._build_iterator("vqa")
        loader.iterators["vqa"] = iterator
        worker = getattr(iterator, "_workers")[0]
        deadline = time.monotonic() + 10.0
        while (
            not pattern_dataloader._sigchld_worker_exit_pending or pattern_dataloader._worker_exitcode(worker) is None
        ) and time.monotonic() < deadline:
            time.sleep(0.01)

        assert loader._sigchld_guard_acquired
        assert signal.getsignal(signal.SIGCHLD) is pattern_dataloader._deferred_dataloader_sigchld_handler
        assert pattern_dataloader._sigchld_worker_exit_pending
        assert pattern_dataloader._worker_exitcode(worker) == 1
        assert marker_path.read_text(encoding="utf-8") == "sigchld_blocked=0"
    finally:
        background_stop.set()
        background_thread.join(timeout=2.0)
        loader.shutdown_worker_pools()


def test_native_worker_recovery_accepts_only_bounded_fatal_signals() -> None:
    """Automatic quarantine must not hide operator kills or ordinary worker exceptions."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader

    class FakeWorker:
        pid: int
        exitcode: int

        def __init__(self, pid: int, exitcode: int) -> None:
            self.pid = pid
            self.exitcode = exitcode

        def is_alive(self) -> bool:
            raise AssertionError("Recovery must use the public exitcode property directly.")

    recoverable_signals = (signal.SIGABRT, signal.SIGBUS, signal.SIGILL, signal.SIGSEGV)
    iterator = SimpleNamespace(
        _workers=[FakeWorker(100 + index, -signal_number) for index, signal_number in enumerate(recoverable_signals)]
    )

    assert pattern_dataloader._recoverable_failed_worker_ids(iterator) == [0, 1, 2, 3]
    assert pattern_dataloader._unrecoverable_failed_workers(iterator) == []

    unsafe_iterator = SimpleNamespace(
        _workers=[
            FakeWorker(200, -signal.SIGKILL),
            FakeWorker(201, 1),
        ]
    )
    assert pattern_dataloader._recoverable_failed_worker_ids(unsafe_iterator) == []
    assert pattern_dataloader._unrecoverable_failed_workers(unsafe_iterator) == [
        (0, 200, -signal.SIGKILL),
        (1, 201, 1),
    ]


def test_mixed_native_worker_failure_fails_closed_during_central_scan() -> None:
    """An unsafe exit in one pool must take precedence over a recoverable sibling exit."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class FakeWorker:
        pid: int
        exitcode: int

        def __init__(self, pid: int, exitcode: int) -> None:
            self.pid = pid
            self.exitcode = exitcode

    class DeadIterator:
        _workers: list[FakeWorker]
        shutdown: bool

        def __init__(self) -> None:
            self._workers = [
                FakeWorker(401, -signal.SIGSEGV),
                FakeWorker(402, -signal.SIGKILL),
            ]
            self.shutdown = False

        def _shutdown_workers(self) -> None:
            self.shutdown = True

    class FakeDataLoader:
        batch_size: int = 1
        num_workers: int = 2
        timeout: float = 100.0

        def __init__(self) -> None:
            self.dataset: list[dict[str, str]] = [{"data": "sample"}]

    loader = PatternDataloader(
        dataloaders={"vqa": FakeDataLoader()},
        pattern=["vqa"],
        child_worker_failure_retries=2,
        child_worker_failure_quarantine_outputs=64,
    )
    dead_iterator = DeadIterator()
    loader.iterators["vqa"] = dead_iterator

    with pytest.raises(RuntimeError, match="unsafe to quarantine automatically"):
        loader._recover_dead_worker_pools()

    assert dead_iterator.shutdown
    assert loader.iterators["vqa"] is None
    assert loader._worker_failure_recovery_counts["vqa"] == 0
    assert loader._worker_failure_pending_skips["vqa"] == {}


def test_mixed_native_worker_failure_fails_closed_during_direct_poll(monkeypatch: MonkeyPatch) -> None:
    """A direct liveness error must not recover a pool containing an unsafe exit."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader

    class FakeWorker:
        pid: int
        exitcode: int

        def __init__(self, pid: int, exitcode: int) -> None:
            self.pid = pid
            self.exitcode = exitcode

    class DeadIterator:
        _workers: list[FakeWorker]
        _timeout: float
        shutdown: bool

        def __init__(self) -> None:
            self._workers = [
                FakeWorker(403, -signal.SIGSEGV),
                FakeWorker(404, -signal.SIGKILL),
            ]
            self._timeout = 100.0
            self.shutdown = False

        def __iter__(self) -> Iterator[dict[str, str]]:
            return self

        def __next__(self) -> dict[str, str]:
            raise RuntimeError("DataLoader worker (pid(s) 403, 404) exited unexpectedly")

        def _shutdown_workers(self) -> None:
            self.shutdown = True

    class FakeDataLoader:
        batch_size: int = 1
        num_workers: int = 2
        timeout: float = 100.0

        def __init__(self) -> None:
            self.dataset: list[dict[str, str]] = [{"data": "sample"}]

    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"vqa": FakeDataLoader()},
        pattern=["vqa"],
        child_worker_failure_retries=2,
        child_worker_failure_quarantine_outputs=64,
    )
    dead_iterator = DeadIterator()
    loader.iterators["vqa"] = dead_iterator
    monkeypatch.setattr(pattern_dataloader, "_sigchld_worker_exit_pending", False)

    with pytest.raises(RuntimeError, match="unsafe to quarantine automatically"):
        loader._next_child_batch("vqa")

    assert dead_iterator.shutdown
    assert loader.iterators["vqa"] is None
    assert loader._worker_failure_recovery_counts["vqa"] == 0
    assert loader._worker_failure_pending_skips["vqa"] == {}


@pytest.mark.serial
def test_iterator_shutdown_attributes_pending_pool_when_displaced_handler_has_no_failure(
    monkeypatch: MonkeyPatch,
) -> None:
    """A pool must remain owned until an empty private-handler drain is centrally scanned."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader

    class DeadWorker:
        pid: int = 301
        exitcode: int = -signal.SIGSEGV

    class DeadIterator:
        _workers: list[DeadWorker] = [DeadWorker()]
        shutdown: bool = False

        def _shutdown_workers(self) -> None:
            self.shutdown = True

    class FakeDataLoader:
        batch_size: int = 1
        num_workers: int = 1

        def __init__(self) -> None:
            self.dataset: list[dict[str, str]] = [{"data": "sample"}]

    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"vqa": FakeDataLoader()},
        pattern=["vqa"],
        child_worker_failure_retries=2,
    )
    dead_iterator = DeadIterator()
    loader.iterators["vqa"] = dead_iterator
    original_previous_handler = pattern_dataloader._sigchld_guard_previous_handler
    monkeypatch.setattr(pattern_dataloader, "_error_if_any_worker_fails", lambda: None)
    pattern_dataloader._sigchld_guard_previous_handler = signal.SIG_DFL
    pattern_dataloader._sigchld_worker_exit_pending = True
    try:
        with pattern_dataloader._safe_dataloader_fetch_boundary():
            with pytest.raises(pattern_dataloader._DeferredWorkerFailurePollTimeout):
                loader._shutdown_task_iterator("vqa")
        assert not dead_iterator.shutdown
        loader._shutdown_task_iterator("vqa")
    finally:
        pattern_dataloader._sigchld_guard_previous_handler = original_previous_handler
        pattern_dataloader._sigchld_worker_exit_pending = False
        loader.shutdown_worker_pools()

    assert dead_iterator.shutdown
    assert loader._worker_failure_recovery_counts["vqa"] == 1


@pytest.mark.serial
def test_second_sigchld_during_recovery_does_not_charge_the_same_pool_twice(monkeypatch: MonkeyPatch) -> None:
    """A newly delivered latch must survive the current non-reentrant recovery pass."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader
    from cosmos_framework.data.tokenizer.visual.distributors import NO_REPLACE_STATE_NAMESPACE_ATTR

    class DeadWorker:
        pid: int = 302
        exitcode: int = -signal.SIGSEGV

    class DeadIterator:
        _workers: list[DeadWorker] = [DeadWorker()]

        def _shutdown_workers(self) -> None:
            return

    class FakeDataLoader:
        batch_size: int = 1
        in_order: bool = False
        num_workers: int = 1

        def __init__(self) -> None:
            self.dataset: SimpleNamespace = SimpleNamespace(config=SimpleNamespace(no_replace_resumable_shuffle=True))
            setattr(self.dataset, NO_REPLACE_STATE_NAMESPACE_ATTR, "non_reentrant_recovery")

    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"vqa": FakeDataLoader()},
        pattern=["vqa"],
        child_worker_failure_retries=2,
        child_worker_failure_quarantine_outputs=64,
    )
    loader.iterators["vqa"] = DeadIterator()
    loader._live_returned_batches["vqa"] = 1
    loader._exact_resume_states["vqa"] = {"0": {"sample_offset": 1}}
    original_previous_handler = pattern_dataloader._sigchld_guard_previous_handler
    original_shutdown = loader._shutdown_task_iterator
    second_signal_delivered = False

    def relatch_once_then_shutdown(child_name: str, *, preserve_pending_failure: bool = True) -> None:
        nonlocal second_signal_delivered
        if not second_signal_delivered:
            second_signal_delivered = True
            pattern_dataloader._deferred_dataloader_sigchld_handler(signal.SIGCHLD, None)
        original_shutdown(child_name, preserve_pending_failure=preserve_pending_failure)

    monkeypatch.setattr(pattern_dataloader, "_error_if_any_worker_fails", lambda: None)
    monkeypatch.setattr(loader, "_shutdown_task_iterator", relatch_once_then_shutdown)
    pattern_dataloader._sigchld_guard_previous_handler = signal.SIG_DFL
    pattern_dataloader._sigchld_worker_exit_pending = True
    try:
        assert loader._recover_pending_worker_failures() == {302}
        assert loader._worker_failure_recovery_counts["vqa"] == 1
        assert loader._worker_failure_pending_skips["vqa"] == {0: 64}
        assert pattern_dataloader._sigchld_worker_exit_pending

        assert loader._recover_pending_worker_failures() == set()
        assert loader._worker_failure_recovery_counts["vqa"] == 1
        assert loader._worker_failure_pending_skips["vqa"] == {0: 64}
        assert not pattern_dataloader._sigchld_worker_exit_pending
    finally:
        pattern_dataloader._sigchld_guard_previous_handler = original_previous_handler
        pattern_dataloader._sigchld_worker_exit_pending = False
        pattern_dataloader._sigchld_recovery_in_progress = False
        loader.shutdown_worker_pools()


@pytest.mark.serial
def test_late_sigchld_during_direct_recovery_does_not_charge_the_same_pool_twice(
    monkeypatch: MonkeyPatch,
) -> None:
    """Direct liveness recovery must close its classified pool without recursive attribution."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader
    from cosmos_framework.data.tokenizer.visual.distributors import NO_REPLACE_STATE_NAMESPACE_ATTR

    class DeadWorker:
        pid: int = 303
        exitcode: int = -signal.SIGSEGV

    class DeadIterator:
        _workers: list[DeadWorker] = [DeadWorker()]

        def _shutdown_workers(self) -> None:
            return

    class FakeDataLoader:
        batch_size: int = 1
        in_order: bool = False
        num_workers: int = 1

        def __init__(self) -> None:
            self.dataset: SimpleNamespace = SimpleNamespace(config=SimpleNamespace(no_replace_resumable_shuffle=True))
            setattr(self.dataset, NO_REPLACE_STATE_NAMESPACE_ATTR, "direct_non_reentrant_recovery")

    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"vqa": FakeDataLoader()},
        pattern=["vqa"],
        child_worker_failure_retries=2,
        child_worker_failure_quarantine_outputs=64,
    )
    loader.iterators["vqa"] = DeadIterator()
    loader._live_returned_batches["vqa"] = 1
    loader._exact_resume_states["vqa"] = {"0": {"sample_offset": 1}}
    original_previous_handler = pattern_dataloader._sigchld_guard_previous_handler
    original_shutdown = loader._shutdown_task_iterator
    shutdown_preservation_modes: list[bool] = []
    late_signal_delivered = False

    def relatch_once_then_shutdown(child_name: str, *, preserve_pending_failure: bool = True) -> None:
        nonlocal late_signal_delivered
        assert not pattern_dataloader._sigchld_recovery_in_progress
        shutdown_preservation_modes.append(preserve_pending_failure)
        if not late_signal_delivered:
            late_signal_delivered = True
            pattern_dataloader._deferred_dataloader_sigchld_handler(signal.SIGCHLD, None)
        original_shutdown(child_name, preserve_pending_failure=preserve_pending_failure)

    monkeypatch.setattr(pattern_dataloader, "_error_if_any_worker_fails", lambda: None)
    monkeypatch.setattr(loader, "_shutdown_task_iterator", relatch_once_then_shutdown)
    pattern_dataloader._sigchld_guard_previous_handler = signal.SIG_DFL
    pattern_dataloader._sigchld_worker_exit_pending = False
    pattern_dataloader._sigchld_recovery_in_progress = False
    try:
        loader._recover_native_worker_failure("vqa", [0])

        assert shutdown_preservation_modes == [False]
        assert loader._worker_failure_recovery_counts["vqa"] == 1
        assert loader._worker_failure_pending_skips["vqa"] == {0: 64}
        assert pattern_dataloader._sigchld_worker_exit_pending

        assert loader._recover_pending_worker_failures() == set()
        assert loader._worker_failure_recovery_counts["vqa"] == 1
        assert loader._worker_failure_pending_skips["vqa"] == {0: 64}
        assert not pattern_dataloader._sigchld_worker_exit_pending
    finally:
        pattern_dataloader._sigchld_guard_previous_handler = original_previous_handler
        pattern_dataloader._sigchld_worker_exit_pending = False
        pattern_dataloader._sigchld_recovery_in_progress = False
        loader.shutdown_worker_pools()


def test_native_worker_recovery_budget_persists_after_quarantine_acknowledgement() -> None:
    """Successful rebuilt batches must not replenish the bounded stream retry budget."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class DeadWorker:
        exitcode: int = -signal.SIGSEGV

        def __init__(self, pid: int) -> None:
            self.pid: int = pid

        def is_alive(self) -> bool:
            raise AssertionError("Native recovery diagnostics must not call is_alive().")

    class DeadIterator:
        def __init__(self, pid: int) -> None:
            self._workers: list[DeadWorker] = [DeadWorker(pid)]
            self._rcvd_idx: int = 0
            self._task_info: dict[int, tuple[int]] = {0: (0,)}

        def _shutdown_workers(self) -> None:
            return

    class FakeDataLoader:
        batch_size: int = 1
        num_workers: int = 1

        def __init__(self) -> None:
            self.dataset: list[dict[str, str]] = [{"data": "sample"}]

    loader = PatternDataloader(
        dataloaders={"vqa": FakeDataLoader()},
        pattern=["vqa"],
        child_worker_failure_retries=2,
    )
    for recovery_number in (1, 2):
        loader.iterators["vqa"] = DeadIterator(400 + recovery_number)
        loader._recover_native_worker_failure("vqa", [0])
        loader._acknowledge_native_worker_recovery("vqa", {})
        assert loader._worker_failure_recovery_counts["vqa"] == recovery_number

    loader.iterators["vqa"] = DeadIterator(403)
    with pytest.raises(RuntimeError, match="recovery exhausted after 2/2 rebuilds"):
        loader._recover_native_worker_failure("vqa", [0])

    loader.reset()
    assert loader._worker_failure_recovery_counts["vqa"] == 0


def test_native_worker_recovery_fails_closed_without_an_exact_cursor() -> None:
    """A crash before cursor capture must not silently restart from an aggregate offset."""
    from cosmos_framework.data.tokenizer.visual.distributors import NO_REPLACE_STATE_NAMESPACE_ATTR
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class FakeWorker:
        pid = 300
        exitcode = -signal.SIGSEGV

        def is_alive(self) -> bool:
            return False

    class FakeIterator:
        _workers = [FakeWorker()]
        shutdown = False

        def _shutdown_workers(self) -> None:
            self.shutdown = True

    class FakeDataLoader:
        batch_size = 1
        num_workers = 1
        in_order = False

        def __init__(self) -> None:
            self.dataset = SimpleNamespace(
                config=SimpleNamespace(no_replace_resumable_shuffle=True),
            )
            setattr(self.dataset, NO_REPLACE_STATE_NAMESPACE_ATTR, "exact_stream")

    child_loader = FakeDataLoader()
    loader = PatternDataloader(
        dataloaders={"vqa": child_loader},
        pattern=["vqa"],
        child_worker_failure_retries=2,
        child_worker_failure_quarantine_outputs=64,
    )
    failed_iterator = FakeIterator()
    loader.iterators["vqa"] = failed_iterator

    with pytest.raises(RuntimeError, match="no last-returned exact cursor"):
        loader._recover_native_worker_failure("vqa", [0])

    assert failed_iterator.shutdown is True
    assert loader.iterators["vqa"] is None


def test_pattern_dataloader_rebuilds_a_real_timed_out_worker_pool(tmp_path: Path) -> None:
    """Exercise PyTorch's actual timeout exception and private worker teardown path."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    child_loader = torch.utils.data.DataLoader(
        _FirstWorkerPoolHangsDataset(
            marker_path=str(tmp_path / "first_worker_pool_started"),
            first_pool_delay_seconds=2.0,
        ),
        batch_size=1,
        num_workers=1,
        prefetch_factor=1,
        persistent_workers=True,
        multiprocessing_context="fork",
        timeout=1.0,
    )
    loader = PatternDataloader(
        dataloaders={"vqa": child_loader},
        pattern=["vqa"],
        child_timeout_retries=1,
        child_timeout_recovery_timeout_seconds=3,
    )

    recovered_batch = next(loader)
    recovered_iterator = loader.iterators["vqa"]

    assert recovered_batch["data"] == ["sample_0"]
    assert recovered_iterator is not None
    assert getattr(recovered_iterator, "_timeout") == 1.0
    assert child_loader.timeout == 1.0
    recovered_workers = list(getattr(recovered_iterator, "_workers"))
    loader.reset()
    assert all(not worker.is_alive() for worker in recovered_workers)


@pytest.mark.serial
def test_pattern_dataloader_worker_poll_preserves_healthy_steady_timeout(monkeypatch: MonkeyPatch) -> None:
    """Five-second liveness polls must not rebuild a healthy fetch allowed nine seconds."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader

    now = 100.0
    polls: list[float] = []

    class HealthyIterator:
        _timeout: float = 9.0
        _workers: list[Any] = [SimpleNamespace(pid=9123, exitcode=None, is_alive=lambda: True)]

        def __iter__(self) -> "HealthyIterator":
            return self

        def __next__(self) -> dict[str, list[str]]:
            nonlocal now
            polls.append(self._timeout)
            if len(polls) == 1:
                now += self._timeout
                raise RuntimeError(f"DataLoader timed out after {self._timeout} seconds")
            now += 1.0
            return {"data": ["sample_0"]}

        def _shutdown_workers(self) -> None:
            return

    class HealthyLoader:
        batch_size: int = 1
        num_workers: int = 1
        timeout: float = 9.0
        dataset: list[str] = ["sample_0"]

        def __iter__(self) -> HealthyIterator:
            return HealthyIterator()

    monkeypatch.setattr(pattern_dataloader, "time", SimpleNamespace(monotonic=lambda: now))
    child_loader = HealthyLoader()
    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"vqa": child_loader},
        pattern=["vqa"],
        child_worker_failure_retries=2,
    )
    try:
        batch = next(loader)

        assert batch["data"] == ["sample_0"]
        assert polls == [5.0, 4.0]
        assert now == 106.0
        assert loader.iterators["vqa"]._timeout == 9.0
        assert loader._worker_failure_recovery_counts["vqa"] == 0
    finally:
        loader.shutdown_worker_pools()


@pytest.mark.serial
def test_pattern_dataloader_defers_and_recovers_a_real_worker_sigsegv(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A native worker crash must not interrupt compute and must skip its replay region."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader

    PatternDataloader = pattern_dataloader.PatternDataloader

    stream_name = "native_worker_sigsegv"
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({stream_name: {}}))
    child_loader = torch.utils.data.DataLoader(
        _FirstWorkerPoolSegfaultsExactDataset(
            marker_path=str(tmp_path / "first_worker_pool_crashed"),
            state_namespace=stream_name,
            topology_fingerprint="one_worker",
        ),
        batch_size=1,
        num_workers=1,
        prefetch_factor=1,
        persistent_workers=True,
        multiprocessing_context="fork",
        timeout=10.0,
        in_order=False,
        collate_fn=_collate_exact_resume_samples,
    )
    loader = PatternDataloader(
        dataloaders={"vqa": child_loader},
        pattern=["vqa"],
        child_timeout_recovery_timeout_seconds=10.0,
        child_worker_failure_retries=2,
        child_worker_failure_quarantine_outputs=64,
    )

    recovered_workers: list[Any] = []
    guarded_previous_handler: Any = None
    try:
        first_batch = next(loader)
        guarded_previous_handler = pattern_dataloader._sigchld_guard_previous_handler
        assert callable(guarded_previous_handler)
        assert signal.getsignal(signal.SIGCHLD) is pattern_dataloader._deferred_dataloader_sigchld_handler
        first_iterator = loader.iterators["vqa"]
        assert first_iterator is not None
        first_workers = list(getattr(first_iterator, "_workers"))
        time.sleep(0.75)

        recovered_batch = next(loader)
        recovered_iterator = loader.iterators["vqa"]
        assert recovered_iterator is not None
        recovered_workers = list(getattr(recovered_iterator, "_workers"))

        assert first_batch["sample_index"].tolist() == [1]
        assert recovered_batch["sample_index"].tolist() == [66]
        assert loader._worker_failure_recovery_counts["vqa"] == 1
        assert loader._worker_failure_pending_skips["vqa"] == {}
    finally:
        loader.reset()

    assert all(not worker.is_alive() for worker in recovered_workers)
    assert signal.getsignal(signal.SIGCHLD) is guarded_previous_handler


@pytest.mark.serial
def test_pattern_dataloader_recovers_a_sibling_pool_crash_during_nested_fetch() -> None:
    """A sibling SIGCHLD must be attributed centrally while a nested pool fetches."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader
    from cosmos_framework.data.tokenizer.visual.distributors import NO_REPLACE_STATE_NAMESPACE_ATTR

    class DeadWorker:
        pid: int = 8123
        exitcode: int = -signal.SIGSEGV

        def is_alive(self) -> bool:
            return False

    class DeadIterator:
        _workers: list[DeadWorker] = [DeadWorker()]
        shutdown: bool = False

        def __iter__(self) -> "DeadIterator":
            return self

        def __next__(self) -> dict[str, str]:
            raise RuntimeError("The failed iterator must be rebuilt before reuse.")

        def _shutdown_workers(self) -> None:
            self.shutdown = True

    class RecoverableLoader:
        batch_size: int = 1
        in_order: bool = False
        num_workers: int = 1

        def __init__(self) -> None:
            self.dataset: SimpleNamespace = SimpleNamespace(config=SimpleNamespace(no_replace_resumable_shuffle=True))
            setattr(self.dataset, NO_REPLACE_STATE_NAMESPACE_ATTR, "cross_pool_failure")
            self._iterator: DeadIterator | None = None

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(())

    class CrossPoolFailureIterator:
        def __init__(self) -> None:
            self.fetch_count: int = 0

        def __iter__(self) -> "CrossPoolFailureIterator":
            return self

        def __next__(self) -> dict[str, str]:
            self.fetch_count += 1
            if self.fetch_count == 1:
                pattern_dataloader._sigchld_worker_exit_pending = True
                raise RuntimeError("DataLoader worker (pid 8123) exited unexpectedly")
            return {"data": "healthy_batch"}

    class HealthyLoader:
        batch_size: int = 1
        num_workers: int = 0

        def __init__(self) -> None:
            self.dataset: list[dict[str, str]] = [{"data": "healthy_batch"}]
            self.iterator: CrossPoolFailureIterator = CrossPoolFailureIterator()

        def __iter__(self) -> CrossPoolFailureIterator:
            return self.iterator

    crashing_loader = RecoverableLoader()
    healthy_leaf_loader = HealthyLoader()
    healthy_nested_loader = pattern_dataloader.MultiSourceTaskDataloader(
        dataloaders={"healthy": healthy_leaf_loader},
        weights={"healthy": 1},
        task_type="caption",
    )
    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"vqa": crashing_loader, "caption": healthy_nested_loader},
        pattern=["caption"],
        child_timeout_recovery_timeout_seconds=10.0,
        child_worker_failure_retries=2,
        child_worker_failure_quarantine_outputs=64,
    )
    dead_iterator = DeadIterator()
    crashing_loader._iterator = dead_iterator
    loader.iterators["vqa"] = dead_iterator
    loader._child_iterator_built_once.add("vqa")
    loader._live_returned_batches["vqa"] = 1
    loader._exact_resume_states["vqa"] = {"0": {"sample_offset": 1}}
    try:
        healthy_batch = next(loader)
        assert healthy_batch["data"] == "healthy_batch"
        assert dead_iterator.shutdown is True
        assert loader.iterators["vqa"] is None
        assert loader._worker_failure_recovery_counts["vqa"] == 1
        assert loader._worker_failure_pending_skips["vqa"] == {0: 64}
        assert healthy_leaf_loader.iterator.fetch_count == 2
    finally:
        pattern_dataloader._sigchld_worker_exit_pending = False
        loader.shutdown_worker_pools()


@pytest.mark.serial
def test_pattern_dataloader_latches_sibling_sigchld_after_healthy_batch_dequeue() -> None:
    """SIGCHLD after a healthy dequeue must commit that batch without retrying its iterator."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader
    from cosmos_framework.data.tokenizer.visual.distributors import NO_REPLACE_STATE_NAMESPACE_ATTR

    class DeadWorker:
        pid: int = 8124
        exitcode: int = -signal.SIGSEGV

        def is_alive(self) -> bool:
            return False

    class DeadIterator:
        _workers: list[DeadWorker] = [DeadWorker()]
        shutdown: bool = False

        def _shutdown_workers(self) -> None:
            self.shutdown = True

    class RecoverableLoader:
        batch_size: int = 1
        in_order: bool = False
        num_workers: int = 1

        def __init__(self) -> None:
            self.dataset: SimpleNamespace = SimpleNamespace(config=SimpleNamespace(no_replace_resumable_shuffle=True))
            setattr(self.dataset, NO_REPLACE_STATE_NAMESPACE_ATTR, "transactional_cross_pool_failure")
            self._iterator: DeadIterator | None = None

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(())

    class HealthyIterator:
        def __init__(self) -> None:
            self.fetch_count: int = 0
            self.fetch_in_progress: bool = False

        def __iter__(self) -> "HealthyIterator":
            return self

        def __next__(self) -> dict[str, str]:
            self.fetch_count += 1
            self.fetch_in_progress = True
            try:
                if self.fetch_count == 1:
                    pattern_dataloader._deferred_dataloader_sigchld_handler(signal.SIGCHLD, None)
            finally:
                self.fetch_in_progress = False
            return {"data": f"healthy_batch_{self.fetch_count}"}

    class HealthyLoader:
        batch_size: int = 1
        num_workers: int = 0

        def __init__(self) -> None:
            self.dataset: list[dict[str, str]] = [{"data": "healthy_batch"}]
            self.iterator: HealthyIterator = HealthyIterator()

        def __iter__(self) -> HealthyIterator:
            return self.iterator

    crashing_loader = RecoverableLoader()
    healthy_leaf_loader = HealthyLoader()
    healthy_nested_loader = pattern_dataloader.MultiSourceTaskDataloader(
        dataloaders={"healthy": healthy_leaf_loader},
        weights={"healthy": 1},
        task_type="caption",
    )
    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"vqa": crashing_loader, "caption": healthy_nested_loader},
        pattern=["caption"],
        child_worker_failure_retries=2,
        child_worker_failure_quarantine_outputs=64,
    )
    dead_iterator = DeadIterator()
    crashing_loader._iterator = dead_iterator
    loader.iterators["vqa"] = dead_iterator
    loader._child_iterator_built_once.add("vqa")
    loader._live_returned_batches["vqa"] = 1
    loader._exact_resume_states["vqa"] = {"0": {"sample_offset": 1}}
    original_previous_handler = pattern_dataloader._sigchld_guard_previous_handler
    displaced_handler_calls = 0

    def displaced_handler_runs_only_after_fetch(_signal_number: int, _frame: Any) -> None:
        nonlocal displaced_handler_calls
        assert healthy_leaf_loader.iterator.fetch_in_progress is False
        displaced_handler_calls += 1

    pattern_dataloader._sigchld_guard_previous_handler = displaced_handler_runs_only_after_fetch
    try:
        first_batch = next(loader)
        second_batch = next(loader)

        assert first_batch["data"] == "healthy_batch_1"
        assert second_batch["data"] == "healthy_batch_2"
        assert healthy_leaf_loader.iterator.fetch_count == 2
        assert healthy_nested_loader._occurrence == 2
        assert displaced_handler_calls == 1
        assert dead_iterator.shutdown is True
        assert loader._worker_failure_pending_skips["vqa"] == {0: 64}
    finally:
        pattern_dataloader._sigchld_guard_previous_handler = original_previous_handler
        pattern_dataloader._sigchld_worker_exit_pending = False
        loader.shutdown_worker_pools()


@pytest.mark.serial
@pytest.mark.parametrize(
    ("current_error", "expected_message"),
    [
        (RuntimeError("caption sample decode failed"), "caption sample decode failed"),
        (RuntimeError("DataLoader worker (pid 9999) exited unexpectedly"), "unknown_worker_pids=[9999]"),
    ],
    ids=["ordinary-current-error", "unknown-worker-pid"],
)
def test_pattern_dataloader_does_not_hide_unassociated_error_after_sibling_recovery(
    current_error: RuntimeError,
    expected_message: str,
) -> None:
    """Recovering one known pool must not suppress a separate current-fetch error."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader
    from cosmos_framework.data.tokenizer.visual.distributors import NO_REPLACE_STATE_NAMESPACE_ATTR

    class DeadWorker:
        pid: int = 8125
        exitcode: int = -signal.SIGSEGV

        def is_alive(self) -> bool:
            return False

    class DeadIterator:
        _workers: list[DeadWorker] = [DeadWorker()]

        def _shutdown_workers(self) -> None:
            return

    class RecoverableLoader:
        batch_size: int = 1
        in_order: bool = False
        num_workers: int = 1

        def __init__(self) -> None:
            self.dataset: SimpleNamespace = SimpleNamespace(config=SimpleNamespace(no_replace_resumable_shuffle=True))
            setattr(self.dataset, NO_REPLACE_STATE_NAMESPACE_ATTR, "unassociated_cross_pool_failure")
            self._iterator: DeadIterator | None = None

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(())

    class FailingIterator:
        def __iter__(self) -> "FailingIterator":
            return self

        def __next__(self) -> dict[str, str]:
            pattern_dataloader._sigchld_worker_exit_pending = True
            raise current_error

    class FailingLoader:
        batch_size: int = 1
        num_workers: int = 0

        def __init__(self) -> None:
            self.dataset: list[dict[str, str]] = []
            self.iterator: FailingIterator = FailingIterator()

        def __iter__(self) -> FailingIterator:
            return self.iterator

    crashing_loader = RecoverableLoader()
    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"vqa": crashing_loader, "caption": FailingLoader()},
        pattern=["caption"],
        child_worker_failure_retries=2,
        child_worker_failure_quarantine_outputs=64,
    )
    dead_iterator = DeadIterator()
    crashing_loader._iterator = dead_iterator
    loader.iterators["vqa"] = dead_iterator
    loader._child_iterator_built_once.add("vqa")
    loader._live_returned_batches["vqa"] = 1
    loader._exact_resume_states["vqa"] = {"0": {"sample_offset": 1}}
    try:
        with pytest.raises(RuntimeError, match=re.escape(expected_message)):
            next(loader)
    finally:
        pattern_dataloader._sigchld_worker_exit_pending = False
        loader.shutdown_worker_pools()


def test_pattern_dataloader_nested_pattern_selection_commits_after_fetch() -> None:
    """A propagated child failure must not advance a nested deterministic pattern."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class FailOnceIterator:
        def __init__(self) -> None:
            self.fetch_count: int = 0

        def __iter__(self) -> "FailOnceIterator":
            return self

        def __next__(self) -> dict[str, str]:
            self.fetch_count += 1
            if self.fetch_count == 1:
                raise RuntimeError("propagated fetch failure")
            return {"data": "task_a"}

    class Loader:
        batch_size: int = 1
        num_workers: int = 0

        def __init__(self, iterator: Iterator[dict[str, str]]) -> None:
            self.dataset: list[dict[str, str]] = []
            self.iterator: Iterator[dict[str, str]] = iterator

        def __iter__(self) -> Iterator[dict[str, str]]:
            return self.iterator

    failing_iterator = FailOnceIterator()
    loader = PatternDataloader(
        dataloaders={"a": Loader(failing_iterator), "b": Loader(iter([{"data": "task_b"}]))},
        pattern=["a", "b"],
    )

    with pytest.raises(RuntimeError, match="propagated fetch failure"):
        next(loader)

    recovered_batch = next(loader)
    assert recovered_batch["data"] == "task_a"
    assert recovered_batch["task_type"] == "a"
    assert loader.pattern_idx == 1


def test_ratio_dataloader_nested_random_selection_commits_after_fetch() -> None:
    """A propagated child failure must reuse a ratio loader's pending task choice."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import RatioDataloader

    class FailOnceIterator:
        def __init__(self) -> None:
            self.fetch_count: int = 0

        def __iter__(self) -> "FailOnceIterator":
            return self

        def __next__(self) -> dict[str, str]:
            self.fetch_count += 1
            if self.fetch_count == 1:
                raise RuntimeError("propagated ratio fetch failure")
            return {"data": "task_a"}

    class Loader:
        batch_size: int = 1
        num_workers: int = 0

        def __init__(self, iterator: Iterator[dict[str, str]]) -> None:
            self.dataset: list[dict[str, str]] = []
            self.iterator: Iterator[dict[str, str]] = iterator

        def __iter__(self) -> Iterator[dict[str, str]]:
            return self.iterator

    class TaskSelector:
        def __init__(self) -> None:
            self.calls: int = 0

        def choices(self, _task_names: list[str], _probabilities: list[float]) -> list[str]:
            self.calls += 1
            return ["a" if self.calls == 1 else "b"]

    failing_iterator = FailOnceIterator()
    loader = RatioDataloader(
        dataloaders={"a": Loader(failing_iterator), "b": Loader(iter([{"data": "task_b"}]))},
        ratios={"a": 0.5, "b": 0.5},
        seed=42,
    )
    task_selector = TaskSelector()
    loader._rng = task_selector

    with pytest.raises(RuntimeError, match="propagated ratio fetch failure"):
        next(loader)

    recovered_batch = next(loader)
    assert recovered_batch["data"] == "task_a"
    assert recovered_batch["task_type"] == "a"
    assert task_selector.calls == 1


@pytest.mark.serial
def test_pattern_dataloader_real_four_worker_bounded_shuffle_recovery_is_sample_exact(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A timed-out production-shaped loader must resume at the exact next shuffled rows."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetConfig, DatasetInfo
    from cosmos_framework.data.tokenizer.visual.distributors import NoReplaceShardlistBasic
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader
    from cosmos_framework.data.tokenizer.visual.webdataset_runtime import Dataset

    stream_name = "s4_vlm_real_loader"
    tar_names = [f"shard_{index:02d}.tar" for index in range(4)]
    samples_per_tar = 12
    shard_dir = tmp_path / "txt"
    shard_dir.mkdir()
    for tar_name in tar_names:
        _write_local_text_tar(shard_dir / tar_name, sample_count=samples_per_tar)
    wdinfo_path = tmp_path / "wdinfo.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": str(tmp_path),
                "data_list": tar_names,
                "data_list_key_count": [samples_per_tar] * len(tar_names),
                "total_key_count": samples_per_tar * len(tar_names),
                "chunk_size": samples_per_tar,
            }
        ),
        encoding="utf-8",
    )
    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(enabled=False),
        wdinfo=[str(wdinfo_path)],
        source="local_recovery_test",
    )
    shuffle_buffer_size = 100
    resume_output_offset = 97

    def build_dataset(*, inject_timeout: bool) -> tuple[torch.utils.data.IterableDataset, str]:
        distributor = NoReplaceShardlistBasic(
            shuffle=False,
            is_infinite_loader=True,
            state_namespace=stream_name,
        )
        config = DatasetConfig(
            keys=["txt"],
            buffer_size=shuffle_buffer_size,
            dataset_info=[dataset_info],
            distributor=distributor,
            decoders=[],
            augmentation={},
        )
        config.detshuffle = True
        config.no_replace_resumable_shuffle = True
        dataset = Dataset(config).build_dataset()
        if inject_timeout:
            dataset.append(
                _HangFirstBoundedShuffleWorkerPool(
                    worker_zero_batch_ready_path=str(tmp_path / "logical_worker_zero_batch_ready"),
                    marker_path=str(tmp_path / "logical_worker_one_hung"),
                    first_pool_delay_seconds=2.0,
                )
            )
        topology_fingerprint = distributor._topology_fingerprint(world_size=1, num_workers=4)
        return dataset, topology_fingerprint

    def build_loader(*, inject_timeout: bool) -> tuple[torch.utils.data.DataLoader, str]:
        dataset, topology_fingerprint = build_dataset(inject_timeout=inject_timeout)
        return (
            torch.utils.data.DataLoader(
                dataset,
                batch_size=4,
                num_workers=4,
                prefetch_factor=3,
                persistent_workers=True,
                multiprocessing_context="fork",
                timeout=1.0 if inject_timeout else 0,
                collate_fn=_collate_exact_resume_samples,
            ),
            topology_fingerprint,
        )

    def occurrence_metadata(batch: dict[str, Any]) -> list[tuple[object, ...]]:
        """Return every cursor-bearing field needed to prove an exact sample occurrence."""
        metadata_keys = (
            "__url__",
            "__key__",
            "sample_worker_id",
            "sample_epoch",
            "sample_index",
            "sample_resume_anchor_epoch",
            "sample_resume_anchor_index",
            "sample_resume_anchor_sample_offset",
            "sample_stream_name",
            "sample_topology_fingerprint",
        )
        columns: list[list[object]] = []
        for key in metadata_keys:
            values = batch[key]
            columns.append(values.tolist() if isinstance(values, torch.Tensor) else list(values))
        return [tuple(row) for row in zip(*columns, strict=True)]

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.delenv("WDS_START_INDEX", raising=False)
    monkeypatch.delenv("WDS_EPOCH_NUM", raising=False)

    reference_child_loader, topology_fingerprint = build_loader(inject_timeout=False)
    initial_worker_state = {
        str(worker_id): {
            "epoch": 0,
            "anchor_epoch": 0,
            "anchor_index": 0,
            "anchor_sample_offset": 0,
            "sample_offset": resume_output_offset,
            "topology_fingerprint": topology_fingerprint,
        }
        for worker_id in range(4)
    }
    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({stream_name: initial_worker_state}))
    reference = PatternDataloader(
        dataloaders={"image_vqa_p16": reference_child_loader},
        pattern=["image_vqa_p16"],
    )
    expected_batches = [next(reference) for _ in range(5)]
    reference.reset()

    recovering_child_loader, recovering_topology_fingerprint = build_loader(inject_timeout=True)
    assert recovering_topology_fingerprint == topology_fingerprint
    recovering = PatternDataloader(
        dataloaders={"image_vqa_p16": recovering_child_loader},
        pattern=["image_vqa_p16"],
        child_timeout_retries=1,
    )
    actual_batches = [next(recovering)]
    original_iterator = recovering.iterators["image_vqa_p16"]
    assert original_iterator is not None
    original_workers = list(getattr(original_iterator, "_workers"))
    actual_batches.append(next(recovering))
    replacement_iterator = recovering.iterators["image_vqa_p16"]
    actual_batches.extend(next(recovering) for _ in range(3))
    recovering.reset()

    expected_worker_batches = [[worker_id] * 4 for worker_id in (0, 1, 2, 3, 0)]
    assert [batch["sample_worker_id"].tolist() for batch in expected_batches] == expected_worker_batches
    assert [batch["sample_worker_id"].tolist() for batch in actual_batches] == expected_worker_batches
    first_batch_anchors = list(
        zip(
            expected_batches[0]["sample_resume_anchor_epoch"].tolist(),
            expected_batches[0]["sample_resume_anchor_index"].tolist(),
            expected_batches[0]["sample_resume_anchor_sample_offset"].tolist(),
            strict=True,
        )
    )
    assert first_batch_anchors[:3] == [first_batch_anchors[0]] * 3
    assert first_batch_anchors[3] != first_batch_anchors[0]
    assert expected_batches[0]["sample_index"].tolist() == [98, 99, 100, 1]
    assert [occurrence_metadata(batch) for batch in actual_batches] == [
        occurrence_metadata(batch) for batch in expected_batches
    ]
    first_worker_zero_occurrences = set(occurrence_metadata(actual_batches[0]))
    resumed_worker_zero_occurrences = set(occurrence_metadata(actual_batches[4]))
    assert first_worker_zero_occurrences.isdisjoint(resumed_worker_zero_occurrences)
    assert replacement_iterator is not original_iterator
    assert all(not worker.is_alive() for worker in original_workers)


def test_pattern_dataloader_recovers_multiworker_batch_from_exact_live_cursor(
    monkeypatch: MonkeyPatch,
) -> None:
    """A replacement VQA pool must restore the returned worker's exact raw-row cursor."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    def exact_batch(worker_id: int, data: str) -> dict[str, object]:
        return {
            "data": data,
            "collate_raw_samples": torch.tensor(4),  # []
            "sample_worker_id": torch.tensor([worker_id] * 4),  # [N]
            "sample_resume_anchor_epoch": torch.tensor([0] * 4),  # [N]
            "sample_resume_anchor_index": torch.tensor([0] * 4),  # [N]
            "sample_resume_anchor_sample_offset": torch.tensor([0] * 4),  # [N]
            "sample_index": torch.tensor([1, 2, 3, 4]),  # [N]
            "sample_stream_name": ["s4_vlm"] * 4,
            "sample_topology_fingerprint": ["topology-v1"] * 4,
        }

    class _ExactIterator:
        def __init__(self, outcomes: list[dict[str, object] | RuntimeError]) -> None:
            self.outcomes = iter(outcomes)
            self.shutdown_calls = 0

        def __iter__(self) -> "_ExactIterator":
            return self

        def __next__(self) -> dict[str, object]:
            outcome = next(self.outcomes)
            if isinstance(outcome, RuntimeError):
                raise outcome
            return outcome

        def _shutdown_workers(self) -> None:
            self.shutdown_calls += 1

    class _ExactLoader:
        batch_size = 4
        num_workers = 4
        timeout = 120

        def __init__(self) -> None:
            self.dataset = SimpleNamespace(
                config=SimpleNamespace(distributor=SimpleNamespace(state_namespace="s4_vlm")),
            )
            self._iterator: _ExactIterator | None = None
            self.iterators: list[_ExactIterator] = []
            self.resume_payloads: list[dict[str, object]] = []
            self.start_indices: list[int] = []

        def __iter__(self) -> _ExactIterator:
            self.start_indices.append(int(os.environ["WDS_START_INDEX"]))
            self.resume_payloads.append(json.loads(os.environ["NSL_STATE_JSON"]))
            if len(self.iterators) == 0:
                outcomes: list[dict[str, object] | RuntimeError] = [
                    exact_batch(0, "sample_0"),
                    RuntimeError("DataLoader timed out after 120 seconds"),
                ]
            else:
                outcomes = [exact_batch(1, "sample_4")]
            iterator = _ExactIterator(outcomes)
            self._iterator = iterator
            self.iterators.append(iterator)
            return iterator

    child_loader = _ExactLoader()
    loader = PatternDataloader(
        dataloaders={"image_vqa_p16": child_loader},
        pattern=["image_vqa_p16"],
        child_timeout_retries=1,
    )
    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({"s4_vlm": {}}))

    first_batch = next(loader)
    recovered_batch = next(loader)

    assert first_batch["data"] == "sample_0"
    assert recovered_batch["data"] == "sample_4"
    assert child_loader.start_indices == [0, 0]
    replacement_state = child_loader.resume_payloads[1]["s4_vlm"]
    assert isinstance(replacement_state, dict)
    worker_state = replacement_state["0"]
    assert isinstance(worker_state, dict)
    assert worker_state["sample_offset"] == 4
    assert replacement_state["__next_worker_id__"] == 1
    assert child_loader.iterators[0].shutdown_calls == 1
    assert loader._pending_start_indices == {"image_vqa_p16": 8}
    assert loader._pending_batch_counts == {"image_vqa_p16": 2}


def test_pattern_dataloader_recycles_nested_worker_pool_from_exact_live_cursor(
    monkeypatch: MonkeyPatch,
) -> None:
    """Validation recycling must preserve nested no-replace sample identity."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import (
        MultiSourceTaskDataloader,
        PatternDataloader,
    )

    def exact_batch(
        worker_id: int, data: str, sample_start: int, stream_name: str = "nested_stream"
    ) -> dict[str, object]:
        return {
            "data": data,
            "collate_raw_samples": torch.tensor(4),  # []
            "sample_worker_id": torch.tensor([worker_id] * 4),  # [N]
            "sample_resume_anchor_epoch": torch.tensor([0] * 4),  # [N]
            "sample_resume_anchor_index": torch.tensor([0] * 4),  # [N]
            "sample_resume_anchor_sample_offset": torch.tensor([0] * 4),  # [N]
            "sample_index": torch.arange(sample_start, sample_start + 4),  # [N]
            "sample_stream_name": [stream_name] * 4,
            "sample_topology_fingerprint": ["topology-v1"] * 4,
        }

    class _ExactIterator:
        def __init__(self, batch: dict[str, object]) -> None:
            self.batch = batch
            self.returned = False
            self.shutdown_calls = 0

        def __iter__(self) -> "_ExactIterator":
            return self

        def __next__(self) -> dict[str, object]:
            if self.returned:
                raise StopIteration
            self.returned = True
            return self.batch

        def _shutdown_workers(self) -> None:
            self.shutdown_calls += 1

    class _ExactLoader:
        batch_size = 4
        num_workers = 4
        timeout = 100

        def __init__(self, state_namespace: str = "nested_stream") -> None:
            self.dataset = SimpleNamespace(
                config=SimpleNamespace(distributor=SimpleNamespace(state_namespace=state_namespace)),
            )
            self.state_namespace = state_namespace
            self._iterator: _ExactIterator | None = None
            self.iterators: list[_ExactIterator] = []
            self.resume_payloads: list[dict[str, object]] = []

        def __iter__(self) -> _ExactIterator:
            self.resume_payloads.append(json.loads(os.environ["NSL_STATE_JSON"]))
            iterator_index = len(self.iterators)
            iterator = _ExactIterator(
                exact_batch(
                    worker_id=iterator_index,
                    data=f"sample_{iterator_index}",
                    sample_start=iterator_index * 4 + 1,
                    stream_name=self.state_namespace,
                )
            )
            self._iterator = iterator
            self.iterators.append(iterator)
            return iterator

    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({"nested_stream": {}, "retained_stream": {}}))
    child_loader = _ExactLoader()
    retained_child_loader = _ExactLoader(state_namespace="retained_stream")
    nested_loader = MultiSourceTaskDataloader(
        dataloaders={"bucket": child_loader},
        weights={"bucket": 1},
        task_type="image_rec_p16",
    )
    retained_nested_loader = MultiSourceTaskDataloader(
        dataloaders={"bucket": retained_child_loader},
        weights={"bucket": 1},
        task_type="video_rec_p16",
    )
    loader = PatternDataloader(
        dataloaders={
            "image_rec_p16": nested_loader,
            "video_rec_p16": retained_nested_loader,
        },
        pattern=["image_rec_p16", "video_rec_p16"],
        recycle_task_names_before_validation=["image_rec_p16"],
    )
    assert loader.recycle_task_names_before_validation == ("image_rec_p16",)

    first_batch = next(loader)
    retained_batch = next(loader)
    first_iterator = child_loader.iterators[0]
    retained_iterator = retained_child_loader.iterators[0]
    loader.recycle_worker_pools(("image_rec_p16",))
    second_batch = next(loader)

    assert first_batch["data"] == "sample_0"
    assert retained_batch["data"] == "sample_0"
    assert second_batch["data"] == "sample_1"
    assert first_iterator.shutdown_calls == 1
    assert retained_iterator.shutdown_calls == 0
    assert retained_nested_loader.iterators["bucket"] is retained_iterator
    replacement_state = child_loader.resume_payloads[1]["nested_stream"]
    assert isinstance(replacement_state, dict)
    worker_state = replacement_state["0"]
    assert isinstance(worker_state, dict)
    assert worker_state["sample_offset"] == 4
    assert replacement_state["__next_worker_id__"] == 1
    assert loader._pending_batch_counts == {"image_rec_p16": 2, "video_rec_p16": 1}
    assert nested_loader._pending_batch_counts == {"bucket": 2}
    loader.reset()


def test_pattern_dataloader_terminal_shutdown_recurses_without_resume_cursor() -> None:
    """Terminal teardown must close nested workers even when no rebuild cursor exists."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import (
        MultiSourceTaskDataloader,
        PatternDataloader,
    )

    class _FakeIterator:
        def __init__(self) -> None:
            self.returned = False
            self.shutdown_calls = 0

        def __iter__(self) -> "_FakeIterator":
            return self

        def __next__(self) -> dict[str, str]:
            if self.returned:
                raise StopIteration
            self.returned = True
            return {"data": "sample"}

        def _shutdown_workers(self) -> None:
            self.shutdown_calls += 1

    class _FakeLoader:
        batch_size = 4
        num_workers = 4

        def __init__(self) -> None:
            self.dataset = object()
            self._iterator: _FakeIterator | None = None

        def __iter__(self) -> _FakeIterator:
            self._iterator = _FakeIterator()
            return self._iterator

    child_loader = _FakeLoader()
    nested_loader = MultiSourceTaskDataloader(
        dataloaders={"bucket": child_loader},
        weights={"bucket": 1},
        task_type="image_rec_p16",
    )
    loader = PatternDataloader(
        dataloaders={"image_rec_p16": nested_loader},
        pattern=["image_rec_p16"],
    )

    assert next(loader)["data"] == "sample"
    child_iterator = child_loader._iterator
    assert child_iterator is not None

    loader.shutdown_worker_pools()
    loader.shutdown_worker_pools()

    assert child_iterator.shutdown_calls == 1
    assert child_loader._iterator is None
    assert nested_loader.iterators["bucket"] is None
    assert loader.iterators["image_rec_p16"] is None


def test_pattern_dataloader_terminal_shutdown_joins_real_persistent_workers() -> None:
    """Terminal teardown must synchronously stop PyTorch persistent workers."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    child_loader = torch.utils.data.DataLoader(
        list(range(8)),
        batch_size=1,
        num_workers=1,
        persistent_workers=True,
        multiprocessing_context="fork",
    )
    loader = PatternDataloader(
        dataloaders={"image_rec_p16": child_loader},
        pattern=["image_rec_p16"],
    )

    assert next(loader)["data"].item() == 0
    child_iterator = child_loader._iterator
    assert child_iterator is not None
    workers = tuple(child_iterator._workers)
    assert all(worker.is_alive() for worker in workers)

    loader.shutdown_worker_pools()

    assert child_loader._iterator is None
    assert all(not worker.is_alive() for worker in workers)


def test_pattern_dataloader_multiworker_batched_timeout_fails_closed_with_diagnostics(
    monkeypatch: MonkeyPatch,
) -> None:
    """Production-shaped VQA recovery must fail closed instead of changing sample identity."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader

    PatternDataloader = pattern_dataloader.PatternDataloader

    class _FakeWorker:
        pid = 4321

        @staticmethod
        def is_alive() -> bool:
            raise AssertionError("Timeout diagnostics must not call is_alive().")

    class _TimeoutIterator:
        _rcvd_idx = 7
        _send_idx = 11
        _tasks_outstanding = 4
        _task_info = {7: (2,)}
        _workers = [_FakeWorker(), _FakeWorker(), _FakeWorker(), _FakeWorker()]

        def __init__(self) -> None:
            self.shutdown_calls = 0
            self.returned_batches = 0

        def __iter__(self) -> "_TimeoutIterator":
            return self

        def __next__(self) -> dict[str, object]:
            if self.returned_batches == 0:
                self.returned_batches += 1
                return {"data": "sample_0", "collate_raw_samples": 4}
            raise RuntimeError("DataLoader timed out after 120 seconds")

        def _shutdown_workers(self) -> None:
            self.shutdown_calls += 1

    class _TimeoutLoader:
        batch_size = 4
        num_workers = 4
        timeout = 120

        def __init__(self) -> None:
            self.dataset = SimpleNamespace(
                config=SimpleNamespace(distributor=SimpleNamespace(state_namespace="s4_vlm")),
            )
            self._iterator: _TimeoutIterator | None = None
            self.iterators: list[_TimeoutIterator] = []

        def __iter__(self) -> _TimeoutIterator:
            iterator = _TimeoutIterator()
            self._iterator = iterator
            self.iterators.append(iterator)
            return iterator

    child_loader = _TimeoutLoader()
    loader = PatternDataloader(
        dataloaders={"image_vqa_p16": child_loader},
        pattern=["image_vqa_p16"],
        child_timeout_retries=1,
    )
    monkeypatch.setenv("RANK", "35")
    monkeypatch.setenv("HOSTNAME", "inherited-batch-host")
    monkeypatch.setattr(pattern_dataloader.os, "uname", lambda: SimpleNamespace(nodename="nvl72D079-T03"))
    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({"s4_vlm": {}}))

    first_batch = next(loader)

    assert first_batch["data"] == "sample_0"
    with pytest.raises(RuntimeError, match="timeout recovery refused") as error_info:
        next(loader)

    message = str(error_info.value)
    assert "exact next sample" in message
    assert "num_workers=4" in message
    assert "batch_size=4" in message
    assert "owner=PatternDataloader" in message
    assert "child='image_vqa_p16'" in message
    assert "rank=35" in message
    assert "host=nvl72D079-T03" in message
    assert "state_namespace='s4_vlm'" in message
    assert "pending_batches=1" in message
    assert "pending_samples=4" in message
    assert "configured_timeout_seconds=120" in message
    assert "effective_timeout_seconds=120" in message
    assert "receive_index=7" in message
    assert "send_index=11" in message
    assert "tasks_outstanding=4" in message
    assert "expected_worker_id=2" in message
    assert "worker_pid=4321" in message
    assert "worker_exitcode=None" in message
    assert len(child_loader.iterators) == 1
    assert all(iterator.shutdown_calls == 1 for iterator in child_loader.iterators)


def test_pattern_dataloader_does_not_retry_non_timeout_runtime_error() -> None:
    """Worker-pool recovery must not hide dataset or preprocessing failures."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class _ErrorIterator:
        def __init__(self) -> None:
            self.shutdown_calls = 0

        def __iter__(self) -> "_ErrorIterator":
            return self

        def __next__(self) -> dict[str, str]:
            raise RuntimeError("sample decode failed")

        def _shutdown_workers(self) -> None:
            self.shutdown_calls += 1

    class _ErrorLoader:
        batch_size = 1

        def __init__(self) -> None:
            self.dataset = [{"data": "sample"}]
            self.iterator = _ErrorIterator()

        def __iter__(self) -> _ErrorIterator:
            return self.iterator

    child_loader = _ErrorLoader()
    loader = PatternDataloader(
        dataloaders={"task": child_loader},
        pattern=["task"],
        child_timeout_retries=3,
    )

    with pytest.raises(RuntimeError, match="sample decode failed"):
        next(loader)

    assert child_loader.iterator.shutdown_calls == 0


def test_pattern_dataloader_attributes_slow_completed_fetch_without_raw_identity(
    monkeypatch: MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Slow-fetch telemetry should identify the lane while keeping object and sample identity hashed."""
    from cosmos_framework.data.tokenizer.visual import pattern_dataloader

    raw_root = "s3://private-training-bucket"
    raw_path = "vqa/source/private-shard-000123.tar"
    raw_sample_key = "private-sample-key-456"
    source_url = SimpleNamespace(
        root=raw_root,
        path=raw_path,
        meta=SimpleNamespace(source="docvqa_train"),
    )
    batch: dict[str, object] = {
        "data": "sample",
        "sample_worker_id": torch.tensor([0, 0, 0, 0]),  # [N]
        "_worker_batch_time": 11.75,
        "_worker_aug_time": 10.5,
        "_worker_io_time": 1.25,
        "_worker_aug_step_times": {"VideoDecode": 8.0, "Patchify": 2.5},
        "packed_dataset_names": [["vqa_core"]] * 4,
        "packed_source_urls": [[source_url]] * 4,
        "packed_sample_keys": [[raw_sample_key]] * 4,
    }

    class _FakeLoader:
        batch_size = 4
        dataset = [batch]

        def __iter__(self) -> Iterator[dict[str, object]]:
            return iter(self.dataset)

    monotonic_times = iter((100.0, 112.5))
    monkeypatch.setattr(pattern_dataloader.time, "monotonic", lambda: next(monotonic_times))
    monkeypatch.setattr(pattern_dataloader.os, "uname", lambda: SimpleNamespace(nodename="node-03"))
    monkeypatch.setenv("RANK", "12")
    loader = pattern_dataloader.PatternDataloader(
        dataloaders={"image_vqa_p16": _FakeLoader()},
        pattern=["image_vqa_p16"],
        child_slow_fetch_warning_seconds=10,
    )

    with caplog.at_level("WARNING", logger=pattern_dataloader.__name__):
        returned_batch = next(loader)

    expected_shard_fingerprint = hashlib.blake2s(
        f"{raw_root}\0{raw_path}".encode(),
        digest_size=8,
    ).hexdigest()
    expected_sample_fingerprint = hashlib.blake2s(raw_sample_key.encode(), digest_size=8).hexdigest()
    assert returned_batch is batch
    assert "fetch_seconds=12.500" in caplog.text
    assert "child='image_vqa_p16'" in caplog.text
    assert "rank=12" in caplog.text
    assert "host=node-03" in caplog.text
    assert "worker_ids=[0]" in caplog.text
    assert (
        'worker_timing={"augmentation_seconds":10.5,'
        '"augmentation_steps_seconds":{"Patchify":2.5,"VideoDecode":8.0},'
        '"batch_seconds":11.75,"io_seconds":1.25}' in caplog.text
    )
    assert "dataset_names=['vqa_core']" in caplog.text
    assert "source_names=['docvqa_train']" in caplog.text
    assert expected_shard_fingerprint in caplog.text
    assert expected_sample_fingerprint in caplog.text
    assert raw_root not in caplog.text
    assert raw_path not in caplog.text
    assert raw_sample_key not in caplog.text


@pytest.mark.parametrize("child_timeout_retries", [-1, 1.5, True])
def test_pattern_dataloader_rejects_invalid_child_timeout_retries(child_timeout_retries: object) -> None:
    """Timeout recovery must use a finite non-negative attempt count."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class _FakeLoader:
        batch_size = 1
        dataset = [{"data": "sample"}]

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(self.dataset)

    with pytest.raises(ValueError, match="child_timeout_retries"):
        PatternDataloader(
            dataloaders={"task": _FakeLoader()},
            pattern=["task"],
            child_timeout_retries=child_timeout_retries,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("recovery_timeout", [0, -1, float("inf"), float("nan"), True, "240"])
def test_pattern_dataloader_rejects_invalid_recovery_timeout(recovery_timeout: object) -> None:
    """A recovery timeout must be a finite positive duration."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class _FakeLoader:
        batch_size = 1
        dataset = [{"data": "sample"}]

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(self.dataset)

    with pytest.raises(ValueError, match="child_timeout_recovery_timeout_seconds"):
        PatternDataloader(
            dataloaders={"task": _FakeLoader()},
            pattern=["task"],
            child_timeout_recovery_timeout_seconds=recovery_timeout,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("warning_threshold", [0, -1, float("inf"), float("nan"), True, "10"])
def test_pattern_dataloader_rejects_invalid_slow_fetch_warning_threshold(warning_threshold: object) -> None:
    """Slow-fetch attribution must use a finite positive duration."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import PatternDataloader

    class _FakeLoader:
        batch_size = 1
        dataset = [{"data": "sample"}]

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(self.dataset)

    with pytest.raises(ValueError, match="child_slow_fetch_warning_seconds"):
        PatternDataloader(
            dataloaders={"task": _FakeLoader()},
            pattern=["task"],
            child_slow_fetch_warning_seconds=warning_threshold,  # type: ignore[arg-type]
        )


def test_ratio_dataloader():
    """Test RatioDataloader random sampling."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import RatioDataloader

    class MockDataLoader:
        def __init__(self, name, batch_size=8):
            self.name = name
            self.batch_size = batch_size
            self.dataset = [{"data": f"{name}_{i}"} for i in range(1000)]

        def __iter__(self):
            return iter(self.dataset)

    dataloaders = {
        "task_a": MockDataLoader("a"),
        "task_b": MockDataLoader("b"),
    }

    # 70:30 ratio
    ratios = {"task_a": 0.7, "task_b": 0.3}

    loader = RatioDataloader(dataloaders=dataloaders, ratios=ratios, seed=42)

    # Get batches and count
    task_counts = {"task_a": 0, "task_b": 0}
    for i, batch in enumerate(loader):
        if i >= 200:
            break
        task_counts[batch["task_type"]] += 1

    # With 0.7:0.3 ratio
    ratio = task_counts["task_a"] / (task_counts["task_a"] + task_counts["task_b"])
    assert 0.55 < ratio < 0.85, f"Expected ~0.70 ratio for task_a, got {ratio}"

    print(f"Task distribution: {task_counts}, ratio: {ratio:.2f}")
    print("test_ratio_dataloader PASSED!")


def test_ratio_dataloader_resume_replays_task_sequence_and_child_offsets(monkeypatch):
    """RatioDataloader should resume exact task sampling when seeded."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import RatioDataloader

    class ResumeAwareDataLoader:
        def __init__(self, name: str, batch_size: int) -> None:
            self.name = name
            self.batch_size = batch_size
            self.dataset = [{"data": f"{name}_{i}"} for i in range(100)]
            self.iter_calls: list[int] = []

        def __iter__(self) -> Iterator[dict[str, str]]:
            start_samples = int(os.environ.get("WDS_START_INDEX", "0"))
            self.iter_calls.append(start_samples)
            start_batch = start_samples // self.batch_size
            return iter([{"data": f"{self.name}_{i}"} for i in range(start_batch, start_batch + 100)])

    dataloaders = {
        "task_a": ResumeAwareDataLoader("task_a", batch_size=4),
        "task_b": ResumeAwareDataLoader("task_b", batch_size=2),
    }
    seed = 7
    ratios = {"task_a": 0.7, "task_b": 0.3}
    loader = RatioDataloader(dataloaders=dataloaders, ratios=ratios, seed=seed)
    resume_iteration = 6

    resume_rng = random.Random(seed)
    expected_task_counts = {name: 0 for name in dataloaders}
    for _ in range(resume_iteration):
        expected_task = resume_rng.choices(list(ratios.keys()), list(ratios.values()))[0]
        expected_task_counts[expected_task] += 1
    next_task = resume_rng.choices(list(ratios.keys()), list(ratios.values()))[0]

    monkeypatch.setenv("WDS_START_INDEX", "999")
    loader.set_start_iteration(resume_iteration)
    batch = next(loader)

    assert os.environ["WDS_START_INDEX"] == "999"
    assert batch["task_type"] == next_task
    assert batch["data"] == f"{next_task}_{expected_task_counts[next_task]}"
    if next_task == "task_a":
        assert dataloaders["task_a"].iter_calls == [expected_task_counts["task_a"] * 4]
        assert dataloaders["task_b"].iter_calls == []
        assert loader._pending_start_indices["task_b"] == expected_task_counts["task_b"] * 2
    else:
        assert dataloaders["task_a"].iter_calls == []
        assert dataloaders["task_b"].iter_calls == [expected_task_counts["task_b"] * 2]
        assert loader._pending_start_indices["task_a"] == expected_task_counts["task_a"] * 4


def test_ratio_dataloader_resume_delegates_child_start_iteration() -> None:
    """RatioDataloader should pass child occurrence counts to nested resume-aware loaders."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import RatioDataloader

    class NestedResumeLoader:
        def __init__(self, name: str) -> None:
            self.name = name
            self.batch_size = 1
            self.dataset = [{"data": f"{name}_0"}]
            self.start_iterations: list[int] = []

        def set_start_iteration(self, start_iteration: int) -> None:
            self.start_iterations.append(start_iteration)

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(self.dataset)

    dataloaders = {
        "task_a": NestedResumeLoader("task_a"),
        "task_b": NestedResumeLoader("task_b"),
    }
    seed = 11
    ratios = {"task_a": 0.6, "task_b": 0.4}
    resume_iteration = 9
    expected_counts = {name: 0 for name in dataloaders}
    resume_rng = random.Random(seed)
    for _ in range(resume_iteration):
        task_name = resume_rng.choices(list(ratios.keys()), list(ratios.values()))[0]
        expected_counts[task_name] += 1

    loader = RatioDataloader(dataloaders=dataloaders, ratios=ratios, seed=seed)
    loader.set_start_iteration(resume_iteration)

    assert dataloaders["task_a"].start_iterations == [expected_counts["task_a"]]
    assert dataloaders["task_b"].start_iterations == [expected_counts["task_b"]]
    assert loader._pending_start_indices == {"task_a": 0, "task_b": 0}


def test_ratio_dataloader_delays_child_iterator_creation_until_sampled():
    """RatioDataloader should only build the sampled child iterator."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import RatioDataloader

    class MockDataLoader:
        def __init__(self, name: str) -> None:
            self.name = name
            self.batch_size = 1
            self.dataset = [{"data": f"{name}_0"}]
            self.iter_calls = 0

        def __iter__(self) -> Iterator[dict[str, str]]:
            self.iter_calls += 1
            return iter(self.dataset)

    dataloaders = {
        "task_a": MockDataLoader("a"),
        "task_b": MockDataLoader("b"),
    }
    loader = RatioDataloader(dataloaders=dataloaders, ratios={"task_a": 1.0, "task_b": 0.0}, seed=0)

    assert dataloaders["task_a"].iter_calls == 0
    assert dataloaders["task_b"].iter_calls == 0

    batch = next(loader)

    assert batch["task_type"] == "task_a"
    assert dataloaders["task_a"].iter_calls == 1
    assert dataloaders["task_b"].iter_calls == 0


def test_ratio_dataloader_can_evict_inactive_iterators() -> None:
    """RatioDataloader should release inactive child iterators when capped."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import RatioDataloader

    class _FakeIterator:
        def __init__(self, name: str) -> None:
            self.name = name
            self.index = 0
            self.shutdown_calls = 0

        def __iter__(self) -> "_FakeIterator":
            return self

        def __next__(self) -> dict[str, str]:
            value = {"data": f"{self.name}_{self.index}"}
            self.index += 1
            return value

        def _shutdown_workers(self) -> None:
            self.shutdown_calls += 1

    class _FakeLoader:
        def __init__(self, name: str) -> None:
            self.name = name
            self.batch_size = 1
            self.dataset = [{"data": name}]
            self._iterator = None
            self.iterators: list[_FakeIterator] = []

        def __iter__(self) -> _FakeIterator:
            iterator = _FakeIterator(self.name)
            self._iterator = iterator
            self.iterators.append(iterator)
            return iterator

    dataloaders = {
        "task_a": _FakeLoader("a"),
        "task_b": _FakeLoader("b"),
    }
    loader = RatioDataloader(
        dataloaders=dataloaders,
        ratios={"task_a": 0.5, "task_b": 0.5},
        seed=1,
        max_active_iterators=1,
    )

    next(loader)
    next(loader)

    shutdown_counts = [iterator.shutdown_calls for iterator in dataloaders["task_a"].iterators]
    shutdown_counts += [iterator.shutdown_calls for iterator in dataloaders["task_b"].iterators]
    assert max(shutdown_counts) == 1


def test_ratio_dataloader_resume_requires_seed():
    """RatioDataloader exact resume should require an explicit seed."""
    from cosmos_framework.data.tokenizer.visual.pattern_dataloader import RatioDataloader

    class MockDataLoader:
        def __init__(self) -> None:
            self.batch_size = 1
            self.dataset = [{"data": "sample"}]

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(self.dataset)

    loader = RatioDataloader(dataloaders={"task": MockDataLoader()}, ratios={"task": 1.0}, seed=None)

    with pytest.raises(ValueError, match="explicit seed"):
        loader.set_start_iteration(3)


class _FakeQwenTokenizer:
    """Small deterministic tokenizer for preprocessing unit tests."""

    pad_token_id = 0
    eos_token_id = 11
    bos_token_id = None
    pad_token = "<|endoftext|>"
    eos_token = "<|im_end|>"
    padding_side = "right"

    _token_ids = {
        "<|im_start|>": 10,
        "<|im_end|>": 11,
        "<think>": 12,
        "</think>": 13,
        "<|vision_start|>": 20,
        "<|vision_end|>": 21,
        "<|image_pad|>": 22,
        "<image>": 23,
        "<|endoftext|>": 0,
    }

    def add_special_tokens(self, special_tokens_dict: dict[str, list[str]]) -> None:
        del special_tokens_dict

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._token_ids[token]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        token_ids: list[int] = []
        cursor = 0
        special_tokens = sorted(self._token_ids.items(), key=lambda item: len(item[0]), reverse=True)
        while cursor < len(text):
            for token, token_id in special_tokens:
                if text.startswith(token, cursor):
                    token_ids.append(token_id)
                    cursor += len(token)
                    break
            else:
                token_ids.append(1000 + ord(text[cursor]))
                cursor += 1
        return token_ids

    def __call__(
        self,
        texts: list[str],
        *,
        return_tensors: str,
        max_length: int | None,
        padding: str | bool,
        truncation: bool,
        add_special_tokens: bool,
    ) -> SimpleNamespace:
        assert return_tensors == "pt"
        encoded = [self.encode(text, add_special_tokens=add_special_tokens) for text in texts]
        if truncation and max_length is not None:
            encoded = [token_ids[:max_length] for token_ids in encoded]
        output_length = max_length if padding == "max_length" else max(len(token_ids) for token_ids in encoded)
        padded = [token_ids + [self.pad_token_id] * (output_length - len(token_ids)) for token_ids in encoded]
        return SimpleNamespace(input_ids=torch.tensor(padded, dtype=torch.long))


@pytest.fixture
def fake_qwen_tokenizer(monkeypatch: MonkeyPatch) -> None:
    """Keep tokenizer preprocessing tests hermetic and independent of the HF cache."""
    from cosmos_framework.data.tokenizer.visual import sparse_preprocessors

    monkeypatch.setattr(
        sparse_preprocessors,
        "load_auto_tokenizer_from_cache",
        lambda *args, **kwargs: _FakeQwenTokenizer(),
    )


def test_evaluate_dataloader_supports_per_dataset_max_batches() -> None:
    """EvaluateDataloader should allow a smaller cap for expensive validation tasks."""
    from cosmos_framework.data.tokenizer.visual.eval_dataloader import EvaluateDataloader

    dataloader = EvaluateDataloader(
        dataloaders={
            "short": [{}, {}, {}],
            "long": [{}, {}, {}, {}],
        },
        eval_order=["short", "long"],
        max_batches_per_dataset={"*": 2, "short": 1},
    )

    batches = list(dataloader)

    assert [batch["task_type"] for batch in batches] == ["short", "long", "long"]
    assert dataloader.get_dataloader_lengths() == {"short": 1, "long": 2}


# ============================================================================
# Test: process_image
# ============================================================================


def test_process_image_basic():
    """Test process_image with standard config params."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    # Create a test image tensor (H, W, C) - 256x256 RGB
    image = torch.rand(256, 256, 3) * 255

    # Standard config params
    patch_size = (1, 16, 16)
    min_resolution = (64, 64)
    max_resolution = (512, 512)
    size_factor = 16
    square_image_length = None

    feats, coords = process_image(
        image,
        patch_size=patch_size,
        min_resolution=min_resolution,
        max_resolution=max_resolution,
        square_image_length=square_image_length,
        size_factor=size_factor,
        random_crop=False,
        random_time=0,
        patch_sample_ratio=[1.0, 1.0],
        padding_type="zero",
        temporal_padding_to=1,
        random_resolution=False,
    )

    # Check output shapes
    # For 256x256 with patch_size (1, 16, 16):
    # H_patches = 256 // 16 = 16
    # W_patches = 256 // 16 = 16
    # Total patches = 1 * 16 * 16 = 256
    expected_patches = 256

    assert feats.shape[0] == expected_patches, f"Expected {expected_patches} patches, got {feats.shape[0]}"

    # Feature dim = Pt * Ph * Pw * C = 1 * 16 * 16 * 3 = 768
    expected_feat_dim = 1 * 16 * 16 * 3
    assert feats.shape[1] == expected_feat_dim, f"Expected feat_dim {expected_feat_dim}, got {feats.shape[1]}"


def test_framewise_video_encoding_matches_uniae_image_layout() -> None:
    """Every sampled video frame should become one independently padded image position."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        expand_frame_patch_features_for_image_encoding,
        process_image,
    )

    first_frame = torch.full((16, 16, 3), 32.0, dtype=torch.float32)  # [H,W,C]
    second_frame = torch.full((16, 16, 3), 224.0, dtype=torch.float32)  # [H,W,C]
    video = torch.stack([first_frame, second_frame], dim=0)  # [T,H,W,C]
    frame_features, coords = process_image(
        video,
        patch_size=(1, 16, 16),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        min_pixels=256,
        max_pixels=256,
        size_factor=16,
        random_crop=False,
        random_resolution=False,
        padding_type="zero",
        temporal_padding_to=1,
        preserve_spatial_geometry=True,
    )  # frame_features: [2,D], coords: [2,4]
    feats = expand_frame_patch_features_for_image_encoding(
        frame_features,
        temporal_patch_size=4,
        padding_type="zero",
    )  # [2,4*D]

    assert tuple(feats.shape) == (2, 4 * 16 * 16 * 3)
    assert coords[:, 0].tolist() == [0, 1]
    temporal_slots = feats.reshape(2, 4, 16, 16, 3)  # [T,Pt,H,W,C]
    torch.testing.assert_close(temporal_slots[:, 1:], torch.zeros_like(temporal_slots[:, 1:]))
    assert float(temporal_slots[0, 0].mean()) < 0.0
    assert float(temporal_slots[1, 0].mean()) > 0.0


def test_framewise_sparse_video_token_cap_retains_complete_evenly_spaced_frames() -> None:
    """Exact token capping should preserve whole frame grids and temporal endpoints."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        subsample_framewise_sparse_video_to_token_budget,
    )

    frame_coords = torch.tensor(
        [[height, width, 0] for height in range(4) for width in range(6)],
        dtype=torch.int32,
    )  # [24,3]
    coords = torch.cat(
        [
            torch.cat(
                [
                    torch.full((24, 1), frame_index, dtype=torch.int32),
                    frame_coords,
                ],
                dim=1,
            )
            for frame_index in range(5)
        ],
        dim=0,
    )  # [120,4]
    feats = torch.arange(120, dtype=torch.float32).unsqueeze(1)  # [120,1]

    capped_feats, capped_coords = subsample_framewise_sparse_video_to_token_budget(
        feats,
        coords,
        max_pooled_tokens=18,
        spatial_pool_size=2,
    )  # capped_feats: [72,1], capped_coords: [72,4]

    assert tuple(capped_feats.shape) == (72, 1)
    assert torch.unique(capped_coords[:, 0]).tolist() == [0, 1, 2]
    assert capped_feats[[0, 24, 48], 0].tolist() == [0.0, 48.0, 96.0]


def test_framewise_video_prompt_timestamps_preserve_positions_after_token_cap() -> None:
    """Dropped frames must not compress the retained frame timestamps."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        build_signemo_framewise_video_prompt_layout,
        subsample_framewise_sparse_video_to_token_budget_with_indices,
    )

    frame_coords = torch.tensor(
        [[height, width, 0] for height in range(2) for width in range(2)],
        dtype=torch.int32,
    )  # [4,3]
    coords = torch.cat(
        [
            torch.cat(
                [
                    torch.full((4, 1), frame_index, dtype=torch.int32),
                    frame_coords,
                ],
                dim=1,
            )
            for frame_index in range(4)
        ],
        dim=0,
    )  # [16,4]
    feats = torch.ones(16, 1, dtype=torch.float32)  # [16,1]

    _, capped_coords, source_frame_indices = subsample_framewise_sparse_video_to_token_budget_with_indices(
        feats,
        coords,
        max_pooled_tokens=8,
        spatial_pool_size=1,
    )  # [8,1], [8,4], [2]
    block_counts, block_prefixes = build_signemo_framewise_video_prompt_layout(
        capped_coords,
        spatial_pool_size=1,
        sampled_fps=2.0,
        source_frame_indices=source_frame_indices,
    )

    assert source_frame_indices.tolist() == [0, 3]
    assert block_counts == [4, 4]
    assert block_prefixes == ["<0.0 seconds>", "<1.5 seconds>"]


def test_framewise_sparse_video_token_cap_rejects_unequal_frame_grids() -> None:
    """Token capping must fail closed instead of inferring equality from divisibility."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        subsample_framewise_sparse_video_to_token_budget,
    )

    feats = torch.ones(4, 1, dtype=torch.float32)  # [N,D]
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 1, 0],
            [1, 0, 2, 0],
        ],
        dtype=torch.int32,
    )  # [N,4]

    with pytest.raises(ValueError, match="identical spatial grids"):
        subsample_framewise_sparse_video_to_token_budget(
            feats,
            coords,
            max_pooled_tokens=2,
            spatial_pool_size=1,
        )


@pytest.mark.parametrize(
    ("coords", "error_pattern"),
    [
        (
            torch.tensor([[0, 0, 0, 0], [2, 0, 0, 0]], dtype=torch.int32),
            "zero-based consecutive temporal",
        ),
        (
            torch.tensor([[0, 1, 0, 0], [0, 1, 1, 0]], dtype=torch.int32),
            "zero-based complete spatial grid",
        ),
        (
            torch.tensor(
                [[0, 0, 1, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0]],
                dtype=torch.int32,
            ),
            "canonical H/W/Z row order",
        ),
        (
            torch.tensor([[0, 0, 0, 1]], dtype=torch.int32),
            "Z == 0",
        ),
        (
            torch.tensor([[0.0, 0.5, 0.5, 0.5]], dtype=torch.float32),
            "integral coordinate dtype",
        ),
        (
            torch.tensor(
                [[0, 0, 0, 0], [0, 1_000_000, 1_000_000, 0]],
                dtype=torch.int64,
            ),
            "bounded complete H/W grid",
        ),
    ],
)
def test_framewise_sparse_video_token_cap_rejects_noncanonical_coordinates(
    coords: torch.Tensor,  # [N,4]
    error_pattern: str,
) -> None:
    """Token capping must enforce the complete UniAE coordinate contract."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        subsample_framewise_sparse_video_to_token_budget,
    )

    feats = torch.ones(coords.shape[0], 1, dtype=torch.float32)  # [N,D]

    with pytest.raises(ValueError, match=error_pattern):
        subsample_framewise_sparse_video_to_token_budget(
            feats,
            coords,
            max_pooled_tokens=1,
            spatial_pool_size=1,
        )


def test_process_image_small_resolution():
    """Test process_image upscales images smaller than min_resolution."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    # Create a small image (32x32) - below min_resolution
    image = torch.rand(32, 32, 3) * 255

    patch_size = (1, 16, 16)
    min_resolution = (64, 64)
    max_resolution = (512, 512)
    size_factor = 16

    feats, coords = process_image(
        image,
        patch_size=patch_size,
        min_resolution=min_resolution,
        max_resolution=max_resolution,
        square_image_length=None,
        size_factor=size_factor,
        random_crop=False,
        random_resolution=False,
    )

    # Should be upscaled to at least 64x64, giving 4x4=16 patches
    assert feats.shape[0] >= 16, f"Expected at least 16 patches after upscaling, got {feats.shape[0]}"

    print("test_process_image_small_resolution PASSED!")


def test_process_image_large_resolution():
    """Test process_image downscales images larger than max_resolution."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    # Create a large image (1024x1024) - above max_resolution
    image = torch.rand(1024, 1024, 3) * 255

    patch_size = (1, 16, 16)
    min_resolution = (64, 64)
    max_resolution = (512, 512)
    size_factor = 16

    feats, coords = process_image(
        image,
        patch_size=patch_size,
        min_resolution=min_resolution,
        max_resolution=max_resolution,
        square_image_length=None,
        size_factor=size_factor,
        random_crop=False,
        random_resolution=False,
    )

    # Should be downscaled, max 512/16 = 32 patches per dim = 1024 patches
    max_patches = (512 // 16) * (512 // 16)
    assert feats.shape[0] <= max_patches, f"Expected at most {max_patches} patches, got {feats.shape[0]}"

    print("test_process_image_large_resolution PASSED!")


def test_process_image_multi_stage_downsampling_uses_area_then_bicubic(monkeypatch):
    """Test multi-stage downsampling performs area halving before final bicubic resize."""
    from cosmos_framework.data.tokenizer.visual import sparse_preprocessors

    image = torch.rand(160, 160, 3) * 255
    calls: list[str] = []
    real_interpolate = sparse_preprocessors.F.interpolate

    def recording_interpolate(*args, **kwargs):
        calls.append(kwargs.get("mode", ""))
        return real_interpolate(*args, **kwargs)

    monkeypatch.setattr(sparse_preprocessors.F, "interpolate", recording_interpolate)

    sparse_preprocessors.process_image(
        image,
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(64, 64),
        square_image_length=None,
        size_factor=16,
        random_crop=False,
        random_resolution=False,
        downsample_strategy="multi_stage",
    )

    assert calls == ["area", "bicubic"]


def test_process_image_multi_stage_downsampling_preserves_expected_patch_count():
    """Test multi-stage downsampling keeps the expected sparse layout."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    image = torch.rand(160, 160, 3) * 255

    feats, coords = process_image(
        image,
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(64, 64),
        square_image_length=None,
        size_factor=16,
        random_crop=False,
        random_resolution=False,
        downsample_strategy="multi_stage",
    )

    assert feats.shape[0] == 16
    assert coords.shape == (16, 4)


def test_process_image_video():
    """Test process_image with video input (T, H, W, C)."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    # Create a video tensor (4 frames)
    video = torch.rand(4, 128, 128, 3) * 255

    patch_size = (1, 16, 16)  # Temporal patch size = 1
    min_resolution = (64, 64)
    max_resolution = (512, 512)
    size_factor = 16

    feats, coords = process_image(
        video,
        patch_size=patch_size,
        min_resolution=min_resolution,
        max_resolution=max_resolution,
        square_image_length=None,
        size_factor=size_factor,
        random_crop=False,
        random_resolution=False,
    )

    # For 4x128x128 with patch_size (1, 16, 16):
    # T_patches = 4, H_patches = 8, W_patches = 8
    # Total = 4 * 8 * 8 = 256
    expected_patches = 4 * 8 * 8
    assert feats.shape[0] == expected_patches, f"Expected {expected_patches} patches, got {feats.shape[0]}"

    # Check temporal coords
    assert coords[:, 0].max() == 3  # T: 0, 1, 2, 3

    print("test_process_image_video PASSED!")


def test_process_image_patch_sampling_preserves_temporal_coord_order(monkeypatch: MonkeyPatch) -> None:
    """Random sparse patch sampling should keep coords sorted for searchsorted slicing."""
    from cosmos_framework.data.tokenizer.visual import sparse_preprocessors

    video = torch.rand(8, 32, 32, 3) * 255  # [T,H,W,C]

    def reverse_temporal_permutation(num_patches: int) -> np.ndarray:
        assert num_patches == 8
        return np.array([4, 0, 5, 1, 6, 2, 7, 3])

    monkeypatch.setattr(sparse_preprocessors.np.random, "permutation", reverse_temporal_permutation)

    feats, coords = sparse_preprocessors.process_image(
        video,
        patch_size=(4, 16, 16),
        min_resolution=(32, 32),
        max_resolution=(32, 32),
        square_image_length=None,
        size_factor=16,
        random_crop=False,
        random_resolution=False,
        patch_sample_ratio=0.5,
        temporal_padding_to=4,
    )

    assert feats.shape[0] == 4
    assert coords.tolist() == [
        [0, 0, 0, 0],
        [0, 0, 1, 0],
        [1, 0, 0, 0],
        [1, 0, 1, 0],
    ]
    assert torch.all(coords[1:, 0] >= coords[:-1, 0])


def test_coco_retrieval_process_fn_is_deterministic_for_eval(monkeypatch: MonkeyPatch) -> None:
    """COCO retrieval eval should not randomly resize the same image twice."""
    from cosmos_framework.data.tokenizer.visual.coco_retrieval import coco_retrieval_process_fn

    class FakeTextTokenizer:
        def __init__(
            self,
            tokenizer_name: str,
            context_length: int,
            revision: str | None = None,
            tokenizer_snapshot_path: str | None = None,
        ) -> None:
            self.tokenizer_name: str = tokenizer_name
            self.context_length: int = context_length
            self.revision: str | None = revision
            self.tokenizer_snapshot_path: str | None = tokenizer_snapshot_path

        def __call__(self, captions: list[str]) -> torch.Tensor:
            return torch.zeros((len(captions), self.context_length), dtype=torch.long)

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.coco_retrieval.TextTokenizer",
        FakeTextTokenizer,
    )

    image = Image.fromarray(np.full((400, 600, 3), 127, dtype=np.uint8))
    sample = {
        "__key__": "coco-000001",
        "jpg": image,
        "json": {"captions": ["a squirrel"]},
    }

    process_fn = coco_retrieval_process_fn(
        patch_size=(4, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        temporal_padding_to=4,
    )

    output_a = process_fn(sample)
    output_b = process_fn(sample)

    assert torch.equal(output_a["coords"], output_b["coords"])
    assert torch.equal(output_a["feats"], output_b["feats"])
    assert output_a["__key__"] == "coco-000001"


def test_coco_retrieval_collate_preserves_exact_sample_keys() -> None:
    """COCO retrieval batches must expose the identities actually evaluated."""
    from cosmos_framework.data.tokenizer.visual.coco_retrieval import coco_retrieval_collate_fn

    sample = {
        "feats": torch.zeros((1, 3)),  # [N,D]
        "coords": torch.zeros((1, 4), dtype=torch.int32),  # [N,4]
        "text": torch.zeros((2, 8), dtype=torch.long),  # [captions,S]
        "caption_counts": 2,
        "__key__": "coco-000001",
    }

    batch = coco_retrieval_collate_fn([sample])

    assert batch["__key__"] == ["coco-000001"]


def test_coco_retrieval_process_rejects_missing_sample_key(monkeypatch: MonkeyPatch) -> None:
    """A COCO metric sample without identity cannot enter a reportable evaluation."""
    from cosmos_framework.data.tokenizer.visual.coco_retrieval import coco_retrieval_process_fn

    class FakeTextTokenizer:
        def __init__(
            self,
            tokenizer_name: str,
            context_length: int,
            revision: str | None = None,
            tokenizer_snapshot_path: str | None = None,
        ) -> None:
            self.tokenizer_name: str = tokenizer_name
            self.context_length: int = context_length
            self.revision: str | None = revision
            self.tokenizer_snapshot_path: str | None = tokenizer_snapshot_path

        def __call__(self, captions: list[str]) -> torch.Tensor:
            return torch.zeros((len(captions), self.context_length), dtype=torch.long)

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.coco_retrieval.TextTokenizer",
        FakeTextTokenizer,
    )
    process_fn = coco_retrieval_process_fn(min_resolution=(64, 64), max_resolution=(64, 64))
    sample = {
        "jpg": Image.fromarray(np.full((64, 64, 3), 127, dtype=np.uint8)),
        "json": {"captions": ["a squirrel"]},
    }

    with pytest.raises(ValueError, match="requires a non-empty WebDataset __key__"):
        process_fn(sample)


def test_coco_retrieval_dataloader_uses_configured_multiprocessing_context(monkeypatch: MonkeyPatch) -> None:
    """COCO retrieval workers should not inherit a global forkserver context."""
    from cosmos_framework.data.tokenizer.visual.coco_retrieval import get_coco_retrieval_dataloader

    class FakeWebDataset(torch.utils.data.IterableDataset):
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            super().__init__()

        def decode(self, *_args: object, **_kwargs: object) -> "FakeWebDataset":
            return self

        def map(self, *_args: object, **_kwargs: object) -> "FakeWebDataset":
            return self

        def __iter__(self) -> Iterator[dict[str, object]]:
            return iter(())

    monkeypatch.setenv("TOKENIZER_DATALOADER_MULTIPROCESSING_CONTEXT", "fork")
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.webdataset.parse_data_dir",
        lambda *_args, **_kwargs: ["dummy.tar"],
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.coco_retrieval.coco_retrieval_process_fn",
        lambda **_kwargs: lambda sample: sample,
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.coco_retrieval.wds.WebDataset", FakeWebDataset
    )

    dataloader = get_coco_retrieval_dataloader(
        data_dir="dummy",
        batch_size=1,
        num_workers=1,
        prefetch_factor=1,
    )

    assert dataloader.multiprocessing_context is not None
    assert dataloader.multiprocessing_context.get_start_method() == "fork"


def test_process_image_pixel_budget_upscales_to_min_pixels():
    """Test pixel-budget mode scales small images up to the minimum area budget."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    image = torch.rand(32, 32, 3) * 255

    feats, coords = process_image(
        image,
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        min_pixels=3136,
        max_pixels=2560000,
        square_image_length=None,
        size_factor=16,
        random_crop=False,
        random_resolution=False,
    )

    num_patches = feats.shape[0]
    resized_pixels = num_patches * 16 * 16
    assert resized_pixels >= 3136
    assert coords[:, 1].max().item() + 1 == 4
    assert coords[:, 2].max().item() + 1 == 4


def test_process_image_pixel_budget_passthrough_within_budget():
    """Test pixel-budget eval mode keeps images unchanged when already in budget."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    image = torch.rand(256, 128, 3) * 255

    feats, coords = process_image(
        image,
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        min_pixels=3136,
        max_pixels=2560000,
        square_image_length=None,
        size_factor=16,
        random_crop=False,
        random_resolution=False,
    )

    assert feats.shape[0] == (256 // 16) * (128 // 16)
    observed_ratio = (coords[:, 1].max().item() + 1) / (coords[:, 2].max().item() + 1)
    assert observed_ratio == pytest.approx(256 / 128, rel=0, abs=1e-6)


def test_process_image_pixel_budget_random_crop_pads_short_axis_to_patch_multiple():
    """Pixel-budget mode should pad a sub-patch axis before random crop."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    torch.manual_seed(0)
    image = torch.rand(15, 256, 3) * 255

    feats, coords = process_image(
        image,
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        min_pixels=3136,
        max_pixels=2560000,
        square_image_length=None,
        size_factor=16,
        random_crop=True,
        random_resolution=False,
    )

    assert feats.shape[0] == 16
    assert coords[:, 1].max().item() + 1 == 1
    assert coords[:, 2].max().item() + 1 == 16


def test_process_image_pixel_budget_downscales_to_max_pixels():
    """Test pixel-budget mode scales large images down to the maximum area budget."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    image = torch.rand(4000, 1000, 3) * 255

    feats, coords = process_image(
        image,
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        min_pixels=3136,
        max_pixels=2560000,
        square_image_length=None,
        size_factor=16,
        random_crop=False,
        random_resolution=False,
    )

    num_patches = feats.shape[0]
    resized_pixels = num_patches * 16 * 16
    assert resized_pixels <= 2560000
    observed_ratio = (coords[:, 1].max().item() + 1) / (coords[:, 2].max().item() + 1)
    assert observed_ratio == pytest.approx(4000 / 1000, rel=0.05)


def test_process_image_pixel_budget_random_resolution_stays_in_range():
    """Test training-time pixel-budget sampling stays within configured bounds."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    image = torch.rand(1200, 600, 3) * 255

    feats, _ = process_image(
        image,
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        min_pixels=3136,
        max_pixels=2560000,
        square_image_length=None,
        size_factor=16,
        random_crop=False,
        random_resolution=True,
    )

    resized_pixels = feats.shape[0] * 16 * 16
    assert resized_pixels >= 3136
    assert resized_pixels <= min(1200 * 600, 2560000)


def test_process_image_pixel_budget_random_resolution_keeps_lower_bound_after_grid_rounding(
    monkeypatch: MonkeyPatch,
) -> None:
    """Random pixel budgets near the lower bound should survive size-factor alignment."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    monkeypatch.setattr(np.random, "uniform", lambda low, high: low)

    image = torch.rand(1200, 600, 3) * 255  # [H,W,C]
    feats, _ = process_image(
        image,
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        min_pixels=3136,
        max_pixels=2560000,
        square_image_length=None,
        size_factor=16,
        random_crop=False,
        random_resolution=True,
    )

    resized_pixels = feats.shape[0] * 16 * 16
    assert resized_pixels >= 3136


# ============================================================================
# Test: keep_aspect_ratio_image_process_fn
# ============================================================================


def test_keep_aspect_ratio_image_process_fn():
    """Test image preprocessing factory function."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        keep_aspect_ratio_image_process_fn,
    )

    # Create preprocessing function with standard config
    process_fn = keep_aspect_ratio_image_process_fn(
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        size_factor=16,
        temporal_padding_to=1,
        padding_type="zero",
        random_crop=False,
        random_resolution=False,
    )

    # Create mock webdataset sample with image bytes
    pil_image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    sample = {"image": img_bytes.getvalue()}

    # Process
    result = process_fn(sample)

    # Check result keys
    assert "feats" in result, "Missing 'feats' in result"
    assert "coords" in result, "Missing 'coords' in result"

    # Check shapes
    assert result["feats"].dim() == 2, "feats should be 2D"
    assert result["coords"].dim() == 2, "coords should be 2D"
    assert result["coords"].shape[1] == 4, "coords should have 4 columns (T, H, W, Z)"

    print("test_keep_aspect_ratio_image_process_fn PASSED!")


def test_keep_aspect_ratio_image_process_fn_custom_key():
    """Test image preprocessing with custom image_key and PIL input."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        keep_aspect_ratio_image_process_fn,
    )

    # Create preprocessing function with custom image_key
    process_fn = keep_aspect_ratio_image_process_fn(
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        size_factor=16,
        temporal_padding_to=1,
        padding_type="zero",
        random_crop=False,
        random_resolution=False,
        image_key="images",
    )

    # Create mock sample with PIL image (pre-decoded)
    pil_image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    sample = {"images": pil_image}  # PIL Image, not bytes

    # Process
    result = process_fn(sample)

    # Check result keys
    assert "feats" in result, "Missing 'feats' in result"
    assert "coords" in result, "Missing 'coords' in result"

    # Check shapes
    assert result["feats"].dim() == 2, "feats should be 2D"
    assert result["coords"].dim() == 2, "coords should be 2D"
    assert result["coords"].shape[1] == 4, "coords should have 4 columns (T, H, W, Z)"

    # Check expected patch count for 256x256 with patch_size (1, 16, 16)
    expected_patches = (256 // 16) * (256 // 16)  # 256
    assert result["feats"].shape[0] == expected_patches, f"Expected {expected_patches} patches"

    print("test_keep_aspect_ratio_image_process_fn_custom_key PASSED!")


def test_text_tokenizer_non_padding_respects_context_length(fake_qwen_tokenizer: None) -> None:
    """Test TextTokenizer truncates non-padded sequences while reserving EOS."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import TextTokenizer

    tokenizer = TextTokenizer(
        tokenizer_name="qwen3",
        context_length=8,
        image_placeholder="<image>",
    )
    text = " ".join(["word"] * 32)

    token_ids = tokenizer(text, padding=False)[0]

    assert len(token_ids) == 8, f"Expected 8 tokens including EOS, got {len(token_ids)}"
    assert token_ids[-1].item() == tokenizer.eos_token_id


def test_text_tokenizer_nemotron_uses_overridden_training_pad_id(monkeypatch: MonkeyPatch) -> None:
    """Nemotron tokenizer should keep EOS semantics while using a distinct pad ID for training."""
    from cosmos_framework.data.tokenizer.visual import sparse_preprocessors
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import TextTokenizer

    class _FakeNemotronTokenizer:
        def __init__(self) -> None:
            self.pad_token_id = 11
            self.eos_token_id = 11
            self.bos_token_id = 1
            self.pad_token = "<|im_end|>"
            self.eos_token = "<|im_end|>"
            self.bos_token = "<s>"
            self.padding_side = "right"

        def add_special_tokens(self, special_tokens_dict: dict[str, list[str]]) -> None:
            del special_tokens_dict

        def __call__(self, *args: object, **kwargs: object) -> object:
            del args, kwargs
            return type(
                "_FakeTokenizedOutput",
                (),
                {"input_ids": torch.tensor([[101, 102, 11, 11]], dtype=torch.long)},
            )()

    captured_prepare_kwargs: dict[str, object] = {}

    def _fake_prepare_snapshot(*args: object, **kwargs: object) -> str:
        del args
        captured_prepare_kwargs.update(kwargs)
        return "/tmp/fake-nemotron-tokenizer"

    monkeypatch.setattr(sparse_preprocessors, "prepare_nemotron_tokenizer_snapshot", _fake_prepare_snapshot)
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: _FakeNemotronTokenizer(),
    )

    tokenizer = TextTokenizer(
        tokenizer_name="nemotron_2b",
        context_length=8,
        image_placeholder="<image>",
        revision="revision-patched",
    )

    assert tokenizer.revision == "revision-patched"
    assert captured_prepare_kwargs["revision"] == "revision-patched"
    assert tokenizer.pad_token_id == 0
    assert tokenizer.eos_token_id == 11
    assert tokenizer.bos_token_id == 1

    token_ids = tokenizer("caption text", padding=True)[0]
    assert token_ids.tolist() == [101, 102, 11, 0]


def test_text_tokenizer_nemotron_fallback_preserves_revision(monkeypatch: MonkeyPatch) -> None:
    """The offline fallback must request the same immutable revision as the patched path."""
    from cosmos_framework.data.tokenizer.visual import sparse_preprocessors
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import TextTokenizer

    class _FakeNemotronTokenizer:
        pad_token_id = 11
        eos_token_id = 11
        bos_token_id = 1
        pad_token = "<|im_end|>"
        eos_token = "<|im_end|>"
        bos_token = "<s>"
        padding_side = "right"

        def add_special_tokens(self, special_tokens_dict: dict[str, list[str]]) -> None:
            del special_tokens_dict

    captured_fallback_kwargs: dict[str, object] = {}
    monkeypatch.setattr(
        sparse_preprocessors,
        "prepare_nemotron_tokenizer_snapshot",
        lambda *args, **kwargs: None,
    )

    def _fake_load_from_cache(*args: object, **kwargs: object) -> _FakeNemotronTokenizer:
        del args
        captured_fallback_kwargs.update(kwargs)
        return _FakeNemotronTokenizer()

    monkeypatch.setattr(sparse_preprocessors, "load_auto_tokenizer_from_cache", _fake_load_from_cache)

    tokenizer = TextTokenizer(
        tokenizer_name="nemotron_2b",
        context_length=None,
        image_placeholder="<image>",
        revision="revision-fallback",
    )

    assert tokenizer.revision == "revision-fallback"
    assert captured_fallback_kwargs["revision"] == "revision-fallback"


def test_keep_aspect_ratio_image_caption_process_fn_replaces_image_placeholder(fake_qwen_tokenizer: None) -> None:
    """Test caption preprocessing replaces raw <image> markers with vision tokens."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        TextTokenizer,
        keep_aspect_ratio_image_caption_process_fn,
    )

    process_fn = keep_aspect_ratio_image_caption_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        text_field=["caption"],
        text_field_rate=[1.0],
        text_context_length=32,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        image_placeholder="<image>",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "caption": json.dumps(["<image> hello"]).encode("utf-8"),
        }
    )

    tokenizer = TextTokenizer(
        tokenizer_name="qwen3",
        context_length=32,
        image_placeholder="<image>",
    )
    valid_image_patch_indices = result["image_patch_indices"][result["image_patch_indices"] >= 0]
    num_image_patches = int(valid_image_patch_indices.numel())
    prefix_len = 1 + num_image_patches + 1
    placeholder_token_id = tokenizer.tokenizer.convert_tokens_to_ids("<image>")
    full_text_ids = tokenizer("<image> hello", padding=False)[0]
    expected_tail = full_text_ids[full_text_ids != placeholder_token_id]

    assert torch.equal(
        result["text_inputs"][prefix_len : prefix_len + len(expected_tail)],
        expected_tail,
    ), "Caption tail should exclude the raw <image> marker after replacement."
    assert not torch.any(result["text_inputs"] == placeholder_token_id), (
        "Raw <image> placeholder token should not remain in the caption sequence."
    )


def test_keep_aspect_ratio_image_caption_process_fn_skips_multiple_image_placeholders(
    fake_qwen_tokenizer: None,
) -> None:
    """A one-image caption must not leak a second raw placeholder into model tokens."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        keep_aspect_ratio_image_caption_process_fn,
    )

    process_fn = keep_aspect_ratio_image_caption_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        text_field=["caption"],
        text_field_rate=[1.0],
        text_context_length=32,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        image_placeholder="<image>",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    image_bytes = io.BytesIO()
    pil_image.save(image_bytes, format="PNG")

    result = process_fn(
        {
            "image": image_bytes.getvalue(),
            "caption": json.dumps(["<image> first <image> second"]).encode("utf-8"),
        }
    )

    assert result is None


def test_direct_caption_objective_uses_dynamic_segmented_packing(fake_qwen_tokenizer: None) -> None:
    """A 32K pack cap must preserve direct caption targets without forcing 32K padding."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        keep_aspect_ratio_image_caption_process_fn,
    )

    process_fn = keep_aspect_ratio_image_caption_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(32, 32),
        max_resolution=(32, 32),
        size_factor=16,
        temporal_padding_to=1,
        text_field=["caption"],
        text_field_rate=[1.0],
        text_context_length=2_048,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        image_placeholder="<image>",
        spatial_pool_size=2,
        downsample_strategy="single_pass",
    )

    def make_sample(caption: str) -> dict[str, torch.Tensor]:
        image = Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        result = process_fn(
            {
                "image": buffer.getvalue(),
                "caption": json.dumps([caption]).encode("utf-8"),
            }
        )
        assert result is not None
        return result

    sample_a = make_sample("a short caption")
    sample_b = make_sample("another direct caption")
    for sample in (sample_a, sample_b):
        image_patch_indices = sample["image_patch_indices"]  # [N]
        assert torch.all(sample["text_targets"].index_select(0, image_patch_indices) == -100)
        assert torch.any(sample["text_targets"] != -100)

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=32_768,
        packed_batch_size=1,
        pad_token_id=0,
        vision_token_id=22,
        output_segment_ids=True,
        pad_to_max_seq_len=False,
    )
    packed = collate_fn([sample_a, sample_b])
    expected_length = int(sample_a["text_inputs"].shape[0] + sample_b["text_inputs"].shape[0])

    assert packed["text_inputs"].shape == (1, expected_length)
    assert packed["text_inputs"].shape[1] < 32_768
    assert packed["segment_ids"].shape == (1, expected_length)
    assert packed["segment_ids"][0, 0].item() == 0
    assert torch.any(packed["segment_ids"][0] == 1)
    assert packed["collate_used_samples"].item() == 2
    assert packed["collate_dropped_samples"].item() == 0


def test_keep_aspect_ratio_image_caption_process_fn_skips_when_truncation_drops_image_tokens(
    monkeypatch: MonkeyPatch,
) -> None:
    """Caption preprocessing should skip samples whose truncation drops the image block."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeInnerTokenizer:
        pad_token_id = 0
        eos_token_id = 11

        _token_ids = {
            "<image>": 999,
            "<|vision_start|>": 20,
            "<|image_pad|>": 22,
            "<|vision_end|>": 21,
        }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

    class _FakeTextTokenizer:
        pad_token_id = 0
        eos_token_id = 11
        bos_token_id = 1
        tokenizer = _FakeInnerTokenizer()

        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def __call__(self, text: str, padding: bool = False) -> list[torch.Tensor]:
            del padding
            token_ids: list[int] = []
            cursor = 0
            while cursor < len(text):
                if text.startswith("<image>", cursor):
                    token_ids.append(self.tokenizer.convert_tokens_to_ids("<image>"))
                    cursor += len("<image>")
                    continue
                if not text[cursor].isspace():
                    token_ids.append(100 + (ord(text[cursor]) % 50))
                cursor += 1
            token_ids.append(self.eos_token_id)
            return [torch.tensor(token_ids, dtype=torch.long)]  # [S]

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeTextTokenizer)

    process_fn = sparse_preprocessors.keep_aspect_ratio_image_caption_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        text_field=["caption"],
        text_field_rate=[1.0],
        text_context_length=64,
        max_seq_len=8,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="fake",
        image_placeholder="<image>",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "caption": json.dumps(["abcdefghij <image> tail"]).encode("utf-8"),
        }
    )

    assert result is None


def test_image_vqa_process_fn_keeps_variable_length_sequences_for_packing(fake_qwen_tokenizer: None) -> None:
    """VQA preprocessing should avoid pre-padding when max_seq_len is disabled."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        TextTokenizer,
        image_vqa_process_fn,
    )

    process_fn = image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    replay_metadata = {
        "dataset_name": "tl_activitynet_20250630",
        "sample_rank": 2,
        "sample_worker_id": 3,
        "sample_epoch": 5,
        "sample_index": 7,
        "sample_resume_anchor_epoch": 5,
        "sample_resume_anchor_index": 11,
        "sample_resume_anchor_sample_offset": 0,
        "sample_stream_name": "vqa-lance",
        "sample_topology_fingerprint": "a" * 64,
        "source_dataset_name": "tl_activitynet_20250630",
    }
    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat color is the square?"},
                    {"from": "gpt", "value": "blue"},
                ]
            ).encode("utf-8"),
            **replay_metadata,
        }
    )

    tokenizer = TextTokenizer(
        tokenizer_name="qwen3",
        context_length=None,
        image_placeholder="<image>",
    )

    assert result is not None
    assert result["text_inputs"].ndim == 1
    assert result["text_targets"].shape == result["text_inputs"].shape
    assert result["text_inputs"][-1].item() != tokenizer.tokenizer.pad_token_id
    assert torch.all(result["image_patch_indices"] >= 0), "Packed mode should not pre-pad image indices."
    assert {key: result[key] for key in replay_metadata} == replay_metadata


def test_image_vqa_process_fn_accepts_role_content_schema_with_null_from_value(fake_qwen_tokenizer: None) -> None:
    """Null-valued ShareGPT keys should fall back to role/content fields."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        TextTokenizer,
        image_vqa_process_fn,
    )

    process_fn = image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {
                        "from": None,
                        "role": "user",
                        "value": None,
                        "content": "<image>\nWhat color is the square?",
                    },
                    {
                        "from": None,
                        "role": "assistant",
                        "value": None,
                        "content": "blue",
                    },
                ]
            ).encode("utf-8"),
        }
    )

    tokenizer = TextTokenizer(
        tokenizer_name="qwen3",
        context_length=None,
        image_placeholder="<image>",
    )
    assert result is not None
    answer_tokens = tokenizer.tokenizer.encode("blue", add_special_tokens=False)
    valid_labels = result["text_targets"][result["text_targets"] != -100].tolist()

    assert valid_labels[:-1] == answer_tokens
    assert valid_labels[-1] == tokenizer.tokenizer.convert_tokens_to_ids("<|im_end|>")


def test_image_vqa_process_fn_supervises_all_assistant_turns_for_multiturn_chat(fake_qwen_tokenizer: None) -> None:
    """Multi-turn VQA preprocessing should keep every assistant response supervised."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        TextTokenizer,
        image_vqa_process_fn,
    )

    process_fn = image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    conversations = [
        {"from": "human", "value": "<image>\nWhat color is the square?"},
        {"from": "gpt", "value": "blue"},
        {"from": "human", "value": "What shape is it?"},
        {"from": "gpt", "value": "square"},
    ]
    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(conversations).encode("utf-8"),
        }
    )

    tokenizer = TextTokenizer(
        tokenizer_name="qwen3",
        context_length=None,
        image_placeholder="<image>",
    )
    im_end_id = tokenizer.tokenizer.convert_tokens_to_ids("<|im_end|>")
    expected_valid_labels = (
        tokenizer.tokenizer.encode("blue", add_special_tokens=False)
        + [im_end_id]
        + tokenizer.tokenizer.encode("square", add_special_tokens=False)
        + [im_end_id]
    )

    assert result is not None
    valid_labels = result["text_targets"][result["text_targets"] != -100].tolist()

    assert valid_labels == expected_valid_labels
    assert torch.all(result["image_patch_indices"] >= 0)


def test_image_vqa_process_fn_allows_cross_turn_reuse_but_rejects_same_turn_duplicates(
    monkeypatch: MonkeyPatch,
) -> None:
    """One visual may be reused across dialog turns, but one turn cannot claim it twice."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeQwenInnerTokenizer:
        pad_token_id = 0
        eos_token_id = 11

        _token_ids = {
            "<|im_start|>": 10,
            "<|im_end|>": 11,
            "<think>": 12,
            "</think>": 13,
            "<|vision_start|>": 20,
            "<|vision_end|>": 21,
            "<|image_pad|>": 22,
        }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [1000 + ord(ch) for ch in text]

    class _FakeQwenTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeQwenInnerTokenizer()
            self.pad_token_id = 0

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeQwenTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat color is it?"},
                    {"from": "gpt", "value": "blue"},
                    {"from": "human", "value": "<image>\nWhat shape is it?"},
                    {"from": "gpt", "value": "square"},
                ]
            ).encode("utf-8"),
        }
    )

    assert result is not None
    assert torch.all(result["image_patch_indices"] >= 0)
    assert len(result["image_token_counts_by_visual"]) == 1
    assert sum(result["image_token_counts_by_visual"]) == int(result["image_patch_indices"].numel())

    from cosmos_framework.data.tokenizer.visual.vlm_image_vqa_adapter import adapt_vlm_image_vqa_sample

    adapted = adapt_vlm_image_vqa_sample(
        {
            "texts": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "image_0"},
                        {"type": "text", "text": "What color is it?"},
                    ],
                },
                {"role": "assistant", "content": "blue"},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "image_0"},
                        {"type": "text", "text": "What shape is it?"},
                    ],
                },
                {"role": "assistant", "content": "square"},
            ],
            "media": {"image_0": pil_image},
        }
    )
    assert adapted is not None
    assert len(adapted["images"]) == 1

    adapted_result = process_fn(adapted)

    assert adapted_result is not None
    assert adapted_result["feats"].shape == result["feats"].shape
    assert int((adapted_result["text_inputs"] == 22).sum().item()) == int(adapted_result["image_patch_indices"].numel())
    assert int((adapted_result["text_inputs"] == 22).sum().item()) == int((result["text_inputs"] == 22).sum().item())

    second_pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    adapted_multi_visual = adapt_vlm_image_vqa_sample(
        {
            "texts": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "image_0"},
                        {"type": "text", "text": "What color is the first image?"},
                    ],
                },
                {"role": "assistant", "content": "blue"},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "image_0"},
                        {"type": "text", "text": "What shape is it?"},
                    ],
                },
                {"role": "assistant", "content": "square"},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "image_1"},
                        {"type": "text", "text": "What about the second image?"},
                    ],
                },
                {"role": "assistant", "content": "different"},
            ],
            "media": {"image_0": pil_image, "image_1": second_pil_image},
        }
    )
    assert adapted_multi_visual is not None
    assert len(adapted_multi_visual["images"]) == 2
    assert json.loads(adapted_multi_visual["conversations"])[2]["value"].count("<image>") == 0

    adapted_multi_visual_result = process_fn(adapted_multi_visual)

    assert adapted_multi_visual_result is not None
    assert len(adapted_multi_visual_result["image_token_counts_by_visual"]) == 2
    assert sum(adapted_multi_visual_result["image_token_counts_by_visual"]) == int(
        adapted_multi_visual_result["image_patch_indices"].numel()
    )
    assert int((adapted_multi_visual_result["text_inputs"] == 22).sum().item()) == int(
        adapted_multi_visual_result["image_patch_indices"].numel()
    )
    assert adapted_multi_visual_result["feats"].shape[0] == 2 * result["feats"].shape[0]

    malformed_result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat color is it? <image>"},
                    {"from": "gpt", "value": "blue"},
                ]
            ).encode("utf-8"),
        }
    )

    assert malformed_result is None

    structured_duplicate_result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "image_0.png"}},
                            {"type": "image_url", "image_url": {"url": "image_0.png"}},
                            {"type": "text", "text": "What color is it?"},
                        ],
                    },
                    {"role": "assistant", "content": "blue"},
                ]
            ).encode("utf-8"),
        }
    )

    assert structured_duplicate_result is None


def test_image_vqa_process_fn_skips_truncated_nested_image_payload(monkeypatch: MonkeyPatch) -> None:
    """A corrupt image nested in VQA media should skip one sample, not kill its worker."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeQwenInnerTokenizer:
        pad_token_id = 0
        eos_token_id = 11

        _token_ids = {
            "<|im_start|>": 10,
            "<|im_end|>": 11,
            "<think>": 12,
            "</think>": 13,
            "<|vision_start|>": 20,
            "<|vision_end|>": 21,
            "<|image_pad|>": 22,
        }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [1000 + ord(ch) for ch in text]

    class _FakeQwenTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeQwenInnerTokenizer()
            self.pad_token_id = 0

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeQwenTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(64, 64),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        spatial_pool_size=1,
    )

    image_array = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    image_buffer = io.BytesIO()
    Image.fromarray(image_array).save(image_buffer, format="JPEG", quality=90)
    truncated_payload = image_buffer.getvalue()[:-64]

    result = process_fn(
        {
            "__url__": "s3://bucket/shard.tar",
            "__key__": "sample-7",
            "image": truncated_payload,
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat is shown?"},
                    {"from": "gpt", "value": "A test image."},
                ]
            ).encode("utf-8"),
        }
    )

    assert result is None


def test_image_vqa_process_fn_multi_image_uses_densevl_add_vision_id_text(monkeypatch: MonkeyPatch) -> None:
    """Multi-image VQA should use DenseVL/Qwen add_vision_id labels before vision blocks."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeQwenInnerTokenizer:
        pad_token_id = 0
        eos_token_id = 11

        _token_ids = {
            "<|im_start|>": 10,
            "<|im_end|>": 11,
            "<think>": 12,
            "</think>": 13,
            "<|vision_start|>": 20,
            "<|vision_end|>": 21,
            "<|image_pad|>": 22,
        }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [1000 + ord(ch) for ch in text]

    class _FakeQwenTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeQwenInnerTokenizer()
            self.pad_token_id = 0

    def find_subsequence(values: list[int], pattern: list[int]) -> int:
        for start_index in range(len(values) - len(pattern) + 1):
            if values[start_index : start_index + len(pattern)] == pattern:
                return start_index
        return -1

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeQwenTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        spatial_pool_size=1,
    )

    images: list[bytes] = []
    for _ in range(2):
        pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
        img_bytes = io.BytesIO()
        pil_image.save(img_bytes, format="PNG")
        img_bytes.seek(0)
        images.append(img_bytes.getvalue())

    result = process_fn(
        {
            "images": images,
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\n<image>\nCompare them."},
                    {"from": "gpt", "value": "They match."},
                ]
            ).encode("utf-8"),
        }
    )

    tokenizer = _FakeQwenInnerTokenizer()
    assert result is not None
    text_inputs = result["text_inputs"].tolist()
    first_label_start = find_subsequence(text_inputs, tokenizer.encode("Picture 1: "))
    second_label_start = find_subsequence(text_inputs, tokenizer.encode("Picture 2: "))
    assert first_label_start >= 0
    assert second_label_start >= 0
    assert text_inputs[first_label_start + len(tokenizer.encode("Picture 1: "))] == 20
    assert text_inputs[second_label_start + len(tokenizer.encode("Picture 2: "))] == 20


def test_image_vqa_process_fn_uses_edge_ids_for_ordered_mixed_visuals(monkeypatch: MonkeyPatch) -> None:
    """Mixed Nemotron rows should serialize image/video blocks with Edge IDs 19/18."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeQwenInnerTokenizer:
        pad_token_id = 0
        eos_token_id = 11

        _token_ids = {
            "<|im_start|>": 10,
            "<|im_end|>": 11,
            "<think>": 12,
            "</think>": 13,
            "<|vision_start|>": 20,
            "<|vision_end|>": 21,
            "<|image_pad|>": 19,
            "<|video_pad|>": 18,
        }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [1000 + ord(ch) for ch in text]

    class _FakeQwenTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeQwenInnerTokenizer()
            self.pad_token_id = 0

    def contains_subsequence(values: list[int], pattern: list[int]) -> bool:
        return any(values[index : index + len(pattern)] == pattern for index in range(len(values) - len(pattern) + 1))

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeQwenTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="nemotron_2b",
        spatial_pool_size=1,
        use_distinct_media_tokens=True,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)
    video_payload = {
        "videos": [
            Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)),
            Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)),
        ],
        "fps": 1,
    }

    result = process_fn(
        {
            sparse_preprocessors.TOKENIZER_VQA_VISUALS_KEY: [
                {"type": "image", "payload": img_bytes.getvalue()},
                {"type": "video", "payload": video_payload},
            ],
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nCompare it with this clip:\n<image>"},
                    {"from": "gpt", "value": "They differ."},
                ]
            ).encode("utf-8"),
        }
    )

    tokenizer = _FakeQwenInnerTokenizer()
    assert result is not None
    text_inputs = result["text_inputs"].tolist()
    assert text_inputs.count(20) == 2
    assert text_inputs.count(19) == 4
    assert text_inputs.count(18) == 8
    assert not contains_subsequence(text_inputs, tokenizer.encode("Picture 1: "))
    assert not contains_subsequence(text_inputs, tokenizer.encode("Video 1: "))
    assert torch.all(result["image_patch_indices"] >= 0)


def test_image_vqa_process_fn_accepts_multiple_framewise_videos(monkeypatch: MonkeyPatch) -> None:
    """Each video should retain its own ordered frame blocks and timestamp origin."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeQwenInnerTokenizer:
        pad_token_id = 0
        eos_token_id = 11

        _token_ids = {
            "<|im_start|>": 10,
            "<|im_end|>": 11,
            "<think>": 12,
            "</think>": 13,
            "<|vision_start|>": 20,
            "<|vision_end|>": 21,
            "<|image_pad|>": 22,
        }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [1000 + ord(character) for character in text]

    class _FakeQwenTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeQwenInnerTokenizer()
            self.pad_token_id = 0

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeQwenTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(4, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        min_pixels=256,
        max_pixels=256,
        size_factor=8,
        temporal_padding_to=4,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        spatial_pool_size=1,
        video_framewise_image_encoding=True,
    )
    first_video = {
        "videos": [Image.fromarray(np.full((16, 16, 3), frame_value, dtype=np.uint8)) for frame_value in (32, 64, 96)],
        "fps": 2,
        sparse_preprocessors.TOKENIZER_PRESAMPLED_VIDEO_KEY: True,
    }
    second_video = {
        "videos": [Image.fromarray(np.full((16, 16, 3), frame_value, dtype=np.uint8)) for frame_value in (128, 224)],
        "fps": 2,
        sparse_preprocessors.TOKENIZER_PRESAMPLED_VIDEO_KEY: True,
    }

    result = process_fn(
        {
            "videos": [first_video, second_video],
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nCompare it with this clip:\n<image>"},
                    {"from": "gpt", "value": "They differ."},
                ]
            ).encode("utf-8"),
        }
    )

    assert result is not None
    assert result["image_token_counts_by_visual"] == [12, 8]
    assert result["image_token_block_counts_by_visual"] == [[4, 4, 4], [4, 4]]
    assert result["image_token_block_prefixes_by_visual"] == [
        ["<0.0 seconds>", "<0.5 seconds>", "<1.0 seconds>"],
        ["<0.0 seconds>", "<0.5 seconds>"],
    ]
    assert result["visual_media_types"] == ["video", "video"]
    assert torch.unique(result["coords"][:, 0]).tolist() == [0, 1, 2, 3, 4]
    text_inputs = result["text_inputs"].tolist()
    tokenizer = _FakeQwenInnerTokenizer()
    for vision_id in ("Video 1: ", "Video 2: "):
        encoded_vision_id = tokenizer.encode(vision_id)
        assert any(
            text_inputs[start_index : start_index + len(encoded_vision_id)] == encoded_vision_id
            for start_index in range(len(text_inputs) - len(encoded_vision_id) + 1)
        )
    assert text_inputs.count(20) == 5
    assert text_inputs.count(21) == 5
    assert torch.all(result["image_patch_indices"] >= 0)


def test_image_vqa_process_fn_encodes_each_video_frame_as_one_visual_position(
    monkeypatch: MonkeyPatch,
) -> None:
    """Frame-wise mode should preserve source timestamps through both sampling stages."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeQwenInnerTokenizer:
        pad_token_id = 0
        eos_token_id = 11

        _token_ids = {
            "<|im_start|>": 10,
            "<|im_end|>": 11,
            "<think>": 12,
            "</think>": 13,
            "<|vision_start|>": 20,
            "<|vision_end|>": 21,
            "<|image_pad|>": 22,
        }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [1000 + ord(character) for character in text]

    class _FakeQwenTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeQwenInnerTokenizer()
            self.pad_token_id = 0

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeQwenTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(4, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        min_pixels=256,
        max_pixels=256,
        size_factor=8,
        temporal_padding_to=4,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        spatial_pool_size=1,
        video_framewise_image_encoding=True,
        num_frames=5,
    )
    video_payload = {
        "videos": [
            Image.fromarray(np.full((16, 16, 3), frame_value, dtype=np.uint8))
            for frame_value in (32, 64, 96, 128, 160, 192, 224)
        ],
        "fps": 2,
        sparse_preprocessors.TOKENIZER_VIDEO_MAX_POOLED_TOKENS_KEY: 12,
    }
    original_subsample = sparse_preprocessors.subsample_framewise_sparse_video_to_token_budget_with_indices
    original_expand = sparse_preprocessors.expand_frame_patch_features_for_image_encoding
    cap_was_applied = False

    def tracked_subsample(
        feats: torch.Tensor,  # [N,D]
        coords: torch.Tensor,  # [N,4]
        *,
        max_pooled_tokens: int,
        spatial_pool_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # returns feats: [N',D], coords: [N',4], indices: [T']
        nonlocal cap_was_applied
        cap_was_applied = True
        return original_subsample(
            feats,
            coords,
            max_pooled_tokens=max_pooled_tokens,
            spatial_pool_size=spatial_pool_size,
        )

    def tracked_expand(
        frame_features: torch.Tensor,  # [N,D]
        temporal_patch_size: int,
        padding_type: str = "zero",
        neutral_padding_value: float = 0.0,
    ) -> torch.Tensor:  # returns [N,Pt*D]
        assert cap_was_applied
        return original_expand(
            frame_features,
            temporal_patch_size,
            padding_type,
            neutral_padding_value,
        )

    monkeypatch.setattr(
        sparse_preprocessors,
        "subsample_framewise_sparse_video_to_token_budget_with_indices",
        tracked_subsample,
    )
    monkeypatch.setattr(sparse_preprocessors, "expand_frame_patch_features_for_image_encoding", tracked_expand)

    result = process_fn(
        {
            sparse_preprocessors.TOKENIZER_VQA_VISUALS_KEY: [
                {"type": "video", "payload": video_payload},
            ],
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nDescribe the clip."},
                    {"from": "gpt", "value": "Three frames."},
                ]
            ).encode("utf-8"),
        }
    )

    assert result is not None
    assert tuple(result["feats"].shape) == (12, 4 * 8 * 8 * 3)
    assert cap_was_applied
    assert torch.unique(result["coords"][:, 0]).tolist() == [0, 1, 2]
    assert int((result["image_patch_indices"] >= 0).sum().item()) == 12
    assert result["image_token_counts_by_visual"] == [12]
    assert result["image_token_block_counts_by_visual"] == [[4, 4, 4]]
    expected_timestamp_prefixes = ("<0.0 seconds>", "<1.5 seconds>", "<3.0 seconds>")
    assert result["image_token_block_prefixes_by_visual"] == [list(expected_timestamp_prefixes)]
    text_inputs = result["text_inputs"].tolist()
    assert text_inputs.count(20) == 3
    assert text_inputs.count(21) == 3
    for timestamp_prefix in expected_timestamp_prefixes:
        encoded_prefix = _FakeQwenInnerTokenizer().encode(timestamp_prefix)
        assert any(
            text_inputs[start_index : start_index + len(encoded_prefix)] == encoded_prefix
            for start_index in range(len(text_inputs) - len(encoded_prefix) + 1)
        )
    temporal_slots = result["feats"].reshape(12, 4, 8, 8, 3)  # [N,Pt,Ph,Pw,C]
    retained_frame_patch_means = temporal_slots[:, 0].mean(dim=(1, 2, 3)).reshape(3, 4)  # [T,N_frame]
    expected_retained_frame_values = torch.tensor([32, 128, 224], dtype=torch.float32) / 127.5 - 1.0  # [T]
    torch.testing.assert_close(
        retained_frame_patch_means,
        expected_retained_frame_values[:, None].expand_as(retained_frame_patch_means),
    )
    expected_uint8_neutral = torch.full_like(temporal_slots[:, 1:], -1.0 / 255.0)  # [N,Pt-1,Ph,Pw,C]
    torch.testing.assert_close(temporal_slots[:, 1:], expected_uint8_neutral)


def test_image_vqa_process_fn_nemotron_truncates_historical_reasoning(
    monkeypatch: MonkeyPatch,
) -> None:
    """Earlier Nemotron assistant turns should match Dense VL history truncation."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeNemotronInnerTokenizer:
        def __init__(self) -> None:
            self.pad_token_id = 11
            self.eos_token_id = 11
            self.bos_token_id = 1
            self.padding_side = "right"
            self._token_ids = {
                "<|im_start|>": 10,
                "<|im_end|>": 11,
                "<think>": 12,
                "</think>": 13,
                "<|vision_start|>": 20,
                "<|vision_end|>": 21,
                "<|image_pad|>": 22,
            }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            ids: list[int] = []
            cursor = 0
            special_tokens = (("<think>", 12), ("</think>", 13))
            while cursor < len(text):
                for token, token_id in special_tokens:
                    if text.startswith(token, cursor):
                        ids.append(token_id)
                        cursor += len(token)
                        break
                else:
                    ids.append(1000 + ord(text[cursor]))
                    cursor += 1
            return ids

    class _FakeNemotronTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeNemotronInnerTokenizer()
            self.pad_token_id = 0
            self.eos_token_id = 11
            self.bos_token_id = 1

    def _contains_subsequence(values: list[int], pattern: list[int]) -> bool:
        return any(values[index : index + len(pattern)] == pattern for index in range(len(values) - len(pattern) + 1))

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeNemotronTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="nemotron_2b",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat color is the square?"},
                    {"from": "gpt", "value": "<think>\nhidden chain\n</think>\n\nblue"},
                    {"from": "human", "value": "What shape is it?"},
                    {"from": "gpt", "value": "<think>\nvisible final reasoning\n</think>\n\nsquare"},
                ]
            ).encode("utf-8"),
        }
    )

    assert result is not None
    tokenizer = _FakeNemotronInnerTokenizer()
    text_inputs = result["text_inputs"].tolist()
    valid_labels = result["text_targets"][result["text_targets"] != -100].tolist()
    hidden_ids = tokenizer.encode("hidden chain")
    visible_ids = tokenizer.encode("visible final reasoning")
    first_answer_prefix = tokenizer.encode("\n\nblue")
    assert not _contains_subsequence(text_inputs, hidden_ids)
    assert _contains_subsequence(text_inputs, [12, 13] + first_answer_prefix)
    assert _contains_subsequence(valid_labels, first_answer_prefix)
    assert _contains_subsequence(valid_labels, visible_ids)


def test_image_vqa_process_fn_rejects_raw_reasoning_content_without_adapter(
    monkeypatch: MonkeyPatch,
) -> None:
    """Raw reasoning_content must be merged by the VLM adapter before sparse VQA preprocessing."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeNemotronInnerTokenizer:
        def __init__(self) -> None:
            self.pad_token_id = 11
            self.eos_token_id = 11
            self.bos_token_id = 1
            self.padding_side = "right"
            self._token_ids = {
                "<|im_start|>": 10,
                "<|im_end|>": 11,
                "<think>": 12,
                "</think>": 13,
                "<|vision_start|>": 20,
                "<|vision_end|>": 21,
                "<|image_pad|>": 22,
            }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [1000 + ord(ch) for ch in text]

    class _FakeNemotronTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeNemotronInnerTokenizer()
            self.pad_token_id = 0
            self.eos_token_id = 11
            self.bos_token_id = 1

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeNemotronTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="nemotron_2b",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat color is the square?"},
                    {"from": "gpt", "content": "blue", "reasoning_content": "The square looks blue."},
                ]
            ).encode("utf-8"),
        }
    )

    assert result is None


def test_image_vqa_process_fn_nemotron_uses_native_chat_template(
    monkeypatch: MonkeyPatch,
) -> None:
    """Nemotron VQA should use the native chat template delimiters and terminator."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeNemotronInnerTokenizer:
        def __init__(self) -> None:
            self.pad_token_id = 11
            self.eos_token_id = 11
            self.bos_token_id = 1
            self.padding_side = "right"
            self._token_ids = {
                "<|im_start|>": 10,
                "<|im_end|>": 11,
                "<think>": 12,
                "</think>": 13,
                "<|vision_start|>": 20,
                "<|vision_end|>": 21,
                "<|image_pad|>": 22,
            }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [1000 + ord(ch) for ch in text]

    class _FakeNemotronTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeNemotronInnerTokenizer()
            self.pad_token_id = 0
            self.eos_token_id = 11
            self.bos_token_id = 1

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeNemotronTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="nemotron_2b",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat color is the square?"},
                    {"from": "gpt", "value": "blue"},
                ]
            ).encode("utf-8"),
        }
    )

    assert result is not None
    text_inputs = result["text_inputs"].tolist()
    valid_labels = result["text_targets"][result["text_targets"] != -100].tolist()
    valid_image_patch_indices = result["image_patch_indices"][result["image_patch_indices"] >= 0]
    num_image_patches = int(valid_image_patch_indices.numel())

    expected_system_turn = (
        [10]
        + _FakeNemotronInnerTokenizer().encode("system\nYou are a helpful assistant.")
        + [
            11,
            1010,
        ]
    )
    assert text_inputs[: len(expected_system_turn)] == expected_system_turn
    assert text_inputs[0] == 10
    assert text_inputs.count(10) == 3
    vision_block_start = text_inputs.index(20)
    assert text_inputs[vision_block_start] == 20
    assert text_inputs[vision_block_start + 1 : vision_block_start + 1 + num_image_patches] == [22] * num_image_patches
    assert text_inputs[vision_block_start + 1 + num_image_patches] == 21
    user_header_index = text_inputs.index(10, 3)
    assistant_header_index = text_inputs.index(10, user_header_index + 1)
    assistant_prefix_end = assistant_header_index + 1 + len(_FakeNemotronInnerTokenizer().encode("assistant\n"))
    assert text_inputs[user_header_index - 1] == 1010
    assert text_inputs[assistant_prefix_end : assistant_prefix_end + 2] == [12, 13]
    assert result["text_targets"][assistant_prefix_end : assistant_prefix_end + 2].tolist() == [-100, -100]
    assert valid_labels[:4] == [1000 + ord(ch) for ch in "blue"]
    assert valid_labels[-1] == 11
    assert torch.all(result["image_patch_indices"] >= 0)

    replacement_prompt = "Shared train and evaluation prompt."
    replacement_process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="nemotron_2b",
        spatial_pool_size=1,
        system_prompt=replacement_prompt,
        strip_original_system_prompt=True,
    )
    replacement_result = replacement_process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {"from": "system", "value": "Source-specific system prompt."},
                    {"from": "human", "value": "<image>\nWhat color is the square?"},
                    {"from": "gpt", "value": "blue"},
                ]
            ).encode("utf-8"),
        }
    )

    assert replacement_result is not None
    replacement_text_inputs = replacement_result["text_inputs"].tolist()
    expected_replacement_system_turn = (
        [10] + _FakeNemotronInnerTokenizer().encode("system\n" + replacement_prompt) + [11, 1010]
    )
    assert replacement_text_inputs[: len(expected_replacement_system_turn)] == expected_replacement_system_turn


def test_image_vqa_process_fn_nemotron_adds_empty_think_for_reasoning_marker_text(
    monkeypatch: MonkeyPatch,
) -> None:
    """Nemotron should follow Dense VL and only treat real think tags as thinking markers."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeNemotronInnerTokenizer:
        def __init__(self) -> None:
            self.pad_token_id = 11
            self.eos_token_id = 11
            self.bos_token_id = 1
            self.padding_side = "right"
            self._token_ids = {
                "<|im_start|>": 10,
                "<|im_end|>": 11,
                "<think>": 12,
                "</think>": 13,
                "<|vision_start|>": 20,
                "<|vision_end|>": 21,
                "<|image_pad|>": 22,
            }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            ids: list[int] = []
            cursor = 0
            special_tokens = (("<think>", 12), ("</think>", 13))
            while cursor < len(text):
                for token, token_id in special_tokens:
                    if text.startswith(token, cursor):
                        ids.append(token_id)
                        cursor += len(token)
                        break
                else:
                    ids.append(1000 + ord(text[cursor]))
                    cursor += 1
            return ids

    class _FakeNemotronTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeNemotronInnerTokenizer()
            self.pad_token_id = 0
            self.eos_token_id = 11
            self.bos_token_id = 1

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeNemotronTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="nemotron_2b",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat color is the square?"},
                    {"from": "gpt", "value": "<reasoning>blue"},
                ]
            ).encode("utf-8"),
        }
    )

    assert result is not None
    text_inputs = result["text_inputs"].tolist()
    assistant_header_index = text_inputs.index(10, text_inputs.index(10, 3) + 1)
    assistant_prefix_end = assistant_header_index + 1 + len(_FakeNemotronInnerTokenizer().encode("assistant\n"))
    assert text_inputs[assistant_prefix_end : assistant_prefix_end + 3] == [12, 13, 1000 + ord("<")]
    assert result["text_targets"][assistant_prefix_end : assistant_prefix_end + 3].tolist() == [
        -100,
        -100,
        1000 + ord("<"),
    ]


def test_image_vqa_process_fn_nemotron_masks_leading_think_in_reasoning_row(
    monkeypatch: MonkeyPatch,
) -> None:
    """Nemotron VQA should mask the reasoning generation prompt prefix."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeNemotronInnerTokenizer:
        def __init__(self) -> None:
            self.pad_token_id = 11
            self.eos_token_id = 11
            self.bos_token_id = 1
            self.padding_side = "right"
            self._token_ids = {
                "<|im_start|>": 10,
                "<|im_end|>": 11,
                "<think>": 12,
                "</think>": 13,
                "<|vision_start|>": 20,
                "<|vision_end|>": 21,
                "<|image_pad|>": 22,
            }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            ids: list[int] = []
            cursor = 0
            special_tokens = (("<think>", 12), ("</think>", 13))
            while cursor < len(text):
                for token, token_id in special_tokens:
                    if text.startswith(token, cursor):
                        ids.append(token_id)
                        cursor += len(token)
                        break
                else:
                    ids.append(1000 + ord(text[cursor]))
                    cursor += 1
            return ids

    class _FakeNemotronTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeNemotronInnerTokenizer()
            self.pad_token_id = 0
            self.eos_token_id = 11
            self.bos_token_id = 1

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeNemotronTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="nemotron_2b",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat color is the square?"},
                    {"from": "gpt", "value": "<think>\ninspect color\n</think>\n\nblue"},
                ]
            ).encode("utf-8"),
        }
    )

    assert result is not None
    text_inputs = result["text_inputs"].tolist()
    assistant_header_index = text_inputs.index(10, text_inputs.index(10, 3) + 1)
    assistant_prefix_end = assistant_header_index + 1 + len(_FakeNemotronInnerTokenizer().encode("assistant\n"))
    assert text_inputs[assistant_prefix_end : assistant_prefix_end + 3] == [12, 1010, 1000 + ord("i")]
    assert result["text_targets"][assistant_prefix_end : assistant_prefix_end + 3].tolist() == [
        -100,
        1010,
        1000 + ord("i"),
    ]
    end_think_index = text_inputs.index(13, assistant_prefix_end + 1)
    assert result["text_targets"][end_think_index].item() == 13
    assert text_inputs[assistant_prefix_end : assistant_prefix_end + 2] != [12, 13]


def test_image_vqa_process_fn_nemotron_masks_literal_empty_think_pair(
    monkeypatch: MonkeyPatch,
) -> None:
    """Literal empty-think target text should mask both think markers."""
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors

    class _FakeNemotronInnerTokenizer:
        def __init__(self) -> None:
            self.pad_token_id = 11
            self.eos_token_id = 11
            self.bos_token_id = 1
            self.padding_side = "right"
            self._token_ids = {
                "<|im_start|>": 10,
                "<|im_end|>": 11,
                "<think>": 12,
                "</think>": 13,
                "<|vision_start|>": 20,
                "<|vision_end|>": 21,
                "<|image_pad|>": 22,
            }

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._token_ids[token]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            ids: list[int] = []
            cursor = 0
            special_tokens = (("<think>", 12), ("</think>", 13))
            while cursor < len(text):
                for token, token_id in special_tokens:
                    if text.startswith(token, cursor):
                        ids.append(token_id)
                        cursor += len(token)
                        break
                else:
                    ids.append(1000 + ord(text[cursor]))
                    cursor += 1
            return ids

    class _FakeNemotronTextTokenizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.tokenizer = _FakeNemotronInnerTokenizer()
            self.pad_token_id = 0
            self.eos_token_id = 11
            self.bos_token_id = 1

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeNemotronTextTokenizer)

    process_fn = sparse_preprocessors.image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="nemotron_2b",
        spatial_pool_size=1,
    )

    pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    result = process_fn(
        {
            "image": img_bytes.getvalue(),
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat color is the square?"},
                    {"from": "gpt", "value": "<think></think>blue"},
                ]
            ).encode("utf-8"),
        }
    )

    assert result is not None
    text_inputs = result["text_inputs"].tolist()
    assistant_header_index = text_inputs.index(10, text_inputs.index(10, 3) + 1)
    assistant_prefix_end = assistant_header_index + 1 + len(_FakeNemotronInnerTokenizer().encode("assistant\n"))
    assert text_inputs[assistant_prefix_end : assistant_prefix_end + 3] == [12, 13, 1000 + ord("b")]
    assert result["text_targets"][assistant_prefix_end : assistant_prefix_end + 3].tolist() == [
        -100,
        -100,
        1000 + ord("b"),
    ]


def test_sparse_pack_collate_fn_preserves_multiturn_vqa_supervision(fake_qwen_tokenizer: None) -> None:
    """Packed VQA batches should keep all multi-turn assistant tokens valid."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import image_vqa_process_fn

    process_fn = image_vqa_process_fn(
        patch_size=(1, 8, 8),
        min_resolution=(16, 16),
        max_resolution=(16, 16),
        size_factor=8,
        temporal_padding_to=1,
        max_seq_len=None,
        random_crop=False,
        random_resolution=False,
        tokenizer_name="qwen3",
        spatial_pool_size=1,
    )

    def _make_image_bytes() -> bytes:
        pil_image = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")
        buffer.seek(0)
        return buffer.getvalue()

    sample_a = process_fn(
        {
            "image": _make_image_bytes(),
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat color is the square?"},
                    {"from": "gpt", "value": "blue"},
                    {"from": "human", "value": "What shape is it?"},
                    {"from": "gpt", "value": "square"},
                ]
            ).encode("utf-8"),
        }
    )
    sample_b = process_fn(
        {
            "image": _make_image_bytes(),
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nWhat color is the circle?"},
                    {"from": "gpt", "value": "red"},
                ]
            ).encode("utf-8"),
        }
    )
    assert sample_a is not None
    assert sample_b is not None

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=512,
        packed_batch_size=1,
        pad_token_id=0,
        output_segment_ids=True,
        pad_to_max_seq_len=False,
    )
    packed = collate_fn([sample_a, sample_b])

    shift_targets = packed["text_targets"][..., 1:].clone()
    segment_ids = packed["segment_ids"]
    same_segment = (segment_ids[..., 1:] >= 0) & (segment_ids[..., :-1] >= 0)
    same_segment &= segment_ids[..., 1:] == segment_ids[..., :-1]
    shift_targets = shift_targets.masked_fill(~same_segment, -100)

    expected_valid = int((sample_a["text_targets"][1:] != -100).sum() + (sample_b["text_targets"][1:] != -100).sum())

    expected_seq_len = sample_a["text_inputs"].shape[0] + sample_b["text_inputs"].shape[0]
    assert packed["text_inputs"].shape == (1, expected_seq_len)
    assert packed["segment_ids"].shape == (1, expected_seq_len)
    assert shift_targets.ne(-100).sum().item() == expected_valid
    assert packed["segment_ids"][0, 0].item() == 0
    assert torch.any(packed["segment_ids"][0] == 1)


# ============================================================================
# Test: imagenet_zeroshot_process_fn
# ============================================================================


def test_imagenet_zeroshot_process_fn_with_pil():
    """Test imagenet_zeroshot_process_fn with PIL Image input."""
    import json

    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        imagenet_zeroshot_process_fn,
    )

    # Create preprocessing function with standard config
    process_fn = imagenet_zeroshot_process_fn(
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        size_factor=16,
        temporal_padding_to=1,
        padding_type="zero",
        random_crop=False,
        random_resolution=False,
        label_json_key="simple_label",
    )

    # Create mock sample with PIL image (using extension key format)
    # Use text class name for zero-shot classification
    pil_image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    sample = {
        "jpeg": pil_image,
        "json": json.dumps({"simple_label": "tench"}).encode("utf-8"),
    }

    # Process
    result = process_fn(sample)

    # Check result keys
    assert "feats" in result, "Missing 'feats' in result"
    assert "coords" in result, "Missing 'coords' in result"
    assert "label" in result, "Missing 'label' in result"

    # Check shapes
    assert result["feats"].dim() == 2, "feats should be 2D"
    assert result["coords"].dim() == 2, "coords should be 2D"
    assert result["coords"].shape[1] == 4, "coords should have 4 columns (T, H, W, Z)"

    # Check label - zero-shot returns text class name, not integer
    assert result["label"] == "tench", f"Expected label 'tench', got {result['label']}"
    assert isinstance(result["label"], str), "Label should be string for zero-shot"

    # Check expected patch count for 256x256 with patch_size (1, 16, 16)
    expected_patches = (256 // 16) * (256 // 16)  # 16 * 16 = 256
    assert result["feats"].shape[0] == expected_patches, (
        f"Expected {expected_patches} patches, got {result['feats'].shape[0]}"
    )

    print("test_imagenet_zeroshot_process_fn_with_pil PASSED!")


def test_imagenet_zeroshot_process_fn_with_bytes():
    """Test imagenet_zeroshot_process_fn with raw bytes input."""
    import json

    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        imagenet_zeroshot_process_fn,
    )

    process_fn = imagenet_zeroshot_process_fn(
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        size_factor=16,
        random_crop=False,
        random_resolution=False,
        label_json_key="simple_label",
    )

    # Create mock sample with raw bytes (fallback format)
    pil_image = Image.fromarray(np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    sample = {
        "png": img_bytes.getvalue(),  # Raw bytes with extension key
        "json": json.dumps({"simple_label": "goldfish"}).encode("utf-8"),
    }

    # Process
    result = process_fn(sample)

    # Check result
    assert "feats" in result
    assert "coords" in result
    assert "label" in result
    # Zero-shot returns text class name, not integer
    assert result["label"] == "goldfish"
    assert isinstance(result["label"], str)

    print("test_imagenet_zeroshot_process_fn_with_bytes PASSED!")


def test_imagenet_zeroshot_process_fn_with_dict_json():
    """Test imagenet_zeroshot_process_fn with pre-parsed JSON dict."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        imagenet_zeroshot_process_fn,
    )

    process_fn = imagenet_zeroshot_process_fn(
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        size_factor=16,
        random_crop=False,
        random_resolution=False,
        label_json_key="simple_label",
    )

    # Create mock sample with dict json (pre-parsed)
    # Use text class name for zero-shot classification
    pil_image = Image.fromarray(np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8))
    sample = {
        "jpeg": pil_image,
        "json": {"simple_label": "white shark"},  # Pre-parsed dict with text label
    }

    # Process
    result = process_fn(sample)

    # Check result
    assert "feats" in result
    assert "coords" in result
    assert "label" in result
    # Zero-shot returns text class name, not integer
    assert result["label"] == "white shark"
    assert isinstance(result["label"], str)

    print("test_imagenet_zeroshot_process_fn_with_dict_json PASSED!")


def test_imagenet_zeroshot_process_fn_different_extension():
    """Test imagenet_zeroshot_process_fn with different image extension keys."""
    import json

    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        imagenet_zeroshot_process_fn,
    )

    process_fn = imagenet_zeroshot_process_fn(
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        size_factor=16,
        random_crop=False,
        random_resolution=False,
        label_json_key="simple_label",
    )

    # Create mock sample with webp extension key
    # Use text class name for zero-shot classification
    pil_image = Image.fromarray(np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8))
    sample = {
        "webp": pil_image,  # Different extension key
        "json": json.dumps({"simple_label": "tiger shark"}).encode("utf-8"),
    }

    # Process
    result = process_fn(sample)

    # Check result
    assert "feats" in result
    assert "coords" in result
    assert "label" in result
    # Zero-shot returns text class name, not integer
    assert result["label"] == "tiger shark"
    assert isinstance(result["label"], str)

    print("test_imagenet_zeroshot_process_fn_different_extension PASSED!")


# ============================================================================
# Test: imagenet_reconstruction_process_fn
# ============================================================================


def test_imagenet_reconstruction_process_fn():
    """Test imagenet_reconstruction_process_fn (no labels)."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        imagenet_reconstruction_process_fn,
    )

    process_fn = imagenet_reconstruction_process_fn(
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        size_factor=16,
        temporal_padding_to=1,
        padding_type="zero",
        random_crop=False,
        random_resolution=False,
    )

    # Create mock sample with PIL image (using extension key)
    pil_image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    sample = {
        "jpeg": pil_image,
        # No labels - reconstruction only
    }

    # Process
    result = process_fn(sample)

    # Check result keys (no label for reconstruction)
    assert "feats" in result, "Missing 'feats' in result"
    assert "coords" in result, "Missing 'coords' in result"
    assert "label" not in result, "Reconstruction should not have 'label'"

    # Check shapes
    assert result["feats"].dim() == 2, "feats should be 2D"
    assert result["coords"].dim() == 2, "coords should be 2D"
    assert result["coords"].shape[1] == 4, "coords should have 4 columns (T, H, W, Z)"

    # Check expected patch count
    expected_patches = (256 // 16) * (256 // 16)  # 256
    assert result["feats"].shape[0] == expected_patches

    print("test_imagenet_reconstruction_process_fn PASSED!")


def test_imagenet_reconstruction_process_fn_bytes():
    """Test imagenet_reconstruction_process_fn with bytes input."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        imagenet_reconstruction_process_fn,
    )

    process_fn = imagenet_reconstruction_process_fn(
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(512, 512),
        size_factor=16,
        random_crop=False,
        random_resolution=False,
    )

    # Create mock sample with raw bytes
    pil_image = Image.fromarray(np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    pil_image.save(img_bytes, format="JPEG")
    img_bytes.seek(0)

    sample = {
        "jpg": img_bytes.getvalue(),  # Raw bytes with extension key
    }

    # Process
    result = process_fn(sample)

    # Check result
    assert "feats" in result
    assert "coords" in result
    assert "label" not in result

    print("test_imagenet_reconstruction_process_fn_bytes PASSED!")


# ============================================================================
# Test: calculate_pooled_patch_count
# ============================================================================


def test_calculate_pooled_patch_count():
    """Test patch count calculation for spatial pooling."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        calculate_pooled_patch_count,
    )

    # Create coords for 4x4 grid (16 patches) single frame
    coords = torch.zeros(16, 4, dtype=torch.int32)
    idx = 0
    for h in range(4):
        for w in range(4):
            coords[idx, 0] = 0  # T
            coords[idx, 1] = h  # H
            coords[idx, 2] = w  # W
            coords[idx, 3] = 0  # Z
            idx += 1

    # No pooling
    count = calculate_pooled_patch_count(coords, pool_size=1)
    assert count == 16, f"Expected 16 patches with no pooling, got {count}"

    # 2x2 pooling: 4x4 -> 2x2 = 4 patches
    count = calculate_pooled_patch_count(coords, pool_size=2)
    assert count == 4, f"Expected 4 patches with 2x2 pooling, got {count}"

    # 4x4 pooling: 4x4 -> 1x1 = 1 patch
    count = calculate_pooled_patch_count(coords, pool_size=4)
    assert count == 1, f"Expected 1 patch with 4x4 pooling, got {count}"

    print("test_calculate_pooled_patch_count PASSED!")


def test_prepare_dense_media_preserves_full_frame_grounding_geometry() -> None:
    """Grounding VQA resize must retain boundary content and normalized point locations."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import _prepare_dense_media

    height, width = 333, 500
    image = torch.zeros(height, width, 3, dtype=torch.float32)  # [H,W,3]
    image[:, 0, 1] = 255.0  # [H]
    image[:, -1, 2] = 255.0  # [H]
    point_y, point_x = 83, 401
    image[point_y - 4 : point_y + 5, point_x - 4 : point_x + 5, 0] = 255.0  # [9,9]

    prepared = _prepare_dense_media(
        image=image,
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(4096, 4096),
        min_pixels=65_536,
        max_pixels=6_000_000,
        size_factor=32,
        random_crop=False,
        random_resolution=False,
        no_255norm=True,
        preserve_spatial_geometry=True,
    )  # [1,H',W',3]

    assert prepared.shape == (1, 320, 512, 3)
    assert float(prepared[0, :, 0, 1].max()) > 100.0
    assert float(prepared[0, :, -1, 2].max()) > 100.0
    red_mask = prepared[0, :, :, 0] > 100.0  # [H',W']
    red_coordinates = red_mask.nonzero()  # [N,2]
    normalized_y = float(red_coordinates[:, 0].float().mean() / prepared.shape[1])
    normalized_x = float(red_coordinates[:, 1].float().mean() / prepared.shape[2])
    assert normalized_y == pytest.approx(point_y / height, abs=0.01)
    assert normalized_x == pytest.approx(point_x / width, abs=0.01)


def test_prepare_dense_media_full_frame_random_resolution_keeps_pixel_bounds(
    monkeypatch: MonkeyPatch,
) -> None:
    """Full-frame random resolution must keep the configured pixel floor after grid alignment."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import _prepare_dense_media

    monkeypatch.setattr(np.random, "uniform", lambda low, high: low)

    image = torch.zeros(1200, 600, 3, dtype=torch.float32)  # [H,W,C]
    prepared = _prepare_dense_media(
        image=image,
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(4096, 4096),
        min_pixels=65_536,
        max_pixels=6_000_000,
        size_factor=32,
        random_crop=False,
        random_resolution=True,
        preserve_spatial_geometry=True,
    )  # [1,H',W',3]

    resized_pixels = int(prepared.shape[1] * prepared.shape[2])
    assert resized_pixels >= 65_536
    assert resized_pixels <= 6_000_000


def test_full_frame_resize_rejects_extreme_aspect_ratio_before_allocation() -> None:
    """Malformed panoramic inputs must not expand beyond the configured pixel cap."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        _round_full_frame_resize_dimensions,
    )

    with pytest.raises(ValueError, match="aspect ratio"):
        _round_full_frame_resize_dimensions(
            1,
            1_000_000,
            size_factor=32,
            min_pixels=65_536,
            max_pixels=6_000_000,
        )


# ============================================================================
# Integration Test: Full Pipeline
# ============================================================================


def test_full_pipeline_integration():
    """Integration test: process_image -> collate -> batch format.

    Verifies the full data pipeline produces output compatible with the model.
    """
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image

    # Standard config params
    patch_size = (1, 16, 16)
    min_resolution = (64, 64)
    max_resolution = (512, 512)
    size_factor = 16

    # Create test images
    images = [
        torch.rand(128, 128, 3) * 255,
        torch.rand(256, 192, 3) * 255,  # Non-square
    ]

    # Process each image
    samples = []
    for img in images:
        feats, coords = process_image(
            img,
            patch_size=patch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            square_image_length=None,
            size_factor=size_factor,
            random_crop=False,
            random_resolution=False,
        )
        samples.append(
            {
                "feats": feats,
                "coords": coords,
                "text_inputs": torch.randint(0, 1000, (64,)),
                "text_targets": torch.randint(0, 1000, (64,)),
            }
        )

    # Collate
    collate_fn = get_sparse_stack_collate_fn(
        collate_keys=["text_inputs", "text_targets"],
        concat_keys=["feats", "coords"],
    )

    batch = collate_fn(samples)

    # Verify batch format
    assert "feats" in batch
    assert "coords" in batch
    assert "text_inputs" in batch
    assert "text_targets" in batch

    # Check shapes
    assert batch["text_inputs"].shape[0] == 2  # Batch size
    assert batch["text_inputs"].shape[1] == 64  # Sequence length
    assert batch["coords"].shape[1] == 5  # (batch_idx, T, H, W, Z)

    # Check feature dimension matches expected config
    # patch_size = (1, 16, 16), channels = 3 -> feat_dim = 768
    assert batch["feats"].shape[1] == 768, f"Expected feat_dim 768, got {batch['feats'].shape[1]}"

    print("test_full_pipeline_integration PASSED!")

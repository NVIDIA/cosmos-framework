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

"""Tests for tokenizer recipe-system datacollection resolution."""

from collections.abc import Iterator
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


class _FakeCursor:
    """Minimal cursor stub for recipe dataset provider tests."""

    def __init__(self) -> None:
        self._last_sql: str | None = None

    def execute(self, sql: str) -> None:
        self._last_sql = sql

    def fetchall(self) -> list[SimpleNamespace]:
        if self._last_sql == "DATASOURCE_SQL":
            return [
                SimpleNamespace(datasource_name="image_source_a", sensitivity="nonsensitive", ratio=1.5),
                SimpleNamespace(datasource_name="image_source_b", sensitivity="sensitive", ratio=0.75),
            ]
        if self._last_sql == "WDINFO_SQL::image_source_a":
            return [
                SimpleNamespace(wdinfo="wdinfo/source_a/resolution_1080_part0.json"),
                SimpleNamespace(wdinfo="wdinfo/source_a/resolution_lt_720_part1.json"),
            ]
        if self._last_sql == "WDINFO_SQL::image_source_b":
            return [
                SimpleNamespace(wdinfo="wdinfo/source_b/resolution_1080_part0.json"),
            ]
        raise AssertionError(f"Unexpected SQL query: {self._last_sql}")


@pytest.fixture(autouse=True)
def restore_tokenizer_dataset_info_cache() -> Iterator[None]:
    """Keep recipe datacollection cache isolated across tests."""
    from cosmos_framework.data.tokenizer.visual.recipe_dataset_provider import (
        clear_tokenizer_dataset_info_cache,
    )

    clear_tokenizer_dataset_info_cache()
    yield
    clear_tokenizer_dataset_info_cache()


def test_get_tokenizer_dataset_infos_from_datacollection_rank0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 0 should query dirdb and forward normalized datasource entries."""
    from cosmos_framework.data.tokenizer.visual import recipe_dataset_provider

    captured: dict[str, object] = {}

    def fake_create_dataset_infos_from_recipe_entries(
        datasource_entries: list[dict[str, object]],
        object_store: str,
        data_type: str,
        dataset_resolution_type: str,
    ) -> list[str]:
        captured["datasource_entries"] = datasource_entries
        captured["object_store"] = object_store
        captured["data_type"] = data_type
        captured["dataset_resolution_type"] = dataset_resolution_type
        return ["converted"]

    monkeypatch.setattr(recipe_dataset_provider.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_available", lambda: False)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(recipe_dataset_provider, "get_datasource_sql", lambda *args, **kwargs: "DATASOURCE_SQL")
    monkeypatch.setattr(
        recipe_dataset_provider,
        "get_wdinfo_sql",
        lambda datasource, *args, **kwargs: f"WDINFO_SQL::{datasource}",
    )
    monkeypatch.setattr(
        recipe_dataset_provider,
        "create_dataset_infos_from_recipe_entries",
        fake_create_dataset_infos_from_recipe_entries,
    )

    result = recipe_dataset_provider.get_tokenizer_dataset_infos_from_datacollection(
        datacollection_name="tok_image_collection",
        object_store="s3",
        data_type="image",
        dataset_resolution_type="gt1080p",
        split="train",
        postgres_cursor=_FakeCursor(),
    )

    assert result == ["converted"]
    assert captured["object_store"] == "s3"
    assert captured["data_type"] == "image"
    assert captured["dataset_resolution_type"] == "gt1080p"
    assert captured["datasource_entries"] == [
        {
            "datasource_name": "image_source_a",
            "sensitivity": "nonsensitive",
            "ratio": 1.5,
            "text_only": False,
            "wdinfo_paths": [
                "wdinfo/source_a/resolution_1080_part0.json",
            ],
        },
        {
            "datasource_name": "image_source_b",
            "sensitivity": "sensitive",
            "ratio": 0.75,
            "text_only": False,
            "wdinfo_paths": [
                "wdinfo/source_b/resolution_1080_part0.json",
            ],
        },
    ]


def test_recipe_limits_apply_after_deterministic_sort(monkeypatch: pytest.MonkeyPatch) -> None:
    """Database row order must not affect limited source membership."""
    from cosmos_framework.data.tokenizer.visual import recipe_dataset_provider

    class UnorderedCursor:
        def __init__(self) -> None:
            self._last_sql = ""

        def execute(self, sql: str) -> None:
            self._last_sql = sql

        def fetchall(self) -> list[SimpleNamespace]:
            if self._last_sql == "DATASOURCE_SQL":
                return [
                    SimpleNamespace(datasource_name="source_c", sensitivity="nonsensitive", ratio=1.0),
                    SimpleNamespace(datasource_name="source_a", sensitivity="nonsensitive", ratio=1.0),
                    SimpleNamespace(datasource_name="source_b", sensitivity="nonsensitive", ratio=1.0),
                ]
            datasource = self._last_sql.removeprefix("WDINFO_SQL::")
            return [
                SimpleNamespace(wdinfo=f"wdinfo/{datasource}/z.json"),
                SimpleNamespace(wdinfo=f"wdinfo/{datasource}/a.json"),
            ]

    monkeypatch.setattr(recipe_dataset_provider.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_available", lambda: False)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(recipe_dataset_provider, "get_datasource_sql", lambda *args, **kwargs: "DATASOURCE_SQL")
    monkeypatch.setattr(
        recipe_dataset_provider,
        "get_wdinfo_sql",
        lambda datasource, *args, **kwargs: f"WDINFO_SQL::{datasource}",
    )

    entries = recipe_dataset_provider._fetch_recipe_datasource_entries(
        datacollection_name="collection",
        object_store="gcp",
        data_type="video",
        postgres_cursor=UnorderedCursor(),
        max_datasources=2,
        max_wdinfo_per_datasource=1,
    )

    assert [entry["datasource_name"] for entry in entries] == ["source_a", "source_b"]
    assert [entry["wdinfo_paths"] for entry in entries] == [
        ["wdinfo/source_a/a.json"],
        ["wdinfo/source_b/a.json"],
    ]


def test_recipe_wdinfo_limit_applies_after_resolution_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ineligible sorted paths must not consume the per-datasource cap."""
    from cosmos_framework.data.tokenizer.visual import recipe_dataset_provider

    class ResolutionCursor:
        def __init__(self) -> None:
            self._last_sql = ""

        def execute(self, sql: str) -> None:
            self._last_sql = sql

        def fetchall(self) -> list[SimpleNamespace]:
            if self._last_sql == "DATASOURCE_SQL":
                return [SimpleNamespace(datasource_name="source", sensitivity="nonsensitive", ratio=1.0)]
            return [
                SimpleNamespace(wdinfo="wdinfo/source/resolution_256/a.json"),
                SimpleNamespace(wdinfo="wdinfo/source/resolution_480/z.json"),
                SimpleNamespace(wdinfo="wdinfo/source/resolution_720/b.json"),
            ]

    monkeypatch.setattr(recipe_dataset_provider.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_available", lambda: False)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(recipe_dataset_provider, "get_datasource_sql", lambda *args, **kwargs: "DATASOURCE_SQL")
    monkeypatch.setattr(recipe_dataset_provider, "get_wdinfo_sql", lambda *args, **kwargs: "WDINFO_SQL")

    entries = recipe_dataset_provider._fetch_recipe_datasource_entries(
        datacollection_name="collection",
        object_store="gcp",
        data_type="video",
        dataset_resolution_type="gt480p",
        postgres_cursor=ResolutionCursor(),
        max_wdinfo_per_datasource=1,
    )

    assert entries[0]["wdinfo_paths"] == ["wdinfo/source/resolution_480/z.json"]


def test_rank_zero_dataset_info_resolution_avoids_nonzero_rank_wdinfo_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional rank-zero conversion must broadcast without reading wdinfo on peers."""
    from cosmos_framework.data.tokenizer.visual import recipe_dataset_provider

    datasource_entries = [
        {
            "datasource_name": "source",
            "sensitivity": "nonsensitive",
            "ratio": 1.0,
            "text_only": False,
            "wdinfo_paths": ["wdinfo/source/a.json"],
        }
    ]

    def fake_broadcast_object_list(payload: list[object], src: int) -> None:
        assert src == 0
        payload[0] = ["rank-zero-dataset-info"]

    monkeypatch.setattr(recipe_dataset_provider.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_available", lambda: True)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(recipe_dataset_provider.dist, "broadcast_object_list", fake_broadcast_object_list)
    monkeypatch.setattr(
        recipe_dataset_provider,
        "_fetch_recipe_datasource_entries",
        lambda **_kwargs: datasource_entries,
    )
    monkeypatch.setattr(
        recipe_dataset_provider,
        "create_dataset_infos_from_recipe_entries",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("Nonzero rank must not read wdinfo metadata")),
    )

    result = recipe_dataset_provider.get_tokenizer_dataset_infos_from_datacollection(
        datacollection_name="collection",
        object_store="gcp",
        data_type="video",
        resolve_dataset_infos_on_rank0=True,
    )

    assert result == ["rank-zero-dataset-info"]


def test_get_tokenizer_dataset_infos_from_datacollection_reuses_process_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equivalent recipe datacollection requests should avoid repeated DB resolution."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo
    from cosmos_framework.data.tokenizer.visual import recipe_dataset_provider

    cursor_calls = 0

    def fake_get_recipe_cursor(*args: object, **kwargs: object) -> _FakeCursor:
        nonlocal cursor_calls
        cursor_calls += 1
        return _FakeCursor()

    monkeypatch.setattr(recipe_dataset_provider.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_available", lambda: False)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(recipe_dataset_provider, "get_recipe_cursor", fake_get_recipe_cursor)
    monkeypatch.setattr(recipe_dataset_provider, "get_datasource_sql", lambda *args, **kwargs: "DATASOURCE_SQL")
    monkeypatch.setattr(
        recipe_dataset_provider,
        "get_wdinfo_sql",
        lambda datasource, *args, **kwargs: f"WDINFO_SQL::{datasource}",
    )
    monkeypatch.setattr(
        recipe_dataset_provider,
        "create_dataset_infos_from_recipe_entries",
        lambda datasource_entries, object_store, data_type, dataset_resolution_type: [
            DatasetInfo(
                object_store_config=ObjectStoreConfig(),
                wdinfo=["wdinfo/source_a/resolution_1080_part0.json"],
                opts={"aspect_ratio": "1:1"},
            )
        ],
    )

    first = recipe_dataset_provider.get_tokenizer_dataset_infos_from_datacollection(
        datacollection_name="tok_image_collection",
        object_store="s3",
        data_type="image",
        dataset_resolution_type="gt1080p",
        split="train",
    )
    second = recipe_dataset_provider.get_tokenizer_dataset_infos_from_datacollection(
        datacollection_name="tok_image_collection",
        object_store="s3",
        data_type="image",
        dataset_resolution_type="gt1080p",
        split="train",
    )
    recipe_dataset_provider.get_tokenizer_dataset_infos_from_datacollection(
        datacollection_name="tok_image_collection",
        object_store="s3",
        data_type="image",
        dataset_resolution_type="gt1080p",
        split="train",
        max_datasources=1,
    )

    assert cursor_calls == 2
    assert first is not second
    assert first[0] is second[0]


def test_get_tokenizer_dataset_infos_from_datacollection_non_rank0_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-rank0 workers should consume broadcasted datasource entries without DB access."""
    from cosmos_framework.data.tokenizer.visual import recipe_dataset_provider

    def fake_broadcast_object_list(payload: list[object], src: int) -> None:
        assert src == 0
        payload[0] = [
            {
                "datasource_name": "video_source_a",
                "sensitivity": "sensitive",
                "ratio": 1.0,
                "wdinfo_paths": ["wdinfo/video_a/resolution_1080_part0.json"],
            }
        ]

    monkeypatch.setattr(recipe_dataset_provider.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_available", lambda: True)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(recipe_dataset_provider.dist, "broadcast_object_list", fake_broadcast_object_list)
    monkeypatch.setattr(
        recipe_dataset_provider,
        "get_recipe_cursor",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Non-rank0 should not query DB")),
    )
    monkeypatch.setattr(
        recipe_dataset_provider,
        "create_dataset_infos_from_recipe_entries",
        lambda datasource_entries, object_store, data_type, dataset_resolution_type: ["broadcast-converted"],
    )

    result = recipe_dataset_provider.get_tokenizer_dataset_infos_from_datacollection(
        datacollection_name="tok_video_collection",
        object_store="s3",
        data_type="video",
        dataset_resolution_type="gt1080p",
        split="train",
    )

    assert result == ["broadcast-converted"]


def test_get_tokenizer_dataset_infos_from_datacollection_raises_on_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty datacollections should fail loudly instead of silently building empty datasets."""
    from cosmos_framework.data.tokenizer.visual import recipe_dataset_provider

    monkeypatch.setattr(recipe_dataset_provider.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_available", lambda: False)
    monkeypatch.setattr(recipe_dataset_provider.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(recipe_dataset_provider, "get_datasource_sql", lambda *args, **kwargs: "DATASOURCE_SQL")
    monkeypatch.setattr(
        recipe_dataset_provider,
        "get_wdinfo_sql",
        lambda datasource, *args, **kwargs: f"WDINFO_SQL::{datasource}",
    )

    class _EmptyCursor(_FakeCursor):
        def fetchall(self) -> list[SimpleNamespace]:
            if self._last_sql == "DATASOURCE_SQL":
                return []
            return super().fetchall()

    with pytest.raises(ValueError, match="No datasource entries found"):
        recipe_dataset_provider.get_tokenizer_dataset_infos_from_datacollection(
            datacollection_name="empty_collection",
            object_store="s3",
            data_type="image",
            postgres_cursor=_EmptyCursor(),
        )


def test_create_dataset_infos_from_recipe_entries_applies_resolution_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recipe-entry conversion should filter wdinfo paths before DatasetInfo creation."""
    from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources
    from cosmos_framework.data.tokenizer.visual.wdinfo_integrity import (
        WDINFO_CONTENT_SHA256_BY_PATH_OPT,
        WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT,
    )

    wdinfo_hashes = {
        "wdinfo/source_a/resolution_1080_part0.json": "1" * 64,
        "wdinfo/source_a/resolution_lt_720_part1.json": "2" * 64,
        "wdinfo/source_a/resolution_gt_1080_part2.json": "3" * 64,
    }

    monkeypatch.setattr(
        tokenizer_data_sources,
        "get_credential_path_and_bucket",
        lambda **kwargs: ("credentials/test.secret", "test-bucket"),
    )
    monkeypatch.setattr(
        tokenizer_data_sources,
        "_get_wdinfos_with_data_keys",
        lambda wdinfo_files, credential_path, bucket_name, source: [
            (wdinfo_file, "1_1", ["image"]) for wdinfo_file in wdinfo_files
        ],
    )

    dataset_infos = tokenizer_data_sources.create_dataset_infos_from_recipe_entries(
        datasource_entries=[
            {
                "datasource_name": "image_source_a",
                "sensitivity": "nonsensitive",
                "ratio": 1.5,
                "wdinfo_paths": [
                    "wdinfo/source_a/resolution_1080_part0.json",
                    "wdinfo/source_a/resolution_lt_720_part1.json",
                    "wdinfo/source_a/resolution_gt_1080_part2.json",
                ],
                WDINFO_CONTENT_SHA256_BY_PATH_OPT: wdinfo_hashes,
                WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT: {
                    "wdinfo/source_a/resolution_1080_part0.json": "1" * 64
                },
            }
        ],
        object_store="s3",
        data_type="image",
        dataset_resolution_type="gt1080p",
    )

    assert [dataset_info.wdinfo[0] for dataset_info in dataset_infos] == [
        "wdinfo/source_a/resolution_1080_part0.json",
        "wdinfo/source_a/resolution_gt_1080_part2.json",
    ]
    assert all(dataset_info.source == "image_source_a" for dataset_info in dataset_infos)
    assert all(dataset_info.opts["sampling_rate"] == 1.5 for dataset_info in dataset_infos)
    assert all(dataset_info.per_dataset_keys == ["image"] for dataset_info in dataset_infos)
    assert [dataset_info.opts[WDINFO_CONTENT_SHA256_BY_PATH_OPT] for dataset_info in dataset_infos] == [
        {"wdinfo/source_a/resolution_1080_part0.json": "1" * 64},
        {"wdinfo/source_a/resolution_gt_1080_part2.json": "3" * 64},
    ]
    assert dataset_infos[0].opts[WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT] == {
        "wdinfo/source_a/resolution_1080_part0.json": "1" * 64
    }
    assert WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT not in dataset_infos[1].opts


@pytest.mark.parametrize(
    ("data_type", "expected"),
    [
        (
            "image",
            [
                "wdinfo/resolution_lt_720/a.json",
                "wdinfo/resolution_480/a.json",
                "wdinfo/resolution_720/a.json",
            ],
        ),
        (
            "video",
            [
                "wdinfo/resolution_480/a.json",
                "wdinfo/resolution_720/a.json",
            ],
        ),
    ],
)
def test_gt480p_resolution_filter_matches_cosmos_rules(data_type: str, expected: list[str]) -> None:
    from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import (
        _filter_wdinfo_files_by_resolution,
    )

    wdinfo_files = [
        "wdinfo/resolution_lt_480/a.json",
        "wdinfo/resolution_lt_720/a.json",
        "wdinfo/resolution_480/a.json",
        "wdinfo/resolution_720/a.json",
        "wdinfo/unclassified/a.json",
    ]

    assert _filter_wdinfo_files_by_resolution(wdinfo_files, data_type, "gt480p") == expected


def test_resolution_filter_rejects_unknown_label() -> None:
    from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import (
        _filter_wdinfo_files_by_resolution,
    )

    with pytest.raises(ValueError, match="Unsupported dataset_resolution_type"):
        _filter_wdinfo_files_by_resolution([], "image", "480p")


@pytest.mark.parametrize(
    ("getter_name", "registry_name"),
    [
        ("get_tokenizer_image_wdinfos", "TOKENIZER_IMAGE_DATASETS"),
        ("get_tokenizer_video_wdinfos", "TOKENIZER_VIDEO_DATASETS"),
    ],
)
def test_public_tokenizer_registry_rejects_unknown_resolution_label(
    monkeypatch: pytest.MonkeyPatch,
    getter_name: str,
    registry_name: str,
) -> None:
    """Public registry lookups must not turn selector errors into empty datasets."""
    from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources

    registry = getattr(tokenizer_data_sources, registry_name)
    monkeypatch.setitem(registry, "resolution_selector_test", {})
    getter = getattr(tokenizer_data_sources, getter_name)

    with pytest.raises(ValueError, match="Unsupported dataset_resolution_type"):
        getter("resolution_selector_test", dataset_resolution_type="480p")


def test_create_dataset_infos_from_recipe_entries_redirects_moved_text_related_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Already-ingested DataCollections should follow moved image-text wdinfo paths."""
    from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources
    from cosmos_framework.data.tokenizer.visual.wdinfo_integrity import (
        WDINFO_CONTENT_SHA256_BY_PATH_OPT,
    )

    captured: dict[str, object] = {}
    original_wdinfo_path = (
        "webdataset_image_text_related/voxel51_rico/wdinfo/resolution_lt_720/aspect_ratio_16_9/wdinfo.json"
    )
    moved_wdinfo_path = (
        "webdataset_image_regular_text/voxel51_rico/wdinfo/resolution_lt_720/aspect_ratio_16_9/wdinfo.json"
    )

    monkeypatch.setattr(
        tokenizer_data_sources,
        "get_credential_path_and_bucket",
        lambda **kwargs: ("credentials/test.secret", "test-bucket"),
    )

    def fake_get_wdinfos_with_data_keys(
        wdinfo_files: list[str],
        credential_path: str,
        bucket_name: str,
        source: str,
    ) -> list[tuple[str, str, list[str]]]:
        captured["wdinfo_files"] = wdinfo_files
        captured["source"] = source
        return [(wdinfo_files[0], "16,9", ["image"])]

    monkeypatch.setattr(tokenizer_data_sources, "_get_wdinfos_with_data_keys", fake_get_wdinfos_with_data_keys)

    dataset_infos = tokenizer_data_sources.create_dataset_infos_from_recipe_entries(
        datasource_entries=[
            {
                "datasource_name": "webdataset_image_text_related/voxel51_rico",
                "sensitivity": "nonsensitive",
                "ratio": 46.0,
                "wdinfo_paths": [original_wdinfo_path],
                WDINFO_CONTENT_SHA256_BY_PATH_OPT: {original_wdinfo_path: "a" * 64},
            }
        ],
        object_store="gcp",
        data_type="image",
        dataset_resolution_type="all",
    )

    assert captured["source"] == "webdataset_image_regular_text/voxel51_rico"
    assert captured["wdinfo_files"] == [moved_wdinfo_path]
    assert dataset_infos[0].source == "webdataset_image_regular_text/voxel51_rico"
    assert dataset_infos[0].wdinfo == [moved_wdinfo_path]
    assert dataset_infos[0].opts[WDINFO_CONTENT_SHA256_BY_PATH_OPT] == {moved_wdinfo_path: "a" * 64}


def test_skip_unavailable_moved_image_data_keys() -> None:
    """Moved image datasets should not request stale metadata streams."""
    from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources

    data_keys = tokenizer_data_sources._skip_unavailable_moved_image_data_keys(
        source="webdataset_image_text_related/zennodo10k",
        data_keys=["captions_cosmos_captioner_v1p1", "images", "metas", "metas_20260501"],
    )

    assert data_keys == ["captions_cosmos_captioner_v1p1", "images", "metas"]


def test_get_credential_path_and_bucket_supports_s3_without_legacy_cosmos() -> None:
    """Tokenizer-local storage info should cover S3 without a legacy fallback package."""
    from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources

    credential_path, bucket = tokenizer_data_sources.get_credential_path_and_bucket(
        data_source_name="cosmos",
        object_store="s3",
        data_type="image",
        sensitive_type="nonsensitive",
    )

    assert credential_path == "credentials/s3_training.secret"
    assert bucket == "nv-cosmos-images"


def test_legacy_dataset_aliases_are_tokenizer_local() -> None:
    """Legacy dataset names should resolve through tokenizer-local aliases."""
    from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources

    assert (
        tokenizer_data_sources.TOKENIZER_IMAGE_DATASETS["pretrain_20250520_without_synthetic"]
        is (tokenizer_data_sources.TOKENIZER_IMAGE_DATASETS["image_text_20260115"])
    )
    assert (
        tokenizer_data_sources.TOKENIZER_VIDEO_DATASETS["pretrain_20241219"]
        is (tokenizer_data_sources.TOKENIZER_VIDEO_DATASETS["video_rec_20260201"])
    )

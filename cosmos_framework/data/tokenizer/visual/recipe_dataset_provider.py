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

"""Recipe-system datacollection resolution for tokenizer training."""

import threading
from typing import Any

import torch.distributed as dist
from psycopg2.extras import NamedTupleCursor

from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import (
    _filter_wdinfo_files_by_resolution,
    _validate_dataset_resolution_type,
    create_dataset_infos_from_recipe_entries,
)
from cosmos_framework.data.webdataset.schema import DatasetInfo
from cosmos_framework.datasets.generator.recipe_database_api import (
    get_datasource_sql,
    get_recipe_cursor,
    get_wdinfo_sql,
)
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.logging import log

_DATASET_INFO_CACHE: dict[tuple[Any, ...], tuple[DatasetInfo, ...]] = {}
_DATASET_INFO_CACHE_LOCK = threading.Lock()


def clear_tokenizer_dataset_info_cache() -> None:
    """Clear process-local recipe datacollection resolution cache."""
    with _DATASET_INFO_CACHE_LOCK:
        _DATASET_INFO_CACHE.clear()


def _fetch_recipe_datasource_entries(
    datacollection_name: str,
    object_store: str,
    data_type: str,
    dataset_resolution_type: str = "all",
    split: str = "train",
    is_production_database: bool = False,
    postgres_cursor: NamedTupleCursor | None = None,
    max_datasources: int | None = None,
    max_wdinfo_per_datasource: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch datasource membership for one recipe datacollection.

    max_datasources: if set, sort datasource rows by stable fields and keep the
    first N before executing per-datasource wdinfo SQL queries. Each query is a
    separate network round-trip; limiting to a small N dramatically reduces
    startup time when the datacollection has hundreds of datasources.

    max_wdinfo_per_datasource: if set, filter and sort eligible wdinfo_paths in
    each datasource entry, then truncate to at most this many paths before
    broadcasting. This must happen inside this function (before broadcast) so
    that create_dataset_infos_from_recipe_entries only reads a small number of
    wdinfo JSON files from object storage.
    """
    _validate_dataset_resolution_type(dataset_resolution_type)
    rank = distributed.get_rank()
    datasource_entries: list[dict[str, Any]] = []

    if rank == 0:
        active_cursor = postgres_cursor or get_recipe_cursor(is_production_database=is_production_database)
        datasource_sql = get_datasource_sql(
            datacollection_name=datacollection_name,
            storage_type=object_store,
            data_type=data_type,
        )
        active_cursor.execute(datasource_sql)
        datasource_rows = sorted(
            active_cursor.fetchall(),
            key=lambda row: (
                str(row.datasource_name),
                str(row.sensitivity),
                float(row.ratio),
                bool(getattr(row, "text_only", False)),
            ),
        )
        if max_datasources is not None and len(datasource_rows) > max_datasources:
            datasource_rows = datasource_rows[:max_datasources]

        for row in datasource_rows:
            wdinfo_sql = get_wdinfo_sql(
                datasource=row.datasource_name,
                storage_type=object_store,
                data_type=data_type,
                split_type=split,
            )
            active_cursor.execute(wdinfo_sql)
            wdinfo_rows = active_cursor.fetchall()
            wdinfo_paths = sorted(str(wdinfo_row.wdinfo) for wdinfo_row in wdinfo_rows)
            wdinfo_paths = _filter_wdinfo_files_by_resolution(
                wdinfo_files=wdinfo_paths,
                data_type=data_type,
                dataset_resolution_type=dataset_resolution_type,
            )
            if max_wdinfo_per_datasource is not None and len(wdinfo_paths) > max_wdinfo_per_datasource:
                wdinfo_paths = wdinfo_paths[:max_wdinfo_per_datasource]
            datasource_entries.append(
                {
                    "datasource_name": row.datasource_name,
                    "sensitivity": row.sensitivity,
                    "ratio": float(row.ratio),
                    "text_only": bool(getattr(row, "text_only", False)),
                    "wdinfo_paths": wdinfo_paths,
                }
            )

    if dist.is_available() and dist.is_initialized():
        broadcasted = [datasource_entries]
        dist.broadcast_object_list(broadcasted, src=0)
        datasource_entries = broadcasted[0]

    return datasource_entries


def get_tokenizer_dataset_infos_from_datacollection(
    datacollection_name: str,
    object_store: str,
    data_type: str,
    dataset_resolution_type: str = "all",
    split: str = "train",
    is_production_database: bool = False,
    postgres_cursor: NamedTupleCursor | None = None,
    max_datasources: int | None = None,
    max_wdinfo_per_datasource: int | None = None,
    resolve_dataset_infos_on_rank0: bool = False,
) -> list[DatasetInfo]:
    """Resolve a recipe datacollection into tokenizer-native DatasetInfo objects.

    max_datasources: passed to ``_fetch_recipe_datasource_entries`` to limit the
    number of per-datasource SQL round-trips.  Useful for fast-startup stats
    scripts that only need a small sample of the full collection.

    max_wdinfo_per_datasource: passed to ``_fetch_recipe_datasource_entries`` to
    truncate wdinfo_paths before broadcast.  This limits the number of wdinfo
    JSON files read from object storage in create_dataset_infos_from_recipe_entries.

    resolve_dataset_infos_on_rank0: when distributed, let only rank zero read
    selected wdinfo metadata and broadcast the resulting DatasetInfo objects.
    """
    cache_key = (
        datacollection_name,
        object_store,
        data_type,
        dataset_resolution_type,
        split,
        is_production_database,
        max_datasources,
        max_wdinfo_per_datasource,
        resolve_dataset_infos_on_rank0,
    )
    if postgres_cursor is None:
        with _DATASET_INFO_CACHE_LOCK:
            cached_dataset_infos = _DATASET_INFO_CACHE.get(cache_key)
        if cached_dataset_infos is not None:
            log.info(
                f"Reused tokenizer datacollection cache for '{datacollection_name}' "
                f"({data_type}, {object_store}, split={split}, resolution={dataset_resolution_type})"
            )
            return list(cached_dataset_infos)

    datasource_entries = _fetch_recipe_datasource_entries(
        datacollection_name=datacollection_name,
        object_store=object_store,
        data_type=data_type,
        dataset_resolution_type=dataset_resolution_type,
        split=split,
        is_production_database=is_production_database,
        postgres_cursor=postgres_cursor,
        max_datasources=max_datasources,
        max_wdinfo_per_datasource=max_wdinfo_per_datasource,
    )
    if not datasource_entries:
        raise ValueError(
            f"No datasource entries found for tokenizer datacollection "
            f"'{datacollection_name}' ({data_type}, {object_store}, split={split})"
        )

    use_rank0_resolution = resolve_dataset_infos_on_rank0 and dist.is_available() and dist.is_initialized()
    if use_rank0_resolution:
        dataset_infos_payload: list[object] = [None]
        if distributed.get_rank() == 0:
            dataset_infos_payload[0] = create_dataset_infos_from_recipe_entries(
                datasource_entries=datasource_entries,
                object_store=object_store,
                data_type=data_type,
                dataset_resolution_type=dataset_resolution_type,
            )
        dist.broadcast_object_list(dataset_infos_payload, src=0)
        dataset_infos = dataset_infos_payload[0]
        if not isinstance(dataset_infos, list):
            raise RuntimeError("Rank-zero tokenizer DatasetInfo resolution returned an invalid broadcast payload.")
    else:
        dataset_infos = create_dataset_infos_from_recipe_entries(
            datasource_entries=datasource_entries,
            object_store=object_store,
            data_type=data_type,
            dataset_resolution_type=dataset_resolution_type,
        )

    if not dataset_infos:
        raise ValueError(
            f"Tokenizer datacollection '{datacollection_name}' resolved no DatasetInfo entries "
            f"after resolution filtering ({data_type}, {object_store}, split={split}, "
            f"resolution={dataset_resolution_type})"
        )

    log.info(
        f"Resolved tokenizer datacollection '{datacollection_name}' to {len(dataset_infos)} "
        f"DatasetInfo entries for {data_type}"
    )
    if postgres_cursor is None:
        with _DATASET_INFO_CACHE_LOCK:
            _DATASET_INFO_CACHE.setdefault(cache_key, tuple(dataset_infos))
    return dataset_infos

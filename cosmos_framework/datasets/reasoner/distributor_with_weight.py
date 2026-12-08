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

"""
Custom distributor for loading data from a webdataset with optional weighting.
Subclasses group URLs by dataset category and iterate according to their strategy:
WeightedShardlistBasic uses with-replacement weighted sampling; NoReplaceShardlistBasic
uses deterministic, per-epoch expansion and sharding without replacement.
"""

import copy
import os
import random
import time
from abc import ABC, abstractmethod
from typing import Callable

from webdataset.pytorch import IterableDataset
from webdataset.utils import pytorch_worker_info

from cosmos_framework.data.webdataset.schema import SampleInfo, TarSample
from cosmos_framework.runtime.logging import log


def _get_category_from_url(url: TarSample) -> str:
    """Extract category identifier from a TarSample (directory part of path, or root if path has no slash)."""
    category = "/".join(url.path.split("/")[:-1])
    if "/" not in url.path:
        category = url.root
    return category


def _get_tar_path_from_url(url: TarSample) -> str:
    return url.root + "/" + url.path


class ShardlistBasic(ABC, IterableDataset):
    r"""
    Abstract base for iterable shard-list datasets that yield tar file references.

    Subclasses must implement prepare_urls_for_iter() (to compute URL list or grouping
    for the current worker/epoch) and __iter__() (to yield dict(url=url) for each shard).
    """

    def __init__(
        self,
        data_weight_dict: dict | None = None,
        url_to_category_fn: Callable | None = None,
        subsample_config: dict | None = None,
        split: str = "train",
        verbose: bool = False,
    ):
        super().__init__()
        self.data_weight_dict = data_weight_dict
        self.url_to_category_fn = url_to_category_fn
        self.verbose = verbose
        self.urls: list[TarSample] = []
        self._url_to_datasource: dict[str, str] = {}
        self.chunk_size: int | None = None
        self.epoch = 0
        self.fixed_seed = 2014
        self.subsample_config = subsample_config
        assert split in ("train", "val"), f"split must be in ['train', 'val'], got {split}"
        self.split = split

    def set_chunk_size(self, chunk_size: int) -> None:
        """Set chunk size used in webdataset creation (samples per tar)."""
        self.chunk_size = chunk_size

    def set_urls(self, urls: list[TarSample]) -> None:
        """Set the list of tar samples and build URL-to-datasource mapping. Validates non-empty."""
        if len(urls) == 0:
            raise ValueError("No URLs provided to ShardlistBasic")

        # sort urls by tar file path so that order is deterministic even after
        # multi-threaded processing of wdinfo files
        self.urls = copy.deepcopy(sorted(urls, key=_get_tar_path_from_url))

        # for recipe system
        self._url_to_datasource = self._build_url_to_datasource(self.urls)
        if self._url_to_datasource:
            log.info(
                f"Built URL-to-datasource mapping with {len(self._url_to_datasource)} categories from TarSample metadata"
            )
        else:
            log.warning("No URL-to-datasource mapping built. TarSample.meta.source may not be set.")

    def get_datasource_from_url(self, url: str) -> str | None:
        """Return datasource name for a given category key from the pre-built mapping."""
        return self._url_to_datasource.get(url)

    def _build_url_to_datasource(self, urls: list[TarSample]) -> dict[str, str]:
        """Build mapping from category (path/root) to datasource name from TarSample.meta.source."""
        mapping: dict[str, str] = {}
        for tar_sample in urls:
            if hasattr(tar_sample.meta, "source") and tar_sample.meta.source:
                category = _get_category_from_url(tar_sample)
                mapping[category] = tar_sample.meta.source
        return mapping

    def _group_urls_by_category(
        self,
        urls: list[TarSample],
    ) -> dict[str, dict]:
        r"""
        Group URLs by dataset category and attach weights from data_weight_dict.

        Category is resolved via url_to_category_fn(category) or _url_to_datasource[category].
        Returns a dict mapping category -> {"urls": list[TarSample], "weight": float}.
        Raises ValueError if a category is not present in data_weight_dict.
        """
        urls_by_category: dict[str, dict] = {}
        for url in urls:
            if self.data_weight_dict is not None:
                category = _get_category_from_url(url)
                if self.url_to_category_fn is not None:
                    category_mapped = self.url_to_category_fn(category)
                else:
                    category_mapped = self._url_to_datasource.get(category)

                if category_mapped is None or category_mapped not in self.data_weight_dict:
                    available = list(self.data_weight_dict.keys())
                    error_msg = (
                        f"Category {repr(category_mapped)} from URL path='{url.path}', root='{url.root}' "
                        f"not found in data_weight_dict.\n"
                        f"Available categories ({len(available)} total):\n"
                    )
                    if len(available) <= 20:
                        error_msg += f"  {available}\n"
                    else:
                        error_msg += f"  {available[:20]}\n  ... and {len(available) - 20} more\n"
                    error_msg += (
                        "\nHints:\n"
                        "  - Check category name (including namespace prefix).\n"
                        "  - Ensure url_to_category returns namespaced category (e.g. 'reason1p1__dataset').\n"
                        "  - Run validate_weights(DATAINFO, data_weight_dict) to catch this earlier.\n"
                    )
                    raise ValueError(error_msg)
            else:
                category_mapped = "default"

            if category_mapped not in urls_by_category:
                if self.data_weight_dict is None:
                    log.warning(f"Data weight dict is None, using 1.0 as weight for category {category_mapped}")
                    urls_by_category[category_mapped] = {"urls": [], "weight": 1.0}
                else:
                    urls_by_category[category_mapped] = {
                        "urls": [],
                        "weight": self.data_weight_dict[category_mapped],
                    }
            urls_by_category[category_mapped]["urls"].append(url)

        # Deterministically shuffle urls per dataset, then take train/val split
        # Every rank/worker should get the same urls_by_category dict
        for category, values in urls_by_category.items():
            one_urls = values["urls"]
            # shuffle each dataset deterministically
            rng = random.Random(self.fixed_seed)
            rng.shuffle(one_urls)
            if self.subsample_config is not None:
                assert category in self.subsample_config, f"category {category} not found in subsample_config"
                one_config = self.subsample_config[category]
                assert self.split in one_config, f"split must be in {one_config.keys()}, got {self.split}"
                assert "val" in one_config, f"val split must be in {one_config.keys()}"
                val_split_ratio = one_config["val"]
                assert 0 <= val_split_ratio <= 1, f"val split ratio must be in [0, 1], got {val_split_ratio}"
                # Floor only the validation count and give the rounding remainder to training.
                # A single split boundary prevents overlap when num_val is zero.
                num_val = int(len(one_urls) * val_split_ratio)
                split_index = len(one_urls) - num_val
                if self.split == "train":
                    values["urls"] = one_urls[:split_index]
                elif self.split == "val":
                    values["urls"] = one_urls[split_index:]
                if self.verbose:
                    log.info(f"split: {self.split} | dataset: {category}, ratio: {one_config[self.split]}")
        return urls_by_category

    @abstractmethod
    def prepare_urls_for_iter(self):
        r"""
        Prepare the URL list or grouping for this worker/epoch before iteration.

        Return value is consumed by the subclass __iter__ (e.g. urls_by_category for
        weighted sampling, or a flat sharded list for no-replace iteration).
        """
        ...

    @abstractmethod
    def __iter__(self):
        """Yield dict(url=url) for each tar shard. Subclasses define iteration order and sampling."""
        ...


class WeightedShardlistBasic(ShardlistBasic):
    r"""
    Shard list that samples tar URLs with replacement according to category weights.

    prepare_urls_for_iter() builds urls_by_category for this worker; __iter__ then
    repeatedly samples a category by weight and yields a URL from that category.
    Only supports is_infinite_loader=True.
    """

    def __init__(
        self,
        data_weight_dict: dict,
        shuffle: bool = True,
        split_by_node: bool = True,
        split_by_worker: bool = True,
        resume_flag: bool = True,
        verbose: bool = False,
        is_infinite_loader: bool = False,
        max_epochs: int = 100000,
        repeat_url: bool = True,
        url_to_category_fn: Callable | None = None,
        subsample_config: dict | None = None,
        split: str = "train",
    ):
        super().__init__(
            data_weight_dict=data_weight_dict,
            url_to_category_fn=url_to_category_fn,
            subsample_config=subsample_config,
            split=split,
            verbose=verbose,
        )
        self.shuffle = shuffle
        self.split_by_node = split_by_node
        self.split_by_worker = split_by_worker
        self.resume_flag = resume_flag
        self.is_infinite_loader = is_infinite_loader
        self.max_epochs = max_epochs
        self.repeat_url = repeat_url
        self.urls_by_category: dict[str, dict] | None = None
        if self.verbose:
            log.info("WeightedShardlistBasic init")

    def prepare_urls_for_iter(self) -> dict[str, dict]:
        """Build urls_by_category for this worker; optionally set epoch from WDS_EPOCH_NUM."""
        rank, world_size, worker_id, num_workers = pytorch_worker_info()

        if self.resume_flag:
            self.epoch = int(os.environ.get("WDS_EPOCH_NUM", 0))

        if self.verbose:
            log.info("List of urls")
            log.info(str(self.urls[:2]))
            log.info(f"WeightedShardlistBasic got {len(self.urls)} urls")

        urls_by_category = self._group_urls_by_category(self.urls)
        urls_by_category = {category: values for category, values in urls_by_category.items() if values["urls"]}
        if not urls_by_category:
            raise ValueError(f"{self.split} split contains no URLs after applying subsample_config")

        # Select the same train/validation URLs on every rank and worker, then
        # vary only traversal order. Shuffling self.urls before grouping would
        # make each worker choose a different validation holdout.
        if self.shuffle:
            rng = random.Random(rank * num_workers + worker_id)
            for values in urls_by_category.values():
                rng.shuffle(values["urls"])

        self.urls_by_category = urls_by_category

        if self.data_weight_dict is not None:
            zero_weight_categories = []
            for cat_id, category in enumerate(urls_by_category):
                entry = urls_by_category[category]
                if entry["weight"] > 0:
                    log.info(
                        f"{cat_id}/{len(urls_by_category)} Category: {category}, "
                        f"Weight: {entry['weight']}, Num URLs: {len(entry['urls'])}"
                    )
                else:
                    zero_weight_categories.append((category, len(entry["urls"])))
            log.info(f"Zero weight categories: {zero_weight_categories}")

        return urls_by_category

    def __iter__(self):
        rank, world_size, worker_id, num_workers = pytorch_worker_info()
        urls_by_category = self.prepare_urls_for_iter()
        assert urls_by_category is not None

        category_list = list(urls_by_category.keys())
        category_weight_list = [urls_by_category[k]["weight"] for k in category_list]
        url_id_per_category = {cat: 0 for cat in urls_by_category}
        # Normalized sampling probability and url count per category, for SampleInfo.
        total_weight = float(sum(category_weight_list)) or 1.0
        category_norm_weight = {cat: urls_by_category[cat]["weight"] / total_weight for cat in category_list}
        category_num_urls = {cat: len(urls_by_category[cat]["urls"]) for cat in category_list}
        count = 0

        if not self.is_infinite_loader:
            raise NotImplementedError(
                "WeightedShardlistBasic supports only is_infinite_loader=True; "
                "use NoReplaceShardlistBasic for finite epoch-based iteration."
            )

        while True:
            cur_time = int(time.time() * 10000)
            unique_seed = cur_time + 10000000 * (rank * num_workers + worker_id)
            rng = random.Random(unique_seed)
            chosen_category = rng.choices(category_list, weights=category_weight_list, k=1)[0]
            url_list = urls_by_category[chosen_category]["urls"]
            url_id = url_id_per_category[chosen_category] % len(url_list)
            if url_id == 0:
                rng.shuffle(url_list)
            url = url_list[url_id]
            url_id_per_category[chosen_category] += 1
            count += 1
            url.sample_meta = SampleInfo(
                dataset_name=chosen_category,
                dataset_weight=category_norm_weight[chosen_category],
                dataset_num_urls=category_num_urls[chosen_category],
            )
            log.debug(
                f"rank/world_size | worker_id/worker_count | count | url: "
                f"{rank}/{world_size} | {worker_id}/{num_workers} | {count} | {url.root}, {url.path}",
                rank0_only=False,
            )
            yield dict(url=url)


class NoReplaceShardlistBasic(ShardlistBasic):
    r"""
    Shard list that iterates over URLs without replacement in a deterministic way.

    Each epoch: URLs are grouped by category, expanded by weight (fractional repeat),
    shuffled with a deterministic seed, then sharded across ranks/workers. Each worker
    iterates over its shard once; then the next epoch is prepared. Supports resuming
    via NSL_STATE_WORKER_* env vars (train only). Attaches full SampleInfo to each URL.
    """

    def __init__(
        self,
        data_weight_dict: dict,
        shuffle: bool = True,
        split_by_node: bool = True,
        split_by_worker: bool = True,
        resume_flag: bool = True,
        verbose: bool = False,
        is_infinite_loader: bool = False,
        max_epochs: int = 100000,
        repeat_url: bool = True,
        url_to_category_fn: Callable | None = None,
        subsample_config: dict | None = None,
        seed: int = 1993,
        split: str = "train",
    ):
        super().__init__(
            data_weight_dict=data_weight_dict,
            url_to_category_fn=url_to_category_fn,
            subsample_config=subsample_config,
            split=split,
            verbose=verbose,
        )
        self.shuffle = shuffle
        self.split_by_node = split_by_node
        self.split_by_worker = split_by_worker
        self.resume_flag = resume_flag
        self.is_infinite_loader = is_infinite_loader
        self.max_epochs = max_epochs
        self.repeat_url = repeat_url
        self.seed = seed
        self.urls_by_category: dict[str, dict] | None = None
        self.urls_w_repetition: list[TarSample] | None = None
        self.dataset_to_recipe: dict[str, dict] = {}
        self.index = 0

    def load_dataloader_state(self) -> list[TarSample]:
        """Load the last consumed cursor and return this worker's prepared URL shard."""
        rank, world_size, worker_id, num_workers = pytorch_worker_info()
        is_resuming = False
        if self.split == "train":
            if f"NSL_STATE_WORKER_{worker_id}_EPOCH" in os.environ:
                assert f"NSL_STATE_WORKER_{worker_id}_INDEX" in os.environ
                self.epoch = int(os.environ.get(f"NSL_STATE_WORKER_{worker_id}_EPOCH", 0))
                self.index = int(os.environ.get(f"NSL_STATE_WORKER_{worker_id}_INDEX", 0))
                log.info(
                    f"(Rank, Worker) = ({rank}, {worker_id}) | train resume from Epoch {self.epoch}, Index {self.index}",
                    rank0_only=False,
                )
                is_resuming = True
            else:
                self.epoch = 0
                self.index = 0
                log.info(
                    f"(Rank, Worker) = ({rank}, {worker_id}) | train start from scratch at Epoch {self.epoch}, Index {self.index}",
                    rank0_only=False,
                )
        else:
            self.epoch = 0
            self.index = 0
            log.info(
                f"(Rank, Worker) = ({rank}, {worker_id}) | val start from scratch at Epoch {self.epoch}, Index {self.index}",
                rank0_only=False,
            )

        sharded_urls = self.prepare_urls_for_iter()
        if is_resuming:
            self.index += 1
            if self.index >= len(sharded_urls):
                self.epoch += 1
                self.index = 0
                sharded_urls = self.prepare_urls_for_iter()
        return sharded_urls

    def shard_urls_across_ranks_and_workers(self, urls: list[TarSample]) -> list[TarSample]:
        """Split url list evenly across workers/ranks; assert non-empty and log shard size for this worker."""
        rank, world_size, worker_id, num_workers = pytorch_worker_info()
        total_workers = world_size * num_workers
        chunk_size = len(urls) // total_workers
        start = chunk_size * (rank * num_workers + worker_id)
        sharded_urls = urls[start : start + chunk_size]
        assert len(sharded_urls) > 0, f"(Rank, Worker) = ({rank}, {worker_id}) | not enough urls: {len(sharded_urls)=}"
        log.info(
            f"(Rank, Worker) = ({rank}, {worker_id}) | num sharded urls: {len(sharded_urls)}",
            rank0_only=False,
        )
        return sharded_urls

    def prepare_urls_for_iter(self) -> list[TarSample]:
        r"""
        Build per-epoch URL list for this worker: deterministic shuffle, group by category,
        expand by weight (whole + fractional), shuffle again, then shard across ranks/workers.
        Returns the flat list of URLs assigned to this worker.
        """
        # urls_by_category already contains sub-sampled data for train/test split
        # only do this once with a deterministic seed and don't change dict
        if self.urls_w_repetition is None:
            self.urls_by_category = self._group_urls_by_category(self.urls)

            # urls_w_repetition doesn't depend on data composition or epoch
            # it is determinsitic as a function of dataset and random seed.
            self.urls_w_repetition: list[TarSample] = []
            for category, values in self.urls_by_category.items():
                urls, weight = values["urls"], values["weight"]
                # what fraction of the data you train on is determined by variable seed
                rng = random.Random(self.seed)
                rng.shuffle(urls)
                whole, decimal = divmod(weight, 1)
                one_urls_w_repetition = urls * int(whole) + urls[: int(decimal * len(urls))]
                self.urls_w_repetition.extend(one_urls_w_repetition)

                # build mapping from dataset
                self.dataset_to_recipe[category] = {
                    "num_urls_w_repetition": len(one_urls_w_repetition),
                }

            # add sampling weight (probability) per dataset
            for category, recipe in self.dataset_to_recipe.items():
                recipe["weight"] = recipe["num_urls_w_repetition"] / len(self.urls_w_repetition)

            # don't need this anymore. delete to save memory
            del self.urls_by_category

        # shallow copy + shuffle: new list order, same TarSample objects (no deepcopy)
        urls_w_repetition = self.urls_w_repetition[:]
        rng = random.Random(self.seed + self.epoch)
        rng.shuffle(urls_w_repetition)
        log.info(
            f"Number of URLs before/after repetition and train/test split: {len(self.urls)} / {len(urls_w_repetition)}",
            rank0_only=False,
        )
        return self.shard_urls_across_ranks_and_workers(urls_w_repetition)

    def __iter__(self):
        sharded_urls = self.load_dataloader_state()
        rank, world_size, worker_id, num_workers = pytorch_worker_info()

        while True:
            assert self.index >= 0
            url = sharded_urls[self.index]
            sample_epoch = self.epoch
            sample_index = self.index

            self.index += 1
            if self.index >= len(sharded_urls):
                self.epoch += 1
                self.index = 0
                sharded_urls = self.prepare_urls_for_iter()

            category = _get_category_from_url(url)
            dataset_name = (
                self.url_to_category_fn(category)
                if self.url_to_category_fn
                else self._url_to_datasource.get(category, category)
            )
            url.sample_meta = SampleInfo(
                dataset_name=dataset_name,
                dataset_weight=self.dataset_to_recipe[dataset_name]["weight"],
                dataset_num_urls=self.dataset_to_recipe[dataset_name]["num_urls_w_repetition"],
                sample_rank=rank,
                sample_worker_id=worker_id,
                sample_epoch=sample_epoch,
                sample_index=sample_index,
            )
            yield dict(url=url)

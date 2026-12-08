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

"""Tokenizer-local WebDataset shard distributors."""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from typing import Any

import attrs
import numpy as np
from webdataset.pytorch import IterableDataset
from webdataset.utils import pytorch_worker_info

from cosmos_framework.data.tokenizer.visual.resume_state import (
    require_nonnegative_int,
    require_topology_fingerprint,
)
from cosmos_framework.data.tokenizer.visual.wdinfo_integrity import (
    WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT,
)
from cosmos_framework.data.webdataset.iteration import repeat_list
from cosmos_framework.data.webdataset.schema import SampleInfo, TarSample
from cosmos_framework.runtime.logging import log

NO_REPLACE_STATE_ENV = "NSL_STATE_JSON"
NO_REPLACE_DEFAULT_STREAM = "default"
NO_REPLACE_PREFER_WDS_START_INDEX_ENV = "TOKENIZER_PREFER_WDS_START_INDEX"
NO_REPLACE_NEXT_WORKER_ID_KEY = "__next_worker_id__"
NO_REPLACE_RECOVERY_SKIP_ENV = "TOKENIZER_NO_REPLACE_RECOVERY_SKIP_JSON"
NO_REPLACE_STATE_NAMESPACE_ATTR = "_tokenizer_no_replace_state_namespace"


def _logical_resume_worker_id(
    *,
    state_namespace: str,
    physical_worker_id: int,
    num_workers: int,
) -> int:
    """Map a fresh physical worker onto the checkpoint's next logical worker."""
    payload_raw = os.environ.get(NO_REPLACE_STATE_ENV)
    if not payload_raw:
        return physical_worker_id
    try:
        payload = json.loads(payload_raw)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Invalid {NO_REPLACE_STATE_ENV} payload.") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"Invalid {NO_REPLACE_STATE_ENV} payload: expected a dictionary.")
    stream_payload = payload.get(state_namespace)
    if stream_payload is None:
        return physical_worker_id
    if not isinstance(stream_payload, dict):
        raise RuntimeError(f"Invalid resume state for stream {state_namespace!r}: expected a dictionary.")
    next_worker_id = require_nonnegative_int(
        stream_payload.get(NO_REPLACE_NEXT_WORKER_ID_KEY, 0),
        field_name="next_worker_id",
        context=f"stream {state_namespace!r}",
    )
    if next_worker_id >= num_workers:
        raise RuntimeError(
            f"Invalid next_worker_id for stream {state_namespace!r}: "
            f"checkpoint={next_worker_id}, num_workers={num_workers}."
        )
    return (physical_worker_id + next_worker_id) % num_workers


@attrs.define(slots=False)
class NoReplaceSampleInfo(SampleInfo):
    """Tokenizer-local sample metadata for named no-replace streams."""

    sample_stream_name: str = NO_REPLACE_DEFAULT_STREAM
    sample_resume_anchor_epoch: int = 0
    sample_resume_anchor_index: int = 0
    sample_resume_anchor_sample_offset: int = 0
    sample_resume_offset: int = 0
    sample_resume_legacy_stream_offset: bool = False
    sample_topology_fingerprint: str = ""


class ShardlistBasic(IterableDataset):
    """Basic shard distributor with tokenizer resume semantics."""

    def __init__(
        self,
        shuffle: bool = True,
        split_by_node: bool = True,
        split_by_worker: bool = True,
        resume_flag: bool = True,
        verbose: bool = False,
        is_infinite_loader: bool = False,
        max_epochs: int = 100000,
        repeat_url: bool = True,
        shuffle_seed_offset: int = 0,
    ) -> None:
        super().__init__()
        self.verbose = verbose
        if self.verbose:
            log.info("ShardListWithResumes init")
        if shuffle_seed_offset < 0:
            raise ValueError(f"shuffle_seed_offset must be non-negative, got {shuffle_seed_offset}")
        self.epoch = 0
        self.start_index = 0
        self.shuffle = shuffle
        self.split_by_node = split_by_node
        self.split_by_worker = split_by_worker
        self.resume_flag = resume_flag
        self.is_infinite_loader = is_infinite_loader
        self.max_epochs = max_epochs
        self.repeat_url = repeat_url
        self.shuffle_seed_offset = shuffle_seed_offset
        self._worker_resume_epoch = 0
        self._worker_start_index = 0
        self._worker_skip_samples = 0

    def set_urls(self, urls: list[TarSample]) -> None:
        """Set shard URLs."""
        self.urls = urls

    def set_chunk_size(self, chunk_size: int) -> None:
        """Set the underlying shard chunk size."""
        self.chunk_size = chunk_size

    def set_epoch(self, epoch: int, start_index: int) -> None:
        """Set current resume epoch and start index."""
        self.epoch = epoch
        self.start_index = start_index

    def _initial_seed(self, global_worker_id: int) -> int:
        """Return a deterministic initial shuffle seed for one worker."""
        return self.shuffle_seed_offset + global_worker_id

    def _epoch_seed(self, global_worker_id: int, epoch: int) -> int:
        """Return a deterministic shuffle seed for one worker and epoch."""
        return self.shuffle_seed_offset + global_worker_id + epoch * 1_000_003

    @staticmethod
    def _get_worker_sample_skip(total_samples: int, worker_id: int, num_workers: int) -> int:
        """Return the number of per-worker samples to skip for one local rank."""
        if num_workers <= 0:
            raise ValueError(f"num_workers must be positive, got {num_workers}")
        base_skip = total_samples // num_workers
        if worker_id < total_samples % num_workers:
            base_skip += 1
        return base_skip

    def _get_resume_state(self, worker_id: int, num_workers: int) -> tuple[int, int, int]:
        """Return resume epoch, per-worker chunk skip, and intra-chunk sample skip."""
        resume_epoch = self.epoch
        resume_sample_index = self.start_index
        if self.resume_flag:
            resume_epoch = int(os.environ.get("WDS_EPOCH_NUM", resume_epoch))
            if "WDS_START_INDEX" in os.environ:
                resume_sample_index = int(os.environ["WDS_START_INDEX"])
        worker_sample_skip = self._get_worker_sample_skip(resume_sample_index, worker_id, num_workers)
        return resume_epoch, worker_sample_skip // self.chunk_size, worker_sample_skip % self.chunk_size

    def obtain_url_list(self) -> list[TarSample]:
        """Return the worker-local shard list."""
        rank, world_size, worker_id, num_workers = pytorch_worker_info()
        resume_epoch, start_index_per_worker, skip_samples_per_worker = self._get_resume_state(worker_id, num_workers)

        urls = self.urls
        num_urls = len(urls)
        if self.repeat_url:
            nworkers_all = world_size * num_workers
            num_urls_per_process = (num_urls + nworkers_all - 1) // nworkers_all
            extended_url_list_size = num_urls_per_process * nworkers_all
            urls = repeat_list(urls, extended_url_list_size)

        if self.split_by_node:
            urls = urls[rank::world_size]
        if self.split_by_worker:
            urls = urls[worker_id::num_workers]

        if self.verbose:
            log.info("List of urls (before shuffle)")
            log.info(urls[0:10])

        if self.shuffle:
            random.Random(self._initial_seed(rank * num_workers + worker_id)).shuffle(urls)

        self._worker_resume_epoch = resume_epoch
        self._worker_start_index = start_index_per_worker
        self._worker_skip_samples = skip_samples_per_worker
        if not self.is_infinite_loader:
            urls = urls[start_index_per_worker:]

        if self.verbose:
            log.info("List of urls (after shuffle)")
            log.info(urls[0:10])
            log.info(f"PytorchShardList got {len(urls)} urls")
        return urls

    def __iter__(self) -> Iterator[dict[str, Any]]:  # type: ignore[override]
        url_list = self.obtain_url_list()
        if self.is_infinite_loader:
            if len(url_list) == 0:
                return
            rank, _world_size, worker_id, num_workers = pytorch_worker_info()
            global_worker_id = rank * num_workers + worker_id
            start_epoch = self._worker_resume_epoch + (self._worker_start_index // len(url_list))
            start_offset = self._worker_start_index % len(url_list)
            pending_skip_samples = self._worker_skip_samples
            for epoch in range(start_epoch, start_epoch + self.max_epochs):
                epoch_urls = list(url_list)
                if self.shuffle:
                    random.Random(self._epoch_seed(global_worker_id, epoch)).shuffle(epoch_urls)
                for url in epoch_urls[start_offset:]:
                    sample = {"url": url}
                    if pending_skip_samples > 0:
                        sample["skip_samples"] = pending_skip_samples
                        pending_skip_samples = 0
                    yield sample
                start_offset = 0
            return

        for url in url_list:
            sample = {"url": url}
            if self._worker_skip_samples > 0:
                sample["skip_samples"] = self._worker_skip_samples
                self._worker_skip_samples = 0
            yield sample


class ShardlistMultiAspectRatioInfinite(IterableDataset):
    """Tokenizer-local multi-aspect distributor with resume and per-source weights.

    When ``data_weight_dict`` is provided, sources are sampled proportional to
    ``sampling_rate * local_source_sample_mass`` for the worker's assigned
    aspect-ratio partition. This keeps source probabilities aligned with the
    tokenizer recipe semantics, where ``sampling_rate`` modulates a source's
    sample mass rather than replacing it.
    """

    supports_mixed_chunk_sizes: bool = True
    supports_exact_per_tar_counts_with_resumable_shuffle: bool = True

    def __init__(
        self,
        shuffle: bool = True,
        split_by_node: bool = True,
        split_by_worker: bool = True,
        chunk_size: int = 1,
        resume_flag: bool = True,
        verbose: bool = False,
        is_infinite_loader: bool = True,
        data_weight_dict: dict[str, float] | None = None,
        shuffle_seed_offset: int = 0,
        state_namespace: str = NO_REPLACE_DEFAULT_STREAM,
    ) -> None:
        super().__init__()
        self.verbose = verbose
        if self.verbose:
            log.info("ShardlistMultiAspectRatioInfinite init")
        if shuffle_seed_offset < 0:
            raise ValueError(f"shuffle_seed_offset must be non-negative, got {shuffle_seed_offset}")
        if not state_namespace:
            raise ValueError("state_namespace must be a non-empty string")
        self.shuffle = shuffle
        self.split_by_node = split_by_node
        self.split_by_worker = split_by_worker
        self.chunk_size = chunk_size
        self._chunk_sizes = (chunk_size,)
        self.resume_flag = resume_flag
        self.data_weight_dict = data_weight_dict
        self.shuffle_seed_offset = shuffle_seed_offset
        self.state_namespace = state_namespace
        self.epoch = 0
        self.start_index = 0
        self._worker_resume_epoch = 0
        self._worker_start_index = 0
        self._worker_skip_samples = 0
        self._worker_resume_anchor_epoch = 0
        self._worker_resume_anchor_index = 0
        self._worker_resume_anchor_sample_offset = 0
        self._worker_resume_output_offset = 0
        self._worker_resume_legacy_stream_offset = False
        self._worker_topology_fingerprint = ""
        self._detshuffle: bool | None = None
        self._sample_shuffle_buffer_size: int | None = None
        self._resumable_shuffle = False
        self._dephase_resumable_shuffle_workers = False
        self._manifest_fingerprint = ""
        assert is_infinite_loader is True

    def set_urls(self, urls: list[TarSample]) -> None:
        self.url_aspect_split = self._split_urls_by_aspect_ratio(urls)
        manifest_hasher = hashlib.sha256()
        for url in sorted(urls, key=lambda item: (item.root, item.path, item.dset_id)):
            record = json.dumps(
                (
                    url.root,
                    url.path,
                    getattr(url.meta, "source", "") or "",
                    int(url.num_samples or 0),
                    url.sample_keys_full_list,
                    url.dset_id,
                    url.keys,
                    (getattr(url.meta, "opts", None) or {}).get("aspect_ratio"),
                ),
                separators=(",", ":"),
            ).encode("utf-8")
            manifest_hasher.update(len(record).to_bytes(8, byteorder="big"))
            manifest_hasher.update(record)
        self._manifest_fingerprint = manifest_hasher.hexdigest()

    def set_chunk_size(self, chunk_size: int) -> None:
        self.set_chunk_sizes((chunk_size,))

    def set_chunk_sizes(self, chunk_sizes: tuple[int, ...]) -> None:
        """Retain all resume chunk sizes without inventing one global divisor."""
        normalized_chunk_sizes = tuple(sorted(set(chunk_sizes)))
        if not normalized_chunk_sizes or any(chunk_size <= 0 for chunk_size in normalized_chunk_sizes):
            raise ValueError(f"chunk_sizes must contain positive integers, got {chunk_sizes!r}.")
        self._chunk_sizes = normalized_chunk_sizes
        self.chunk_size = normalized_chunk_sizes[0] if len(normalized_chunk_sizes) == 1 else 0

    def set_stream_topology(
        self,
        *,
        detshuffle: bool,
        sample_shuffle_buffer_size: int,
        resumable_shuffle: bool = False,
        dephase_resumable_shuffle_workers: bool = False,
    ) -> None:
        """Attach sample-shuffle settings required to validate exact resume state."""
        if dephase_resumable_shuffle_workers and not resumable_shuffle:
            raise ValueError("Worker-dephased shuffle windows require resumable_shuffle=True.")
        self._detshuffle = detshuffle
        self._sample_shuffle_buffer_size = sample_shuffle_buffer_size
        self._resumable_shuffle = resumable_shuffle
        self._dephase_resumable_shuffle_workers = dephase_resumable_shuffle_workers

    def set_epoch(self, epoch: int, start_index: int) -> None:
        self.epoch = epoch
        self.start_index = start_index

    def _initial_seed(self, global_worker_id: int) -> int:
        return self.shuffle_seed_offset + global_worker_id

    def _epoch_seed(self, global_worker_id: int, epoch: int) -> int:
        return self.shuffle_seed_offset + global_worker_id + epoch * 1_000_003

    def _worker_seed(self, global_worker_id: int) -> int:
        return self.shuffle_seed_offset + global_worker_id + 17

    @staticmethod
    def _effective_tar_sample_count(url: TarSample) -> int:
        """Return a positive sample count for one TAR.

        ``TarSample.num_samples`` is populated for real WebDataset shards. Unit
        tests and synthetic inputs may leave it unset, so fall back to ``1`` to
        preserve a sensible weighting behavior.
        """
        num_samples = int(getattr(url, "num_samples", 0) or 0)
        return max(1, num_samples)

    @staticmethod
    def _get_worker_sample_skip(total_samples: int, worker_id: int, num_workers: int) -> int:
        if num_workers <= 0:
            raise ValueError(f"num_workers must be positive, got {num_workers}")
        base_skip = total_samples // num_workers
        if worker_id < total_samples % num_workers:
            base_skip += 1
        return base_skip

    def _get_resume_state(self, worker_id: int, num_workers: int) -> tuple[int, int, int]:
        resume_epoch = self.epoch
        resume_sample_index = self.start_index
        if self.resume_flag:
            resume_epoch = int(os.environ.get("WDS_EPOCH_NUM", resume_epoch))
            if "WDS_START_INDEX" in os.environ:
                resume_sample_index = int(os.environ["WDS_START_INDEX"])
        if len(self._chunk_sizes) > 1:
            if resume_sample_index > 0:
                raise RuntimeError(
                    "WDS_START_INDEX cannot map a positive global sample offset onto a multi-aspect mixture with "
                    f"multiple chunk sizes {self._chunk_sizes}. Resume requires exact stream-scoped dataloader state."
                )
            return resume_epoch, 0, 0
        worker_sample_skip = self._get_worker_sample_skip(resume_sample_index, worker_id, num_workers)
        return resume_epoch, worker_sample_skip // self.chunk_size, worker_sample_skip % self.chunk_size

    def _topology_fingerprint(self, *, world_size: int, num_workers: int) -> str:
        """Fingerprint the deterministic multi-aspect stream and worker topology."""
        if not self._manifest_fingerprint:
            raise RuntimeError("Multi-aspect manifest fingerprint is unavailable; call set_urls() first.")
        payload = {
            "algorithm": "weighted_multi_aspect_stream_v1",
            "chunk_sizes": list(self._chunk_sizes),
            "detshuffle": self._detshuffle,
            "manifest_fingerprint": self._manifest_fingerprint,
            "num_workers": num_workers,
            "resumable_shuffle": self._resumable_shuffle,
            "sample_shuffle_buffer_size": self._sample_shuffle_buffer_size,
            "shuffle": self.shuffle,
            "shuffle_seed_offset": self.shuffle_seed_offset,
            "split_by_node": self.split_by_node,
            "split_by_worker": self.split_by_worker,
            "state_namespace": self.state_namespace,
            "weights": sorted((self.data_weight_dict or {}).items()),
            "world_size": world_size,
        }
        if self._dephase_resumable_shuffle_workers:
            payload["sample_shuffle_algorithm"] = "bounded_block_rank_worker_dephased_v4"
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _load_exact_resume_state(
        self,
        *,
        worker_id: int,
        topology_fingerprint: str,
    ) -> tuple[int, int, int, int] | None:
        """Load one exact stream anchor from the rank-local checkpoint payload."""
        if not self.resume_flag or os.environ.get(NO_REPLACE_PREFER_WDS_START_INDEX_ENV) == "1":
            return None
        payload_raw = os.environ.get(NO_REPLACE_STATE_ENV)
        if not payload_raw:
            return None
        try:
            payload = json.loads(payload_raw)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Invalid {NO_REPLACE_STATE_ENV} payload.") from error
        stream_payload = payload.get(self.state_namespace)
        if not isinstance(stream_payload, dict):
            return None
        worker_state = stream_payload.get(str(worker_id))
        if not isinstance(worker_state, dict):
            return None
        raw_values = {
            "anchor_epoch": worker_state.get("anchor_epoch", worker_state.get("epoch", 0)),
            "anchor_index": worker_state.get("anchor_index", 0),
            "anchor_sample_offset": worker_state.get("anchor_sample_offset", 0),
            "sample_offset": worker_state.get("sample_offset", 0),
        }
        context = f"multi-aspect stream {self.state_namespace!r}"
        raw_values = {
            field_name: require_nonnegative_int(value, field_name=field_name, context=context)
            for field_name, value in raw_values.items()
        }
        saved_fingerprint = worker_state.get("topology_fingerprint", "")
        saved_fingerprint = require_topology_fingerprint(
            saved_fingerprint,
            context=context,
            required=any(raw_values.values()),
        )
        if saved_fingerprint and saved_fingerprint != topology_fingerprint:
            raise RuntimeError(
                f"Multi-aspect topology changed for stream {self.state_namespace!r}: "
                f"checkpoint={saved_fingerprint}, current={topology_fingerprint}."
            )
        return (
            raw_values["anchor_epoch"],
            raw_values["anchor_index"],
            raw_values["anchor_sample_offset"],
            raw_values["sample_offset"],
        )

    def _split_urls_by_aspect_ratio(self, urls: list[TarSample]) -> dict[str, list[TarSample]]:
        url_aspect_split: dict[str, list[TarSample]] = defaultdict(list)
        for url in urls:
            dset_info = url.meta
            if "aspect_ratio" not in dset_info.opts:
                raise ValueError("aspect_ratio should be specified in dataset_info when using multi aspect distributor")
            aspect_ratio = dset_info.opts["aspect_ratio"]
            url_aspect_split[aspect_ratio].append(url)
        for aspect_ratio in url_aspect_split:
            url_aspect_split[aspect_ratio] = sorted(
                url_aspect_split[aspect_ratio], key=lambda tar: (tar.path, tar.root)
            )
        return url_aspect_split

    def _allocate_workers_to_aspects(
        self,
        url_aspect_split: dict[str, list[TarSample]],
        num_workers_all: int,
    ) -> list[tuple[str, int]]:
        if self.verbose:
            log.info(
                f"#URLs for each aspect ratio: {[len(url_aspect_split[aspect_ratio]) for aspect_ratio in url_aspect_split]}"
            )
        num_aspects = len(url_aspect_split)
        assert num_workers_all >= num_aspects

        aspect_keys = sorted(url_aspect_split.keys())
        target_ratio = np.array([len(url_aspect_split[key]) for key in aspect_keys])
        target_ratio = target_ratio / target_ratio.sum()
        aspect_worker_allocation = np.ones([num_aspects], dtype=np.int64)
        for _ in range(num_workers_all - num_aspects):
            current_ratio = aspect_worker_allocation / aspect_worker_allocation.sum()
            aspect_worker_allocation[np.argmin(current_ratio - target_ratio)] += 1

        if self.verbose:
            log.info(f"Aspects: {aspect_keys}")
            log.info(f"Target ratio: {target_ratio}")
            log.info(f"Worker allocation: {aspect_worker_allocation}")
            log.info(f"Discrepancy: {aspect_worker_allocation / aspect_worker_allocation.sum() / target_ratio}")
        return [(k, v) for k, v in zip(aspect_keys, aspect_worker_allocation.tolist())]

    def _obtain_node_worker_url_mapping(
        self,
        url_aspect_split: dict[str, list[TarSample]],
        aspect_worker_allocation: list[tuple[str, int]],
        rank: int,
        worker_id: int,
        num_workers: int,
    ) -> list[TarSample]:
        global_worker_id = rank * num_workers + worker_id
        cumulative = 0
        aspect_key = None
        worker_count = 0
        chunk_id = 0
        for aspect_key_candidate, worker_count_candidate in aspect_worker_allocation:
            cumulative += worker_count_candidate
            if global_worker_id < cumulative:
                aspect_key = aspect_key_candidate
                worker_count = worker_count_candidate
                chunk_id = global_worker_id - cumulative + worker_count_candidate
                break
        if aspect_key is None:
            raise RuntimeError("Failed to assign an aspect ratio to the worker.")

        if self.verbose:
            log.info(f"GID={global_worker_id}, aspect_key={aspect_key}, chunk_id={chunk_id}")
        urls_asp = url_aspect_split[aspect_key]
        if len(urls_asp) >= worker_count:
            return urls_asp[chunk_id::worker_count]
        return urls_asp[chunk_id % len(urls_asp) : chunk_id % len(urls_asp) + 1]

    def obtain_url_list(self) -> list[TarSample]:
        rank, world_size, physical_worker_id, num_workers = pytorch_worker_info()
        worker_id = _logical_resume_worker_id(
            state_namespace=self.state_namespace,
            physical_worker_id=physical_worker_id,
            num_workers=num_workers,
        )
        if self.verbose:
            log.info(f"PytorchShardList rank {rank} of {world_size}")
            log.info(f"PytorchShardList worker {worker_id} of {num_workers}")

        nworkers_all = world_size * num_workers
        aspect_worker_allocation = self._allocate_workers_to_aspects(self.url_aspect_split, nworkers_all)
        urls = self._obtain_node_worker_url_mapping(
            self.url_aspect_split,
            aspect_worker_allocation,
            rank,
            worker_id,
            num_workers,
        )

        if self.verbose:
            log.info("List of urls (before shuffle)")
            log.info(urls[0:10])

        if self.shuffle:
            global_worker_id = rank * num_workers + worker_id
            random.Random(self._initial_seed(global_worker_id)).shuffle(urls)

        topology_fingerprint = self._topology_fingerprint(world_size=world_size, num_workers=num_workers)
        exact_resume_state = self._load_exact_resume_state(
            worker_id=worker_id,
            topology_fingerprint=topology_fingerprint,
        )
        if exact_resume_state is None:
            resume_epoch, start_index_per_worker, skip_samples_per_worker = self._get_resume_state(
                worker_id,
                num_workers,
            )
            resume_anchor_epoch = 0
            resume_anchor_index = resume_epoch * len(urls) + start_index_per_worker
            resume_anchor_sample_offset = skip_samples_per_worker
            resume_output_offset = 0
            resume_legacy_stream_offset = False
        else:
            resume_anchor_epoch, resume_anchor_index, resume_anchor_sample_offset, resume_output_offset = (
                exact_resume_state
            )
            resume_epoch = 0
            start_index_per_worker = resume_anchor_index
            skip_samples_per_worker = resume_anchor_sample_offset
            resume_legacy_stream_offset = False
        if self._resumable_shuffle:
            # The bounded shuffle replays and skips the raw anchor itself so it
            # can reconstruct the exact pending output block.
            skip_samples_per_worker = 0

        self._worker_resume_epoch = resume_epoch
        self._worker_start_index = start_index_per_worker
        self._worker_skip_samples = skip_samples_per_worker
        self._worker_resume_anchor_epoch = resume_anchor_epoch
        self._worker_resume_anchor_index = resume_anchor_index
        self._worker_resume_anchor_sample_offset = resume_anchor_sample_offset
        self._worker_resume_output_offset = resume_output_offset
        self._worker_resume_legacy_stream_offset = resume_legacy_stream_offset
        self._worker_topology_fingerprint = topology_fingerprint

        if self.verbose:
            log.info("List of urls (after shuffle)")
            log.info(urls[0:10])
            log.info(f"PytorchShardList got {len(urls)} urls")
        return urls

    def __iter__(self) -> Iterator[dict[str, Any]]:  # type: ignore[override]
        url_list = self.obtain_url_list()
        assert len(url_list) > 0, "No urls found"
        rank, _world_size, physical_worker_id, num_workers = pytorch_worker_info()
        worker_id = _logical_resume_worker_id(
            state_namespace=self.state_namespace,
            physical_worker_id=physical_worker_id,
            num_workers=num_workers,
        )
        global_worker_id = rank * num_workers + worker_id
        total_steps_to_skip = self._worker_resume_epoch * len(url_list) + self._worker_start_index
        pending_skip_samples = self._worker_skip_samples

        def build_sample(url: TarSample, stream_index: int) -> dict[str, Any]:
            source = getattr(url.meta, "source", "") or "__unknown__"
            yielded_url = attrs.evolve(
                url,
                sample_meta=NoReplaceSampleInfo(
                    dataset_name=source,
                    sample_stream_name=self.state_namespace,
                    sample_rank=rank,
                    sample_worker_id=worker_id,
                    sample_epoch=0,
                    sample_index=stream_index + 1,
                    sample_resume_anchor_epoch=self._worker_resume_anchor_epoch,
                    sample_resume_anchor_index=self._worker_resume_anchor_index,
                    sample_resume_anchor_sample_offset=self._worker_resume_anchor_sample_offset,
                    sample_resume_offset=self._worker_resume_output_offset,
                    sample_resume_legacy_stream_offset=self._worker_resume_legacy_stream_offset,
                    sample_topology_fingerprint=self._worker_topology_fingerprint,
                ),
            )
            sample: dict[str, Any] = {"url": yielded_url}
            return sample

        if self.data_weight_dict:
            rng = random.Random(self._worker_seed(global_worker_id))
            urls_by_source: dict[str, list[TarSample]] = defaultdict(list)
            for url in url_list:
                source = getattr(url.meta, "source", "") or "__unknown__"
                urls_by_source[source].append(url)
            source_names = list(urls_by_source.keys())
            source_weights = []
            for source_name in source_names:
                source_urls = urls_by_source[source_name]
                local_source_sample_mass = sum(self._effective_tar_sample_count(url) for url in source_urls)
                sampling_rate = max(0.0, float(self.data_weight_dict.get(source_name, 1.0)))
                source_weights.append(sampling_rate * local_source_sample_mass)
            if sum(max(0.0, weight) for weight in source_weights) <= 0:
                source_weights = [1.0] * len(source_names)
            next_idx_per_source = {source_name: 0 for source_name in source_names}

            for _ in range(total_steps_to_skip):
                chosen_source = rng.choices(source_names, weights=source_weights, k=1)[0]
                source_urls = urls_by_source[chosen_source]
                assert len(source_urls) > 0, f"No urls found for source {chosen_source}"
                source_idx = next_idx_per_source[chosen_source] % len(source_urls)
                if source_idx == 0 and self.shuffle:
                    rng.shuffle(source_urls)
                    urls_by_source[chosen_source] = source_urls
                next_idx_per_source[chosen_source] += 1

            stream_index = total_steps_to_skip
            while True:
                chosen_source = rng.choices(source_names, weights=source_weights, k=1)[0]
                source_urls = urls_by_source[chosen_source]
                assert len(source_urls) > 0, f"No urls found for source {chosen_source}"
                source_idx = next_idx_per_source[chosen_source] % len(source_urls)
                if source_idx == 0 and self.shuffle:
                    rng.shuffle(source_urls)
                    urls_by_source[chosen_source] = source_urls
                sample = build_sample(source_urls[source_idx], stream_index)
                if pending_skip_samples > 0:
                    sample["skip_samples"] = pending_skip_samples
                    pending_skip_samples = 0
                yield sample
                next_idx_per_source[chosen_source] += 1
                stream_index += 1

        start_epoch = total_steps_to_skip // len(url_list)
        start_offset = total_steps_to_skip % len(url_list)
        stream_index = total_steps_to_skip
        while True:
            epoch_urls = list(url_list)
            if self.shuffle:
                random.Random(self._epoch_seed(global_worker_id, start_epoch)).shuffle(epoch_urls)
            for url in epoch_urls[start_offset:]:
                sample = build_sample(url, stream_index)
                if pending_skip_samples > 0:
                    sample["skip_samples"] = pending_skip_samples
                    pending_skip_samples = 0
                yield sample
                stream_index += 1
            start_epoch += 1
            start_offset = 0


class NoReplaceShardlistBasic(IterableDataset):
    """Deterministic weighted shard distributor that does not sample with replacement.

    Each epoch groups shards by ``TarSample.meta.source``, expands each source by
    its sampling weight, shuffles deterministically, and then shards the epoch
    list across global rank/worker IDs. The iterator records per-worker
    epoch/index metadata in ``SampleInfo`` so checkpoint callbacks can resume
    the no-replace stream.
    """

    supports_mixed_chunk_sizes: bool = True
    supports_exact_per_tar_counts: bool = True

    def __init__(
        self,
        data_weight_dict: dict[str, float] | None = None,
        shuffle: bool = True,
        split_by_node: bool = True,
        split_by_worker: bool = True,
        resume_flag: bool = True,
        verbose: bool = False,
        is_infinite_loader: bool = True,
        max_epochs: int = 100000,
        shuffle_seed_offset: int = 0,
        state_namespace: str = NO_REPLACE_DEFAULT_STREAM,
        coherent_source_groups: bool = False,
        coherent_source_groups_per_worker: bool = False,
        coherent_source_group_size: int | None = None,
        coherent_source_random_block_interval: int | None = None,
        coherent_source_alternate_group_size: int | None = None,
        source_coverage_first: bool = False,
        source_coverage_expected_sources: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        if shuffle_seed_offset < 0:
            raise ValueError(f"shuffle_seed_offset must be non-negative, got {shuffle_seed_offset}")
        if not state_namespace:
            raise ValueError("state_namespace must be a non-empty string")
        if coherent_source_groups and coherent_source_groups_per_worker:
            raise ValueError("Coherent source grouping scopes are mutually exclusive.")
        if coherent_source_group_size is not None:
            if not coherent_source_groups_per_worker:
                raise ValueError("coherent_source_group_size requires coherent_source_groups_per_worker=True.")
            if coherent_source_group_size < 1:
                raise ValueError(f"coherent_source_group_size must be positive, got {coherent_source_group_size}.")
        if coherent_source_random_block_interval is not None:
            if not coherent_source_groups_per_worker:
                raise ValueError(
                    "coherent_source_random_block_interval requires coherent_source_groups_per_worker=True."
                )
            if coherent_source_random_block_interval < 2:
                raise ValueError(
                    "coherent_source_random_block_interval must be at least 2, got "
                    f"{coherent_source_random_block_interval}."
                )
        if coherent_source_alternate_group_size is not None:
            if coherent_source_random_block_interval is None:
                raise ValueError("coherent_source_alternate_group_size requires coherent_source_random_block_interval.")
            if coherent_source_alternate_group_size < 1:
                raise ValueError(
                    "coherent_source_alternate_group_size must be positive, got "
                    f"{coherent_source_alternate_group_size}."
                )
        normalized_expected_sources = tuple(source_coverage_expected_sources)
        if source_coverage_first and not normalized_expected_sources:
            raise ValueError("source_coverage_first requires a non-empty source_coverage_expected_sources manifest.")
        if normalized_expected_sources and not source_coverage_first:
            raise ValueError("source_coverage_expected_sources requires source_coverage_first=True.")
        if any(not isinstance(source, str) or not source for source in normalized_expected_sources):
            raise ValueError("source_coverage_expected_sources must contain only non-empty strings.")
        if len(set(normalized_expected_sources)) != len(normalized_expected_sources):
            raise ValueError("source_coverage_expected_sources must not contain duplicates.")
        self.data_weight_dict = data_weight_dict
        self.shuffle = shuffle
        self.split_by_node = split_by_node
        self.split_by_worker = split_by_worker
        self.resume_flag = resume_flag
        self.verbose = verbose
        self.is_infinite_loader = is_infinite_loader
        self.max_epochs = max_epochs
        self.shuffle_seed_offset = shuffle_seed_offset
        self.state_namespace = state_namespace
        self.coherent_source_groups = coherent_source_groups
        self.coherent_source_groups_per_worker = coherent_source_groups_per_worker
        self.coherent_source_group_size = coherent_source_group_size
        self.coherent_source_random_block_interval = coherent_source_random_block_interval
        self.coherent_source_alternate_group_size = coherent_source_alternate_group_size
        self.source_coverage_first: bool = source_coverage_first
        self.source_coverage_expected_sources: tuple[str, ...] = normalized_expected_sources
        self.epoch = 0
        self.index = 0
        self._pending_skip_samples = 0
        self._resume_anchor_epoch = 0
        self._resume_anchor_index = 0
        self._resume_anchor_sample_offset = 0
        self._resume_sample_offset = 0
        self._resume_legacy_stream_offset = False
        self._detshuffle: bool | None = None
        self._sample_shuffle_buffer_size: int | None = None
        self._resumable_shuffle = False
        self._dephase_resumable_shuffle_workers = False
        self._chunk_sizes: tuple[int, ...] = ()
        self._manifest_fingerprint = ""
        self._has_legacy_average_tar_counts = False
        self.urls: list[TarSample] = []
        self.urls_by_source: dict[str, list[TarSample]] | None = None
        self.urls_w_repetition: list[TarSample] | None = None
        if self.verbose:
            log.info("NoReplaceShardlistBasic init")

    def set_urls(self, urls: list[TarSample]) -> None:
        """Set shard URLs in deterministic path order."""
        if len(urls) == 0:
            raise ValueError("No URLs provided to NoReplaceShardlistBasic")
        self.urls = sorted(urls, key=lambda url: (url.root, url.path))
        self._has_legacy_average_tar_counts = any(
            bool((getattr(url.meta, "opts", None) or {}).get(WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT))
            for url in self.urls
        )
        self._manifest_fingerprint = self._compute_manifest_fingerprint()
        self._validate_source_coverage_manifest()
        self.urls_by_source = None
        self.urls_w_repetition = None

    def set_chunk_size(self, chunk_size: int) -> None:
        """Set the underlying shard chunk size."""
        self.set_chunk_sizes((chunk_size,))

    def set_chunk_sizes(self, chunk_sizes: tuple[int, ...]) -> None:
        """Set all declared shard chunk sizes used by this exact-count stream."""
        normalized_chunk_sizes = tuple(sorted(set(chunk_sizes)))
        if not normalized_chunk_sizes or any(chunk_size <= 0 for chunk_size in normalized_chunk_sizes):
            raise ValueError(f"chunk_sizes must contain positive integers, got {chunk_sizes!r}.")
        self._chunk_sizes = normalized_chunk_sizes
        # This legacy scalar is intentionally zero for a heterogeneous stream.
        # No-replace resume maps exact per-TAR sample counts instead.
        self.chunk_size = normalized_chunk_sizes[0] if len(normalized_chunk_sizes) == 1 else 0

    def set_stream_topology(
        self,
        *,
        detshuffle: bool,
        sample_shuffle_buffer_size: int,
        resumable_shuffle: bool = False,
        dephase_resumable_shuffle_workers: bool = False,
    ) -> None:
        """Attach post-TAR shuffle settings that affect exact stream replay."""
        if dephase_resumable_shuffle_workers and not resumable_shuffle:
            raise ValueError("Worker-dephased shuffle windows require resumable_shuffle=True.")
        self._detshuffle = detshuffle
        self._sample_shuffle_buffer_size = sample_shuffle_buffer_size
        self._resumable_shuffle = resumable_shuffle
        self._dephase_resumable_shuffle_workers = dephase_resumable_shuffle_workers

    def set_epoch(self, epoch: int, start_index: int) -> None:
        """Set current resume epoch and per-worker index."""
        self.epoch = epoch
        self.index = start_index

    @staticmethod
    def _get_worker_sample_skip(total_samples: int, worker_id: int, num_workers: int) -> int:
        """Return the number of rank-local samples assigned to one worker."""
        if num_workers <= 0:
            raise ValueError(f"num_workers must be positive, got {num_workers}")
        base_skip = total_samples // num_workers
        if worker_id < total_samples % num_workers:
            base_skip += 1
        return base_skip

    @staticmethod
    def _source_name(url: TarSample) -> str:
        """Return the tokenizer source name for one shard."""
        source = getattr(url.meta, "source", "") or ""
        return source if source else "__unknown__"

    def _source_weight(self, source: str) -> float:
        """Return a non-negative sampling weight for a source."""
        if self.data_weight_dict is None:
            return 1.0
        return max(0.0, float(self.data_weight_dict.get(source, 1.0)))

    def _validate_source_coverage_manifest(self) -> None:
        """Require the resolved positive-weight sources to match the frozen coverage manifest."""
        if not self.source_coverage_first:
            return
        expected_sources = set(self.source_coverage_expected_sources)
        inactive_sources = sorted(source for source in expected_sources if self._source_weight(source) <= 0.0)
        if inactive_sources:
            raise ValueError(
                "Source coverage requires positive sampling weights for every expected source; "
                f"inactive={inactive_sources}."
            )
        resolved_sources = {self._source_name(url) for url in self.urls}
        missing_sources = sorted(expected_sources - resolved_sources)
        unexpected_sources = sorted(resolved_sources - expected_sources)
        if missing_sources or unexpected_sources:
            raise ValueError(
                "Resolved no-replace sources do not match the source coverage manifest: "
                f"missing={missing_sources}, unexpected={unexpected_sources}."
            )

    def _compute_manifest_fingerprint(self) -> str:
        """Hash the resolved TAR manifest without materializing another full URL list."""
        manifest_hasher = hashlib.sha256()
        for url in self.urls:
            record = json.dumps(
                (
                    url.root,
                    url.path,
                    self._source_name(url),
                    int(url.num_samples or 0),
                    url.sample_keys_full_list,
                    url.dset_id,
                    url.keys,
                ),
                separators=(",", ":"),
            ).encode("utf-8")
            manifest_hasher.update(len(record).to_bytes(8, byteorder="big"))
            manifest_hasher.update(record)
        return manifest_hasher.hexdigest()

    def _topology_fingerprint(
        self,
        *,
        world_size: int,
        num_workers: int,
        legacy_chunk_size: int | None = None,
    ) -> str:
        """Fingerprint the resolved manifest, weighting, grouping, and worker topology."""
        if not self._manifest_fingerprint:
            raise RuntimeError("No-replace manifest fingerprint is unavailable; call set_urls() first.")
        payload = {
            "manifest_fingerprint": self._manifest_fingerprint,
            "weights": sorted((self.data_weight_dict or {}).items()),
            "shuffle": self.shuffle,
            "shuffle_seed_offset": self.shuffle_seed_offset,
            "detshuffle": self._detshuffle,
            "sample_shuffle_buffer_size": self._sample_shuffle_buffer_size,
            "sample_shuffle_algorithm": (
                "bounded_block_rank_worker_dephased_v4"
                if self._resumable_shuffle and self._dephase_resumable_shuffle_workers
                else "bounded_block_v1"
                if self._resumable_shuffle
                else "webdataset_v1"
            ),
            "state_namespace": self.state_namespace,
            "is_infinite_loader": self.is_infinite_loader,
            "max_epochs": self.max_epochs,
            "split_by_node": self.split_by_node,
            "split_by_worker": self.split_by_worker,
            "coherent_source_groups": self.coherent_source_groups,
            "coherent_source_groups_per_worker": self.coherent_source_groups_per_worker,
            "coherent_source_group_size": self.coherent_source_group_size,
            "coherent_source_random_block_interval": self.coherent_source_random_block_interval,
            "coherent_source_alternate_group_size": self.coherent_source_alternate_group_size,
            "source_coverage_first": self.source_coverage_first,
            "source_coverage_expected_sources": self.source_coverage_expected_sources,
            "world_size": world_size,
            "num_workers": num_workers,
        }
        if legacy_chunk_size is not None:
            payload["chunk_size"] = legacy_chunk_size
        elif len(self._chunk_sizes) > 1:
            payload["chunk_sizes"] = list(self._chunk_sizes)
        else:
            payload["chunk_size"] = self._chunk_sizes[0] if self._chunk_sizes else 0
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _legacy_mixed_chunk_topology_fingerprints(self, *, world_size: int, num_workers: int) -> set[str]:
        """Return fingerprints emitted before mixed no-replace chunk sizes were represented explicitly."""
        if len(self._chunk_sizes) <= 1:
            return set()
        return {
            self._topology_fingerprint(
                world_size=world_size,
                num_workers=num_workers,
                legacy_chunk_size=chunk_size,
            )
            for chunk_size in self._chunk_sizes
        }

    @staticmethod
    def _effective_tar_sample_count(url: TarSample) -> int:
        """Return a positive sample count for source-coherent grouping."""
        num_samples = int(getattr(url, "num_samples", 0) or 0)
        return max(1, num_samples)

    def _group_urls_by_source(self) -> dict[str, list[TarSample]]:
        """Group configured URLs by source name."""
        grouped: dict[str, list[TarSample]] = defaultdict(list)
        for url in self.urls:
            grouped[self._source_name(url)].append(url)
        return {source: urls for source, urls in grouped.items() if len(urls) > 0}

    def _load_resume_state(self, rank: int, world_size: int, worker_id: int, num_workers: int) -> None:
        """Load a sample-exact cursor or a backward-compatible TAR cursor."""
        self._resume_legacy_stream_offset = False
        if not self.resume_flag:
            return
        prefer_wds_start_index = (
            os.environ.get(NO_REPLACE_PREFER_WDS_START_INDEX_ENV) == "1" and "WDS_START_INDEX" in os.environ
        )
        if prefer_wds_start_index:
            self._load_wds_start_state(rank=rank, world_size=world_size, worker_id=worker_id, num_workers=num_workers)
            return
        worker_state = self._load_json_resume_state(worker_id)
        if worker_state is not None:
            self.epoch = int(worker_state["epoch"])
            self._pending_skip_samples = 0
            if "sample_offset" in worker_state:
                expected_fingerprint = self._topology_fingerprint(world_size=world_size, num_workers=num_workers)
                saved_fingerprint = str(worker_state.get("topology_fingerprint", ""))
                legacy_fingerprints = self._legacy_mixed_chunk_topology_fingerprints(
                    world_size=world_size,
                    num_workers=num_workers,
                )
                if (
                    saved_fingerprint
                    and saved_fingerprint != expected_fingerprint
                    and saved_fingerprint not in legacy_fingerprints
                ):
                    raise RuntimeError(
                        f"No-replace topology changed for stream {self.state_namespace!r}: "
                        f"checkpoint={saved_fingerprint}, current={expected_fingerprint}. "
                        "Refusing to map a saved sample cursor onto different data or worker topology."
                    )
                if saved_fingerprint in legacy_fingerprints:
                    log.warning(
                        f"Accepting legacy mixed-chunk topology fingerprint for stream {self.state_namespace!r}; "
                        "the next checkpoint will record the full chunk-size set."
                    )
                self._resume_anchor_index = int(worker_state.get("anchor_index", 0))
                self._resume_anchor_sample_offset = int(worker_state.get("anchor_sample_offset", 0))
                self._resume_sample_offset = int(worker_state["sample_offset"])
                self._resume_anchor_epoch = int(worker_state.get("anchor_epoch", self.epoch))
                self.epoch = self._resume_anchor_epoch
                self.index = self._resume_anchor_index
            else:
                # V1 checkpoints recorded the next TAR index. Preserve that
                # coarse behavior and anchor future exact cursors at that TAR.
                self.index = int(worker_state["index"])
                self._resume_anchor_epoch = self.epoch
                self._resume_anchor_index = self.index
                self._resume_anchor_sample_offset = 0
                self._resume_sample_offset = 0
            log.info(
                f"NoReplaceShardlistBasic resume stream {self.state_namespace} worker {worker_id}: "
                f"epoch={self.epoch}, anchor={self._resume_anchor_index}, "
                f"anchor_sample_offset={self._resume_anchor_sample_offset}, "
                f"sample_offset={self._resume_sample_offset}",
                rank0_only=False,
            )
        elif "WDS_START_INDEX" in os.environ:
            self._load_wds_start_state(rank=rank, world_size=world_size, worker_id=worker_id, num_workers=num_workers)

    def _load_wds_start_state(self, *, rank: int, world_size: int, worker_id: int, num_workers: int) -> None:
        """Load a deterministic post-shuffle sample cursor from ``WDS_START_INDEX``."""
        start_sample_index = int(os.environ["WDS_START_INDEX"])
        if start_sample_index > 0 and self._has_legacy_average_tar_counts:
            raise RuntimeError(
                "WDS_START_INDEX cannot map a positive global sample offset onto hash-frozen legacy manifests "
                "with aggregate-only TAR counts. Resume from the tokenizer's anchor-based dataloader checkpoint state."
            )
        worker_sample_skip = self._get_worker_sample_skip(start_sample_index, worker_id, num_workers)
        epoch = int(os.environ.get("WDS_EPOCH_NUM", self.epoch))
        if "WDS_EPOCH_NUM" not in os.environ:
            while True:
                sharded_urls = self._shard_epoch_urls(
                    self._expand_epoch_urls(
                        epoch,
                        total_workers=world_size * num_workers,
                        world_size=world_size,
                        num_workers=num_workers,
                    ),
                    rank=rank,
                    world_size=world_size,
                    worker_id=worker_id,
                    num_workers=num_workers,
                )
                samples_per_worker_epoch = sum(self._effective_tar_sample_count(url) for url in sharded_urls)
                if worker_sample_skip < samples_per_worker_epoch:
                    break
                worker_sample_skip -= samples_per_worker_epoch
                epoch += 1

        self.epoch = epoch
        self.index = 0
        self._resume_anchor_epoch = epoch
        self._resume_anchor_index = 0
        self._resume_anchor_sample_offset = 0
        self._resume_sample_offset = worker_sample_skip
        self._resume_legacy_stream_offset = True
        self._pending_skip_samples = 0

    def _load_json_resume_state(self, worker_id: int) -> dict[str, Any] | None:
        """Return stream-scoped resume state for one worker from the env payload."""
        payload_raw = os.environ.get(NO_REPLACE_STATE_ENV)
        if not payload_raw:
            return None
        try:
            payload = json.loads(payload_raw)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Invalid {NO_REPLACE_STATE_ENV} payload.") from error
        if not isinstance(payload, dict):
            raise RuntimeError(f"Invalid {NO_REPLACE_STATE_ENV} payload: expected a dictionary.")
        stream_payload = payload.get(self.state_namespace)
        if stream_payload is None:
            return None
        if not isinstance(stream_payload, dict):
            raise RuntimeError(f"Invalid resume state for stream {self.state_namespace!r}: expected a dictionary.")
        worker_payload = stream_payload.get(str(worker_id))
        if worker_payload is None:
            return None
        if not isinstance(worker_payload, dict):
            raise RuntimeError(
                f"Invalid resume state for stream {self.state_namespace!r}, worker {worker_id}: expected a dictionary."
            )
        if "epoch" not in worker_payload:
            raise RuntimeError(
                f"Resume state for stream {self.state_namespace!r}, worker {worker_id} is missing epoch."
            )
        context = f"stream {self.state_namespace!r}, worker {worker_id}"
        epoch = require_nonnegative_int(worker_payload["epoch"], field_name="epoch", context=context)
        if "sample_offset" in worker_payload and "index" in worker_payload:
            raise RuntimeError(f"Ambiguous exact and coarse resume offsets for {context}.")
        if "sample_offset" in worker_payload:
            exact_values = {
                "epoch": epoch,
                "anchor_epoch": require_nonnegative_int(
                    worker_payload.get("anchor_epoch", epoch), field_name="anchor_epoch", context=context
                ),
                "anchor_index": require_nonnegative_int(
                    worker_payload.get("anchor_index", 0), field_name="anchor_index", context=context
                ),
                "anchor_sample_offset": require_nonnegative_int(
                    worker_payload.get("anchor_sample_offset", 0),
                    field_name="anchor_sample_offset",
                    context=context,
                ),
                "sample_offset": require_nonnegative_int(
                    worker_payload["sample_offset"], field_name="sample_offset", context=context
                ),
            }
            return {
                **exact_values,
                "topology_fingerprint": require_topology_fingerprint(
                    worker_payload.get("topology_fingerprint", ""),
                    context=context,
                    required=any(exact_values.values()),
                ),
            }
        if "index" in worker_payload:
            return {
                "epoch": epoch,
                "index": require_nonnegative_int(worker_payload["index"], field_name="index", context=context),
            }
        raise RuntimeError(f"Resume state for {context} contains neither sample_offset nor index.")

    def _build_weighted_url_repetition(self) -> list[TarSample]:
        """Return the source-weighted URL list for deterministic epoch reshuffling."""
        if self.urls_by_source is None:
            self.urls_by_source = self._group_urls_by_source()

        selection_rng = random.Random(self.shuffle_seed_offset)
        urls_w_repetition: list[TarSample] = []
        for source in sorted(self.urls_by_source):
            source_urls = list(self.urls_by_source[source])
            if self.shuffle:
                selection_rng.shuffle(source_urls)
            weight = self._source_weight(source)
            whole = int(weight)
            fractional = weight - whole
            urls_w_repetition.extend(source_urls * whole)
            fractional_count = int(fractional * len(source_urls))
            if fractional > 0.0 and fractional_count == 0 and len(source_urls) > 0:
                fractional_count = 1
            urls_w_repetition.extend(source_urls[:fractional_count])

        if len(urls_w_repetition) == 0:
            raise ValueError("NoReplaceShardlistBasic produced no URLs; check source sampling weights.")
        return urls_w_repetition

    def _build_source_coherent_groups(
        self,
        epoch_urls: list[TarSample],
        *,
        epoch: int,
        group_size: int,
    ) -> list[list[TarSample]]:
        """Build mostly source-homogeneous URL groups of a fixed size."""
        if group_size < 1:
            raise ValueError(f"group_size must be positive, got {group_size}.")

        urls_by_source: dict[str, list[TarSample]] = defaultdict(list)
        for url in epoch_urls:
            urls_by_source[self._source_name(url)].append(url)

        source_groups: list[list[TarSample]] = []
        remainder_urls: list[TarSample] = []
        for source in sorted(urls_by_source):
            # Stable sorting keeps the epoch-randomized order among equal-sized
            # shards while preventing early worker/source drift from uneven TARs.
            source_urls = sorted(urls_by_source[source], key=self._effective_tar_sample_count)
            full_group_count = len(source_urls) // group_size
            for group_idx in range(full_group_count):
                start_idx = group_idx * group_size
                group = source_urls[start_idx : start_idx + group_size]
                if self.shuffle:
                    random.Random(self.shuffle_seed_offset + epoch * 1_000_003 + group_idx).shuffle(group)
                source_groups.append(group)
            remainder_urls.extend(source_urls[full_group_count * group_size :])

        remainder_groups = [
            remainder_urls[start_idx : start_idx + group_size]
            for start_idx in range(0, len(remainder_urls), group_size)
        ]
        groups = source_groups + remainder_groups
        if self.shuffle:
            random.Random(self.shuffle_seed_offset + epoch + 2_000_003).shuffle(groups)
        return groups

    def _coherently_group_epoch_urls(
        self,
        epoch_urls: list[TarSample],
        *,
        epoch: int,
        total_workers: int,
    ) -> list[TarSample]:
        """Group each all-worker URL block by source without changing exposure."""
        groups = self._build_source_coherent_groups(
            epoch_urls,
            epoch=epoch,
            group_size=total_workers,
        )
        return [url for group in groups for url in group]

    def _coherently_group_epoch_urls_per_worker(
        self,
        epoch_urls: list[TarSample],
        *,
        epoch: int,
        world_size: int,
        num_workers: int,
        rank_group_size_override: int | None = None,
    ) -> list[TarSample]:
        """Align each DataLoader worker stream across ranks while allowing different sources per worker."""
        if world_size < 1 or num_workers < 1:
            raise ValueError(f"world_size and num_workers must be positive, got {world_size} and {num_workers}.")

        rank_group_size = rank_group_size_override or self.coherent_source_group_size or world_size
        if rank_group_size > world_size:
            raise ValueError(
                f"coherent_source_group_size cannot exceed world_size, got {rank_group_size} and {world_size}."
            )
        if world_size % rank_group_size != 0:
            return self._coherently_group_epoch_urls_per_worker_uneven(
                epoch_urls,
                epoch=epoch,
                world_size=world_size,
                num_workers=num_workers,
                rank_group_size=rank_group_size,
            )

        rank_group_count = world_size // rank_group_size
        groups = self._build_source_coherent_groups(
            epoch_urls,
            epoch=epoch,
            group_size=rank_group_size,
        )
        full_groups = [group for group in groups if len(group) == rank_group_size]
        tail_urls = [url for group in groups if len(group) != rank_group_size for url in group]
        groups_per_block = num_workers * rank_group_count
        full_block_count = len(full_groups) // groups_per_block
        output: list[TarSample] = []
        for block_idx in range(full_block_count):
            block_start = block_idx * groups_per_block
            worker_rank_groups = full_groups[block_start : block_start + groups_per_block]
            for rank in range(world_size):
                rank_group_id, rank_group_offset = divmod(rank, rank_group_size)
                for worker_id in range(num_workers):
                    group_index = worker_id * rank_group_count + rank_group_id
                    output.append(worker_rank_groups[group_index][rank_group_offset])

        for group in full_groups[full_block_count * groups_per_block :]:
            tail_urls.extend(group)
        output.extend(tail_urls)
        return output

    def _coherently_group_epoch_urls_per_worker_uneven(
        self,
        epoch_urls: list[TarSample],
        *,
        epoch: int,
        world_size: int,
        num_workers: int,
        rank_group_size: int,
    ) -> list[TarSample]:
        """Align per-worker streams over a final smaller rank subgroup without changing exposure."""
        rank_group_count = (world_size + rank_group_size - 1) // rank_group_size
        final_group_size = world_size - rank_group_size * (rank_group_count - 1)
        rank_group_sizes = [rank_group_size] * (rank_group_count - 1) + [final_group_size]
        group_sizes_per_block = tuple(rank_group_sizes * num_workers)
        group_buckets, tail_urls = self._build_source_coherent_group_buckets(
            epoch_urls,
            epoch=epoch,
            group_sizes=group_sizes_per_block,
        )

        required_per_block = Counter(group_sizes_per_block)
        full_block_count = min(
            len(group_buckets.get(group_size, [])) // required_count
            for group_size, required_count in required_per_block.items()
        )
        group_offsets = {group_size: 0 for group_size in required_per_block}
        output: list[TarSample] = []
        for _ in range(full_block_count):
            worker_rank_groups: list[list[TarSample]] = []
            for group_size in group_sizes_per_block:
                group_offset = group_offsets[group_size]
                worker_rank_groups.append(group_buckets[group_size][group_offset])
                group_offsets[group_size] = group_offset + 1

            for rank in range(world_size):
                rank_group_id = min(rank // rank_group_size, rank_group_count - 1)
                rank_group_offset = rank - rank_group_id * rank_group_size
                for worker_id in range(num_workers):
                    group_index = worker_id * rank_group_count + rank_group_id
                    output.append(worker_rank_groups[group_index][rank_group_offset])

        for group_size in sorted(group_buckets):
            for group in group_buckets[group_size][group_offsets.get(group_size, 0) :]:
                tail_urls.extend(group)
        output.extend(tail_urls)
        return output

    def _build_source_coherent_group_buckets(
        self,
        epoch_urls: list[TarSample],
        *,
        epoch: int,
        group_sizes: tuple[int, ...],
    ) -> tuple[dict[int, list[list[TarSample]]], list[TarSample]]:
        """Build deterministic source-homogeneous groups for a repeating size pattern."""
        if len(group_sizes) == 0 or any(group_size < 1 for group_size in group_sizes):
            raise ValueError(f"group_sizes must contain positive values, got {group_sizes}.")

        urls_by_source: dict[str, list[TarSample]] = defaultdict(list)
        for url in epoch_urls:
            urls_by_source[self._source_name(url)].append(url)

        minimum_group_size = min(group_sizes)
        eligible_group_sizes = sorted(set(group_sizes), reverse=True)
        group_buckets: dict[int, list[list[TarSample]]] = defaultdict(list)
        remainder_urls: list[TarSample] = []
        for source_index, source in enumerate(sorted(urls_by_source)):
            source_urls = sorted(urls_by_source[source], key=self._effective_tar_sample_count)
            pattern_rng = random.Random(self.shuffle_seed_offset + epoch * 1_000_003 + source_index)
            pattern_offset = pattern_rng.randrange(len(group_sizes)) if self.shuffle else 0
            source_offset = 0
            source_group_index = 0
            while len(source_urls) - source_offset >= minimum_group_size:
                remaining_count = len(source_urls) - source_offset
                group_size = group_sizes[(pattern_offset + source_group_index) % len(group_sizes)]
                if group_size > remaining_count:
                    group_size = next(size for size in eligible_group_sizes if size <= remaining_count)
                group = source_urls[source_offset : source_offset + group_size]
                if self.shuffle:
                    random.Random(
                        self.shuffle_seed_offset + epoch * 1_000_003 + source_index * 10_007 + source_group_index
                    ).shuffle(group)
                group_buckets[group_size].append(group)
                source_offset += group_size
                source_group_index += 1
            remainder_urls.extend(source_urls[source_offset:])

        if self.shuffle:
            for group_size, groups in group_buckets.items():
                random.Random(self.shuffle_seed_offset + epoch + 3_000_017 + group_size).shuffle(groups)
        return dict(group_buckets), remainder_urls

    def _mix_coherent_and_random_epoch_urls_per_worker(
        self,
        epoch_urls: list[TarSample],
        *,
        epoch: int,
        world_size: int,
        num_workers: int,
    ) -> list[TarSample]:
        """Alternate coherent blocks with untouched random blocks while preserving the epoch multiset."""
        interval = self.coherent_source_random_block_interval
        if interval is None:
            raise ValueError("A random block interval is required for mixed coherent-source layout.")

        total_workers = world_size * num_workers
        coherent_urls: list[TarSample] = []
        alternate_blocks: list[list[TarSample]] = []
        full_input_block_count = len(epoch_urls) // total_workers
        for block_index in range(full_input_block_count):
            block_start = block_index * total_workers
            block = epoch_urls[block_start : block_start + total_workers]
            if block_index % interval == interval - 1:
                alternate_blocks.append(block)
            else:
                coherent_urls.extend(block)
        epoch_tail = epoch_urls[full_input_block_count * total_workers :]

        coherent_epoch_urls = self._coherently_group_epoch_urls_per_worker(
            coherent_urls,
            epoch=epoch,
            world_size=world_size,
            num_workers=num_workers,
        )
        full_coherent_block_count = len(coherent_epoch_urls) // total_workers
        coherent_blocks = [
            coherent_epoch_urls[block_index * total_workers : (block_index + 1) * total_workers]
            for block_index in range(full_coherent_block_count)
        ]
        coherent_tail = coherent_epoch_urls[full_coherent_block_count * total_workers :]

        alternate_tail: list[TarSample] = []
        alternate_group_size = self.coherent_source_alternate_group_size
        if alternate_group_size is not None:
            alternate_urls = [url for block in alternate_blocks for url in block]
            alternate_epoch_urls = self._coherently_group_epoch_urls_per_worker(
                alternate_urls,
                epoch=epoch,
                world_size=world_size,
                num_workers=num_workers,
                rank_group_size_override=alternate_group_size,
            )
            full_alternate_block_count = len(alternate_epoch_urls) // total_workers
            alternate_blocks = [
                alternate_epoch_urls[block_index * total_workers : (block_index + 1) * total_workers]
                for block_index in range(full_alternate_block_count)
            ]
            alternate_tail = alternate_epoch_urls[full_alternate_block_count * total_workers :]

        output: list[TarSample] = []
        coherent_block_index = 0
        alternate_block_index = 0
        for block_index in range(full_input_block_count):
            use_random_block = block_index % interval == interval - 1
            if use_random_block and alternate_block_index < len(alternate_blocks):
                output.extend(alternate_blocks[alternate_block_index])
                alternate_block_index += 1
            elif not use_random_block and coherent_block_index < len(coherent_blocks):
                output.extend(coherent_blocks[coherent_block_index])
                coherent_block_index += 1

        for block in coherent_blocks[coherent_block_index:]:
            output.extend(block)
        for block in alternate_blocks[alternate_block_index:]:
            output.extend(block)
        output.extend(coherent_tail)
        output.extend(alternate_tail)
        output.extend(epoch_tail)
        return output

    def _promote_source_coverage_to_worker_prefix(
        self,
        epoch_urls: list[TarSample],
        *,
        epoch: int,
        total_workers: int,
    ) -> list[TarSample]:
        """Move one TAR per source into the shortest possible worker-local prefix.

        Global URL positions are later strided across rank/DataLoader-worker
        lanes. Filling complete global-worker blocks therefore guarantees that
        every expected source appears within the first
        ``ceil(num_sources / total_workers)`` TARs assigned to each lane. The
        residual order and complete weighted epoch multiset remain unchanged.
        """
        if total_workers < 1:
            raise ValueError(f"total_workers must be positive, got {total_workers}.")

        representative_by_source: dict[str, tuple[int, TarSample]] = {}
        for url_index, url in enumerate(epoch_urls):
            source = self._source_name(url)
            current = representative_by_source.get(source)
            if current is None or self._effective_tar_sample_count(url) < self._effective_tar_sample_count(current[1]):
                representative_by_source[source] = (url_index, url)

        expected_sources = set(self.source_coverage_expected_sources)
        observed_sources = set(representative_by_source)
        if observed_sources != expected_sources:
            raise RuntimeError(
                "Weighted no-replace epoch does not match the source coverage manifest: "
                f"missing={sorted(expected_sources - observed_sources)}, "
                f"unexpected={sorted(observed_sources - expected_sources)}."
            )

        representative_entries = list(representative_by_source.values())
        coverage_block_count = (len(representative_entries) + total_workers - 1) // total_workers
        coverage_span = min(coverage_block_count * total_workers, len(epoch_urls))
        lane_count = min(total_workers, coverage_span)
        lane_representatives: list[list[tuple[int, TarSample]]] = [[] for _ in range(lane_count)]
        lane_heap: list[tuple[int, int, int, int]] = []
        for lane_index in range(lane_count):
            lane_capacity = (coverage_span + total_workers - 1 - lane_index) // total_workers
            heapq.heappush(lane_heap, (0, 0, lane_index, lane_capacity))

        assignment_rng = random.Random(self.shuffle_seed_offset + epoch + 5_000_029)
        assignment_rng.shuffle(representative_entries)
        representative_entries.sort(key=lambda entry: self._effective_tar_sample_count(entry[1]), reverse=True)
        for representative in representative_entries:
            lane_load, lane_size, lane_index, lane_capacity = heapq.heappop(lane_heap)
            lane_representatives[lane_index].append(representative)
            next_lane_size = lane_size + 1
            if next_lane_size < lane_capacity:
                next_lane_load = lane_load + self._effective_tar_sample_count(representative[1])
                heapq.heappush(lane_heap, (next_lane_load, next_lane_size, lane_index, lane_capacity))

        representative_indices = {url_index for url_index, _ in representative_entries}
        residual_urls = (url for url_index, url in enumerate(epoch_urls) if url_index not in representative_indices)
        output: list[TarSample] = []
        for global_index in range(coverage_span):
            worker_depth, lane_index = divmod(global_index, total_workers)
            lane_entries = lane_representatives[lane_index]
            if worker_depth < len(lane_entries):
                output.append(lane_entries[worker_depth][1])
            else:
                output.append(next(residual_urls))
        output.extend(residual_urls)
        return output

    def _expand_epoch_urls(
        self,
        epoch: int,
        total_workers: int = 1,
        world_size: int | None = None,
        num_workers: int | None = None,
    ) -> list[TarSample]:
        """Return the weighted, deterministically shuffled URL list for one epoch."""
        if self.urls_w_repetition is None:
            self.urls_w_repetition = self._build_weighted_url_repetition()

        epoch_urls = list(self.urls_w_repetition)
        if self.shuffle:
            rng = random.Random(self.shuffle_seed_offset + epoch)
            rng.shuffle(epoch_urls)
        if self.coherent_source_groups:
            epoch_urls = self._coherently_group_epoch_urls(
                epoch_urls,
                epoch=epoch,
                total_workers=total_workers,
            )
        elif self.coherent_source_groups_per_worker:
            if world_size is None or num_workers is None:
                raise ValueError("Per-worker coherent source grouping requires world_size and num_workers.")
            if self.coherent_source_random_block_interval is None:
                epoch_urls = self._coherently_group_epoch_urls_per_worker(
                    epoch_urls,
                    epoch=epoch,
                    world_size=world_size,
                    num_workers=num_workers,
                )
            else:
                epoch_urls = self._mix_coherent_and_random_epoch_urls_per_worker(
                    epoch_urls,
                    epoch=epoch,
                    world_size=world_size,
                    num_workers=num_workers,
                )
        if self.source_coverage_first:
            epoch_urls = self._promote_source_coverage_to_worker_prefix(
                epoch_urls,
                epoch=epoch,
                total_workers=total_workers,
            )
        return epoch_urls

    def _shard_epoch_urls(
        self,
        urls: list[TarSample],
        rank: int,
        world_size: int,
        worker_id: int,
        num_workers: int,
    ) -> list[TarSample]:
        """Return the worker-local shard list for one global epoch."""
        if self.split_by_node and self.split_by_worker:
            shard_index = rank * num_workers + worker_id
            shard_count = world_size * num_workers
        elif self.split_by_node:
            shard_index = rank
            shard_count = world_size
        elif self.split_by_worker:
            shard_index = worker_id
            shard_count = num_workers
        else:
            shard_index = 0
            shard_count = 1
        sharded_urls = urls[shard_index::shard_count]
        if len(sharded_urls) == 0:
            raise ValueError(
                "NoReplaceShardlistBasic assigned no URLs to "
                f"rank={rank}, worker={worker_id}; urls={len(urls)}, shard_count={shard_count}."
            )
        if self.verbose:
            log.info(
                f"NoReplaceShardlistBasic rank={rank}, worker={worker_id}, "
                f"epoch_urls={len(urls)}, sharded_urls={len(sharded_urls)}",
                rank0_only=False,
            )
        return sharded_urls

    def _prepare_epoch_for_worker(
        self,
        rank: int,
        world_size: int,
        worker_id: int,
        num_workers: int,
    ) -> list[TarSample]:
        """Return the current worker-local URL list."""
        return self._shard_epoch_urls(
            self._expand_epoch_urls(
                self.epoch,
                total_workers=world_size * num_workers,
                world_size=world_size,
                num_workers=num_workers,
            ),
            rank=rank,
            world_size=world_size,
            worker_id=worker_id,
            num_workers=num_workers,
        )

    def __iter__(self) -> Iterator[dict[str, Any]]:  # type: ignore[override]
        rank, world_size, physical_worker_id, num_workers = pytorch_worker_info()
        worker_id = _logical_resume_worker_id(
            state_namespace=self.state_namespace,
            physical_worker_id=physical_worker_id,
            num_workers=num_workers,
        )
        self._load_resume_state(rank, world_size, worker_id, num_workers)
        sharded_urls = self._prepare_epoch_for_worker(rank, world_size, worker_id, num_workers)
        topology_fingerprint = self._topology_fingerprint(world_size=world_size, num_workers=num_workers)
        resume_anchor_epoch = self._resume_anchor_epoch
        epoch_anchor_index = self._resume_anchor_index
        resume_anchor_sample_offset = self._resume_anchor_sample_offset
        epoch_resume_offset = self._resume_sample_offset
        if epoch_anchor_index > len(sharded_urls):
            raise RuntimeError(
                f"No-replace resume anchor {epoch_anchor_index} exceeds the worker TAR count {len(sharded_urls)}."
            )
        sharded_urls = sharded_urls[epoch_anchor_index:]
        epoch_url_index_offset = epoch_anchor_index
        self.index = 0

        epochs_emitted = 0
        while epochs_emitted < self.max_epochs:
            if self.index >= len(sharded_urls):
                self.epoch += 1
                epochs_emitted += 1
                if not self.is_infinite_loader or epochs_emitted >= self.max_epochs:
                    return
                self.index = 0
                sharded_urls = self._prepare_epoch_for_worker(rank, world_size, worker_id, num_workers)
                epoch_url_index_offset = 0

            url = sharded_urls[self.index]
            next_index = self.index + 1
            yielded_url = url.__class__(
                path=url.path,
                root=url.root,
                keys=list(url.keys),
                meta=url.meta,
                dset_id=url.dset_id,
                num_samples=url.num_samples,
                sample_keys_full_list=url.sample_keys_full_list,
                sample_meta=NoReplaceSampleInfo(
                    dataset_name=self._source_name(url),
                    sample_stream_name=self.state_namespace,
                    sample_rank=rank,
                    sample_worker_id=worker_id,
                    sample_epoch=self.epoch,
                    sample_index=epoch_url_index_offset + next_index,
                    sample_resume_anchor_epoch=resume_anchor_epoch,
                    sample_resume_anchor_index=epoch_anchor_index,
                    sample_resume_anchor_sample_offset=resume_anchor_sample_offset,
                    sample_resume_offset=epoch_resume_offset,
                    sample_resume_legacy_stream_offset=self._resume_legacy_stream_offset,
                    sample_topology_fingerprint=topology_fingerprint,
                ),
            )
            sample = {"url": yielded_url}
            if self._pending_skip_samples > 0:
                sample["skip_samples"] = self._pending_skip_samples
                self._pending_skip_samples = 0
            yield sample
            self.index = next_index

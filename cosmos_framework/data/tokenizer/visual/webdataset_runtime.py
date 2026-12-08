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

"""Tokenizer-local WebDataset runtime wrappers."""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from numbers import Integral
from typing import Any, Callable, Iterator

import attrs
import omegaconf
import webdataset as wds
import yaml
from webdataset import cache, filters, shardlists
from webdataset.compat import FluidInterface
from webdataset.handlers import reraise_exception
from webdataset.pipeline import DataPipeline
from webdataset.pytorch import IterableDataset
from webdataset.tariterators import group_by_keys
from webdataset.utils import pytorch_worker_info

from cosmos_framework.configs.core import instantiate
from cosmos_framework.data.tokenizer.visual.distributors import (
    NO_REPLACE_RECOVERY_SKIP_ENV,
    NO_REPLACE_STATE_NAMESPACE_ATTR,
    NoReplaceSampleInfo,
)
from cosmos_framework.data.tokenizer.visual.iterators import tar_file_expander, url_opener
from cosmos_framework.data.tokenizer.visual.wdinfo_integrity import (
    WDINFO_CONTENT_SHA256_BY_PATH_OPT,
    WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT,
    canonical_wdinfo_sha256,
)
from cosmos_framework.data.webdataset.iteration import (
    remove_extensions_from_keys,
    skip_keys,
    update_url,
)
from cosmos_framework.data.webdataset.schema import (
    AugmentorConfig,
    DatasetConfig,
    DatasetInfo,
    TarSample,
    Wdinfo,
)
from cosmos_framework.runtime.io.backends import BaseStorageBackend
from cosmos_framework.runtime.io.object_store import ObjectStore
from cosmos_framework.runtime.logging import log


@dataclass(frozen=True)
class _ParsedWdinfoCacheEntry:
    """Process-local parsed wdinfo metadata shared by equivalent dataloaders."""

    tar_files: tuple[TarSample, ...]
    total_key_count: int
    chunk_size: int
    chunk_sizes: tuple[int, ...]


# TarSample instances in cache entries are shared across equivalent dataloaders;
# keep them immutable after parse and only mutate each dataloader's outer list.
_PARSED_WDINFO_CACHE: dict[tuple[Any, ...], _ParsedWdinfoCacheEntry] = {}
_PARSED_WDINFO_CACHE_LOCK = threading.Lock()


def clear_parsed_wdinfo_cache() -> None:
    """Clear process-local parsed wdinfo metadata cache."""
    with _PARSED_WDINFO_CACHE_LOCK:
        _PARSED_WDINFO_CACHE.clear()


def _validate_nonnegative_count(value: Any, *, field_name: str, wdinfo_path: str) -> int:
    """Validate and normalize one count loaded from wdinfo metadata."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(
            f"{field_name} must be a nonnegative integer in {wdinfo_path!r}, got {type(value).__name__}: {value!r}."
        )
    count = int(value)
    if count < 0:
        raise ValueError(f"{field_name} must be nonnegative in {wdinfo_path!r}, got {count}.")
    return count


def _validate_positive_integer(value: Any, *, field_name: str, wdinfo_path: str) -> int:
    """Validate one strictly positive integer loaded from wdinfo metadata."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(
            f"{field_name} must be a positive integer in {wdinfo_path!r}, got {type(value).__name__}: {value!r}."
        )
    integer_value = int(value)
    if integer_value <= 0:
        raise ValueError(f"{field_name} must be positive in {wdinfo_path!r}, got {integer_value}.")
    return integer_value


def _freeze_for_cache(value: Any) -> Any:
    """Convert nested config values into hashable cache-key components."""
    if isinstance(value, (omegaconf.DictConfig, omegaconf.ListConfig)):
        return _freeze_for_cache(omegaconf.OmegaConf.to_container(value, resolve=True))
    if isinstance(value, dict):
        return tuple(sorted((key, _freeze_for_cache(item)) for key, item in value.items()))
    if isinstance(value, list | tuple):
        return tuple(_freeze_for_cache(item) for item in value)
    return value


def _object_store_config_cache_key(object_store_config: Any) -> tuple[bool, str, str]:
    """Return the object-store fields that affect wdinfo loading."""
    return (
        bool(object_store_config.enabled),
        str(object_store_config.credentials),
        str(object_store_config.bucket),
    )


def _parsed_wdinfo_cache_key(
    dataset_info: list[DatasetInfo],
    data_keys: list[str],
    *,
    supports_exact_per_tar_counts: bool = False,
) -> tuple[Any, ...]:
    """Return a stable key for parsed wdinfo metadata."""
    dataset_info_key = tuple(
        (
            _object_store_config_cache_key(dset_info.object_store_config),
            tuple(dset_info.wdinfo),
            _freeze_for_cache(dset_info.opts),
            tuple(dset_info.per_dataset_keys or ()),
            dset_info.source,
        )
        for dset_info in dataset_info
    )
    return (tuple(data_keys), supports_exact_per_tar_counts, dataset_info_key)


def _validate_flattened_scalar_resume_layout(
    tar_files: list[TarSample] | tuple[TarSample, ...],
    chunk_sizes: tuple[int, ...],
    *,
    supports_exact_per_tar_counts: bool,
) -> None:
    """Reject flattened TAR counts that one scalar resume divisor cannot represent."""
    if supports_exact_per_tar_counts or not tar_files or len(chunk_sizes) != 1:
        return
    if any(
        bool((getattr(tar_sample.meta, "opts", None) or {}).get(WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT))
        for tar_sample in tar_files
    ):
        return
    chunk_size = chunk_sizes[0]
    final_index = len(tar_files) - 1
    for index, tar_sample in enumerate(tar_files):
        count = int(tar_sample.num_samples or 0)
        compatible = 0 < count <= chunk_size if index == final_index else count == chunk_size
        if not compatible:
            raise ValueError(
                "Flattened per-TAR counts are incompatible with one scalar resume chunk size: "
                f"chunk_size={chunk_size}, incompatible_index={index}, count={count}, "
                f"num_tars={len(tar_files)}."
            )


def wrap_augmentor_func_as_generator(
    func: Callable[..., Any],
    data: Iterable[Any],
    *,
    strict: bool = False,
) -> Iterator[Any]:
    """Wrap non-generator augmentors and optionally reject silent sample drops."""
    for data_dict in data:
        data_dict_out = func(data_dict)
        if data_dict_out is None:
            if strict:
                url = data_dict.get("__url__") if isinstance(data_dict, dict) else None
                key = data_dict.get("__key__") if isinstance(data_dict, dict) else None
                raise RuntimeError(
                    f"Strict augmentation stage {type(func).__name__} rejected sample url={url!r}, key={key!r}."
                )
            continue
        yield data_dict_out


def tarfile_samples(
    src: Iterable[Any],
    handler: Callable[..., bool] = reraise_exception,
    load_from_object_store: bool = False,
    easy_io_backend: dict[str, BaseStorageBackend] | None = None,
    s3_bucket_name: dict[str, str] | None = None,
    streaming_download: bool = True,
) -> Iterator[dict[str, Any]]:
    """Open tar streams and preserve intra-chunk resume skips."""
    streams = url_opener(
        src,
        handler=handler,
        object_store=load_from_object_store,
        easy_io_backend=easy_io_backend,
        s3_bucket_name=s3_bucket_name,
        streaming_download=streaming_download,
    )

    def sample_iterator() -> Iterator[dict[str, Any]]:
        for source in streams:
            skip_samples = int(source.get("skip_samples", 0))
            files = tar_file_expander(
                [source],
                handler=handler,
                easy_io_backend=easy_io_backend,
                s3_bucket_name=s3_bucket_name,
            )
            samples = group_by_keys(files, handler=handler)

            skipped = 0
            while skipped < skip_samples:
                try:
                    next(samples)
                except StopIteration:
                    break
                skipped += 1

            yield from samples

    return sample_iterator()


tarfile_to_samples = filters.pipelinefilter(tarfile_samples)


def annotate_no_replace_sample_state(data: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Skip a restored post-shuffle cursor and attach the next exact sample offset."""
    active_anchor_epoch: int | None = None
    active_anchor_index = 0
    active_resume_offset = 0
    active_fingerprint = ""
    sample_offset = 0

    for sample in data:
        url = sample.get("__url__")
        sample_meta = getattr(url, "sample_meta", None)
        if not isinstance(url, TarSample) or not isinstance(sample_meta, NoReplaceSampleInfo):
            yield sample
            continue

        if active_anchor_epoch is None:
            active_anchor_epoch = sample_meta.sample_resume_anchor_epoch
            active_anchor_index = sample_meta.sample_resume_anchor_index
            active_resume_offset = sample_meta.sample_resume_offset
            active_fingerprint = sample_meta.sample_topology_fingerprint
        elif (
            sample_meta.sample_resume_anchor_epoch != active_anchor_epoch
            or sample_meta.sample_resume_anchor_index != active_anchor_index
            or sample_meta.sample_resume_offset != active_resume_offset
            or sample_meta.sample_topology_fingerprint != active_fingerprint
        ):
            raise RuntimeError("No-replace resume metadata changed within one worker stream.")

        sample_offset += 1
        if sample_offset <= active_resume_offset:
            continue

        exact_sample_meta = attrs.evolve(sample_meta, sample_index=sample_offset)
        sample["__url__"] = attrs.evolve(url, sample_meta=exact_sample_meta)
        yield sample

    if active_anchor_epoch is not None and sample_offset < active_resume_offset:
        raise RuntimeError(
            f"No-replace stream ended after {sample_offset} samples before restored offset {active_resume_offset}."
        )


def _bounded_shuffle_seed(
    *,
    seed: int,
    topology_fingerprint: str,
    anchor_epoch: int,
    anchor_index: int,
    anchor_sample_offset: int,
) -> int:
    """Return a stable seed for one bounded no-replace shuffle window."""
    payload = f"{seed}:{topology_fingerprint}:{anchor_epoch}:{anchor_index}:{anchor_sample_offset}:bounded_block_v1"
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], byteorder="big")


def dephased_resumable_shuffle_buffer_size(
    *,
    buffer_size: int,
    logical_worker_id: int,
    num_workers: int,
) -> int:
    """Return a deterministic nearby window size unique to one logical worker."""
    if buffer_size < 1:
        raise ValueError(f"buffer_size must be positive, got {buffer_size}.")
    if num_workers < 1:
        raise ValueError(f"num_workers must be positive, got {num_workers}.")
    if logical_worker_id < 0 or logical_worker_id >= num_workers:
        raise ValueError(f"logical_worker_id must be in [0, {num_workers}), got {logical_worker_id}.")
    if num_workers == 1:
        return buffer_size

    midpoint = num_workers // 2
    worker_offset = logical_worker_id - midpoint
    if num_workers % 2 == 0 and logical_worker_id >= midpoint:
        worker_offset += 1
    effective_buffer_size = buffer_size + worker_offset
    if effective_buffer_size < 1:
        raise ValueError(
            "Worker-dephased bounded shuffle requires a base buffer large enough for every worker: "
            f"buffer_size={buffer_size}, num_workers={num_workers}, "
            f"logical_worker_id={logical_worker_id}, effective_buffer_size={effective_buffer_size}."
        )
    return effective_buffer_size


def _dephased_resumable_shuffle_initial_buffer_size(
    *,
    buffer_size: int,
    seed: int,
    topology_fingerprint: str,
    sample_rank: int,
    logical_worker_id: int,
) -> int:
    """Choose a stable, rank-balanced first window that phases later refills."""
    payload = f"{seed}:{topology_fingerprint}:{logical_worker_id}:bounded_block_rank_worker_dephased_v4"
    phase_offset = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], byteorder="big")
    # Consecutive distributed ranks cycle through every phase exactly once before
    # repeating. Hashing only the common offset avoids rank-hash collisions while
    # keeping different streams and logical workers from sharing one phase map.
    return (phase_offset + sample_rank) % buffer_size + 1


def _no_replace_recovery_skip_outputs(sample_meta: NoReplaceSampleInfo) -> int:
    """Return the bounded crash-recovery skip assigned to one logical worker."""
    payload_raw = os.environ.get(NO_REPLACE_RECOVERY_SKIP_ENV)
    if not payload_raw:
        return 0
    try:
        payload = json.loads(payload_raw)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Invalid {NO_REPLACE_RECOVERY_SKIP_ENV} payload.") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"Invalid {NO_REPLACE_RECOVERY_SKIP_ENV} payload: expected a dictionary.")
    stream_payload = payload.get(sample_meta.sample_stream_name)
    if stream_payload is None:
        return 0
    if not isinstance(stream_payload, dict):
        raise RuntimeError(
            f"Invalid recovery skip state for stream {sample_meta.sample_stream_name!r}: expected a dictionary."
        )
    worker_id = str(sample_meta.sample_worker_id)
    recovery_skip_outputs = stream_payload.get(worker_id, 0)
    if isinstance(recovery_skip_outputs, bool) or not isinstance(recovery_skip_outputs, int):
        raise RuntimeError(
            f"Invalid recovery skip for stream {sample_meta.sample_stream_name!r}, worker {worker_id}: "
            f"expected a non-negative integer, got {recovery_skip_outputs!r}."
        )
    if recovery_skip_outputs < 0:
        raise RuntimeError(
            f"Invalid recovery skip for stream {sample_meta.sample_stream_name!r}, worker {worker_id}: "
            f"expected a non-negative integer, got {recovery_skip_outputs}."
        )
    return recovery_skip_outputs


def resumable_no_replace_sample_shuffle(
    data: Iterable[dict[str, Any]],
    *,
    buffer_size: int,
    seed: int,
    dephase_workers: bool = False,
) -> Iterator[dict[str, Any]]:
    """Shuffle deterministic bounded windows for exact resume."""
    if buffer_size < 1:
        raise ValueError(f"buffer_size must be positive, got {buffer_size}.")

    data_iterator = iter(data)
    current_tar_identity: tuple[int, int, str, str] | None = None
    current_tar_sample_offset = -1
    resume_anchor: tuple[int, int, int] | None = None
    resume_output_offset = 0
    recovery_skip_outputs: int | None = None
    legacy_stream_offset = False
    reading_first_block = True
    effective_buffer_size: int | None = None

    def emit_block(
        samples: list[tuple[dict[str, Any], int, int, int]],
        *,
        skip_outputs: int,
    ) -> Iterator[dict[str, Any]]:
        if len(samples) == 0:
            return
        anchor_epoch = samples[0][1]
        anchor_index = samples[0][2]
        anchor_sample_offset = samples[0][3]
        first_url = samples[0][0]["__url__"]
        first_meta = first_url.sample_meta
        assert isinstance(first_meta, NoReplaceSampleInfo)
        ordered_samples = list(samples)
        random.Random(
            _bounded_shuffle_seed(
                seed=seed,
                topology_fingerprint=first_meta.sample_topology_fingerprint,
                anchor_epoch=anchor_epoch,
                anchor_index=anchor_index,
                anchor_sample_offset=anchor_sample_offset,
            )
        ).shuffle(ordered_samples)
        if skip_outputs > len(ordered_samples):
            raise RuntimeError(
                f"No-replace resume offset {skip_outputs} exceeds shuffle window size {len(ordered_samples)}."
            )

        for output_offset, (sample, _epoch, _index, _sample_offset) in enumerate(ordered_samples, start=1):
            if output_offset <= skip_outputs:
                continue
            url = sample["__url__"]
            sample_meta = url.sample_meta
            assert isinstance(sample_meta, NoReplaceSampleInfo)
            exact_sample_meta = attrs.evolve(
                sample_meta,
                sample_index=output_offset,
                sample_resume_anchor_epoch=anchor_epoch,
                sample_resume_anchor_index=anchor_index,
                sample_resume_anchor_sample_offset=anchor_sample_offset,
                sample_resume_offset=0,
            )
            sample["__url__"] = attrs.evolve(url, sample_meta=exact_sample_meta)
            yield sample

    def read_block() -> list[tuple[dict[str, Any], int, int, int]]:
        """Read one raw window; only this function advances the upstream iterator."""
        nonlocal current_tar_identity
        nonlocal current_tar_sample_offset
        nonlocal reading_first_block
        nonlocal resume_anchor
        nonlocal resume_output_offset
        nonlocal recovery_skip_outputs
        nonlocal legacy_stream_offset
        nonlocal effective_buffer_size

        block: list[tuple[dict[str, Any], int, int, int]] = []
        block_buffer_size: int | None = None
        while block_buffer_size is None or len(block) < block_buffer_size:
            try:
                sample = next(data_iterator)
            except StopIteration:
                break

            url = sample.get("__url__")
            sample_meta = getattr(url, "sample_meta", None)
            if not isinstance(url, TarSample) or not isinstance(sample_meta, NoReplaceSampleInfo):
                raise TypeError("Bounded no-replace shuffle requires NoReplaceSampleInfo URL metadata.")

            raw_tar_index = int(sample_meta.sample_index) - 1
            tar_identity = (int(sample_meta.sample_epoch), raw_tar_index, str(url.root), str(url.path))
            if tar_identity != current_tar_identity:
                current_tar_identity = tar_identity
                current_tar_sample_offset = 0
            else:
                current_tar_sample_offset += 1

            if resume_anchor is None:
                resume_anchor = (
                    int(sample_meta.sample_resume_anchor_epoch),
                    int(sample_meta.sample_resume_anchor_index),
                    int(sample_meta.sample_resume_anchor_sample_offset),
                )
                resume_output_offset = int(sample_meta.sample_resume_offset)
                recovery_skip_outputs = _no_replace_recovery_skip_outputs(sample_meta)
                if recovery_skip_outputs > 0:
                    log.warning(
                        "Applying bounded no-replace crash quarantine: "
                        f"stream={sample_meta.sample_stream_name} worker={sample_meta.sample_worker_id} "
                        f"outputs={recovery_skip_outputs}"
                    )
                legacy_stream_offset = bool(sample_meta.sample_resume_legacy_stream_offset)
                if (tar_identity[0], raw_tar_index) != resume_anchor[:2]:
                    raise RuntimeError(
                        "No-replace distributor did not start at the saved bounded-shuffle TAR anchor: "
                        f"expected={resume_anchor[:2]}, actual={(tar_identity[0], raw_tar_index)}."
                    )

            if effective_buffer_size is None:
                if dephase_workers:
                    _rank, _world_size, _physical_worker_id, num_workers = pytorch_worker_info()
                    effective_buffer_size = dephased_resumable_shuffle_buffer_size(
                        buffer_size=buffer_size,
                        logical_worker_id=int(sample_meta.sample_worker_id),
                        num_workers=num_workers,
                    )
                else:
                    effective_buffer_size = buffer_size
            if block_buffer_size is None:
                block_buffer_size = effective_buffer_size
                if dephase_workers and reading_first_block and resume_anchor == (0, 0, 0):
                    block_buffer_size = _dephased_resumable_shuffle_initial_buffer_size(
                        buffer_size=effective_buffer_size,
                        seed=seed,
                        topology_fingerprint=sample_meta.sample_topology_fingerprint,
                        sample_rank=int(sample_meta.sample_rank),
                        logical_worker_id=int(sample_meta.sample_worker_id),
                    )

            if reading_first_block and resume_anchor is not None:
                anchor_epoch, anchor_index, anchor_sample_offset = resume_anchor
                if (tar_identity[0], raw_tar_index) == (anchor_epoch, anchor_index):
                    if current_tar_sample_offset < anchor_sample_offset:
                        continue
                elif len(block) == 0:
                    raise RuntimeError(
                        f"No-replace TAR anchor ended before sample offset {anchor_sample_offset} was reached."
                    )

            block.append((sample, tar_identity[0], raw_tar_index, current_tar_sample_offset))

        reading_first_block = False
        return block

    remaining_resume_outputs = 0
    first_output_block = True
    try:
        while True:
            block = read_block()
            if len(block) == 0:
                if remaining_resume_outputs > 0:
                    raise RuntimeError(
                        "No-replace stream ended before its resume and crash-quarantine offsets were exhausted: "
                        f"remaining={remaining_resume_outputs}."
                    )
                break
            if first_output_block:
                remaining_resume_outputs = resume_output_offset
                if remaining_resume_outputs > len(block) and not legacy_stream_offset:
                    raise RuntimeError(
                        f"No-replace resume offset {remaining_resume_outputs} exceeds shuffle window size {len(block)}."
                    )
                remaining_resume_outputs += recovery_skip_outputs or 0
                first_output_block = False
            if remaining_resume_outputs > len(block):
                remaining_resume_outputs -= len(block)
                continue
            yield from emit_block(block, skip_outputs=remaining_resume_outputs)
            remaining_resume_outputs = 0
    finally:
        closed_sources: set[int] = set()
        for source in (data_iterator, data):
            source_id = id(source)
            if source_id in closed_sources:
                continue
            closed_sources.add(source_id)
            close_source = getattr(source, "close", None)
            if callable(close_source):
                try:
                    close_source()
                except Exception as error:
                    # Preserve any primary iteration error when best-effort source
                    # cleanup itself fails.
                    log.warning(f"Unable to close no-replace shuffle source: {error}")


class WebDataset(DataPipeline, FluidInterface):
    """Tokenizer-local WebDataset wrapper with resume-aware tar expansion."""

    def __init__(
        self,
        urls: list[TarSample],
        handler: Callable[..., bool] = reraise_exception,
        resampled: bool = False,
        shardshuffle: bool | None = None,
        cache_size: int = -1,
        cache_dir: str | None = None,
        detshuffle: bool = False,
        nodesplitter: Callable[..., Any] = shardlists.single_node_only,
        verbose: bool = False,
        load_from_object_store: bool = False,
        easy_io_backend: dict[str, BaseStorageBackend] | None = None,
        s3_bucket_name: dict[str, str] | None = None,
        streaming_download: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(urls, IterableDataset):
            assert not resampled
            self.append(urls)
        elif isinstance(urls, str) and (urls.endswith(".yaml") or urls.endswith(".yml")):
            with open(urls, encoding="utf-8") as stream:
                spec = yaml.safe_load(stream)
            assert "datasets" in spec
            self.append(shardlists.MultiShardSample(spec))
        elif isinstance(urls, dict):
            assert "datasets" in urls
            self.append(shardlists.MultiShardSample(urls))
        elif resampled:
            self.append(shardlists.ResampledShards(urls))
        else:
            self.append(shardlists.SimpleShardList(urls))
            self.append(nodesplitter)
            self.append(shardlists.split_by_worker)
            if shardshuffle is True:
                shardshuffle = 100  # type: ignore[assignment]
            if shardshuffle is not None:
                if detshuffle:
                    self.append(filters.detshuffle(shardshuffle))
                else:
                    self.append(filters.shuffle(shardshuffle))
        if cache_dir is None or cache_size == 0:
            self.append(
                tarfile_to_samples(
                    handler=handler,
                    load_from_object_store=load_from_object_store,
                    easy_io_backend=easy_io_backend,
                    s3_bucket_name=s3_bucket_name,
                    streaming_download=streaming_download,
                )
            )
        else:
            assert cache_size == -1 or cache_size > 0
            self.append(
                cache.cached_tarfile_to_samples(
                    handler=handler,
                    verbose=verbose,
                    cache_size=cache_size,
                    cache_dir=cache_dir,
                )
            )


class Dataset:
    """Tokenizer-local dataset wrapper with decoder error handling."""

    def __init__(
        self,
        config: DatasetConfig,
        handler: Callable[..., bool] = reraise_exception,
        decoder_handler: Callable[[Exception], bool] = reraise_exception,
    ) -> None:
        super().__init__()
        self.config = config
        dataset_info = config.dataset_info
        self.streaming_download = config.streaming_download
        self.easy_io_backend: dict[str, BaseStorageBackend] = {}
        self.bucket: dict[str, str] = {}
        self.use_object_store = False
        self.data_keys = config.keys
        self.wdinfo = Wdinfo([], 0, 0)
        self.chunk_sizes: tuple[int, ...] = ()
        self.parse_dataset_info(dataset_info=dataset_info, use_multithread=True)
        self.handler = handler
        self.decoder_handler = decoder_handler

    def _populate_object_store_runtime(self, dataset_info: list[DatasetInfo]) -> None:
        """Populate dataset-local object-store backends and buckets."""
        self.easy_io_backend = {}
        self.bucket = {}
        self.use_object_store = any(dset_info.object_store_config.enabled for dset_info in dataset_info)
        object_store_readers: dict[tuple[bool, str, str], ObjectStore] = {}
        for dset_num, dset_info in enumerate(dataset_info):
            if not dset_info.object_store_config.enabled or len(dset_info.wdinfo) == 0:
                continue
            cache_key = _object_store_config_cache_key(dset_info.object_store_config)
            object_store_reader = object_store_readers.get(cache_key)
            if object_store_reader is None:
                object_store_reader = ObjectStore(config_object_storage=dset_info.object_store_config)
                object_store_readers[cache_key] = object_store_reader
            dset_id = f"dset: {dset_num}"
            self.easy_io_backend[dset_id] = object_store_reader.easy_io_backend
            self.bucket[dset_id] = dset_info.object_store_config.bucket

    def parse_dataset_info(self, dataset_info: list[DatasetInfo], use_multithread: bool = True) -> None:
        """Parse wdinfo metadata into TAR samples."""
        log.info(f"Start parsing dataset info with {len(dataset_info)} entries, use multithread = {use_multithread}")
        tic = time.time()
        supports_exact_per_tar_counts = bool(
            getattr(self.config.distributor, "supports_exact_per_tar_counts", False)
            or (
                getattr(
                    self.config.distributor,
                    "supports_exact_per_tar_counts_with_resumable_shuffle",
                    False,
                )
                and bool(getattr(self.config, "no_replace_resumable_shuffle", False))
            )
        )
        cache_key = _parsed_wdinfo_cache_key(
            dataset_info,
            self.data_keys,
            supports_exact_per_tar_counts=supports_exact_per_tar_counts,
        )
        with _PARSED_WDINFO_CACHE_LOCK:
            cached_entry = _PARSED_WDINFO_CACHE.get(cache_key)
        if cached_entry is not None:
            if len(cached_entry.chunk_sizes) > 1 and not bool(
                getattr(self.config.distributor, "supports_mixed_chunk_sizes", False)
            ):
                raise ValueError(
                    "All wdinfo sources in one Dataset must use the same chunk_size because resume offsets use one "
                    f"global chunk size; got cached chunk sizes {cached_entry.chunk_sizes}."
                )
            _validate_flattened_scalar_resume_layout(
                cached_entry.tar_files,
                cached_entry.chunk_sizes,
                supports_exact_per_tar_counts=supports_exact_per_tar_counts,
            )
            self.wdinfo = Wdinfo(
                list(cached_entry.tar_files),
                cached_entry.total_key_count,
                cached_entry.chunk_size,
            )
            self.chunk_sizes = cached_entry.chunk_sizes
            self._populate_object_store_runtime(dataset_info)
            toc = time.time()
            log.info(
                "Reused parsed dataset info cache with "
                f"{len(dataset_info)} wdinfos (num_keys = {self.wdinfo.total_key_count}, "
                f"num_tars = {len(self.wdinfo.tar_files)}), took {(toc - tic):.2f} seconds"
            )
            return

        self.use_object_store = any(dset_info.object_store_config.enabled for dset_info in dataset_info)

        def process_single_dataset(dset_num: int, dset_info: DatasetInfo) -> dict[str, Any]:
            use_object_store = dset_info.object_store_config.enabled
            dset_id = f"dset: {dset_num}"
            if use_object_store:
                object_store_reader = ObjectStore(config_object_storage=dset_info.object_store_config)
                bucket_dset = dset_info.object_store_config.bucket
                easy_io_backend_dset = object_store_reader.easy_io_backend
            else:
                object_store_reader = None
                easy_io_backend_dset = None
                bucket_dset = None

            tar_samples: list[TarSample] = []
            total_key_count = 0
            chunk_sizes: list[int] = []
            legacy_average_count_stats: list[tuple[str, int, int]] = []
            expected_hashes_raw = (dset_info.opts or {}).get(WDINFO_CONTENT_SHA256_BY_PATH_OPT)
            expected_hashes: dict[str, str] | None = None
            if expected_hashes_raw is not None:
                if not isinstance(expected_hashes_raw, Mapping):
                    raise TypeError(
                        f"{WDINFO_CONTENT_SHA256_BY_PATH_OPT} must be a path-to-SHA256 mapping for {dset_id}."
                    )
                expected_hashes = {str(path): str(digest) for path, digest in expected_hashes_raw.items()}
                if set(expected_hashes) != set(dset_info.wdinfo):
                    raise RuntimeError(
                        f"Frozen wdinfo hash coverage mismatch for {dset_id}: "
                        f"paths={sorted(dset_info.wdinfo)}, hashes={sorted(expected_hashes)}."
                    )
            legacy_average_count_hashes_raw = (dset_info.opts or {}).get(
                WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT
            )
            legacy_average_count_hashes: dict[str, str] = {}
            if legacy_average_count_hashes_raw is not None:
                if not isinstance(legacy_average_count_hashes_raw, Mapping):
                    raise TypeError(
                        f"{WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT} must be a path-to-SHA256 mapping "
                        f"for {dset_id}."
                    )
                legacy_average_count_hashes = {
                    str(path): str(digest) for path, digest in legacy_average_count_hashes_raw.items()
                }
                if not set(legacy_average_count_hashes).issubset(dset_info.wdinfo):
                    raise RuntimeError(
                        f"Legacy-average wdinfo paths must be a subset of {dset_id}: "
                        f"paths={sorted(dset_info.wdinfo)}, legacy={sorted(legacy_average_count_hashes)}."
                    )
                if expected_hashes is None or any(
                    expected_hashes.get(path) != digest for path, digest in legacy_average_count_hashes.items()
                ):
                    raise RuntimeError(
                        "Legacy-average TAR counts require the same frozen content digest in "
                        f"{WDINFO_CONTENT_SHA256_BY_PATH_OPT} for {dset_id}."
                    )
            for wdinfo_path in dset_info.wdinfo:
                if use_object_store:
                    if not object_store_reader.object_exists(wdinfo_path):
                        raise FileNotFoundError(f"{wdinfo_path} not found")
                    cur_dset_info = object_store_reader.load_object(key=wdinfo_path, type="json")  # type: ignore[union-attr]
                else:
                    with open(wdinfo_path, "r", encoding="utf-8") as fp:
                        cur_dset_info = json.load(fp)

                if expected_hashes is not None:
                    actual_hash = canonical_wdinfo_sha256(cur_dset_info)
                    expected_hash = expected_hashes[wdinfo_path]
                    if actual_hash != expected_hash:
                        raise RuntimeError(
                            "Frozen wdinfo content hash mismatch for "
                            f"{wdinfo_path!r}: expected={expected_hash}, actual={actual_hash}."
                        )

                data_root = cur_dset_info["root"]
                if data_root.startswith("s3://"):
                    parts = data_root[5:].split("/", 1)
                    data_root = parts[1] if len(parts) > 1 else ""
                total_count = _validate_nonnegative_count(
                    cur_dset_info["total_key_count"],
                    field_name="total_key_count",
                    wdinfo_path=wdinfo_path,
                )
                tar_files_list = cur_dset_info["data_list"]
                if not isinstance(tar_files_list, list):
                    raise TypeError(
                        f"data_list must be a list in {wdinfo_path!r}, got {type(tar_files_list).__name__}."
                    )
                explicit_chunk_size = (
                    _validate_positive_integer(
                        cur_dset_info["chunk_size"],
                        field_name="chunk_size",
                        wdinfo_path=wdinfo_path,
                    )
                    if "chunk_size" in cur_dset_info
                    else None
                )
                # Use per-tar sample counts when available so tokenizer-local
                # distributors can reason about source sample mass correctly.
                if "data_list_key_count" in cur_dset_info:
                    per_tar_key_counts_raw = cur_dset_info["data_list_key_count"]
                    legacy_average_tar_counts = False
                elif len(tar_files_list) == 0:
                    per_tar_key_counts_raw = []
                    legacy_average_tar_counts = False
                else:
                    if total_count == 0:
                        raise ValueError(
                            f"total_key_count must be positive when data_list is non-empty in {wdinfo_path!r}; "
                            f"got 0 for {len(tar_files_list)} TAR(s)."
                        )
                    inferred_chunk_size = explicit_chunk_size or (
                        (total_count + len(tar_files_list) - 1) // len(tar_files_list)
                    )
                    final_tar_count = total_count - inferred_chunk_size * (len(tar_files_list) - 1)
                    if final_tar_count <= 0 or final_tar_count > inferred_chunk_size:
                        if wdinfo_path not in legacy_average_count_hashes:
                            raise ValueError(
                                f"Cannot derive resume-compatible per-TAR counts in {wdinfo_path!r} from "
                                f"total_key_count={total_count}, {len(tar_files_list)} TARs, and "
                                f"chunk_size={explicit_chunk_size!r}; provide data_list_key_count and chunk_size explicitly."
                            )
                        # Preserve the prior loader's floor-average estimate for
                        # frozen aggregate-only manifests. Weighted distributors
                        # consumed this estimate, so substituting nominal shard
                        # capacity would change the fresh-run source stream.
                        historical_average_count = total_count // len(tar_files_list)
                        per_tar_key_counts_raw = [historical_average_count] * len(tar_files_list)
                        legacy_average_tar_counts = True
                    else:
                        per_tar_key_counts_raw = [inferred_chunk_size] * (len(tar_files_list) - 1) + [final_tar_count]
                        legacy_average_tar_counts = False
                if not isinstance(per_tar_key_counts_raw, list):
                    raise TypeError(
                        "data_list_key_count must be a list in "
                        f"{wdinfo_path!r}, got {type(per_tar_key_counts_raw).__name__}."
                    )
                if len(per_tar_key_counts_raw) != len(tar_files_list):
                    raise ValueError(
                        f"data_list and data_list_key_count length mismatch in {wdinfo_path!r}: "
                        f"{len(tar_files_list)} TAR paths versus {len(per_tar_key_counts_raw)} sample counts."
                    )
                per_tar_key_counts = [
                    _validate_nonnegative_count(
                        count,
                        field_name=f"data_list_key_count[{count_index}]",
                        wdinfo_path=wdinfo_path,
                    )
                    for count_index, count in enumerate(per_tar_key_counts_raw)
                ]
                per_tar_total = sum(per_tar_key_counts)
                if legacy_average_tar_counts:
                    legacy_average_count_stats.append((wdinfo_path, total_count, per_tar_total))
                elif per_tar_total != total_count:
                    raise ValueError(
                        f"data_list_key_count sum mismatch in {wdinfo_path!r}: "
                        f"per-TAR counts sum to {per_tar_total}, but total_key_count is {total_count}."
                    )
                if tar_files_list and total_count == 0:
                    raise ValueError(
                        f"total_key_count must be positive when data_list is non-empty in {wdinfo_path!r}; "
                        f"got 0 for {len(tar_files_list)} TAR(s)."
                    )
                local_tar_samples = [
                    TarSample(
                        path=tar_file,
                        root=data_root,
                        keys=dset_info.per_dataset_keys if dset_info.per_dataset_keys else self.data_keys,
                        meta=dset_info,
                        dset_id=dset_id,
                        num_samples=n_samples,
                        sample_keys_full_list=None,
                    )
                    for tar_file, n_samples in zip(tar_files_list, per_tar_key_counts)
                ]
                tar_samples.extend(local_tar_samples)
                total_key_count += total_count
                if len(tar_files_list) > 0:
                    if explicit_chunk_size is not None:
                        chunk_size = explicit_chunk_size
                        resume_compatible_counts = (
                            all(count == chunk_size for count in per_tar_key_counts[:-1])
                            and per_tar_key_counts[-1] <= chunk_size
                        )
                        if (
                            not supports_exact_per_tar_counts
                            and not legacy_average_tar_counts
                            and not resume_compatible_counts
                        ):
                            incompatible_index = next(
                                index
                                for index, count in enumerate(per_tar_key_counts)
                                if (index < len(per_tar_key_counts) - 1 and count != chunk_size)
                                or (index == len(per_tar_key_counts) - 1 and not 0 < count <= chunk_size)
                            )
                            raise ValueError(
                                f"Explicit chunk_size={chunk_size} in {wdinfo_path!r} is incompatible with "
                                "per-TAR counts for a scalar-offset distributor: "
                                f"incompatible_index={incompatible_index}, "
                                f"count={per_tar_key_counts[incompatible_index]}, num_tars={len(per_tar_key_counts)}."
                            )
                    else:
                        chunk_size = per_tar_key_counts[0]
                        resume_compatible_counts = (
                            all(count == chunk_size for count in per_tar_key_counts[:-1])
                            and per_tar_key_counts[-1] <= chunk_size
                        )
                        if chunk_size <= 0 or not resume_compatible_counts:
                            raise ValueError(
                                f"Cannot safely infer chunk_size in {wdinfo_path!r} from per-TAR counts "
                                f"{per_tar_key_counts}; provide an explicit positive chunk_size."
                            )
                    chunk_sizes.append(chunk_size)

            return {
                "dset_id": dset_id,
                "tar_samples": tar_samples,
                "total_key_count": total_key_count,
                "chunk_sizes": chunk_sizes,
                "legacy_average_count_stats": legacy_average_count_stats,
                "easy_io_backend": easy_io_backend_dset,
                "bucket": bucket_dset,
            }

        tasks: list[tuple[int, DatasetInfo]] = []
        for i, dset_info in enumerate(dataset_info):
            if len(dset_info.wdinfo) == 0:
                log.warning(f"No wdinfo found for dataset {i}, skipping...")
                continue
            log.info(f"Adding: {dset_info.wdinfo}")
            tasks.append((i, dset_info))

        dataset_results: list[dict[str, Any]] = []
        if use_multithread:
            num_workers = os.cpu_count()
            executor = ThreadPoolExecutor(max_workers=num_workers)
            futures = []
            try:
                for task in tasks:
                    futures.append(executor.submit(process_single_dataset, *task))
                results_by_future = {future: None for future in futures}
                for future in as_completed(futures):
                    results_by_future[future] = future.result()
                dataset_results = [result for result in results_by_future.values() if result is not None]
            except BaseException:
                for future in futures:
                    future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                executor.shutdown(wait=True)
        else:
            for task in tasks:
                dataset_results.append(process_single_dataset(*task))

        chunk_sizes_by_dataset = {result["dset_id"]: sorted(set(result["chunk_sizes"])) for result in dataset_results}
        unique_chunk_sizes = {
            chunk_size for chunk_sizes in chunk_sizes_by_dataset.values() for chunk_size in chunk_sizes
        }
        legacy_average_count_stats = [
            stat for result in dataset_results for stat in result["legacy_average_count_stats"]
        ]
        if legacy_average_count_stats:
            declared_total = sum(stat[1] for stat in legacy_average_count_stats)
            estimated_total = sum(stat[2] for stat in legacy_average_count_stats)
            log.warning(
                "Using hash-frozen historical floor-average TAR counts for "
                f"{len(legacy_average_count_stats)} aggregate-only wdinfo manifest(s): "
                f"declared_total={declared_total}, estimated_total={estimated_total}, "
                f"unrepresented_remainder={declared_total - estimated_total}. Exact data_list_key_count metadata "
                "will supersede this compatibility path."
            )
        self.chunk_sizes = tuple(sorted(unique_chunk_sizes))
        supports_mixed_chunk_sizes = bool(getattr(self.config.distributor, "supports_mixed_chunk_sizes", False))
        if len(self.chunk_sizes) > 1 and not supports_mixed_chunk_sizes:
            raise ValueError(
                "All wdinfo sources in one Dataset must use the same chunk_size because resume offsets use one "
                f"global chunk size; got {chunk_sizes_by_dataset}."
            )
        if len(self.chunk_sizes) == 1:
            self.wdinfo.chunk_size = self.chunk_sizes[0]
        elif self.chunk_sizes:
            # Heterogeneous no-replace streams use exact per-TAR counts. Keep
            # the legacy scalar unset so it cannot be mistaken for a global
            # resume divisor.
            self.wdinfo.chunk_size = 0

        for result in dataset_results:
            dset_id = result["dset_id"]
            self.wdinfo.tar_files.extend(result["tar_samples"])
            self.wdinfo.total_key_count += result["total_key_count"]
            if result["easy_io_backend"]:
                self.easy_io_backend[dset_id] = result["easy_io_backend"]
            if result["bucket"]:
                self.bucket[dset_id] = result["bucket"]
        _validate_flattened_scalar_resume_layout(
            self.wdinfo.tar_files,
            self.chunk_sizes,
            supports_exact_per_tar_counts=supports_exact_per_tar_counts,
        )
        toc = time.time()
        log.info(
            "Parsed dataset info with "
            f"{len(dataset_info)} wdinfos (num_keys = {self.wdinfo.total_key_count}, "
            f"num_tars = {len(self.wdinfo.tar_files)}) and multithread = {use_multithread}, "
            f"took {(toc - tic):.2f} seconds"
        )
        cache_entry = _ParsedWdinfoCacheEntry(
            tar_files=tuple(self.wdinfo.tar_files),
            total_key_count=self.wdinfo.total_key_count,
            chunk_size=self.wdinfo.chunk_size,
            chunk_sizes=self.chunk_sizes,
        )
        with _PARSED_WDINFO_CACHE_LOCK:
            _PARSED_WDINFO_CACHE.setdefault(cache_key, cache_entry)

    @staticmethod
    def augmentor_fn(
        data: Iterable[Any],
        augmentations: list[Callable[..., Any]],
        *,
        strict: bool = False,
    ) -> Iterator[Any]:
        """Apply augmentors sequentially, supporting generator augmentors."""
        for aug_fn in augmentations:
            if getattr(aug_fn, "is_generator", False):
                if strict:
                    raise RuntimeError(f"Strict augmentation does not support generator stage {type(aug_fn).__name__}.")
                data = aug_fn(data)
            else:
                data = wrap_augmentor_func_as_generator(aug_fn, data, strict=strict)
        yield from data

    def build_data_augmentor(
        self,
        augmentor_cfg: dict[str, AugmentorConfig],
        *,
        strict: bool = False,
    ) -> Callable[..., Any]:
        """Instantiate dataset augmentors from LazyCall config."""
        augmentations = []
        for aug in augmentor_cfg.keys():
            augmentations.append(instantiate(augmentor_cfg[aug]))
        return partial(Dataset.augmentor_fn, augmentations=augmentations, strict=strict)

    def build_dataset(self, **kwargs: Any) -> WebDataset:
        """Build a tokenizer-local WebDataset pipeline."""
        del kwargs
        tar_list = self.wdinfo.tar_files
        num_tars = len(tar_list)
        assert num_tars > 0, "Did not find any data."

        shuffle_buffer_size = getattr(self.config, "buffer_size", self.wdinfo.chunk_size)
        distributor_fn = self.config.distributor
        detshuffle = bool(getattr(self.config, "detshuffle", False))
        resumable_shuffle = bool(getattr(self.config, "no_replace_resumable_shuffle", False))
        dephase_resumable_shuffle_workers = bool(
            getattr(self.config, "no_replace_resumable_shuffle_dephase_workers", False)
        )
        if resumable_shuffle and not detshuffle:
            raise ValueError("no_replace_resumable_shuffle requires detshuffle=True.")
        if dephase_resumable_shuffle_workers and not resumable_shuffle:
            raise ValueError("no_replace_resumable_shuffle_dephase_workers requires no_replace_resumable_shuffle=True.")
        distributor_fn.set_urls(tar_list)
        if hasattr(distributor_fn, "set_chunk_sizes"):
            distributor_fn.set_chunk_sizes(self.chunk_sizes)
        else:
            distributor_fn.set_chunk_size(self.wdinfo.chunk_size)
        if hasattr(distributor_fn, "set_stream_topology"):
            distributor_fn.set_stream_topology(
                detshuffle=detshuffle,
                sample_shuffle_buffer_size=int(shuffle_buffer_size),
                resumable_shuffle=resumable_shuffle,
                dephase_resumable_shuffle_workers=dephase_resumable_shuffle_workers,
            )

        dataset = WebDataset(
            distributor_fn,
            load_from_object_store=self.use_object_store,
            easy_io_backend=self.easy_io_backend,
            s3_bucket_name=self.bucket,
            streaming_download=self.streaming_download,
            handler=self.handler,
        )
        state_namespace = getattr(distributor_fn, "state_namespace", None)
        if state_namespace is not None:
            setattr(dataset, NO_REPLACE_STATE_NAMESPACE_ATTR, state_namespace)

        if resumable_shuffle:
            dataset.append(
                partial(
                    resumable_no_replace_sample_shuffle,
                    buffer_size=max(1, int(shuffle_buffer_size)),
                    seed=int(getattr(distributor_fn, "shuffle_seed_offset", 0)),
                    dephase_workers=dephase_resumable_shuffle_workers,
                )
            )
        elif shuffle_buffer_size > 0:
            if detshuffle:
                dataset.append(filters.detshuffle(shuffle_buffer_size))
            else:
                dataset.append(wds.shuffle(shuffle_buffer_size))
        if not resumable_shuffle:
            dataset.append(annotate_no_replace_sample_state)

        decoder_list = getattr(self.config, "decoders", [])
        decoder_functions = []
        for decoder in decoder_list:
            assert isinstance(decoder, str) or callable(decoder), "Decoder should either be callable or a str"
            decoder_functions.append(decoder)
        dataset.append(wds.decode(*decoder_functions, handler=self.decoder_handler))

        if self.config.remove_extension_from_keys:
            dataset.append(remove_extensions_from_keys)

        dataset.append(skip_keys)
        augmentor_cfg = getattr(self.config, "augmentation", None)
        assert isinstance(augmentor_cfg, (dict, omegaconf.dictconfig.DictConfig)), (
            f"getting type: {type(augmentor_cfg)}"
        )
        augmentation_fn = self.build_data_augmentor(
            augmentor_cfg,
            strict=bool(getattr(self.config, "strict_augmentation", False)),
        )
        dataset.append(augmentation_fn)
        dataset.append(update_url)

        dataset.total_images = self.wdinfo.total_key_count  # type: ignore[attr-defined]
        log.info("Total number of training shards: %d" % num_tars)
        log.info("Total training key count: %d" % dataset.total_images)  # type: ignore[attr-defined]
        return dataset

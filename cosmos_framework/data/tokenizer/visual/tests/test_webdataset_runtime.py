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

"""Regression tests for tokenizer-local WebDataset runtime wrappers."""

from __future__ import annotations

import io
import json
import os
import random
import tarfile
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from itertools import islice
from pathlib import Path

import omegaconf
import pytest
from botocore.exceptions import ClientError
from webdataset.autodecode import DecodingError

from cosmos_framework.configs.core.config import ObjectStoreConfig
from cosmos_framework.data.tokenizer.visual.distributors import (
    NO_REPLACE_STATE_NAMESPACE_ATTR,
    NoReplaceSampleInfo,
    NoReplaceShardlistBasic,
    ShardlistBasic,
    ShardlistMultiAspectRatioInfinite,
)
from cosmos_framework.data.tokenizer.visual.error_handlers import (
    PairedTarMemberCountMismatchError,
    PairedTarMemberKeyMismatchError,
    skip_known_corrupt_image_decoding_errors,
    skip_known_corrupt_image_payload_errors,
    skip_known_corrupt_object_store_tar_errors,
)
from cosmos_framework.data.tokenizer.visual.iterators import gopen_s3, tar_file_expander, url_opener
from cosmos_framework.data.tokenizer.visual.object_identity import (
    clear_process_object_identity_manifests,
)
from cosmos_framework.data.tokenizer.visual.wdinfo_integrity import (
    WDINFO_CONTENT_SHA256_BY_PATH_OPT,
    WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT,
    canonical_wdinfo_sha256,
)
from cosmos_framework.data.tokenizer.visual.webdataset_runtime import (
    Dataset,
    _dephased_resumable_shuffle_initial_buffer_size,
    _parsed_wdinfo_cache_key,
    annotate_no_replace_sample_state,
    clear_parsed_wdinfo_cache,
    dephased_resumable_shuffle_buffer_size,
    resumable_no_replace_sample_shuffle,
)
from cosmos_framework.data.webdataset.schema import DatasetConfig, DatasetInfo, TarSample
from cosmos_framework.runtime.io.stream import UnbufferedRetryingStream

pytestmark = [pytest.mark.L1]


@pytest.fixture(autouse=True)
def restore_env() -> Iterator[None]:
    """Restore worker and resume environment variables after each test."""
    env_names = [
        "RANK",
        "WORLD_SIZE",
        "WORKER",
        "NUM_WORKERS",
        "WDS_START_INDEX",
        "WDS_EPOCH_NUM",
        "TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT",
        "TOKENIZER_OBJECT_IDENTITY_MANIFEST_ID",
        "TOKENIZER_REQUIRE_FINALIZED_OBJECT_IDENTITY_MANIFEST",
    ]
    previous = {name: os.environ.get(name) for name in env_names}
    os.environ.pop("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", None)
    os.environ.pop("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ID", None)
    os.environ.pop("TOKENIZER_REQUIRE_FINALIZED_OBJECT_IDENTITY_MANIFEST", None)
    clear_process_object_identity_manifests()
    yield
    clear_process_object_identity_manifests()
    for name, value in previous.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture(autouse=True)
def restore_parsed_wdinfo_cache() -> Iterator[None]:
    """Keep parsed wdinfo metadata cache isolated across tests."""
    clear_parsed_wdinfo_cache()
    yield
    clear_parsed_wdinfo_cache()


def _build_basic_urls(num_urls: int) -> list[TarSample]:
    """Create synthetic TAR samples for one dataset."""
    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(),
        wdinfo=[],
        opts={"aspect_ratio": "1:1"},
        source="unit_test",
    )
    return [
        TarSample(
            path=f"basic_{idx:05d}.tar",
            root="/tmp",
            keys=[],
            meta=dataset_info,
            dset_id="basic_test",
        )
        for idx in range(num_urls)
    ]


def test_annotate_no_replace_sample_state_replays_post_shuffle_cursor_across_epochs() -> None:
    """The exact cursor should follow emitted order even when a shuffle buffer crosses epochs."""
    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(),
        wdinfo=[],
        source="unit_test",
    )
    raw_samples = []
    for sample_epoch, sample_key in ((0, "a"), (1, "c"), (0, "b"), (1, "d")):
        sample_meta = NoReplaceSampleInfo(
            dataset_name="unit_test",
            sample_epoch=sample_epoch,
            sample_resume_anchor_epoch=0,
            sample_resume_anchor_index=0,
            sample_resume_offset=2,
            sample_topology_fingerprint="fingerprint",
        )
        raw_samples.append(
            {
                "__key__": sample_key,
                "__url__": TarSample(
                    path=f"{sample_key}.tar",
                    root="/tmp",
                    keys=[],
                    meta=dataset_info,
                    dset_id="unit_test",
                    num_samples=1,
                    sample_meta=sample_meta,
                ),
            }
        )

    resumed_samples = list(annotate_no_replace_sample_state(raw_samples))

    assert [sample["__key__"] for sample in resumed_samples] == ["b", "d"]
    assert [sample["__url__"].sample_meta.sample_index for sample in resumed_samples] == [3, 4]


@pytest.mark.parametrize("dephase_workers", [False, True])
def test_resumable_no_replace_sample_shuffle_replays_only_its_anchor_window(
    monkeypatch: pytest.MonkeyPatch,
    dephase_workers: bool,
) -> None:
    """A late resume should match uninterrupted order without scanning from stream start."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("WORKER", "0")
    monkeypatch.setenv("NUM_WORKERS", "2")
    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(),
        wdinfo=[],
        source="unit_test",
    )
    samples_per_tar = 7
    shuffle_buffer_size = 11

    def build_raw_samples(
        *,
        anchor_index: int = 0,
        anchor_sample_offset: int = 0,
        resume_output_offset: int = 0,
        read_counter: list[int] | None = None,
    ) -> Iterator[dict[str, object]]:
        for tar_index in range(anchor_index, 30):
            for sample_offset in range(samples_per_tar):
                if read_counter is not None:
                    read_counter[0] += 1
                sample_meta = NoReplaceSampleInfo(
                    dataset_name="unit_test",
                    sample_worker_id=1,
                    sample_epoch=0,
                    sample_index=tar_index + 1,
                    sample_resume_anchor_epoch=0,
                    sample_resume_anchor_index=anchor_index,
                    sample_resume_anchor_sample_offset=anchor_sample_offset,
                    sample_resume_offset=resume_output_offset,
                    sample_topology_fingerprint="fingerprint",
                )
                yield {
                    "__key__": f"{tar_index}:{sample_offset}",
                    "__url__": TarSample(
                        path=f"{tar_index}.tar",
                        root="/tmp",
                        keys=[],
                        meta=dataset_info,
                        dset_id="unit_test",
                        num_samples=samples_per_tar,
                        sample_meta=sample_meta,
                    ),
                }

    continuous = list(
        islice(
            resumable_no_replace_sample_shuffle(
                build_raw_samples(),
                buffer_size=shuffle_buffer_size,
                seed=17,
                dephase_workers=dephase_workers,
            ),
            80,
        )
    )
    checkpoint_sample = continuous[72]
    checkpoint_url = checkpoint_sample["__url__"]
    assert isinstance(checkpoint_url, TarSample)
    checkpoint_meta = checkpoint_url.sample_meta
    assert isinstance(checkpoint_meta, NoReplaceSampleInfo)
    assert checkpoint_meta.sample_resume_anchor_index > 0
    assert checkpoint_meta.sample_resume_anchor_sample_offset > 0

    resumed_reads = [0]
    resumed = list(
        islice(
            resumable_no_replace_sample_shuffle(
                build_raw_samples(
                    anchor_index=checkpoint_meta.sample_resume_anchor_index,
                    anchor_sample_offset=checkpoint_meta.sample_resume_anchor_sample_offset,
                    resume_output_offset=checkpoint_meta.sample_index,
                    read_counter=resumed_reads,
                ),
                buffer_size=shuffle_buffer_size,
                seed=17,
                dephase_workers=dephase_workers,
            ),
            7,
        )
    )

    assert [sample["__key__"] for sample in resumed] == [sample["__key__"] for sample in continuous[73:80]]
    effective_buffer_size = shuffle_buffer_size + int(dephase_workers)
    assert resumed_reads[0] <= 2 * effective_buffer_size + samples_per_tar


@pytest.mark.parametrize(
    ("buffer_size", "num_workers", "expected_sizes"),
    [
        (16, 3, [15, 16, 17]),
        (100, 2, [99, 101]),
        (100, 4, [98, 99, 101, 102]),
        (1, 1, [1]),
    ],
)
def test_dephased_resumable_shuffle_buffer_sizes_are_balanced_and_distinct(
    buffer_size: int,
    num_workers: int,
    expected_sizes: list[int],
) -> None:
    """Logical workers should refill at nearby but distinct sample boundaries."""
    actual_sizes = [
        dephased_resumable_shuffle_buffer_size(
            buffer_size=buffer_size,
            logical_worker_id=worker_id,
            num_workers=num_workers,
        )
        for worker_id in range(num_workers)
    ]

    assert actual_sizes == expected_sizes
    assert sum(actual_sizes) == buffer_size * num_workers


def test_resumable_shuffle_dephasing_uses_logical_worker_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rotated physical worker must retain its logical worker's refill phase."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("WORKER", "0")
    monkeypatch.setenv("NUM_WORKERS", "2")
    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(),
        wdinfo=[],
        source="unit_test",
    )
    read_count = 0

    def build_raw_samples() -> Iterator[dict[str, object]]:
        nonlocal read_count
        for sample_index in range(12):
            read_count += 1
            sample_meta = NoReplaceSampleInfo(
                dataset_name="unit_test",
                sample_worker_id=1,
                sample_epoch=0,
                sample_index=sample_index + 1,
                sample_topology_fingerprint="fingerprint",
            )
            yield {
                "__key__": str(sample_index),
                "__url__": TarSample(
                    path=f"{sample_index}.tar",
                    root="/tmp",
                    keys=[],
                    meta=dataset_info,
                    dset_id="unit_test",
                    num_samples=1,
                    sample_meta=sample_meta,
                ),
            }

    shuffled = resumable_no_replace_sample_shuffle(
        build_raw_samples(),
        buffer_size=4,
        seed=17,
        dephase_workers=True,
    )
    next(shuffled)

    # Physical worker zero is carrying logical worker one. Its steady window is
    # five, while the rank-aware prefix establishes its recurring refill phase.
    expected_initial_size = _dephased_resumable_shuffle_initial_buffer_size(
        buffer_size=5,
        seed=17,
        topology_fingerprint="fingerprint",
        sample_rank=0,
        logical_worker_id=1,
    )
    assert read_count == expected_initial_size
    shuffled.close()


def test_resumable_shuffle_initial_phase_spreads_refills_across_ranks() -> None:
    """A 128-rank run should not make each logical worker refill in lockstep."""
    for logical_worker_id, buffer_size in enumerate((15, 16, 17)):
        initial_sizes = [
            _dephased_resumable_shuffle_initial_buffer_size(
                buffer_size=buffer_size,
                seed=17,
                topology_fingerprint="fingerprint",
                sample_rank=sample_rank,
                logical_worker_id=logical_worker_id,
            )
            for sample_rank in range(128)
        ]
        phase_counts = [initial_sizes.count(phase) for phase in range(1, buffer_size + 1)]
        assert set(initial_sizes) == set(range(1, buffer_size + 1))
        assert max(phase_counts) - min(phase_counts) <= 1


def test_resumable_no_replace_sample_shuffle_accepts_legacy_stream_offset() -> None:
    """Legacy WDS cursors may skip more than one bounded shuffle window."""
    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(),
        wdinfo=[],
        source="unit_test",
    )
    buffer_size = 5

    def build_raw_samples(*, resume_offset: int = 0, legacy_offset: bool = False) -> Iterator[dict[str, object]]:
        for sample_index in range(40):
            sample_meta = NoReplaceSampleInfo(
                dataset_name="unit_test",
                sample_epoch=0,
                sample_index=sample_index + 1,
                sample_resume_anchor_epoch=0,
                sample_resume_anchor_index=0,
                sample_resume_anchor_sample_offset=0,
                sample_resume_offset=resume_offset,
                sample_resume_legacy_stream_offset=legacy_offset,
                sample_topology_fingerprint="fingerprint",
            )
            yield {
                "__key__": str(sample_index),
                "__url__": TarSample(
                    path=f"{sample_index}.tar",
                    root="/tmp",
                    keys=[],
                    meta=dataset_info,
                    dset_id="unit_test",
                    num_samples=1,
                    sample_meta=sample_meta,
                ),
            }

    continuous = list(resumable_no_replace_sample_shuffle(build_raw_samples(), buffer_size=buffer_size, seed=17))
    resumed = list(
        islice(
            resumable_no_replace_sample_shuffle(
                build_raw_samples(resume_offset=13, legacy_offset=True),
                buffer_size=buffer_size,
                seed=17,
            ),
            7,
        )
    )

    assert [sample["__key__"] for sample in resumed] == [sample["__key__"] for sample in continuous[13:20]]
    with pytest.raises(RuntimeError, match="exceeds shuffle window size"):
        next(
            resumable_no_replace_sample_shuffle(
                build_raw_samples(resume_offset=13),
                buffer_size=buffer_size,
                seed=17,
            )
        )


def test_resumable_no_replace_sample_shuffle_does_not_speculatively_advance_upstream() -> None:
    """Current-window outputs must not leave an uncancellable upstream read."""
    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(),
        wdinfo=[],
        source="unit_test",
    )
    next_window_started = threading.Event()
    release_next_window = threading.Event()

    def build_raw_samples() -> Iterator[dict[str, object]]:
        for sample_index in range(6):
            if sample_index == 2:
                next_window_started.set()
                if not release_next_window.wait(timeout=5):
                    raise TimeoutError("Test did not release the blocked next shuffle window.")
            sample_meta = NoReplaceSampleInfo(
                dataset_name="unit_test",
                sample_epoch=0,
                sample_index=sample_index + 1,
                sample_resume_anchor_epoch=0,
                sample_resume_anchor_index=0,
                sample_resume_anchor_sample_offset=0,
                sample_resume_offset=0,
                sample_topology_fingerprint="fingerprint",
            )
            yield {
                "__key__": str(sample_index),
                "__url__": TarSample(
                    path=f"{sample_index}.tar",
                    root="/tmp",
                    keys=[],
                    meta=dataset_info,
                    dset_id="unit_test",
                    num_samples=1,
                    sample_meta=sample_meta,
                ),
            }

    shuffled = resumable_no_replace_sample_shuffle(build_raw_samples(), buffer_size=2, seed=17)
    try:
        first_sample = next(shuffled)
        assert first_sample["__key__"] in {"0", "1"}
        assert not next_window_started.wait(timeout=0.2)
        second_sample = next(shuffled)
        assert {first_sample["__key__"], second_sample["__key__"]} == {"0", "1"}
        assert not next_window_started.is_set()
    finally:
        release_next_window.set()
        shuffled.close()


def test_resumable_no_replace_sample_shuffle_propagates_error_at_window_boundary() -> None:
    """An upstream failure must propagate when the consumer requests its window."""
    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(),
        wdinfo=[],
        source="unit_test",
    )

    def build_raw_samples() -> Iterator[dict[str, object]]:
        for sample_index in range(2):
            sample_meta = NoReplaceSampleInfo(
                dataset_name="unit_test",
                sample_epoch=0,
                sample_index=sample_index + 1,
                sample_resume_anchor_epoch=0,
                sample_resume_anchor_index=0,
                sample_resume_anchor_sample_offset=0,
                sample_resume_offset=0,
                sample_topology_fingerprint="fingerprint",
            )
            yield {
                "__key__": str(sample_index),
                "__url__": TarSample(
                    path=f"{sample_index}.tar",
                    root="/tmp",
                    keys=[],
                    meta=dataset_info,
                    dset_id="unit_test",
                    num_samples=1,
                    sample_meta=sample_meta,
                ),
            }
        raise RuntimeError("upstream window failed")

    shuffled = resumable_no_replace_sample_shuffle(build_raw_samples(), buffer_size=2, seed=17)
    first_window = [next(shuffled), next(shuffled)]

    assert {sample["__key__"] for sample in first_window} == {"0", "1"}
    with pytest.raises(RuntimeError, match="upstream window failed"):
        next(shuffled)


def _generate_aspect_urls(counts: list[int]) -> list[TarSample]:
    """Create synthetic TAR samples across multiple aspect ratios."""
    urls: list[TarSample] = []
    aspect_keys = ["1:1", "4:3", "3:4", "16:9", "9:16"]
    for aspect_key, num_urls in zip(aspect_keys, counts):
        dataset_info = DatasetInfo(
            object_store_config=ObjectStoreConfig(),
            wdinfo=[],
            opts={"aspect_ratio": aspect_key},
        )
        for idx in range(num_urls):
            urls.append(
                TarSample(
                    path=f"{aspect_key}_{idx:09d}.tar",
                    root="root/",
                    keys=[],
                    meta=dataset_info,
                    dset_id="mock",
                )
            )
    return urls


def _generate_weighted_urls(counts_by_source: dict[str, int]) -> list[TarSample]:
    """Create one-aspect synthetic data with multiple sources."""
    urls: list[TarSample] = []
    for source, num_urls in counts_by_source.items():
        dataset_info = DatasetInfo(
            object_store_config=ObjectStoreConfig(),
            wdinfo=[],
            opts={"aspect_ratio": "1:1"},
            source=source,
        )
        for idx in range(num_urls):
            urls.append(
                TarSample(
                    path=f"{source}_{idx:09d}.tar",
                    root="root/",
                    keys=[],
                    meta=dataset_info,
                    dset_id="mock",
                )
            )
    return urls


def _generate_weighted_urls_with_sample_counts(
    sample_counts_by_source: dict[str, list[int]],
) -> list[TarSample]:
    """Create one-aspect synthetic data with explicit per-TAR sample counts."""
    urls: list[TarSample] = []
    for source, tar_sample_counts in sample_counts_by_source.items():
        dataset_info = DatasetInfo(
            object_store_config=ObjectStoreConfig(),
            wdinfo=[],
            opts={"aspect_ratio": "1:1"},
            source=source,
        )
        for idx, sample_count in enumerate(tar_sample_counts):
            urls.append(
                TarSample(
                    path=f"{source}_{idx:09d}.tar",
                    root="root/",
                    keys=[],
                    meta=dataset_info,
                    dset_id="mock",
                    num_samples=sample_count,
                )
            )
    return urls


def _collect_paths(distributor: ShardlistBasic, count: int) -> list[str]:
    """Collect a fixed number of shard paths from one basic distributor."""
    iterator = iter(distributor)
    return [next(iterator)["url"].path for _ in range(count)]


def _collect_source_path_pairs(
    distributor: ShardlistMultiAspectRatioInfinite,
    count: int,
) -> list[tuple[str, str]]:
    """Collect a fixed number of ``(source, path)`` pairs from one distributor."""
    iterator = iter(distributor)
    result: list[tuple[str, str]] = []
    for _ in range(count):
        item = next(iterator)
        result.append((item["url"].meta.source, item["url"].path))
    return result


def _write_wdinfo(path: Path, *, root: str = "/tmp/root") -> None:
    """Write one minimal local wdinfo JSON file."""
    path.write_text(
        """
{
  "root": "%s",
  "data_list": ["000.tar", "001.tar"],
  "data_list_key_count": [4, 4],
  "total_key_count": 8,
  "chunk_size": 4
}
"""
        % root,
        encoding="utf-8",
    )


def _write_single_tar_wdinfo(path: Path, *, tar_name: str, chunk_size: int) -> None:
    """Write one local wdinfo with a unique TAR and explicit chunk size."""
    path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": [tar_name],
                "data_list_key_count": [chunk_size],
                "total_key_count": chunk_size,
                "chunk_size": chunk_size,
            }
        ),
        encoding="utf-8",
    )


def _build_multi_source_dataset_config(wdinfo_paths: list[Path]) -> DatasetConfig:
    """Create a minimal tokenizer WebDataset config with one entry per wdinfo."""
    dataset_info = [
        DatasetInfo(
            object_store_config=ObjectStoreConfig(),
            wdinfo=[str(wdinfo_path)],
            opts={"aspect_ratio": "1:1"},
            source=f"unit_test_source_{index}",
        )
        for index, wdinfo_path in enumerate(wdinfo_paths)
    ]
    return DatasetConfig(
        keys=["images"],
        buffer_size=1,
        dataset_info=dataset_info,
        distributor=ShardlistBasic(shuffle=False, is_infinite_loader=True),
        decoders=[],
        augmentation={},
    )


def _build_dataset_config(
    wdinfo_path: Path,
    *,
    keys: list[str],
    expected_wdinfo_hash: str | None = None,
    legacy_average_counts_hash: str | None = None,
) -> DatasetConfig:
    """Create a minimal tokenizer WebDataset config for cache tests."""
    opts: dict[str, object] = {"aspect_ratio": "1:1"}
    if expected_wdinfo_hash is not None:
        opts[WDINFO_CONTENT_SHA256_BY_PATH_OPT] = {str(wdinfo_path): expected_wdinfo_hash}
    if legacy_average_counts_hash is not None:
        opts[WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT] = {str(wdinfo_path): legacy_average_counts_hash}
    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(),
        wdinfo=[str(wdinfo_path)],
        opts=opts,
        source="unit_test_source",
    )
    return DatasetConfig(
        keys=keys,
        buffer_size=1,
        dataset_info=[dataset_info],
        distributor=ShardlistBasic(shuffle=False, is_infinite_loader=True),
        decoders=[],
        augmentation={},
    )


def test_dataset_rejects_changed_frozen_wdinfo_content(tmp_path: Path) -> None:
    """A frozen recipe must fail closed when a wdinfo path is rewritten."""
    wdinfo_path = tmp_path / "wdinfo.json"
    _write_wdinfo(wdinfo_path)
    expected_hash = canonical_wdinfo_sha256(json.loads(wdinfo_path.read_text(encoding="utf-8")))
    config = _build_dataset_config(
        wdinfo_path,
        keys=["images"],
        expected_wdinfo_hash=expected_hash,
    )

    Dataset(config)

    _write_wdinfo(wdinfo_path, root="/tmp/rewritten")
    clear_parsed_wdinfo_cache()
    with pytest.raises(RuntimeError, match="Frozen wdinfo content hash mismatch"):
        Dataset(config)


def test_dataset_propagates_threaded_wdinfo_failure_without_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first wdinfo failure should cancel queued reads and return immediately."""
    from cosmos_framework.data.tokenizer.visual import webdataset_runtime

    submitted_futures: list[Future[object]] = []
    shutdown_calls: list[tuple[bool, bool]] = []

    class FakeExecutor:
        def __init__(self, max_workers: int | None = None) -> None:
            del max_workers

        def submit(self, function: object, *args: object) -> Future[object]:
            del function, args
            future: Future[object] = Future()
            if not submitted_futures:
                future.set_exception(RuntimeError("sentinel wdinfo failure"))
            submitted_futures.append(future)
            return future

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))

    monkeypatch.setattr(webdataset_runtime, "ThreadPoolExecutor", FakeExecutor)
    dataset_info = [
        DatasetInfo(
            object_store_config=ObjectStoreConfig(),
            wdinfo=[f"/tmp/wdinfo_{index}.json"],
            opts={"aspect_ratio": "1:1"},
            source=f"source_{index}",
        )
        for index in range(2)
    ]
    config = DatasetConfig(
        keys=["images"],
        buffer_size=1,
        dataset_info=dataset_info,
        distributor=ShardlistBasic(shuffle=False, is_infinite_loader=True),
        decoders=[],
        augmentation={},
    )

    with pytest.raises(RuntimeError, match="sentinel wdinfo failure"):
        Dataset(config)

    assert shutdown_calls == [(False, True)]
    assert submitted_futures[1].cancelled()


def test_dataset_preserves_dataset_info_order_when_wdinfo_futures_complete_out_of_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Thread completion order must not change the rank-sharded TAR manifest."""
    from cosmos_framework.data.tokenizer.visual import webdataset_runtime

    wdinfo_paths = [tmp_path / f"wdinfo_{index}.json" for index in range(3)]
    for index, wdinfo_path in enumerate(wdinfo_paths):
        _write_single_tar_wdinfo(wdinfo_path, tar_name=f"{index}.tar", chunk_size=4)

    monkeypatch.setattr(webdataset_runtime, "as_completed", lambda futures: reversed(futures))

    dataset = Dataset(_build_multi_source_dataset_config(wdinfo_paths))

    assert [tar_sample.path for tar_sample in dataset.wdinfo.tar_files] == ["0.tar", "1.tar", "2.tar"]
    assert [tar_sample.dset_id for tar_sample in dataset.wdinfo.tar_files] == ["dset: 0", "dset: 1", "dset: 2"]
    assert dataset.wdinfo.chunk_size == 4


def test_dataset_rejects_cross_source_chunk_size_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One global resume chunk size cannot safely represent heterogeneous sources."""
    from cosmos_framework.data.tokenizer.visual import webdataset_runtime

    first_wdinfo_path = tmp_path / "first.json"
    second_wdinfo_path = tmp_path / "second.json"
    _write_single_tar_wdinfo(first_wdinfo_path, tar_name="first.tar", chunk_size=4)
    _write_single_tar_wdinfo(second_wdinfo_path, tar_name="second.tar", chunk_size=8)
    monkeypatch.setattr(webdataset_runtime, "as_completed", lambda futures: reversed(futures))

    with pytest.raises(ValueError, match="must use the same chunk_size"):
        Dataset(_build_multi_source_dataset_config([first_wdinfo_path, second_wdinfo_path]))


def test_dataset_accepts_exact_count_mixed_chunk_sizes_for_no_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No-replace resume should preserve heterogeneous per-TAR counts without a fake global divisor."""
    from cosmos_framework.data.tokenizer.visual import webdataset_runtime

    first_wdinfo_path = tmp_path / "first.json"
    second_wdinfo_path = tmp_path / "second.json"
    _write_single_tar_wdinfo(first_wdinfo_path, tar_name="first.tar", chunk_size=4)
    _write_single_tar_wdinfo(second_wdinfo_path, tar_name="second.tar", chunk_size=8)
    monkeypatch.setattr(webdataset_runtime, "as_completed", lambda futures: reversed(futures))
    config = _build_multi_source_dataset_config([first_wdinfo_path, second_wdinfo_path])
    distributor = NoReplaceShardlistBasic(shuffle=False, is_infinite_loader=True, state_namespace="mixed")
    config.distributor = distributor

    dataset = Dataset(config)
    pipeline = dataset.build_dataset()

    assert dataset.chunk_sizes == (4, 8)
    assert dataset.wdinfo.chunk_size == 0
    assert distributor._chunk_sizes == (4, 8)
    assert distributor.chunk_size == 0
    assert getattr(pipeline, NO_REPLACE_STATE_NAMESPACE_ATTR) == "mixed"


def test_multi_aspect_accepts_mixed_chunk_sizes_only_for_fresh_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh training needs no global divisor, while a positive legacy cursor remains ambiguous."""
    first_wdinfo_path = tmp_path / "first.json"
    second_wdinfo_path = tmp_path / "second.json"
    _write_single_tar_wdinfo(first_wdinfo_path, tar_name="first.tar", chunk_size=4)
    _write_single_tar_wdinfo(second_wdinfo_path, tar_name="second.tar", chunk_size=8)
    config = _build_multi_source_dataset_config([first_wdinfo_path, second_wdinfo_path])
    distributor = ShardlistMultiAspectRatioInfinite(shuffle=False)
    config.distributor = distributor

    dataset = Dataset(config)
    dataset.build_dataset()

    assert dataset.chunk_sizes == (4, 8)
    assert dataset.wdinfo.chunk_size == 0
    assert distributor._chunk_sizes == (4, 8)
    assert distributor.chunk_size == 0
    assert distributor._get_resume_state(worker_id=0, num_workers=1) == (0, 0, 0)

    monkeypatch.setenv("WDS_START_INDEX", "1")
    with pytest.raises(RuntimeError, match="multiple chunk sizes"):
        distributor._get_resume_state(worker_id=0, num_workers=1)


def test_multi_aspect_mixed_chunk_resume_replays_exact_bounded_shuffle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stream-scoped TAR/sample state must resume a mixed-count reconstruction stream exactly."""
    from cosmos_framework.data.tokenizer.visual.webdataset_runtime import (
        resumable_no_replace_sample_shuffle,
    )

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("WORKER", "0")
    monkeypatch.setenv("NUM_WORKERS", "1")
    monkeypatch.delenv("NSL_STATE_JSON", raising=False)
    urls = _generate_weighted_urls_with_sample_counts({"source": [3, 5, 2]})

    def build_distributor() -> ShardlistMultiAspectRatioInfinite:
        distributor = ShardlistMultiAspectRatioInfinite(
            shuffle=False,
            state_namespace="image_rec_256_p16",
        )
        distributor.set_urls(urls)
        distributor.set_chunk_sizes((2, 3, 5))
        distributor.set_stream_topology(
            detshuffle=True,
            sample_shuffle_buffer_size=4,
            resumable_shuffle=True,
        )
        return distributor

    def expand_samples(distributor: ShardlistMultiAspectRatioInfinite) -> Iterator[dict[str, object]]:
        for item in distributor:
            url = item["url"]
            for sample_index in range(url.num_samples):
                yield {
                    "__key__": f"{url.path}:{sample_index}",
                    "__url__": url,
                }

    continuous = list(
        islice(
            resumable_no_replace_sample_shuffle(
                expand_samples(build_distributor()),
                buffer_size=4,
                seed=17,
            ),
            12,
        )
    )
    checkpoint_meta = continuous[5]["__url__"].sample_meta
    checkpoint_payload = {
        "image_rec_256_p16": {
            "0": {
                "epoch": checkpoint_meta.sample_resume_anchor_epoch,
                "anchor_epoch": checkpoint_meta.sample_resume_anchor_epoch,
                "anchor_index": checkpoint_meta.sample_resume_anchor_index,
                "anchor_sample_offset": checkpoint_meta.sample_resume_anchor_sample_offset,
                "sample_offset": checkpoint_meta.sample_index,
                "topology_fingerprint": checkpoint_meta.sample_topology_fingerprint,
            }
        }
    }
    monkeypatch.setenv("NSL_STATE_JSON", json.dumps(checkpoint_payload))

    resumed = list(
        islice(
            resumable_no_replace_sample_shuffle(
                expand_samples(build_distributor()),
                buffer_size=4,
                seed=17,
            ),
            6,
        )
    )

    assert [sample["__key__"] for sample in resumed] == [sample["__key__"] for sample in continuous[6:12]]
    assert resumed[0]["__url__"].sample_meta.sample_topology_fingerprint == (
        checkpoint_meta.sample_topology_fingerprint
    )


def test_multi_aspect_resume_rotates_physical_worker_to_saved_logical_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh physical worker zero must continue the saved next logical worker stream."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("NUM_WORKERS", "2")
    monkeypatch.setenv("WORKER", "1")
    monkeypatch.delenv("NSL_STATE_JSON", raising=False)
    urls = _generate_weighted_urls_with_sample_counts({"source": [3, 5, 2, 4]})

    def build_distributor() -> ShardlistMultiAspectRatioInfinite:
        distributor = ShardlistMultiAspectRatioInfinite(
            shuffle=False,
            state_namespace="image_rec_480_p16",
        )
        distributor.set_urls(urls)
        distributor.set_chunk_sizes((2, 3, 4, 5))
        distributor.set_stream_topology(
            detshuffle=True,
            sample_shuffle_buffer_size=4,
            resumable_shuffle=True,
        )
        return distributor

    logical_worker_one_sample = next(iter(build_distributor()))["url"]
    monkeypatch.setenv("WORKER", "0")
    monkeypatch.setenv(
        "NSL_STATE_JSON",
        json.dumps(
            {
                "image_rec_480_p16": {
                    "__next_worker_id__": 1,
                    "1": {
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

    rotated_worker_sample = next(iter(build_distributor()))["url"]

    assert rotated_worker_sample.path == logical_worker_one_sample.path
    assert rotated_worker_sample.sample_meta.sample_worker_id == 1


def test_multi_aspect_exact_resume_rejects_topology_change(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reconstruction cursor must never map onto a changed manifest or worker topology."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("WORKER", "0")
    monkeypatch.setenv("NUM_WORKERS", "1")
    monkeypatch.setenv(
        "NSL_STATE_JSON",
        json.dumps(
            {
                "image_rec_256_p16": {
                    "0": {
                        "anchor_epoch": 0,
                        "anchor_index": 0,
                        "anchor_sample_offset": 0,
                        "sample_offset": 1,
                        "topology_fingerprint": "0" * 64,
                    }
                }
            }
        ),
    )
    distributor = ShardlistMultiAspectRatioInfinite(
        shuffle=False,
        state_namespace="image_rec_256_p16",
    )
    distributor.set_urls(_generate_weighted_urls_with_sample_counts({"source": [3, 5]}))
    distributor.set_chunk_sizes((3, 5))
    distributor.set_stream_topology(detshuffle=True, sample_shuffle_buffer_size=4, resumable_shuffle=True)

    with pytest.raises(RuntimeError, match="topology changed"):
        iter(distributor).__next__()


def test_no_replace_topology_fingerprints_worker_dephasing() -> None:
    """A checkpoint from uniform windows must fail closed under dephased windows."""
    distributor = NoReplaceShardlistBasic(shuffle=False, is_infinite_loader=True)
    distributor.set_urls(_generate_weighted_urls_with_sample_counts({"source": [3, 5]}))
    distributor.set_chunk_sizes((3, 5))
    distributor.set_stream_topology(
        detshuffle=True,
        sample_shuffle_buffer_size=100,
        resumable_shuffle=True,
        dephase_resumable_shuffle_workers=False,
    )
    uniform_fingerprint = distributor._topology_fingerprint(world_size=128, num_workers=2)
    distributor.set_stream_topology(
        detshuffle=True,
        sample_shuffle_buffer_size=100,
        resumable_shuffle=True,
        dephase_resumable_shuffle_workers=True,
    )
    dephased_fingerprint = distributor._topology_fingerprint(world_size=128, num_workers=2)

    assert uniform_fingerprint != dephased_fingerprint


@pytest.mark.parametrize(
    ("worker_state", "error_match"),
    [
        ({"sample_offset": True, "topology_fingerprint": "0" * 64}, "nonnegative integer sample_offset"),
        ({"sample_offset": "1", "topology_fingerprint": "0" * 64}, "nonnegative integer sample_offset"),
        ({"anchor_index": -1, "topology_fingerprint": "0" * 64}, "nonnegative integer anchor_index"),
        ({"sample_offset": 1}, "missing its topology fingerprint"),
        ({"sample_offset": 1, "topology_fingerprint": "not-a-digest"}, "Invalid topology fingerprint"),
    ],
)
def test_multi_aspect_exact_resume_rejects_malformed_cursor_state(
    monkeypatch: pytest.MonkeyPatch,
    worker_state: dict[str, object],
    error_match: str,
) -> None:
    """Malformed checkpoint values must fail before they can alter a reconstruction stream."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("WORKER", "0")
    monkeypatch.setenv("NUM_WORKERS", "1")
    monkeypatch.setenv("NSL_STATE_JSON", json.dumps({"image_rec_256_p16": {"0": worker_state}}))
    distributor = ShardlistMultiAspectRatioInfinite(
        shuffle=False,
        state_namespace="image_rec_256_p16",
    )
    distributor.set_urls(_generate_weighted_urls_with_sample_counts({"source": [3, 5]}))
    distributor.set_chunk_sizes((3, 5))
    distributor.set_stream_topology(detshuffle=True, sample_shuffle_buffer_size=4, resumable_shuffle=True)

    with pytest.raises(RuntimeError, match=error_match):
        iter(distributor).__next__()


def test_dataset_cache_preserves_mixed_no_replace_chunk_sizes(tmp_path: Path) -> None:
    """Cached wdinfo parsing should retain the full heterogeneous chunk-size topology."""
    first_wdinfo_path = tmp_path / "first.json"
    second_wdinfo_path = tmp_path / "second.json"
    _write_single_tar_wdinfo(first_wdinfo_path, tar_name="first.tar", chunk_size=4)
    _write_single_tar_wdinfo(second_wdinfo_path, tar_name="second.tar", chunk_size=8)
    config = _build_multi_source_dataset_config([first_wdinfo_path, second_wdinfo_path])
    config.distributor = NoReplaceShardlistBasic(shuffle=False, is_infinite_loader=True)

    first = Dataset(config)
    second = Dataset(config)

    assert first.chunk_sizes == (4, 8)
    assert second.chunk_sizes == (4, 8)
    assert second.wdinfo.chunk_size == 0

    strict_config = _build_multi_source_dataset_config([first_wdinfo_path, second_wdinfo_path])
    with pytest.raises(ValueError, match="must use the same chunk_size"):
        Dataset(strict_config)


def test_no_replace_accepts_legacy_scalar_fingerprint_for_mixed_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A historical exact cursor may contain either scalar chosen by the old threaded parser."""
    from cosmos_framework.data.tokenizer.visual import distributors

    monkeypatch.setattr(distributors, "pytorch_worker_info", lambda: (0, 1, 0, 1))
    source = DatasetInfo(
        object_store_config=ObjectStoreConfig(),
        wdinfo=[],
        source="unit_test_source",
    )
    urls = [
        TarSample(
            path=f"{index}.tar",
            root="/tmp/root",
            keys=[],
            meta=source,
            dset_id="unit_test",
            num_samples=chunk_size,
        )
        for index, chunk_size in enumerate((4, 8))
    ]
    distributor = NoReplaceShardlistBasic(shuffle=False, state_namespace="mixed")
    distributor.set_urls(urls)
    distributor.set_chunk_sizes((4, 8))
    legacy_fingerprint = distributor._topology_fingerprint(
        world_size=1,
        num_workers=1,
        legacy_chunk_size=8,
    )
    monkeypatch.setenv(
        "NSL_STATE_JSON",
        json.dumps(
            {
                "mixed": {
                    "0": {
                        "epoch": 0,
                        "anchor_epoch": 0,
                        "anchor_index": 0,
                        "anchor_sample_offset": 0,
                        "sample_offset": 0,
                        "topology_fingerprint": legacy_fingerprint,
                    }
                }
            }
        ),
    )

    first = next(iter(distributor))

    assert first["url"].path == "0.tar"
    assert first["url"].sample_meta.sample_topology_fingerprint != legacy_fingerprint


@pytest.mark.parametrize("per_tar_key_counts", [[3], [3, 5, 7]])
def test_dataset_rejects_data_list_key_count_length_mismatch(
    tmp_path: Path,
    per_tar_key_counts: list[int],
) -> None:
    """Every TAR must have exactly one corresponding per-TAR sample count."""
    wdinfo_path = tmp_path / "mismatched_counts.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar", "1.tar"],
                "data_list_key_count": per_tar_key_counts,
                "total_key_count": sum(per_tar_key_counts),
                "chunk_size": 4,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="data_list and data_list_key_count length mismatch"):
        Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))


@pytest.mark.parametrize("invalid_total", [True, 8.0, "8"])
def test_dataset_rejects_nonintegral_total_key_count(tmp_path: Path, invalid_total: object) -> None:
    """The aggregate count must be an integer, not merely integer-convertible."""
    wdinfo_path = tmp_path / "invalid_total.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar"],
                "data_list_key_count": [8],
                "total_key_count": invalid_total,
                "chunk_size": 8,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(TypeError, match="total_key_count must be a nonnegative integer"):
        Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))


@pytest.mark.parametrize("invalid_count", [True, 8.0, "8"])
def test_dataset_rejects_nonintegral_per_tar_key_count(tmp_path: Path, invalid_count: object) -> None:
    """Each per-TAR count must be an integer, not merely integer-convertible."""
    wdinfo_path = tmp_path / "invalid_per_tar_count.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar"],
                "data_list_key_count": [invalid_count],
                "total_key_count": 8,
                "chunk_size": 8,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(TypeError, match=r"data_list_key_count\[0\] must be a nonnegative integer"):
        Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))


@pytest.mark.parametrize("invalid_chunk_size", [True, "8", 3.7])
def test_dataset_rejects_nonintegral_chunk_size(tmp_path: Path, invalid_chunk_size: object) -> None:
    """Resume chunk sizes must be integers, not merely integer-convertible."""
    wdinfo_path = tmp_path / "invalid_chunk_size.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar"],
                "data_list_key_count": [8],
                "total_key_count": 8,
                "chunk_size": invalid_chunk_size,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(TypeError, match="chunk_size must be a positive integer"):
        Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))


@pytest.mark.parametrize("invalid_chunk_size", [0, -1])
def test_dataset_rejects_nonpositive_chunk_size(tmp_path: Path, invalid_chunk_size: int) -> None:
    """Resume chunk sizes must be strictly positive."""
    wdinfo_path = tmp_path / "nonpositive_chunk_size.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar"],
                "data_list_key_count": [8],
                "total_key_count": 8,
                "chunk_size": invalid_chunk_size,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="chunk_size must be positive"):
        Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))


@pytest.mark.parametrize(
    ("total_key_count", "per_tar_key_counts", "error_match"),
    [
        (-1, [0], "total_key_count must be nonnegative"),
        (0, [-1], r"data_list_key_count\[0\] must be nonnegative"),
    ],
)
def test_dataset_rejects_negative_key_counts(
    tmp_path: Path,
    total_key_count: int,
    per_tar_key_counts: list[int],
    error_match: str,
) -> None:
    """Negative aggregate and per-TAR counts are invalid metadata."""
    wdinfo_path = tmp_path / "negative_count.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar"],
                "data_list_key_count": per_tar_key_counts,
                "total_key_count": total_key_count,
                "chunk_size": 1,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=error_match):
        Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))


@pytest.mark.parametrize("per_tar_key_counts", [None, [0]])
def test_dataset_rejects_zero_total_for_nonempty_data_list(
    tmp_path: Path,
    per_tar_key_counts: list[int] | None,
) -> None:
    """A non-empty TAR list cannot describe a dataset with no samples."""
    wdinfo_path = tmp_path / "zero_total_nonempty.json"
    wdinfo: dict[str, object] = {
        "root": "/tmp/root",
        "data_list": ["0.tar"],
        "total_key_count": 0,
    }
    if per_tar_key_counts is not None:
        wdinfo["data_list_key_count"] = per_tar_key_counts
        wdinfo["chunk_size"] = 1
    wdinfo_path.write_text(json.dumps(wdinfo), encoding="utf-8")

    with pytest.raises(ValueError, match="total_key_count must be positive when data_list is non-empty"):
        Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))


def test_dataset_rejects_per_tar_count_sum_mismatch(tmp_path: Path) -> None:
    """Per-TAR counts must account for the declared aggregate count exactly."""
    wdinfo_path = tmp_path / "mismatched_total.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar", "1.tar"],
                "data_list_key_count": [3, 4],
                "total_key_count": 8,
                "chunk_size": 4,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="data_list_key_count sum mismatch"):
        Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))


def test_dataset_accepts_coherent_empty_wdinfo(tmp_path: Path) -> None:
    """An empty manifest is coherent only with empty counts and a zero total."""
    wdinfo_path = tmp_path / "empty.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": [],
                "data_list_key_count": [],
                "total_key_count": 0,
            }
        ),
        encoding="utf-8",
    )

    dataset = Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))

    assert dataset.wdinfo.tar_files == []
    assert dataset.wdinfo.total_key_count == 0
    assert dataset.wdinfo.chunk_size == 0


def test_dataset_infers_resume_compatible_counts_and_chunk_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Implicit metadata must use one full chunk followed by a final partial chunk."""
    wdinfo_path = tmp_path / "missing_per_tar_counts.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar", "1.tar"],
                "total_key_count": 5,
            }
        ),
        encoding="utf-8",
    )

    dataset = Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))

    assert [tar_sample.num_samples for tar_sample in dataset.wdinfo.tar_files] == [3, 2]
    assert dataset.wdinfo.total_key_count == 5
    assert dataset.wdinfo.chunk_size == 3

    monkeypatch.delenv("WDS_EPOCH_NUM", raising=False)
    monkeypatch.delenv("WDS_START_INDEX", raising=False)
    distributor = ShardlistBasic(shuffle=False, is_infinite_loader=True)
    distributor.set_chunk_size(dataset.wdinfo.chunk_size)
    distributor.set_epoch(epoch=0, start_index=4)
    assert distributor._get_resume_state(worker_id=0, num_workers=1) == (0, 1, 1)


def test_dataset_rejects_ambiguous_implicit_chunk_size(tmp_path: Path) -> None:
    """Noncanonical per-TAR counts require an explicit resume chunk size."""
    wdinfo_path = tmp_path / "ambiguous_chunk_size.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar", "1.tar"],
                "data_list_key_count": [2, 3],
                "total_key_count": 5,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Cannot safely infer chunk_size"):
        Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))


def test_dataset_rejects_explicit_chunk_size_incompatible_with_scalar_resume(tmp_path: Path) -> None:
    """A scalar-offset distributor must not accept exact counts that its divisor cannot represent."""
    wdinfo_path = tmp_path / "incompatible_explicit_chunk_size.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar", "1.tar"],
                "data_list_key_count": [2, 3],
                "total_key_count": 5,
                "chunk_size": 3,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="incompatible.*scalar-offset distributor"):
        Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))


def test_dataset_allows_arbitrary_exact_counts_for_no_replace_resume(tmp_path: Path) -> None:
    """The no-replace distributor resumes from exact per-TAR counts rather than one scalar divisor."""
    wdinfo_path = tmp_path / "exact_no_replace_counts.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar", "1.tar"],
                "data_list_key_count": [2, 3],
                "total_key_count": 5,
                "chunk_size": 3,
            }
        ),
        encoding="utf-8",
    )
    config = _build_dataset_config(wdinfo_path, keys=["images"])
    config.distributor = NoReplaceShardlistBasic(shuffle=False, is_infinite_loader=True)

    dataset = Dataset(config)

    assert [tar_sample.num_samples for tar_sample in dataset.wdinfo.tar_files] == [2, 3]


def test_wdinfo_cache_key_separates_exact_count_capability(tmp_path: Path) -> None:
    """A no-replace parse must not be reused by a scalar-offset distributor."""
    wdinfo_path = tmp_path / "wdinfo.json"
    _write_wdinfo(wdinfo_path)
    config = _build_dataset_config(wdinfo_path, keys=["images"])

    scalar_key = _parsed_wdinfo_cache_key(
        config.dataset_info,
        config.keys,
        supports_exact_per_tar_counts=False,
    )
    exact_key = _parsed_wdinfo_cache_key(
        config.dataset_info,
        config.keys,
        supports_exact_per_tar_counts=True,
    )

    assert scalar_key != exact_key


def test_dataset_rejects_incompatible_flattened_scalar_resume_layout(tmp_path: Path) -> None:
    """Two individually valid manifests must remain scalar-compatible after concatenation."""
    wdinfo_paths = [tmp_path / "first.json", tmp_path / "second.json"]
    for index, wdinfo_path in enumerate(wdinfo_paths):
        wdinfo_path.write_text(
            json.dumps(
                {
                    "root": "/tmp/root",
                    "data_list": [f"{index}-0.tar", f"{index}-1.tar"],
                    "data_list_key_count": [3, 2],
                    "total_key_count": 5,
                    "chunk_size": 3,
                }
            ),
            encoding="utf-8",
        )

    with pytest.raises(ValueError, match="Flattened per-TAR counts are incompatible"):
        Dataset(_build_multi_source_dataset_config(wdinfo_paths))


def test_multi_aspect_does_not_claim_arbitrary_exact_count_resume(tmp_path: Path) -> None:
    """Multi-aspect arbitrary counts require its exact resumable-shuffle state path."""
    wdinfo_path = tmp_path / "multi_aspect_incompatible.json"
    wdinfo_path.write_text(
        json.dumps(
            {
                "root": "/tmp/root",
                "data_list": ["0.tar", "1.tar"],
                "data_list_key_count": [2, 3],
                "total_key_count": 5,
                "chunk_size": 3,
            }
        ),
        encoding="utf-8",
    )
    config = _build_dataset_config(wdinfo_path, keys=["images"])
    config.distributor = ShardlistMultiAspectRatioInfinite(shuffle=False, is_infinite_loader=True)

    with pytest.raises(ValueError, match="incompatible.*scalar-offset distributor"):
        Dataset(config)

    config = _build_dataset_config(wdinfo_path, keys=["images"])
    config.distributor = ShardlistMultiAspectRatioInfinite(shuffle=False, is_infinite_loader=True)
    config.detshuffle = True
    config.no_replace_resumable_shuffle = True

    dataset = Dataset(config)

    assert [tar_sample.num_samples for tar_sample in dataset.wdinfo.tar_files] == [2, 3]


def test_dataset_preserves_hash_frozen_legacy_average_counts(tmp_path: Path) -> None:
    """A hash-bound exception must preserve the reference loader's floor-average estimates."""
    wdinfo_path = tmp_path / "legacy_filtered_shards.json"
    payload = {
        "root": "/tmp/root",
        "data_list": ["0.tar", "1.tar", "2.tar", "3.tar"],
        "total_key_count": 5,
        "chunk_size": 2,
    }
    wdinfo_path.write_text(json.dumps(payload), encoding="utf-8")
    digest = canonical_wdinfo_sha256(payload)

    with pytest.raises(ValueError, match="Cannot derive resume-compatible per-TAR counts"):
        Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))

    dataset = Dataset(
        _build_dataset_config(
            wdinfo_path,
            keys=["images"],
            expected_wdinfo_hash=digest,
            legacy_average_counts_hash=digest,
        )
    )

    expected_reference_counts = [payload["total_key_count"] // len(payload["data_list"])] * len(payload["data_list"])
    assert expected_reference_counts == [1, 1, 1, 1]
    assert [tar_sample.num_samples for tar_sample in dataset.wdinfo.tar_files] == expected_reference_counts
    assert dataset.wdinfo.total_key_count == 5
    assert dataset.wdinfo.chunk_size == 2


def test_dataset_rejects_legacy_average_counts_without_matching_frozen_hash(tmp_path: Path) -> None:
    """A legacy-average exception must be bound to the same frozen manifest body."""
    wdinfo_path = tmp_path / "legacy_unfrozen.json"
    payload = {
        "root": "/tmp/root",
        "data_list": ["0.tar", "1.tar"],
        "total_key_count": 1,
        "chunk_size": 1,
    }
    wdinfo_path.write_text(json.dumps(payload), encoding="utf-8")
    digest = canonical_wdinfo_sha256(payload)

    with pytest.raises(RuntimeError, match="require the same frozen content digest"):
        Dataset(
            _build_dataset_config(
                wdinfo_path,
                keys=["images"],
                expected_wdinfo_hash=digest,
                legacy_average_counts_hash="0" * 64,
            )
        )


def test_exact_per_tar_counts_supersede_legacy_average_marker(tmp_path: Path) -> None:
    """Regenerated exact metadata must bypass the frozen compatibility estimate."""
    wdinfo_path = tmp_path / "regenerated_exact.json"
    payload = {
        "root": "/tmp/root",
        "data_list": ["0.tar", "1.tar"],
        "data_list_key_count": [2, 3],
        "total_key_count": 5,
        "chunk_size": 3,
    }
    wdinfo_path.write_text(json.dumps(payload), encoding="utf-8")
    digest = canonical_wdinfo_sha256(payload)

    config = _build_dataset_config(
        wdinfo_path,
        keys=["images"],
        expected_wdinfo_hash=digest,
        legacy_average_counts_hash=digest,
    )
    config.distributor = NoReplaceShardlistBasic(shuffle=False, is_infinite_loader=True)
    dataset = Dataset(config)

    assert [tar_sample.num_samples for tar_sample in dataset.wdinfo.tar_files] == [2, 3]
    assert dataset.wdinfo.total_key_count == 5
    assert dataset.wdinfo.chunk_size == 3


def test_object_store_dataset_uses_easy_io_backend_for_tar_streaming(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tokenizer WebDataset should mirror main's easy_io-backed object-store path."""
    from cosmos_framework.data.tokenizer.visual import webdataset_runtime

    wdinfo_path = "metadata/wdinfo.json"
    fake_easy_io_backend = object()

    class FakeObjectStore:
        """Fake easy_io-backed ObjectStore without a client attribute."""

        def __init__(self, config_object_storage: ObjectStoreConfig) -> None:
            self.config_object_storage = config_object_storage
            self.easy_io_backend = fake_easy_io_backend

        def object_exists(self, key: str) -> bool:
            return key == wdinfo_path

        def load_object(self, key: str, type: str | None = None) -> dict[str, object]:
            assert key == wdinfo_path
            assert type == "json"
            return {
                "root": "s3://bucket/root",
                "data_list": ["000.tar"],
                "data_list_key_count": [7],
                "total_key_count": 7,
                "chunk_size": 7,
            }

    monkeypatch.setattr(webdataset_runtime, "ObjectStore", FakeObjectStore)

    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(
            enabled=True,
            credentials=str(tmp_path / "credential.secret"),
            bucket="bucket",
        ),
        wdinfo=[wdinfo_path],
        opts={"aspect_ratio": "1:1"},
        source="unit_test_source",
    )
    dataset = Dataset(
        DatasetConfig(
            keys=["images"],
            buffer_size=1,
            dataset_info=[dataset_info],
            distributor=ShardlistBasic(shuffle=False, is_infinite_loader=True),
            decoders=[],
            augmentation={},
        )
    )

    assert dataset.use_object_store is True
    assert dataset.easy_io_backend == {"dset: 0": fake_easy_io_backend}
    assert dataset.bucket == {"dset: 0": "bucket"}
    assert dataset.wdinfo.tar_files[0].root == "root"
    assert dataset.wdinfo.tar_files[0].num_samples == 7


def test_streaming_object_store_wraps_msc_ssl_runtime_error_for_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tokenizer streaming should retry MSC RuntimeError wrappers for transient SSL reads."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class FakeBackend:
        """Fake backend that exposes only the methods used by RetryingStream."""

        def size(self, filepath: str) -> int:
            assert filepath == "s3://bucket/root/video/000.tar"
            return 128

        def get(self, filepath: str) -> bytes:
            assert filepath == "s3://bucket/root/video/000.tar"
            raise RuntimeError(
                "Failed to GET object(s) at bucket/root/video/000.tar, error type: SSLError, "
                "error: [SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC] decryption failed"
            )

    class FakeRetryingStream:
        """Capture the backend passed into the shared RetryingStream constructor."""

        captured_backend = None

        def __init__(self, easy_io_backend: object, bucket: str, key: str) -> None:
            assert bucket == "bucket"
            assert key == "root/video/000.tar"
            FakeRetryingStream.captured_backend = easy_io_backend

    monkeypatch.setattr(iterators, "RetryingStream", FakeRetryingStream)

    gopen_s3(
        url=("root/video/000.tar", "dset: 0"),
        easy_io_backends={"dset: 0": FakeBackend()},
        s3_bucket_name={"dset: 0": "bucket"},
        streaming_download=True,
    )

    assert FakeRetryingStream.captured_backend is not None
    with pytest.raises(IOError, match="DECRYPTION_FAILED_OR_BAD_RECORD_MAC"):
        FakeRetryingStream.captured_backend.get(filepath="s3://bucket/root/video/000.tar")


def test_retryable_backend_rejects_unexpected_empty_read() -> None:
    """An empty positive object-store read must remain retryable instead of looking like EOF."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class EmptyBackend:
        def get(self, filepath: str) -> bytes:
            assert filepath == "s3://bucket/root/video/000.tar"
            return b""

    retryable_backend = iterators._RetryableRuntimeErrorBackend(EmptyBackend())

    with pytest.raises(IOError, match="Premature end of object-store stream"):
        retryable_backend.get(filepath="s3://bucket/root/video/000.tar")


def test_retryable_backend_rejects_exact_length_read_after_size_growth() -> None:
    """Fallback backends must detect size drift even when the requested byte count still succeeds."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class GrownObjectBackend:
        def __init__(self) -> None:
            self.size_calls = 0
            self.get_calls = 0

        def size(self, filepath: str) -> int:
            assert filepath == "s3://bucket/root/video/000.tar"
            self.size_calls += 1
            return 8 if self.size_calls == 1 else 12

        def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes:
            assert (filepath, offset, size) == ("s3://bucket/root/video/000.tar", 0, 4)
            self.get_calls += 1
            return b"abcd"

    backend = GrownObjectBackend()
    retryable_backend = iterators._RetryableRuntimeErrorBackend(backend)
    assert retryable_backend.size(filepath="s3://bucket/root/video/000.tar") == 8

    with pytest.raises(RuntimeError, match=r"Object identity changed.*cached_size=8, current_size=12"):
        retryable_backend.get(filepath="s3://bucket/root/video/000.tar", offset=0, size=4)
    assert backend.size_calls == 2
    assert backend.get_calls == 0


def test_retryable_backend_revalidates_empty_read_before_retry() -> None:
    """An empty response must expose object shrink immediately instead of consuming retry attempts."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class ShrunkObjectBackend:
        def __init__(self) -> None:
            self.size_calls = 0
            self.get_calls = 0

        def size(self, filepath: str) -> int:
            assert filepath == "s3://bucket/root/video/000.tar"
            self.size_calls += 1
            return 0 if self.size_calls == 3 else 8

        def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes:
            assert (filepath, offset, size) == ("s3://bucket/root/video/000.tar", 0, 4)
            self.get_calls += 1
            return b""

    backend = ShrunkObjectBackend()
    retryable_backend = iterators._RetryableRuntimeErrorBackend(backend)
    assert retryable_backend.size(filepath="s3://bucket/root/video/000.tar") == 8

    with pytest.raises(RuntimeError, match=r"Object identity changed.*cached_size=8, current_size=0"):
        retryable_backend.get(filepath="s3://bucket/root/video/000.tar", offset=0, size=4)
    assert backend.size_calls == 3
    assert backend.get_calls == 1


def test_msc_conditional_reader_pins_same_size_object_to_etag() -> None:
    """Production conditional ranges must carry the captured ETag on every request."""
    from cosmos_framework.data.tokenizer.visual import iterators

    response_body = io.BytesIO(b"abcd")

    class FakeS3Client:
        def __init__(self) -> None:
            self.requests: list[dict[str, object]] = []

        def get_object(self, **request: object) -> dict[str, io.BytesIO]:
            self.requests.append(request)
            return {"Body": response_body}

    class FakeProvider:
        def __init__(self) -> None:
            self._s3_client = FakeS3Client()

        def _prepend_base_path(self, path: str) -> str:
            return path

        def _translate_errors(
            self,
            func: Callable[[], bytes],
            *,
            bucket: str,
            key: str,
            **_kwargs: object,
        ) -> bytes:
            assert (bucket, key) == ("bucket", "root/video/000.tar")
            return func()

    provider = FakeProvider()

    class FakeStorageClient:
        class Delegate:
            _storage_provider = provider

        _delegate = Delegate()

    class FakeMSCBackend:
        _storage_client = FakeStorageClient()

        def _translate_filepath(self, filepath: str | os.PathLike[str]) -> str:
            return os.fspath(filepath).removeprefix("s3://")

    reader = iterators._MSCConditionalRangeReader(FakeMSCBackend())

    identity = iterators._ObjectIdentity(content_length=8, etag="etag-v1")
    assert reader.get("s3://bucket/root/video/000.tar", offset=0, size=4, identity=identity) == b"abcd"
    assert provider._s3_client.requests == [
        {
            "Bucket": "bucket",
            "Key": "root/video/000.tar",
            "IfMatch": "etag-v1",
            "Range": "bytes=0-3",
        }
    ]
    assert response_body.closed is True


@pytest.mark.parametrize("missing_attribute", ["_storage_client", "_translate_filepath"])
def test_msc_conditional_reader_rejects_missing_private_backend_interface(missing_attribute: str) -> None:
    """MSC refactors must fail at reader construction with an actionable error."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class FakeProvider:
        _s3_client = object()

        @staticmethod
        def _prepend_base_path(path: str) -> str:
            return path

        @staticmethod
        def _translate_errors(function: Callable[[], object], **_kwargs: object) -> object:
            return function()

    class FakeStorageClient:
        class Delegate:
            _storage_provider = FakeProvider()

        _delegate = Delegate()

    class FakeMSCBackend:
        _storage_client = FakeStorageClient()

        @staticmethod
        def _translate_filepath(filepath: str | os.PathLike[str]) -> str:
            return os.fspath(filepath)

    backend = FakeMSCBackend()
    delattr(FakeMSCBackend, missing_attribute)

    with pytest.raises(RuntimeError, match="pinned MSC S3-compatible conditional-range interface"):
        iterators._MSCConditionalRangeReader(backend)


def test_retryable_backend_preserves_argument_free_full_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A logical full read must stay range-free while using its cached size only for validation."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class FakeConditionalReader:
        def __init__(self) -> None:
            self.requests: list[tuple[int | None, int | None, str]] = []

        def get_identity(self, filepath: str | os.PathLike[str]) -> iterators._ObjectIdentity:
            assert os.fspath(filepath) == "s3://bucket/root/video/000.tar"
            return iterators._ObjectIdentity(content_length=8, etag="etag-v1")

        def get(
            self,
            filepath: str | os.PathLike[str],
            *,
            offset: int | None,
            size: int | None,
            identity: iterators._ObjectIdentity,
        ) -> bytes:
            assert os.fspath(filepath) == "s3://bucket/root/video/000.tar"
            self.requests.append((offset, size, identity.etag))
            return b"abcdefgh"

    conditional_reader = FakeConditionalReader()
    monkeypatch.setattr(iterators, "_build_conditional_range_reader", lambda _backend: conditional_reader)

    class FakeBackend:
        pass

    retryable_backend = iterators._RetryableRuntimeErrorBackend(FakeBackend())
    assert retryable_backend.size(filepath="s3://bucket/root/video/000.tar") == 8

    assert retryable_backend.get(filepath="s3://bucket/root/video/000.tar") == b"abcdefgh"
    assert conditional_reader.requests == [(None, None, "etag-v1")]


def test_msc_conditional_reader_preserves_open_ended_range() -> None:
    """An offset-only request must remain an open-ended conditional range."""
    from cosmos_framework.data.tokenizer.visual import iterators

    response_body = io.BytesIO(b"efgh")

    class FakeS3Client:
        def __init__(self) -> None:
            self.request: dict[str, object] | None = None

        def get_object(self, **request: object) -> dict[str, io.BytesIO]:
            self.request = request
            return {"Body": response_body}

    class FakeProvider:
        def __init__(self) -> None:
            self._s3_client = FakeS3Client()

        def _prepend_base_path(self, path: str) -> str:
            return path

        def _translate_errors(self, func: Callable[[], bytes], **_kwargs: object) -> bytes:
            return func()

    provider = FakeProvider()

    class FakeStorageClient:
        class Delegate:
            _storage_provider = provider

        _delegate = Delegate()

    class FakeMSCBackend:
        _storage_client = FakeStorageClient()

        def _translate_filepath(self, filepath: str | os.PathLike[str]) -> str:
            return os.fspath(filepath).removeprefix("s3://")

    reader = iterators._MSCConditionalRangeReader(FakeMSCBackend())

    identity = iterators._ObjectIdentity(content_length=8, etag="etag-v1")
    assert reader.get("s3://bucket/root/video/000.tar", offset=4, size=None, identity=identity) == b"efgh"
    assert provider._s3_client.request == {
        "Bucket": "bucket",
        "Key": "root/video/000.tar",
        "IfMatch": "etag-v1",
        "Range": "bytes=4-",
    }


def test_msc_conditional_reader_rejects_same_size_etag_replacement() -> None:
    """An object replacement must fail closed even when its content length is unchanged."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class ReplacedS3Client:
        def get_object(self, **request: object) -> dict[str, io.BytesIO]:
            assert request["IfMatch"] == "etag-v1"
            raise ClientError(
                {
                    "Error": {"Code": "PreconditionFailed", "Message": "ETag mismatch"},
                    "ResponseMetadata": {"HTTPStatusCode": 412},
                },
                "GetObject",
            )

    class FakeProvider:
        _s3_client = ReplacedS3Client()

        def _prepend_base_path(self, path: str) -> str:
            return path

        def _translate_errors(
            self,
            func: Callable[[], bytes],
            **_kwargs: object,
        ) -> bytes:
            try:
                return func()
            except ClientError as error:
                raise iterators.PreconditionFailedError("ETag mismatch") from error

    provider = FakeProvider()

    class FakeStorageClient:
        class Delegate:
            _storage_provider = provider

        _delegate = Delegate()

    class FakeMSCBackend:
        _storage_client = FakeStorageClient()

        def _translate_filepath(self, filepath: str | os.PathLike[str]) -> str:
            return os.fspath(filepath).removeprefix("s3://")

    reader = iterators._MSCConditionalRangeReader(FakeMSCBackend())
    identity = iterators._ObjectIdentity(content_length=8, etag="etag-v1")

    with pytest.raises(RuntimeError, match="Object ETag changed"):
        reader.get("s3://bucket/root/video/000.tar", offset=0, size=4, identity=identity)


def test_msc_identity_probe_uses_gcs_stored_length_when_content_range_is_absent() -> None:
    """A GCS range response may omit Content-Range while retaining strict generation metadata."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class FakeS3Client:
        @staticmethod
        def get_object(**_request: object) -> dict[str, object]:
            return {
                "Body": io.BytesIO(b"a"),
                "ContentLength": 1,
                "ETag": '"etag-v1"',
                "ResponseMetadata": {
                    "HTTPHeaders": {
                        "x-goog-generation": "101",
                        "x-goog-stored-content-length": "8",
                    }
                },
            }

    class FakeProvider:
        _s3_client = FakeS3Client()

        @staticmethod
        def _prepend_base_path(path: str) -> str:
            return path

        @staticmethod
        def _translate_errors(func: Callable[[], object], **_kwargs: object) -> object:
            return func()

    class FakeStorageClient:
        class Delegate:
            _storage_provider = FakeProvider()

        _delegate = Delegate()

    class FakeMSCBackend:
        _storage_client = FakeStorageClient()

        @staticmethod
        def _translate_filepath(filepath: str | os.PathLike[str]) -> str:
            return os.fspath(filepath).removeprefix("s3://")

    reader = iterators._MSCConditionalRangeReader(FakeMSCBackend())
    assert reader._probe_identity(bucket="bucket", key="root/video/000.tar") == iterators._ObjectIdentity(
        content_length=8,
        etag='"etag-v1"',
        version_id="101",
    )


def test_msc_identity_probe_rejects_conflicting_gcs_stored_length() -> None:
    """Conflicting total-length metadata must fail closed instead of selecting either value."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class FakeS3Client:
        @staticmethod
        def get_object(**_request: object) -> dict[str, object]:
            return {
                "Body": io.BytesIO(b"a"),
                "ContentRange": "bytes 0-0/8",
                "ETag": '"etag-v1"',
                "ResponseMetadata": {
                    "HTTPHeaders": {
                        "x-goog-generation": "101",
                        "x-goog-stored-content-length": "9",
                    }
                },
            }

    class FakeProvider:
        _s3_client = FakeS3Client()

        @staticmethod
        def _prepend_base_path(path: str) -> str:
            return path

        @staticmethod
        def _translate_errors(func: Callable[[], object], **_kwargs: object) -> object:
            return func()

    class FakeStorageClient:
        class Delegate:
            _storage_provider = FakeProvider()

        _delegate = Delegate()

    class FakeMSCBackend:
        _storage_client = FakeStorageClient()

        @staticmethod
        def _translate_filepath(filepath: str | os.PathLike[str]) -> str:
            return os.fspath(filepath).removeprefix("s3://")

    reader = iterators._MSCConditionalRangeReader(FakeMSCBackend())
    with pytest.raises(RuntimeError, match="conflicting total content lengths"):
        reader._probe_identity(bucket="bucket", key="root/video/000.tar")


def test_msc_new_stream_reuses_shared_pinned_generation(tmp_path: Path) -> None:
    """A later stream or resume process must address the first stream's persisted generation."""
    from cosmos_framework.data.tokenizer.visual import iterators
    from cosmos_framework.data.tokenizer.visual.object_identity import (
        OBJECT_IDENTITY_MANIFEST_ROOT_ENV,
        clear_process_object_identity_manifests,
    )

    class FakeBody(io.BytesIO):
        pass

    class FakeS3Client:
        def __init__(self) -> None:
            self.probe_calls = 0
            self.validation_calls = 0
            self.probe_bodies: list[FakeBody] = []
            self.get_requests: list[dict[str, object]] = []

        def get_object(self, **request: object) -> dict[str, object]:
            if request == {"Bucket": "bucket", "Key": "root/video/000.tar", "Range": "bytes=0-0"}:
                self.probe_calls += 1
                probe_body = FakeBody(b"a")
                self.probe_bodies.append(probe_body)
                return {
                    "Body": probe_body,
                    "ContentRange": "bytes 0-0/8",
                    "ETag": '"etag-v1"',
                    "ResponseMetadata": {"HTTPHeaders": {"x-goog-generation": "101"}},
                }
            if request == {
                "Bucket": "bucket",
                "Key": "root/video/000.tar",
                "Range": "bytes=0-0",
                "IfMatch": '"etag-v1"',
                "VersionId": "101",
            }:
                self.validation_calls += 1
                probe_body = FakeBody(b"a")
                self.probe_bodies.append(probe_body)
                return {
                    "Body": probe_body,
                    "ContentRange": "bytes 0-0/8",
                    "ETag": '"etag-v1"',
                    "ResponseMetadata": {"HTTPHeaders": {"x-goog-generation": "101"}},
                }
            self.get_requests.append(request)
            return {
                "Body": FakeBody(b"abcdefgh"),
            }

    class FakeProvider:
        def __init__(self) -> None:
            self._s3_client = FakeS3Client()

        def _prepend_base_path(self, path: str) -> str:
            return path

        def _translate_errors(self, func: Callable[[], object], **_kwargs: object) -> object:
            return func()

    provider = FakeProvider()

    class FakeStorageClient:
        class Delegate:
            _storage_provider = provider

        _delegate = Delegate()

    class FakeMSCBackend:
        _storage_client = FakeStorageClient()

        def _translate_filepath(self, filepath: str | os.PathLike[str]) -> str:
            return os.fspath(filepath).removeprefix("s3://")

    manifest_root = tmp_path / "object-identities"
    os.environ[OBJECT_IDENTITY_MANIFEST_ROOT_ENV] = str(manifest_root)
    clear_process_object_identity_manifests()
    first_reader = iterators._MSCConditionalRangeReader(FakeMSCBackend())
    first_identity = first_reader.get_identity("s3://bucket/root/video/000.tar")
    assert first_identity.version_id == "101"
    assert all(body.closed for body in provider._s3_client.probe_bodies)

    clear_process_object_identity_manifests()
    second_reader = iterators._MSCConditionalRangeReader(FakeMSCBackend())
    assert second_reader.get_identity("s3://bucket/root/video/000.tar") == first_identity
    assert provider._s3_client.probe_calls == 1
    assert provider._s3_client.validation_calls == 1

    def forbid_manifest_lookup(_object_path: str) -> object:
        raise AssertionError("Conditional ranges must reuse the stream-cached identity")

    assert second_reader.object_identity_manifest is not None
    second_reader.object_identity_manifest.get = forbid_manifest_lookup
    assert (
        second_reader.get("s3://bucket/root/video/000.tar", offset=None, size=None, identity=first_identity)
        == b"abcdefgh"
    )
    assert provider._s3_client.get_requests == [
        {
            "Bucket": "bucket",
            "Key": "root/video/000.tar",
            "IfMatch": '"etag-v1"',
            "VersionId": "101",
        }
    ]


def test_msc_identity_discovery_retries_before_pinning_unreadable_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient unversioned stale response must not poison the append-only manifest."""
    from cosmos_framework.data.tokenizer.visual import iterators
    from cosmos_framework.data.tokenizer.visual.object_identity import (
        OBJECT_IDENTITY_MANIFEST_ROOT_ENV,
        clear_process_object_identity_manifests,
    )

    class FakeBody(io.BytesIO):
        pass

    class FakeS3Client:
        def __init__(self) -> None:
            self.discovery_calls = 0

        @staticmethod
        def _response(*, etag: str, generation: str, content_length: int) -> dict[str, object]:
            return {
                "Body": FakeBody(b"a"),
                "ContentRange": f"bytes 0-0/{content_length}",
                "ETag": etag,
                "ResponseMetadata": {"HTTPHeaders": {"x-goog-generation": generation}},
            }

        def get_object(self, **request: object) -> dict[str, object]:
            if "VersionId" not in request:
                self.discovery_calls += 1
                if self.discovery_calls == 1:
                    return self._response(etag='"etag-stale"', generation="100", content_length=12)
                return self._response(etag='"etag-current"', generation="101", content_length=8)
            if request["VersionId"] == "100":
                raise FileNotFoundError("stale generation is no longer addressable")
            assert request["VersionId"] == "101"
            assert request["IfMatch"] == '"etag-current"'
            return self._response(etag='"etag-current"', generation="101", content_length=8)

    client = FakeS3Client()

    class FakeProvider:
        _s3_client = client

        @staticmethod
        def _prepend_base_path(path: str) -> str:
            return path

        @staticmethod
        def _translate_errors(func: Callable[[], object], **_kwargs: object) -> object:
            return func()

    class FakeStorageClient:
        class Delegate:
            _storage_provider = FakeProvider()

        _delegate = Delegate()

    class FakeMSCBackend:
        _storage_client = FakeStorageClient()

        @staticmethod
        def _translate_filepath(filepath: str | os.PathLike[str]) -> str:
            return os.fspath(filepath).removeprefix("s3://")

    monkeypatch.setenv(OBJECT_IDENTITY_MANIFEST_ROOT_ENV, str(tmp_path / "object-identities"))
    monkeypatch.setattr(iterators, "_sleep_before_object_store_retry", lambda _attempt: None)
    clear_process_object_identity_manifests()
    reader = iterators._MSCConditionalRangeReader(FakeMSCBackend())

    identity = reader.get_identity("s3://bucket/root/video/000.tar")

    assert identity == iterators._ObjectIdentity(content_length=8, etag='"etag-current"', version_id="101")
    assert client.discovery_calls == 2
    assert reader.object_identity_manifest is not None
    assert reader.object_identity_manifest.get("bucket/root/video/000.tar") == identity


def test_msc_finalized_manifest_rejects_unseen_path_before_head(tmp_path: Path) -> None:
    """A sealed fixed-work manifest must fail before resolving any unseen generation."""
    from cosmos_framework.data.tokenizer.visual import iterators
    from cosmos_framework.data.tokenizer.visual.object_identity import (
        OBJECT_IDENTITY_MANIFEST_ROOT_ENV,
        PinnedObjectIdentityManifest,
        clear_process_object_identity_manifests,
    )

    class FakeS3Client:
        def __init__(self) -> None:
            self.head_calls = 0

        def head_object(self, **_request: object) -> dict[str, object]:
            self.head_calls += 1
            return {
                "ContentLength": 8,
                "ETag": '"etag-v1"',
                "ResponseMetadata": {"HTTPHeaders": {"x-goog-generation": "101"}},
            }

    class FakeProvider:
        def __init__(self) -> None:
            self._s3_client = FakeS3Client()

        def _prepend_base_path(self, path: str) -> str:
            return path

        def _translate_errors(self, func: Callable[[], object], **_kwargs: object) -> object:
            return func()

    provider = FakeProvider()

    class FakeStorageClient:
        class Delegate:
            _storage_provider = provider

        _delegate = Delegate()

    class FakeMSCBackend:
        _storage_client = FakeStorageClient()

        def _translate_filepath(self, filepath: str | os.PathLike[str]) -> str:
            return os.fspath(filepath).removeprefix("s3://")

    manifest_root = tmp_path / "object-identities"
    os.environ[OBJECT_IDENTITY_MANIFEST_ROOT_ENV] = str(manifest_root)
    PinnedObjectIdentityManifest(manifest_root).finalize()
    clear_process_object_identity_manifests()
    reader = iterators._MSCConditionalRangeReader(FakeMSCBackend())

    with pytest.raises(RuntimeError, match="refusing to resolve a new generation"):
        reader.get_identity("s3://bucket/root/video/unseen.tar")

    assert provider._s3_client.head_calls == 0


def test_url_opener_cannot_skip_unseen_finalized_object(monkeypatch: pytest.MonkeyPatch) -> None:
    """A permissive WebDataset handler must not turn a sealed-prefix violation into a sample skip."""
    from cosmos_framework.data.tokenizer.visual import iterators
    from cosmos_framework.data.tokenizer.visual.object_identity import FinalizedObjectIdentityError

    tar_sample = TarSample(
        path="000001.tar",
        root="s3://bucket/source",
        keys=["media"],
        meta=DatasetInfo(object_store_config=ObjectStoreConfig(), wdinfo=[], opts={"aspect_ratio": "1:1"}),
        dset_id="dataset",
    )

    def fail_open(*_args: object, **_kwargs: object) -> object:
        raise FinalizedObjectIdentityError("sealed prefix violation")

    monkeypatch.setattr(iterators, "gopen", fail_open)
    handler_calls = 0

    def permissive_handler(_error: Exception) -> bool:
        nonlocal handler_calls
        handler_calls += 1
        return True

    with pytest.raises(FinalizedObjectIdentityError, match="sealed prefix violation"):
        list(url_opener([{"url": tar_sample}], handler=permissive_handler))

    assert handler_calls == 0


def test_streaming_object_store_retries_exact_range_after_overlong_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A malformed nonempty range response must not advance the validated stream offset."""
    from cosmos_framework.data.tokenizer.visual import iterators

    payload = b"abcdefgh"

    class TransientOverlongRangeBackend:
        def __init__(self) -> None:
            self.get_requests: list[tuple[int | None, int | None]] = []

        def size(self, filepath: str) -> int:
            assert filepath == "s3://bucket/root/video/000.tar"
            return len(payload)

        def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes:
            assert filepath == "s3://bucket/root/video/000.tar"
            self.get_requests.append((offset, size))
            if len(self.get_requests) == 1:
                return payload
            assert offset is not None and size is not None
            return payload[offset : offset + size]

    monkeypatch.setattr(UnbufferedRetryingStream, "_exponential_backoff_sleep", staticmethod(lambda _attempt: None))
    backend = TransientOverlongRangeBackend()
    retryable_backend = iterators._RetryableRuntimeErrorBackend(backend)
    stream = UnbufferedRetryingStream(retryable_backend, bucket="bucket", key="root/video/000.tar", retries=2)

    assert stream.read(4) == payload[:4]
    assert backend.get_requests == [(0, 4), (0, 4)]


def test_retryable_backend_rejects_short_cached_full_object_read() -> None:
    """A cached full-object read must return the validated number of bytes."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class ShortFullObjectBackend:
        def size(self, filepath: str) -> int:
            assert filepath == "s3://bucket/root/video/000.tar"
            return 8

        def get(self, filepath: str) -> bytes:
            assert filepath == "s3://bucket/root/video/000.tar"
            return b"short"

    retryable_backend = iterators._RetryableRuntimeErrorBackend(ShortFullObjectBackend())
    assert retryable_backend.size(filepath="s3://bucket/root/video/000.tar") == 8

    with pytest.raises(IOError, match="unexpected byte count"):
        retryable_backend.get(filepath="s3://bucket/root/video/000.tar")


def test_retryable_backend_fails_immediately_when_short_read_reveals_size_drift() -> None:
    """A short response plus changed metadata is object drift, not a retryable partial read."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class ChangedSizeShortReadBackend:
        def __init__(self) -> None:
            self.size_calls = 0
            self.get_calls = 0

        def size(self, filepath: str) -> int:
            assert filepath == "s3://bucket/root/video/000.tar"
            self.size_calls += 1
            return 8 if self.size_calls == 1 else 5

        def get(self, filepath: str) -> bytes:
            assert filepath == "s3://bucket/root/video/000.tar"
            self.get_calls += 1
            return b"short"

    backend = ChangedSizeShortReadBackend()
    retryable_backend = iterators._RetryableRuntimeErrorBackend(backend)
    assert retryable_backend.size(filepath="s3://bucket/root/video/000.tar") == 8

    with pytest.raises(RuntimeError, match=r"Object identity changed.*cached_size=8, current_size=5"):
        retryable_backend.get(filepath="s3://bucket/root/video/000.tar")
    assert backend.size_calls == 2
    assert backend.get_calls == 0


def test_streaming_object_store_retries_same_range_after_validated_416(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient 416 may retry only the identical range after size revalidation."""
    from cosmos_framework.data.tokenizer.visual import iterators

    payload = b"abcdefgh"

    class TransientInvalidRangeBackend:
        def __init__(self) -> None:
            self.size_calls = 0
            self.get_requests: list[tuple[int | None, int | None]] = []

        def size(self, filepath: str) -> int:
            assert filepath == "s3://bucket/root/video/000.tar"
            self.size_calls += 1
            return len(payload)

        def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes:
            assert filepath == "s3://bucket/root/video/000.tar"
            self.get_requests.append((offset, size))
            if len(self.get_requests) == 1:
                raise ClientError(
                    {
                        "Error": {"Code": "InvalidRange", "Message": "requested range not satisfiable"},
                        "ResponseMetadata": {"HTTPStatusCode": 416},
                    },
                    "GetObject",
                )
            assert offset is not None and size is not None
            return payload[offset : offset + size]

    monkeypatch.setattr(UnbufferedRetryingStream, "_exponential_backoff_sleep", staticmethod(lambda _attempt: None))
    backend = TransientInvalidRangeBackend()
    retryable_backend = iterators._RetryableRuntimeErrorBackend(backend)
    stream = UnbufferedRetryingStream(retryable_backend, bucket="bucket", key="root/video/000.tar", retries=2)

    assert stream.read(4) == payload[:4]
    assert backend.size_calls == 4
    assert backend.get_requests == [(0, 4), (0, 4)]


def test_streaming_object_store_rejects_416_retry_after_size_change() -> None:
    """A 416 with object-size drift must fail closed instead of mixing object versions."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class ChangedSizeBackend:
        def __init__(self) -> None:
            self.size_calls = 0

        def size(self, filepath: str) -> int:
            assert filepath == "s3://bucket/root/video/000.tar"
            self.size_calls += 1
            return 8 if self.size_calls == 1 else 9

        def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes:
            assert (filepath, offset, size) == ("s3://bucket/root/video/000.tar", 0, 4)
            raise ClientError(
                {
                    "Error": {"Code": "416", "Message": "requested range not satisfiable"},
                    "ResponseMetadata": {"HTTPStatusCode": 416},
                },
                "GetObject",
            )

    backend = ChangedSizeBackend()
    retryable_backend = iterators._RetryableRuntimeErrorBackend(backend)
    assert retryable_backend.size(filepath="s3://bucket/root/video/000.tar") == 8

    with pytest.raises(RuntimeError, match="Object identity changed"):
        retryable_backend.get(filepath="s3://bucket/root/video/000.tar", offset=0, size=4)
    assert backend.size_calls == 2


def test_streaming_object_store_bounds_persistent_unchanged_416_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A persistent 416 must retry exact bytes only up to the stream's fixed limit."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class PersistentInvalidRangeBackend:
        def __init__(self) -> None:
            self.size_calls = 0
            self.get_requests: list[tuple[int | None, int | None]] = []

        def size(self, filepath: str) -> int:
            assert filepath == "s3://bucket/root/video/000.tar"
            self.size_calls += 1
            return 8

        def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes:
            assert filepath == "s3://bucket/root/video/000.tar"
            self.get_requests.append((offset, size))
            raise ClientError(
                {
                    "Error": {"Code": "InvalidRange", "Message": "requested range not satisfiable"},
                    "ResponseMetadata": {"HTTPStatusCode": 416},
                },
                "GetObject",
            )

    monkeypatch.setattr(UnbufferedRetryingStream, "_exponential_backoff_sleep", staticmethod(lambda _attempt: None))
    backend = PersistentInvalidRangeBackend()
    retryable_backend = iterators._RetryableRuntimeErrorBackend(backend)
    stream = UnbufferedRetryingStream(retryable_backend, bucket="bucket", key="root/video/000.tar", retries=3)

    with pytest.raises(IOError, match="unchanged object identity"):
        stream.read(4)
    assert backend.size_calls == 7
    assert backend.get_requests == [(0, 4), (0, 4), (0, 4)]


def test_streaming_object_store_does_not_retry_non_416_client_error() -> None:
    """Authentication and other non-range client errors must preserve their original failure."""
    from cosmos_framework.data.tokenizer.visual import iterators

    access_denied = ClientError(
        {
            "Error": {"Code": "AccessDenied", "Message": "access denied"},
            "ResponseMetadata": {"HTTPStatusCode": 403},
        },
        "GetObject",
    )

    class AccessDeniedBackend:
        def size(self, filepath: str) -> int:
            assert filepath == "s3://bucket/root/video/000.tar"
            return 8

        def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes:
            assert (filepath, offset, size) == ("s3://bucket/root/video/000.tar", 0, 4)
            raise access_denied

    retryable_backend = iterators._RetryableRuntimeErrorBackend(AccessDeniedBackend())
    retryable_backend.size(filepath="s3://bucket/root/video/000.tar")

    with pytest.raises(ClientError) as error_info:
        retryable_backend.get(filepath="s3://bucket/root/video/000.tar", offset=0, size=4)
    assert error_info.value is access_denied


def test_object_store_retry_jitter_does_not_advance_training_python_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient I/O timing must not change later conversation or format sampling."""
    from cosmos_framework.data.tokenizer.visual import iterators

    sleep_intervals: list[float] = []
    monkeypatch.setattr(iterators.time, "sleep", sleep_intervals.append)
    training_rng_state = random.getstate()

    iterators._sleep_before_object_store_retry(0)

    assert random.getstate() == training_rng_state
    assert len(sleep_intervals) == 1
    assert 0.1 <= sleep_intervals[0] <= 1.1


def test_sample_key_retry_does_not_advance_training_python_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sample-index retries must use the same RNG-isolated backoff path."""
    from cosmos_framework.data.tokenizer.visual import iterators

    read_attempts = 0

    def _read_once_after_retry(key: str, easy_io_backend: object, s3_bucket_name: str) -> list[str]:
        nonlocal read_attempts
        del easy_io_backend
        assert (key, s3_bucket_name) == ("sample-keys.parquet", "bucket")
        read_attempts += 1
        if read_attempts == 1:
            raise IOError("transient")
        return ["sample-key"]

    monkeypatch.setattr(iterators, "_read_sample_keys_full_list", _read_once_after_retry)
    monkeypatch.setattr(iterators.time, "sleep", lambda _interval: None)
    training_rng_state = random.getstate()

    result = iterators.read_sample_keys_full_list(
        key="sample-keys.parquet",
        easy_io_backend=object(),
        s3_bucket_name="bucket",
        max_attempts=2,
    )

    assert result == ["sample-key"]
    assert random.getstate() == training_rng_state


def test_direct_object_store_read_retries_msc_ssl_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tokenizer direct object-store reads should retry MSC RuntimeError wrappers."""
    from cosmos_framework.data.tokenizer.visual import iterators

    class FakeBackend:
        """Fake backend that fails once with MSC's wrapped SSL RuntimeError."""

        def __init__(self) -> None:
            self.get_calls = 0

        def get(self, filepath: str) -> bytes:
            assert filepath == "s3://bucket/root/video/000.tar"
            self.get_calls += 1
            if self.get_calls == 1:
                raise RuntimeError(
                    "Failed to GET object(s) at bucket/root/video/000.tar, error type: SSLError, "
                    "error: [SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC] decryption failed"
                )
            return b"tar-bytes"

    monkeypatch.setattr(iterators.time, "sleep", lambda _: None)
    fake_backend = FakeBackend()

    stream = gopen_s3(
        url=("root/video/000.tar", "dset: 0"),
        easy_io_backends={"dset: 0": fake_backend},
        s3_bucket_name={"dset: 0": "bucket"},
        streaming_download=False,
    )

    assert stream.read() == b"tar-bytes"
    assert fake_backend.get_calls == 2


def test_dataset_reuses_parsed_wdinfo_cache_for_equivalent_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equivalent dataloaders should reuse expensive parsed wdinfo metadata."""
    from cosmos_framework.data.tokenizer.visual import webdataset_runtime

    wdinfo_path = tmp_path / "wdinfo.json"
    _write_wdinfo(wdinfo_path)
    real_json_load = webdataset_runtime.json.load
    load_count = 0

    def counting_json_load(*args: object, **kwargs: object) -> object:
        nonlocal load_count
        load_count += 1
        return real_json_load(*args, **kwargs)

    monkeypatch.setattr(webdataset_runtime.json, "load", counting_json_load)

    first = Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))
    second = Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))

    assert load_count == 1
    assert first.wdinfo.total_key_count == second.wdinfo.total_key_count == 8
    assert first.wdinfo.tar_files is not second.wdinfo.tar_files
    assert first.wdinfo.tar_files[0] is second.wdinfo.tar_files[0]

    first.wdinfo.tar_files.pop()

    assert len(first.wdinfo.tar_files) == 1
    assert len(second.wdinfo.tar_files) == 2


def test_dataset_wdinfo_cache_is_keyed_by_requested_data_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Datasets requesting different TAR members must not share wrong key metadata."""
    from cosmos_framework.data.tokenizer.visual import webdataset_runtime

    wdinfo_path = tmp_path / "wdinfo.json"
    _write_wdinfo(wdinfo_path)
    real_json_load = webdataset_runtime.json.load
    load_count = 0

    def counting_json_load(*args: object, **kwargs: object) -> object:
        nonlocal load_count
        load_count += 1
        return real_json_load(*args, **kwargs)

    monkeypatch.setattr(webdataset_runtime.json, "load", counting_json_load)

    image_dataset = Dataset(_build_dataset_config(wdinfo_path, keys=["images"]))
    video_dataset = Dataset(_build_dataset_config(wdinfo_path, keys=["video"]))

    assert load_count == 2
    assert image_dataset.wdinfo.tar_files[0].keys == ["images"]
    assert video_dataset.wdinfo.tar_files[0].keys == ["video"]


def test_dataset_wdinfo_cache_handles_missing_per_dataset_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing per-dataset keys should fall back to the requested dataset keys."""
    from cosmos_framework.data.tokenizer.visual import webdataset_runtime

    wdinfo_path = tmp_path / "wdinfo.json"
    _write_wdinfo(wdinfo_path)
    real_json_load = webdataset_runtime.json.load
    load_count = 0

    def counting_json_load(*args: object, **kwargs: object) -> object:
        nonlocal load_count
        load_count += 1
        return real_json_load(*args, **kwargs)

    monkeypatch.setattr(webdataset_runtime.json, "load", counting_json_load)

    first_config = _build_dataset_config(wdinfo_path, keys=["video"])
    second_config = _build_dataset_config(wdinfo_path, keys=["video"])
    first_config.dataset_info[0].per_dataset_keys = None
    second_config.dataset_info[0].per_dataset_keys = None

    first = Dataset(first_config)
    second = Dataset(second_config)

    assert load_count == 1
    assert first.wdinfo.tar_files[0].keys == ["video"]
    assert second.wdinfo.tar_files[0].keys == ["video"]


def test_dataset_wdinfo_cache_accepts_omegaconf_opts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OmegaConf opts should be normalized by value before cache lookup."""
    from cosmos_framework.data.tokenizer.visual import webdataset_runtime

    wdinfo_path = tmp_path / "wdinfo.json"
    _write_wdinfo(wdinfo_path)
    real_json_load = webdataset_runtime.json.load
    load_count = 0

    def counting_json_load(*args: object, **kwargs: object) -> object:
        nonlocal load_count
        load_count += 1
        return real_json_load(*args, **kwargs)

    monkeypatch.setattr(webdataset_runtime.json, "load", counting_json_load)

    first_config = _build_dataset_config(wdinfo_path, keys=["images"])
    second_config = _build_dataset_config(wdinfo_path, keys=["images"])
    first_config.dataset_info[0].opts = omegaconf.OmegaConf.create(
        {"aspect_ratio": "1:1", "nested": {"height": 256}, "streams": ["images"]}
    )
    second_config.dataset_info[0].opts = omegaconf.OmegaConf.create(
        {"aspect_ratio": "1:1", "nested": {"height": 256}, "streams": ["images"]}
    )

    first = Dataset(first_config)
    second = Dataset(second_config)

    assert load_count == 1
    assert first.wdinfo.total_key_count == second.wdinfo.total_key_count == 8


def test_local_shardlist_basic_infinite_resume_matches_continuous() -> None:
    """Local basic distributor should resume identically to uninterrupted iteration."""
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["WORKER"] = "0"
    os.environ["NUM_WORKERS"] = "4"

    urls = _build_basic_urls(13)
    skip_steps = 9
    take_steps = 7

    continuous = ShardlistBasic(shuffle=True, is_infinite_loader=True, repeat_url=True, shuffle_seed_offset=101)
    continuous.set_urls(urls)
    continuous.set_chunk_size(1)
    expected_paths = _collect_paths(continuous, skip_steps + take_steps)[skip_steps:]

    os.environ["WDS_START_INDEX"] = str(skip_steps * 4)
    resumed = ShardlistBasic(shuffle=True, is_infinite_loader=True, repeat_url=True, shuffle_seed_offset=101)
    resumed.set_urls(urls)
    resumed.set_chunk_size(1)
    resumed_paths = _collect_paths(resumed, take_steps)

    assert resumed_paths == expected_paths


def test_local_shardlist_basic_shuffle_seed_offset_decorrelates_streams() -> None:
    """Basic distributor seed offsets should deterministically change shard order."""
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["WORKER"] = "0"
    os.environ["NUM_WORKERS"] = "1"

    urls = _build_basic_urls(17)

    first = ShardlistBasic(shuffle=True, is_infinite_loader=True, repeat_url=True, shuffle_seed_offset=101)
    first.set_urls(urls)
    first.set_chunk_size(1)
    first_paths = _collect_paths(first, 12)

    repeated = ShardlistBasic(shuffle=True, is_infinite_loader=True, repeat_url=True, shuffle_seed_offset=101)
    repeated.set_urls(urls)
    repeated.set_chunk_size(1)
    repeated_paths = _collect_paths(repeated, 12)

    decorrelated = ShardlistBasic(shuffle=True, is_infinite_loader=True, repeat_url=True, shuffle_seed_offset=211)
    decorrelated.set_urls(urls)
    decorrelated.set_chunk_size(1)
    decorrelated_paths = _collect_paths(decorrelated, 12)

    assert repeated_paths == first_paths
    assert decorrelated_paths != first_paths


def test_local_shardlist_basic_resume_emits_intra_chunk_skip_metadata() -> None:
    """Local basic distributor should preserve intra-chunk offsets on resume."""
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["WORKER"] = "0"
    os.environ["NUM_WORKERS"] = "4"
    os.environ["WDS_START_INDEX"] = "17"

    distributor = ShardlistBasic(shuffle=False, is_infinite_loader=True, repeat_url=False)
    distributor.set_urls(_build_basic_urls(20))
    distributor.set_chunk_size(3)

    iterator = iter(distributor)
    first = next(iterator)
    second = next(iterator)

    assert first["url"].path == "basic_00004.tar"
    assert first["skip_samples"] == 2
    assert second["url"].path == "basic_00008.tar"
    assert "skip_samples" not in second


def test_local_multi_aspect_resume_emits_intra_chunk_skip_metadata() -> None:
    """Local multi-aspect distributor should preserve per-worker intra-chunk offsets."""
    urls = _generate_aspect_urls([10, 10, 10, 10, 10])
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["WORKER"] = "0"
    os.environ["NUM_WORKERS"] = "5"
    os.environ["WDS_START_INDEX"] = "17"

    distributor = ShardlistMultiAspectRatioInfinite(verbose=True, shuffle=False)
    distributor.set_urls(urls)
    distributor.set_chunk_size(3)

    iterator = iter(distributor)
    first = next(iterator)
    second = next(iterator)

    assert first["url"].path == "16:9_000000001.tar"
    assert first["skip_samples"] == 1
    assert second["url"].path == "16:9_000000002.tar"
    assert "skip_samples" not in second


def test_multi_aspect_worker_allocation_is_independent_of_url_order() -> None:
    """Aspect-to-worker assignment should not depend on first-seen URL order."""
    urls = list(reversed(_generate_aspect_urls([2, 3, 4])))
    distributor = ShardlistMultiAspectRatioInfinite(verbose=True, shuffle=False)

    url_aspect_split = distributor._split_urls_by_aspect_ratio(urls)
    aspect_worker_allocation = distributor._allocate_workers_to_aspects(
        url_aspect_split=url_aspect_split,
        num_workers_all=len(url_aspect_split),
    )

    assert [aspect_key for aspect_key, _worker_count in aspect_worker_allocation] == sorted(url_aspect_split)


def test_local_multi_aspect_resume_matches_continuous() -> None:
    """Local multi-aspect distributor should resume deterministically."""
    urls = _generate_weighted_urls({"source_a": 7, "source_b": 5})
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["WORKER"] = "0"
    os.environ["NUM_WORKERS"] = "2"

    skip_steps = 8
    take_steps = 6

    continuous = ShardlistMultiAspectRatioInfinite(verbose=True, shuffle=True)
    continuous.set_urls(urls)
    continuous.set_chunk_size(1)
    expected = _collect_source_path_pairs(continuous, skip_steps + take_steps)[skip_steps:]

    os.environ["WDS_START_INDEX"] = str(skip_steps * 2)
    resumed = ShardlistMultiAspectRatioInfinite(verbose=True, shuffle=True)
    resumed.set_urls(urls)
    resumed.set_chunk_size(1)
    actual = _collect_source_path_pairs(resumed, take_steps)

    assert actual == expected


def test_local_multi_aspect_weighted_resume_matches_continuous() -> None:
    """Local weighted multi-aspect distributor should resume deterministically."""
    urls = _generate_weighted_urls({"source_a": 4, "source_b": 3})
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["WORKER"] = "0"
    os.environ["NUM_WORKERS"] = "1"

    skip_steps = 11
    take_steps = 9
    weights = {"source_a": 0.8, "source_b": 0.2}

    continuous = ShardlistMultiAspectRatioInfinite(
        verbose=True,
        shuffle=True,
        data_weight_dict=weights,
        shuffle_seed_offset=101,
    )
    continuous.set_urls(urls)
    continuous.set_chunk_size(1)
    expected = _collect_source_path_pairs(continuous, skip_steps + take_steps)[skip_steps:]

    os.environ["WDS_START_INDEX"] = str(skip_steps)
    resumed = ShardlistMultiAspectRatioInfinite(
        verbose=True,
        shuffle=True,
        data_weight_dict=weights,
        shuffle_seed_offset=101,
    )
    resumed.set_urls(urls)
    resumed.set_chunk_size(1)
    actual = _collect_source_path_pairs(resumed, take_steps)

    assert actual == expected


def test_local_multi_aspect_shuffle_seed_offset_decorrelates_weighted_streams() -> None:
    """Multi-aspect weighted distributor seed offsets should decorrelate shared collections."""
    urls = _generate_weighted_urls({"source_a": 8, "source_b": 8})
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["WORKER"] = "0"
    os.environ["NUM_WORKERS"] = "1"
    weights = {"source_a": 1.0, "source_b": 1.0}

    first = ShardlistMultiAspectRatioInfinite(
        verbose=True,
        shuffle=True,
        data_weight_dict=weights,
        shuffle_seed_offset=101,
    )
    first.set_urls(urls)
    first.set_chunk_size(1)
    first_pairs = _collect_source_path_pairs(first, 20)

    repeated = ShardlistMultiAspectRatioInfinite(
        verbose=True,
        shuffle=True,
        data_weight_dict=weights,
        shuffle_seed_offset=101,
    )
    repeated.set_urls(urls)
    repeated.set_chunk_size(1)
    repeated_pairs = _collect_source_path_pairs(repeated, 20)

    decorrelated = ShardlistMultiAspectRatioInfinite(
        verbose=True,
        shuffle=True,
        data_weight_dict=weights,
        shuffle_seed_offset=211,
    )
    decorrelated.set_urls(urls)
    decorrelated.set_chunk_size(1)
    decorrelated_pairs = _collect_source_path_pairs(decorrelated, 20)

    assert repeated_pairs == first_pairs
    assert decorrelated_pairs != first_pairs


def test_local_multi_aspect_weighted_sampling_uses_sample_mass() -> None:
    """Weighted sampling should scale with ``sampling_rate * sample_count``.

    This guards the tokenizer-local distributor against treating
    ``sampling_rate`` as the full source probability by itself. Under the
    intended semantics, a tiny source with a large sampling rate should only
    match a large source when their effective masses are comparable.
    """
    urls = _generate_weighted_urls_with_sample_counts(
        {
            "large_source": [100],
            "tiny_but_boosted_source": [1],
        }
    )
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["WORKER"] = "0"
    os.environ["NUM_WORKERS"] = "1"

    distributor = ShardlistMultiAspectRatioInfinite(
        verbose=True,
        shuffle=False,
        data_weight_dict={
            "large_source": 1.0,
            "tiny_but_boosted_source": 100.0,
        },
    )
    distributor.set_urls(urls)
    distributor.set_chunk_size(1)

    pairs = _collect_source_path_pairs(distributor, 4000)
    large_count = sum(1 for source, _path in pairs if source == "large_source")
    boosted_count = sum(1 for source, _path in pairs if source == "tiny_but_boosted_source")

    large_ratio = large_count / len(pairs)
    boosted_ratio = boosted_count / len(pairs)

    assert large_ratio == pytest.approx(0.5, abs=0.06)
    assert boosted_ratio == pytest.approx(0.5, abs=0.06)


def test_tokenizer_runtime_parses_per_tar_sample_counts(tmp_path: Path) -> None:
    """Tokenizer-local runtime should preserve ``data_list_key_count`` in TarSample.num_samples."""
    wdinfo_path = tmp_path / "mock_wdinfo.json"
    wdinfo_path.write_text(
        """
{
  "root": "/tmp/mock_root",
  "data_list": ["part_000.tar", "part_001.tar"],
  "data_list_key_count": [7, 13],
  "total_key_count": 20,
  "chunk_size": 10
}
""".strip(),
        encoding="utf-8",
    )

    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(),
        wdinfo=[str(wdinfo_path)],
        opts={"aspect_ratio": "1:1"},
        source="unit_test_source",
    )
    dataset = Dataset(
        config=DatasetConfig(
            keys=["images"],
            buffer_size=1,
            dataset_info=[dataset_info],
            distributor=NoReplaceShardlistBasic(shuffle=False, is_infinite_loader=False),
            decoders=[],
            augmentation={},
        )
    )

    assert [tar_sample.num_samples for tar_sample in dataset.wdinfo.tar_files] == [7, 13]


def test_skip_known_corrupt_image_decoding_errors_returns_true_for_known_patterns() -> None:
    """Known corrupt image decode failures should be skipped."""
    exn = DecodingError(url="u", key="k", k="image.jpg", sample=None)
    exn.__cause__ = ValueError("broken data stream when reading image file")
    assert skip_known_corrupt_image_decoding_errors(exn) is True


def test_skip_known_corrupt_image_decoding_errors_reraises_unknown_patterns() -> None:
    """Unexpected decode failures should still raise."""
    exn = DecodingError(url="u", key="k", k="image.jpg", sample=None)
    exn.__cause__ = ValueError("some unrelated decoder issue")
    with pytest.raises(DecodingError):
        skip_known_corrupt_image_decoding_errors(exn)


def test_skip_known_corrupt_image_payload_errors_handles_nested_vqa_media() -> None:
    """Known PIL failures from nested VQA media should be skipped."""
    exn = OSError("image file is truncated (67 bytes not processed)")

    assert (
        skip_known_corrupt_image_payload_errors(
            exn,
            sample_url="s3://bucket/shard.tar",
            sample_key="sample-7",
            sample_field="_tokenizer_vqa_visuals[0]",
        )
        is True
    )


def test_skip_known_corrupt_image_payload_errors_reraises_unknown_errors() -> None:
    """Unexpected nested-media failures should remain fatal."""
    exn = ValueError("unexpected tensor layout")

    with pytest.raises(ValueError, match="unexpected tensor layout"):
        skip_known_corrupt_image_payload_errors(exn)


def test_skip_known_corrupt_object_store_tar_errors_returns_true_for_short_read() -> None:
    """Known object-store TAR short reads should be skipped."""
    exn = tarfile.ReadError("unexpected end of data @ <RetryingStream name='bucket/root/video/000.tar'>")

    assert skip_known_corrupt_object_store_tar_errors(exn) is True


@pytest.mark.parametrize(
    ("tar_path", "matched_member_count", "next_member_prefixes"),
    [
        ("datacomp1b_en_w208-shard-000001.tar", 1_825, (None, "208_00006825")),
        ("mint_en_w012-shard-000000.tar", 4_800, (None, "012_00004800")),
    ],
)
def test_skip_known_corrupt_object_store_tar_errors_accepts_verified_caption_tail_mismatch(
    tar_path: str,
    matched_member_count: int,
    next_member_prefixes: tuple[str | None, ...],
) -> None:
    """Only independently observed caption-only tails may be discarded."""
    exn = PairedTarMemberCountMismatchError(
        root="webdataset_image_v5/llava_ov_midtrain_85m_en",
        tar_path=tar_path,
        data_keys=("image", "captions_llava_ov"),
        matched_member_count=matched_member_count,
        missing_stream_indices=(0,),
        next_member_prefixes=next_member_prefixes,
    )

    assert skip_known_corrupt_object_store_tar_errors(exn) is True


def test_skip_known_corrupt_object_store_tar_errors_accepts_verified_leading_member_mismatch() -> None:
    """The independently verified mint image-only prefix may be realigned."""
    exn = PairedTarMemberKeyMismatchError(
        root="webdataset_image_v5/llava_ov_midtrain_85m_en",
        tar_path="mint_en_w016-shard-000001.tar",
        data_keys=("image", "captions_llava_ov"),
        matched_member_count=0,
        member_prefixes=("016_00004019", "016_00005000"),
    )

    assert skip_known_corrupt_object_store_tar_errors(exn) is True


def test_skip_known_corrupt_object_store_tar_errors_accepts_verified_fully_unaligned_shard() -> None:
    """The independently verified live_whisperx shard may be discarded as a unit."""
    exn = PairedTarMemberKeyMismatchError(
        root="vlm-db-exports/cosmos3_video_convrow/live_whisperx",
        tar_path="00013989.tar",
        data_keys=("texts", "media"),
        matched_member_count=0,
        member_prefixes=(
            "live_whisperx__5bfbe8a9-4788-4ed5-aed4-083e17ac6403",
            "live_whisperx__91ef6e2c-af2b-4f64-91ed-3a8a0dd04c7a",
        ),
    )

    assert skip_known_corrupt_object_store_tar_errors(exn) is True


def test_skip_known_corrupt_object_store_tar_errors_rejects_unverified_leading_member_mismatch() -> None:
    """Any change to the verified mint leading mismatch remains fatal."""
    exn = PairedTarMemberKeyMismatchError(
        root="webdataset_image_v5/llava_ov_midtrain_85m_en",
        tar_path="mint_en_w016-shard-000001.tar",
        data_keys=("image", "captions_llava_ov"),
        matched_member_count=1,
        member_prefixes=("016_00004019", "016_00005000"),
    )

    with pytest.raises(PairedTarMemberKeyMismatchError, match="misaligned member keys"):
        skip_known_corrupt_object_store_tar_errors(exn)


@pytest.mark.parametrize(
    ("tar_path", "matched_member_count", "next_member_prefixes"),
    [
        ("another.tar", 4_800, (None, "012_00004800")),
        ("mint_en_w012-shard-000000.tar", 4_799, (None, "012_00004800")),
        ("mint_en_w012-shard-000000.tar", 4_800, (None, "012_00004801")),
    ],
)
def test_skip_known_corrupt_object_store_tar_errors_rejects_unverified_paired_mismatch(
    tar_path: str,
    matched_member_count: int,
    next_member_prefixes: tuple[str | None, ...],
) -> None:
    """Any change to the observed paired-TAR signature must remain fatal."""
    exn = PairedTarMemberCountMismatchError(
        root="webdataset_image_v5/llava_ov_midtrain_85m_en",
        tar_path=tar_path,
        data_keys=("image", "captions_llava_ov"),
        matched_member_count=matched_member_count,
        missing_stream_indices=(0,),
        next_member_prefixes=next_member_prefixes,
    )

    with pytest.raises(PairedTarMemberCountMismatchError, match="different member counts"):
        skip_known_corrupt_object_store_tar_errors(exn)


def test_skip_known_corrupt_object_store_tar_errors_reraises_invalid_range() -> None:
    """Invalid byte ranges are operational failures and must fail closed."""
    exn = RuntimeError(
        "Failed to GET object(s) at bucket/root/video/000.tar. request_id: None, host_id: None, "
        "status_code: 416, error_type: ClientError @ <RetryingStream name='bucket/root/video/000.tar'>"
    )

    with pytest.raises(RuntimeError, match="status_code: 416"):
        skip_known_corrupt_object_store_tar_errors(exn)


def test_skip_known_corrupt_object_store_tar_errors_reraises_backend_eof_assertion() -> None:
    """Backend EOF assertions are operational failures and must fail closed."""
    exn = AssertionError(
        "Read size must be ≥ 1 or read offset must be < file size @ <RetryingStream name='bucket/root/video/000.tar'>"
    )

    with pytest.raises(AssertionError, match="Read size"):
        skip_known_corrupt_object_store_tar_errors(exn)


def test_skip_known_corrupt_object_store_tar_errors_reraises_operational_short_read() -> None:
    """Range inconsistency must win even when an outer message says truncated."""
    exn = tarfile.ReadError(
        "unexpected end of data after status_code: 416 @ <RetryingStream name='bucket/root/video/000.tar'>"
    )

    with pytest.raises(tarfile.ReadError, match="status_code: 416"):
        skip_known_corrupt_object_store_tar_errors(exn)


def test_skip_known_corrupt_object_store_tar_errors_reraises_unknown_patterns() -> None:
    """Unexpected TAR stream failures should still raise."""
    exn = RuntimeError("some unrelated stream issue")

    with pytest.raises(RuntimeError, match="unrelated"):
        skip_known_corrupt_object_store_tar_errors(exn)


def test_skip_known_corrupt_object_store_tar_errors_reraises_backend_assertion_without_stream() -> None:
    """Backend assertions without object-store stream context should still raise."""
    exn = AssertionError("Read size must be ≥ 1 or read offset must be < file size")

    with pytest.raises(AssertionError, match="Read size"):
        skip_known_corrupt_object_store_tar_errors(exn)


def test_local_url_opener_opens_all_data_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Local url opener should expand all data-key streams for one tar sample."""
    dataset_info = DatasetInfo(object_store_config=ObjectStoreConfig(), wdinfo=[], opts={"aspect_ratio": "1:1"})
    tar_sample = TarSample(
        path="part_000000.tar",
        root="root",
        keys=["images", "meta/data"],
        meta=dataset_info,
        dset_id="dataset_a",
    )

    opened_urls: list[tuple[str, str]] = []

    def fake_gopen(url: tuple[str, str], **_: object) -> tuple[str, str]:
        opened_urls.append(url)
        return url

    monkeypatch.setattr("cosmos_framework.data.tokenizer.visual.iterators.gopen", fake_gopen)

    result = list(url_opener([{"url": tar_sample}]))

    assert opened_urls == [
        ("root/images/part_000000.tar", "dataset_a"),
        ("root/meta/data/part_000000.tar", "dataset_a"),
    ]
    assert result[0]["stream"] == opened_urls


def test_local_tar_file_expander_skips_known_corrupt_object_store_tar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tar expander should drop one known corrupt object-store source and continue."""
    dataset_info = DatasetInfo(object_store_config=ObjectStoreConfig(), wdinfo=[], opts={"aspect_ratio": "1:1"})
    tar_sample = TarSample(
        path="part_000000.tar",
        root="root",
        keys=["video"],
        meta=dataset_info,
        dset_id="dataset_a",
    )

    def fake_tar_file_iterator(stream: str, **_: object) -> Iterator[dict[str, bytes | str]]:
        assert stream == "stream_a"
        raise tarfile.ReadError("unexpected end of data @ <RetryingStream name='bucket/root/video/000.tar'>")
        yield {"fname": "sample.json", "data": b"a"}

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.iterators.tar_file_iterator",
        fake_tar_file_iterator,
    )

    result = list(
        tar_file_expander(
            [{"url": tar_sample, "stream": ["stream_a"]}],
            handler=skip_known_corrupt_object_store_tar_errors,
        )
    )

    assert result == []


def test_multi_stream_tar_file_expander_escalates_member_error_to_source_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A paired-stream member error must not continue with misaligned rows."""
    from webdataset.handlers import reraise_exception

    dataset_info = DatasetInfo(object_store_config=ObjectStoreConfig(), wdinfo=[], opts={"aspect_ratio": "1:1"})
    tar_sample = TarSample(
        path="part_000000.tar",
        root="root",
        keys=["texts", "media"],
        meta=dataset_info,
        dset_id="dataset_a",
    )
    inner_handlers: dict[str, object] = {}

    def fake_tar_file_iterator(
        stream: str,
        *,
        handler: Callable[[Exception], bool],
        **_: object,
    ) -> Iterator[dict[str, bytes | str]]:
        inner_handlers[stream] = handler
        yield {"fname": "sample_0.json", "data": stream.encode()}
        if stream == "stream_texts":
            error = tarfile.ReadError("unexpected end of data @ <RetryingStream name='bucket/root/texts/000.tar'>")
            if handler(error):
                yield {"fname": "sample_2.json", "data": b"misaligned"}
        else:
            yield {"fname": "sample_1.json", "data": b"would-be-misaligned"}

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.iterators.tar_file_iterator",
        fake_tar_file_iterator,
    )

    result = list(
        tar_file_expander(
            [{"url": tar_sample, "stream": ["stream_texts", "stream_media"]}],
            handler=skip_known_corrupt_object_store_tar_errors,
        )
    )

    assert inner_handlers == {"stream_texts": reraise_exception, "stream_media": reraise_exception}
    assert [sample["fname"] for sample in result] == ["sample_0.texts.json", "sample_0.media.json"]


def test_multi_stream_tar_file_expander_discards_only_verified_mint_caption_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The observed mint shard retains all aligned pairs and drops only its caption-only tail."""
    dataset_info = DatasetInfo(object_store_config=ObjectStoreConfig(), wdinfo=[], opts={"aspect_ratio": "1:1"})
    tar_sample = TarSample(
        path="mint_en_w012-shard-000000.tar",
        root="webdataset_image_v5/llava_ov_midtrain_85m_en",
        keys=["image", "captions_llava_ov"],
        meta=dataset_info,
        dset_id="dataset_a",
    )

    def fake_tar_file_iterator(stream: str, **_: object) -> Iterator[dict[str, bytes | str]]:
        member_count = 4_800 if stream == "stream_image" else 4_801
        return iter(
            {
                "fname": f"012_{member_index:08d}.jpg" if stream == "stream_image" else f"012_{member_index:08d}.json",
                "data": stream.encode(),
            }
            for member_index in range(member_count)
        )

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.iterators.tar_file_iterator",
        fake_tar_file_iterator,
    )

    result = list(
        tar_file_expander(
            [{"url": tar_sample, "stream": ["stream_image", "stream_caption"]}],
            handler=skip_known_corrupt_object_store_tar_errors,
        )
    )

    assert len(result) == 2 * 4_800
    assert result[-2]["fname"] == "012_00004799.image.jpg"
    assert result[-1]["fname"] == "012_00004799.captions_llava_ov.json"


def test_multi_stream_tar_file_expander_realigns_only_verified_mint_image_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The observed mint shard discards 981 image-only members and retains all 1,000 aligned pairs."""
    dataset_info = DatasetInfo(object_store_config=ObjectStoreConfig(), wdinfo=[], opts={"aspect_ratio": "1:1"})
    tar_sample = TarSample(
        path="mint_en_w016-shard-000001.tar",
        root="webdataset_image_v5/llava_ov_midtrain_85m_en",
        keys=["image", "captions_llava_ov"],
        meta=dataset_info,
        dset_id="dataset_a",
    )

    def fake_tar_file_iterator(stream: str, **_: object) -> Iterator[dict[str, bytes | str]]:
        member_range = range(4_019, 6_000) if stream == "stream_image" else range(5_000, 6_000)
        suffix = "jpg" if stream == "stream_image" else "json"
        return iter(
            {"fname": f"016_{member_index:08d}.{suffix}", "data": stream.encode()} for member_index in member_range
        )

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.iterators.tar_file_iterator",
        fake_tar_file_iterator,
    )

    result = list(
        tar_file_expander(
            [{"url": tar_sample, "stream": ["stream_image", "stream_caption"]}],
            handler=skip_known_corrupt_object_store_tar_errors,
        )
    )

    assert len(result) == 2_000
    assert result[0]["fname"] == "016_00005000.image.jpg"
    assert result[1]["fname"] == "016_00005000.captions_llava_ov.json"
    assert result[-2]["fname"] == "016_00005999.image.jpg"
    assert result[-1]["fname"] == "016_00005999.captions_llava_ov.json"


def test_multi_stream_tar_file_expander_discards_only_verified_fully_unaligned_shard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frozen shard with disjoint text and media keys must emit no false pairs."""
    dataset_info = DatasetInfo(object_store_config=ObjectStoreConfig(), wdinfo=[], opts={"aspect_ratio": "1:1"})
    tar_sample = TarSample(
        path="00013989.tar",
        root="vlm-db-exports/cosmos3_video_convrow/live_whisperx",
        keys=["texts", "media"],
        meta=dataset_info,
        dset_id="dataset_a",
    )
    sample_prefixes = {
        "stream_texts": [
            "live_whisperx__5bfbe8a9-4788-4ed5-aed4-083e17ac6403",
            "live_whisperx__f0292689-6966-4dab-a2bd-732d3cd4c9b4",
        ],
        "stream_media": [
            "live_whisperx__91ef6e2c-af2b-4f64-91ed-3a8a0dd04c7a",
            "live_whisperx__0f1aa9f1-7fc3-40f6-b98a-515deb75c1a3",
        ],
    }

    def fake_tar_file_iterator(stream: str, **_: object) -> Iterator[dict[str, bytes | str]]:
        suffix = "json" if stream == "stream_texts" else "pkl"
        return iter(
            {"fname": f"{sample_prefix}.{suffix}", "data": stream.encode()} for sample_prefix in sample_prefixes[stream]
        )

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.iterators.tar_file_iterator",
        fake_tar_file_iterator,
    )

    result = list(
        tar_file_expander(
            [{"url": tar_sample, "stream": ["stream_texts", "stream_media"]}],
            handler=skip_known_corrupt_object_store_tar_errors,
        )
    )

    assert result == []


def test_multi_stream_tar_file_expander_rejects_changed_fully_unaligned_shard_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any change to the audited live_whisperx identity must remain fatal."""
    dataset_info = DatasetInfo(object_store_config=ObjectStoreConfig(), wdinfo=[], opts={"aspect_ratio": "1:1"})
    tar_sample = TarSample(
        path="00013989.tar",
        root="vlm-db-exports/cosmos3_video_convrow/live_whisperx",
        keys=["texts", "media"],
        meta=dataset_info,
        dset_id="dataset_a",
    )
    samples_by_stream = {
        "stream_texts": ["live_whisperx__changed.json"],
        "stream_media": ["live_whisperx__91ef6e2c-af2b-4f64-91ed-3a8a0dd04c7a.pkl"],
    }

    def fake_tar_file_iterator(stream: str, **_: object) -> Iterator[dict[str, bytes | str]]:
        return iter({"fname": fname, "data": stream.encode()} for fname in samples_by_stream[stream])

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.iterators.tar_file_iterator",
        fake_tar_file_iterator,
    )

    with pytest.raises(PairedTarMemberKeyMismatchError, match="misaligned member keys"):
        list(
            tar_file_expander(
                [{"url": tar_sample, "stream": ["stream_texts", "stream_media"]}],
                handler=skip_known_corrupt_object_store_tar_errors,
            )
        )


@pytest.mark.parametrize(
    ("samples_by_stream", "error_pattern"),
    [
        (
            {
                "stream_texts": ["sample_0.json", "sample_2.json"],
                "stream_media": ["sample_0.json", "sample_1.json"],
            },
            "misaligned member keys",
        ),
        (
            {
                "stream_texts": ["sample_0.json", "sample_1.json"],
                "stream_media": ["sample_0.json"],
            },
            "different member counts",
        ),
    ],
)
def test_multi_stream_tar_file_expander_fails_closed_on_alignment_errors(
    monkeypatch: pytest.MonkeyPatch,
    samples_by_stream: dict[str, list[str]],
    error_pattern: str,
) -> None:
    """Clean missing members and unequal EOF must not emit a partial pair."""
    dataset_info = DatasetInfo(object_store_config=ObjectStoreConfig(), wdinfo=[], opts={"aspect_ratio": "1:1"})
    tar_sample = TarSample(
        path="part_000000.tar",
        root="root",
        keys=["texts", "media"],
        meta=dataset_info,
        dset_id="dataset_a",
    )

    def fake_tar_file_iterator(stream: str, **_: object) -> Iterator[dict[str, bytes | str]]:
        return iter({"fname": fname, "data": stream.encode()} for fname in samples_by_stream[stream])

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.iterators.tar_file_iterator",
        fake_tar_file_iterator,
    )
    expanded = tar_file_expander(
        [{"url": tar_sample, "stream": ["stream_texts", "stream_media"]}],
    )

    assert next(expanded)["fname"] == "sample_0.texts.json"
    assert next(expanded)["fname"] == "sample_0.media.json"
    with pytest.raises(ValueError, match=error_pattern):
        next(expanded)


def test_local_tar_file_expander_labels_stream_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Local tar expander should append per-key names without changing key order."""
    dataset_info = DatasetInfo(object_store_config=ObjectStoreConfig(), wdinfo=[], opts={"aspect_ratio": "1:1"})
    tar_sample = TarSample(
        path="part_000000.tar",
        root="root",
        keys=["images", "meta/data"],
        meta=dataset_info,
        dset_id="dataset_a",
    )

    sample_by_stream = {
        "stream_a": [{"fname": "sample.json", "data": b"a"}],
        "stream_b": [{"fname": "sample.json", "data": b"b"}],
    }

    def fake_tar_file_iterator(stream: str, **_: object) -> Iterator[dict[str, bytes | str]]:
        return iter(sample_by_stream[stream])

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.iterators.tar_file_iterator",
        fake_tar_file_iterator,
    )

    result = list(
        tar_file_expander(
            [{"url": tar_sample, "stream": ["stream_a", "stream_b"]}],
        )
    )

    assert [sample["fname"] for sample in result] == [
        "sample.images.json",
        "sample.meta_data.json",
    ]
    assert all(sample["__url__"] == tar_sample for sample in result)

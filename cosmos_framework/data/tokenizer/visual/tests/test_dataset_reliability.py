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

"""Focused regression tests for tokenizer dataset reliability."""

from __future__ import annotations

import io
import tarfile
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
import webdataset as wds

from cosmos_framework.configs.core.config import ObjectStoreConfig
from cosmos_framework.data.tokenizer.visual.distributors import (
    NoReplaceSampleInfo,
    NoReplaceShardlistBasic,
)
from cosmos_framework.data.tokenizer.visual.webdataset import (
    WebDatasetConfig,
    _resolve_pipeline_reliability,
    create_webdataset_pipeline,
)
from cosmos_framework.data.tokenizer.visual.webdataset_runtime import (
    resumable_no_replace_sample_shuffle,
)
from cosmos_framework.data.webdataset.schema import DatasetInfo, TarSample

pytestmark = [pytest.mark.L0]


def _build_urls(count: int) -> list[TarSample]:
    """Return a deterministic synthetic TAR manifest."""
    dataset_info = DatasetInfo(
        object_store_config=ObjectStoreConfig(),
        wdinfo=[],
        source="unit_test",
    )
    return [
        TarSample(
            path=f"{index:02d}.tar",
            root="/tmp",
            keys=[],
            meta=dataset_info,
            dset_id="unit_test",
            num_samples=1,
        )
        for index in range(count)
    ]


def _write_single_sample_tar(tar_path: Path) -> None:
    """Write one valid text sample to a WebDataset TAR."""
    payload = b"valid"
    with tarfile.open(tar_path, "w") as archive:
        member = tarfile.TarInfo("000000.txt")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))


@pytest.mark.parametrize(
    ("split_by_node", "split_by_worker", "expected_indices"),
    [
        (True, True, [3, 7, 11, 15]),
        (True, False, [1, 3, 5, 7, 9, 11, 13, 15]),
        (False, True, [1, 3, 5, 7, 9, 11, 13, 15]),
        (False, False, list(range(16))),
    ],
)
def test_no_replace_shard_flags_are_independent(
    split_by_node: bool,
    split_by_worker: bool,
    expected_indices: list[int],
) -> None:
    """Each split flag should control only its corresponding topology axis."""
    urls = _build_urls(16)
    distributor = NoReplaceShardlistBasic(
        split_by_node=split_by_node,
        split_by_worker=split_by_worker,
        shuffle=False,
    )

    sharded_urls = distributor._shard_epoch_urls(
        urls,
        rank=1,
        world_size=2,
        worker_id=1,
        num_workers=2,
    )

    assert [int(url.path.removesuffix(".tar")) for url in sharded_urls] == expected_indices


def test_webdataset_reliability_defaults_follow_iteration_mode() -> None:
    """Finite evaluation should fail closed without changing resampled training semantics."""
    finite_handler, finite_empty_check = _resolve_pipeline_reliability(WebDatasetConfig(resampled=False))
    resampled_handler, resampled_empty_check = _resolve_pipeline_reliability(WebDatasetConfig(resampled=True))

    error = RuntimeError("broken sample")
    with pytest.raises(RuntimeError, match="broken sample"):
        finite_handler(error)
    assert finite_empty_check is False
    with pytest.warns(UserWarning, match="broken sample"):
        assert resampled_handler(error) is True
    assert resampled_empty_check is False


def test_webdataset_reliability_allows_explicit_finite_skip_policy() -> None:
    """A caller may intentionally retain skip-on-error behavior for a finite dataset."""
    handler, empty_check = _resolve_pipeline_reliability(
        WebDatasetConfig(resampled=False, fail_on_error=False, empty_check=False)
    )

    with pytest.warns(UserWarning, match="known corrupt sample"):
        assert handler(RuntimeError("known corrupt sample")) is True
    assert empty_check is False


def test_resampled_pipeline_rejects_fixed_expiry_presigned_urls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An unbounded pipeline must not rely on URLs that expire mid-run."""
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.webdataset.parse_data_dir",
        lambda *_args, **_kwargs: ["https://object-store.example/shard.tar?X-Amz-Signature=abc&X-Amz-Expires=86400"],
    )

    with pytest.raises(ValueError, match="fixed-expiry presigned shard URLs"):
        create_webdataset_pipeline(
            data_dir="s3://bucket/shard.tar",
            process_fn=lambda sample: sample,
            config=WebDatasetConfig(resampled=True, cache_dir=str(tmp_path)),
        )


@pytest.mark.parametrize("worker_info", [(1, 2, 0, 1), (0, 1, 1, 2)])
def test_finite_webdataset_allows_empty_rank_or_worker_partition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    worker_info: tuple[int, int, int, int],
) -> None:
    """A rank or worker with no assigned shard is a valid finite partition."""
    tar_path = tmp_path / "one-shard.tar"
    _write_single_sample_tar(tar_path)

    monkeypatch.setattr(wds.utils, "pytorch_worker_info", lambda *_args, **_kwargs: worker_info)
    pipeline = create_webdataset_pipeline(
        data_dir=str(tar_path),
        process_fn=lambda sample: sample,
        config=WebDatasetConfig(
            resampled=False,
            shardshuffle=False,
            shuffle_size=0,
            cache_size=0,
            cache_dir=str(tmp_path),
        ),
    )

    assert list(pipeline) == []


def test_finite_webdataset_still_propagates_processing_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Disabling local empty checks must not weaken fail-closed evaluation."""
    tar_path = tmp_path / "one-shard.tar"
    _write_single_sample_tar(tar_path)
    monkeypatch.setattr(wds.utils, "pytorch_worker_info", lambda *_args, **_kwargs: (0, 1, 0, 1))

    def fail_processing(_sample: dict[str, object]) -> dict[str, object]:
        raise RuntimeError("processing failed")

    pipeline = create_webdataset_pipeline(
        data_dir=str(tar_path),
        process_fn=fail_processing,
        config=WebDatasetConfig(
            resampled=False,
            shardshuffle=False,
            shuffle_size=0,
            cache_size=0,
            cache_dir=str(tmp_path),
        ),
    )

    with pytest.raises(RuntimeError, match="processing failed"):
        list(pipeline)


def test_webdataset_rejects_glob_with_no_global_shards(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fail before partitioning when the global shard manifest is empty."""
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.webdataset.parse_data_dir",
        lambda *_args, **_kwargs: [],
    )

    with pytest.raises(ValueError, match="No WebDataset shards resolved"):
        create_webdataset_pipeline(
            data_dir="/missing/*.tar",
            process_fn=lambda sample: sample,
            config=WebDatasetConfig(resampled=False, cache_dir=str(tmp_path)),
        )


def _build_shuffle_samples(count: int) -> list[dict[str, object]]:
    """Return raw samples carrying the exact-resume metadata required by the shuffle."""
    urls = _build_urls(count)
    samples: list[dict[str, object]] = []
    for index, url in enumerate(urls):
        sample_meta = NoReplaceSampleInfo(
            dataset_name="unit_test",
            sample_epoch=0,
            sample_index=index + 1,
            sample_resume_anchor_epoch=0,
            sample_resume_anchor_index=0,
            sample_resume_anchor_sample_offset=0,
            sample_resume_offset=0,
            sample_topology_fingerprint="fingerprint",
        )
        samples.append(
            {
                "__key__": str(index),
                "__url__": url.__class__(
                    path=url.path,
                    root=url.root,
                    keys=url.keys,
                    meta=url.meta,
                    dset_id=url.dset_id,
                    num_samples=url.num_samples,
                    sample_meta=sample_meta,
                ),
            }
        )
    return samples


def test_resumable_shuffle_closes_normal_generator_without_worker_leak() -> None:
    """Closing early must not leave a blocked read of a normal generator."""
    second_window_started = threading.Event()
    release_second_window = threading.Event()
    upstream_closed = threading.Event()

    def build_blocking_generator() -> Iterator[dict[str, object]]:
        try:
            yield from _build_shuffle_samples(2)
            second_window_started.set()
            if not release_second_window.wait(timeout=5):
                raise TimeoutError("Test did not release the blocked upstream generator.")
        finally:
            upstream_closed.set()

    existing_workers = {
        thread.ident for thread in threading.enumerate() if thread.name.startswith("no-replace-shuffle")
    }
    shuffled = resumable_no_replace_sample_shuffle(build_blocking_generator(), buffer_size=2, seed=17)

    try:
        next(shuffled)
        active_workers = [
            thread
            for thread in threading.enumerate()
            if thread.name.startswith("no-replace-shuffle") and thread.ident not in existing_workers
        ]
        assert active_workers == []
        assert not second_window_started.is_set()
        shuffled.close()

        assert upstream_closed.wait(timeout=1)
        leaked_workers = [
            thread
            for thread in threading.enumerate()
            if thread.name.startswith("no-replace-shuffle") and thread.ident not in existing_workers
        ]
        assert leaked_workers == []
    finally:
        release_second_window.set()
        shuffled.close()


def test_coco_retrieval_evaluation_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """COCO retrieval must propagate shard, decode, and processing failures."""
    from cosmos_framework.data.tokenizer.visual import coco_retrieval

    observed_handlers: list[object] = []

    class FakeWebDataset(torch.utils.data.IterableDataset):
        def __init__(self, *_args: object, **kwargs: object) -> None:
            super().__init__()
            observed_handlers.append(kwargs["handler"])
            assert kwargs["empty_check"] is False
            assert kwargs["resampled"] is False

        def decode(self, *_args: object, **kwargs: object) -> "FakeWebDataset":
            observed_handlers.append(kwargs["handler"])
            return self

        def map(self, *_args: object, **kwargs: object) -> "FakeWebDataset":
            observed_handlers.append(kwargs["handler"])
            return self

        def __iter__(self) -> Iterator[dict[str, object]]:
            return iter(())

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.webdataset.parse_data_dir",
        lambda *_args, **_kwargs: ["dummy.tar"],
    )
    monkeypatch.setattr(coco_retrieval, "coco_retrieval_process_fn", lambda **_kwargs: lambda sample: sample)
    monkeypatch.setattr(coco_retrieval.wds, "WebDataset", FakeWebDataset)

    coco_retrieval.get_coco_retrieval_dataloader(data_dir="dummy", batch_size=1, num_workers=0)

    assert observed_handlers == [wds.reraise_exception] * 3


def test_coco_retrieval_rejects_glob_with_no_global_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    """COCO evaluation should fail before splitting an empty global manifest."""
    from cosmos_framework.data.tokenizer.visual import coco_retrieval

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.webdataset.parse_data_dir",
        lambda *_args, **_kwargs: [],
    )

    with pytest.raises(ValueError, match="No WebDataset shards resolved"):
        coco_retrieval.get_coco_retrieval_dataloader(data_dir="/missing/*.tar", batch_size=1, num_workers=0)

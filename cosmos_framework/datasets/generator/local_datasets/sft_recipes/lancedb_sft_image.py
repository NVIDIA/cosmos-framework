# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""LanceDB-backed SFT *image* dataset with batched image reads and exact resume.

An alternative to ``lance_sft_image``. Row sharding, caption selection, decoding,
cropping and tokenization are the same; what differs is where the image bytes come
from. ``lance_sft_image`` downloads one tar member per thread. Here the images are a
LanceDB blob column, and each thread reads the images of a whole batch concurrently.

The table has the ``lance_sft_image`` columns (``uuid``, the caption columns and an
optional ``sample_weight``) plus one blob column::

    import lancedb
    import pyarrow as pa

    schema = pa.schema(
        [pa.field("uuid", pa.string()), pa.field("caption_dense", pa.string()), lancedb.blob("image")]
    )
    db = lancedb.connect("s3://bucket/sft", storage_options=...)
    db.create_table("images", data=batches, schema=schema)  # lance_uri="s3://bucket/sft/images.lance"

Requires ``lancedb>=0.42.0`` (``uv pip install "lancedb>=0.42.0"``).

Resume: samples carry ``sample_worker_id`` / ``sample_epoch`` / ``sample_index``, which
``CosmosDataLoaderStateCallback`` saves in the checkpoint. A resumed worker continues at
the next row with the same order and augmentations, provided ``table_version``, the seed,
the world size and the number of workers are unchanged. With ``PackingDataLoader``, set
``lookahead_limit=1``: a longer look-ahead holds back samples that a checkpoint then skips.
"""

import io
import os
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Optional

import numpy as np
import torch

from cosmos_framework.datasets.generator.lance.lance_dataset_open import run_lance_io_with_retry
from cosmos_framework.datasets.generator.lance.sample_rng import derive_lance_sample_seed, isolated_sample_rng
from cosmos_framework.datasets.generator.local_datasets.lance_sft_dataset import (
    DEFAULT_CREDENTIAL_PATH,
    lance_storage_options,
)
from cosmos_framework.datasets.generator.local_datasets.sft_recipes.lance_sft_image import LanceSFTImageDataset
from cosmos_framework.datasets.generator.utils import IMAGE_RES_SIZE_INFO
from cosmos_framework.runtime.logging import log

# Rows (and images) per read. Each worker holds up to ``num_download_threads`` reads.
_DEFAULT_READ_BATCH_SIZE = 16
# Set by ``CosmosDataLoaderStateCallback`` when a checkpoint is loaded.
_RESUME_ENV = "COSMOS_DL_STATE_WORKER_{worker_id}_{field}"


class LanceDBSFTImageDataset(LanceSFTImageDataset):
    """``LanceSFTImageDataset`` that reads images from a LanceDB blob column."""

    def __init__(
        self,
        *args: Any,
        table_version: int | None = None,
        image_column: str = "image",
        read_batch_size: int = _DEFAULT_READ_BATCH_SIZE,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.table_version = table_version
        self.image_column = image_column
        self.read_batch_size = max(1, read_batch_size)

    def _media_columns(self) -> list[str]:
        return ["uuid"]

    def _open_shard(self) -> tuple[Any, np.ndarray]:
        """Open the table at ``table_version`` and compute this shard's row offsets.

        The offsets match ``LanceSFTDatasetBase._open_shard`` for the same rows and seed.
        """
        # Imported in the worker for the same reason as ``lance`` in the base class.
        import lancedb
        from lancedb.permutation import Permutation

        db_uri, _, table_name = self.lance_uri.rstrip("/").rpartition("/")
        db = lancedb.connect(db_uri, storage_options=lance_storage_options(self.credential_path))
        table = db.open_table(table_name.removesuffix(".lance"))
        # Pin the version so that concurrent writes cannot move rows during the run.
        version = table.version if self.table_version is None else self.table_version
        table.checkout(version)

        available_columns = table.schema.names
        required = ["uuid", self.image_column, *([self.required_caption_key] if self.required_caption_key else [])]
        missing = [c for c in required if c not in available_columns]
        assert not missing, f"Columns {missing} are missing from the LanceDB table {self.lance_uri}."
        candidates = [*self._media_columns(), *self.caption_keys, *required[2:]]
        self._load_columns = [c for c in dict.fromkeys(candidates) if c in available_columns]

        rows = Permutation.identity(table)
        num_rows = len(rows)
        offsets = np.arange(num_rows, dtype=np.int64)
        if self.sample_weight_column in available_columns:
            column = rows.select_columns([self.sample_weight_column]).with_format("arrow")
            weights = np.concatenate(
                [b.column(0).to_numpy(zero_copy_only=False).astype(np.float64) for b in column.iter(65536)]
                or [np.empty(0)]
            )
            weights = np.where(np.isnan(weights), 1.0, weights)
            offsets = np.repeat(offsets, np.where(weights <= 0, 0, np.maximum(1, np.rint(weights))).astype(np.int64))

        data_rank, total_data_ranks = self._compute_data_rank()
        shuffled = np.random.default_rng(self.global_shuffle_seed).permutation(offsets)
        local_offsets = shuffled[data_rank::total_data_ranks][: self.max_samples_per_shard].copy()
        log.info(
            f"{type(self).__name__}: data_rank={data_rank}/{total_data_ranks} assigned {len(local_offsets):,} rows "
            f"(table rows {num_rows:,}) from {self.lance_uri} at table_version={version}; columns {self._load_columns}",
            rank0_only=False,
        )
        return table, local_offsets

    def _read_rows(
        self, table: Any, offsets: np.ndarray, epoch: int, start: int
    ) -> Iterator[tuple[int, int, dict[str, Any], bytes | None]]:
        """Yield ``(epoch, index, row, image)`` in order, forever, reading batches ahead in threads."""
        from lancedb.permutation import Permutation

        rows = Permutation.identity(table).select_columns([*self._load_columns, "_rowid"])

        def _positions() -> Iterator[tuple[int, int, list[int]]]:
            first, pass_index = start, epoch
            while True:
                order = np.random.default_rng([self.global_shuffle_seed, pass_index]).permutation(offsets)
                for i in range(first, len(order), self.read_batch_size):
                    yield pass_index, i, order[i : i + self.read_batch_size].tolist()
                first, pass_index = 0, pass_index + 1

        def _read(pass_index: int, first: int, batch: list[int]) -> list[tuple[int, int, dict[str, Any], bytes | None]]:
            records = [(pass_index, first + i, row) for i, row in enumerate(rows.take_offsets(batch))]
            # Reject rows without a usable caption before reading their images.
            records = [
                record
                for record in records
                if any(record[2].get(key) for key in self.caption_keys)
                and (not self.required_caption_key or record[2].get(self.required_caption_key))
            ]
            if not records:
                return []
            images = table.fetch_blobs(self.image_column, [row["_rowid"] for _, _, row in records]).to_pylist()
            return [(*record, image) for record, image in zip(records, images, strict=True)]

        pool = ThreadPoolExecutor(max_workers=self.num_download_threads)
        pending: deque[Future] = deque()
        try:
            for position in _positions():
                pending.append(
                    pool.submit(run_lance_io_with_retry, lambda p=position: _read(*p), description="image read")
                )
                # One extra read is queued so that all threads stay busy while a batch is consumed.
                if len(pending) > self.num_download_threads:
                    yield from pending.popleft().result()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        table, offsets = self._open_shard()
        if len(offsets) == 0:
            log.warning(f"{type(self).__name__}: no rows assigned to this shard; nothing to iterate.", rank0_only=False)
            return

        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        # Popped so that a later iterator in this process starts from the beginning.
        epoch = int(os.environ.pop(_RESUME_ENV.format(worker_id=worker_id, field="EPOCH"), 0))
        start = int(os.environ.pop(_RESUME_ENV.format(worker_id=worker_id, field="INDEX"), -1)) + 1
        if (epoch or start) and self.table_version is None:
            log.warning(
                f"{type(self).__name__}: resuming without table_version; the order changes if the table has changed.",
                rank0_only=False,
            )

        for pass_index, index, row, image in self._read_rows(table, offsets, epoch, start):
            uuid = self._row_uuid(row)
            if image is None:
                log.warning(f"{type(self).__name__}: no image for {uuid}", rank0_only=False)
                continue
            # Seeded per sample so that a resumed run repeats the same augmentations.
            seed = derive_lance_sample_seed(
                base_seed=self.global_shuffle_seed,
                pass_index=pass_index,
                slot=index,
                source_name=self.datasource_name,
                source_variant="",
                sample_id=uuid,
            )
            try:
                with isolated_sample_rng(seed):
                    sample = self.process_one_sample(uuid, row, io.BytesIO(image))
            except Exception as e:  # noqa: BLE001 - a single bad image shouldn't kill training
                log.warning(f"{type(self).__name__}: failed to process {uuid}: {e!r}", rank0_only=False)
                continue
            if sample is not None:
                sample["__url__"] = f"{self.lance_uri}#{uuid}"
                yield {**sample, "sample_worker_id": worker_id, "sample_epoch": pass_index, "sample_index": index}


def get_lancedb_sft_image_dataset(
    lance_uri: str,
    credential_path: str = DEFAULT_CREDENTIAL_PATH,
    resolution: str = "480",
    tokenizer_config: Optional[Any] = None,
    cfg_dropout_rate: float = 0.1,
    caption_keys: dict[str, float] | None = None,
    global_shuffle_seed: int = 1234,
    num_download_threads: int = 4,
    max_samples_per_shard: int | None = None,
    datasource_name: str | None = None,
    sample_weight_column: str = "sample_weight",
    table_version: int | None = None,
    image_column: str = "image",
    read_batch_size: int = _DEFAULT_READ_BATCH_SIZE,
    **kwargs,
) -> LanceDBSFTImageDataset:
    """Create an SFT *image* dataset backed by a LanceDB table with a blob column.

    Takes the arguments of ``get_lance_sft_image_dataset``, plus:

    Args:
        lance_uri: ``<database uri>/<table name>.lance``.
        num_download_threads: Batches read concurrently per data-loader worker.
        table_version: Table version to read. ``None`` pins the version that is current
            when each worker starts; set it (the version is logged) to resume exactly.
        image_column: Name of the blob column with the encoded images.
        read_batch_size: Rows and images per read. Larger batches read more images
            concurrently and hold more encoded images in memory.

    Returns:
        A ``LanceDBSFTImageDataset`` instance.
    """
    if kwargs:
        log.info(f"Unknown kwargs for get_lancedb_sft_image_dataset: {kwargs}")
    assert resolution in IMAGE_RES_SIZE_INFO.keys(), "The provided resolution cannot be found in IMAGE_RES_SIZE_INFO."

    return LanceDBSFTImageDataset(
        lance_uri=lance_uri,
        credential_path=credential_path,
        resolution=resolution,
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        caption_keys=caption_keys,
        global_shuffle_seed=global_shuffle_seed,
        num_download_threads=num_download_threads,
        max_samples_per_shard=max_samples_per_shard,
        datasource_name=datasource_name,
        sample_weight_column=sample_weight_column,
        table_version=table_version,
        image_column=image_column,
        read_batch_size=read_batch_size,
    )

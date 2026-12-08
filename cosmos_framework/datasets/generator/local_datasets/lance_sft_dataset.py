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

# SFT dataset base — the Lance plumbing shared by the video/image SFT loaders.
#
# Unlike ``json_dataset`` (which streams per-datasource JSONL manifests and
# tar shards), these loaders target a single flat Lance table where each row is
# one clip/image: media on S3/GCS (``clip_url`` for video objects, or
# ``image_s3_range`` s3r tar-member ranges for images), coarse metadata, and a
# set of caption columns. The Lance table is opened remotely via
# ``storage_options``; every data-loader worker deterministically shuffles the
# global row order, keeps only its own stride of row *indices* in memory, and
# loops forever over that shard (re-shuffling each pass). Rows are read on
# demand in small batches while a background thread pool prefetches and
# downloads the media.
#
# Caption selection is modality-specific (see subclasses). In general a caption
# column is chosen according to ``caption_keys`` weights from the available ones;
# video loaders may then pick a temporal window and (for multi-caption windows)
# a caption variant within it.
#
# ``LanceSFTDatasetBase`` (this file) holds all the Lance plumbing (remote table
# open, sharding, download prefetch, caption/window construction, tokenization).
# The modality-specific decoding + cropping lives in the
# ``sft_recipes.lance_sft_video`` and ``sft_recipes.lance_sft_image`` modules.
# The logic is intentionally duplicated from ``json_dataset.SFTDataset`` so this
# module has no dependency on the JSONL/tar loader.

import json
import os
import queue
import shutil
import tempfile
import threading
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.distributed as dist

from cosmos_framework.configs.core import instantiate as lazy_instantiate
from cosmos_framework.datasets.generator.local_datasets.helper import download_from_s3
from cosmos_framework.datasets.generator.local_datasets.sft_recipes.common import (
    s3_client_from_credential_path,
)
from cosmos_framework.runtime.logging import log

DEFAULT_CREDENTIAL_PATH = "credentials/gcs.secret"

_MAX_NUM_TOKENS = 4096  # Match json settings
_NULL_TEXT = ""
_PREFETCH_DOWNLOAD_DEPTH = 16
_PREFETCH_END = "__PREFETCH_END__"
# How many row indices to ``take`` from Lance at once when streaming samples.
_ROW_TAKE_BATCH_SIZE = 64

# Default per-row replication weight column: rows with weight <= 0 are skipped,
# rows with weight > 1 are replicated in the index list (rounded to an integer
# copy count). Override via ``sample_weight_column`` (e.g. ``sample_weight_v2``).
_DEFAULT_SAMPLE_WEIGHT_COLUMN = "sample_weight"

# Metadata columns every table row provides (media-specific columns are added by
# each subclass via ``_media_columns``).
_BASE_MEDIA_COLUMNS: tuple[str, ...] = ("video_span_uuid", "source_dataset", "clip_url")


def prefetch_downloads_to_disk(
    row_iterator: Iterator[dict[str, Any]],
    client_factory: Callable[[], Any],
    url_fn: Callable[[dict[str, Any]], str],
    filename_fn: Callable[[dict[str, Any]], str],
    num_threads: int = 4,
    prefetch_depth: int = 16,
    tmp_root: str = "/dev/shm",
    log_prefix: str = "prefetch_downloads_to_disk",
    download_fn: Callable[[Any, str], bytes | None] | None = None,
) -> Generator[tuple[dict[str, Any], str, str], None, None]:
    """Download the media referenced by each row to local disk using a thread pool.

    A pool of ``num_threads`` worker threads pulls rows from ``row_iterator``
    (advanced under a lock, so the iterator itself need not be thread-safe),
    downloads the object at ``url_fn(row)`` via ``download_fn`` (default:
    ``download_from_s3``), writes it to a fresh temp directory under ``tmp_root``,
    and yields it to the consumer. The consumer owns each yielded ``tmpdir`` and
    must delete it when done.

    ``row_iterator`` is typically infinite (loops over a shard); the worker
    threads run until the consumer stops iterating, at which point the stop event
    is set and any buffered temp dirs are cleaned up.

    Args:
        row_iterator: Yields row dicts to download. Advanced under an internal lock.
        client_factory: Creates a per-thread S3-compatible client (each worker
            calls this once; boto3 clients are not shared across threads).
        url_fn: Maps a row to the object URL / s3r URI to download.
        filename_fn: Maps a row to the basename to write inside its temp dir.
        num_threads: Number of concurrent download worker threads.
        prefetch_depth: Max number of downloaded-but-unconsumed results buffered.
        tmp_root: Directory temp dirs are created under (e.g. ``/dev/shm``).
        log_prefix: Prefix used in warning logs for download errors.
        download_fn: Optional ``(client, url) -> bytes | None`` override. Defaults
            to full-object ``download_from_s3``; image loaders pass an s3r range
            fetcher instead.

    Yields:
        ``(row, media_path, tmpdir)`` tuples. ``media_path`` is the written file
        inside ``tmpdir``; the caller must ``rmtree(tmpdir)`` once finished.
    """
    fetch = download_fn or download_from_s3
    result_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=prefetch_depth)
    stop_event = threading.Event()
    iter_lock = threading.Lock()

    def _next_row() -> dict[str, Any] | None:
        with iter_lock:
            try:
                return next(row_iterator)
            except StopIteration:
                return None

    def _worker() -> None:
        client = client_factory()
        while not stop_event.is_set():
            row = _next_row()
            if row is None:
                break
            tmpdir = None
            url = "<unknown>"
            try:
                url = url_fn(row)
                data = fetch(client, url)
                if data is None:
                    result_queue.put({"error": f"download failed: {url}"})
                    continue
                tmpdir = tempfile.mkdtemp(dir=tmp_root)
                # ``filename_fn`` must yield a basename; replace path separators so
                # ids like ``a/b`` do not try to mkdir under ``tmpdir``.
                safe_name = filename_fn(row).replace("/", "_").replace("\\", "_")
                media_path = os.path.join(tmpdir, safe_name)
                with open(media_path, "wb") as f:
                    f.write(data)
                result_queue.put({"row": row, "media_path": media_path, "tmpdir": tmpdir, "error": None})
            except Exception as e:  # noqa: BLE001 - report and continue
                if tmpdir is not None:
                    shutil.rmtree(tmpdir, ignore_errors=True)
                row_id = row.get("video_span_uuid") or row.get("uuid") or "<unknown>"
                result_queue.put({"error": f"{e!r} url={url!r} id={row_id!r}"})
        result_queue.put({"end": _PREFETCH_END})

    workers = [threading.Thread(target=_worker, daemon=True) for _ in range(num_threads)]
    for w in workers:
        w.start()

    finished = 0
    try:
        while finished < len(workers):
            result = result_queue.get()
            if result.get("end") == _PREFETCH_END:
                finished += 1
                continue
            if result.get("error") is not None:
                log.warning(f"{log_prefix} download error: {result['error']}", rank0_only=False)
                continue
            yield result["row"], result["media_path"], result["tmpdir"]
    finally:
        stop_event.set()
        # Drain the queue so blocked workers (put on a full queue) can exit.
        try:
            while True:
                leftover = result_queue.get_nowait()
                if leftover.get("tmpdir"):
                    shutil.rmtree(leftover["tmpdir"], ignore_errors=True)
        except queue.Empty:
            pass
        for w in workers:
            w.join(timeout=5)


def lance_storage_options(credential_path: str) -> dict[str, str]:
    """Load S3-compatible (GCS) credentials for opening the Lance table."""
    with open(os.path.abspath(credential_path), encoding="utf-8") as f:
        creds = json.load(f)
    return {
        "aws_access_key_id": creds["aws_access_key_id"],
        "aws_secret_access_key": creds["aws_secret_access_key"],
        "endpoint": creds.get("endpoint_url", "https://storage.googleapis.com"),
        "region": creds.get("region_name", "auto"),
        "client_max_retries": "15",
        "client_retry_timeout": "300s",
        "request_timeout": "180s",
        "connect_timeout": "30s",
        "virtual_hosted_style_request": "false",
    }


class LanceSFTDatasetBase(torch.utils.data.IterableDataset):
    """Base class holding the Lance plumbing shared by the video/image loaders.

    Subclasses implement the modality-specific decoding via
    ``process_one_sample`` and declare their resolution table via
    ``_res_size_info`` (plus any extra metadata columns via ``_media_columns``).
    Everything else — remote table open, sharding, download prefetch, caption
    window construction, tokenization — lives here and is modality-agnostic.
    """

    # Default ``dataset_name`` emitted in samples; overridden per subclass.
    DEFAULT_DATASOURCE_NAME = "lance_sft"

    # Every caption column a user may reference via ``caption_keys`` — declared by
    # each subclass since the available caption columns are data-specific. Used
    # only for validating / defaulting ``caption_keys``; how each column is turned
    # into a caption is entirely the subclass's concern.
    ALL_CAPTION_KEYS: tuple[str, ...] = ()
    # Required on every concrete modality subclass.
    DEFAULT_CAPTION_KEYS: dict[str, float]

    def __init__(
        self,
        lance_uri: str,
        credential_path: str,
        resolution: str,
        tokenizer_config: Optional[Any] = None,
        cfg_dropout_rate: float = 0.0,
        caption_keys: dict[str, float] | None = None,
        required_caption_key: str | None = None,
        global_shuffle_seed: int = 1234,
        num_download_threads: int = 4,
        max_samples_per_shard: int | None = None,
        datasource_name: str | None = None,
        sample_weight_column: str = _DEFAULT_SAMPLE_WEIGHT_COLUMN,
    ):
        self.lance_uri = lance_uri
        self.credential_path = credential_path
        self.resolution = resolution
        self.tokenizer_config = tokenizer_config
        self.cfg_dropout_rate = cfg_dropout_rate
        self.sample_weight_column = sample_weight_column

        assert self.DEFAULT_CAPTION_KEYS, f"{type(self).__name__}.DEFAULT_CAPTION_KEYS must not be empty."

        # Which caption columns to draw from, and their relative sampling weight.
        # Empty/None -> the modality's mandatory DEFAULT_CAPTION_KEYS.
        if not caption_keys:
            caption_keys = dict(self.DEFAULT_CAPTION_KEYS)
        unknown = set(caption_keys) - set(self.ALL_CAPTION_KEYS)
        assert not unknown, f"Unknown caption_keys {sorted(unknown)}. Valid keys: {list(self.ALL_CAPTION_KEYS)}"
        assert all(w >= 0 for w in caption_keys.values()), "caption_keys weights must be non-negative."
        # Drop zero-weight columns so they are neither loaded nor sampled.
        dropped_keys = [k for k, w in caption_keys.items() if w <= 0]
        if dropped_keys:
            log.warning(f"{type(self).__name__}: dropping caption_keys with zero weight: {dropped_keys}")
        self.caption_keys = {k: w for k, w in caption_keys.items() if w > 0}
        assert self.caption_keys, "caption_keys must contain at least one column with a positive weight."
        # Optional column that must be populated for a row to be used.
        # Independent of ``caption_keys`` sampling weights.
        if required_caption_key is not None:
            assert required_caption_key in self.ALL_CAPTION_KEYS, (
                f"Unknown required_caption_key {required_caption_key!r}. Valid keys: {list(self.ALL_CAPTION_KEYS)}"
            )
        self.required_caption_key = required_caption_key

        self.global_shuffle_seed = global_shuffle_seed
        self.num_download_threads = max(1, num_download_threads)
        self.max_samples_per_shard = max_samples_per_shard

        self._processor: Any = lazy_instantiate(self.tokenizer_config)
        self.output_sizes = self._res_size_info()[resolution]

        # Set by ``RankPartitionedDataLoader``; used for in-memory sharding.
        self.shard_world_size: int | None = None
        self.shard_rank: int | None = None
        self.shard_id = 0
        # Used as ``dataset_name`` in emitted samples.
        self.datasource_name = datasource_name or self.DEFAULT_DATASOURCE_NAME
        # Set in ``_open_shard`` once the table schema is known.
        self._load_columns: list[str] = []

    def __len__(self) -> int:
        return 10000000  # dummy length

    # ------------------------------------------------------------------ #
    # Modality hooks (implemented by subclasses)
    # ------------------------------------------------------------------ #
    def _res_size_info(self) -> dict[str, Any]:
        """Return the resolution -> {aspect_ratio: (W, H)} table for this modality."""
        raise NotImplementedError

    def _media_columns(self) -> list[str]:
        """Return the metadata columns (besides captions) this modality needs."""
        return list(_BASE_MEDIA_COLUMNS)

    def _row_uuid(self, row: dict[str, Any]) -> str:
        """Stable sample id used for logging and emitted ``__key__``."""
        return str(row["video_span_uuid"])

    def _media_url(self, row: dict[str, Any]) -> str:
        """Object URL / s3r URI to download for this row."""
        return str(row["clip_url"])

    def _download_media_bytes(self, client: Any, url: str) -> bytes | None:
        """Fetch media bytes for ``url``. Override for s3r range downloads."""
        return download_from_s3(client, url)

    def process_one_sample(self, uuid: str, row: dict, media_path: str) -> dict | None:
        """Decode one downloaded media file into a training sample (or None to skip).

        ``row`` is the raw Lance row (the columns in ``self._load_columns``). How
        the caption columns are turned into a caption — including any temporal
        windowing — is entirely modality-specific and handled by the subclass.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    # Caption formatting + tokenization
    # ------------------------------------------------------------------ #
    def _jsonify_caption(self, caption: dict, **extra_fields: Any) -> str:
        """Wrap the caption in a ``{"description": ..., **extra_fields}`` JSON
        payload, mirroring the format produced by
        ``TextTransformForVideoJsonCaption`` + ``ResolutionTextInfo`` +
        ``DurationFPSTextTimeStamps``.
        """
        payload: dict[str, Any] = {**caption, **extra_fields}
        return json.dumps(payload, ensure_ascii=False)

    def _tokenize_caption(self, caption: str) -> tuple[list[int], str]:
        text_ids = self._processor.tokenize_text(
            caption,
            is_video=False,
            use_system_prompt=False,
        )
        if len(text_ids) > _MAX_NUM_TOKENS:
            log.warning(f"Text ids are too long, truncating: {len(text_ids)} > {_MAX_NUM_TOKENS}")
        text_ids = text_ids[:_MAX_NUM_TOKENS]
        return text_ids, caption

    # ------------------------------------------------------------------ #
    # Sharding + remote table open
    # ------------------------------------------------------------------ #
    def _compute_data_rank(self) -> tuple[int, int]:
        """Return ``(data_rank, total_data_ranks)`` for this worker.

        The training rank comes from the ``RankPartitionedDataLoader`` shard
        assignment (falling back to the global process group), and is expanded by
        the per-rank data-loader worker count so every worker gets a disjoint
        stride of rows.
        """
        if self.shard_world_size is not None:
            train_world_size = int(self.shard_world_size)
            train_rank = int(self.shard_rank) if self.shard_rank is not None else 0
        else:
            train_world_size = dist.get_world_size() if dist.is_initialized() else 1
            train_rank = dist.get_rank() if dist.is_initialized() else 0

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            total_data_ranks = worker_info.num_workers * train_world_size
            data_rank = worker_info.id + train_rank * worker_info.num_workers
        else:
            total_data_ranks = train_world_size
            data_rank = train_rank
        return data_rank, total_data_ranks

    def _open_shard(self) -> tuple[Any, np.ndarray]:
        """Open the remote Lance table and compute this shard's row indices.

        Returns the opened Lance dataset plus a 1-D array of row indices assigned
        to this data rank. Rows themselves are read on demand during iteration so
        we only keep the (tiny) index array in memory rather than the full shard.
        """
        # Import Lance lazily inside the (already-forked) data-loader worker. Lance
        # is not fork-safe: importing it in the parent would initialize a Tokio
        # runtime whose threads don't survive ``fork``, triggering warnings and
        # potential hangs. Deferring the import keeps the parent Lance-free.
        import lance

        data_rank, total_data_ranks = self._compute_data_rank()
        ds = lance.dataset(self.lance_uri, storage_options=lance_storage_options(self.credential_path))
        num_rows = ds.count_rows()

        available_columns = list(ds.schema.names)
        missing_keys = [k for k in self.caption_keys if k not in available_columns]
        # Only read the metadata columns we need plus the caption columns actually
        # present in the table (a foreign table may not have every caption column).
        candidate_cols = [*self._media_columns(), *self.caption_keys]
        if self.required_caption_key is not None:
            assert self.required_caption_key in available_columns, (
                f"Required caption column {self.required_caption_key!r} is missing from the Lance table."
            )
            candidate_cols.append(self.required_caption_key)
        self._load_columns = [c for c in dict.fromkeys(candidate_cols) if c in available_columns]
        log.info(
            f"{type(self).__name__}: opened table with {num_rows:,} rows\n"
            f"  available columns: {available_columns}\n"
            f"  caption_keys (col -> weight): {self.caption_keys}\n"
            f"  required_caption_key: {self.required_caption_key}\n"
            f"  load columns: {self._load_columns}"
            + (f"\n  WARNING missing caption_keys columns: {missing_keys}" if missing_keys else ""),
            rank0_only=False,
        )

        # Expand the row index list by the per-row sample-weight column: drop
        # rows with weight <= 0, and replicate rows with weight > 1 (rounded to the
        # nearest integer count; any positive weight keeps >= 1 copy). The column is
        # optional — a table without it treats every row as weight 1.
        if self.sample_weight_column in available_columns:
            weights = (
                ds.to_table(columns=[self.sample_weight_column])
                .column(0)
                .to_numpy(zero_copy_only=False)
                .astype(np.float64)
            )
            weights = np.where(np.isnan(weights), 1.0, weights)
            counts = np.where(weights <= 0, 0, np.maximum(1, np.rint(weights))).astype(np.int64)
            all_indices = np.repeat(np.arange(num_rows, dtype=np.int64), counts)
            log.info(
                f"{type(self).__name__}: applied '{self.sample_weight_column}' -> "
                f"skipped {int((counts == 0).sum()):,} zero-weight rows, "
                f"replicated {int((counts > 1).sum()):,} rows; "
                f"expanded {num_rows:,} -> {all_indices.size:,} index entries",
                rank0_only=False,
            )
        else:
            all_indices = np.arange(num_rows, dtype=np.int64)

        # Global shuffle (identical seed across all ranks/workers) BEFORE sharding
        # so each shard is a random mix of the (source-ordered) table rather than
        # a contiguous block.
        shuffled = np.random.default_rng(self.global_shuffle_seed).permutation(all_indices)
        del all_indices
        local_indices = shuffled[data_rank::total_data_ranks]
        del shuffled
        if self.max_samples_per_shard is not None and len(local_indices) > self.max_samples_per_shard:
            local_indices = local_indices[: self.max_samples_per_shard]

        log.info(
            f"{type(self).__name__}: data_rank={data_rank}/{total_data_ranks} assigned {len(local_indices):,} rows "
            f"(table rows {num_rows:,}) from {self.lance_uri}",
            rank0_only=False,
        )
        return ds, local_indices

    # ------------------------------------------------------------------ #
    # Iteration (download prefetch -> modality-specific processing)
    # ------------------------------------------------------------------ #
    def _download_filename(self, row: dict[str, Any]) -> str:
        """Local filename for a downloaded media file, preserving its extension.

        The media type is inferred from the ``clip_url`` extension; a URL with no
        extension is an error rather than being coerced to an assumed type.
        """
        uuid = self._row_uuid(row).replace("/", "_")
        url = self._media_url(row)
        suffix = Path(url).suffix
        if not suffix:
            raise ValueError(f"media URL has no file extension; cannot infer media type: {url!r}")
        return f"{uuid}{suffix}"

    def __iter__(self):
        ds, indices = self._open_shard()
        if len(indices) == 0:
            log.warning(f"{type(self).__name__}: no rows assigned to this shard; nothing to iterate.", rank0_only=False)
            return

        # New RNG each time iteration (re)starts so resumed runs see fresh order.
        rng = np.random.default_rng()

        def row_stream() -> Iterator[dict[str, Any]]:
            while True:
                rng.shuffle(indices)
                for start in range(0, len(indices), _ROW_TAKE_BATCH_SIZE):
                    batch_idxs = [int(i) for i in indices[start : start + _ROW_TAKE_BATCH_SIZE]]
                    rows = ds.take(batch_idxs, columns=self._load_columns).to_pylist()
                    for row in rows:
                        # Captions are already loaded with the row. Reject unusable
                        # rows before they enter the media-download queue.
                        if not any(row.get(key) for key in self.caption_keys):
                            continue
                        if self.required_caption_key and not row.get(self.required_caption_key):
                            continue
                        yield row

        downloads = prefetch_downloads_to_disk(
            row_stream(),
            client_factory=lambda: s3_client_from_credential_path(self.credential_path),
            url_fn=self._media_url,
            filename_fn=self._download_filename,
            download_fn=self._download_media_bytes,
            num_threads=self.num_download_threads,
            prefetch_depth=_PREFETCH_DOWNLOAD_DEPTH,
            tmp_root="/dev/shm",
            log_prefix=type(self).__name__,
        )
        for row, media_path, tmpdir in downloads:
            sample = None
            uuid = self._row_uuid(row)
            try:
                sample = self.process_one_sample(uuid, row, media_path)
            except Exception as e:  # noqa: BLE001 - a single bad clip shouldn't kill training
                log.warning(
                    f"{type(self).__name__}: failed to process {uuid}: {e!r}",
                    rank0_only=False,
                )
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
            if sample is not None:
                yield sample

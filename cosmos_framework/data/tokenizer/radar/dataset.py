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

"""Datasets for radar tokenizer training."""

from __future__ import annotations  # noqa: I001

import hashlib
import json
import math
import os
import tarfile
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from cosmos_framework.data.tokenizer.radar.grid import (
    GRID,
    MASK,
    NUM_CHANNELS,
)
from cosmos_framework.data.tokenizer.radar.preprocessing import (
    TOKENIZER_SAMPLE_FRAMES,
    Modality,
    count_scans,
    find_radar_bev_samples,
    load_prepared_radar_video,
    load_radar_bev_bytes,
)
from cosmos_framework.datasets.generator.lance.av_drive_exclusion import load_av_drive_exclusion_file
from cosmos_framework.datasets.generator.lance.sample_rng import LANCE_REPLAY_POSITION_KEY
from cosmos_framework.runtime.io.tokenizer.radar_paths import (
    DEFAULT_CREDENTIAL_PATH,
    DEFAULT_DATA_ROOT,
    is_remote_uri,
    resolve_credential_path,
    s3_backend_args,
)
from cosmos_framework.runtime.logging import log
from torch.utils.data import DataLoader, Dataset, DistributedSampler, get_worker_info


_SKIPPABLE_SAMPLE_ERRORS = (
    FileNotFoundError,
    KeyError,
    OSError,
    UnicodeDecodeError,
    ValueError,
    json.JSONDecodeError,
    tarfile.TarError,
)


def _assign_modalities(
    sources: list[str],
    modalities: tuple[Modality, ...],
    weights: tuple[float, ...],
) -> list[tuple[str, Modality]]:
    """Give each clip one modality so realized counts track ``weights``.

    Error diffusion holds the mix to within one sample of the request at every
    prefix, so a truncated epoch or a short ``max_samples`` validation slice
    still sees the intended ratio instead of a run of one modality.
    """
    total = sum(weights)
    normalized = [weight / total for weight in weights]
    accumulator = [0.0] * len(modalities)
    assigned: list[tuple[str, Modality]] = []
    for source in sources:
        for index, weight in enumerate(normalized):
            accumulator[index] += weight
        pick = max(range(len(modalities)), key=accumulator.__getitem__)
        accumulator[pick] -= 1.0
        assigned.append((source, modalities[pick]))
    return assigned


class RadarBevDataset(Dataset):
    """Load tokenizer clips from ``radar_bev/*.tar`` archives.

    Without ``modality_weights`` each tar contributes one sample per modality:
    radar and map, which share the 6-channel layout. With weights, each tar
    contributes a single sample and the modality is apportioned across clips.
    The ARS 620 rasters one grid per 50 ms cycle, so every sample has the same
    native polar shape and nothing is padded onto a union canvas.

    A tar that is truncated or otherwise unreadable is skipped in
    ``__getitem__`` by resampling another clip. That is now purely I/O
    resilience: the rasterizer writes every cycle, including cycles whose scan
    row carried no detections, so a clip is never missing its sensor.
    """

    def __init__(
        self,
        data_root: str | Path | None = None,
        *,
        num_source_frames: int = TOKENIZER_SAMPLE_FRAMES,
        prepend_first_frame: bool = True,
        credential_path: str | None = None,
        max_samples: int | None = None,
        modalities: tuple[Modality, ...] = ("radar", "map"),
        modality_weights: tuple[float, ...] | None = None,
        resolution: tuple[int, int] | None = None,
        random_window: bool = True,
    ) -> None:
        self.num_source_frames = int(num_source_frames)
        self.prepend_first_frame: bool = bool(prepend_first_frame)
        self.modalities = tuple(modalities)
        self.modality_weights = None if modality_weights is None else tuple(float(w) for w in modality_weights)
        self.resolution = None if resolution is None else (int(resolution[0]), int(resolution[1]))
        self.random_window = bool(random_window)
        if not self.modalities:
            raise ValueError("modalities must contain at least one of radar/map")
        if self.modality_weights is not None:
            if len(self.modality_weights) != len(self.modalities):
                raise ValueError(
                    f"modality_weights must have {len(self.modalities)} entries, got {len(self.modality_weights)}"
                )
            # NaN compares false against every bound, so it would pass a bare
            # ``< 0`` guard and make ``_assign_modalities`` hand every clip to
            # the first modality.
            if any(not math.isfinite(weight) or weight < 0.0 for weight in self.modality_weights):
                raise ValueError(f"modality_weights must be finite and nonnegative, got {self.modality_weights}")
            total = sum(self.modality_weights)
            if not math.isfinite(total) or total <= 0.0:
                raise ValueError(f"modality_weights must sum to a positive finite value, got {self.modality_weights}")

        root = str(data_root or os.environ.get("RADAR_TOKENIZER_DATA_ROOT") or DEFAULT_DATA_ROOT)
        self.data_root = root
        self.backend_args = s3_backend_args(credential_path or resolve_credential_path(DEFAULT_CREDENTIAL_PATH))
        if is_remote_uri(root) and self.backend_args is None:
            raise FileNotFoundError(f"Missing credentials for remote data root {root}")

        tars = find_radar_bev_samples(root, backend_args=self.backend_args if is_remote_uri(root) else None)
        self.samples: list[tuple[str, Modality]]
        if self.modality_weights is None:
            self.samples = [(tar, modality) for tar in tars for modality in self.modalities]
        else:
            self.samples = _assign_modalities(list(tars), self.modalities, self.modality_weights)
        if max_samples is not None:
            self.samples = self.samples[: int(max_samples)]
        if not self.samples:
            raise FileNotFoundError(
                f"No radar_bev tar samples under {root!r}; set RADAR_TOKENIZER_DATA_ROOT to a directory of tars."
            )
        self._unusable: set[str] = set()
        log.info(f"RadarBevDataset: {len(self.samples)} samples from {root!r}")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_sample(self, source: str, modality: Modality) -> dict[str, Any]:
        backend_args = self.backend_args if is_remote_uri(source) else None
        tar_bytes = load_radar_bev_bytes(source, backend_args=backend_args)
        n_scans = count_scans(tar_bytes)
        if n_scans < 1:
            raise FileNotFoundError("no scans in radar_bev tar")
        start_index = 0
        if self.random_window and n_scans > self.num_source_frames:
            start_index = int(torch.randint(0, n_scans - self.num_source_frames + 1, (1,)).item())
        video, frame_ids, doppler_ambiguity = load_prepared_radar_video(
            tar_bytes,
            modality=modality,
            num_source_frames=self.num_source_frames,
            start_index=start_index,
            prepend=self.prepend_first_frame,
            resolution=self.resolution,
        )  # video: [6,T,H,W]
        return {
            "video": video,
            "target": video[:MASK].contiguous(),  # [5,T,H,W]
            "valid_mask": video[MASK : MASK + 1].contiguous(),  # [1,T,H,W]
            "frame_ids": torch.tensor(frame_ids, dtype=torch.int64),
            "doppler_ambiguity": doppler_ambiguity,
            "modality": modality,
            "__key__": f"{Path(str(source)).stem}:{modality}",
        }

    def _mark_unusable(self, source: str, error: Exception) -> None:
        self._unusable.add(source)
        log.warning(f"Skipping radar_bev {Path(source).name}: {error}")

    def __getitem__(self, index: int) -> dict[str, Any]:
        n_samples = len(self.samples)
        start = int(index) % n_samples
        last_error: Exception | None = None
        for offset in range(n_samples):
            source, modality = self.samples[(start + offset) % n_samples]
            if source in self._unusable:
                continue
            try:
                return self._load_sample(source, modality)
            except _SKIPPABLE_SAMPLE_ERRORS as error:
                last_error = error
                self._mark_unusable(source, error)
        raise FileNotFoundError(f"No usable radar_bev sample after trying {n_samples} clips") from last_error


def collate_radar_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack same-shape radar/map clips into a batch.

    Every ARS 620 cycle rasters to the same grid, so this only has to reject
    tars whose npz disagrees with the rest of the run (a stale grid spec, or a
    per-sample ``resolution`` that changed mid-epoch).
    """
    if not samples:
        raise ValueError("Cannot collate an empty radar batch")
    spatial_shapes = {tuple(sample["video"].shape[-2:]) for sample in samples}
    if len(spatial_shapes) > 1:
        raise ValueError(
            f"Cannot collate mixed spatial shapes {sorted(spatial_shapes)}; "
            f"every radar_bev scan should raster to {(GRID.range_bins, GRID.azimuth_cols)}."
        )
    for sample in samples:
        video = sample["video"]
        target = sample["target"]
        valid_mask = sample["valid_mask"]
        if video.ndim != 4 or video.shape[0] != NUM_CHANNELS:
            raise ValueError(f"Expected sample video [6,T,H,W], got {tuple(video.shape)}")
        if target.shape != (MASK, *video.shape[1:]):
            raise ValueError(f"Expected target [5,T,H,W] matching video, got {tuple(target.shape)}")
        if valid_mask.shape != (1, *video.shape[1:]):
            raise ValueError(f"Expected valid_mask [1,T,H,W] matching video, got {tuple(valid_mask.shape)}")
    batch: dict[str, Any] = {
        "video": torch.stack([sample["video"] for sample in samples], dim=0),  # [B,6,T,H,W]
        "target": torch.stack([sample["target"] for sample in samples], dim=0),  # [B,5,T,H,W]
        "valid_mask": torch.stack([sample["valid_mask"] for sample in samples], dim=0),  # [B,1,T,H,W]
        "__key__": [sample["__key__"] for sample in samples],
        "modality": [sample["modality"] for sample in samples],
    }
    if all("frame_ids" in sample for sample in samples):
        batch["frame_ids"] = torch.stack([sample["frame_ids"] for sample in samples], dim=0)
    if all("doppler_ambiguity" in sample for sample in samples):
        batch["doppler_ambiguity"] = torch.stack([sample["doppler_ambiguity"] for sample in samples], dim=0)
    if all(LANCE_REPLAY_POSITION_KEY in sample for sample in samples):
        # Lance training: where each clip sits in its worker's replay (taken off the batch by the data-order callback).
        batch[LANCE_REPLAY_POSITION_KEY] = [tuple(sample[LANCE_REPLAY_POSITION_KEY]) for sample in samples]
    return batch


# <repo>/projects/cosmos3/tokenizer/radar_tokenizer/training/dataset.py -> <repo>
_REPO_ROOT = Path(__file__).resolve().parents[4]


def excluded_drives_file(path: str | Path) -> Path:
    """``path``, resolved against the repository root (the job's source snapshot) when relative."""
    resolved = Path(path)
    return resolved if resolved.is_absolute() else _REPO_ROOT / resolved


def load_excluded_drives(path: str | Path, sha256: str | None = None) -> frozenset[str]:
    """Drive UUIDs to exclude, one per line, from ``path``.

    A relative path is resolved against the repository root, so a list committed to the
    repo travels with the code. ``sha256`` (of the file bytes), when given, pins the list
    the config was rendered with. Blank lines and duplicates are errors, because either
    would mean the file is not the list the caller thinks it is.
    """
    resolved = excluded_drives_file(path)
    payload = resolved.read_bytes()
    if sha256 is not None and hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError(f"{resolved}: sha256 {hashlib.sha256(payload).hexdigest()} does not match pinned {sha256}")
    lines = payload.decode("utf-8").splitlines()
    drives = [line.strip() for line in lines]
    if not drives or any(not drive or "_" in drive or "/" in drive for drive in drives):
        raise ValueError(f"{resolved}: expected one drive UUID per line, without clip suffixes or blank lines")
    if len(set(drives)) != len(drives):
        raise ValueError(f"{resolved}: duplicate drive UUIDs")
    return frozenset(drives)


def get_mads_radar_tokenizer_dataset(
    *,
    is_train: bool = True,
    num_source_frames: int = TOKENIZER_SAMPLE_FRAMES,
    prepend_first_frame: bool = True,
    modalities: tuple[Modality, ...] = ("radar", "map"),
    modality_weights: tuple[float, ...] | None = None,
    wdinfo_path: str | None = None,
    exclude_drives_path: str | None = None,
    exclude_drives_sha256: str | None = None,
) -> Any:
    """Build the streamed MADS processed-radar dataset used for training.

    ``exclude_drives_path`` lists drive UUIDs whose clips are dropped before decoding
    (``None``: no filter); ``exclude_drives_sha256`` pins the list's bytes.
    """
    # Keep the multiview video stack lazy so local radar fixtures do not require
    # optional TorchCodec/FFmpeg runtime libraries.
    from cosmos_framework.datasets.generator.multiview.multiview_data_source import (
        MADS_V1_RADAR_BEV_COMPLETED_WDINFO_PATH,
        mads_v1_radar_bev_dataset_catalog,
    )
    from cosmos_framework.datasets.generator.multiview.multiview_dataset import (
        get_multiview_transfer_dataset,
    )

    return get_multiview_transfer_dataset(
        dataset_name="mads_large_v1",
        is_train=is_train,
        num_video_frames=num_source_frames,
        camera_keys=(),
        single_caption_camera_name=None,
        camera_control_key_mapping=None,
        recipe_datacollection_name=None,
        dataset_catalog=mads_v1_radar_bev_dataset_catalog(
            wdinfo_path or os.environ.get("RADAR_TOKENIZER_WDINFO_PATH") or MADS_V1_RADAR_BEV_COMPLETED_WDINFO_PATH
        ),
        radar_tokenizer_training=True,
        radar_prepend_first_frame=prepend_first_frame,
        radar_modalities=modalities,
        radar_modality_weights=modality_weights,
        radar_exclude_drives=(
            None if exclude_drives_path is None else load_excluded_drives(exclude_drives_path, exclude_drives_sha256)
        ),
    )


class _WebDatasetIterable(torch.utils.data.IterableDataset):
    """Expose the shared MADS WebDataset pipeline through a PyTorch iterable."""

    def __init__(self, dataset: Any, *, max_samples: int | None = None) -> None:
        super().__init__()
        if max_samples is not None and max_samples < 1:
            raise ValueError(f"max_samples must be positive when set, got {max_samples}")
        self.dataset = dataset
        self.max_samples = max_samples
        self.rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

    def __iter__(self):
        samples = self.dataset.build_dataset()
        if self.max_samples is None:
            yield from samples
            return

        worker = get_worker_info()
        workers_per_rank = worker.num_workers if worker is not None else 1
        worker_id = worker.id if worker is not None else 0
        consumer_count = self.world_size * workers_per_rank
        consumer_index = self.rank * workers_per_rank + worker_id
        base, remainder = divmod(self.max_samples, consumer_count)
        local_limit = base + int(consumer_index < remainder)
        yield from islice(samples, local_limit)


def build_mads_radar_dataloader(
    *,
    batch_size: int = 8,
    num_workers: int = 4,
    num_source_frames: int = TOKENIZER_SAMPLE_FRAMES,
    prepend_first_frame: bool = True,
    max_samples: int | None = None,
    shuffle: bool = True,
    drop_last: bool = True,
    modalities: tuple[Modality, ...] = ("radar", "map"),
    modality_weights: tuple[float, ...] | None = None,
    is_train: bool = True,
    wdinfo_path: str | None = None,
    exclude_drives_path: str | None = None,
    exclude_drives_sha256: str | None = None,
    in_order: bool = True,
) -> DataLoader:
    """Build the rank/worker-sharded streaming MADS radar dataloader (``in_order``: see ``build_radar_dataloader``)."""
    del shuffle  # The WebDataset distributor owns shard shuffle.
    dataset = _WebDatasetIterable(
        get_mads_radar_tokenizer_dataset(
            is_train=is_train,
            num_source_frames=num_source_frames,
            prepend_first_frame=prepend_first_frame,
            modalities=modalities,
            modality_weights=modality_weights,
            wdinfo_path=wdinfo_path,
            exclude_drives_path=exclude_drives_path,
            exclude_drives_sha256=exclude_drives_sha256,
        ),
        max_samples=max_samples,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=collate_radar_batch,
        drop_last=drop_last,
        **_in_order_kwargs(in_order),
    )


def _in_order_kwargs(in_order: bool) -> dict[str, bool]:
    """DataLoader kwargs for ``in_order``: none for the default (``True``), so the loader is built as before."""
    return {} if in_order else {"in_order": False}


def build_radar_dataloader(
    *,
    data_root: str | Path | None = None,
    batch_size: int = 8,
    num_workers: int = 4,
    num_source_frames: int = TOKENIZER_SAMPLE_FRAMES,
    prepend_first_frame: bool = True,
    credential_path: str | None = None,
    max_samples: int | None = None,
    shuffle: bool = True,
    drop_last: bool = True,
    modalities: tuple[Modality, ...] = ("radar", "map"),
    modality_weights: tuple[float, ...] | None = None,
    resolution: tuple[int, int] | None = None,
    random_window: bool = True,
    seed: int = 42,
    data_source: str | None = None,
    is_train: bool = True,
    wdinfo_path: str | None = None,
    lance_dataset_spec: "LanceMultiviewDatasetSpec | None" = None,  # noqa: F821 - internal Lance spec, typing only
    row_index_cache_tag: str | None = None,
    exclude_drives_path: str | None = None,
    exclude_drives_sha256: str | None = None,
    av_heldout_drives_path: str | None = None,
    av_heldout_drives_sha256: str | None = None,
    lance_column: str | None = None,
    lance_stream_id: str | None = None,
    lance_source_version: int | None = None,
    lance_spec_name: str | None = None,
    lance_cache_tag: str | None = None,
    **options: Any,
) -> DataLoader:
    """Build the dataloader used by ``scripts.train``.

    ``data_source="lance"`` reads processed radar/map assets from the pinned
    multiview table (``data/tokenizer/radar/lance_dataset.py``). The radar column is ``lance_column`` (host time
    ``radar_tokenizer_ars620_v1_assets``, sensor time ``radar_tokenizer_ars620_sensortime_v1_assets``, ...)
    or, when unset, the column that copies the WebDataset member the job
    would read (``COSMOS3_RADAR_BEV_STORAGE_KEY``); ``lance_stream_id`` / ``lance_source_version`` /
    ``lance_spec_name`` / ``lance_cache_tag`` override the column's registered values. ``lance_dataset_spec``
    (with ``row_index_cache_tag``) replaces the column's spec outright. ``data_source="wds"`` (or the legacy ``"mads"`` aliases)
    is deprecated (the bucket is being deleted; it logs a warning): it streams aligned outer WebDataset shards, for
    continuing a run that started on them.
    ``data_source="curated"`` retains direct clip-tar loading for local
    fixtures and the flat PBSS backfill.

    ``prepend_first_frame=False`` drops the historical duplicated first scan (every source).
    ``exclude_drives_path`` drops every clip of the listed drives: before decoding on WebDataset, and on Lance by
    replaying the pinned exclusion cache of that list (``lance_dataset.RADAR_LANCE_EXCLUSION_CACHES``);
    ``exclude_drives_sha256`` pins the list the config was rendered with.
    ``av_heldout_drives_path`` (``data_source="lance"`` only) additionally drops every clip of the active drives of a
    checked-in AV held-out list (``datasets/generator/lance/av_drive_exclusion.py``), through the same pinned exclusion
    caches; ``av_heldout_drives_sha256`` pins it.

    Keyword ``options`` (none by default, so a config without them renders as before; the radar tokenizer recipe
    sets ``in_order=False``, and its debug variant leaves it out):

    * ``in_order`` (``True``): ``False`` (ignored with ``num_workers=0``, which has no workers to interleave) lets the DataLoader hand out whichever worker's
      batch is ready first (``torch.utils.data.DataLoader(in_order=False)``), so one worker blocked on a slow
      object-store read no longer stalls its rank, and through the next collective every rank. Each worker's stream
      is unchanged; only the interleaving of the workers' batches changes, so the order is no longer reproducible
      run to run.
    * ``ranged_clip_reads`` (``False``; ``data_source="lance"`` only): read only the manifest and the sampled window's
      scans of each processed clip TAR with range reads (``ranged_clip_tar.RangedClipTar``) instead of the whole clip
      (60-850 MB for a few MB used). Same members, same bytes, same random draws: the samples are bit-identical.
    """
    unknown = set(options) - {"in_order", "ranged_clip_reads"}
    if unknown:
        raise TypeError(f"unknown build_radar_dataloader options {sorted(unknown)}")
    in_order = options.get("in_order", True)
    if not isinstance(in_order, bool):
        raise TypeError(f"in_order must be a bool, got {in_order!r}")
    ranged_clip_reads = options.get("ranged_clip_reads", False)
    if not isinstance(ranged_clip_reads, bool):
        raise TypeError(f"ranged_clip_reads must be a bool, got {ranged_clip_reads!r}")
    if not in_order and num_workers < 1:
        in_order = True  # one process reads every batch in order; there are no workers to interleave
    source = (data_source or os.environ.get("RADAR_TOKENIZER_DATA_SOURCE") or "lance").lower()
    if ranged_clip_reads and source != "lance":
        raise ValueError(f"ranged_clip_reads is implemented for data_source 'lance', not {source!r}")
    if exclude_drives_sha256 is not None and exclude_drives_path is None:
        raise ValueError("exclude_drives_sha256 needs exclude_drives_path")
    if av_heldout_drives_sha256 is not None and av_heldout_drives_path is None:
        raise ValueError("av_heldout_drives_sha256 needs av_heldout_drives_path")
    if av_heldout_drives_path is not None and source != "lance":
        raise ValueError(f"av_heldout_drives_path is implemented for data_source 'lance', not {source!r}")
    if exclude_drives_path is not None and source not in {"lance", "wds", "mads", "mads_large_v1", "mads_v1"}:
        raise ValueError(
            f"exclude_drives_path is implemented for the MADS streams (lance, wds), not data_source={source!r}"
        )
    lance_overrides = (lance_column, lance_stream_id, lance_source_version, lance_spec_name, lance_cache_tag)
    if source != "lance" and any(value is not None for value in lance_overrides):
        raise ValueError(f"lance_* options apply to data_source 'lance' only, not {source!r}")
    if source == "lance":
        # The Lance radar stream reads internal object stores; the public release raises here.
        raise ValueError("data_source 'lance' is not available in the public release")
    if source in {"wds", "mads", "mads_large_v1", "mads_v1"}:
        log.warning(
            f"DEPRECATED: radar tokenizer data_source={source!r} reads the WebDataset bucket, which is being deleted. "
            "Lance (data_source='lance', the default) reads the same clips; keep WebDataset only to continue a run "
            "that started on it."
        )
        if resolution is not None:
            raise ValueError("resolution overrides are unsupported for the MADS radar stream")
        return build_mads_radar_dataloader(
            batch_size=batch_size,
            num_workers=num_workers,
            num_source_frames=num_source_frames,
            prepend_first_frame=prepend_first_frame,
            max_samples=max_samples,
            shuffle=shuffle,
            drop_last=drop_last,
            modalities=modalities,
            modality_weights=modality_weights,
            is_train=is_train,
            wdinfo_path=wdinfo_path,
            exclude_drives_path=exclude_drives_path,
            exclude_drives_sha256=exclude_drives_sha256,
            in_order=in_order,
        )

    if source != "curated":
        raise ValueError(f"Unknown radar data_source {source!r}; expected lance, wds, or curated")

    dataset = RadarBevDataset(
        data_root=data_root,
        num_source_frames=num_source_frames,
        prepend_first_frame=prepend_first_frame,
        credential_path=credential_path,
        max_samples=max_samples,
        modalities=modalities,
        modality_weights=modality_weights,
        resolution=resolution,
        random_window=random_window,
    )
    sampler: DistributedSampler | None = None
    if dist.is_available() and dist.is_initialized():
        sampler = DistributedSampler(
            dataset,
            num_replicas=dist.get_world_size(),
            rank=dist.get_rank(),
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle if sampler is None else False,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=collate_radar_batch,
        **_in_order_kwargs(in_order),
    )

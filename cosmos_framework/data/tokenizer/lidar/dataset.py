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

"""Datasets for LiDAR tokenizer training."""

from __future__ import annotations

import os
from itertools import islice
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler, get_worker_info

from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    TOKENIZER_SAMPLE_FRAMES,
    crop_range_video_width,
    enforce_tokenizer_clip_length,
    find_lidar_samples,
    load_prepared_lidar_video_3ch,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.datasets.generator.multiview.multiview_data_source import (
    mads_v1_all_modalities_dataset_catalog,
)
from cosmos_framework.datasets.generator.multiview.multiview_dataset import (
    get_multiview_transfer_dataset,
)
from cosmos_framework.runtime.io.tokenizer.lidar_paths import (
    DEFAULT_CREDENTIAL_PATH,
    DEFAULT_DATA_ROOT,
    is_remote_uri,
    resolve_credential_path,
    s3_backend_args,
)
from cosmos_framework.runtime.logging import log


def _list_local_tars(data_root: Path) -> list[Path]:
    lidar_dir = data_root / "lidar"
    if lidar_dir.is_dir():
        return sorted(lidar_dir.glob("*.tar"))
    return sorted(data_root.glob("*.tar"))


def _sample_dict_from_video(
    video: torch.Tensor,
    frame_ids: list[int],
    key: str,
    *,
    range_projection: LidarRangeProjectionConfig,
) -> dict[str, Any]:
    semantic_video = crop_range_video_width(video, semantic_width=range_projection.semantic_width)  # [3,T,H,W]
    return {
        "video": video,
        "valid_mask": semantic_video[2:3].contiguous(),
        "target": semantic_video[:2].contiguous(),
        "frame_ids": torch.tensor(frame_ids, dtype=torch.int64),
        "__key__": key,
    }


class LidarRangeMapDataset(Dataset):
    """Load tokenizer clips from LidarGEN-style ``lidar/*.tar`` archives."""

    def __init__(
        self,
        data_root: str | Path | None = None,
        *,
        num_source_frames: int = TOKENIZER_SAMPLE_FRAMES,
        credential_path: str | None = None,
        max_samples: int | None = None,
        range_projection: LidarRangeProjectionConfig | None = None,
    ) -> None:
        self.num_source_frames = int(num_source_frames)
        self.range_projection = range_projection or LidarRangeProjectionConfig()
        root = str(data_root or os.environ.get("LIDAR_TOKENIZER_DATA_ROOT") or DEFAULT_DATA_ROOT)
        self.data_root = root
        self.backend_args = s3_backend_args(credential_path or resolve_credential_path(DEFAULT_CREDENTIAL_PATH))
        self.samples: list[str] = []

        if is_remote_uri(root):
            if self.backend_args is None:
                raise FileNotFoundError(f"Missing credentials for remote data root {root}")
            discovered = find_lidar_samples(root, backend_args=self.backend_args)
            self.samples = [str(s) for s in discovered]
        else:
            local_root = Path(root)
            tars = _list_local_tars(local_root)
            self.samples = [str(p) for p in tars]
            if not self.samples and local_root.is_dir():
                discovered = find_lidar_samples(str(local_root), backend_args=None)
                self.samples = [str(s) for s in discovered]

        if max_samples is not None:
            self.samples = self.samples[: int(max_samples)]

        if not self.samples:
            raise FileNotFoundError(
                f"No LiDAR tar samples under {root!r}; set LIDAR_TOKENIZER_DATA_ROOT or use data_source='mads'."
            )
        log.info(f"LidarRangeMapDataset: {len(self.samples)} samples from {root!r}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        source = self.samples[index]
        video, frame_ids = load_prepared_lidar_video_3ch(
            source,
            min_source_frame_id=0,
            max_source_frame_id=2**63 - 1,
            backend_args=self.backend_args if is_remote_uri(source) else None,
            max_frames_per_chunk=self.num_source_frames,
            prepend_first_frame=True,
            range_projection=self.range_projection,
        )
        video, frame_ids = enforce_tokenizer_clip_length(video, frame_ids, num_source_frames=self.num_source_frames)
        return _sample_dict_from_video(
            video,
            frame_ids,
            Path(str(source)).stem,
            range_projection=self.range_projection,
        )


def get_mads_lidar_tokenizer_dataset(
    *,
    is_train: bool = True,
    num_source_frames: int = TOKENIZER_SAMPLE_FRAMES,
    skip_missing_lidar: bool = True,
    range_projection: LidarRangeProjectionConfig | None = None,
) -> Any:
    """Build the existing multiview MADS dataset in tokenizer-training mode.

    The catalog is pinned to the all-modalities shards so every shard carries
    the LiDAR tars; the default catalog only guarantees camera tars, which
    leaves ``skip_missing_lidar`` dropping nearly every sample.
    """
    return get_multiview_transfer_dataset(
        dataset_name="mads_large_v1",
        is_train=is_train,
        num_video_frames=num_source_frames,
        camera_keys=(),
        single_caption_camera_name=None,
        camera_control_key_mapping=None,
        recipe_datacollection_name=None,
        dataset_catalog=mads_v1_all_modalities_dataset_catalog(),
        load_lidar=True,
        skip_missing_lidar=skip_missing_lidar,
        lidar_tokenizer_training=True,
        lidar_range_projection=range_projection or LidarRangeProjectionConfig(),
    )


def collate_lidar_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack fixed-shape LiDAR clips into a batch."""
    if not samples:
        raise ValueError("Cannot collate an empty LiDAR batch")
    for sample in samples:
        video = sample["video"]
        target = sample["target"]
        valid_mask = sample["valid_mask"]
        if video.ndim != 4 or video.shape[0] != 3:
            raise ValueError(f"Expected sample video [3,T,H,W_model], got {tuple(video.shape)}")
        if target.ndim != 4 or target.shape[0] != 2 or target.shape[1:3] != video.shape[1:3]:
            raise ValueError(f"Expected target [2,T,H,W_semantic], got {tuple(target.shape)}")
        if valid_mask.shape != (1, *target.shape[1:]):
            raise ValueError(f"Expected valid_mask [1,T,H,W_semantic] matching target, got {tuple(valid_mask.shape)}")
        if target.shape[-1] > video.shape[-1]:
            raise ValueError(
                f"Semantic target width cannot exceed model input width, got {target.shape[-1]} > {video.shape[-1]}"
            )
    videos = torch.stack([s["video"] for s in samples], dim=0)
    targets = torch.stack([s["target"] for s in samples], dim=0)
    masks = torch.stack([s["valid_mask"] for s in samples], dim=0)
    batch: dict[str, Any] = {
        "video": videos,
        "target": targets,
        "valid_mask": masks,
        "__key__": [s["__key__"] for s in samples],
    }
    if all("frame_ids" in s for s in samples):
        batch["frame_ids"] = torch.stack([s["frame_ids"] for s in samples], dim=0)
    return batch


class _WebDatasetIterable(torch.utils.data.IterableDataset):
    """Build and iterate the existing cosmos3 multiview WebDataset pipeline."""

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


def build_mads_lidar_dataloader(
    *,
    batch_size: int = 1,
    num_workers: int = 4,
    num_source_frames: int = TOKENIZER_SAMPLE_FRAMES,
    shuffle: bool = True,
    drop_last: bool = True,
    is_train: bool = True,
    max_samples: int | None = None,
    range_projection: LidarRangeProjectionConfig | None = None,
) -> DataLoader:
    """Iterable MADS v1 dataloader (WDS shards by rank; no DistributedSampler).

    ``max_samples`` is a global cap shared across distributed ranks and DataLoader workers.
    """
    del shuffle  # WDS distributor handles shuffle.
    dataset = _WebDatasetIterable(
        get_mads_lidar_tokenizer_dataset(
            is_train=is_train,
            num_source_frames=num_source_frames,
            range_projection=range_projection,
        ),
        max_samples=max_samples,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=collate_lidar_batch,
        drop_last=drop_last,
    )


def build_lidar_dataloader(
    *,
    data_root: str | Path | None = None,
    batch_size: int = 1,
    num_workers: int = 4,
    num_source_frames: int = TOKENIZER_SAMPLE_FRAMES,
    credential_path: str | None = None,
    max_samples: int | None = None,
    shuffle: bool = True,
    drop_last: bool = True,
    data_source: str | None = None,
    is_train: bool = True,
    range_projection: LidarRangeProjectionConfig | None = None,
) -> DataLoader:
    """Build the dataloader used by ``scripts.train``.

    ``data_source``:
      - ``"mads"`` (default): MADS v1 nested ``lidar/lidar_rangemap`` via WebDataset
      - ``"lidargen"``: standalone LidarGEN-style ``lidar/*.tar``
    """
    source = (data_source or os.environ.get("LIDAR_TOKENIZER_DATA_SOURCE") or "mads").lower()
    if source in {"mads", "mads_large_v1", "mads_v1"}:
        return build_mads_lidar_dataloader(
            batch_size=batch_size,
            num_workers=num_workers,
            num_source_frames=num_source_frames,
            shuffle=shuffle,
            drop_last=drop_last,
            is_train=is_train,
            max_samples=max_samples,
            range_projection=range_projection,
        )

    dataset = LidarRangeMapDataset(
        data_root=data_root,
        num_source_frames=num_source_frames,
        credential_path=credential_path,
        max_samples=max_samples,
        range_projection=range_projection,
    )
    sampler = None
    if dist.is_available() and dist.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=drop_last)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=collate_lidar_batch,
        drop_last=drop_last,
    )

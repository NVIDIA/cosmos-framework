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

"""LIBERO dataset for training from local storage, supporting multiple dataset roots."""

import random
from collections.abc import Callable
from typing import Literal

import torch
import torchvision.transforms.functional as F
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import Dataset

from cosmos_framework.datasets.generator.action.libero_semantics import (
    LiberoRotationConvention,
    build_libero_action,
    compute_libero_idle_frames,
    libero_action_dim,
    load_libero_action_normalizer,
)
from cosmos_framework.datasets.generator.action.training_view_keys import (
    LIBERO_IMAGE_VIEW,
    LIBERO_WRIST_VIEW,
)
from cosmos_framework.datasets.generator.action.utils.action_processing import (
    ActionNormalizationMethod,
    ActionNormalizer,
)
from cosmos_framework.datasets.generator.action.utils.domain_utils import get_domain_id
from cosmos_framework.datasets.generator.action.utils.image_augmentation import (
    apply_synchronized_image_augmentation,
    build_droid_image_augmentor,
)
from cosmos_framework.runtime.logging import log

# Canonical LIBERO LeRobot-v3 layout on the cosmos lustre share. This is the only
# supported cluster location for LIBERO; the older per-user dataset copies are retired.
LIBERO_REPO_IDS: list[str] = ["libero_10", "libero_object", "libero_spatial", "libero_goal"]


class LIBERODataset(Dataset):
    """
    A Dataset wrapper for LeRobot LIBERO dataset(s) designed for training from local storage.

    This dataset:
    - Loads data from local storage using LeRobotDataset
    - Supports multiple dataset roots that are concatenated into one dataset
    - Supports configurable camera modes (image, wrist_image, or concat_view)
    - Filters episodes for train/val split
    - Filters frames at episode boundaries (to avoid padding issues with delta timestamps)
    - Uses task descriptions from meta/tasks.parquet for ai_caption

    ``repo_id``/``root`` default to the canonical LIBERO LeRobot-v3 lustre layout
    (``LIBERO_REPO_IDS`` / ``LIBERO_ROOTS``). Pass ``root=None`` to let LeRobot resolve
    the repo from the HF cache instead.
    """

    def __init__(
        self,
        repo_id: str | list[str] = LIBERO_REPO_IDS,
        root: str | list[str] | None = None,
        image_size: int = 256,
        chunk_length: int = 16,  # must be divisible by 4
        fps: int = 10,  # IMPORTANT! LIBERO is at 20fps. If using backward_framewise in WAM mode, we have to match the fps.
        mode: str = "wam",
        video_backend: str | None = "torchcodec",
        download_videos: bool = False,
        force_cache_sync: bool = False,
        tolerance_s: float = 1e-4,
        split: str = "train",
        val_ratio: float = 0.01,
        seed: int = 0,
        # Camera configuration
        camera_mode: str = "image",  # 'image', 'wrist_image', or 'concat_view'
        # Action configuration
        action_space: str = "backward_framewise",  # "backward_anchored" or "backward_framewise"; legacy names accepted
        # rotation_space
        rotation_space: LiberoRotationConvention = "axisangle",
        # Native simulator frame or shared OpenCV-style EE frame used by midtraining.
        pose_coordinate_frame: Literal["native", "opencv"] = "native",
        # domain-aware configuration
        embodiment_type: str = "libero",
        action_normalization: ActionNormalizationMethod | None = None,
        apply_forward_clamp: bool = False,
        action_stats_path: str | None = None,
        skip_video_loading: bool = False,
        use_image_augmentation: bool = False,
    ) -> None:
        super().__init__()
        self._embodiment_type = embodiment_type
        self.domain_id = get_domain_id(embodiment_type)
        self.image_size = image_size
        self.chunk_length = chunk_length
        assert self.chunk_length % 4 == 0, "chunk_length must be divisible by 4"
        self.fps = fps
        self.mode = mode
        self.split = split.lower().strip()
        self.val_ratio = val_ratio
        self.seed = seed
        self.camera_mode = camera_mode.lower().strip()
        self.action_space = action_space
        self.rotation_space = rotation_space
        self.pose_coordinate_frame = pose_coordinate_frame
        self._pose_convention = self.action_space
        libero_action_dim(self.rotation_space)
        # When True, skip video decoding entirely: drop image keys from
        # delta_timestamps so LeRobot never touches the mp4, and return
        # ``video=None`` in __getitem__. Must be set at construction time
        # because LeRobotDataset is eagerly built in __init__.
        self._skip_video_loading = bool(skip_video_loading)
        self._use_image_augmentation = bool(use_image_augmentation and self.split == "train")
        self._image_augmentor: Callable[[torch.Tensor], torch.Tensor] | None = None

        self.action_normalizer: ActionNormalizer | None = load_libero_action_normalizer(
            action_normalization,
            embodiment_type=embodiment_type,
            action_space=self.action_space,
            rotation_space=self.rotation_space,
            apply_forward_clamp=apply_forward_clamp,
            action_stats_path=action_stats_path,
        )

        # Validate camera mode
        if self.camera_mode not in {"image", "wrist_image", "concat_view"}:
            raise ValueError(f"Unsupported camera_mode={camera_mode!r}. Use 'image', 'wrist_image', or 'concat_view'.")

        # Validate split
        if self.split not in {"train", "val", "valid", "validation", "eval", "test", "full"}:
            raise ValueError(f"Unsupported {split=}. Use train/val/full.")

        # Build delta timestamps based on camera mode
        dt = 1.0 / self.fps

        if self.fps != 20:
            log.warning(
                f"LIBERO is at 20fps. If using backward_framewise for WAM mode training, we have to match the fps. fps={self.fps}"
            )

        # Determine which image keys to use
        if self.camera_mode == "image":
            self.image_keys = [LIBERO_IMAGE_VIEW]
        elif self.camera_mode == "wrist_image":
            self.image_keys = [LIBERO_WRIST_VIEW]
        else:  # concat_view
            self.image_keys = [LIBERO_IMAGE_VIEW, LIBERO_WRIST_VIEW]

        # Build delta_timestamps for all keys (same convention as PushT: 0 to chunk_length)
        self.delta_timestamps: dict[str, list[float]] = {}
        if not self._skip_video_loading:
            video_timestamps = [0.0] if self.mode == "policy" else [i * dt for i in range(0, chunk_length + 1)]
            for key in self.image_keys:
                self.delta_timestamps[key] = video_timestamps
        self.delta_timestamps["observation.state"] = [i * dt for i in range(0, chunk_length + 1)]
        self.delta_timestamps["action"] = [i * dt for i in range(0, chunk_length + 1)]

        # Normalize repo_id and root to lists
        repo_id_list: list[str] = [repo_id] if isinstance(repo_id, str) else list(repo_id)
        root_list: list[str | None]
        if root is None:
            root_list = [None for _ in repo_id_list]
        elif isinstance(root, str):
            root_list = [root]
        else:
            root_list = [r for r in root]

        if len(repo_id_list) != len(root_list):
            raise ValueError(
                f"Length mismatch: repo_id has {len(repo_id_list)} items, root has {len(root_list)} items."
            )

        # Load all datasets
        self.datasets: list[LeRobotDataset] = []
        self.tasks_dfs: list = []  # Store tasks DataFrames for each dataset
        for rid, r in zip(repo_id_list, root_list):
            dataset = LeRobotDataset(
                repo_id=rid,
                root=r,
                delta_timestamps=self.delta_timestamps,  # type: ignore
                tolerance_s=tolerance_s,
                force_cache_sync=force_cache_sync,
                download_videos=download_videos,
                video_backend=video_backend,
                episodes=None,  # Load full dataset, filter later
            )
            if self._skip_video_loading:
                dataset.meta.info["features"] = {
                    key: value for key, value in dataset.meta.info["features"].items() if value.get("dtype") != "video"
                }
            self.datasets.append(dataset)
            self.tasks_dfs.append(dataset.meta.tasks)

        # Build index mapping: list of (dataset_idx, local_idx) for valid frames
        self.index_map: list[tuple[int, int, int]] = []  # (dataset_idx, local_idx, episode_idx)
        self._episode_boundaries: list[dict[int, tuple[int, int]]] = []
        self._episode_splits: list[tuple[set[int], set[int]]] = []

        total_episodes = 0
        total_frames = 0
        for ds_idx, dataset in enumerate(self.datasets):
            # Compute episode splits for this dataset
            train_eps, val_eps = self._compute_episode_splits_for_dataset(dataset)
            self._episode_splits.append((train_eps, val_eps))

            # Get episodes for current split
            split_episodes = self._get_split_episodes_for_dataset(ds_idx)

            # Build episode boundaries
            boundaries = self._build_episode_boundaries_for_dataset(dataset)
            self._episode_boundaries.append(boundaries)

            # Filter indices
            indices = self._filter_indices_for_dataset(ds_idx, dataset, split_episodes, boundaries)
            self.index_map.extend(indices)

            total_episodes += dataset.num_episodes
            total_frames += len(dataset)

        log.info(
            f"Loaded LIBERO dataset with {len(repo_id_list)} source(s) split={self.split!r} "
            f"camera_mode={self.camera_mode!r} "
            f"total_episodes={total_episodes} "
            f"total_frames={total_frames} "
            f"valid_indices={len(self.index_map)}"
        )

    def _compute_episode_splits_for_dataset(self, dataset: LeRobotDataset) -> tuple[set[int], set[int]]:
        """Compute train/val episode splits deterministically for a single dataset."""
        total_episodes = int(dataset.meta.total_episodes)

        if not (0.0 < self.val_ratio < 1.0):
            raise ValueError(f"{self.val_ratio=} must be in (0, 1).")

        n_val = max(1, int(round(total_episodes * self.val_ratio)))
        # val_eps = set(range(n_val))
        # train_eps = set(range(n_val, total_episodes))

        # Yihuai: Randomly select validation episodes instead of the first n_val episodes (otherwise task will be repeated)
        rng = random.Random(self.seed)  # To ensure validation episodes are the same on all ranks
        val_eps = set(rng.sample(range(total_episodes), n_val))
        train_eps = set(range(total_episodes)) - val_eps

        log.info(f"train_eps={train_eps}, val_eps={val_eps}")

        return train_eps, val_eps

    def _get_split_episodes_for_dataset(self, ds_idx: int) -> set[int]:
        """Get the episode set for the current split for a specific dataset."""
        train_eps, val_eps = self._episode_splits[ds_idx]
        if self.split in {"val", "valid", "validation", "eval", "test"}:
            return val_eps
        elif self.split == "train":
            return train_eps
        else:  # full
            return train_eps | val_eps

    def _build_episode_boundaries_for_dataset(self, dataset: LeRobotDataset) -> dict[int, tuple[int, int]]:
        """Build a dict of episode_index -> (start_frame, end_frame) for a single dataset."""
        boundaries: dict[int, tuple[int, int]] = {}
        for ep in dataset.meta.episodes:
            ep_idx = int(ep["episode_index"])  # type: ignore[index]
            start = int(ep["dataset_from_index"])  # type: ignore[index]
            end = int(ep["dataset_to_index"])  # type: ignore[index]
            boundaries[ep_idx] = (start, end)
        return boundaries

    def _filter_indices_for_dataset(
        self,
        ds_idx: int,
        dataset: LeRobotDataset,
        split_episodes: set[int],
        boundaries: dict[int, tuple[int, int]],
    ) -> list[tuple[int, int, int]]:
        """Filter valid indices for a single dataset, returning (dataset_idx, local_idx, episode_idx)."""
        index_map: list[tuple[int, int, int]] = []
        all_meta = list(dataset.meta.episodes)

        for ep_idx in split_episodes:
            if ep_idx >= len(all_meta):
                continue
            ep = all_meta[ep_idx]

            ep_start = int(ep["dataset_from_index"])  # type: ignore[index]
            ep_end = int(ep["dataset_to_index"])  # type: ignore[index]

            # Valid range: [start, end - chunk_length - 1] inclusive
            # We drop chunk_length frames at end to ensure we can query up to delta=chunk_length.
            start = ep_start
            end = ep_end - self.chunk_length - 1

            if end >= start:
                for local_idx in range(start, end + 1):
                    index_map.append((ds_idx, local_idx, ep_idx))

        return index_map

    def __len__(self) -> int:
        return len(self.index_map)

    def _get_task_description(self, ds_idx: int, item: dict) -> str:
        """Get task description for the current item from meta/tasks.parquet.

        The tasks.parquet has task descriptions as the DataFrame index (row labels)
        and task_index as an integer column. We look up by task_index and return
        the corresponding index name (the actual task description string).
        """
        task_idx = item.get("task_index")
        if task_idx is not None:
            if isinstance(task_idx, torch.Tensor):
                task_idx = task_idx.item()
            task_idx = int(task_idx)
            tasks_df = self.tasks_dfs[ds_idx]
            if task_idx in tasks_df["task_index"].values:
                row = tasks_df[tasks_df["task_index"] == task_idx].iloc[0]
                # The task description is the index name (row label), not a column value
                return str(row.name)
        raise ValueError(f"Task index {task_idx} not found in tasks.parquet for dataset {ds_idx}")

    def __getitem__(self, idx: int, _retry_count: int = 0) -> dict[str, torch.Tensor | str]:
        """Get a single item from the dataset."""
        max_retries = 10
        ds_idx, local_idx, ep_idx = self.index_map[idx]
        dataset = self.datasets[ds_idx]
        try:
            item = dataset[local_idx]
        except Exception as e:
            log.warning(
                f"Error loading item (retry {_retry_count}/{max_retries}): idx={idx}, ds_idx={ds_idx}, "
                f"local_idx={local_idx}, ep_idx={ep_idx}, repo_id={dataset.meta.repo_id}, error={e}"
            )
            if _retry_count >= max_retries:
                raise RuntimeError(f"Failed to load data after {max_retries} retries") from e
            new_idx = random.randint(0, len(self) - 1)
            return self.__getitem__(new_idx, _retry_count + 1)

        if self.mode == "joint":
            mode = random.choice(["forward_dynamics", "inverse_dynamics", "wam"])
        else:
            mode = self.mode

        # Get task description for ai_caption
        task_description = self._get_task_description(ds_idx, item)

        # Process video based on camera mode (skipped entirely when
        # skip_video_loading=True; image keys are also absent from
        # delta_timestamps so LeRobot never decoded them).
        video: torch.Tensor | None
        if self._skip_video_loading:
            video = None
        else:
            if self.camera_mode == "concat_view":
                # Load both cameras and concatenate horizontally
                video_1: torch.Tensor = item[LIBERO_IMAGE_VIEW]  # [T,C,H,W]
                video_2: torch.Tensor = item[LIBERO_WRIST_VIEW]  # [T,C,H,W]

                # Resize each if needed
                if video_1.shape[-1] != self.image_size or video_1.shape[-2] != self.image_size:
                    video_1 = F.resize(video_1, [self.image_size, self.image_size])  # [T,C,H,W]
                if video_2.shape[-1] != self.image_size or video_2.shape[-2] != self.image_size:
                    video_2 = F.resize(video_2, [self.image_size, self.image_size])  # [T,C,H,W]

                if self._use_image_augmentation:
                    if self._image_augmentor is None:
                        self._image_augmentor = build_droid_image_augmentor(*video_1.shape[-2:])
                    video_1, video_2 = apply_synchronized_image_augmentation(
                        [video_1, video_2], self._image_augmentor
                    )  # Each: [T,C,H,W]

                # Concatenate along width dimension (last dim for TCHW)
                video_tchw = torch.cat([video_1, video_2], dim=-1)  # (T, C, H, W*2)
            else:
                # Single camera mode
                image_key = self.image_keys[0]
                video_tchw = item[image_key]  # [T,C,H,W]

                # Resize if needed
                if video_tchw.shape[-1] != self.image_size or video_tchw.shape[-2] != self.image_size:
                    video_tchw = F.resize(video_tchw, [self.image_size, self.image_size])  # [T,C,H,W]

                if self._use_image_augmentation:
                    if self._image_augmentor is None:
                        self._image_augmentor = build_droid_image_augmentor(*video_tchw.shape[-2:])
                    (video_tchw,) = apply_synchronized_image_augmentation(
                        [video_tchw], self._image_augmentor
                    )  # [T,C,H,W]

            # LeRobot removes the temporal axis when policy mode requests only timestamp zero.
            if video_tchw.ndim == 3:
                video_tchw = video_tchw.unsqueeze(0)
            if video_tchw.ndim != 4:
                raise ValueError(f"Expected video in TCHW layout, got shape {tuple(video_tchw.shape)}")

            # Convert to uint8 and transpose to (C, T, H, W)
            video = (video_tchw * 255).clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3)

        # LIBERO frame-wise actions are 7D (6 DoF delta + gripper command).
        framewise_action: torch.Tensor = item["action"]  # [T+1,7]
        # State (raw): LIBERO state is 8D (6 DoF + 2 gripper states)
        state_raw: torch.Tensor = item["observation.state"]

        # Action: (T+1, D) -> (T, D)
        # LIBERO action format: [x, y, z, ax, ay, az, gripper] (7D) where (ax,ay,az) is axis-angle
        action = build_libero_action(
            state_raw,
            framewise_action,
            action_space=self.action_space,
            rotation_space=self.rotation_space,
        )  # [T,D]

        # Compute idle_frames from the raw (un-normalized) action, only when the
        # action layout has correct per-frame idle semantics (frame_wise_relative
        # ⇔ backward_framewise). The other action_spaces ("relative",
        # "absolute") encode per-frame motion differently and would not give
        # meaningful idle counts under the same threshold check.
        idle_frames = compute_libero_idle_frames(
            action,
            action_space=self.action_space,
            rotation_space=self.rotation_space,
        )  # [] or None

        # Index
        key = torch.tensor([local_idx], dtype=torch.long)

        if self.camera_mode == "image":
            viewpoint = "third_person_view"
        elif self.camera_mode == "wrist_image":
            viewpoint = "wrist_view"
        else:
            viewpoint = "concat_view"

        result: dict[str, torch.Tensor | str] = {
            "source_repo_id": dataset.meta.repo_id,
            "video": video,
            "action": action,
            "conditioning_fps": torch.tensor(self.fps, dtype=torch.long),
            "prompt": task_description,
            "ai_caption": task_description,
            "mode": mode,
            "state": state_raw,
            "action_space": self.action_space,
            "rotation_space": self.rotation_space,
            "pose_coordinate_frame": self.pose_coordinate_frame,
            "__key__": key,
            "domain_id": torch.tensor(self.domain_id, dtype=torch.long),
            "viewpoint": viewpoint,
        }
        if idle_frames is not None:
            result["idle_frames"] = idle_frames

        if self.camera_mode == "concat_view" and not self._skip_video_loading:
            result["additional_view_description"] = (
                "The left half shows the third-person view; the right half shows the wrist-mounted camera."
            )

        return result

    @property
    def action_dim(self) -> int:
        return libero_action_dim(self.rotation_space)

    def get_action_normalizer(
        self,
        _sample: dict[str, torch.Tensor | str] | None = None,
    ) -> ActionNormalizer | None:
        """Return the configured action normalizer for transform-time preprocessing."""
        return self.action_normalizer

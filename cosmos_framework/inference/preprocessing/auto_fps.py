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

"""Repository-owned camera FPS policy for Auto inference; no checkpoint edits required.

Ported from the public cosmos-framework ``inference/common/auto_fps.py`` (PR #323 / #414): the released Auto camera
models condition on a fixed 30 FPS clock, while ``output_fps`` only retimes the saved RGB videos.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from omegaconf import DictConfig, OmegaConf, open_dict

# The exporter's caption-layout keys (tools/export/multiview_captions.py); spelled here so the request path does not
# import export tooling. A published root config.json records them beside the model block.
JOINT_CAM_LIDAR_TASK = "av_joint_camera_lidar_transfer"
PER_VIEW_CAPTION_TASK_KEY = "per_view_caption_task"

AUTO_CAMERA_FPS = 30
AUTO_CAPTION_TASKS = frozenset({JOINT_CAM_LIDAR_TASK, "av_multiview_transfer"})
AUTO_REPOSITORIES = frozenset({"nvidia/Cosmos3-Nano-Transfer-Auto", "nvidia/Cosmos3-Nano-Sim-Auto"})


def exported_caption_task(metadata: Any) -> str | None:
    """The tokenizer task the per-view captions were trained under, if the export recorded it."""
    if metadata is None:
        return None
    if isinstance(metadata, Mapping):
        task = metadata.get(PER_VIEW_CAPTION_TASK_KEY)
    else:
        task = getattr(metadata, PER_VIEW_CAPTION_TASK_KEY, None)
    return task if isinstance(task, str) and task else None


def auto_camera_fps(metadata: Any, *, repository: str | None = None) -> int | None:
    """Identify Auto by its existing task metadata, or an exact official HF repository ID.

    Both released Auto snapshots record the joint task, including when used for RGB-only
    generation. The plain multiview task covers camera-only Auto exports. A local directory
    name, view count, LiDAR tokenizer or base_fps alone does not identify an Auto checkpoint.
    This policy lives in inference code, not in the immutable checkpoint's config.json.
    """
    if exported_caption_task(metadata) in AUTO_CAPTION_TASKS or repository in AUTO_REPOSITORIES:
        return AUTO_CAMERA_FPS
    return None


def attach_auto_camera_fps(model_config: Any, camera_fps: int | None) -> None:
    """Record the inference-only Auto camera clock on the runtime model config.

    A config exported from a training run is a struct-mode OmegaConf node typed by the training config class, which
    refuses unknown keys; the key is added with struct mode lifted for this assignment only. The checkpoint files are
    never modified.
    """
    if isinstance(model_config, DictConfig):
        with open_dict(model_config):
            model_config["_auto_camera_fps"] = camera_fps
        return
    setattr(model_config, "_auto_camera_fps", camera_fps)


def request_settings(view: Mapping[str, Any], *, repository: str | None = None, metadata: Any = None) -> DictConfig:
    """The model settings requests are resolved against, carrying the Auto camera clock of the published document.

    The exported caption task is read from the view when a document carries it at its root, else from ``metadata``:
    the published snapshot's root ``config.json`` (``snapshot.config``), which the projected view does not keep.
    """
    settings = OmegaConf.create(view["model"]["config"])
    camera_fps = auto_camera_fps(view, repository=repository)
    if camera_fps is None and metadata is not None:
        camera_fps = auto_camera_fps(metadata, repository=repository)
    attach_auto_camera_fps(settings, camera_fps)
    return settings

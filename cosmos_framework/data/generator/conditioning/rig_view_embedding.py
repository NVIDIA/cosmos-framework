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

"""Physical rig identity for camera-major control and target token grids."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.configs.base.defaults.multiview_attention import RADARS
from cosmos_framework.datasets.generator.multiview.camera_attributes import CAMERA_VIEW_MAPPING

# Rows a table indexed by canonical camera ids needs: one per camera of the canonical rig, plus the
# final row that ``vision_view_ids`` reserves for LiDAR.
CANONICAL_RIG_NUM_EMBEDDINGS: int = len(CAMERA_VIEW_MAPPING) + 1


def canonical_camera_ids(camera_names: Sequence[str]) -> frozenset[int]:
    """The canonical camera ids of ``camera_names``, the ids a rig writes to ``view_indices_selection``."""
    unknown = [name for name in camera_names if name not in CAMERA_VIEW_MAPPING]
    if unknown:
        raise ValueError(f"{unknown!r} are not canonical cameras; expected names from {tuple(CAMERA_VIEW_MAPPING)}.")
    return frozenset(CAMERA_VIEW_MAPPING[name] for name in camera_names)


def build_radar_camera_visibility(
    radar_visible_cameras: Mapping[str, Sequence[str]] | None,
) -> torch.Tensor | None:
    """Resolve physical radar and camera IDs once. The last column represents a non-rig camera."""
    if radar_visible_cameras is None:
        return None
    # Unlisted radars see every camera, including a non-rig view. A listed radar sees only its named cameras.
    visible = torch.ones((len(RADARS), len(CAMERA_VIEW_MAPPING) + 1), dtype=torch.bool, device="cpu")  # [R,V+1]
    for radar, cameras in radar_visible_cameras.items():
        try:
            slot = RADARS.index(radar)
            camera_ids = sorted(canonical_camera_ids(cameras))
        except ValueError as error:
            raise ValueError(f"mask.radar_visible_cameras[{radar!r}]: {error}") from error
        visible[slot] = False  # [V+1]
        visible[slot, camera_ids] = True  # [V_selected]
    return visible


def vision_view_ids(
    data_batch: dict[str, Any],
    *,
    batch_size: int,
    item_counts: list[int] | None,
    views_per_item: list[int] | None,
    num_embeddings: int,
) -> list[torch.Tensor]:  # returns one [V] ID tensor per vision item
    """Repeat canonical camera IDs; an explicit singleton -1 denotes a non-rig video."""
    raw_ids = data_batch.get("view_indices_selection")
    if raw_ids is None or len(raw_ids) != batch_size:
        raise ValueError(
            "Physical camera ids (rig view embeddings, mask.radar_visible_cameras) require "
            "view_indices_selection for every RGB sample"
        )
    counts = item_counts if item_counts is not None else [1] * batch_size
    result: list[torch.Tensor] = []
    for sample_ids, count in zip(raw_ids, counts, strict=True):
        ids = torch.as_tensor(sample_ids, dtype=torch.long).reshape(-1)  # [V]
        is_non_rig = ids.numel() == 1 and ids.item() == -1
        if not is_non_rig and (ids.numel() == 0 or bool(((ids < 0) | (ids >= num_embeddings - 1)).any())):
            raise ValueError(
                "RGB view IDs must be canonical camera IDs or a singleton -1 for non-rig video; "
                "the final embedding is reserved for LiDAR"
            )
        for _ in range(count):
            if views_per_item is not None and ids.numel() != views_per_item[len(result)]:
                raise ValueError("Physical camera IDs do not match the encoded camera count")
            result.append(ids)
    return result

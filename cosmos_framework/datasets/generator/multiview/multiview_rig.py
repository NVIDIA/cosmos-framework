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

"""How one camera rig names its cameras and their columns on a multiview table.

A rig is the domain-specific half of a multiview source: which cameras exist, what
they are called in the table, and how a caption should introduce them. Everything
else about reading a multiview table -- replay, packing, augmentation -- is the same
whether the cameras ride on a car or a robot, so keeping the rig as data lets one
dataloader serve every domain.

Attach a rig to the ``LanceMultiviewDatasetSpec`` that describes the table. A new
domain then registers its own rig instead of being added to a hardcoded list of
recognized source names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


def _validate_covers_cameras(
    mapping: Mapping[str, object], cameras: Sequence[str], *, rig_name: str, field_name: str
) -> None:
    """Require a per-camera mapping to name every camera in the rig."""
    missing = [camera for camera in cameras if camera not in mapping]
    if missing:
        raise ValueError(f"Rig {rig_name!r} is missing {field_name} entries for cameras: {missing}.")


@dataclass
class MultiviewRig:
    """The per-camera naming conventions of one multiview source.

    Mappings may cover more cameras than ``cameras`` lists, so a rig can be reused by
    a table exposing a subset of the same physical sensors; they may not cover fewer.

    ``control_key_mapping`` names a pre-rendered control stream per camera, such as an
    AV world-scenario map. Domains with no such render leave it ``None`` and condition
    on vision controls derived from or stored alongside the RGB instead.

    ``camera_attributes`` is read only by the explicit-view caption format, so a rig that
    does not use that format may leave it ``None``.

    Deliberately not frozen, even though a rig is a shared module-level constant nobody
    should mutate. A rig travels inside the training config, and the trainer writes that
    config to YAML at startup: OmegaConf turns a frozen dataclass into a read-only node,
    and the serializer rewrites every leaf it visits, so freezing this crashes every
    multiview run before its first step. ``LanceAudioCaptionSpec`` carries the same
    constraint for the same reason.
    """

    name: str
    cameras: tuple[str, ...]
    stream_id_mapping: Mapping[str, str]
    video_key_mapping: Mapping[str, str]
    caption_key_mapping: Mapping[str, str]
    view_mapping: Mapping[str, int]
    caption_prefix_mapping: Mapping[str, str]
    caption_probability: Mapping[str, float]
    control_key_mapping: Mapping[str, str] | None = None
    camera_attributes: Mapping[str, Mapping[str, str | int]] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Rig name must not be empty.")
        if not self.cameras:
            raise ValueError(f"Rig {self.name!r} must list at least one camera.")
        # OmegaConf materializes a tuple field as a list when it rebuilds the dataclass
        # from a saved config, so normalize what crosses that boundary back.
        self.cameras = tuple(self.cameras)
        duplicates = sorted({camera for camera in self.cameras if self.cameras.count(camera) > 1})
        if duplicates:
            raise ValueError(f"Rig {self.name!r} lists duplicate cameras: {duplicates}.")
        for field_name in (
            "stream_id_mapping",
            "video_key_mapping",
            "caption_key_mapping",
            "view_mapping",
            "caption_prefix_mapping",
        ):
            _validate_covers_cameras(getattr(self, field_name), self.cameras, rig_name=self.name, field_name=field_name)
        for optional_field in ("control_key_mapping", "camera_attributes"):
            mapping = getattr(self, optional_field)
            if mapping is not None:
                _validate_covers_cameras(mapping, self.cameras, rig_name=self.name, field_name=optional_field)
        if not self.caption_probability:
            raise ValueError(f"Rig {self.name!r} must give at least one caption style a probability.")

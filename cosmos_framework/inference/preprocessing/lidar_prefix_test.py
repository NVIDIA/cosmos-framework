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
"""The measured LiDAR prefix loaders (retirement row 2, map 3b): legacy's transfer_test.py nodes for _load_joint_lidar_condition /
load_lidar_condition (:2763-2870 at T''' b1aaf43d432) over the route's readers, plus the prepared-tensor arm and the published
compression check."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.inference.preprocessing import lidar_prefix

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _lidar(condition_path: Path, count: int) -> SimpleNamespace:
    return SimpleNamespace(condition_path=str(condition_path), num_conditional_sweeps=count)


def _write_rangemap_tar(path: Path, frame_ids: list[int], *, with_intensity: bool = True) -> None:
    """A sparse MADS rangemap tar in control.tar's member layout (<clip>.<frame:06d>.lidar_{row,col,range[,intensity]}.npz)."""
    with tarfile.open(path, "w") as archive:
        for frame_id in frame_ids:
            arrays = {"row": [0], "col": [0], "range": [20.0 + frame_id], "intensity": [0.25]}
            if not with_intensity:
                arrays.pop("intensity")
            for kind, values in arrays.items():
                payload = io.BytesIO()
                np.savez(payload, np.asarray(values))
                member = tarfile.TarInfo(f"clip.{frame_id:06d}.lidar_{kind}.npz")
                member.size = len(payload.getvalue())
                archive.addfile(member, io.BytesIO(payload.getvalue()))


def test_joint_lidar_prefix_tensor_preserves_metric_values_and_rejects_short_input(tmp_path: Path) -> None:
    """transfer_test.py:2763: the .pt arm keeps metric range / unit intensity / validity, pads the semantic width; the count bounds."""
    projection = LidarRangeProjectionConfig(semantic_width=8, model_width=16)
    path = tmp_path / "measured.pt"
    measured = torch.zeros(3, 2, 128, 8)  # [C,T,H,W_semantic]
    measured[0] = 20.0  # meters
    measured[1] = 0.25  # unit intensity
    measured[2] = 1.0  # validity
    torch.save(measured, path)
    clip = lidar_prefix.joint_lidar_condition(
        _lidar(path, 2), num_lidar_sweeps=5, control_frame_ids=None, range_projection=projection
    )  # [C,T,H,W_model]
    assert clip.shape == (3, 2, 128, 16)
    torch.testing.assert_close(clip[..., 4:-4], measured)
    with pytest.raises(ValueError, match=r"must contain \[3,3,H,W\]"):
        lidar_prefix.joint_lidar_condition(
            _lidar(path, 3), num_lidar_sweeps=5, control_frame_ids=None, range_projection=projection
        )
    with pytest.raises(ValueError, match="leave at least one"):
        lidar_prefix.joint_lidar_condition(
            _lidar(path, 5), num_lidar_sweeps=5, control_frame_ids=None, range_projection=projection
        )
    with pytest.raises(ValueError, match="requires temporal compression factor 1"):
        lidar_prefix.joint_lidar_condition(
            _lidar(path, 2),
            num_lidar_sweeps=5,
            control_frame_ids=None,
            range_projection=projection,
            published_temporal_compression=4,
        )
    assert (
        lidar_prefix.joint_lidar_condition(
            SimpleNamespace(condition_path=None, num_conditional_sweeps=1),
            num_lidar_sweeps=5,
            control_frame_ids=None,
            range_projection=projection,
        )
        is None
    )
    with pytest.raises(ValueError, match="metric 3-channel .pt clip or a MADS lidar_rangemap .tar"):
        lidar_prefix.load_lidar_condition(
            tmp_path / "measured.npy", count=1, range_projection=projection, control_frame_ids=None
        )


def test_joint_lidar_prefix_tensor_is_refused_against_a_control_that_recorded_source_ids(tmp_path: Path) -> None:
    """transfer_test.py:2790: a tensor prefix carries no IDs, so beside a .tar control the window is unprovable."""
    projection = LidarRangeProjectionConfig(semantic_width=8, model_width=16)
    path = tmp_path / "measured.pt"
    torch.save(torch.ones(3, 2, 128, 8), path)  # [C,T,H,W_semantic]
    with pytest.raises(ValueError, match="records no source frame IDs"):
        lidar_prefix.joint_lidar_condition(
            _lidar(path, 2),
            num_lidar_sweeps=5,
            control_frame_ids=torch.tensor([0, 3, 6, 9, 12]),  # [T]
            range_projection=projection,
        )
    # the same clip is served where the control records no IDs either
    clip = lidar_prefix.joint_lidar_condition(
        _lidar(path, 2), num_lidar_sweeps=5, control_frame_ids=None, range_projection=projection
    )
    assert clip.shape == (3, 2, 128, 16)


def test_joint_lidar_prefix_archive_aligns_source_ids_and_keeps_measured_intensity(tmp_path: Path) -> None:
    """transfer_test.py:2812: the .tar arm reads the control's prefix ids with measured intensity (with_intensity=True,
    prepend_first_frame=False) and refuses ids that do not match the control prefix; a map tar without intensity is refused."""
    path = tmp_path / "lidar_rangemap.tar"
    _write_rangemap_tar(path, [0, 3, 6])
    projection = LidarRangeProjectionConfig(semantic_width=1800, model_width=1808)
    clip = lidar_prefix.joint_lidar_condition(
        _lidar(path, 1),
        num_lidar_sweeps=3,
        control_frame_ids=torch.tensor([3, 6, 9]),  # [T]
        range_projection=projection,
    )  # [C,T_prefix,H,W_model]
    assert clip.shape == (3, 1, 128, 1808)
    assert clip[0, 0, 0, 4].item() == 23.0
    assert clip[1, 0, 0, 4].item() == 0.25
    assert clip[2, 0, 0, 4].item() == 1.0
    with pytest.raises(ValueError, match="do not match control prefix"):
        lidar_prefix.joint_lidar_condition(
            _lidar(path, 2),
            num_lidar_sweeps=3,
            control_frame_ids=torch.tensor([0, 6, 9]),  # [T]
            range_projection=projection,
        )
    # a control without ids: the tar's own first sweeps
    first = lidar_prefix.load_lidar_condition(path, count=2, range_projection=projection, control_frame_ids=None)
    assert first.shape[:3] == (3, 2, 128) and first[0].amax(dim=(1, 2)).tolist() == [20.0, 23.0]  # sweeps 0 and 3
    with pytest.raises(ValueError, match="needs 4 sweeps, got 3"):
        lidar_prefix.load_lidar_condition(path, count=4, range_projection=projection, control_frame_ids=None)
    hdmap = tmp_path / "control.tar"
    _write_rangemap_tar(hdmap, [0, 3], with_intensity=False)
    with pytest.raises(ValueError, match="missing \\['intensity'\\]"):
        lidar_prefix.load_lidar_condition(hdmap, count=1, range_projection=projection, control_frame_ids=None)


def test_the_prepared_tensor_arm_reads_only_the_first_sweep(tmp_path: Path) -> None:
    """inference_simulation.py:593-597: the control reader with max_frames=1 on lidar_condition_path, conformed to the model width."""
    projection = LidarRangeProjectionConfig(semantic_width=8, model_width=16)
    path = tmp_path / "target.pt"
    clip = torch.rand(3, 4, 128, 8)
    torch.save(clip, path)
    prefix = lidar_prefix.prepared_lidar_condition(path, range_projection=projection)
    assert prefix.shape == (3, 1, 128, 16)
    torch.testing.assert_close(prefix[..., 4:-4], clip[:, :1])

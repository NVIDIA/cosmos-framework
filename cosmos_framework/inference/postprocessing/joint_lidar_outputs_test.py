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

"""CPU delegation checks; port-shaped fixtures do not claim a live codec or joint sampler."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from safetensors.torch import load_file

from cosmos_framework.contracts.model import OmniCompositionPort
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.inference.postprocessing.joint_lidar_outputs import save_lidar_latent_outputs
from cosmos_framework.inference.postprocessing.lidar_outputs import save_lidar_range_view

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("batched", [False, True])
def test_native_decode_port_and_original_writer_preserve_values_and_sweep_clock(
    tmp_path: Path, batched: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    latent = torch.zeros((1, 128, 2, 8, 113) if batched else (128, 2, 8, 113))
    decoded = torch.ones(1, 3, 2, 128, 1808)
    decoded[:, 0] *= 20.0
    decoded[:, 1] *= 0.25
    ids = torch.tensor([0, 3], dtype=torch.int64)
    projection = LidarRangeProjectionConfig(semantic_width=1800, model_width=1808)
    received = []

    def decode(value: torch.Tensor) -> torch.Tensor:
        received.append(value)
        return decoded

    import cosmos_framework.inference.postprocessing.joint_lidar_outputs as adapter

    writer_devices = []

    def write(
        value: torch.Tensor,
        path: Path,
        *,
        range_projection: LidarRangeProjectionConfig,
        frame_ids: torch.Tensor | None = None,
    ) -> Path:
        writer_devices.append(value.device.type)
        return save_lidar_range_view(value, path, range_projection=range_projection, frame_ids=frame_ids)

    monkeypatch.setattr(adapter, "save_lidar_range_view", write)
    pipeline = cast(OmniCompositionPort, SimpleNamespace(decode_lidar=decode))
    file = tmp_path / "adapter.safetensors"
    assert save_lidar_latent_outputs(pipeline, [latent], [file], range_projection=projection, frame_ids=[ids]) == [file]
    assert writer_devices == ["cpu"]
    assert received[0].shape == (1, 128, 2, 8, 113)
    assert received[0].data_ptr() == latent.data_ptr()
    reference = save_lidar_range_view(
        decoded, tmp_path / "direct.safetensors", range_projection=projection, frame_ids=ids
    )
    actual, expected = load_file(file), load_file(reference)
    assert actual.keys() == expected.keys()
    for key in actual:
        assert actual[key].dtype == expected[key].dtype
        assert torch.equal(actual[key], expected[key])
    assert torch.equal(actual["frame_ids"], ids)


def test_incomplete_output_metadata_fails_before_decode(tmp_path: Path) -> None:
    pipeline = cast(OmniCompositionPort, SimpleNamespace())
    with pytest.raises(ValueError, match="one LiDAR latent"):
        save_lidar_latent_outputs(
            pipeline,
            [],
            [tmp_path / "missing.safetensors"],
            range_projection=LidarRangeProjectionConfig(),
            frame_ids=[],
        )


def test_native_decode_failure_is_preserved(tmp_path: Path) -> None:
    def decode(value: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("native decode failed")

    pipeline = cast(OmniCompositionPort, SimpleNamespace(decode_lidar=decode))
    with pytest.raises(RuntimeError, match="native decode failed"):
        save_lidar_latent_outputs(
            pipeline,
            [torch.zeros(128, 2, 8, 113)],
            [tmp_path / "missing.safetensors"],
            range_projection=LidarRangeProjectionConfig(),
            frame_ids=[torch.tensor([0, 3])],
        )

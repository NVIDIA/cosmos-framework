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

"""Local and remote tokenizer statistics use the same torch payload format."""

import io
from pathlib import Path
from unittest import mock

import pytest
import torch

from cosmos_framework.runtime.io import easy_io
from cosmos_framework.trainer.pipelines.tokenizer.lidar.pipeline import LidarTokenizerPipeline
from cosmos_framework.trainer.pipelines.tokenizer.radar.pipeline import RadarTokenizerPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture(params=[LidarTokenizerPipeline, RadarTokenizerPipeline])
def model(request: pytest.FixtureRequest) -> LidarTokenizerPipeline | RadarTokenizerPipeline:
    result = request.param.__new__(request.param)
    torch.nn.Module.__init__(result)
    result.latent_mean = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True).reshape(1, 2, 1, 1, 1)
    result.latent_std = torch.tensor([3.0, 4.0], dtype=torch.float64).reshape(1, 2, 1, 1, 1)
    if isinstance(result, LidarTokenizerPipeline):
        result.min_range = torch.tensor(1.0)
        result.max_range = torch.tensor(100.0)
    return result


@pytest.mark.parametrize("destination", ["s3://test-bucket/stats.pt", "gs://test-bucket/stats"])
def test_cloud_export_preserves_uri_and_torch_payload(
    model: LidarTokenizerPipeline | RadarTokenizerPipeline,
    destination: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    backend = mock.Mock()
    uploads: dict[str, bytes] = {}

    def capture_upload(buffer: io.BytesIO, uri: str) -> None:
        uploads[uri] = buffer.getvalue()

    backend.put.side_effect = capture_upload
    monkeypatch.setattr(easy_io, "get_file_backend", mock.Mock(return_value=backend))

    model.export_latent_stats(destination)

    backend.put.assert_called_once()
    _, saved_uri = backend.put.call_args.args
    assert saved_uri == destination
    assert list(tmp_path.iterdir()) == []
    remote_payload = torch.load(io.BytesIO(uploads[destination]), weights_only=True)
    local_path = tmp_path / "nested" / "stats.pt"
    model.export_latent_stats(local_path)
    local_payload = torch.load(local_path, weights_only=True)
    assert remote_payload.keys() == local_payload.keys()
    for key in remote_payload:
        torch.testing.assert_close(remote_payload[key], local_payload[key])
    torch.testing.assert_close(remote_payload["mean"], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(remote_payload["std"], torch.tensor([3.0, 4.0]))
    assert not remote_payload["mean"].requires_grad
    if isinstance(model, LidarTokenizerPipeline):
        assert remote_payload["min_range"] == 1.0
        assert remote_payload["max_range"] == 100.0

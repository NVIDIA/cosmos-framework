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

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp

import cosmos_framework.callbacks.lidar_patch_warm_start as warm_start_module
from cosmos_framework.callbacks.lidar_patch_warm_start import (
    LidarPatchWarmStart,
    expand_lidar_projection,
)
from cosmos_framework.data.sequence_packing.common.sequence import PackedSequenceBuilder

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _projection_model(channels: int = 6) -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(
            diffusion_expert_config=SimpleNamespace(lidar_patch_spatial_hw=(1, 2)),
            ema=SimpleNamespace(enabled=True),
        ),
        **{
            network: torch.nn.ModuleDict(
                {"lidar2llm": torch.nn.Linear(channels, 4), "llm2lidar": torch.nn.Linear(4, channels)}
            )
            for network in ("net", "net_ema")
        },
    )


def _projection_parameters(model: SimpleNamespace) -> dict[str, torch.nn.Parameter]:
    return {
        f"{network}.{name}": parameter
        for network in ("net", "net_ema")
        for name, parameter in getattr(model, network).named_parameters()
    }  # dict[str, Tensor[H,C], Tensor[C,H], Tensor[H] or Tensor[C]]


def test_expanded_heads_preserve_mean_embedding_and_duplicate_predictions() -> None:
    torch.manual_seed(5)
    left = torch.randn(7, 128)  # [N,C]
    right = torch.randn(7, 128)  # [N,C]
    input_weight = torch.randn(16, 128)  # [H,C]
    output_weight = torch.randn(128, 16)  # [C,H]
    input_bias = torch.randn(16)  # [H]
    output_bias = torch.randn(128)  # [C]
    input12 = expand_lidar_projection("net.lidar2llm.weight", input_weight)  # [H,2*C]
    bias12 = expand_lidar_projection("net.lidar2llm.bias", input_bias)  # [H]
    packed = torch.cat((left, right), dim=-1)  # [N,2*C]
    embedding = torch.nn.functional.linear(packed, input12, bias12)  # [N,H]
    expected = torch.nn.functional.linear((left + right) / 2, input_weight, input_bias)  # [N,H]
    torch.testing.assert_close(embedding, expected)
    output12 = expand_lidar_projection("net_ema.llm2lidar.weight", output_weight)  # [2*C,H]
    out_bias12 = expand_lidar_projection("net_ema.llm2lidar.bias", output_bias)  # [2*C]
    predicted = torch.nn.functional.linear(embedding, output12, out_bias12).reshape(7, 2, 128)  # [N,2,C]
    original = torch.nn.functional.linear(embedding, output_weight, output_bias)  # [N,C]
    torch.testing.assert_close(predicted[:, 0], original)
    torch.testing.assert_close(predicted[:, 1], original)


@pytest.mark.parametrize("checkpoint_path,iteration", [("s3://newrun/iter_000000500/", 500), (None, 0)])
def test_patch_adapter_does_not_touch_resumed_run(checkpoint_path: str | None, iteration: int) -> None:
    model = _projection_model()
    parameters = _projection_parameters(model)
    before = {name: parameter.detach().clone() for name, parameter in parameters.items()}  # same shapes
    callback = LidarPatchWarmStart("s3://source/checkpoints/iter_000001500/", "unused")
    callback.on_load_checkpoint_end(model, iteration=iteration, checkpoint_path=checkpoint_path)
    for name, parameter in parameters.items():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


def test_patch_adapter_rejects_mismatched_fresh_warm_start() -> None:
    callback = LidarPatchWarmStart("s3://source/checkpoints/iter_000001500/", "unused")
    with pytest.raises(ValueError, match="skipped LiDAR projection heads remain randomly initialized"):
        callback.on_load_checkpoint_end(
            _projection_model(), iteration=0, checkpoint_path="s3://override/checkpoints/iter_000002000/"
        )


def _run_distributed_patch_adapter(rank: int, directory: str, failure: str | None) -> None:
    root = Path(directory)
    dist.init_process_group(
        "gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    try:
        model = _projection_model()
        parameters = _projection_parameters(model)
        before = {name: parameter.detach().clone() for name, parameter in parameters.items()}  # same shapes

        def reader(_credential_path: str, checkpoint_path: str) -> dcp.FileSystemReader:
            assert rank == 0, "Only rank zero should access checkpoint storage"
            return dcp.FileSystemReader(checkpoint_path)

        callback = LidarPatchWarmStart(str(root), "unused")
        with patch.object(warm_start_module, "S3StorageReader", side_effect=reader) as storage:
            if failure is None:
                callback.on_load_checkpoint_end(model, checkpoint_path=str(root) + "/")
                for index, (name, parameter) in enumerate(parameters.items()):
                    scale = 0.5 if name.endswith("lidar2llm.weight") else 1.0
                    expected = torch.full_like(parameter, (index + 1) * scale)  # [*parameter.shape]
                    torch.testing.assert_close(parameter, expected)
            else:
                expected_error = {
                    "metadata": "FileNotFoundError",
                    "missing_ema": "KeyError",
                    "load": "CheckpointException",
                    "shape": "ValueError",
                }[failure]
                with pytest.raises(RuntimeError, match=f"LiDAR patch adaptation failed.*{expected_error}") as error:
                    callback.on_load_checkpoint_end(model, checkpoint_path=str(root))
                messages: list[str | None] = [None, None]
                dist.all_gather_object(messages, str(error.value))
                assert messages[0] == messages[1]
                for name, parameter in parameters.items():
                    torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
            assert storage.call_count == (1 if rank == 0 else 0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU distributed regression requires Gloo")
@pytest.mark.parametrize("failure", [None, "metadata", "missing_ema", "load", "shape"])
def test_patch_adapter_coordinates_loading_across_ranks(tmp_path: Path, failure: str | None) -> None:
    source = {
        name: torch.full_like(parameter, index + 1)
        for index, (name, parameter) in enumerate(_projection_parameters(_projection_model(channels=3)).items())
    }  # dict[str, Tensor[4,3], Tensor[3,4], Tensor[4] or Tensor[3]]
    if failure == "missing_ema":
        del source["net_ema.llm2lidar.bias"]
    elif failure == "shape":
        source["net_ema.llm2lidar.bias"] = torch.ones(4)  # [wrong_C]
    if failure != "metadata":
        dcp.save(source, checkpoint_id=tmp_path / "model", no_dist=True)
    if failure == "load":
        for shard in (tmp_path / "model").glob("*.distcp"):
            shard.unlink()
    mp.spawn(_run_distributed_patch_adapter, args=(str(tmp_path), failure), nprocs=2, join=True)


@pytest.mark.parametrize("prefix", [0, 1, 2, 4])
def test_rectangular_sequence_grid_and_clean_prefix(prefix: int) -> None:
    builder = PackedSequenceBuilder()
    tokens = torch.randn(1, 128, 21, 8, 113)  # [B,C,T,H,W]
    count = builder.pack_lidar_tokens(
        tokens,
        list(range(prefix)),
        0.5,
        latent_patch_size=(1, 2),
        lidar_fps=10,
        enable_fps_modulation=True,
        base_fps=30,
        temporal_compression_factor=1,
        base_temporal_compression_factor=4,
    )
    assert count == 21 * 8 * 57
    assert builder.lidar.token_shapes == [(21, 8, 57)]
    assert builder.lidar.noisy_frame_indexes[0].tolist() == list(range(prefix, 21))
    assert builder.lidar.condition_mask[0].sum().item() == prefix

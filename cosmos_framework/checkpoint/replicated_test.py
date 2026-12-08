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

"""Multi-process coverage for immutable checkpoint broadcasts."""

import importlib
from collections import OrderedDict
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.multiprocessing.spawn import spawn

from cosmos_framework.checkpoint.replicated import load_on_rank_zero


def _worker(rank: int, rendezvous: str, test_reasoner: bool) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=4, timeout=timedelta(seconds=90)
    )
    try:
        if test_reasoner:
            _check_reasoner(rank)
            return
        module: Any = importlib.import_module(load_on_rank_zero.__module__)
        module._CHUNK_BYTES = 16  # Exercise multi-chunk transfer without a large fixture.
        calls = 0

        def read() -> dict[str, Any]:
            nonlocal calls
            calls += 1
            tensor = torch.arange(33, dtype=torch.float32).reshape(3, 11)  # [3,11]
            return {"weights": OrderedDict(a=tensor, alias=tensor, empty=torch.empty(0)), "stats": (2.0, "v1")}

        result = load_on_rank_zero(read)
        assert calls == (1 if rank == 0 else 0)
        assert isinstance(result["weights"], OrderedDict)
        assert result["weights"]["a"] is result["weights"]["alias"]
        torch.testing.assert_close(result["weights"]["a"], torch.arange(33, dtype=torch.float32).reshape(3, 11))
        assert result["weights"]["a"].device.type == "cpu"
        assert result["weights"]["empty"].numel() == 0
        assert result["stats"] == (2.0, "v1")

        def fail() -> None:
            raise OSError("download failed")

        with pytest.raises(RuntimeError, match="OSError: download failed"):
            load_on_rank_zero(fail)
        dist.barrier()  # All peers survived the failed source and can still communicate.

        # Exercise the LiDAR/radar checkpoint receiver, including normalization metadata.
        checkpoint: Any = importlib.import_module("cosmos_framework.checkpoint.tokenizer_lidar")
        calls = 0

        def read_tokenizer(*args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return {
                "model": {"weight": torch.full((2, 3), 0.25), "bias": torch.ones(2)},
                "latent_mean": torch.zeros(2),
                "latent_std": torch.ones(2),
                "training_buffer": torch.arange(33, dtype=torch.int16),
                "training_step": torch.tensor(7, dtype=torch.int16),
            }

        checkpoint.load_artifact = read_tokenizer
        model = torch.nn.Linear(3, 2)
        payload = checkpoint.load_model_checkpoint(model, "/fixture", broadcast_weights=True)
        assert calls == (1 if rank == 0 else 0)
        torch.testing.assert_close(model.weight, torch.full((2, 3), 0.25))
        torch.testing.assert_close(payload["latent_std"], torch.ones(2))
        torch.testing.assert_close(payload["training_buffer"], torch.arange(33, dtype=torch.int16))
        torch.testing.assert_close(payload["training_step"], torch.tensor(7, dtype=torch.int16))

        # AVAE uses the same transport but a different checkpoint envelope and config reader.
        audio: Any = importlib.import_module("cosmos_framework.runtime.manifests.tokenizer_avae")
        config_reads = 0
        weight_reads = 0

        def read_audio(path: str, **kwargs: Any) -> dict[str, Any]:
            nonlocal config_reads, weight_reads
            if path.endswith(".json"):
                config_reads += 1
                return {"model_type": "fixture"}
            weight_reads += 1
            return {"generator": {"weight": torch.full((2, 3), 0.5), "bias": torch.zeros(2)}}

        audio.easy_io.load = read_audio
        audio.load_generator = lambda *args: torch.nn.Linear(3, 2)
        model, config = audio._load_avae_model(pretrained_path="s3://fixture/model.pt", device="cpu")
        assert config_reads == weight_reads == (1 if rank == 0 else 0)
        assert config == {"model_type": "fixture"}
        torch.testing.assert_close(model.weight, torch.full((2, 3), 0.5))
    finally:
        dist.destroy_process_group()


def _check_reasoner(rank: int) -> None:
    from safetensors.torch import save

    loader_module: Any = importlib.import_module("cosmos_framework.checkpoint.formats.huggingface")
    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("replica", "shard"))
    loader = loader_module.MultiRankCheckpointLoader(mesh["shard"], mesh["replica"])
    downloaded: list[str] = []
    fail_download = False
    fail_path = False
    joined: list[str] = []

    def join_path(root: str, name: str, **kwargs: Any) -> str:
        if rank != 0:
            raise PermissionError("receiver has no storage credentials")
        if fail_path:
            raise PermissionError("source has no storage credentials")
        joined.append(name)
        return f"{root}/{name}"

    def read_file(path: str, **kwargs: Any) -> bytes:
        downloaded.append(path)
        if fail_download:
            raise OSError("fixture download failure")
        return save({"weight": torch.arange(7, dtype=torch.float32)})  # weight: [7]

    loader_module._list_safetensors_files = lambda *args: ["model.safetensors"]
    loader_module.easy_io.join_path = join_path
    loader_module.easy_io.get = read_file
    tensors, _, names = loader.load_files_parallel("/fixture", None, "cpu")
    assert len(downloaded) == len(joined) == (1 if rank == 0 else 0)
    if rank % 2 == 0:
        torch.testing.assert_close(tensors["weight"], torch.arange(7, dtype=torch.float32))
        assert names == {"weight"}
    else:
        assert not tensors and not names
    fail_download = True
    with pytest.raises(RuntimeError, match="fixture download failure"):
        loader.load_files_parallel("/fixture", None, "cpu")
    fail_download = False
    fail_path = True
    with pytest.raises(RuntimeError, match="source has no storage credentials"):
        loader.load_files_parallel("/fixture", None, "cpu")
    dist.barrier()  # Includes shard ranks with no assigned file.


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.no_xdist
@pytest.mark.parametrize("test_reasoner", [False, True])
def test_replicated_checkpoint(tmp_path: Path, test_reasoner: bool) -> None:
    spawn(_worker, args=(str(tmp_path / "rendezvous"), test_reasoner), nprocs=4, join=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_single_process_preserves_load_error() -> None:
    def fail() -> None:
        raise FileNotFoundError("missing")

    with pytest.raises(FileNotFoundError, match="missing"):
        load_on_rank_zero(fail)


def _nccl_worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    try:
        module: Any = importlib.import_module(load_on_rank_zero.__module__)
        # Two full production-size chunks plus a partial chunk exercise CUDA staging and CPU reconstruction.
        elements = 2 * module._CHUNK_BYTES // 4 + 17
        expected = torch.arange(elements, dtype=torch.float32)  # [elements], CPU
        reads = 0
        fail_read = False

        def read() -> dict[str, torch.Tensor]:
            nonlocal reads
            reads += 1
            if fail_read:
                raise OSError("NCCL source download failed")
            return {
                "weights": expected.clone(),  # [elements], CPU
                "stats": torch.tensor([0.5, 2.0], dtype=torch.bfloat16),  # [2], CPU
                "empty": torch.empty(0, dtype=torch.int64),  # [0], CPU
                "training_buffer": torch.arange(33, dtype=torch.int16),  # [33], CPU
                "training_step": torch.tensor(7, dtype=torch.int16),  # scalar, CPU
            }

        def check_result() -> None:
            result = load_on_rank_zero(read)
            assert all(tensor.device.type == "cpu" for tensor in result.values())
            torch.testing.assert_close(result["weights"], expected, rtol=0, atol=0)
            expected_stats = torch.tensor([0.5, 2.0], dtype=torch.bfloat16)  # [2], CPU
            torch.testing.assert_close(result["stats"], expected_stats, rtol=0, atol=0)
            assert result["empty"].dtype == torch.int64 and result["empty"].numel() == 0
            torch.testing.assert_close(result["training_buffer"], torch.arange(33, dtype=torch.int16))
            torch.testing.assert_close(result["training_step"], torch.tensor(7, dtype=torch.int16))

        check_result()
        assert reads == (1 if rank == 0 else 0)
        fail_read = True
        with pytest.raises(RuntimeError, match="OSError: NCCL source download failed"):
            load_on_rank_zero(read)
        fail_read = False
        # A second complete transfer, not just a barrier, proves failure left collectives aligned.
        check_result()
        assert reads == (3 if rank == 0 else 0)
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.no_xdist
def test_replicated_checkpoint_nccl(tmp_path: Path) -> None:
    if not dist.is_nccl_available() or not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("Requires NCCL and two working CUDA devices")
    spawn(_nccl_worker, args=(str(tmp_path / "nccl_rendezvous"),), nprocs=2, join=True)

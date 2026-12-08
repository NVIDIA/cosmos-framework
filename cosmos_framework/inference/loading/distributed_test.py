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

"""Run with ``torchrun --nproc-per-node=2 -m pytest --L1 <this file>``."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan, pack_input_sequence
from cosmos_framework.inference.loading.integration_test import (
    write_native_checkpoint,
    write_native_fp8_checkpoint,
)
from cosmos_framework.inference.loading.mot import (
    DiffusersSnapshot,
    build_mot_network,
    load_mot_network,
)
from cosmos_framework.trainer.pipelines.mot.pipeline import _move_packed_sequence

pytestmark = [pytest.mark.L1, pytest.mark.GPU]


class _TextTokenizer:
    special_tokens_map: dict[str, str] = {"bos_token": "<|vision_start|>", "eos_token": "<|vision_end|>"}
    eos_token_id: int = 2

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|vision_start|>": 3, "<|vision_end|>": 4}[token]

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> list[int]:
        return [5, *[6 + ord(character) % 16 for character in messages[-1]["content"]], 2]


class _VideoTokenizer:
    latent_ch: int = 2
    spatial_compression_factor: int = 16
    temporal_compression_factor: int = 4
    is_causal: bool = True

    def get_latent_num_frames(self, count: int) -> int:
        return 1 + (count - 1) // 4

    def get_pixel_num_frames(self, count: int) -> int:
        return (count - 1) * 4 + 1

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        return image[:, :2, :, ::16, ::16].clone()

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return latent


@pytest.fixture(scope="module")
def distributed_device() -> Iterator[torch.device]:
    if int(os.environ.get("WORLD_SIZE", "1")) != 2 or not torch.cuda.is_available():
        pytest.skip("Requires torchrun with two CUDA ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    created = not dist.is_initialized()
    if created:
        dist.init_process_group(backend="nccl", device_id=device)
    yield device
    if created and dist.is_initialized():
        dist.destroy_process_group()


def _packed_input(device: torch.device) -> PackedSequence:
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=True,
        x0_tokens_vision=[torch.linspace(-1, 1, 32, device=device, dtype=torch.bfloat16).reshape(1, 2, 1, 4, 4)],
        fps_vision=torch.tensor([24.0], device=device, dtype=torch.bfloat16),
    )
    packed = pack_input_sequence(
        sequence_plans=[SequencePlan(has_text=True, has_vision=True)],
        input_text_indexes=[[5, 6, 7, 8]],
        gen_data_clean=data,
        input_timesteps=torch.tensor([500.0]),
        special_tokens={
            "eos_token_id": 1,
            "start_of_generation": 2,
            "end_of_generation": 3,
            "start_of_video": 4,
            "end_of_video": 9,
        },
        latent_patch_size=2,
        include_end_of_generation_token=False,
        enable_fps_modulation=True,
        base_fps=24.0,
    )
    _move_packed_sequence(packed, device)
    return packed


@pytest.mark.parametrize(("dp_shard_size", "cp_size"), [(2, 1), (1, 2), (2, 2)])
def test_distributed_load_matches_replicated_weights_and_forward(
    tmp_path: Path, distributed_device: torch.device, dp_shard_size: int, cp_size: int
) -> None:
    expected = write_native_checkpoint(tmp_path)
    replicated = load_mot_network(tmp_path, device=distributed_device, dtype=torch.bfloat16)
    distributed = load_mot_network(
        tmp_path,
        device=distributed_device,
        dtype=torch.bfloat16,
        dp_shard_size=dp_shard_size,
        cp_size=cp_size,
    )
    assert distributed.parallel_dims.enable_inference_mode
    assert distributed.inference_dtype is torch.bfloat16
    state = distributed.state_dict()
    assert state.keys() == expected.keys()
    sharded_parameters = 0
    for name, value in state.items():
        if isinstance(value, DTensor):
            sharded_parameters += 1
            assert value.to_local().numel() < value.numel()
            value = value.full_tensor()
        torch.testing.assert_close(value.cpu(), expected[name].to(dtype=torch.bfloat16), rtol=0, atol=0)
    assert (sharded_parameters > 0) == (dp_shard_size > 1)
    with torch.inference_mode():
        reference = replicated(packed_seq=_packed_input(distributed_device))["preds_vision"]
        actual = distributed(packed_seq=_packed_input(distributed_device))["preds_vision"]
        repeated = distributed(packed_seq=_packed_input(distributed_device))["preds_vision"]
    assert len(actual) == len(reference) == 1
    # CP changes the attention reduction order; FSDP alone does not.
    tolerance = 2e-2 if cp_size > 1 else 0.0
    torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)
    assert all(torch.isfinite(value).all() for value in actual)
    print(
        json.dumps(
            {
                "check": "published_distributed_loader",
                "rank": dist.get_rank(),
                "dp_shard_size": dp_shard_size,
                "cp_size": cp_size,
                "loaded_tensors": len(state),
                "sharded_tensors": sharded_parameters,
                "max_abs_diff": max((a.float() - b.float()).abs().max().item() for a, b in zip(actual, reference)),
                "atol_rtol": tolerance,
            }
        ),
        flush=True,
    )


def _assert_fp8_checkpoint(model: torch.nn.Module, publication: dict[str, torch.Tensor], *, dp_shard_size: int) -> int:
    from torchao.prototype.quantization.float8_static_quant.prototype_float8_tensor import PrototypeFloat8Tensor

    state = model.state_dict()
    assert state.keys() == {name for name in publication if not name.endswith((".weight_scale", ".input_scale"))}
    quantized = 0
    for name, value in state.items():
        expected = publication[name]
        if expected.dtype != torch.float8_e4m3fn:
            full = value.full_tensor() if isinstance(value, DTensor) else value
            torch.testing.assert_close(full.cpu(), expected.to(dtype=full.dtype), rtol=0, atol=0)
            continue
        quantized += 1
        assert isinstance(value, DTensor) == (dp_shard_size > 1)
        local = value.to_local() if isinstance(value, DTensor) else value
        assert isinstance(local, PrototypeFloat8Tensor)
        expected_local = expected
        if isinstance(value, DTensor):
            for mesh_axis, placement in enumerate(value.placements):
                if isinstance(placement, Shard):
                    expected_local = torch.chunk(expected_local, value.device_mesh.size(mesh_axis), dim=placement.dim)[
                        value.device_mesh.get_local_rank(mesh_axis)
                    ]
                else:
                    assert isinstance(placement, Replicate)
            assert local.qdata.numel() < expected.numel()
            # Check globally reconstructed storage independently of subclass
            # redistribution: transport the exact uint8 views over NCCL.
            gathered = [torch.empty_like(local.qdata, dtype=torch.uint8) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, local.qdata.view(torch.uint8).contiguous())
            torch.testing.assert_close(torch.cat(gathered, dim=0).cpu(), expected.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(
            local.qdata.view(torch.uint8).cpu(), expected_local.view(torch.uint8), rtol=0, atol=0
        )
        prefix = name.removesuffix(".weight")
        assert local.dtype is torch.bfloat16
        assert local.qdata.dtype is torch.float8_e4m3fn
        assert list(local.block_size) == list(local.qdata.shape)
        torch.testing.assert_close(
            local.scale.cpu(), publication[prefix + ".weight_scale"].reshape(1, 1), rtol=0, atol=0
        )
        torch.testing.assert_close(
            local.act_quant_scale.cpu(), publication[prefix + ".input_scale"].reshape(1, 1), rtol=0, atol=0
        )
    assert quantized == 2
    return len(state)


@pytest.mark.parametrize(("dp_shard_size", "cp_size"), [(1, 1), (2, 1), (2, 2)])
def test_fp8_load_forward_matches_independent_canonical_composition(
    tmp_path: Path, distributed_device: torch.device, dp_shard_size: int, cp_size: int
) -> None:
    from torchao.float8.inference import Float8MMConfig
    from torchao.prototype.quantization.float8_static_quant.prototype_float8_tensor import PrototypeFloat8Tensor
    from torchao.quantization import PerTensor
    from torchao.quantization.quantize_.workflows import QuantizeTensorToFloat8Kwargs

    from cosmos_framework.runtime.manifests.mot_hf import build_modelopt_fp8_linear

    original_state = write_native_checkpoint(tmp_path / "dense")
    publication = write_native_fp8_checkpoint(tmp_path / "fp8")
    actual = load_mot_network(
        tmp_path / "fp8",
        device=distributed_device,
        dtype=torch.bfloat16,
        dp_shard_size=dp_shard_size,
        cp_size=cp_size,
    )
    loaded_tensors = _assert_fp8_checkpoint(actual, publication, dp_shard_size=dp_shard_size)
    parameters = {
        name: actual.get_parameter(name)
        for name, value in publication.items()
        if name.endswith(".weight") and value.dtype == torch.float8_e4m3fn
    }
    reference = build_mot_network(
        DiffusersSnapshot.from_pretrained(tmp_path / "dense"), device=distributed_device, dtype=torch.bfloat16
    )
    reference.init_weights(buffer_device=distributed_device)
    reference.load_state_dict(original_state, strict=True)
    # Compose the canonical ModelOpt/TorchAO modules directly from fixture
    # bytes. This reference bypasses both published-quantization delegates and
    # the strict checkpoint reader exercised by load_mot_network above.
    for projection in ("q_proj", "q_proj_moe_gen"):
        name = f"language_model.model.layers.0.self_attn.{projection}"
        previous = reference.get_submodule(name)
        module = build_modelopt_fp8_linear(
            previous.in_features,
            previous.out_features,
            bias=previous.bias is not None,
            device=distributed_device,
            dtype=torch.bfloat16,
        )
        mm_config = Float8MMConfig(use_fast_accum=True)
        data = publication[name + ".weight"].to(distributed_device)
        module.weight = torch.nn.Parameter(
            PrototypeFloat8Tensor(
                data,
                publication[name + ".weight_scale"].reshape(1, 1).to(distributed_device),
                act_quant_scale=publication[name + ".input_scale"].reshape(1, 1).to(distributed_device),
                block_size=list(data.shape),
                mm_config=mm_config,
                act_quant_kwargs=QuantizeTensorToFloat8Kwargs(
                    float8_dtype=torch.float8_e4m3fn, granularity=PerTensor(), mm_config=mm_config
                ),
                dtype=torch.bfloat16,
            ),
            requires_grad=False,
        )
        module.bias = previous.bias
        module.eval()
        parent_name, _, child_name = name.rpartition(".")
        setattr(reference.get_submodule(parent_name), child_name, module)
    with torch.inference_mode():
        expected = reference(packed_seq=_packed_input(distributed_device))["preds_vision"]
        result = actual(packed_seq=_packed_input(distributed_device))["preds_vision"]
        repeated = actual(packed_seq=_packed_input(distributed_device))["preds_vision"]
    tolerance = 2e-2 if cp_size > 1 else 0.0
    torch.testing.assert_close(result, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(repeated, result, rtol=0, atol=0)
    assert all(torch.isfinite(value).all() and value.count_nonzero() for value in result)
    assert all(actual.get_parameter(name) is value for name, value in parameters.items())
    # FSDP resharding and subsequent all-gathers must retain the published
    # storage and calibration metadata, not merely produce one valid forward.
    assert _assert_fp8_checkpoint(actual, publication, dp_shard_size=dp_shard_size) == loaded_tensors
    print(
        json.dumps(
            {
                "check": "published_fp8_forward",
                "rank": dist.get_rank(),
                "quantized_linears": 2,
                "dp_shard_size": dp_shard_size,
                "cp_size": cp_size,
                "loaded_tensors": loaded_tensors,
                "max_abs_diff": max((a.float() - b.float()).abs().max().item() for a, b in zip(result, expected)),
                "repeat_max_abs_diff": max(
                    (a.float() - b.float()).abs().max().item() for a, b in zip(result, repeated)
                ),
                "atol_rtol": tolerance,
            }
        ),
        flush=True,
    )


@pytest.mark.parametrize("fp8", [False, True])
def test_shared_pipeline_adopts_fsdp_without_replacing_weights(
    tmp_path: Path, distributed_device: torch.device, fp8: bool
) -> None:
    from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
    from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
    from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

    if fp8:
        write_native_fp8_checkpoint(tmp_path)
    else:
        write_native_checkpoint(tmp_path)
    network = load_mot_network(tmp_path, device=distributed_device, dtype=torch.bfloat16, dp_shard_size=2)
    mesh = network.parallel_dims
    with torch.inference_mode():
        reference = network(packed_seq=_packed_input(distributed_device))["preds_vision"]
    # FSDP completes its lazy parameter initialization on the first forward.
    # Compare ownership across adoption once that existing lifecycle is stable.
    parameters = dict(network.named_parameters())
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    # The network-only fixture omits metadata used by the published pipeline's
    # sequence packing. Supply that declaration for component construction.
    snapshot.transformer.update(
        unified_3d_mrope_reset_spatial_ids=True,
        unified_3d_mrope_temporal_modality_margin=15000,
    )
    executor = build_mot_inference_executor(network, _VideoTokenizer(), _TextTokenizer(), snapshot)
    assert type(executor) is MoTPipelineExecutor
    assert type(executor.pipeline) is MoTPipeline
    assert executor.pipeline.net is network
    assert executor.pipeline.parallel_dims is mesh
    assert all(network.get_parameter(name) is parameter for name, parameter in parameters.items())
    assert not hasattr(executor.pipeline, "net_ema")
    assert not hasattr(executor, "rectified_flow_video")
    with torch.inference_mode():
        result = executor.pipeline.denoise(data_batch_packed=_packed_input(distributed_device))["preds_vision"]
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    assert all(network.get_parameter(name) is parameter for name, parameter in parameters.items())

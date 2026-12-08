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

"""Early input ownership preserves multimodal numerics while bounding hidden rows."""

import copy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from cosmos_framework.data.sequence_packing import ModalityData, PackedSequence
from cosmos_framework.model.mot.network import Cosmos3VFMNetworkConfig
from cosmos_framework.model.mot.network_local_projection_test import _IdentityLanguageModel
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.manifests.mot import (
    bind_context_parallel_execution,
    build_sequence_pack_ops,
)
from cosmos_framework.runtime.manifests.mot import build_cosmos3_vfm_network as Cosmos3VFMNetwork

_MODALITIES = ("vision", "lidar", "radar", "action", "sound")


def _grid(start: int, shapes: list[tuple[int, int, int]], noisy: list[list[int]]) -> ModalityData:
    indexes: list[int] = []
    noisy_indexes: list[int] = []
    for (t, h, w), frames in zip(shapes, noisy, strict=True):
        indexes.extend(range(start, start + t * h * w))
        noisy_indexes.extend(start + frame * h * w + patch for frame in frames for patch in range(h * w))
        start += t * h * w
    return ModalityData(
        sequence_indexes=torch.tensor(indexes),  # [N]
        mse_loss_indexes=torch.tensor(noisy_indexes),  # [N_noisy]
        timesteps=torch.linspace(0.1, 0.9, len(noisy_indexes)),  # [N_noisy]
        token_shapes=shapes,
        tokens=[torch.randn(1, 2, t, h, w, requires_grad=True) for t, h, w in shapes],  # list[[1,2,T,H,W]]
        noisy_frame_indexes=[torch.tensor(frames) for frames in noisy],  # list[[T_noisy]]
        condition_mask=[
            torch.tensor([float(i not in frames) for i in range(shape[0])]) for shape, frames in zip(shapes, noisy)
        ],  # list[[T]]
        seconds_per_frame=[1.0] * len(shapes),
    )


def _input_pack() -> PackedSequence:
    """Use clean tokens, multiple views/domains, and empty local modality ownership."""
    action_indexes = torch.arange(11, 17)  # [6]
    sound_indexes = torch.arange(17, 21)  # [4]
    return PackedSequence(
        sample_lens=[31],
        split_lens=[3, 28],
        attn_modes=["causal", "full"],
        sequence_length=31,
        text_ids=torch.tensor([0, 1, 2]),  # [3]
        text_indexes=torch.arange(3),  # [3]
        position_ids=torch.arange(31).expand(3, -1).clone(),  # [3,31]
        vision=_grid(3, [(2, 1, 2), (1, 1, 4)], [[1], [0]]),
        vision_is_image=[False, True],
        vision_view_ids=[torch.tensor([0, 1]), torch.tensor([-1])],  # list[[V]]
        lidar=_grid(21, [(3, 1, 2)], [[1, 2]]),
        radar=_grid(27, [(2, 1, 2)], [[1]]),
        action=ModalityData(
            sequence_indexes=action_indexes,
            mse_loss_indexes=action_indexes[torch.tensor([1, 2, 3, 5])],  # [4]
            timesteps=torch.tensor([0.2, 0.4, 0.6, 0.8]),  # [4]
            token_shapes=[(3,), (3,)],
            tokens=[torch.randn(3, 3, requires_grad=True), torch.randn(3, 3, requires_grad=True)],  # list[[T,A]]
            noisy_frame_indexes=[torch.tensor([1, 2]), torch.tensor([0, 2])],  # list[[T_noisy]]
            condition_mask=[torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0])],  # list[[T]]
            domain_id=[torch.tensor([0, 1, 0]), torch.tensor(1)],  # [T] and []
        ),
        sound=ModalityData(
            sequence_indexes=sound_indexes,
            mse_loss_indexes=sound_indexes[torch.tensor([0, 2, 3])],  # [3]
            timesteps=torch.tensor([0.3, 0.5, 0.7]),  # [3]
            token_shapes=[(4, 1, 1)],
            tokens=[torch.randn(2, 4, requires_grad=True)],  # list[[C,T]]
            noisy_frame_indexes=[torch.tensor([0, 2, 3])],  # list[[T_noisy]]
            condition_mask=[torch.tensor([0.0, 1.0, 0.0, 0.0])],  # list[[T]]
        ),
    )


def _assert_outputs(actual: dict, expected: dict) -> None:
    for modality in _MODALITIES:
        for observed, reference in zip(actual[f"preds_{modality}"], expected[f"preds_{modality}"], strict=True):
            torch.testing.assert_close(observed, reference, atol=1e-6, rtol=1e-5)


def _check_input_parity(rank: int, world_size: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        dims = ParallelDims(world_size=world_size, dp_shard=world_size, dp_replicate=1, cp=world_size)
        dims.build_meshes("cpu")
        torch.manual_seed(846)
        backbone = _IdentityLanguageModel()
        reference = Cosmos3VFMNetwork(
            backbone,
            Cosmos3VFMNetworkConfig(
                vlm_config=backbone.config,
                latent_channel_size=2,
                latent_patch_size=1,
                lidar_latent_channel_size=2,
                radar_latent_channel_size=2,
                action_gen=True,
                action_dim=3,
                num_embodiment_domains=2,
                sound_gen=True,
                sound_dim=2,
                num_view_embeddings=3,
                enable_vision_modality_embeddings=True,
            ),
        )
        with torch.no_grad():
            reference.image_modality_embed.fill_(0.2)  # [8]
            reference.video_modality_embed.fill_(-0.3)  # [8]
        actual = copy.deepcopy(reference)
        actual.parallel_dims = dims
        bind_context_parallel_execution(actual, pack_ops=build_sequence_pack_ops())
        batch = _input_pack()
        local_batch = copy.deepcopy(batch)
        expected = reference(batch)
        counts: dict[nn.Module, list[int]] = {}

        def record_rows(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            counts.setdefault(module, []).append(inputs[0].shape[0])

        encoders = {
            name: getattr(actual, encoder)
            for name, encoder in zip(
                _MODALITIES, ("vae2llm", "lidar2llm", "radar2llm", "action2llm", "sound2llm"), strict=True
            )
        }
        modules = [*encoders.values(), actual.time_embedder, actual.language_model.model.embed_tokens]
        hooks = [module.register_forward_pre_hook(record_rows) for module in modules]
        observed = actual(local_batch)
        for hook in hooks:
            hook.remove()
        _assert_outputs(observed, expected)
        # The packer adds a trailing padding segment with at least one row per rank.
        local_gen_length = (28 + world_size - 1) // world_size + 1
        local_start, local_end = 3 + rank * local_gen_length, 3 + (rank + 1) * local_gen_length
        timestep_counts: list[int] = []
        for name, encoder in encoders.items():
            modality = getattr(batch, name)
            expected_rows = int(
                ((modality.sequence_indexes >= local_start) & (modality.sequence_indexes < local_end)).sum()
            )
            assert counts[encoder] == [expected_rows], (name, rank, counts[encoder], expected_rows)
            timestep_counts.append(
                int(((modality.mse_loss_indexes >= local_start) & (modality.mse_loss_indexes < local_end)).sum())
            )
        assert counts[actual.time_embedder] == timestep_counts
        local_und_length = (3 + world_size - 1) // world_size + 1
        assert counts[actual.language_model.model.embed_tokens] == [
            min(local_und_length, max(0, 3 - rank * local_und_length))
        ]
        expected_loss = sum(t.square().mean() for name in _MODALITIES for t in expected[f"preds_{name}"])  # []
        observed_loss = sum(t.square().mean() for name in _MODALITIES for t in observed[f"preds_{name}"])  # []
        expected_loss.backward()
        observed_loss.backward()
        for name, parameter in actual.named_parameters():
            reference_gradient = dict(reference.named_parameters())[name].grad  # [*parameter_shape] or None
            if reference_gradient is None:
                assert parameter.grad is None, name
                continue
            assert parameter.grad is not None, name
            dist.all_reduce(parameter.grad, group=dims.cp_mesh.get_group())  # [*parameter_shape]
            parameter.grad.div_(world_size)  # [*parameter_shape]
            torch.testing.assert_close(parameter.grad, reference_gradient, atol=2e-6, rtol=1e-4, msg=name)
        for name in _MODALITIES:
            for token, reference_token in zip(
                getattr(local_batch, name).tokens, getattr(batch, name).tokens, strict=True
            ):
                assert token.grad is not None and reference_token.grad is not None
                dist.all_reduce(token.grad, group=dims.cp_mesh.get_group())  # [*token_shape]
                token.grad.div_(world_size)  # [*token_shape]
                torch.testing.assert_close(token.grad, reference_token.grad, atol=2e-6, rtol=1e-4, msg=name)
        with torch.no_grad():
            _assert_outputs(actual(local_batch), expected)
        if world_size == 2:
            for name in _MODALITIES:
                setattr(
                    actual,
                    f"_encode_{name}",
                    torch.compile(getattr(actual, f"_encode_{name}"), backend="aot_eager", fullgraph=True),
                )
            _assert_outputs(actual(local_batch), expected)
            with torch.no_grad():
                _assert_outputs(actual(local_batch), expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("world_size", [2, 4])
def test_cp_local_inputs_match_unsharded_outputs_and_gradients(tmp_path: Path, world_size: int) -> None:
    mp.spawn(_check_input_parity, args=(world_size, (tmp_path / "rendezvous").as_uri()), nprocs=world_size, join=True)

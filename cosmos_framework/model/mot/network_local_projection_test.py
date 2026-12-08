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

"""CP-local prediction heads preserve decoded layouts and parameter gradients."""

import copy
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from cosmos_framework.data.sequence_packing import ModalityData, PackedSequence
from cosmos_framework.model.mot.action_io_projector import build_action_io_projector
from cosmos_framework.model.mot.sequence_pack import SequencePack, from_mode_splits
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies import context_parallel_predictions
from cosmos_framework.parallelism.strategies.context_parallel_inputs import (
    ContextParallelInput as _ContextParallelInput,
)
from cosmos_framework.parallelism.strategies.context_parallel_predictions import (
    ContextParallelOutput as _ContextParallelOutput,
)
from cosmos_framework.runtime.manifests.mot import (
    bind_context_parallel_execution,
    build_sequence_pack_ops,
    sequence_pack_from_packed_sequence,
)

# RF-056 sync 4 (main a835c1bc4a7; RR-01 option A): the CP ownership classes take the model's sequence-pack
# operations as an injected keyword (assembly binds the same view for the network); bind it once here so the
# moved test bodies call them as the original module does.
_PACK_OPS = build_sequence_pack_ops()


class ContextParallelInput(_ContextParallelInput):
    @classmethod
    def from_packed(cls, input_pack, position_ids, parallel_dims):  # type: ignore[override]
        return _ContextParallelInput.from_packed(input_pack, position_ids, parallel_dims, pack_ops=_PACK_OPS)


class ContextParallelOutput(_ContextParallelOutput):
    @classmethod
    def from_packed(cls, packed_outputs, parallel_dims):  # type: ignore[override]
        return _ContextParallelOutput.from_packed(packed_outputs, parallel_dims, pack_ops=_PACK_OPS)


class _IdentityLanguageModel(nn.Module):
    """Keep the network's real packing and decoding without initializing a backbone."""

    config: SimpleNamespace
    model: nn.Module

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=8, num_attention_heads=2, num_key_value_heads=2, head_dim=4, num_hidden_layers=1
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(8, 8)

    def forward(self, input_pack: SequencePack, **kwargs: object) -> tuple[SequencePack, dict]:
        return input_pack, {}


@dataclass
class _ReplayMemory:
    clean: bool = True
    key: tuple[torch.Tensor, torch.Tensor] | None = None  # UND: [U,D], GEN: [G,D]
    value: tuple[torch.Tensor, torch.Tensor] | None = None  # UND: [U,D], GEN: [G,D]

    def requires_natten_metadata(self) -> bool:
        return False


class _ReplayLanguageModel(_IdentityLanguageModel):
    """Keep a differentiable clean K/V cache while testing real network input/output handling.

    Token-local cache consumption makes the unsharded reference exact without a GPU
    attention kernel. This isolates whether skipping clean output gathering severs
    the cache graph or whether noisy output gathering mis-scales its gradients.
    """

    query: nn.Linear
    key: nn.Linear
    value: nn.Linear

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(8, 8)
        self.key = nn.Linear(8, 8)
        self.value = nn.Linear(8, 8)

    def forward(
        self, input_pack: SequencePack, *, memory: _ReplayMemory, **kwargs: object
    ) -> tuple[SequencePack, dict]:
        streams = (input_pack["causal_seq"], input_pack["full_only_seq"])  # tuple[[U,D],[G,D]]
        if memory.clean:
            memory.key = (self.key(streams[0]), self.key(streams[1]))  # tuple[[U,D],[G,D]]
            memory.value = (self.value(streams[0]), self.value(streams[1]))  # tuple[[U,D],[G,D]]
            return input_pack, {}
        assert memory.key is not None and memory.value is not None
        und = self.query(streams[0]) + memory.key[0].tanh() * memory.value[0]  # [U,D]
        gen = self.query(streams[1]) + memory.key[1].tanh() * memory.value[1]  # [G,D]
        return from_mode_splits(und, gen, input_pack), {}


def _replay_pack(*, clean: bool) -> PackedSequence:
    """Interleave action and RGB tokens, retaining one conditioning frame in the noisy pass."""
    noisy_frames = torch.empty(0, dtype=torch.long) if clean else torch.tensor([1, 2])  # [T_noisy]
    mask = torch.ones(3) if clean else torch.tensor([1.0, 0.0, 0.0])  # [T]
    vision_indexes = torch.tensor([3, 5, 7])  # [T]
    action_indexes = torch.tensor([2, 4, 6])  # [T]
    vision = ModalityData(
        sequence_indexes=vision_indexes,
        mse_loss_indexes=vision_indexes[noisy_frames],  # [T_noisy]
        timesteps=torch.full((len(noisy_frames),), 0.5),  # [T_noisy]
        token_shapes=[(3, 1, 1)],
        tokens=[torch.randn(1, 2, 3, 1, 1, requires_grad=True)],  # list[[1,C,T,H,W]]
        noisy_frame_indexes=[noisy_frames],
        condition_mask=[mask],
        seconds_per_frame=[1.0],
    )
    action = ModalityData(
        sequence_indexes=action_indexes,
        mse_loss_indexes=action_indexes[noisy_frames],  # [T_noisy]
        timesteps=torch.full((len(noisy_frames),), 0.5),  # [T_noisy]
        token_shapes=[(3,)],
        tokens=[torch.randn(3, 3, requires_grad=True)],  # list[[T,A]]
        noisy_frame_indexes=[noisy_frames],
        condition_mask=[mask],
        domain_id=[torch.tensor([0, 1, 0])],  # list[[T]]
    )
    return PackedSequence(
        sample_lens=[8],
        split_lens=[2, 6],
        attn_modes=["causal", "full"],
        sequence_length=8,
        text_ids=torch.tensor([0, 1]),  # [N_text]
        text_indexes=torch.tensor([0, 1]),  # [N_text]
        position_ids=torch.zeros(3, 8, dtype=torch.long),  # [3,N]
        vision=vision,
        action=action,
        num_action_tokens_per_supertoken=1,
    )


def _check_replay_cache_gradients(dims: ParallelDims) -> None:
    from cosmos_framework.model.mot.network import Cosmos3VFMNetworkConfig
    from cosmos_framework.runtime.manifests.mot import build_cosmos3_vfm_network as Cosmos3VFMNetwork

    torch.manual_seed(625)
    backbone = _ReplayLanguageModel()
    config = Cosmos3VFMNetworkConfig(
        vlm_config=backbone.config,
        latent_channel_size=2,
        latent_patch_size=1,
        joint_attn_implementation="three_way",
        video_temporal_causal=True,
        action_gen=True,
        action_dim=3,
        num_embodiment_domains=2,
        action_io_projector_type="shared_weight_no_bias",
    )
    reference = Cosmos3VFMNetwork(backbone, config)
    actual = copy.deepcopy(reference)
    actual.parallel_dims = dims
    bind_context_parallel_execution(actual, pack_ops=build_sequence_pack_ops())
    clean = _replay_pack(clean=True)
    noisy = _replay_pack(clean=False)
    actual_clean, actual_noisy = copy.deepcopy((clean, noisy))
    expected_memory, observed_memory = _ReplayMemory(), _ReplayMemory()
    reference(clean, memory=expected_memory)
    with (
        patch.object(actual.sequence_execution, "restore") as hidden_gather,
        patch.object(context_parallel_predictions, "all_gather_tensor") as prediction_gather,
    ):
        clean_output = actual(actual_clean, memory=observed_memory)
        hidden_gather.assert_not_called()
        prediction_gather.assert_not_called()
    assert "last_hidden_state" not in clean_output
    assert observed_memory.key is not None and observed_memory.value is not None
    assert observed_memory.key[1].grad_fn is not None and observed_memory.value[1].grad_fn is not None
    expected_memory.clean = observed_memory.clean = False
    expected = reference(noisy, memory=expected_memory)
    observed = actual(actual_noisy, memory=observed_memory)
    for name in ("preds_vision", "preds_action"):
        torch.testing.assert_close(observed[name][0], expected[name][0], atol=1e-6, rtol=1e-5)
    expected_loss = expected["preds_vision"][0].square().mean() + expected["preds_action"][0].square().mean()  # []
    observed_loss = observed["preds_vision"][0].square().mean() + observed["preds_action"][0].square().mean()  # []
    expected_loss.backward()
    observed_loss.backward()
    for name, parameter in actual.named_parameters():
        expected_grad = dict(reference.named_parameters())[name].grad  # [*parameter_shape] or None
        if expected_grad is None:
            assert parameter.grad is None, name
            continue
        assert parameter.grad is not None, name
        dist.all_reduce(parameter.grad, group=dims.cp_mesh.get_group())  # [*parameter_shape]
        parameter.grad.div_(dims.cp_size)  # [*parameter_shape]
        torch.testing.assert_close(parameter.grad, expected_grad, atol=1e-6, rtol=1e-4, msg=name)
    # Nonzero gradients on clean inputs prove loss flows through the retained K/V cache.
    for expected_pack, observed_pack in ((clean, actual_clean), (noisy, actual_noisy)):
        for name in ("vision", "action"):
            expected_grad = getattr(expected_pack, name).tokens[0].grad  # [*modality_shape]
            actual_grad = getattr(observed_pack, name).tokens[0].grad  # [*modality_shape]
            assert expected_grad is not None and actual_grad is not None
            assert expected_grad.count_nonzero() > 0
            dist.all_reduce(actual_grad, group=dims.cp_mesh.get_group())  # [*modality_shape]
            actual_grad.div_(dims.cp_size)  # [*modality_shape]
            torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-4)
    # Replay cache population and compact predictions also work for eval/no-grad callers.
    actual.eval()
    with torch.no_grad():
        inference_memory = _ReplayMemory()
        actual(actual_clean, memory=inference_memory)
        inference_memory.clean = False
        inference = actual(actual_noisy, memory=inference_memory)
    assert "last_hidden_state" not in inference
    for name in ("preds_vision", "preds_action"):
        torch.testing.assert_close(inference[name][0], expected[name][0], atol=1e-6, rtol=1e-5)


def _decoder_pack() -> PackedSequence:
    """Leave clean frames, interleave modalities, and place action/audio on opposite ranks."""
    vision = ModalityData(
        mse_loss_indexes=torch.tensor([4, 7, 12, 15]),  # [4]
        token_shapes=[(3, 1, 2)],
        tokens=[torch.zeros(1, 2, 3, 1, 3, dtype=torch.float64)],  # list[[1,C,T,H,W]]
        noisy_frame_indexes=[torch.tensor([1, 2])],  # list[[T_noisy]]
    )
    action = ModalityData(
        mse_loss_indexes=torch.tensor([3, 5, 6]),  # [3]
        token_shapes=[(4,), (2,)],
        tokens=[torch.zeros(4, 3), torch.zeros(2, 3)],  # list[[T,A]]
        noisy_frame_indexes=[torch.tensor([1, 3]), torch.tensor([0])],  # list[[T_noisy]]
        domain_id=[torch.tensor([0, 2, 1, 0]), torch.tensor(1)],  # [T] and []
    )
    sound = ModalityData(
        mse_loss_indexes=torch.tensor([11, 14, 16]),  # [3]
        token_shapes=[(4, 1, 1), (2, 1, 1)],
        tokens=[torch.zeros(2, 4), torch.zeros(2, 2)],  # list[[C,T]]
        noisy_frame_indexes=[torch.tensor([0, 3]), torch.tensor([1])],  # list[[T_noisy]]
    )
    return PackedSequence(vision=vision, action=action, sound=sound)


def _decode_modalities(
    network: nn.Module,
    packed_seq: PackedSequence,
    hidden: torch.Tensor,  # [N,D] or [N_local,D]
    cp_output: ContextParallelOutput | None = None,
) -> dict[str, list[torch.Tensor]]:
    outputs: dict[str, list[torch.Tensor]] = {}
    for name in ("vision", "action", "sound"):
        modality = getattr(packed_seq, name)
        shard = cp_output.select(modality.mse_loss_indexes) if cp_output is not None else None
        extra = {"original_latent_shapes": [(3, 1, 3)]} if name == "vision" else {}
        getattr(network, f"_decode_{name}")(packed_seq, hidden, outputs, cp_shard=shard, **extra)
    return outputs


def _check_decoder_parity(dims: ParallelDims, projector_type: str, compiled: bool) -> None:
    from cosmos_framework.model.mot.network import (
        Cosmos3VFMNetwork,
        Cosmos3VFMNetworkConfig,
    )

    # Only decode methods run here. Construct the real heads without the backbone or input encoders.
    torch.manual_seed(517)
    reference = Cosmos3VFMNetwork.__new__(Cosmos3VFMNetwork)
    nn.Module.__init__(reference)
    reference.config = Cosmos3VFMNetworkConfig()
    reference.latent_patch_size = 2
    reference.latent_channel = 2
    reference.patch_latent_dim = 8
    reference.action_dim = 3
    reference.sound_dim = 2
    reference.vae2llm = nn.Linear(8, 11, dtype=torch.float64)
    reference.llm2vae = nn.Linear(11, 8, dtype=torch.float64)
    reference.llm2action = build_action_io_projector(projector_type, 11, 3, 3).double()
    reference.llm2sound = nn.Linear(11, 2, dtype=torch.float64)
    actual = copy.deepcopy(reference)
    if compiled:
        # Production compiles these methods with fullgraph=True. Selection stays outside them.
        for name in ("vision", "action", "sound"):
            setattr(
                actual,
                f"_decode_{name}",
                torch.compile(getattr(actual, f"_decode_{name}"), backend="aot_eager", fullgraph=True),
            )

    hidden = torch.randn(17, 11, dtype=torch.float64, requires_grad=True)  # [N,D]
    positions = torch.arange(17)  # [N]
    packed = sequence_pack_from_packed_sequence(
        packed_sequence=hidden,
        attn_modes=["causal", "full", "causal", "full"],
        split_lens=[2, 6, 1, 8],
        sample_lens=[8, 9],
        packed_und_token_indexes=torch.tensor([0, 1, 8]),  # [N_und]
        packed_gen_token_indexes=torch.tensor([2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16]),  # [N_gen]
        full_seq_alignment=2,
        causal_seq_alignment=2,
    )
    ownership = ContextParallelInput.from_packed(packed, positions, dims)
    shard = ownership.select(torch.arange(hidden.shape[0]))
    local_hidden = hidden.new_zeros((ownership.local_length, hidden.shape[1]))  # [L,D]
    shard.write(local_hidden, hidden.index_select(0, shard.source_rows))  # [L,D]
    local = ownership.pack(local_hidden)
    cp_output = ContextParallelOutput.from_packed(local, dims)
    batch = _decoder_pack()
    assert batch.action is not None and batch.sound is not None
    assert cp_output.select(batch.action.mse_loss_indexes).hidden_states.shape[0] == (3 if dims.cp_rank == 0 else 0)
    assert cp_output.select(batch.sound.mse_loss_indexes).hidden_states.shape[0] == (0 if dims.cp_rank == 0 else 3)
    expected = _decode_modalities(reference, batch, hidden)
    observed = _decode_modalities(actual, batch, cp_output.hidden_states, cp_output)
    for name, expected_items in expected.items():
        for expected_item, observed_item in zip(expected_items, observed[name], strict=True):
            torch.testing.assert_close(observed_item, expected_item, atol=1e-12, rtol=1e-12)
    assert observed["preds_vision"][0].shape == (1, 2, 3, 1, 3)
    assert observed["preds_vision"][0][:, :, 0].count_nonzero() == 0
    assert observed["preds_action"][0][[0, 2]].count_nonzero() == 0
    assert observed["preds_sound"][0][:, [1, 2]].count_nonzero() == 0
    observed_loss = sum(item.square().mean() for items in observed.values() for item in items)  # []
    expected_loss = sum(item.square().mean() for items in expected.values() for item in items)  # []
    observed_loss.backward()
    expected_loss.backward()
    for name, parameter in actual.named_parameters():
        if not name.startswith("llm2"):
            continue
        expected_grad = dict(reference.named_parameters())[name].grad  # [*parameter_shape]
        assert parameter.grad is not None and expected_grad is not None, name
        dist.all_reduce(parameter.grad, group=dims.cp_mesh.get_group())  # [*parameter_shape]
        parameter.grad.div_(dims.cp_size)  # [*parameter_shape]
        torch.testing.assert_close(parameter.grad, expected_grad, atol=1e-12, rtol=1e-10, msg=name)


def _check_forward_gates(dims: ParallelDims, attention: str) -> None:
    from cosmos_framework.model.mot.network import Cosmos3VFMNetworkConfig
    from cosmos_framework.runtime.manifests.mot import build_cosmos3_vfm_network as Cosmos3VFMNetwork

    torch.manual_seed(912)
    language_model = _IdentityLanguageModel()
    config = Cosmos3VFMNetworkConfig(
        vlm_config=language_model.config,
        latent_channel_size=2,
        latent_patch_size=1,
        joint_attn_implementation=attention,
    )
    config.multiview_attention_config.backend = "maskless"
    config.multiview_attention_config.mask.attention_scope = "decomposed"
    reference = Cosmos3VFMNetwork(language_model, config)
    network = copy.deepcopy(reference)
    network.parallel_dims = dims
    bind_context_parallel_execution(network, pack_ops=build_sequence_pack_ops())
    vision = ModalityData(
        sequence_indexes=torch.arange(2, 7),  # [5]
        mse_loss_indexes=torch.tensor([4, 5, 6]),  # [3]
        timesteps=torch.tensor([0.5, 0.5, 0.5]),  # [T_noisy]
        token_shapes=[(5, 1, 1)],
        tokens=[torch.randn(1, 2, 5, 1, 1)],  # list[[1,C,T,H,W]]
        noisy_frame_indexes=[torch.tensor([2, 3, 4])],  # list[[T_noisy]]
        condition_mask=[torch.tensor([1, 1, 0, 0, 0])],  # list[[T]]
        seconds_per_frame=[1.0],
    )
    batch = PackedSequence(
        sample_lens=[7],
        split_lens=[2, 5],
        attn_modes=["causal", "full"],
        sequence_length=7,
        text_ids=torch.tensor([0, 1]),  # [N_text]
        text_indexes=torch.tensor([0, 1]),  # [N_text]
        position_ids=torch.zeros(3, 7, dtype=torch.long),  # [3,N]
        vision=vision,
    )
    if attention == "multiview":
        batch.num_vision_items_per_sample = [1]
        batch.num_views_per_vision_item = [1]
    expected = reference(batch)
    assert "last_hidden_state" in expected
    local = network(batch)
    assert "last_hidden_state" not in local
    torch.testing.assert_close(local["preds_vision"][0], expected["preds_vision"][0])
    with torch.no_grad():
        inference = network(batch)
    assert "last_hidden_state" not in inference
    torch.testing.assert_close(inference["preds_vision"][0], expected["preds_vision"][0])
    network.eval()
    evaluation = network(batch)
    assert "last_hidden_state" not in evaluation
    torch.testing.assert_close(evaluation["preds_vision"][0], expected["preds_vision"][0])
    network.train()
    if attention == "two_way":
        network.attention_io_layout = "replicated"
        bind_context_parallel_execution(network, pack_ops=build_sequence_pack_ops())
        replicated = network(batch)
        assert "last_hidden_state" in replicated
        torch.testing.assert_close(replicated["preds_vision"][0], expected["preds_vision"][0])
        torch.testing.assert_close(replicated["last_hidden_state"], expected["last_hidden_state"])
        network.attention_io_layout = "sequence_sharded"
        bind_context_parallel_execution(network, pack_ops=build_sequence_pack_ops())
        network.language_model.lm_head = nn.Linear(8, 8)
        reference.language_model.lm_head = copy.deepcopy(network.language_model.lm_head)
        network.predict_text_tokens = True
        reference.predict_text_tokens = True
        batch.ce_loss_indexes = torch.tensor([1])  # [N_ce]
        text_loss = network(batch)
        expected_text_loss = reference(batch)
        assert "last_hidden_state" in text_loss and text_loss["ce_preds"].shape == (1, 8)
        torch.testing.assert_close(text_loss["preds_vision"][0], expected_text_loss["preds_vision"][0])
        torch.testing.assert_close(text_loss["ce_preds"], expected_text_loss["ce_preds"])
        torch.testing.assert_close(text_loss["last_hidden_state"], expected_text_loss["last_hidden_state"])
    elif attention == "three_way":
        # One temporal supertoken uses the dense causal fallback without requiring a NATTEN kernel.
        vision.tokens = [vision.tokens[0].reshape(1, 2, 1, 1, 5)]  # list[[1,C,T,H,W]]
        vision.token_shapes = [(1, 1, 5)]
        vision.noisy_frame_indexes = [torch.tensor([0])]  # list[[T_noisy]]
        vision.mse_loss_indexes = torch.arange(2, 7)  # [N_noisy]
        vision.timesteps = torch.full((5,), 0.5)  # [N_noisy]
        causal = network(batch, video_temporal_causal=True)
        causal_reference = reference(batch, video_temporal_causal=True)
        assert "last_hidden_state" not in causal
        torch.testing.assert_close(causal["preds_vision"][0], causal_reference["preds_vision"][0])


def _check_local_decoders(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        dims = ParallelDims(world_size=2, dp_shard=2, dp_replicate=1, cp=2)
        dims.build_meshes("cpu")
        for projector_type in ("shared_weight_no_bias", "domain_aware"):
            _check_decoder_parity(dims, projector_type, compiled=False)
        _check_decoder_parity(dims, "domain_aware", compiled=True)
        for attention in ("two_way", "three_way", "multiview"):
            _check_forward_gates(dims, attention)
        _check_replay_cache_gradients(dims)
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_local_prediction_decoders_and_forward_gates(tmp_path: Path) -> None:
    """Exercise real heads/unpacking, empty local modalities, compiled decoders, and default inference."""
    pytest.importorskip("transformers", reason="Cosmos3 network tests require transformers.")
    mp.spawn(_check_local_decoders, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)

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

"""Check CP output gathering against an unsharded, globally averaged objective."""

import copy
from datetime import timedelta
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from cosmos_framework.model.mot.sequence_pack import from_mode_splits
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies.context_parallel import (
    get_context_parallel_last_hidden_state as _get_context_parallel_last_hidden_state,
)
from cosmos_framework.parallelism.strategies.context_parallel_inputs import (
    ContextParallelInput as _ContextParallelInput,
)
from cosmos_framework.runtime.manifests.mot import (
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


get_context_parallel_last_hidden_state = partial(_get_context_parallel_last_hidden_state, pack_ops=_PACK_OPS)


class _GatheredPrediction(nn.Module):
    """Project locally owned inputs, then exercise CP and gathered output gradients."""

    parallel_dims: ParallelDims | None
    encoder: nn.Linear
    trunk: nn.Linear
    decoder: nn.Linear
    text_length: int

    def __init__(self, parallel_dims: ParallelDims | None, text_length: int) -> None:
        super().__init__()
        self.parallel_dims = parallel_dims
        self.text_length = text_length
        self.encoder = nn.Linear(5, 7, dtype=torch.float64)
        self.trunk = nn.Linear(7, 7, dtype=torch.float64)
        self.decoder = nn.Linear(7, 3, dtype=torch.float64)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # inputs: [N,5], returns: [N,3]
        text_indexes = torch.arange(self.text_length)  # [N_und]
        gen_indexes = torch.arange(self.text_length, len(inputs))  # [N_gen]
        packed = sequence_pack_from_packed_sequence(
            packed_sequence=inputs.new_empty((len(inputs), 0)),  # [N,0]
            attn_modes=["causal", "full"],
            split_lens=[self.text_length, len(inputs) - self.text_length],
            sample_lens=[len(inputs)],
            packed_und_token_indexes=text_indexes,
            packed_gen_token_indexes=gen_indexes,
            full_seq_alignment=4,
            causal_seq_alignment=4,
        )
        positions = torch.arange(len(inputs))  # [N]
        ownership = ContextParallelInput.from_packed(packed, positions, self.parallel_dims)
        shard = ownership.select(positions)
        encoded = self.encoder(inputs[shard.source_rows]).tanh()  # [N_local,7]
        local_hidden = encoded.new_zeros((ownership.local_length, encoded.shape[-1]))  # [L,7]
        shard.write(local_hidden, encoded)
        local_pack = ownership.pack(local_hidden)
        text = self.trunk(local_pack["causal_seq"]).tanh()  # [N_und_local,7]
        gen = self.trunk(local_pack["full_only_seq"]).tanh()  # [N_gen_local,7]
        outputs = from_mode_splits(text, gen, local_pack)
        gathered = get_context_parallel_last_hidden_state(outputs, self.parallel_dims)  # [N,7]
        return self.decoder(gathered)  # [N,3]


def _compare_gradients(
    rank: int,
    world_size: int,
    cp_size: int,
    text_length: int,
    rendezvous: str,
) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=120)
    )
    try:
        dims = ParallelDims(world_size=world_size, dp_shard=world_size, dp_replicate=1, cp=cp_size)
        dims.build_meshes("cpu")
        torch.manual_seed(482)
        reference = _GatheredPrediction(None, text_length)
        actual = copy.deepcopy(reference)
        actual.parallel_dims = dims
        distributed_model = DistributedDataParallel(actual)
        group_count = world_size // cp_size
        inputs = [torch.randn(text_length + 9, 5, dtype=torch.float64) for _ in range(group_count)]  # list[[N,5]]
        expected_outputs = [reference(value) for value in inputs]  # list[[N,3]]
        expected_loss = torch.stack([value.square().mean() for value in expected_outputs]).mean()  # []
        actual_output = distributed_model(inputs[rank // cp_size])  # [N,3]
        actual_loss = actual_output.square().mean()  # []
        torch.testing.assert_close(actual_output, expected_outputs[rank // cp_size], atol=1e-12, rtol=1e-12)
        actual_loss.backward()
        expected_loss.backward()
        for name, parameter in actual.named_parameters():
            expected = dict(reference.named_parameters())[name]
            assert parameter.grad is not None and expected.grad is not None, name
            torch.testing.assert_close(parameter.grad, expected.grad, atol=1e-12, rtol=1e-10, msg=name)
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("cp_size", "text_length"), [(1, 3), (2, 3), (2, 0)])
# Budget only (RF-032-4 VTC-238, re-placed after the scaffold's sync 4 restructured this file around the FU6 decorator
# of VTC-227): 17.1 / 17.7 / 16.9 s (18.0 / 17.8 / 18.1 s with a second leg co-located on the node) over its three
# parameters in the shadow CI's job A order on the merged tree (ARM cpu node), against 17.5 s at most in the pre-
# sync-4 ARM lane-order repro whose x86 junit counterpart was 28.3 / 25.4 / 24.1 s; within 2.5x of the lanes' 60 s
# pytest-timeout, which co-located pods cross (VTC-203/215-217 class); the assertions are unchanged.
@pytest.mark.timeout(300)
def test_context_parallel_output_parameter_gradients(cp_size: int, text_length: int, tmp_path: Path) -> None:
    """Check CP1/CP2 gradients with real collectives, DP samples, and padding."""
    mp.spawn(
        _compare_gradients,
        args=(4, cp_size, text_length, (tmp_path / "rendezvous").as_uri()),
        nprocs=4,
        join=True,
    )


def _check_interleaved_output(
    dims: ParallelDims,
    split_lens: list[int],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> None:
    """Check a two-sample permutation and independent rank cotangents."""
    width = 64
    length = sum(split_lens)
    original = (
        torch.arange(length * width, device=device, dtype=torch.float32).reshape(length, width).to(dtype)
    )  # [N,D]
    positions = torch.arange(length, device=device)  # [N]
    und_indices = torch.cat(
        (positions[: split_lens[0]], positions[sum(split_lens[:2]) : sum(split_lens[:3])])
    )  # [N_und]
    gen_indices = torch.cat(
        (positions[split_lens[0] : sum(split_lens[:2])], positions[sum(split_lens[:3]) :])
    )  # [N_gen]
    packed = sequence_pack_from_packed_sequence(
        packed_sequence=original,
        attn_modes=["causal", "full", "causal", "full"],
        split_lens=split_lens,
        sample_lens=[sum(split_lens[:2]), sum(split_lens[2:])],
        packed_und_token_indexes=und_indices,
        packed_gen_token_indexes=gen_indices,
        full_seq_alignment=dims.cp_size,
        causal_seq_alignment=dims.cp_size,
    )
    ownership = ContextParallelInput.from_packed(packed, positions, dims)
    local_pack = ownership.input_pack
    und = local_pack["causal_seq"].detach().clone().requires_grad_(True)  # [N_und_local,D]
    gen = local_pack["full_only_seq"].detach().clone().requires_grad_(True)  # [N_gen_local,D]
    outputs = from_mode_splits(und, gen, local_pack)
    # A noncontiguous, rank-dependent cotangent catches wrong reduction, rank and token order.
    cotangent = torch.arange(length * width, device=device, dtype=torch.float32).remainder_(17)  # [N*D]
    cotangent = cotangent.reshape(width, length).T.to(dtype)  # [N,D]
    cotangent.mul_(dims.cp_rank + 1)  # [N,D]
    actual = get_context_parallel_last_hidden_state(outputs, dims)  # [N,D]
    torch.testing.assert_close(actual, original, atol=0, rtol=0)
    gradients = torch.autograd.grad(actual, (und, gen), cotangent)  # tuple[[N_und_local,D],[N_gen_local,D]]
    factor = dims.cp_size * (dims.cp_size + 1) // 2
    expected_full = cotangent / (dims.cp_rank + 1) * factor  # [N,D]
    for gradient, indices in zip(gradients, (und_indices, gen_indices), strict=True):
        local_rows = gradient.shape[0]
        offset = dims.cp_rank * local_rows
        count = max(0, min(local_rows, indices.numel() - offset))
        expected = torch.zeros_like(gradient)  # [N_local,D]
        expected[:count] = expected_full[indices[offset : offset + count]]  # [count,D]
        torch.testing.assert_close(gradient, expected, atol=0, rtol=0)


def _compare_interleaved_gradients(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    try:
        dims = ParallelDims(world_size=4, dp_shard=4, dp_replicate=1, cp=2)
        dims.build_meshes("cpu")
        for lengths in ([3, 5, 2, 7], [0, 5, 0, 7], [3, 0, 2, 0]):
            _check_interleaved_output(dims, lengths, device=torch.device("cpu"))
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_context_parallel_interleaved_output_gradients(tmp_path: Path) -> None:
    mp.spawn(_compare_interleaved_gradients, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4, join=True)

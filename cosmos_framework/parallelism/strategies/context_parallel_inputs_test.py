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

"""Check early input ownership independently of attention and distributed collectives."""

import weakref
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch._dynamo.testing import CompileCounter
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    from_mode_splits,
    get_num_real_tokens,
)
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies.context_parallel_inputs import (
    ContextParallelInput as _ContextParallelInput,
)
from cosmos_framework.parallelism.strategies.context_parallel_inputs import LocalInputShard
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


def _layout() -> tuple[SequencePack, torch.Tensor]:
    positions = torch.arange(10)  # [N]
    packed = sequence_pack_from_packed_sequence(
        positions.new_empty((10, 0), dtype=torch.float64),  # [N,0]
        attn_modes=["causal", "full", "causal", "full"],
        split_lens=[2, 3, 1, 4],
        sample_lens=[5, 5],
        packed_und_token_indexes=torch.tensor([0, 1, 5]),  # [U]
        packed_gen_token_indexes=torch.tensor([2, 3, 4, 6, 7, 8, 9]),  # [G]
        cp_world_size=4,
    )
    return packed, positions


def _owner(packed: SequencePack, positions: torch.Tensor, rank: int) -> ContextParallelInput:  # positions: [N]
    dims = cast(ParallelDims, SimpleNamespace(cp_enabled=True, cp_rank=rank, cp_size=4))
    return ContextParallelInput.from_packed(packed, positions, dims)


@pytest.mark.L0
@pytest.mark.CPU
def test_early_input_projection_matches_full_projection_and_gradients() -> None:
    """Uneven streams and empty modality shards preserve projections and zero padding."""
    packed, positions = _layout()
    projection = torch.nn.Linear(2, 3, dtype=torch.float64)
    inputs = torch.arange(20, dtype=torch.float64).reshape(10, 2).requires_grad_()  # [N,2]
    full = projection(inputs)  # [N,3]
    expected = torch.zeros((20, 3), dtype=torch.float64)  # [CP*L,3]
    first_owner = _owner(packed, positions, 0)
    expected = expected.index_copy(0, first_owner.global_rows, full)  # [CP*L,3]
    local_outputs = []
    selected_count = 0
    for rank in range(4):
        owner = _owner(packed, positions, rank)
        hidden = inputs.new_zeros((owner.local_length, 3))  # [L,3]
        # Two modality passes, including an entirely empty shard on the last rank.
        for indices in (positions[::2], positions[1::2]):
            shard = owner.select(indices)
            selected_count += shard.source_rows.numel()
            encoded = projection(inputs.index_select(0, indices[shard.source_rows]))  # [M_local,3]
            shard.write(hidden, encoded)
        hidden_reference = weakref.ref(hidden)
        local_pack = owner.pack(hidden)
        del hidden
        assert hidden_reference() is None
        local_outputs.append(torch.cat((local_pack["causal_seq"], local_pack["full_only_seq"])))  # [L,3]
        real_und, real_gen = get_num_real_tokens(local_pack)
        assert real_und + real_gen == sum(((first_owner.global_rows // owner.local_length) == rank).tolist())
        for key in ("causal_seq", "full_only_seq"):
            stream = local_pack[key]  # [S_local,3]
            assert stream.untyped_storage().nbytes() == stream.numel() * stream.element_size()
    actual = torch.cat(local_outputs)  # [CP*L,3]
    assert selected_count == inputs.shape[0]
    torch.testing.assert_close(actual, expected)
    actual_gradients = torch.autograd.grad(actual.square().sum(), (inputs, *projection.parameters()))
    expected_gradients = torch.autograd.grad(expected.square().sum(), (inputs, *projection.parameters()))
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.L0
@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.CPU),
        pytest.param(
            "cuda",
            marks=[pytest.mark.GPU, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")],
        ),
    ],
)
def test_local_input_streams_reuse_checkpoint_graph_and_preserve_gradients(device: str) -> None:
    """First-layer packing matches the independent stream storage of later layers."""
    packed, positions = _layout()
    owner = _owner(packed, positions, 0)
    hidden = torch.arange(owner.local_length * 3, dtype=torch.float64, device=device).reshape(
        owner.local_length, 3
    )  # [L,3]
    hidden.requires_grad_()  # [L,3]
    reference_hidden = hidden.detach().clone().requires_grad_()  # [L,3]
    actual = owner.pack(hidden)
    expected = from_mode_splits(
        reference_hidden[: owner.und_length],  # [U_local,3]
        reference_hidden[owner.und_length :],  # [G_local,3]
        owner.input_pack,
    )

    class StreamLayer(torch.nn.Module):
        def forward(self, pack: SequencePack) -> SequencePack:
            return from_mode_splits(
                pack["causal_seq"].sin(),  # [U_local,3]
                pack["full_only_seq"].cos(),  # [G_local,3]
                pack,
            )

    layer = StreamLayer()
    counter = CompileCounter()
    compiled = torch.compile(
        checkpoint_wrapper(layer, preserve_rng_state=False), backend=counter, dynamic=True, fullgraph=True
    )
    for _ in range(2):
        actual = compiled(actual)
        expected = layer(expected)
        for key in ("causal_seq", "full_only_seq"):
            torch.testing.assert_close(actual[key], expected[key])
    actual_loss = actual["causal_seq"].square().sum() + actual["full_only_seq"].square().sum()  # []
    expected_loss = expected["causal_seq"].square().sum() + expected["full_only_seq"].square().sum()  # []
    (actual_gradient,) = torch.autograd.grad(actual_loss, hidden)  # [L,3]
    (expected_gradient,) = torch.autograd.grad(expected_loss, reference_hidden)  # [L,3]
    torch.testing.assert_close(actual_gradient, expected_gradient)
    assert counter.frame_count == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_input_write_releases_source_before_backward() -> None:
    """Projection/timestep outputs stay transient while their gradients remain connected."""
    inputs = torch.ones(3, 2, requires_grad=True)  # [M,D]
    values = inputs * 2  # [M,D]
    source_reference = weakref.ref(values)
    hidden = inputs.new_zeros((5, 2))  # [L,D]
    shard = LocalInputShard(torch.arange(3), torch.tensor([0, 2, 4]), None)
    shard.write(hidden, values)  # [L,D]
    del values
    assert source_reference() is None
    hidden.sum().backward()
    torch.testing.assert_close(inputs.grad, torch.full_like(inputs, 2))


@pytest.mark.L0
@pytest.mark.CPU
def test_capture_safe_input_routing_changes_without_dynamic_shapes() -> None:
    """One compiled selection handles changed ownership, masking dummy values and bias."""
    packed, positions = _layout()
    mrope = torch.stack((positions, positions + 20, positions + 40))  # [3,N]
    owner = _owner(packed, mrope, 1)

    def encode(indices: torch.Tensor, values: torch.Tensor) -> torch.Tensor:  # [M], [M,2] -> [L,2]
        shard = owner.select(indices)
        assert shard.source_rows.shape == (owner.local_length,)
        hidden = values.new_zeros((owner.local_length, 2))  # [L,2]
        shard.write(hidden, values.index_select(0, shard.source_rows) + 7)  # [L,2]
        return hidden

    compiled = torch.compile(encode, backend="eager", fullgraph=True)
    values = torch.arange(6, dtype=torch.float64).reshape(3, 2)  # [M,2]
    for indices in (torch.tensor([0, 1, 2]), torch.tensor([5, 6, 7])):
        with torch.no_grad():
            actual = compiled(indices, values)  # [L,2]
        expected = values.new_zeros((owner.local_length, 2))  # [L,2]
        shard = owner.select(indices)
        shard.write(expected, values.index_select(0, shard.source_rows) + 7)  # [M_local,2]
        torch.testing.assert_close(actual, expected)
    # Rank 1 owns causal token 5, then causal padding; its GEN stream begins at 6.
    torch.testing.assert_close(owner.position_ids[:, 0], mrope[:, 5])
    torch.testing.assert_close(owner.position_ids[:, 1], torch.zeros(3, dtype=torch.int64))
    torch.testing.assert_close(owner.position_ids[:, 2:], mrope[:, [6, 7, 8]])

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

"""Check local projection against gathered-hidden and unsharded objectives."""

import copy
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from cosmos_framework.model.mot.sequence_pack import from_mode_splits
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies import context_parallel_predictions
from cosmos_framework.parallelism.strategies.context_parallel import (
    get_context_parallel_last_hidden_state as _get_context_parallel_last_hidden_state,
)
from cosmos_framework.parallelism.strategies.context_parallel_inputs import (
    ContextParallelInput as _ContextParallelInput,
)
from cosmos_framework.parallelism.strategies.context_parallel_predictions import (
    ContextParallelOutput as _ContextParallelOutput,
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


class ContextParallelOutput(_ContextParallelOutput):
    @classmethod
    def from_packed(cls, packed_outputs, parallel_dims):  # type: ignore[override]
        return _ContextParallelOutput.from_packed(packed_outputs, parallel_dims, pack_ops=_PACK_OPS)


get_context_parallel_last_hidden_state = partial(_get_context_parallel_last_hidden_state, pack_ops=_PACK_OPS)


def _two_sample_pack(split_lens: list[int], cp_world_size: int = 1) -> tuple[Any, torch.Tensor]:
    """Pack two samples' [causal, full] splits as zero-width tokens; returns the pack and [N] positions."""
    positions = torch.arange(sum(split_lens))  # [N]
    first_end = sum(split_lens[:2])
    und_indices = torch.cat((positions[: split_lens[0]], positions[first_end : first_end + split_lens[2]]))  # [U]
    gen_indices = torch.cat((positions[split_lens[0] : first_end], positions[first_end + split_lens[2] :]))  # [G]
    # Omit zero-length splits so single-mode cases retain a physically empty other stream.
    mode_lengths = [
        (mode, length)
        for mode, length in zip(("causal", "full", "causal", "full"), split_lens, strict=True)
        if length > 0
    ]
    packed = sequence_pack_from_packed_sequence(
        packed_sequence=positions.new_empty((len(positions), 0), dtype=torch.float64),  # [N,0]
        attn_modes=[mode for mode, _ in mode_lengths],
        split_lens=[length for _, length in mode_lengths],
        sample_lens=[first_end, sum(split_lens[2:])],
        packed_und_token_indexes=und_indices,
        packed_gen_token_indexes=gen_indices,
        cp_world_size=cp_world_size,
        full_seq_alignment=4,
        causal_seq_alignment=4,
    )
    return packed, positions


class _MultimodalPrediction(nn.Module):
    """Exercise local input projections, CP, and two prediction heads."""

    split_lens: list[int]
    parallel_dims: ParallelDims | None
    project_locally: bool
    reuse_input_routing: bool
    encoder: nn.Linear
    trunk: nn.Linear
    vision_head: nn.Linear
    action_head: nn.Linear

    def __init__(self, split_lens: list[int]) -> None:
        super().__init__()
        self.split_lens = split_lens
        self.parallel_dims = None
        self.project_locally = False
        self.reuse_input_routing = False
        self.encoder = nn.Linear(5, 7, dtype=torch.float64)
        self.trunk = nn.Linear(7, 7, dtype=torch.float64)
        self.vision_head = nn.Linear(7, 3, dtype=torch.float64)
        self.action_head = nn.Linear(7, 2, dtype=torch.float64)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map [N,5] inputs to requested-order vision [V,3] and action [A,2] predictions."""
        packed, positions = _two_sample_pack(self.split_lens)  # pack, [N]
        ownership = ContextParallelInput.from_packed(packed, positions, self.parallel_dims)
        shard = ownership.select(positions)
        encoded = self.encoder(inputs[shard.source_rows]).tanh()  # [N_local,7]
        local_hidden = encoded.new_zeros((ownership.local_length, encoded.shape[-1]))  # [L,7]
        shard.write(local_hidden, encoded)
        local_pack = ownership.pack(local_hidden)
        und = self.trunk(local_pack["causal_seq"]).tanh()  # [U_local,7]
        gen = self.trunk(local_pack["full_only_seq"]).tanh()  # [G_local,7]
        outputs = from_mode_splits(und, gen, local_pack)
        # These lists deliberately mix UND/GEN tokens and reverse the packed token order.
        vision_indices = positions.flip(0)[::2]  # [V]
        action_indices = torch.tensor([len(inputs) - 1, 0])  # [A=2]
        action_domain_scale = torch.tensor([2.0, 5.0], dtype=inputs.dtype).unsqueeze(1)  # [A,1]
        if self.project_locally:
            assert self.parallel_dims is not None
            context = ContextParallelOutput.from_packed(outputs, self.parallel_dims)
            # The network reuses the routing its input pass computed for the loss indexes.
            vision_routing = ownership.select(vision_indices) if self.reuse_input_routing else None
            vision_shard = context.select(vision_indices, input_shard=vision_routing)
            local_vision = self.vision_head(vision_shard.hidden_states)  # [V_local,3]
            vision = vision_shard.gather(local_vision)  # [V,3]
            action_routing = ownership.select(action_indices) if self.reuse_input_routing else None
            action_shard = context.select(action_indices, input_shard=action_routing)
            # Domain metadata must follow requested-token positions, not local hidden rows.
            local_domain_scale = action_domain_scale[action_shard.prediction_indices]  # [A_local,1]
            local_action = self.action_head(action_shard.hidden_states) * local_domain_scale  # [A_local,2]
            action = action_shard.gather(local_action)  # [A,2]
        else:
            hidden = get_context_parallel_last_hidden_state(outputs, self.parallel_dims)  # [N,7]
            vision = self.vision_head(hidden[vision_indices])  # [V,3]
            action = self.action_head(hidden[action_indices]) * action_domain_scale  # [A,2]
        return vision, action


def _prediction_loss(predictions: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Combine vision [V,3] and action [A,2] predictions into one scalar objective."""
    vision, action = predictions
    return vision.square().mean() + 0.7 * action.sin().mean()  # []


def _check_compiled_inference_selection(dims: ParallelDims) -> None:
    """Selection keeps fixed local shapes and recomputes routing when requested tokens change."""
    local_length = 3
    start = dims.cp_rank * local_length
    hidden = torch.arange(start * 2, (start + local_length) * 2).reshape(local_length, 2)  # [L,D]
    # Interleave ranks and leave the final row on ranks 2 and 3 as padding.
    global_rows = torch.tensor([0, 3, 6, 9, 1, 4, 7, 10, 2, 5])  # [N]
    context = ContextParallelOutput(hidden, global_rows, dims.cp_mesh, dims.cp_rank)

    def select(
        indices: torch.Tensor,  # [M]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # [L,D],[L],[L],[M]
        shard = context.select(indices)
        return shard.hidden_states, shard.prediction_indices, shard.local_rows, shard.gather_rows

    compiled_select = torch.compile(select, backend="eager", fullgraph=True)
    with torch.no_grad():
        # Ranks 2 and 3 own no first-call tokens, but both gain ownership on the next call.
        for indices in (
            torch.tensor([1, 9, 0]),  # [M]
            torch.tensor([7, 2, 4]),  # [M]
            torch.empty(0, dtype=torch.long),  # [0]
        ):
            selected_hidden, prediction_indices, local_rows, gather_rows = compiled_select(indices)  # [L,D],[L],[L],[M]
            expected_gather = global_rows[indices]  # [M]
            expected_hidden = hidden if indices.numel() else hidden[:0]  # [L,D] or [0,D]
            expected_local_rows = torch.arange(len(expected_hidden))  # [L] or [0]
            expected_order = torch.zeros(len(expected_hidden), dtype=torch.long)  # [L] or [0]
            for prediction_index, global_row in enumerate(expected_gather.tolist()):
                if start <= global_row < start + local_length:
                    expected_order[global_row - start] = prediction_index  # []
            torch.testing.assert_close(selected_hidden, expected_hidden)
            torch.testing.assert_close(local_rows, expected_local_rows)
            torch.testing.assert_close(gather_rows, expected_gather)
            torch.testing.assert_close(prediction_indices, expected_order)


def _compare_projection_placement(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=90))
    try:
        for cp_size, lengths in ((2, [3, 5, 2, 7]), (4, [3, 5, 2, 7]), (4, [0, 1, 0, 2]), (4, [2, 0, 1, 0])):
            dims = ParallelDims(world_size=4, dp_shard=4, dp_replicate=1, cp=cp_size)
            dims.build_meshes("cpu")
            torch.manual_seed(482)
            reference = _MultimodalPrediction(lengths)
            group_count = 4 // cp_size
            inputs = [torch.randn(sum(lengths), 5, dtype=torch.float64) for _ in range(group_count)]  # list[[N,5]]
            expected = [reference(value) for value in inputs]  # list[tuple[[V,3],[A,2]]]
            expected_loss = torch.stack([_prediction_loss(value) for value in expected]).mean()  # []
            expected_loss.backward()
            # Compare every placement independently with the global DP-averaged reference.
            for project_locally, reuse_input_routing in ((False, False), (True, False), (True, True)):
                actual = copy.deepcopy(reference)
                actual.zero_grad(set_to_none=True)
                actual.parallel_dims = dims
                actual.project_locally = project_locally
                actual.reuse_input_routing = reuse_input_routing
                distributed_model = DistributedDataParallel(actual)
                gather_impl = context_parallel_predictions.all_gather_tensor
                with patch.object(context_parallel_predictions, "all_gather_tensor", wraps=gather_impl) as gather:
                    predictions = distributed_model(inputs[rank // cp_size])  # tuple[[V,3],[A,2]]
                    if project_locally:
                        # Only output-width rows may be communicated by the new path.
                        assert [call.args[0].shape[-1] for call in gather.call_args_list] == [3, 2]
                for output, expected_output in zip(predictions, expected[rank // cp_size], strict=True):
                    torch.testing.assert_close(output, expected_output, atol=1e-12, rtol=1e-12)
                loss = _prediction_loss(predictions)  # []
                loss.backward()
                reference_parameters = dict(reference.named_parameters())
                for name, parameter in actual.named_parameters():
                    expected_parameter = reference_parameters[name]
                    assert parameter.grad is not None and expected_parameter.grad is not None, name
                    torch.testing.assert_close(
                        parameter.grad, expected_parameter.grad, atol=1e-12, rtol=1e-10, msg=name
                    )
                if project_locally:
                    with torch.no_grad():
                        inference = distributed_model(inputs[rank // cp_size])  # tuple[[V,3],[A,2]]
                    for output, expected_output in zip(inference, expected[rank // cp_size], strict=True):
                        torch.testing.assert_close(output, expected_output, atol=1e-12, rtol=1e-12)
        _check_compiled_inference_selection(dims)
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_local_prediction_gather_matches_global_objective(tmp_path: Path) -> None:
    """Check CP2/CP4, DP averaging, interleaving, padding, and ranks with empty selections."""
    mp.spawn(
        _compare_projection_placement,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=4,
        join=True,
    )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("cp_size", [1, 2, 4, 8])
def test_reused_input_routing_matches_output_ownership(cp_size: int) -> None:
    """Input routing reused for the same indexes equals the output's own selection, without nonzero."""
    generator = torch.Generator().manual_seed(9100 + cp_size)
    layouts = [[3, 5, 2, 7], [0, 1, 0, 2], [2, 0, 1, 0], [9, 31, 4, 17], [1, 1, 1, 1]]
    layouts += [torch.randint(0, 40, (4,), generator=generator).tolist() for _ in range(6)]
    for lengths in layouts:
        if sum(lengths) == 0:
            continue
        packed, positions = _two_sample_pack(lengths, cp_size)  # pack, [N]
        num_tokens = len(positions)
        index_sets = [
            positions,  # [N]
            positions.flip(0)[::2],  # [ceil(N/2)], mixed UND/GEN in reverse order
            torch.tensor([num_tokens - 1, 0]),  # [2]
            torch.randperm(num_tokens, generator=generator)[: max(1, num_tokens // 3)],  # [M]
            torch.empty(0, dtype=torch.long),  # [0]
        ]
        for rank in range(cp_size):
            # Selection reads only the CP rank and mesh size; no process group is needed.
            dims = cast(
                ParallelDims,
                SimpleNamespace(
                    cp_enabled=cp_size > 1,
                    cp_rank=rank,
                    cp_size=cp_size,
                    cp_mesh=SimpleNamespace(size=lambda: cp_size),
                ),
            )
            ownership = ContextParallelInput.from_packed(packed, positions, dims)
            hidden = torch.randn(ownership.local_length, 3, dtype=torch.float64, generator=generator)  # [L,3]
            # Decoder blocks preserve the local stream layout of the input pack.
            context = ContextParallelOutput.from_packed(ownership.pack(hidden), dims)
            for indices in index_sets:
                input_shard = ownership.select(indices)
                expected = context.select(indices)
                with patch.object(torch.Tensor, "nonzero", side_effect=AssertionError("reuse must not call nonzero")):
                    actual = context.select(indices, input_shard=input_shard)
                assert actual.local_length == expected.local_length
                for name in ("hidden_states", "prediction_indices", "local_rows", "gather_rows"):
                    torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
                # Capture-safe inference shards carry a valid mask and keep the fixed-shape routing.
                with torch.no_grad():
                    inference_input = ownership.select(indices)
                    inference_expected = context.select(indices)
                    inference_actual = context.select(indices, input_shard=inference_input)
                for name in ("hidden_states", "prediction_indices", "local_rows", "gather_rows"):
                    torch.testing.assert_close(
                        getattr(inference_actual, name), getattr(inference_expected, name), rtol=0, atol=0
                    )

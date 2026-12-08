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

"""Route low-width inputs to their CP owner before constructing hidden states."""

from dataclasses import dataclass
from typing import Generic, TypeVar

import torch

from cosmos_framework.contracts.model import SequencePackOpsPort
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies.context_parallel import num_local_real_tokens

# RF-056 sync 4 (owner decision RR-01 option A, provisional 2026-11-05, pending Area A review): the SequencePack
# operations reach this parallelism module through the injected SequencePackOpsPort (MR-O Q-51 form).
_SequencePackT = TypeVar("_SequencePackT")


@dataclass(frozen=True)
class LocalInputShard:
    """Rows to encode from one modality and their destinations in the local pack."""

    source_rows: torch.Tensor  # [M_local] or fixed [L] during capture
    local_rows: torch.Tensor  # [M_local] or [L]
    valid_mask: torch.Tensor | None  # [L] during capture
    is_identity: bool = False

    def write(self, buffer: torch.Tensor, values: torch.Tensor) -> None:  # buffer: [L,D], values: [M_local,D]
        """Add projected inputs or timestep embeddings, retaining empty-shard gradients."""
        if self.valid_mask is not None:
            # Capture-safe selection uses dummy source rows for tokens owned by other
            # modalities. Mask after projection so bias cannot make padding nonzero.
            values = torch.where(self.valid_mask[:, None], values, 0)  # [L,D]
        # scatter_add backward saves only the index; index_add would retain the
        # projected/timestep source until backward. expand is a stride-zero view,
        # so this index still stores only one integer per local input row.
        index = self.local_rows[:, None].expand_as(values)  # [M_local,D]
        buffer.scatter_add_(0, index, values)  # [L,D]


@dataclass(frozen=True)
class ContextParallelInput(Generic[_SequencePackT]):
    """Padded local stream layout and ownership of original interleaved token rows.

    Build the global attention pack with a zero-width tensor first. This preserves
    the shared packer's padding and attention metadata without allocating global
    hidden states. CP1 and replicated attention I/O use the same layout with one
    owner; only sequence-sharded CP changes the position-ID representation.
    """

    input_pack: _SequencePackT
    position_ids: torch.Tensor  # [L] or [3,L] for CP; original positions otherwise
    global_rows: torch.Tensor  # [N], original row -> rank-major [UND_local|GEN_local] row
    local_length: int
    und_length: int
    cp_rank: int
    cp_size: int
    pack_ops: SequencePackOpsPort[_SequencePackT]

    @classmethod
    def from_packed(
        cls,
        input_pack: _SequencePackT,
        position_ids: torch.Tensor,  # [N] or [3,N]
        parallel_dims: ParallelDims | None,
        *,
        pack_ops: SequencePackOpsPort[_SequencePackT],
    ) -> "ContextParallelInput":
        """Plan independent UND/GEN ownership using the full CP group."""
        cp_enabled = parallel_dims is not None and parallel_dims.cp_enabled
        if parallel_dims is not None and parallel_dims.cp_enabled:
            rank, world_size = parallel_dims.cp_rank, parallel_dims.cp_size
        else:
            rank, world_size = 0, 1
        und = pack_ops.get_und_seq(input_pack)  # [U,0] for layout-only packs
        gen = pack_ops.get_gen_seq(input_pack)  # [G,0]
        assert und.shape[0] % world_size == 0 and gen.shape[0] % world_size == 0
        und_length = und.shape[0] // world_size
        gen_length = gen.shape[0] // world_size
        local_length = und_length + gen_length
        und_indices = input_pack["_causal_indices"].to(dtype=torch.int64)  # [U_real]
        gen_indices = input_pack["_full_indices"].to(dtype=torch.int64)  # [G_real]
        global_rows = torch.empty(
            und_indices.numel() + gen_indices.numel(), device=und.device, dtype=torch.int64
        )  # [N]
        for indices, stream_length, offset in (
            (und_indices, und_length, 0),
            (gen_indices, gen_length, und_length),
        ):
            if stream_length == 0:
                continue
            stream_rows = torch.arange(indices.numel(), device=indices.device)  # [S_real]
            rows = (stream_rows // stream_length) * local_length + offset + stream_rows % stream_length  # [S_real]
            global_rows.index_copy_(0, indices, rows)  # [N]

        if not cp_enabled:
            return cls(input_pack, position_ids, global_rows, local_length, und_length, rank, world_size, pack_ops)

        local_pack = pack_ops.from_mode_splits(
            und.narrow(0, rank * und_length, und_length),  # [U_local,0]
            gen.narrow(0, rank * gen_length, gen_length),  # [G_local,0]
            input_pack,
            is_sharded=True,
        )
        # Global attention offsets remain global; only per-token metadata follows
        # the local streams. Metadata views retain small integer buffers, not features.
        for key, length in (("_causal_sample_ids", und_length), ("_full_only_sample_ids", gen_length)):
            local_pack[key] = input_pack[key].narrow(0, rank * length, length)  # [S_local]
        local_pack["_num_causal_tokens_local"] = num_local_real_tokens(
            input_pack["_num_causal_tokens"], rank, und_length
        )
        local_pack["_num_full_tokens_local"] = num_local_real_tokens(input_pack["_num_full_tokens"], rank, gen_length)
        und_positions = pack_ops.get_und_position_ids(position_ids, input_pack)  # [U_real] or [3,U_real]
        gen_positions = pack_ops.get_gen_position_ids(position_ids, input_pack)  # [G_real] or [3,G_real]
        is_mrope = position_ids.dim() == 2 and position_ids.shape[0] == 3
        if is_mrope:
            und_positions = und_positions.transpose(0, 1)  # [U_real,3]
            gen_positions = gen_positions.transpose(0, 1)  # [G_real,3]
        und_positions = pack_ops._pad_to_size(und.shape[0], und_positions)  # [U,...]
        gen_positions = pack_ops._pad_to_size(gen.shape[0], gen_positions)  # [G,...]
        local_positions = torch.cat(
            (
                und_positions.narrow(0, rank * und_length, und_length),  # [U_local,...]
                gen_positions.narrow(0, rank * gen_length, gen_length),  # [G_local,...]
            ),
            dim=0,
        )  # [L,...]
        if is_mrope:
            local_positions = local_positions.transpose(0, 1)  # [3,L]
        return cls(local_pack, local_positions, global_rows, local_length, und_length, rank, world_size, pack_ops)

    def select(self, global_indices: torch.Tensor) -> LocalInputShard:  # global_indices: [M]
        """Select compact training rows, or fixed-shape masked rows for CUDA capture."""
        rows = self.global_rows.index_select(0, global_indices.to(dtype=torch.int64))  # [M]
        start = self.cp_rank * self.local_length
        if self.cp_size == 1 or rows.numel() == 0:
            source_rows = torch.arange(rows.numel(), device=rows.device)  # [M]
            return LocalInputShard(source_rows, rows - start, None, is_identity=self.cp_size == 1)
        if torch.is_grad_enabled():
            owned = (rows >= start) & (rows < start + self.local_length)  # [M]
            source_rows = owned.nonzero(as_tuple=True)[0]  # [M_local]
            local_rows = rows.index_select(0, source_rows) - start  # [M_local]
            return LocalInputShard(source_rows, local_rows, None)

        # Inference graphs must replay with changed routing without capturing a
        # data-dependent nonzero. Each modality encodes L rows, masking dummy rows.
        source_order = torch.arange(rows.numel(), device=rows.device)  # [M]
        global_order = torch.full(
            (self.cp_size * self.local_length,), -1, device=rows.device, dtype=torch.int64
        )  # [CP*L]
        global_order.index_copy_(0, rows, source_order)  # [CP*L]
        local_order = global_order.narrow(0, start, self.local_length)  # [L]
        source_rows = local_order.clamp_min(0)  # [L]
        local_rows = torch.arange(self.local_length, device=rows.device)  # [L]
        return LocalInputShard(source_rows, local_rows, local_order >= 0)

    def pack(self, hidden_states: torch.Tensor) -> _SequencePackT:  # hidden_states: [L,D]
        """Attach the encoded local streams to their already-built attention metadata."""
        # Decoder blocks return independent stream tensors. Clone these local slices
        # to match that backing layout before the shared compiled checkpoint wrapper;
        # contiguous() would retain the common base and specialize another graph.
        return self.pack_ops.from_mode_splits(
            hidden_states[: self.und_length].clone(),  # [U_local,D]
            hidden_states[self.und_length :].clone(),  # [G_local,D]
            self.input_pack,
        )

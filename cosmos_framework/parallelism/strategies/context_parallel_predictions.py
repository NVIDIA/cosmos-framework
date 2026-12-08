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

"""Project CP-local hidden states and gather only the resulting predictions."""

from dataclasses import dataclass
from typing import TypeVar

import torch
from torch.distributed.device_mesh import DeviceMesh

from cosmos_framework.contracts.model import LocalInputShardPort, SequencePackOpsPort
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies.context_parallel import all_gather_tensor

# RF-056 sync 4 (owner decision RR-01 option A, provisional 2026-11-05, pending Area A review): the SequencePack
# operations reach this parallelism module through the injected SequencePackOpsPort (MR-O Q-51 form).
_SequencePackT = TypeVar("_SequencePackT")


@dataclass(frozen=True)
class LocalPredictionShard:
    """Local projection rows and their positions in one requested prediction stream.

    ``prediction_indices`` selects aligned target or domain metadata from the requested
    global token list. Keeping this ownership information separate from ``gather`` also
    allows a future local loss to consume the projected rows directly.
    """

    hidden_states: torch.Tensor  # [M_local,D]
    prediction_indices: torch.Tensor  # [M_local]
    local_rows: torch.Tensor  # [M_local]
    gather_rows: torch.Tensor  # [M]
    local_length: int
    cp_mesh: DeviceMesh

    def gather(self, predictions: torch.Tensor) -> torch.Tensor:  # predictions: [M_local,O], returns: [M,O]
        """Restore predictions in requested order, summing replicated loss gradients.

        Fixed token-shard padding avoids exchanging per-modality token counts. Small
        modalities communicate unused padded rows, but never hidden-width tensors.
        The existing sum reduce-scatter
        compensates for FSDP/DDP parameter-gradient averaging for both heads and backbone.
        """
        padded = predictions.new_zeros((self.local_length, predictions.shape[-1]))  # [L,O]
        # index_copy stays connected to the projection even on ranks with no selected
        # tokens, so those ranks still execute the gather's backward collective.
        padded = padded.index_copy(0, self.local_rows, predictions)  # [L,O]
        gathered = all_gather_tensor(padded, gather_dim=0, cp_mesh=self.cp_mesh)  # [CP*L,O]
        return gathered.index_select(0, self.gather_rows)  # [M,O]


@dataclass(frozen=True)
class ContextParallelOutput:
    """Local hidden streams with a global-token-to-communication-row mapping."""

    hidden_states: torch.Tensor  # [L,D]
    global_rows: torch.Tensor  # [N]
    cp_mesh: DeviceMesh
    cp_rank: int

    @classmethod
    def from_packed(
        cls,
        packed_outputs: _SequencePackT,
        parallel_dims: ParallelDims,
        *,
        pack_ops: SequencePackOpsPort[_SequencePackT],
    ) -> "ContextParallelOutput":
        """Build routing metadata for a CP-sharded output pack without gathering features."""
        und = pack_ops.get_und_seq(packed_outputs)  # [U_local,D]
        gen = pack_ops.get_gen_seq(packed_outputs)  # [G_local,D]
        hidden_states = torch.cat((und, gen), dim=0)  # [L,D]
        und_indices = packed_outputs["_causal_indices"].to(dtype=torch.int64)  # [U]
        gen_indices = packed_outputs["_full_indices"].to(dtype=torch.int64)  # [G]
        global_rows = torch.empty(
            und_indices.numel() + gen_indices.numel(), device=hidden_states.device, dtype=torch.int64
        )  # [N]
        local_length = hidden_states.shape[0]
        # SequencePack preserves batch-wide unpadded indices alongside its padded
        # local streams. Gathering [UND_local,GEN_local] yields rank-major rows;
        # map each original token directly to its row in that conceptual tensor.
        for indices, stream_length, local_offset in (
            (und_indices, und.shape[0], 0),
            (gen_indices, gen.shape[0], und.shape[0]),
        ):
            if stream_length == 0:
                continue
            stream_rows = torch.arange(indices.numel(), device=indices.device, dtype=torch.int64)  # [S]
            gathered_rows = (
                (stream_rows // stream_length) * local_length + local_offset + stream_rows % stream_length
            )  # [S]
            global_rows.index_copy_(0, indices, gathered_rows)  # [N]
        return cls(hidden_states, global_rows, parallel_dims.cp_mesh, parallel_dims.cp_rank)

    def select(
        self,
        global_indices: torch.Tensor,  # [M]
        input_shard: LocalInputShardPort | None = None,
    ) -> LocalPredictionShard:
        """Route requested tokens to local heads, keeping inference shapes capture-safe.

        ``input_shard`` is the ``ContextParallelInput.select`` result for the same
        ``global_indices`` on the input pack this output came from. Both packs share
        one token layout, so its compact rows are this rank's ownership. Reusing them
        during training avoids a second data-dependent ``nonzero``: after the decoder,
        that host read waits for the whole forward to finish on the GPU and leaves
        the post-forward work without a queue of launched kernels.
        """
        gather_rows = self.global_rows.index_select(0, global_indices.to(dtype=torch.int64))  # [M]
        local_length = self.hidden_states.shape[0]
        start = self.cp_rank * local_length
        if gather_rows.numel() == 0:
            prediction_indices = gather_rows  # [0]
            local_rows = gather_rows  # [0]
            hidden_states = self.hidden_states[:0]  # [0,D]
        elif torch.is_grad_enabled():
            if input_shard is not None and input_shard.valid_mask is None:
                # Compact training routing; a capture-time shard (valid_mask set) uses fixed rows instead.
                prediction_indices = input_shard.source_rows  # [M_local]
                local_rows = input_shard.local_rows  # [M_local]
            else:
                owned = (gather_rows >= start) & (gather_rows < start + local_length)  # [M]
                prediction_indices = owned.nonzero(as_tuple=True)[0]  # [M_local]
                local_rows = gather_rows.index_select(0, prediction_indices) - start  # [M_local]
            # Selecting from the concatenated streams preserves their autograd connection,
            # including a stream with zero selected tokens on this rank.
            hidden_states = self.hidden_states.index_select(0, local_rows)  # [M_local,D]
        else:
            # Whole-forward AR CUDA graphs cannot capture a data-dependent nonzero.
            # Project the fixed local shard instead. Only requested rows survive gather;
            # other rows use token 0's metadata (e.g. action domain) and are discarded.
            # Routing stays on-device so replay can change token indices without stale
            # cached ownership or retaining hidden tensors from graph warmup.
            prediction_order = torch.arange(gather_rows.numel(), device=gather_rows.device)  # [M]
            global_order = torch.zeros(
                self.cp_mesh.size() * local_length, device=gather_rows.device, dtype=torch.int64
            )  # [CP*L]
            global_order.index_copy_(0, gather_rows, prediction_order)  # [CP*L]
            prediction_indices = global_order.narrow(0, start, local_length)  # [L]
            local_rows = torch.arange(local_length, device=gather_rows.device)  # [L]
            hidden_states = self.hidden_states  # [L,D]
        return LocalPredictionShard(
            hidden_states=hidden_states,
            prediction_indices=prediction_indices,
            local_rows=local_rows,
            gather_rows=gather_rows,
            local_length=local_length,
            cp_mesh=self.cp_mesh,
        )

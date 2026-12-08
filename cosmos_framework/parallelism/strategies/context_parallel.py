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

from typing import Callable, Generic, TypeVar

import torch
from torch import nn
from torch.distributed import ProcessGroup
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

from cosmos_framework.contracts.model import (
    ReplicatedAttentionIOProjectionModelView,
    SequencePackOpsPort,
)
from cosmos_framework.contracts.state import KVToStore, MemoryValuePort
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.logging import log


def _repeat_kv_heads_for_cp(x: torch.Tensor, repeats: int) -> torch.Tensor:
    """Repeat KV heads before CP all-to-all so GQA remains valid after head sharding.

    Args:
        x: KV tensor shaped ``[seq_len,num_kv_heads,head_dim]``.
        repeats: Number of query-head groups served by each KV head.

    Returns:
        KV tensor shaped ``[seq_len,num_kv_heads*repeats,head_dim]``.
    """
    if repeats == 1:
        return x

    seq_len, num_kv_heads, head_dim = x.shape
    x = x[:, :, None, :].expand(seq_len, num_kv_heads, repeats, head_dim)  # [seq_len,num_kv_heads,repeats,head_dim]
    return x.reshape(seq_len, num_kv_heads * repeats, head_dim)  # [seq_len,num_kv_heads*repeats,head_dim]


def num_local_real_tokens(num_real_tokens: int, rank: int, shard_len: int) -> int:
    """
    Count how many of a stream's real (non-padding) tokens land on ``rank``'s contiguous shard.

    Paired with :func:`get_num_real_tokens`: sharding uses this to record the local counts that the
    getter later reads back.

    Args:
        num_real_tokens (int): Real token count for the whole stream.
        rank (int): Context parallel rank owning the shard.
        shard_len (int): Length of each rank's shard of the stream.
    Returns:
        int: Real token count within this rank's shard.
    """
    return max(0, min(shard_len, num_real_tokens - rank * shard_len))


def all_to_all_tensor(
    local_input: torch.Tensor,
    scatter_dim: int,
    gather_dim: int,
    cp_mesh: "DeviceMesh",
) -> torch.Tensor:
    """
    All-to-all via DTensor redistribute.
    Input placement: Shard(gather_dim) -> The dimension we are about to gather was split.
    Output placement: Shard(scatter_dim) -> The dimension we are about to scatter will be split.
    """

    # Wrap local tensor as DTensor with current placement
    # gather_dim is the dimension that is currently sharded locally (so we can gather it to full)
    global_dt = DTensor.from_local(local_input, cp_mesh, [Shard(gather_dim)], run_check=False)

    # Redistribute to new placement (shard scatter_dim)
    new_dt = global_dt.redistribute(cp_mesh, [Shard(scatter_dim)])

    # Convert back to local
    return new_dt.to_local()


def all_gather_tensor(
    local_input: torch.Tensor,
    gather_dim: int,
    cp_mesh: "DeviceMesh",
) -> torch.Tensor:  # local_input: [*local_shape], returns: [*global_shape]
    """
    All-gather via DTensor redistribute.
    Input placement: Shard(gather_dim) -> The dimension we are about to gather was split.
    Output placement: Replicate() -> Full copy on each rank.

    Backward sums CP contributions to compensate for FSDP/DDP parameter-gradient averaging.
    """
    # Wrap local tensor as DTensor with current placement
    global_dt = DTensor.from_local(local_input, cp_mesh, [Shard(gather_dim)], run_check=False)  # [*global_shape]

    # Redistribute to new placement (Replicate)
    new_dt = global_dt.redistribute(cp_mesh, [Replicate()])  # [*global_shape]

    # Convert back to local and sum replicated loss contributions in backward.
    return new_dt.to_local(grad_placements=[Partial()])  # [*global_shape]


def gather_seq_scatter_heads(
    x: torch.Tensor,
    seq_dim: int,
    head_dim: int,
    cp_mesh: DeviceMesh,
) -> torch.Tensor:
    """
    A func to sync embedding input with alltoall in sequence parallel.
    gather sequence dimension and scatter head dim:
    For example, when seq_dim is 0, head_dim is 1, the transformation is:
    [z, seq/n, h, ...] -> [z, seq, h/n, ...]
    Args:
        x: shape of [z, seq, h, ...]
        seq_dim: the dimension to gather
        head_dim: the dimension to scatter
        cp_mesh: sequence-sharded context-parallel mesh
    Returns:
        torch.Tensor: shape of gathered and scattered tensor
    """
    return all_to_all_tensor(x, head_dim, seq_dim, cp_mesh)


def gather_heads_scatter_seq(
    x: torch.Tensor,
    head_dim: int,
    seq_dim: int,
    cp_mesh: DeviceMesh,
) -> torch.Tensor:
    """
    A func to sync attention result with alltoall in sequence parallel.
    gather head dimension and scatter seq dim:
    For example, when seq_dim is 0, head_dim is 1, the transformation is:
    [seq, h/n, ...] -> [seq/n, h, ...]

    Args:
        x (torch.Tensor): shape of [bsz, seq, h/n, ...]
        head_dim (int): the dimension to gather
        seq_dim (int): the dimension to scatter
        cp_mesh (DeviceMesh): sequence-sharded context-parallel mesh
        splits (List[torch.Tensor], optional): Manual splits for variable length scattering

    Returns:
        torch.Tensor: shape of [bsz, seq/n, h, ...]
    """
    return all_to_all_tensor(x, seq_dim, head_dim, cp_mesh)


def _apply_head_sharded_o_proj(
    local_attn_output: torch.Tensor,  # [N,H_local*D]
    projection: nn.Linear,
    feature_slice: slice,
    cp_group: ProcessGroup,
) -> torch.Tensor:  # [N,hidden_size]
    """Apply one local input-column slice of ``projection`` and sum partial outputs."""
    local_weight = projection.weight[:, feature_slice]  # [hidden_size,H_local*D]
    out = torch.nn.functional.linear(local_attn_output, local_weight, bias=None)  # [N,hidden_size]
    torch.distributed.all_reduce(out, op=torch.distributed.ReduceOp.SUM, group=cp_group)
    if projection.bias is not None:
        out = out + projection.bias  # [N,hidden_size]
    return out


class ReplicatedAttentionIOProjection:
    _model: ReplicatedAttentionIOProjectionModelView

    def __init__(self, model: ReplicatedAttentionIOProjectionModelView) -> None:
        self._model = model

    def _replicated_attention_io_q_feature_slice(self) -> slice:
        cp_mesh = self._model.replicated_attention_io_cp_mesh
        assert cp_mesh is not None, "replicated attention I/O requires a CP mesh"
        cp_group = cp_mesh.get_group()
        cp_rank = torch.distributed.get_rank(cp_group)
        cp_size = torch.distributed.get_world_size(cp_group)
        # The joint attention runs with the gen tower's KV head count (und K/V are repeated to it).
        num_kv_heads = self._model.gen_num_key_value_heads
        assert num_kv_heads % cp_size == 0, f"cp_size({cp_size}) must divide num_key_value_heads({num_kv_heads})"
        assert self._model.num_attention_heads % num_kv_heads == 0, (
            f"num_attention_heads({self._model.num_attention_heads}) must be divisible by num_key_value_heads({num_kv_heads})"
        )
        kv_heads_per_rank = num_kv_heads // cp_size
        q_heads_per_kv_head = self._model.num_attention_heads // num_kv_heads
        q_heads_per_rank = kv_heads_per_rank * q_heads_per_kv_head
        q_start = cp_rank * q_heads_per_rank
        q_end = q_start + q_heads_per_rank
        return slice(q_start * self._model.head_dim, q_end * self._model.head_dim)

    def __call__(
        self,
        local_und_attn: torch.Tensor,  # [0,H_local*D]
        local_gen_attn: torch.Tensor,  # [N_gen,H_local*D]
    ) -> tuple[torch.Tensor, torch.Tensor]:  # [0,hidden_size], [N_gen,hidden_size]
        assert local_und_attn.shape[0] == 0, "replicated attention I/O only supports gen-only frame 1+ attention"
        feature_slice = self._replicated_attention_io_q_feature_slice()
        assert feature_slice.start is not None and feature_slice.stop is not None
        expected_local_features = feature_slice.stop - feature_slice.start
        assert local_gen_attn.shape[-1] == expected_local_features, (
            f"Expected local attention features {expected_local_features}, got {local_gen_attn.shape[-1]}"
        )
        cp_mesh = self._model.replicated_attention_io_cp_mesh
        assert cp_mesh is not None, "replicated attention I/O requires a CP mesh"
        cp_group = cp_mesh.get_group()
        und_seq = local_gen_attn.new_empty((0, self._model.hidden_size))  # [0,hidden_size]
        gen_seq = _apply_head_sharded_o_proj(
            local_gen_attn,
            self._model.o_proj_moe_gen,
            feature_slice,
            cp_group,
        )  # [N_gen,hidden_size]
        return und_seq, gen_seq


_SequencePackT = TypeVar("_SequencePackT")
_SplitInfoT = TypeVar("_SplitInfoT")


def get_context_parallel_last_hidden_state(
    packed_outputs: _SequencePackT,
    parallel_dims: ParallelDims | None,
    *,
    pack_ops: SequencePackOpsPort[_SequencePackT],
) -> torch.Tensor:  # packed_outputs streams: [N_local,hidden_size], returns: [N,hidden_size]
    if parallel_dims is None or not parallel_dims.cp_enabled:
        return pack_ops.get_all_seq_unpadded(packed_outputs)

    # Callers requesting full hidden states retain the global sequence. Prediction-only
    # training and replay instead project locally, then gather before unpatchify.
    und_hidden_seq = pack_ops.get_und_seq(packed_outputs)  # [text_shard_len,hidden_size]
    gen_hidden_seq = pack_ops.get_gen_seq(packed_outputs)  # [gen_shard_len,hidden_size]
    gathered_und_seq = all_gather_tensor(
        und_hidden_seq, gather_dim=0, cp_mesh=parallel_dims.cp_mesh
    )  # [text_len,hidden_size]
    gathered_gen_seq = all_gather_tensor(
        gen_hidden_seq, gather_dim=0, cp_mesh=parallel_dims.cp_mesh
    )  # [gen_len,hidden_size]
    gathered_hidden_pack = pack_ops.from_mode_splits(
        gathered_und_seq, gathered_gen_seq, packed_outputs, is_sharded=False
    )
    return pack_ops.get_all_seq_unpadded(gathered_hidden_pack)  # [N,hidden_size]


def context_parallel_attention(
    cp_mesh: DeviceMesh,
    packed_query_states: _SequencePackT,
    packed_key_states: _SequencePackT,
    packed_value_states: _SequencePackT,
    attention_mask: _SplitInfoT,
    attention_function: Callable,
    natten_metadata: dict | None = None,
    memory_value: MemoryValuePort | None = None,
    packed_key_states_normalized: _SequencePackT | None = None,
    *,
    pack_ops: SequencePackOpsPort[_SequencePackT],
) -> tuple[_SequencePackT, KVToStore | None]:
    """Ulysses-style context parallel attention for packed und+gen sequences.

    Each rank holds a sequence shard [S/cp, H, D] for Q and [S/cp, H_kv, D]
    for K/V. Two all-to-all calls convert between seq-sharded and head-sharded
    representations:
      1. gather seq, scatter heads → [S, H/cp, D] for Q and [S, H_kv_local, D] for K/V
      2. run attention on full sequence with reduced heads
      3. gather heads, scatter seq → [S/cp, H, D] (seq-sharded)

    When ``memory_value`` is present, produces head-sharded ``kv_to_store``
    from the post-all-to-all K/V tensors for the caller to write back via
    ``MemoryState.write_for_layer()``.  Does **not** write to any cache
    directly.

    Args:
        cp_mesh: Device mesh for context parallelism.
        packed_query_states: Packed Q for both und and gen tokens, seq-sharded [S/cp, H, D].
        packed_key_states: Packed K for both und and gen tokens, seq-sharded [S/cp, H_kv, D].
        packed_value_states: Packed V for both und and gen tokens, seq-sharded [S/cp, H_kv, D].
        attention_mask: Block mask or split info describing causal/full attention pattern.
        attention_function: Callable implementing the actual attention kernel.
        natten_metadata: Optional neighborhood attention metadata.
        memory_value: Optional memory value for KV-cache training / AR inference.
        packed_key_states_normalized: Optional seq-sharded normed K pack (und tokens RMSNorm-ed
            before RoPE) used for the gen→und cross-attention path.  When provided, the
            und portion is gathered/scattered through the same all-to-all as the regular K
            and forwarded to ``attention_function`` as ``packed_key_states_normalized``.
            The gen portion is shared with ``packed_key_states`` (no separate all-to-all
            needed).  Pass ``None`` (default) to skip and use raw K for all paths.

    Returns:
        (output_pack, kv_to_store):
            output_pack: Packed attention output, seq-sharded [S/cp, H, D].
            kv_to_store: Head-sharded ``(gen_k, gen_v, und_k, und_v)`` when
                ``memory_value`` is present, ``None`` otherwise.
    """
    cp_group = cp_mesh.get_group()
    cp_world_size = torch.distributed.get_world_size(cp_group)
    assert cp_world_size > 1, "Context parallel world size must be greater than 1"
    text_cache = memory_value.text_cache if memory_value is not None else None
    exchanged_text = text_cache.exchanged if text_cache is not None else None
    cached_text = exchanged_text is not None
    # The streams only. These packs are context parallel local shards, and the tower offsets
    # ``get_causal_seq`` would hand out alongside them describe the unsharded stream they were cut
    # from. Nothing below wants them: this pass rebuilds its own ranges from the gathered lengths.
    q_und_seq = packed_query_states["causal_seq"]  # [text_shard_len,H,head_dim]
    q_gen_seq = packed_query_states["full_only_seq"]  # [gen_shard_len,H,head_dim]
    k_und_seq = packed_key_states["causal_seq"]  # [text_shard_len,H,head_dim]
    k_gen_seq = packed_key_states["full_only_seq"]  # [gen_shard_len,H,head_dim]
    v_und_seq = packed_value_states["causal_seq"]  # [text_shard_len,H,head_dim]
    v_gen_seq = packed_value_states["full_only_seq"]  # [gen_shard_len,H,head_dim]

    # The head counts are fixed by the model config, and PackedAttentionMoT is marked static so they
    # stay concrete under torch.compile with dynamic shapes. That matters here because the all-to-all
    # below derives the local head count as ``global // cp_world_size``, which has to stay a number:
    # Inductor's flex-decoding heuristic evaluates ``ratio & (ratio - 1)`` on the head counts and
    # raises a TypeError on a symbolic ratio.
    q_heads = int(q_und_seq.shape[1])
    kv_heads = int(k_und_seq.shape[1])

    assert q_gen_seq.shape[1] == q_heads, (
        f"Understanding query heads ({q_heads}) and generation query heads ({q_gen_seq.shape[1]}) must match"
    )
    assert kv_heads == k_gen_seq.shape[1] == v_und_seq.shape[1] == v_gen_seq.shape[1], (
        f"Key/value heads must match across und/gen K/V tensors, got "
        f"k_und={kv_heads}, k_gen={k_gen_seq.shape[1]}, v_und={v_und_seq.shape[1]}, v_gen={v_gen_seq.shape[1]}"
    )

    # Check that number of Q heads is divisible by CP world size. K/V heads may be repeated below for GQA.
    assert q_heads % cp_world_size == 0, (
        f"Query heads ({q_heads}) must be divisible by context parallel world size ({cp_world_size})"
    )
    assert q_heads % kv_heads == 0, f"Query heads ({q_heads}) must be divisible by KV heads ({kv_heads})"

    kv_head_repeats = max(cp_world_size // kv_heads, 1)
    repeated_kv_heads = kv_heads * kv_head_repeats
    assert repeated_kv_heads % cp_world_size == 0, (
        f"Repeated KV heads ({repeated_kv_heads}) must be divisible by context parallel world size "
        f"({cp_world_size}); got KV heads={kv_heads}, repeats={kv_head_repeats}"
    )
    q_heads_per_rank = q_heads // cp_world_size
    kv_heads_per_rank = repeated_kv_heads // cp_world_size
    assert q_heads_per_rank % kv_heads_per_rank == 0, (
        f"Local query heads ({q_heads_per_rank}) must be divisible by local KV heads ({kv_heads_per_rank})"
    )


    # when doing AR-inference with a KV-cache.

    if kv_head_repeats > 1:
        if not cached_text:
            k_und_seq = _repeat_kv_heads_for_cp(
                k_und_seq, kv_head_repeats
            )  # [text_shard_len,repeated_kv_heads,head_dim]
            v_und_seq = _repeat_kv_heads_for_cp(
                v_und_seq, kv_head_repeats
            )  # [text_shard_len,repeated_kv_heads,head_dim]
        k_gen_seq = _repeat_kv_heads_for_cp(k_gen_seq, kv_head_repeats)  # [gen_shard_len,repeated_kv_heads,head_dim]
        v_gen_seq = _repeat_kv_heads_for_cp(v_gen_seq, kv_head_repeats)  # [gen_shard_len,repeated_kv_heads,head_dim]

    # all2all: gather sequence, scatter heads → head-sharded
    q_und_seq = (
        exchanged_text[0]
        if exchanged_text is not None
        else gather_seq_scatter_heads(q_und_seq, seq_dim=0, head_dim=1, cp_mesh=cp_mesh)
    )  # [text_len,H_local,head_dim]
    q_gen_seq = gather_seq_scatter_heads(
        q_gen_seq, seq_dim=0, head_dim=1, cp_mesh=cp_mesh
    )  # [gen_len,H_local,head_dim]
    k_und_seq = (
        exchanged_text[1]
        if exchanged_text is not None
        else gather_seq_scatter_heads(k_und_seq, seq_dim=0, head_dim=1, cp_mesh=cp_mesh)
    )  # [text_len,H_kv_local,head_dim]
    k_gen_seq = gather_seq_scatter_heads(
        k_gen_seq, seq_dim=0, head_dim=1, cp_mesh=cp_mesh
    )  # [gen_len,H_kv_local,head_dim]
    v_und_seq = (
        exchanged_text[2]
        if exchanged_text is not None
        else gather_seq_scatter_heads(v_und_seq, seq_dim=0, head_dim=1, cp_mesh=cp_mesh)
    )  # [text_len,H_kv_local,head_dim]
    v_gen_seq = gather_seq_scatter_heads(
        v_gen_seq, seq_dim=0, head_dim=1, cp_mesh=cp_mesh
    )  # [gen_len,H_kv_local,head_dim]
    if text_cache is not None and not cached_text:
        text_cache.exchanged = (q_und_seq, k_und_seq, v_und_seq)

    # Build head-sharded kv_to_store when memory is active.
    kv_to_store: KVToStore | None = None
    if memory_value is not None:
        und_len = packed_key_states["_num_causal_tokens"]
        gen_len = packed_key_states["_num_full_tokens"]
        # Metadata gives the real-token counts; the gathered streams also contain padding.
        kv_to_store = (
            k_gen_seq.narrow(0, 0, gen_len).unsqueeze(0),  # [1,N_gen,H_kv_local,head_dim]
            v_gen_seq.narrow(0, 0, gen_len).unsqueeze(0),  # [1,N_gen,H_kv_local,head_dim]
            k_und_seq.narrow(0, 0, und_len).unsqueeze(0),  # [1,N_und,H_kv_local,head_dim]
            v_und_seq.narrow(0, 0, und_len).unsqueeze(0),  # [1,N_und,H_kv_local,head_dim]
        )

    q_und_seq_len = q_und_seq.shape[0]
    q_gen_seq_len = q_gen_seq.shape[0]
    meta = dict(packed_query_states)
    packed_query_states_ = pack_ops.from_mode_splits(q_und_seq, q_gen_seq, meta, is_sharded=False)
    packed_key_states_ = pack_ops.from_mode_splits(k_und_seq, k_gen_seq, meta, is_sharded=False)
    packed_value_states_ = pack_ops.from_mode_splits(v_und_seq, v_gen_seq, meta, is_sharded=False)

    # If a normed K pack is provided (und K-norm for gen→und cross-attn), apply the same
    # all-to-all to the und portion.  The gen portion is identical to k_gen_seq (already
    # gathered above), so no second all-to-all is needed for it.
    packed_key_states_normalized_: _SequencePackT | None = None
    if packed_key_states_normalized is not None:
        k_und_normalized_seq = packed_key_states_normalized["causal_seq"]  # [text_shard_len,H_kv,head_dim]
        if kv_head_repeats > 1 and not cached_text:
            k_und_normalized_seq = _repeat_kv_heads_for_cp(k_und_normalized_seq, kv_head_repeats)
        if cached_text:
            assert text_cache is not None and text_cache.exchanged_normalized_k is not None
            k_und_normalized_seq = text_cache.exchanged_normalized_k  # [text_len,H_kv_local,head_dim]
        else:
            k_und_normalized_seq = gather_seq_scatter_heads(
                k_und_normalized_seq, seq_dim=0, head_dim=1, cp_mesh=cp_mesh
            )  # [text_len,H_kv_local,head_dim]
            if text_cache is not None:
                text_cache.exchanged_normalized_k = k_und_normalized_seq
        packed_key_states_normalized_ = pack_ops.from_mode_splits(
            k_und_normalized_seq, k_gen_seq, meta, is_sharded=False
        )

    # dispatch_attention returns (output, kv_to_store | None)
    attn_output_pack_hp, _inner_kv_to_store = attention_function(
        packed_query_states_,
        packed_key_states_,
        packed_value_states_,
        attention_mask,
        natten_metadata=natten_metadata,
        memory_value=memory_value,
        packed_key_states_normalized=packed_key_states_normalized_,
    )

    attn_output_und_hp = pack_ops.get_und_seq(attn_output_pack_hp)  # [text_len,H_local,head_dim]
    attn_output_gen_hp = pack_ops.get_gen_seq(attn_output_pack_hp)  # [gen_len,H_local,head_dim]

    attn_output_und_hp = attn_output_und_hp[:q_und_seq_len].contiguous()  # [text_len,H_local,head_dim]
    attn_output_gen_hp = attn_output_gen_hp[:q_gen_seq_len].contiguous()  # [gen_len,H_local,head_dim]

    # all2all: gather heads, scatter seq → seq-sharded
    if cached_text:
        assert text_cache is not None and text_cache.scattered_output is not None
        attn_output_und_sp = text_cache.scattered_output  # [text_shard_len,H,head_dim]
    else:
        attn_output_und_sp = gather_heads_scatter_seq(
            attn_output_und_hp,
            seq_dim=0,
            head_dim=1,
            cp_mesh=cp_mesh,
        )  # [text_shard_len,H,head_dim]
        if text_cache is not None:
            text_cache.scattered_output = attn_output_und_sp
    attn_output_gen_sp = gather_heads_scatter_seq(
        attn_output_gen_hp,
        seq_dim=0,
        head_dim=1,
        cp_mesh=cp_mesh,
    )  # [gen_shard_len,H,head_dim]

    final_output_pack_sp = pack_ops.from_mode_splits(
        attn_output_und_sp, attn_output_gen_sp, packed_query_states, is_sharded=True
    )

    return final_output_pack_sp, kv_to_store


class ContextParallelDispatch(nn.Module, Generic[_SequencePackT, _SplitInfoT]):
    """CP-aware wrapper for the installed attention dispatch function.

    Installed on ``PackedAttentionMoT.dispatch_attention_fn`` when context
    parallelism is enabled, replacing whatever dispatch function was there
    previously.  The call signature of :meth:`forward` matches
    ``dispatch_attention`` so the two are interchangeable.

    All paths delegate to :func:`context_parallel_attention`, which wraps
    the inner ``wrapped_dispatch`` with Ulysses-style all-to-all
    communication.  This includes the AR frame 1+ gen-only path — the inner
    dispatch routes to ``attention_AR_gen_only`` which operates on the
    local-head tensors produced by the all-to-all.

    All cache writes flow through the ``MemoryState`` interface; neither this
    class nor the CP attention functions write to the cache directly.
    """

    pack_ops: SequencePackOpsPort[_SequencePackT]

    def __init__(
        self,
        cp_mesh: DeviceMesh,
        wrapped_dispatch: Callable,
        *,
        pack_ops: SequencePackOpsPort[_SequencePackT],
    ) -> None:
        super().__init__()
        self.cp_mesh = cp_mesh
        self.wrapped_dispatch = wrapped_dispatch
        self.pack_ops = pack_ops

    def forward(
        self,
        packed_query_states: _SequencePackT,
        packed_key_states: _SequencePackT,
        packed_value_states: _SequencePackT,
        attention_mask: _SplitInfoT,
        natten_metadata: dict | None = None,
        memory_value: MemoryValuePort | None = None,
        packed_key_states_normalized: _SequencePackT | None = None,
    ) -> tuple[_SequencePackT, KVToStore | None]:
        if memory_value is not None and not memory_value.supports_context_parallel_attention:
            raise ValueError("Context-parallel doesn't work when training with a KV-cache.")

        return context_parallel_attention(
            self.cp_mesh,
            packed_query_states,
            packed_key_states,
            packed_value_states,
            attention_mask,
            attention_function=self.wrapped_dispatch,
            natten_metadata=natten_metadata,
            memory_value=memory_value,
            packed_key_states_normalized=packed_key_states_normalized,
            pack_ops=self.pack_ops,
        )


class ARReplicatedIODispatch(nn.Module, Generic[_SequencePackT, _SplitInfoT]):
    """AR CP dispatch for replicated attention I/O with local-head attention.

    ``Replicated I/O`` means the caller-side tensors at the attention boundary
    are replicated across CP ranks. It does not mean attention compute is
    replicated. For AR frame 1+, this wrapper slices the replicated current
    Q/K/V to this rank's local Q/KV heads and runs attention against the local
    KV-head cache.

    Shape flow for AR frame 1+:
        before slicing:
            q: [S,H,D], k/v: [S,H_kv,D], cached k/v: [B,S_hist,H_kv/CP,D]
        after local head slicing:
            q: [S,H/CP,D], k/v: [S,H_kv/CP,D], cached k/v: [B,S_hist,H_kv/CP,D]
        after local attention:
            out_local: [S,H/CP*D]
        after sharded o_proj in PackedAttentionMoT:
            out: [S,hidden_size]

    Current-frame hidden states stay replicated. For AR frame 1+, this wrapper
    delegates to the existing memory-aware AR attention for local heads, then
    returns the local current-frame attention output so ``PackedAttentionMoT``
    can apply the corresponding ``o_proj`` column slice. Frame 0 and non-AR
    paths delegate unchanged; frame 0 seeds the local KV-head cache through
    ``ARMemoryState.write_for_layer``.
    """

    pack_ops: SequencePackOpsPort[_SequencePackT]

    cp_mesh: DeviceMesh
    wrapped_dispatch: Callable

    def __init__(
        self,
        cp_mesh: DeviceMesh,
        wrapped_dispatch: Callable,
        *,
        pack_ops: SequencePackOpsPort[_SequencePackT],
    ) -> None:
        super().__init__()
        self.cp_mesh = cp_mesh
        self.wrapped_dispatch = wrapped_dispatch
        self.pack_ops = pack_ops

    def _head_slices(self, q_heads: int, kv_heads: int) -> tuple[slice, slice]:
        cp_group = self.cp_mesh.get_group()
        cp_rank = torch.distributed.get_rank(cp_group)
        cp_size = torch.distributed.get_world_size(cp_group)
        assert kv_heads % cp_size == 0, (
            f"replicated attention_io_layout requires num_kv_heads({kv_heads}) % cp_size({cp_size}) == 0. "
            f"num_kv_heads={kv_heads} is the upper bound for useful local-head attention CP."
        )
        assert q_heads % kv_heads == 0, f"Query heads ({q_heads}) must be divisible by KV heads ({kv_heads})"
        kv_heads_per_rank = kv_heads // cp_size
        q_heads_per_kv_head = q_heads // kv_heads
        q_heads_per_rank = kv_heads_per_rank * q_heads_per_kv_head
        kv_start = cp_rank * kv_heads_per_rank
        kv_end = kv_start + kv_heads_per_rank
        q_start = cp_rank * q_heads_per_rank
        q_end = q_start + q_heads_per_rank
        return slice(q_start, q_end), slice(kv_start, kv_end)

    def _slice_local_heads(
        self,
        packed_query_states: _SequencePackT,
        packed_key_states: _SequencePackT,
        packed_value_states: _SequencePackT,
    ) -> tuple[_SequencePackT, _SequencePackT, _SequencePackT]:
        # Input heads are full and sequence-replicated on every CP rank:
        # q: [S,H,D], k/v: [S,H_kv,D].
        q_und_seq = self.pack_ops.get_und_seq(packed_query_states)  # [S_und,H,D]
        q_gen_seq = self.pack_ops.get_gen_seq(packed_query_states)  # [S_curr,H,D]
        k_und_seq = self.pack_ops.get_und_seq(packed_key_states)  # [S_und,H_kv,D]
        k_gen_seq = self.pack_ops.get_gen_seq(packed_key_states)  # [S_curr,H_kv,D]
        v_und_seq = self.pack_ops.get_und_seq(packed_value_states)  # [S_und,H_kv,D]
        v_gen_seq = self.pack_ops.get_gen_seq(packed_value_states)  # [S_curr,H_kv,D]

        # Slice the contiguous Q-head group that corresponds to this rank's
        # contiguous KV-head group: q -> [S,H/CP,D], k/v -> [S,H_kv/CP,D].
        q_slice, kv_slice = self._head_slices(q_gen_seq.shape[1], k_gen_seq.shape[1])
        q_und_local = q_und_seq[:, q_slice, :].contiguous()  # [S_und,H_local,D]
        q_gen_local = q_gen_seq[:, q_slice, :].contiguous()  # [S_curr,H_local,D]
        k_und_local = k_und_seq[:, kv_slice, :].contiguous()  # [S_und,H_kv_local,D]
        k_gen_local = k_gen_seq[:, kv_slice, :].contiguous()  # [S_curr,H_kv_local,D]
        v_und_local = v_und_seq[:, kv_slice, :].contiguous()  # [S_und,H_kv_local,D]
        v_gen_local = v_gen_seq[:, kv_slice, :].contiguous()  # [S_curr,H_kv_local,D]

        local_query_pack = self.pack_ops.from_und_gen_splits(  # [S_und+S_curr,H_local,D]
            q_und_local, q_gen_local, packed_query_states
        )
        local_key_pack = self.pack_ops.from_und_gen_splits(  # [S_und+S_curr,H_kv_local,D]
            k_und_local, k_gen_local, packed_key_states
        )
        local_value_pack = self.pack_ops.from_und_gen_splits(  # [S_und+S_curr,H_kv_local,D]
            v_und_local, v_gen_local, packed_value_states
        )
        return local_query_pack, local_key_pack, local_value_pack

    def forward(
        self,
        packed_query_states: _SequencePackT,
        packed_key_states: _SequencePackT,
        packed_value_states: _SequencePackT,
        attention_mask: _SplitInfoT,
        natten_metadata: dict | None = None,
        memory_value: MemoryValuePort | None = None,
        packed_key_states_normalized: _SequencePackT | None = None,
    ) -> tuple[_SequencePackT, KVToStore | None]:
        # Check the stable post-saturation flag first so the statically compiled
        # path does not guard on the changing Python ``frame_idx`` value and
        # recompile once per AR refresh/denoise call.
        is_ar_gen_only = memory_value is not None and (
            getattr(memory_value, "post_saturation_static_compile", False) or getattr(memory_value, "frame_idx", 0) > 0
        )
        if not is_ar_gen_only:
            return self.wrapped_dispatch(
                packed_query_states,
                packed_key_states,
                packed_value_states,
                attention_mask,
                natten_metadata=natten_metadata,
                memory_value=memory_value,
                packed_key_states_normalized=packed_key_states_normalized,
            )
        if getattr(memory_value, "for_cuda_graphs", False):
            raise ValueError("replicated attention_io_layout does not support ARMemoryState(for_cuda_graphs=True)")

        local_query_pack, local_key_pack, local_value_pack = self._slice_local_heads(
            packed_query_states,
            packed_key_states,
            packed_value_states,
        )
        local_key_pack_normalized: _SequencePackT | None = None
        if packed_key_states_normalized is not None:
            _, local_key_pack_normalized, _ = self._slice_local_heads(
                packed_query_states,
                packed_key_states_normalized,
                packed_value_states,
            )
        local_output_pack, kv_to_store = self.wrapped_dispatch(  # local_output_pack: [S_curr,H_local*D]
            local_query_pack,
            local_key_pack,
            local_value_pack,
            attention_mask,
            natten_metadata=natten_metadata,
            memory_value=memory_value,
            packed_key_states_normalized=local_key_pack_normalized,
        )
        return local_output_pack, kv_to_store


def apply_replicated_attention_io_cp(
    model: nn.Module,
    parallel_dims: ParallelDims,
    *,
    dispatch_factory: Callable,
) -> nn.Module:
    """Install replicated-attention-I/O context parallelism on every attention layer."""
    cp_mesh = parallel_dims.cp_mesh
    assert cp_mesh is not None, "replicated attention I/O requires a CP mesh"
    cp_size = parallel_dims.cp_size
    first_block = next(iter(model.model.layers.children()))
    first_attn = first_block.self_attn
    # The joint attention runs with the gen tower's KV head count (und K/V are repeated to it).
    num_kv_heads = int(first_attn.gen_num_key_value_heads)
    num_attention_heads = int(first_attn.num_attention_heads)
    assert num_kv_heads % cp_size == 0, (
        f"replicated attention_io_layout requires num_kv_heads({num_kv_heads}) % cp_size({cp_size}) == 0. "
        f"num_kv_heads={num_kv_heads} is the upper bound for useful local-head attention CP."
    )
    log.info(
        "[replicated attention I/O CP] enabled "
        f"cp_size={cp_size}, num_kv_heads={num_kv_heads}, num_attention_heads={num_attention_heads}, "
        f"kv_heads_per_rank={num_kv_heads // cp_size}, max_useful_cp_size={num_kv_heads}",
        rank0_only=True,
    )
    for _, block in model.model.layers.named_children():
        attn = block.self_attn
        attn.replicated_attention_io_local_head_o_proj = True
        attn.replicated_attention_io_cp_mesh = cp_mesh
        attn.dispatch_attention_fn = dispatch_factory(
            cp_mesh,
            wrapped_dispatch=attn.dispatch_attention_fn,
        )
    return model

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

import os
from functools import partial
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.checkpoint import checkpoint

from cosmos_framework.model.mot import sequence_pack
from cosmos_framework.model.mot.attention.mot_attention import SplitInfo
from cosmos_framework.model.mot.causal.memory_modules import ARTextLayerCache, MemoryValue
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    from_mode_splits,
    get_gen_seq,
    get_und_seq,
)
from cosmos_framework.parallelism.strategies import context_parallel as cp_utils
from cosmos_framework.parallelism.strategies.context_parallel import (
    ReplicatedAttentionIOProjection,
    _apply_head_sharded_o_proj,
    _repeat_kv_heads_for_cp,
    num_local_real_tokens,
)
from cosmos_framework.parallelism.strategies.context_parallel import (
    context_parallel_attention as _context_parallel_attention,
)
from cosmos_framework.runtime.manifests.mot import build_packed_sequence

# RF-020's declared binding of the M-7 CP plumbing for original tests (as context_parallel_integration_test.py):
# the shared functions take the model-owned pack operations as a required keyword-only argument.
_PACK_OPS = SimpleNamespace(
    from_mode_splits=sequence_pack.from_mode_splits,
    from_und_gen_splits=sequence_pack.from_und_gen_splits,
    get_und_seq=sequence_pack.get_und_seq,
    get_gen_seq=sequence_pack.get_gen_seq,
    get_all_seq_unpadded=sequence_pack.get_all_seq_unpadded,
    get_causal_seq=sequence_pack.get_causal_seq,
    get_full_only_seq=sequence_pack.get_full_only_seq,
    get_und_position_ids=sequence_pack.get_und_position_ids,
    get_gen_position_ids=sequence_pack.get_gen_position_ids,
)
context_parallel_attention = partial(_context_parallel_attention, pack_ops=_PACK_OPS)


class _Mesh:
    def get_group(self) -> str:
        return "cp-group"


class _ModelView:
    hidden_size: int = 6
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    # PackedAttentionMoT sets gen_num_key_value_heads = gen override or num_key_value_heads (main aa671c27431);
    # the q-feature slice reads the gen tower's KV head count.
    gen_num_key_value_heads: int = 2
    head_dim: int = 2
    replicated_attention_io_cp_mesh: Any | None

    def __init__(self, *, bias: bool = True) -> None:
        self.o_proj_moe_gen = torch.nn.Linear(8, 6, bias=bias)
        self.replicated_attention_io_cp_mesh = _Mesh()


@pytest.mark.L0
@pytest.mark.CPU
def test_head_sharded_projection_reduces_before_adding_one_bias(monkeypatch: pytest.MonkeyPatch) -> None:
    projection = torch.nn.Linear(4, 3, bias=True)
    local_input = torch.randn(2, 2)  # [N,H_local*D]
    events: list[str] = []

    def all_reduce(output: torch.Tensor, *, op: object, group: object) -> None:
        assert op is torch.distributed.ReduceOp.SUM
        assert group == "cp-group"
        assert not torch.equal(output, output + projection.bias)
        events.append("all_reduce")

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    output = _apply_head_sharded_o_proj(local_input, projection, slice(0, 2), "cp-group")
    expected = torch.nn.functional.linear(local_input, projection.weight[:, :2], projection.bias)

    assert events == ["all_reduce"]
    torch.testing.assert_close(output, expected)


@pytest.mark.L0
@pytest.mark.CPU
def test_projection_adapter_preserves_model_state_and_reports_shape_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _ModelView()
    parameter_ids = [id(parameter) for parameter in model.o_proj_moe_gen.parameters()]
    adapter = ReplicatedAttentionIOProjection(model)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)

    with pytest.raises(AssertionError, match="gen-only frame 1\\+ attention"):
        adapter(torch.randn(1, 4), torch.randn(2, 4))  # [N_und,H_local*D], [N_gen,H_local*D]
    with pytest.raises(AssertionError, match="Expected local attention features 4, got 3"):
        adapter(torch.empty(0, 4), torch.randn(2, 3))  # [0,H_local*D], [N_gen,bad_features]

    assert adapter._model is model
    assert [id(parameter) for parameter in model.o_proj_moe_gen.parameters()] == parameter_ids


@pytest.mark.L0
@pytest.mark.CPU
def test_projection_adapter_requires_a_cp_mesh() -> None:
    model = _ModelView()
    model.replicated_attention_io_cp_mesh = None
    adapter = ReplicatedAttentionIOProjection(model)

    with pytest.raises(AssertionError, match="replicated attention I/O requires a CP mesh"):
        adapter(torch.empty(0, 4), torch.randn(2, 4))  # [0,H_local*D], [N_gen,H_local*D]


@pytest.mark.parametrize(
    ("query_heads", "kv_heads", "world_size", "message"),
    [
        (4, 2, 3, "cp_size\\(3\\) must divide num_key_value_heads\\(2\\)"),
        (3, 2, 1, "num_attention_heads\\(3\\) must be divisible by num_key_value_heads\\(2\\)"),
    ],
)
@pytest.mark.L0
@pytest.mark.CPU
def test_projection_adapter_preserves_head_divisibility_errors(
    monkeypatch: pytest.MonkeyPatch,
    query_heads: int,
    kv_heads: int,
    world_size: int,
    message: str,
) -> None:
    model = _ModelView()
    model.num_attention_heads = query_heads
    model.num_key_value_heads = kv_heads
    model.gen_num_key_value_heads = kv_heads
    adapter = ReplicatedAttentionIOProjection(model)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: world_size)

    with pytest.raises(AssertionError, match=message):
        adapter._replicated_attention_io_q_feature_slice()


@pytest.mark.parametrize(
    ("num_real_tokens", "rank", "shard_len", "expected"),
    [
        (0, 0, 4, 0),
        (7, 0, 4, 4),
        (7, 1, 4, 3),
        (7, 2, 4, 0),
    ],
)
@pytest.mark.L0
@pytest.mark.CPU
def test_num_local_real_tokens_clamps_each_contiguous_rank_shard(
    num_real_tokens: int,
    rank: int,
    shard_len: int,
    expected: int,
) -> None:
    assert num_local_real_tokens(num_real_tokens, rank, shard_len) == expected


@pytest.mark.L0
@pytest.mark.CPU
def test_repeat_kv_heads_preserves_identity_when_no_repeat_is_needed() -> None:
    source = torch.randn(3, 2, 4)  # [N,H_kv,D]

    assert _repeat_kv_heads_for_cp(source, 1) is source


@pytest.mark.L0
@pytest.mark.CPU
def test_repeat_kv_heads_repeats_gqa_heads_and_accumulates_backward() -> None:
    source = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ],
        requires_grad=True,
    )  # [N,H_kv,D]

    repeated = _repeat_kv_heads_for_cp(source, 2)  # [N,H,D]

    expected = torch.tensor(
        [
            [[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]],
            [[5.0, 6.0], [5.0, 6.0], [7.0, 8.0], [7.0, 8.0]],
        ]
    )  # [N,H,D]
    torch.testing.assert_close(repeated, expected, rtol=0, atol=0)
    repeated.sum().backward()
    torch.testing.assert_close(source.grad, torch.full_like(source, 2.0), rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.parametrize("gen_tokens,kv_heads", [(17, 16), (17, 2), (64, 2)])
@pytest.mark.parametrize("full_ac", [False, True])
def test_cp_memory_compiled_cache_gradients(
    monkeypatch: pytest.MonkeyPatch, gen_tokens: int, kv_heads: int, full_ac: bool
) -> None:
    """Compile real CP cache extraction with dynamic shapes; outputs and gradients match eager."""
    if not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("Requires four distributed CUDA ranks.")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    mesh = init_device_mesh("cuda", (4,))
    monkeypatch.setattr(torch.fx.experimental._config, "use_duck_shape", False)
    torch.compiler.reset()
    torch.manual_seed(47 + dist.get_rank())
    und_tokens = 11
    tokens = torch.randn(und_tokens + gen_tokens, 16, 8, device="cuda")  # [U+G,16,8]
    metadata, mask, _ = build_packed_sequence(
        "two_way",
        packed_sequence=tokens,
        attn_modes=["causal", "full"],
        split_lens=[und_tokens, gen_tokens],
        sample_lens=[und_tokens + gen_tokens],
        packed_und_token_indexes=cast(torch.LongTensor, torch.arange(und_tokens, device="cuda")),  # [U]
        packed_gen_token_indexes=cast(
            torch.LongTensor, torch.arange(und_tokens, und_tokens + gen_tokens, device="cuda")
        ),  # [G]
        num_heads=16,
        head_dim=8,
        num_layers=1,
        cp_world_size=4,
        full_seq_alignment=4,
        causal_seq_alignment=4,
    )
    assert isinstance(mask, SplitInfo)
    memory = MemoryValue()

    def attention(
        q: SequencePack, k: SequencePack, v: SequencePack, attention_mask: SplitInfo, **kwargs: Any
    ) -> tuple[SequencePack, None]:
        # Isolate the CP exchange and cache boundary from the attention kernel itself.
        und = q["causal_seq"] + k["causal_seq"] + v["causal_seq"]  # [U_padded,4,8]
        gen = q["full_only_seq"] + k["full_only_seq"] + v["full_only_seq"]  # [G_padded,4,8]
        return from_mode_splits(und, gen, q), None

    def forward(und: torch.Tensor, gen: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Inputs: [U_padded/4,16,8], [G_padded/4,16,8]. Outputs include both streams and real-token caches.
        q = from_mode_splits(und, gen, metadata, is_sharded=True)
        k = from_mode_splits(
            (und * 2)[:, :kv_heads], (gen * 2)[:, :kv_heads], metadata, is_sharded=True
        )  # [U_padded/4,H_KV,8], [G_padded/4,H_KV,8]
        v = from_mode_splits(
            (und * 3)[:, :kv_heads], (gen * 3)[:, :kv_heads], metadata, is_sharded=True
        )  # [U_padded/4,H_KV,8], [G_padded/4,H_KV,8]
        result, stored = context_parallel_attention(
            mesh, q, k, v, mask, attention_function=attention, memory_value=memory
        )
        assert stored is not None
        return (result["causal_seq"], result["full_only_seq"], *stored)  # CP streams and [1,S,H_KV_local,8] caches

    def wrapped(und: torch.Tensor, gen: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Inputs and outputs have the same shapes as forward.
        return checkpoint(forward, und, gen, use_reentrant=False) if full_ac else forward(und, gen)

    inputs = [
        torch.randn(metadata[key].shape[0] // 4, 16, 8, device="cuda", requires_grad=True)
        for key in ("causal_seq", "full_only_seq")
    ]  # [U_padded/4,16,8], [G_padded/4,16,8]
    reference = [value.detach().clone().requires_grad_() for value in inputs]  # same input shapes
    expected = forward(*reference)  # CP streams and four cache tensors
    torch.stack([value.square().mean() for value in expected]).sum().backward()  # scalar loss
    actual = torch.compile(wrapped, fullgraph=True, dynamic=True)(*inputs)  # CP streams and four cache tensors
    torch.stack([value.square().mean() for value in actual]).sum().backward()  # scalar loss
    for actual_value, expected_value in zip(actual, expected):  # matching output shapes
        torch.testing.assert_close(actual_value, expected_value, rtol=1e-5, atol=1e-5)
    for actual_value, expected_value in zip(inputs, reference):  # matching input shapes
        torch.testing.assert_close(actual_value.grad, expected_value.grad, rtol=1e-5, atol=1e-5)
    dist.barrier()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("cp_size", [4, 16])
def test_ar_text_cache_skips_text_collectives_and_preserves_cp_kv(
    monkeypatch: pytest.MonkeyPatch,
    cp_size: int,
) -> None:
    """Later steps exchange media only, including CP greater than KV-head count."""
    calls: list[str] = []
    monkeypatch.setattr(dist, "get_world_size", lambda group: cp_size)

    def gather(tensor: torch.Tensor, **kwargs: Any) -> torch.Tensor:  # [S_local,H,D] -> [S,H_local,D]
        calls.append("gather")
        return tensor.repeat(cp_size, 1, 1)[:, : tensor.shape[1] // cp_size].contiguous()  # [S,H_local,D]

    def scatter(tensor: torch.Tensor, **kwargs: Any) -> torch.Tensor:  # [S,H_local*D] -> [S_local,H*D]
        calls.append("scatter")
        return tensor[: tensor.shape[0] // cp_size].repeat(1, cp_size)  # [S_local,H*D]

    monkeypatch.setattr(cp_utils, "gather_seq_scatter_heads", gather)
    monkeypatch.setattr(cp_utils, "gather_heads_scatter_seq", scatter)
    meta: SequencePack = {
        "is_sharded": True,
        "_num_causal_tokens": 2 * cp_size,
        "_num_full_tokens": 3 * cp_size,
        "sample_offsets": torch.tensor([0, 5 * cp_size], dtype=torch.int32),  # [B+1]
        "max_sample_len": 5 * cp_size,
        "max_causal_len": 2 * cp_size,
        "max_full_len": 3 * cp_size,
        "_causal_indices": torch.arange(2 * cp_size),  # [S_text]
        "_full_indices": torch.arange(2 * cp_size, 5 * cp_size),  # [S_gen]
        "_causal_seq_offsets": torch.tensor([0, 2 * cp_size], dtype=torch.int32),  # [B+1]
        "_full_only_seq_offsets": torch.tensor([0, 3 * cp_size], dtype=torch.int32),  # [B+1]
    }
    text = torch.randn(2, 32, 4)  # [S_text_local,H,D]
    media = torch.randn(3, 32, 4)  # [S_gen_local,H,D]
    q = from_mode_splits(text, media, meta, is_sharded=True)
    k = from_mode_splits(text[:, :8], media[:, :8], meta, is_sharded=True)  # streams [S_local,H_kv,D]
    v = from_mode_splits(text[:, :8] * 2, media[:, :8] * 2, meta, is_sharded=True)  # [S_local,H_kv,D]
    normalized = from_mode_splits(text[:, :8] * 3, media[:, :8], meta, is_sharded=True)  # [S_local,H_kv,D]

    def attention(
        q: SequencePack, k: SequencePack, v: SequencePack, mask: object, **kwargs: Any
    ) -> tuple[SequencePack, None]:
        normalized_k = kwargs["packed_key_states_normalized"]
        und = get_und_seq(q) + get_und_seq(k).repeat_interleave(4 if cp_size == 4 else 2, dim=1)  # [S_text,H_local,D]
        gen = get_gen_seq(q) + get_gen_seq(normalized_k).repeat_interleave(
            4 if cp_size == 4 else 2, dim=1
        )  # [S_gen,H_local,D]
        return from_mode_splits(und.flatten(-2), gen.flatten(-2), q), None

    memory = MemoryValue(text_cache=ARTextLayerCache())
    mesh = SimpleNamespace(get_group=lambda: None)
    with torch.no_grad():
        context_parallel_attention(
            mesh, q, k, v, object(), attention, memory_value=memory, packed_key_states_normalized=normalized
        )
        assert len(calls) == 9
        calls.clear()
        cached, cached_kv = context_parallel_attention(
            mesh, q, k, v, object(), attention, memory_value=memory, packed_key_states_normalized=normalized
        )
        assert calls == ["gather", "gather", "gather", "scatter"]
        reference, reference_kv = context_parallel_attention(
            mesh, q, k, v, object(), attention, memory_value=MemoryValue(), packed_key_states_normalized=normalized
        )
        torch.testing.assert_close(get_gen_seq(cached), get_gen_seq(reference), rtol=0, atol=0)
        torch.testing.assert_close(get_und_seq(cached), get_und_seq(reference), rtol=0, atol=0)
        assert cached_kv is not None and reference_kv is not None
        for a, b in zip(cached_kv, reference_kv, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

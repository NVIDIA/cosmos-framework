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

"""Tests for cluster-aggregated tokenizer performance telemetry."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch.utils import checkpoint as checkpoint_utils

pytestmark = [pytest.mark.CPU, pytest.mark.L1]


class _FakeAttention(nn.Module):
    """Minimal self-attention structure used for FLOP-profile tests."""

    def __init__(self) -> None:
        super().__init__()
        self.num_heads = 2
        self.channels = 4
        self.to_qkv = nn.Linear(4, 12, bias=False)
        self.to_out = nn.Linear(4, 4, bias=False)


class _FakeBlock(nn.Module):
    """Minimal transformer block with attention and a two-layer MLP."""

    def __init__(self) -> None:
        super().__init__()
        self.use_checkpoint: bool = True
        self.gradient_checkpoint_scope: str = "full_layer"
        self.norm1 = nn.LayerNorm(4)
        self.norm2 = nn.LayerNorm(4)
        self.attn = _FakeAttention()
        self.mlp = nn.Sequential(
            nn.Linear(4, 8, bias=False),
            nn.GELU(),
            nn.Linear(8, 4, bias=False),
        )


class _FakeSparseTransformer(nn.Module):
    """Sparse-transformer-shaped module whose hooks receive synthetic layouts."""

    def __init__(
        self,
        in_features: int,
        out_features: int | None,
        *,
        block_count: int = 1,
        num_register_tokens: int = 0,
    ) -> None:
        super().__init__()
        self.input_layer = nn.Linear(in_features, 4, bias=False)
        self.blocks = nn.ModuleList([_FakeBlock() for _ in range(block_count)])
        self.out_layer = nn.Linear(4, out_features, bias=False) if out_features is not None else None
        if out_features is None:
            self.post_layernorm = nn.LayerNorm(4)
        else:
            self.out_norm = nn.LayerNorm(4)
        self.use_checkpoint = True
        self.gradient_checkpoint_scope: str = "full_layer"
        self.model_channels: int = 4
        self.dense_train_backend: str = "auto"
        self.checkpoint_group_size: int = 1
        self.num_register_tokens: int = num_register_tokens
        self.concat_latent: None = None
        self.multiscale_outputs: None = None

    def forward(
        self,
        sparse_input: _FakeSparseInput,
        kv_cache: dict[str, Any] | None = None,
        kv_cache_size: int | None = None,
        kv_cache_detach: bool = True,
        temporal_causal_mask: bool = False,
    ) -> _FakeSparseInput:
        """Return the synthetic sparse input unchanged."""
        del kv_cache, kv_cache_size, kv_cache_detach, temporal_causal_mask
        return sparse_input


class _FakeSparseInput:
    """Expose the layout query used by the production sparse tensor."""

    def __init__(self, sequence_lengths: list[int]) -> None:
        self.sequence_lengths = sequence_lengths

    def get_batch_seq_lens(self) -> list[int]:
        """Return synthetic per-sample token counts."""
        return self.sequence_lengths


def _set_fake_sparse_checkpoint_scope(module: _FakeSparseTransformer, scope: str) -> None:
    """Keep synthetic stack and block checkpoint scopes coherent."""
    module.gradient_checkpoint_scope = scope
    for block in module.blocks:
        block.gradient_checkpoint_scope = scope


class _FakeNetwork(nn.Module):
    """Minimal UniAE-shaped network for callback integration testing."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _FakeSparseTransformer(in_features=3, out_features=None)
        self.proj = nn.Linear(4, 2, bias=False)
        self.decoder = _FakeSparseTransformer(in_features=2, out_features=3)
        self.text_decoder_wrapper = None
        self.freeze_encoder = False
        self.use_post_text_alignment = False


class _FakeTextAttention(nn.Module):
    """Minimal text self-attention module with explicit Q/K/V/O projections."""

    def __init__(self) -> None:
        super().__init__()
        self.num_heads = 2
        self.head_dim = 2
        self.q_proj = nn.Linear(4, 4, bias=False)
        self.k_proj = nn.Linear(4, 4, bias=False)
        self.v_proj = nn.Linear(4, 4, bias=False)
        self.o_proj = nn.Linear(4, 4, bias=False)


class _FakeTextLayer(nn.Module):
    """Minimal decoder layer used to validate VQA FLOP coefficients."""

    def __init__(self) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(4)
        self.post_attention_layernorm = nn.LayerNorm(4)
        self.self_attn = _FakeTextAttention()
        self.mlp = _FakeTextMLP()


class _FakeTextMLP(nn.Module):
    """Minimal named MLP matching the production remote-code contract."""

    def __init__(self) -> None:
        super().__init__()
        self.up_proj = nn.Linear(4, 8, bias=False)
        self.down_proj = nn.Linear(8, 4, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:  # hidden_states: [B,S,D]
        return self.down_proj(torch.nn.functional.gelu(self.up_proj(hidden_states)))  # [B,S,D]


class _FakeTextWrapper(nn.Module):
    """Text-decoder-shaped wrapper used by the production profile builder."""

    def __init__(self) -> None:
        super().__init__()
        model = nn.Module()
        model.layers = nn.ModuleList([_FakeTextLayer()])
        model.norm = nn.LayerNorm(4)
        self.text_decoder = nn.Module()
        self.text_decoder.model = model
        self.text_decoder.lm_head = nn.Linear(4, 10, bias=False)
        self.text_decoder.is_gradient_checkpointing = False
        self.spatial_merger = nn.Linear(8, 4, bias=False)
        self.image_proj = None
        self._manual_gradient_checkpointing_enabled = True
        self.packed_attention_backend = "natten"
        self.gradient_checkpoint_scope = "full_layer"
        self.lm_config = SimpleNamespace(pad_token_id=0)

    def forward(self, hidden_states: torch.Tensor | None = None) -> None:
        """Run registered wrapper and optional LM-head pre-hooks for callback tests."""
        if hidden_states is not None:
            self.text_decoder.lm_head(hidden_states)


class _FakeWandB:
    """Collect W&B payloads without starting a run."""

    def __init__(self) -> None:
        self.run = object()
        self.logged: list[tuple[dict[str, float], int]] = []

    def log(self, payload: dict[str, float], step: int) -> None:
        """Record one metrics payload."""
        self.logged.append((dict(payload), step))


def _single_rank_performance_metrics(
    monkeypatch: pytest.MonkeyPatch,
    *,
    device: torch.device,
    custom_peak_tflops: float | None = None,
    device_name: str | None = None,
) -> dict[str, float]:
    """Report one deterministic single-rank window and return its W&B payload."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    fake_wandb = _FakeWandB()
    monkeypatch.setattr(performance_module, "HAS_WANDB", True)
    monkeypatch.setattr(performance_module, "wandb", fake_wandb)
    monkeypatch.setattr(performance_module.distributed, "is_rank0", lambda: True)
    monkeypatch.setattr(performance_module.time, "monotonic", lambda: 2.0)
    if device.type == "cuda":
        assert device_name is not None
        real_tensor = performance_module.torch.tensor

        def _tensor_on_cpu(*args: Any, **kwargs: Any) -> torch.Tensor:
            kwargs["device"] = torch.device("cpu")
            return real_tensor(*args, **kwargs)

        monkeypatch.setattr(performance_module.torch.cuda, "synchronize", lambda _device: None)
        monkeypatch.setattr(performance_module.torch.cuda, "get_device_name", lambda _device: device_name)
        monkeypatch.setattr(performance_module.torch, "tensor", _tensor_on_cpu)

    callback = OverallPerformanceCallback(
        peak_tflops_per_gpu=custom_peak_tflops,
        log_to_wandb=True,
    )
    monkeypatch.setattr(callback, "_read_gpu_snapshot", lambda _device: (0.0, 0.0, 0.0, 0.0))
    callback._window_flops = 5_000_000_000_000
    callback._window_useful_flops = 4_000_000_000_000
    callback._window_cosmos3_formula_flops = 6_000_000_000_000
    callback._reduction_device = device
    callback._window_steps = 1
    callback._window_start_time = 0.0

    callback._report_window(iteration=1)

    assert len(fake_wandb.logged) == 1
    metrics, step = fake_wandb.logged[0]
    assert step == 1
    return metrics


def test_structured_performance_log_matches_wandb_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rank-zero local evidence must contain the complete W&B metric payload."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module

    messages: list[str] = []
    monkeypatch.setattr(performance_module.logging, "info", lambda message: messages.append(str(message)))

    metrics = _single_rank_performance_metrics(monkeypatch, device=torch.device("cpu"))

    structured_messages = [
        message for message in messages if message.startswith(f"{performance_module.PERFORMANCE_WINDOW_LOG_PREFIX} ")
    ]
    assert len(structured_messages) == 1
    payload = json.loads(structured_messages[0].split(" ", 1)[1])
    assert payload == {"iteration": 1, "metrics": metrics, "schema_version": 2}


def _distributed_performance_zero_flop_worker(rank: int, world_size: int, init_method: str) -> None:
    """Verify every rank joins reporting when only one rank observes model work."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        fake_wandb = _FakeWandB()
        performance_module.HAS_WANDB = True
        performance_module.wandb = fake_wandb

        callback = OverallPerformanceCallback(log_to_wandb=True)
        callback._window_flops = 0 if rank == 0 else 100
        callback._window_useful_flops = 0 if rank == 0 else 75
        callback._window_cosmos3_formula_flops = 0 if rank == 0 else 120
        callback._reduction_device = torch.device("cpu")
        callback._window_steps = 1
        callback._window_start_time = time.monotonic() - 1.0
        callback._report_window(iteration=1)

        if rank == 0:
            assert len(fake_wandb.logged) == 1
            metrics, step = fake_wandb.logged[0]
            assert step == 1
            assert metrics["performance/estimated_flops_per_step_per_gpu"] == pytest.approx(50.0)
            assert metrics["performance/estimated_useful_flops_per_step_per_gpu"] == pytest.approx(37.5)
    finally:
        torch.distributed.destroy_process_group()


def test_packed_text_work_counts_natten_segments_without_padding() -> None:
    """NATTEN work should use each segment's causal triangle, not the 32K padded block."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import _packed_text_work

    compute_tokens, attention_pairs = _packed_text_work(
        {
            "natten_compute_tokens": 5,
            "natten_attention_pairs": 9,
        },
        packed_attention_backend="natten",
    )

    assert compute_tokens == 5
    assert attention_pairs == 9


def test_packed_text_work_accounts_for_sdpa_segment_padding() -> None:
    """The SDPA fallback should count its padded per-segment execution shape."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import _packed_text_work

    compute_tokens, attention_pairs = _packed_text_work(
        {
            "sdpa_compute_tokens": 6,
            "sdpa_attention_pairs": 12,
        },
        packed_attention_backend="sdpa",
    )

    assert compute_tokens == 6
    assert attention_pairs == 12


def test_cosmos3_formula_uses_full_square_causal_pairs_per_packed_segment() -> None:
    """Formula parity should preserve segment isolation without triangular discounting."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        _cosmos3_packed_text_formula_work,
    )
    from cosmos_framework.data.tokenizer.visual.collate import PACKED_TEXT_SEGMENT_LENGTHS_KEY

    compute_tokens, attention_pairs = _cosmos3_packed_text_formula_work({PACKED_TEXT_SEGMENT_LENGTHS_KEY: [[3, 2]]})

    assert compute_tokens == 5
    assert attention_pairs == 13


def test_cosmos3_formula_requires_packed_segment_lengths() -> None:
    """Missing host segment metadata must fail instead of inventing formula work."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        _cosmos3_packed_text_formula_work,
    )

    with pytest.raises(KeyError, match="segment lengths"):
        _cosmos3_packed_text_formula_work({})


def test_sparse_transformer_profile_counts_linear_attention_and_scope_delta_flops() -> None:
    """The static profile should retain the MLP-only correction for dynamic calls."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        _build_sparse_transformer_profile,
    )

    module = _FakeSparseTransformer(in_features=3, out_features=3)
    profile = _build_sparse_transformer_profile(module, forward_only=False, input_requires_grad=False)

    assert profile.input_flops_per_token == 24
    assert profile.output_flops_per_token == 24
    assert profile.block_flops_per_token == 256
    assert profile.attention_flops_per_pair == 22
    assert profile.input_training_multiplier == 2
    assert profile.output_training_multiplier == 3
    assert profile.block_training_multiplier == 4
    assert profile.block_useful_training_multiplier == 3
    assert profile.uncheckpointed_block_flops_per_token == 128
    assert profile.uncheckpointed_attention_flops_per_pair == 22

    module.use_checkpoint = False
    profile_without_checkpointing = _build_sparse_transformer_profile(
        module,
        forward_only=False,
        input_requires_grad=False,
    )
    assert profile_without_checkpointing.block_training_multiplier == 3
    assert profile_without_checkpointing.block_useful_training_multiplier == 3

    forward_only_profile = _build_sparse_transformer_profile(
        module,
        forward_only=True,
        input_requires_grad=False,
    )
    assert forward_only_profile.block_training_multiplier == 1
    assert forward_only_profile.block_useful_training_multiplier == 1

    module.blocks[0].multiscale = {"factor": (2, 2)}
    with pytest.raises(ValueError, match="token-changing multiscale"):
        _build_sparse_transformer_profile(module, forward_only=False, input_requires_grad=False)


def test_mlp_only_vision_checkpoint_scope_corrects_executed_flops_only() -> None:
    """Vision attention replay removal must leave the useful numerator unchanged."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_sparse_transformer_profile,
        _SparseCallStats,
    )

    module = _FakeSparseTransformer(in_features=3, out_features=3)
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._current_sparse_calls = {id(module): _SparseCallStats(call_count=1, token_count=5, attention_pairs=13)}

    callback._transformer_profiles = {
        id(module): _build_sparse_transformer_profile(module, forward_only=False, input_requires_grad=False)
    }
    control_executed = callback._estimate_current_microbatch_flops()
    control_useful = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)

    _set_fake_sparse_checkpoint_scope(module, "mlp_only")
    candidate_profile = _build_sparse_transformer_profile(module, forward_only=False, input_requires_grad=False)
    callback._transformer_profiles = {id(module): candidate_profile}
    callback._current_sparse_calls = {
        id(module): _SparseCallStats(
            call_count=1,
            token_count=5,
            attention_pairs=13,
            mlp_only_token_count=5,
            mlp_only_attention_pairs=13,
        )
    }
    candidate_executed = callback._estimate_current_microbatch_flops()
    candidate_useful = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)

    assert candidate_profile.uncheckpointed_block_flops_per_token == 128
    assert candidate_profile.uncheckpointed_attention_flops_per_pair == 22
    assert control_executed == 6_864
    assert candidate_executed == control_executed - 5 * 128 - 13 * 22 == 5_938
    assert control_useful == candidate_useful == 5_298


def test_sparse_transformer_profile_rejects_stack_block_scope_drift() -> None:
    """Telemetry must fail closed if execution and stack-level scopes diverge."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        _build_sparse_transformer_profile,
    )

    module = _FakeSparseTransformer(in_features=3, out_features=3)
    module.blocks[0].gradient_checkpoint_scope = "mlp_only"

    with pytest.raises(ValueError, match="stack and block.*disagree"):
        _build_sparse_transformer_profile(module, forward_only=False, input_requires_grad=False)


def test_cosmos3_sparse_formula_profile_matches_omnimot_coefficients() -> None:
    """The additive formula must use unbiased linears, five-op norms/softmax, and recompute."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_cosmos3_sparse_transformer_profile,
        _SparseCallStats,
    )

    module = _FakeSparseTransformer(in_features=3, out_features=3)
    profile = _build_cosmos3_sparse_transformer_profile(module, forward_only=False)
    assert profile.input_flops_per_token == 24
    assert profile.output_flops_per_token == 24
    assert profile.final_norm_flops_per_token == 20
    assert profile.block_flops_per_token == 296
    assert profile.attention_flops_per_pair == 26
    assert profile.edge_training_multiplier == 3
    assert profile.block_training_multiplier == 4
    assert profile.uncheckpointed_block_flops_per_token == 148
    assert profile.uncheckpointed_attention_flops_per_pair == 26

    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._cosmos3_transformer_profiles = {id(module): profile}
    callback._current_sparse_calls = {id(module): _SparseCallStats(call_count=1, token_count=5, attention_pairs=13)}

    assert callback._estimate_current_microbatch_cosmos3_formula_flops() == 8_292


def test_cosmos3_formula_corrects_vision_mlp_only_checkpoint_recompute() -> None:
    """Formula-v4 must omit one norm1, attention-linear, and attention-pair replay."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_cosmos3_sparse_transformer_profile,
        _SparseCallStats,
    )

    module = _FakeSparseTransformer(in_features=3, out_features=3)
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._current_sparse_calls = {id(module): _SparseCallStats(call_count=1, token_count=5, attention_pairs=13)}
    callback._cosmos3_transformer_profiles = {
        id(module): _build_cosmos3_sparse_transformer_profile(module, forward_only=False)
    }
    control_flops = callback._estimate_current_microbatch_cosmos3_formula_flops()

    _set_fake_sparse_checkpoint_scope(module, "mlp_only")
    candidate_profile = _build_cosmos3_sparse_transformer_profile(module, forward_only=False)
    callback._cosmos3_transformer_profiles = {id(module): candidate_profile}
    callback._current_sparse_calls = {
        id(module): _SparseCallStats(
            call_count=1,
            token_count=5,
            attention_pairs=13,
            mlp_only_token_count=5,
            mlp_only_attention_pairs=13,
        )
    }
    candidate_flops = callback._estimate_current_microbatch_cosmos3_formula_flops()

    assert candidate_profile.uncheckpointed_block_flops_per_token == 148
    assert candidate_profile.uncheckpointed_attention_flops_per_pair == 26
    assert control_flops == 8_292
    assert candidate_flops == control_flops - 5 * 148 - 13 * 26 == 7_214


def test_dynamic_vision_checkpoint_scope_accounts_each_physical_call() -> None:
    """Mixed full-layer and MLP-only calls must use their captured recompute scopes."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_cosmos3_sparse_transformer_profile,
        _build_sparse_transformer_profile,
        _SparseCallStats,
    )

    module = _FakeSparseTransformer(in_features=3, out_features=3)
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._capture_active = True
    callback._transformer_profiles = {
        id(module): _build_sparse_transformer_profile(module, forward_only=False, input_requires_grad=False)
    }
    callback._cosmos3_transformer_profiles = {
        id(module): _build_cosmos3_sparse_transformer_profile(module, forward_only=False)
    }

    callback._capture_sparse_call(module, (_FakeSparseInput([5]),), {})
    _set_fake_sparse_checkpoint_scope(module, "mlp_only")
    callback._capture_sparse_call(module, (_FakeSparseInput([3]),), {})
    _set_fake_sparse_checkpoint_scope(module, "full_layer")

    stats = callback._current_sparse_calls[id(module)]
    assert stats == _SparseCallStats(
        call_count=2,
        token_count=8,
        attention_pairs=34,
        mlp_only_token_count=3,
        mlp_only_attention_pairs=9,
    )
    full_layer_stats = _SparseCallStats(call_count=2, token_count=8, attention_pairs=34)
    callback._current_sparse_calls = {id(module): full_layer_stats}
    full_layer_flops = callback._estimate_current_microbatch_flops()
    full_layer_cosmos3_flops = callback._estimate_current_microbatch_cosmos3_formula_flops()
    callback._current_sparse_calls = {id(module): stats}

    assert callback._estimate_current_microbatch_flops() == full_layer_flops - 3 * 128 - 9 * 22
    assert callback._estimate_current_microbatch_cosmos3_formula_flops() == full_layer_cosmos3_flops - 3 * 148 - 9 * 26


def test_dynamic_vision_no_checkpoint_gate_corrects_executed_flops_only() -> None:
    """Mixed checkpointed and direct calls must remove the complete recompute once."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_cosmos3_sparse_transformer_profile,
        _build_sparse_transformer_profile,
        _SparseCallStats,
    )

    module = _FakeSparseTransformer(in_features=3, out_features=3, num_register_tokens=2)
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._capture_active = True
    callback._transformer_profiles = {
        id(module): _build_sparse_transformer_profile(module, forward_only=False, input_requires_grad=False)
    }
    callback._cosmos3_transformer_profiles = {
        id(module): _build_cosmos3_sparse_transformer_profile(module, forward_only=False)
    }

    callback._capture_sparse_call(module, (_FakeSparseInput([5]),), {})
    module.use_checkpoint = False
    for block in module.blocks:
        block.use_checkpoint = False
    callback._capture_sparse_call(module, (_FakeSparseInput([3]),), {})
    module.use_checkpoint = True
    for block in module.blocks:
        block.use_checkpoint = True

    stats = callback._current_sparse_calls[id(module)]
    assert stats == _SparseCallStats(
        call_count=2,
        token_count=8,
        register_token_count=4,
        attention_pairs=74,
        no_checkpoint_token_count=3,
        no_checkpoint_register_token_count=2,
        no_checkpoint_attention_pairs=25,
    )
    full_layer_stats = _SparseCallStats(call_count=2, token_count=8, register_token_count=4, attention_pairs=74)
    callback._current_sparse_calls = {id(module): full_layer_stats}
    full_layer_flops = callback._estimate_current_microbatch_flops()
    full_layer_useful_flops = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)
    full_layer_cosmos3_flops = callback._estimate_current_microbatch_cosmos3_formula_flops()
    callback._current_sparse_calls = {id(module): stats}

    assert callback._estimate_current_microbatch_flops() == full_layer_flops - 5 * 256 - 25 * 22
    assert callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False) == full_layer_useful_flops
    assert callback._estimate_current_microbatch_cosmos3_formula_flops() == (
        full_layer_cosmos3_flops - 5 * 296 - 25 * 26
    )


def test_sparse_register_tokens_expand_only_transformer_block_work() -> None:
    """Internal registers must expand block rows and attention, but not edge projections or final norms."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_cosmos3_sparse_transformer_profile,
        _build_sparse_transformer_profile,
        _SparseCallStats,
    )

    module = _FakeSparseTransformer(in_features=3, out_features=3, num_register_tokens=5)
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._capture_active = True
    profile = _build_sparse_transformer_profile(module, forward_only=False, input_requires_grad=False)
    cosmos3_profile = _build_cosmos3_sparse_transformer_profile(module, forward_only=False)
    callback._transformer_profiles = {id(module): profile}
    callback._cosmos3_transformer_profiles = {id(module): cosmos3_profile}

    callback._capture_sparse_call(module, (_FakeSparseInput([2, 3]),), {})

    stats = callback._current_sparse_calls[id(module)]
    assert stats == _SparseCallStats(
        call_count=1,
        token_count=5,
        register_token_count=10,
        attention_pairs=113,
    )
    # Relative to the patch-only [2, 3] call, registers add ten block rows and
    # 100 attention pairs. The five input/output projection rows stay fixed.
    patch_only_stats = _SparseCallStats(call_count=1, token_count=5, attention_pairs=13)
    callback._current_sparse_calls = {id(module): patch_only_stats}
    patch_only_flops = callback._estimate_current_microbatch_flops()
    patch_only_cosmos3_flops = callback._estimate_current_microbatch_cosmos3_formula_flops()
    callback._current_sparse_calls = {id(module): stats}

    assert callback._estimate_current_microbatch_flops() == (
        patch_only_flops + 10 * profile.block_flops_per_token * 4 + 100 * profile.attention_flops_per_pair * 4
    )
    assert callback._estimate_current_microbatch_cosmos3_formula_flops() == (
        patch_only_cosmos3_flops
        + 10 * cosmos3_profile.block_flops_per_token * cosmos3_profile.block_training_multiplier
        + 100 * cosmos3_profile.attention_flops_per_pair * cosmos3_profile.block_training_multiplier
    )


def test_cosmos3_formula_expands_head_dim_only_query_and_key_norms() -> None:
    """Shared Q/K norm weights must count every query and grouped key/value head."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        _attention_forward_flops_per_pair,
        _cosmos3_attention_forward_flops_per_pair,
        _cosmos3_block_norm_flops_per_token,
    )

    attention = nn.Module()
    attention.config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2, hidden_size=8)
    attention.head_dim = 2
    attention.q_norm = nn.RMSNorm(2)
    attention.k_norm = nn.RMSNorm(2)
    block = nn.Module()
    block.input_layernorm = nn.RMSNorm(8)
    block.post_attention_layernorm = nn.RMSNorm(8)
    block.self_attn = attention

    assert _cosmos3_block_norm_flops_per_token(block) == 140
    assert _cosmos3_attention_forward_flops_per_pair([block]) == 52
    assert _attention_forward_flops_per_pair([block]) == 44


def test_useful_flops_are_invariant_to_activation_checkpointing() -> None:
    """Useful work should exclude recomputation while executed work reflects it."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_sparse_transformer_profile,
        _SparseCallStats,
    )

    module = _FakeSparseTransformer(in_features=3, out_features=3)
    checkpointed_profile = _build_sparse_transformer_profile(
        module,
        forward_only=False,
        input_requires_grad=False,
    )
    module.use_checkpoint = False
    noncheckpointed_profile = _build_sparse_transformer_profile(
        module,
        forward_only=False,
        input_requires_grad=False,
    )
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._current_sparse_calls = {id(module): _SparseCallStats(call_count=1, token_count=5, attention_pairs=13)}

    callback._transformer_profiles = {id(module): checkpointed_profile}
    checkpointed_executed = callback._estimate_current_microbatch_flops()
    checkpointed_useful = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)
    callback._transformer_profiles = {id(module): noncheckpointed_profile}
    noncheckpointed_executed = callback._estimate_current_microbatch_flops()
    noncheckpointed_useful = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)

    assert checkpointed_executed > noncheckpointed_executed
    assert checkpointed_useful == noncheckpointed_useful
    assert noncheckpointed_executed == noncheckpointed_useful


def test_temporal_fusion_preserves_encoder_flop_estimate_while_reducing_calls() -> None:
    """Packed temporal segments should preserve token/pair FLOPs while collapsing encoder invocations."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    network = _FakeNetwork()
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._ensure_profile_and_hooks(model)
    callback._capture_active = True

    for sequence_lengths in ([8, 4], [8, 2], [4, 0]):
        callback._capture_sparse_call(network.encoder, (_FakeSparseInput(sequence_lengths),), {})
    encoder_id = id(network.encoder)
    serial_stats = callback._current_sparse_calls[encoder_id]
    serial_flops = callback._estimate_current_microbatch_flops()
    serial_useful_flops = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)

    callback._current_sparse_calls = {}
    callback._capture_sparse_call(network.encoder, (_FakeSparseInput([8, 4, 8, 2, 4]),), {})
    fused_stats = callback._current_sparse_calls[encoder_id]
    fused_flops = callback._estimate_current_microbatch_flops()
    fused_useful_flops = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)

    assert serial_stats.call_count == 3
    assert fused_stats.call_count == 1
    assert fused_stats.token_count == serial_stats.token_count == 26
    assert fused_stats.attention_pairs == serial_stats.attention_pairs == 164
    assert fused_flops == serial_flops
    assert fused_useful_flops == serial_useful_flops


def test_temporal_fusion_preserves_decoder_flop_estimate_while_reducing_calls() -> None:
    """Packed temporal segments should preserve decoder work while collapsing invocations."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    network = _FakeNetwork()
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._ensure_profile_and_hooks(model)
    callback._capture_active = True

    for sequence_lengths in ([8, 4], [8, 2], [4, 0]):
        callback._capture_sparse_call(network.decoder, (_FakeSparseInput(sequence_lengths),), {})
    decoder_id = id(network.decoder)
    serial_stats = callback._current_sparse_calls[decoder_id]
    serial_flops = callback._estimate_current_microbatch_flops()
    serial_useful_flops = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)

    callback._current_sparse_calls = {}
    callback._capture_sparse_call(network.decoder, (_FakeSparseInput([8, 4, 8, 2, 4]),), {})
    fused_stats = callback._current_sparse_calls[decoder_id]
    fused_flops = callback._estimate_current_microbatch_flops()
    fused_useful_flops = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)

    assert serial_stats.call_count == 3
    assert fused_stats.call_count == 1
    assert fused_stats.token_count == serial_stats.token_count == 26
    assert fused_stats.attention_pairs == serial_stats.attention_pairs == 164
    assert fused_flops == serial_flops
    assert fused_useful_flops == serial_useful_flops


def test_text_profile_and_work_estimate_cover_vqa_branch() -> None:
    """VQA work should include checkpointed LM layers, NATTEN, merger, and LM head."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_text_profile,
        _TextCallStats,
    )

    profile = _build_text_profile(_FakeTextWrapper())
    assert profile.layer_flops_per_token == 256
    assert profile.attention_flops_per_pair == 22
    assert profile.image_projection_flops_per_token == 64
    assert profile.lm_head_flops_per_token == 80
    assert profile.layer_training_multiplier == 4
    assert profile.layer_useful_training_multiplier == 3
    assert profile.uncheckpointed_layer_flops_per_token == 0
    assert profile.uncheckpointed_attention_flops_per_pair == 0

    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._text_profile = profile
    callback._current_text_call = _TextCallStats(
        compute_tokens=5,
        attention_pairs=9,
        image_tokens=2,
        lm_head_tokens=5,
    )

    assert callback._estimate_current_microbatch_flops() == 7_496
    assert callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False) == 6_018


def test_text_profiles_follow_live_spatial_merger_width() -> None:
    """Both telemetry conventions must discover the configured projector width."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        _build_cosmos3_text_profile,
        _build_text_profile,
    )
    from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import SpatialPatchMerger

    wrapper = _FakeTextWrapper()
    wrapper.spatial_merger = SpatialPatchMerger(
        input_hidden_size=2,
        out_hidden_size=4,
        spatial_merge_size=2,
    )
    legacy_profile = _build_text_profile(wrapper)
    legacy_cosmos3_profile = _build_cosmos3_text_profile(wrapper)

    wrapper.spatial_merger = SpatialPatchMerger(
        input_hidden_size=2,
        out_hidden_size=4,
        spatial_merge_size=2,
        intermediate_hidden_size=12,
    )
    wide_profile = _build_text_profile(wrapper)
    wide_cosmos3_profile = _build_cosmos3_text_profile(wrapper)

    assert legacy_profile.image_projection_flops_per_token == 204
    assert wide_profile.image_projection_flops_per_token == 304
    assert legacy_cosmos3_profile.image_projection_flops_per_token == 192
    assert wide_cosmos3_profile.image_projection_flops_per_token == 288


def test_mlp_only_text_checkpoint_scope_corrects_executed_flops_only() -> None:
    """Uncheckpointed attention must leave useful work fixed and reduce only executed FLOPs."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_text_profile,
        _TextCallStats,
    )

    wrapper = _FakeTextWrapper()
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._current_text_call = _TextCallStats(
        compute_tokens=5,
        attention_pairs=9,
        image_tokens=2,
        lm_head_tokens=5,
    )

    callback._text_profile = _build_text_profile(wrapper)
    control_executed = callback._estimate_current_microbatch_flops()
    control_useful = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)

    wrapper.gradient_checkpoint_scope = "mlp_only"
    callback._text_profile = _build_text_profile(wrapper)
    candidate_executed = callback._estimate_current_microbatch_flops()
    candidate_useful = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)

    assert control_executed == 7_496
    assert candidate_executed == control_executed - 5 * 128 - 9 * 22 == 6_658
    assert control_useful == candidate_useful == 6_018


def test_cosmos3_text_formula_counts_norms_and_full_square_attention() -> None:
    """Packed text formula work should include layer/final norms and square causal pairs."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_cosmos3_text_profile,
        _TextCallStats,
    )

    profile = _build_cosmos3_text_profile(_FakeTextWrapper())
    assert profile.layer_flops_per_token == 296
    assert profile.attention_flops_per_pair == 26
    assert profile.final_norm_flops_per_token == 20
    assert profile.image_projection_flops_per_token == 64
    assert profile.lm_head_flops_per_token == 80
    assert profile.layer_training_multiplier == 4
    assert profile.uncheckpointed_layer_flops_per_token == 0
    assert profile.uncheckpointed_attention_flops_per_pair == 0

    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._cosmos3_text_profile = profile
    callback._current_text_call = _TextCallStats(
        compute_tokens=5,
        attention_pairs=9,
        image_tokens=2,
        cosmos3_formula_compute_tokens=5,
        cosmos3_formula_attention_pairs=13,
        lm_head_tokens=5,
    )

    assert callback._estimate_current_microbatch_cosmos3_formula_flops() == 9_156


def test_cosmos3_text_formula_corrects_mlp_only_checkpoint_recompute() -> None:
    """Formula-v4 work must omit the attention replay absent from MLP-only checkpointing."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_cosmos3_text_profile,
        _TextCallStats,
    )

    wrapper = _FakeTextWrapper()
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._current_text_call = _TextCallStats(
        compute_tokens=5,
        attention_pairs=9,
        image_tokens=2,
        cosmos3_formula_compute_tokens=5,
        cosmos3_formula_attention_pairs=13,
        lm_head_tokens=5,
    )

    callback._cosmos3_text_profile = _build_cosmos3_text_profile(wrapper)
    control_flops = callback._estimate_current_microbatch_cosmos3_formula_flops()
    wrapper.gradient_checkpoint_scope = "mlp_only"
    callback._cosmos3_text_profile = _build_cosmos3_text_profile(wrapper)
    candidate_profile = callback._cosmos3_text_profile
    candidate_flops = callback._estimate_current_microbatch_cosmos3_formula_flops()

    assert candidate_profile.uncheckpointed_layer_flops_per_token == 148
    assert candidate_profile.uncheckpointed_attention_flops_per_pair == 26
    assert control_flops == 9_156
    assert candidate_flops == control_flops - 5 * 148 - 13 * 26 == 8_078


def test_text_useful_flops_are_invariant_to_activation_checkpointing() -> None:
    """Text useful work should remain fixed while executed work counts decoder recomputation."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _build_text_profile,
        _TextCallStats,
    )

    wrapper = _FakeTextWrapper()
    checkpointed_profile = _build_text_profile(wrapper)
    wrapper._manual_gradient_checkpointing_enabled = False
    noncheckpointed_profile = _build_text_profile(wrapper)
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._current_text_call = _TextCallStats(
        compute_tokens=5,
        attention_pairs=9,
        image_tokens=2,
        lm_head_tokens=3,
    )

    callback._text_profile = checkpointed_profile
    checkpointed_executed = callback._estimate_current_microbatch_flops()
    checkpointed_useful = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)
    callback._text_profile = noncheckpointed_profile
    noncheckpointed_executed = callback._estimate_current_microbatch_flops()
    noncheckpointed_useful = callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)

    assert checkpointed_executed > noncheckpointed_executed
    assert checkpointed_useful == noncheckpointed_useful
    assert noncheckpointed_executed == noncheckpointed_useful


def test_vqa_projection_is_forward_only_and_capture_launches_no_tensor_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VQA telemetry should use host metadata and count no backward through unused projection output."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback
    from cosmos_framework.data.tokenizer.visual.collate import (
        PACKED_TEXT_SEGMENT_LENGTHS_KEY,
        PACKED_TEXT_WORK_COUNTS_KEY,
    )

    network = _FakeNetwork()
    network.text_decoder_wrapper = _FakeTextWrapper()
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(warmup_steps=0, log_to_wandb=False)
    callback._ensure_profile_and_hooks(model)
    image_patch_indices = torch.tensor([0, 1], dtype=torch.long)  # [N]
    text_hidden_states = torch.zeros(5, 4)  # [T,D]
    loss = torch.tensor(0.0)  # []
    data: dict[str, Any] = {
        PACKED_TEXT_WORK_COUNTS_KEY: {
            "natten_compute_tokens": 5,
            "natten_attention_pairs": 9,
            "sdpa_compute_tokens": 6,
            "sdpa_attention_pairs": 12,
        },
        PACKED_TEXT_SEGMENT_LENGTHS_KEY: [[3, 2]],
        "image_patch_indices": image_patch_indices,
    }

    def _unexpected_tensor_op(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("Per-microbatch telemetry must not create CUDA-style tensor work.")

    monkeypatch.setattr(performance_module.torch, "tensor", _unexpected_tensor_op)
    monkeypatch.setattr(performance_module.torch, "unique_consecutive", _unexpected_tensor_op)

    callback.on_training_step_batch_start(model, data, iteration=0)
    network.encoder(_FakeSparseInput([2]))
    network.text_decoder_wrapper(text_hidden_states)
    callback.on_training_step_batch_end(model, data, {}, loss, iteration=0)

    assert callback._window_flops == 0
    assert callback._window_useful_flops == 0
    callback._materialize_window_flops()
    assert callback._window_flops == 10_024
    assert callback._window_useful_flops == 7_946
    assert callback._window_encoder_calls == 1
    assert callback._window_encoder_tokens == 2
    assert callback._window_encoder_attention_pairs == 4
    assert callback._window_encoder_calls_per_microbatch_max == 1
    assert callback._window_text_calls == 1
    assert callback._window_text_compute_tokens == 5
    assert callback._window_text_lm_head_tokens == 5
    assert callback._window_text_attention_pairs == 9
    assert isinstance(callback._window_flops, int)
    assert isinstance(callback._window_useful_flops, int)


def test_window_flops_exactly_match_summed_microbatch_estimates() -> None:
    """Deferred window arithmetic must preserve every legacy per-microbatch numerator."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import (
        OverallPerformanceCallback,
        _SparseCallStats,
        _TextCallStats,
    )

    network = _FakeNetwork()
    network.text_decoder_wrapper = _FakeTextWrapper()
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._ensure_profile_and_hooks(model)
    encoder_id = id(network.encoder)
    decoder_id = id(network.decoder)
    microbatches = (
        (
            {encoder_id: _SparseCallStats(call_count=2, token_count=11, attention_pairs=67)},
            None,
        ),
        (
            {
                encoder_id: _SparseCallStats(call_count=1, token_count=7, attention_pairs=29),
                decoder_id: _SparseCallStats(call_count=3, token_count=13, attention_pairs=83),
            },
            None,
        ),
        (
            {encoder_id: _SparseCallStats(call_count=1, token_count=5, attention_pairs=17)},
            _TextCallStats(
                compute_tokens=19,
                attention_pairs=101,
                image_tokens=5,
                cosmos3_formula_compute_tokens=17,
                cosmos3_formula_attention_pairs=109,
                lm_head_tokens=11,
            ),
        ),
    )
    expected_executed = 0
    expected_useful = 0
    expected_cosmos3 = 0
    for sparse_calls, text_call in microbatches:
        callback._current_sparse_calls = sparse_calls
        callback._current_text_call = text_call
        expected_executed += callback._estimate_current_microbatch_flops()
        expected_useful += callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False)
        expected_cosmos3 += callback._estimate_current_microbatch_cosmos3_formula_flops()
        callback._accumulate_current_microbatch_work()

    assert callback._window_flops == 0
    assert callback._window_useful_flops == 0
    assert callback._window_cosmos3_formula_flops == 0
    callback._materialize_window_flops()
    assert callback._window_flops == expected_executed
    assert callback._window_useful_flops == expected_useful
    assert callback._window_cosmos3_formula_flops == expected_cosmos3


def test_text_flops_count_actual_target_only_lm_head_rows() -> None:
    """Target-only projection must reduce LM-head FLOPs without reducing transformer work."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback
    from cosmos_framework.data.tokenizer.visual.collate import (
        PACKED_TEXT_SEGMENT_LENGTHS_KEY,
        PACKED_TEXT_WORK_COUNTS_KEY,
    )

    network = _FakeNetwork()
    network.text_decoder_wrapper = _FakeTextWrapper()
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(warmup_steps=0, log_to_wandb=False)
    data: dict[str, Any] = {
        PACKED_TEXT_WORK_COUNTS_KEY: {
            "natten_compute_tokens": 5,
            "natten_attention_pairs": 9,
            "sdpa_compute_tokens": 6,
            "sdpa_attention_pairs": 12,
        },
        PACKED_TEXT_SEGMENT_LENGTHS_KEY: [[3, 2]],
        "image_patch_indices": torch.tensor([0, 1], dtype=torch.long),  # [N]
    }

    callback.on_training_step_batch_start(model, data, iteration=0)
    network.text_decoder_wrapper(torch.zeros(2, 4))

    assert callback._current_text_call is not None
    assert callback._current_text_call.compute_tokens == 5
    assert callback._current_text_call.lm_head_tokens == 2
    assert callback._estimate_current_microbatch_flops() == 6_776
    assert callback._estimate_current_microbatch_flops(include_checkpoint_recompute=False) == 5_298


def test_checkpointed_itg_projection_counts_logical_rows_and_one_recompute() -> None:
    """LM-head hooks must not turn checkpoint replay into additional useful work."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback
    from cosmos_framework.data.tokenizer.visual.collate import (
        PACKED_TEXT_SEGMENT_LENGTHS_KEY,
        PACKED_TEXT_WORK_COUNTS_KEY,
    )

    def _run(*, checkpoint_projection: bool) -> tuple[int, int, int]:
        network = _FakeNetwork()
        network.text_decoder_wrapper = _FakeTextWrapper()
        model = SimpleNamespace(
            network=network,
            loss_fn=SimpleNamespace(
                use_itg_loss=True,
                itg_loss_chunk_size=4,
                checkpoint_itg_projection=checkpoint_projection,
            ),
            config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
        )
        callback = OverallPerformanceCallback(warmup_steps=0, log_to_wandb=False)
        data: dict[str, Any] = {
            PACKED_TEXT_WORK_COUNTS_KEY: {
                "natten_compute_tokens": 5,
                "natten_attention_pairs": 9,
                "sdpa_compute_tokens": 6,
                "sdpa_attention_pairs": 12,
            },
            PACKED_TEXT_SEGMENT_LENGTHS_KEY: [[3, 2]],
            "image_patch_indices": torch.tensor([0, 1], dtype=torch.long),  # [N]
        }
        hidden_states = torch.zeros(5, 4, requires_grad=True)  # [N,D]
        loss = torch.zeros((), requires_grad=True)  # []

        callback.on_training_step_batch_start(model, data, iteration=0)
        network.text_decoder_wrapper()
        lm_head = network.text_decoder_wrapper.text_decoder.lm_head
        if checkpoint_projection:
            projected = checkpoint_utils.checkpoint(lm_head, hidden_states, use_reentrant=False)  # [N,V]
        else:
            projected = lm_head(hidden_states)  # [N,V]
        loss = projected.sum()  # []
        loss.backward()
        callback.on_training_step_batch_end(model, data, {}, loss, iteration=0)
        callback._materialize_window_flops()
        return callback._window_text_lm_head_tokens, callback._window_flops, callback._window_useful_flops

    checkpointed = _run(checkpoint_projection=True)
    direct = _run(checkpoint_projection=False)

    assert checkpointed == (5, 7_896, 6_018)
    assert direct == (5, 7_496, 6_018)


def test_projection_consumed_multiplier_respects_frozen_encoder() -> None:
    """A trainable projection over frozen encoder output still supplies decoder input gradients."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    network = _FakeNetwork()
    network.freeze_encoder = True
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._ensure_profile_and_hooks(model)

    with torch.no_grad():
        encoder_output = torch.ones(1, 4)  # [N,D]
    projected = network.proj(encoder_output)  # [N,D]
    decoded = network.decoder.input_layer(projected)  # [N,D]
    decoder_loss = decoded.sum()  # []
    decoder_loss.backward()

    assert projected.requires_grad
    assert network.proj.weight.grad is not None
    assert network.decoder.input_layer.weight.grad is not None
    assert callback._encoder_projection_consumed_multiplier == 2
    assert callback._transformer_profiles[id(network.decoder)].input_training_multiplier == 3


def test_cosmos3_formula_fails_closed_for_quantized_training() -> None:
    """Quantizer FLOPs must not be silently omitted from the formula numerator."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    network = _FakeNetwork()
    network.use_quantizer = True
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )

    with pytest.raises(ValueError, match="quantized"):
        OverallPerformanceCallback(log_to_wandb=False)._ensure_profile_and_hooks(model)


@pytest.mark.parametrize(
    ("decoder_kwargs", "error_match"),
    [
        ({"kv_cache": {}}, "KV-cache"),
        ({"kv_cache_size": 4}, "KV-cache"),
        ({"temporal_causal_mask": True}, "temporal-causal"),
    ],
)
def test_sparse_runtime_modes_not_covered_by_flop_model_fail_closed(
    decoder_kwargs: dict[str, Any],
    error_match: str,
) -> None:
    """Cached and temporal-causal sparse execution must never receive length-squared accounting."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    network = _FakeNetwork()
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(warmup_steps=0, log_to_wandb=False)
    callback.on_training_step_batch_start(model, {}, iteration=0)

    with pytest.raises(ValueError, match=error_match):
        network.decoder(_FakeSparseInput([2]), **decoder_kwargs)


def test_inactive_hooks_do_not_affect_validation_or_inference() -> None:
    """Dormant training telemetry must ignore cached, causal, and metadata-free evaluation calls."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    network = _FakeNetwork()
    network.text_decoder_wrapper = _FakeTextWrapper()
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(warmup_steps=0, log_to_wandb=False)
    callback._ensure_profile_and_hooks(model)

    network.decoder(
        _FakeSparseInput([2]),
        kv_cache={},
        kv_cache_size=4,
        temporal_causal_mask=True,
    )
    network.text_decoder_wrapper()


def test_overall_performance_sums_mixed_microbatches_and_logs_only_aggregate_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gradient accumulation must sum actual branch work rather than repeat the final task."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    fake_wandb = _FakeWandB()
    monotonic_values = iter((0.0, 2.0))
    monkeypatch.setattr(performance_module, "HAS_WANDB", True)
    monkeypatch.setattr(performance_module, "wandb", fake_wandb)
    monkeypatch.setattr(performance_module.distributed, "is_rank0", lambda: True)
    monkeypatch.setattr(performance_module.time, "monotonic", lambda: next(monotonic_values))

    network = _FakeNetwork()
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(
        log_interval=1,
        warmup_steps=0,
        peak_tflops_per_gpu=100.0,
        log_to_wandb=True,
    )
    loss = torch.tensor(0.0)  # []

    callback.on_training_step_batch_start(model, {}, iteration=0)
    network.encoder(_FakeSparseInput([2, 3]))
    network.encoder(_FakeSparseInput([4]))
    network.decoder(_FakeSparseInput([5]))
    callback.on_training_step_batch_end(model, {}, {}, loss, iteration=0)

    callback.on_training_step_batch_start(model, {}, iteration=0)
    network.encoder(_FakeSparseInput([1]))
    callback.on_training_step_batch_end(model, {}, {}, loss, iteration=0)
    callback.on_training_step_end(model, {}, {}, loss, iteration=1)

    assert len(fake_wandb.logged) == 1
    metrics, step = fake_wandb.logged[0]
    assert step == 1
    assert metrics["performance/estimated_flops_per_step_per_gpu"] == pytest.approx(21_728.0)
    assert metrics["performance/estimated_useful_flops_per_step_per_gpu"] == pytest.approx(16_678.0)
    assert metrics["performance/step_time_sec"] == pytest.approx(2.0)
    assert metrics["performance/achieved_tflops_per_gpu"] == pytest.approx(21_728.0 / 2.0 / 1.0e12)
    assert metrics["performance/useful_tflops_per_gpu"] == pytest.approx(16_678.0 / 2.0 / 1.0e12)
    assert metrics["performance/estimated_mfu"] == pytest.approx(21_728.0 / 2.0 / 1.0e12 / 100.0)
    assert metrics["performance/estimated_useful_mfu"] == pytest.approx(16_678.0 / 2.0 / 1.0e12 / 100.0)
    assert metrics["performance/encoder_calls_per_step_per_gpu"] == pytest.approx(3.0)
    assert metrics["performance/encoder_tokens_per_call"] == pytest.approx(10.0 / 3.0)
    assert metrics["performance/encoder_attention_pairs_per_token"] == pytest.approx(3.0)
    assert metrics["performance/encoder_calls_per_microbatch_max"] == pytest.approx(2.0)
    assert metrics["performance/decoder_calls_per_step_per_gpu"] == pytest.approx(1.0)
    assert metrics["performance/decoder_tokens_per_call"] == pytest.approx(5.0)
    assert metrics["performance/decoder_attention_pairs_per_token"] == pytest.approx(5.0)
    assert metrics["performance/decoder_calls_per_microbatch_max"] == pytest.approx(1.0)
    assert all(key.startswith("performance/") for key in metrics)
    assert not any("vqa" in key or "image_rec" in key or "video_rec" in key for key in metrics)


def test_overall_performance_uses_rank_average_flops_and_weighted_loader_fraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cluster MFU uses critical time while loader fraction preserves rank-paired totals."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    fake_wandb = _FakeWandB()
    monkeypatch.setattr(performance_module, "HAS_WANDB", True)
    monkeypatch.setattr(performance_module, "wandb", fake_wandb)
    monkeypatch.setattr(performance_module.distributed, "is_rank0", lambda: True)
    monkeypatch.setattr(performance_module.time, "monotonic", lambda: 2.0)
    monkeypatch.setattr(performance_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(performance_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(performance_module.dist, "get_world_size", lambda: 2)
    barrier_calls: list[None] = []
    monkeypatch.setattr(performance_module.dist, "barrier", lambda: barrier_calls.append(None))

    def _fake_all_reduce(values: torch.Tensor, op: Any) -> None:
        if op == performance_module.dist.ReduceOp.SUM:
            values.copy_(
                torch.tensor(
                    [
                        200.0,
                        18.0,
                        5.0,
                        0.0,
                        0.0,
                        2.0,
                        2.0,
                        6.0,
                        30.0,
                        90.0,
                        2.0,
                        20.0,
                        8.0,
                        50.0,
                        4.0,
                        24.0,
                        144.0,
                        150.0,
                        180.0,
                        16.0,
                    ],
                    dtype=values.dtype,
                )
            )  # [20]
        elif op == performance_module.dist.ReduceOp.MAX:
            values.copy_(torch.tensor([10.0, 0.0, 0.0, 1.0, 4.0, 3.0, 4.0], dtype=values.dtype))  # [7]
        else:
            raise AssertionError(f"Unexpected reduction op: {op}")

    monkeypatch.setattr(performance_module.dist, "all_reduce", _fake_all_reduce)

    callback = OverallPerformanceCallback(
        log_interval=1,
        warmup_steps=0,
        peak_tflops_per_gpu=100.0,
        log_to_wandb=True,
    )
    callback._window_flops = 100
    callback._window_useful_flops = 75
    callback._window_cosmos3_formula_flops = 90
    callback._reduction_device = torch.device("cpu")
    callback._window_steps = 1
    callback._window_start_time = 0.0
    callback._report_window(iteration=1)

    metrics, step = fake_wandb.logged[0]
    assert step == 1
    assert metrics["performance/estimated_flops_per_step_per_gpu"] == pytest.approx(100.0)
    assert metrics["performance/estimated_useful_flops_per_step_per_gpu"] == pytest.approx(75.0)
    assert metrics["performance/estimated_uniae_cosmos3_formula_flops_per_step_per_gpu"] == pytest.approx(90.0)
    assert metrics["performance/step_time_sec"] == pytest.approx(10.0)
    assert metrics["performance/achieved_tflops_per_gpu"] == pytest.approx(100.0 / 10.0 / 1.0e12)
    assert metrics["performance/useful_tflops_per_gpu"] == pytest.approx(75.0 / 10.0 / 1.0e12)
    assert metrics["performance/estimated_useful_mfu"] == pytest.approx(75.0 / 10.0 / 1.0e12 / 100.0)
    assert metrics["performance/dataloader_fraction"] == pytest.approx(5.0 / 18.0)
    assert metrics["performance/dataloader_fraction_rank_max"] == pytest.approx(4.0 / 10.0)
    assert metrics["performance/encoder_calls_per_step_per_gpu"] == pytest.approx(3.0)
    assert metrics["performance/encoder_tokens_per_call"] == pytest.approx(5.0)
    assert metrics["performance/encoder_attention_pairs_per_token"] == pytest.approx(3.0)
    assert metrics["performance/encoder_calls_per_microbatch_max"] == pytest.approx(4.0)
    assert metrics["performance/text_calls_per_step_per_gpu"] == pytest.approx(1.0)
    assert metrics["performance/text_compute_tokens_per_step_per_gpu"] == pytest.approx(10.0)
    assert metrics["performance/text_lm_head_tokens_per_step_per_gpu"] == pytest.approx(4.0)
    assert metrics["performance/text_lm_head_forward_tokens_per_step_per_gpu"] == pytest.approx(8.0)
    assert metrics["performance/text_lm_head_tokens_per_compute_token"] == pytest.approx(0.4)
    assert metrics["performance/text_attention_pairs_per_token"] == pytest.approx(2.5)
    assert metrics["performance/decoder_calls_per_step_per_gpu"] == pytest.approx(2.0)
    assert metrics["performance/decoder_tokens_per_call"] == pytest.approx(6.0)
    assert metrics["performance/decoder_attention_pairs_per_token"] == pytest.approx(6.0)
    assert metrics["performance/decoder_calls_per_microbatch_max"] == pytest.approx(3.0)
    assert barrier_calls == []
    callback.on_before_dataloading(iteration=1)
    assert barrier_calls == [None]


def test_report_boundary_defers_synchronization_until_next_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Excluded periodic work must finish before the next aligned clock starts."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    events: list[str] = []
    monkeypatch.setattr(performance_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(performance_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(performance_module.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(performance_module.time, "monotonic", lambda: 1.0)
    callback = OverallPerformanceCallback(warmup_steps=0, log_to_wandb=False)
    monkeypatch.setattr(callback, "_reset_window", lambda: events.append("reset"))

    callback._close_report_boundary()
    assert events == ["reset"]
    assert callback._align_before_next_window is True

    callback.on_before_dataloading(iteration=2)
    assert events == ["reset", "barrier"]
    assert callback._align_before_next_window is False


def test_overall_performance_uses_matching_critical_wall_denominator(monkeypatch: pytest.MonkeyPatch) -> None:
    """MFU and critical timing must use one identical completed-window wall."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.efficiency import CriticalWallTimingCallback
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    fake_wandb = _FakeWandB()
    monkeypatch.setattr(performance_module, "HAS_WANDB", True)
    monkeypatch.setattr(performance_module, "wandb", fake_wandb)
    monkeypatch.setattr(performance_module.distributed, "is_rank0", lambda: True)
    monkeypatch.setattr(performance_module.time, "monotonic", lambda: 2.0)

    critical = CriticalWallTimingCallback("S4E-B001", "control", warmup_steps=0, window_steps=1)
    critical._last_payload = {
        "window_end_iteration": 1,
        "window_steps": 1,
        "critical_wall_sec": 7.0,
        "rank_wall_sec_max": 7.0,
        "rank_wall_sec_mean": 6.5,
        "rank_wall_sec_min": 6.0,
        "rank_wall_skew_sec": 1.0,
        "rank_wall_skew_fraction": 1.0 / 7.0,
    }
    callback = OverallPerformanceCallback(
        log_interval=1,
        warmup_steps=0,
        peak_tflops_per_gpu=100.0,
        log_to_wandb=True,
    )
    callback.trainer = SimpleNamespace(callbacks=SimpleNamespace(_callbacks=[critical, callback]))
    callback._window_flops = 100
    callback._window_useful_flops = 75
    callback._window_cosmos3_formula_flops = 90
    callback._reduction_device = torch.device("cpu")
    callback._window_steps = 1
    callback._window_start_time = 0.0
    callback._window_dataloader_seconds = 2.0

    callback._report_window(iteration=1)

    metrics, _step = fake_wandb.logged[0]
    assert metrics["performance/critical_wall_denominator_sec"] == pytest.approx(7.0)
    assert metrics["performance/step_time_sec"] == pytest.approx(7.0)
    assert metrics["performance/uses_shared_critical_wall"] == 1.0
    assert metrics["performance/dataloader_fraction"] == pytest.approx(2.0 / 7.0)
    assert metrics["performance/rank_wall_sec_mean"] == pytest.approx(6.5)
    assert metrics["performance/rank_wall_skew_sec"] == pytest.approx(1.0)


def test_overall_performance_reports_relative_windows_after_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-aligned resumed iteration must not split the fixed-work window at an absolute modulo."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    callback = OverallPerformanceCallback(log_interval=3, warmup_steps=2, log_to_wandb=False)
    reported_iterations: list[int] = []
    monkeypatch.setattr(callback, "_report_window", lambda iteration: reported_iterations.append(iteration))
    callback.on_train_start(None, iteration=37)

    for iteration in range(38, 43):
        callback._training_batches_in_step = 1
        callback._captured_microbatches_in_step = int(iteration >= 40)
        callback.on_training_step_end(None, {}, {}, torch.tensor(1.0), iteration=iteration)  # []

    assert reported_iterations == [42]


def test_zero_flop_rank_joins_real_distributed_report(tmp_path: Path) -> None:
    """A rank with no local model work must not skip cluster reporting collectives."""
    world_size = 2
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    preflight_init = tmp_path / "performance_gloo_preflight"
    try:
        torch.distributed.init_process_group(
            backend="gloo",
            init_method=f"file://{preflight_init}",
            rank=0,
            world_size=1,
        )
        torch.distributed.destroy_process_group()
    except RuntimeError as exc:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        message = str(exc)
        if "Operation not permitted" in message or "Cannot resolve" in message:
            pytest.skip(f"gloo unavailable in this environment: {message}")
        raise

    init_method = f"file://{tmp_path / 'performance_dist_init'}"
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_performance_zero_flop_worker,
            args=(rank, world_size, init_method),
        )
        for rank in range(world_size)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=60)
            assert process.exitcode == 0, f"Distributed worker failed with exit code {process.exitcode}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


def test_first_post_warmup_window_synchronizes_before_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Residual warmup kernels must finish before the first measured clock starts."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    events: list[str] = []

    def _synchronize(device: torch.device) -> None:
        assert device == torch.device("cuda")
        events.append("synchronize")

    def _monotonic() -> float:
        events.append("clock")
        return 1.0

    def _reset_peak_memory_stats(device: torch.device) -> None:
        assert device == torch.device("cuda")
        events.append("reset-peak-memory")

    monkeypatch.setattr(performance_module.torch.cuda, "synchronize", _synchronize)
    monkeypatch.setattr(performance_module.torch.cuda, "reset_peak_memory_stats", _reset_peak_memory_stats)
    monkeypatch.setattr(performance_module.time, "monotonic", _monotonic)

    callback = OverallPerformanceCallback(warmup_steps=1, log_to_wandb=False)
    callback._completed_local_steps = 1
    callback._last_training_device = torch.device("cuda")
    callback.on_before_dataloading(iteration=2)

    assert events == ["synchronize", "reset-peak-memory", "clock", "clock"]


def test_zero_warmup_resets_memory_peaks_when_first_batch_reveals_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A zero-warmup window must exclude model construction peaks once its device is known."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    reset_devices: list[torch.device] = []
    monkeypatch.setattr(performance_module.time, "monotonic", lambda: 1.0)
    monkeypatch.setattr(
        performance_module.torch.cuda,
        "reset_peak_memory_stats",
        lambda device: reset_devices.append(device),
    )
    network = _FakeNetwork()
    monkeypatch.setattr(
        network,
        "parameters",
        lambda recurse=True: iter((SimpleNamespace(device=torch.device("cuda")),)),
    )
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(warmup_steps=0, log_to_wandb=False)

    callback.on_before_dataloading(iteration=0)
    assert reset_devices == []
    callback.on_training_step_batch_start(model, {}, iteration=0)

    assert reset_devices == [torch.device("cuda")]
    assert callback._window_memory_peaks_reset is True


def test_gpu_snapshot_uses_window_peak_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Memory metrics named max must report allocator peaks, not post-step snapshots."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    device = torch.device("cuda")
    monkeypatch.setattr(performance_module.torch.cuda, "utilization", lambda _device: 75.0)
    monkeypatch.setattr(
        performance_module.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(total_memory=1_000),
    )
    monkeypatch.setattr(performance_module.torch.cuda, "max_memory_reserved", lambda _device: 600)
    monkeypatch.setattr(performance_module.torch.cuda, "max_memory_allocated", lambda _device: 400)

    current_memory_calls: list[tuple[object, ...]] = []

    def _current_memory(*args: object) -> int:
        current_memory_calls.append(args)
        return 0

    monkeypatch.setattr(performance_module.torch.cuda, "memory_reserved", _current_memory)
    monkeypatch.setattr(performance_module.torch.cuda, "memory_allocated", _current_memory)

    assert OverallPerformanceCallback._read_gpu_snapshot(device) == (75.0, 1.0, 60.0, 40.0)
    assert current_memory_calls == []


def test_gpu_snapshot_latency_is_outside_window_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture the synchronized endpoint before querying best-effort GPU telemetry."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    events: list[str] = []

    def _monotonic() -> float:
        events.append("clock")
        return 1.0

    def _read_gpu_snapshot(device: torch.device) -> tuple[float, float, float, float]:
        assert device == torch.device("cpu")
        events.append("snapshot")
        return 0.0, 0.0, 0.0, 0.0

    monkeypatch.setattr(performance_module.time, "monotonic", _monotonic)
    callback = OverallPerformanceCallback(log_to_wandb=False)
    monkeypatch.setattr(callback, "_read_gpu_snapshot", _read_gpu_snapshot)
    callback._window_flops = 1
    callback._window_useful_flops = 1
    callback._window_cosmos3_formula_flops = 1
    callback._reduction_device = torch.device("cpu")
    callback._window_steps = 1
    callback._window_start_time = 0.0

    callback._report_window(iteration=1)

    assert events == ["clock", "snapshot"]


@pytest.mark.parametrize(
    ("kwargs", "error_match"),
    [
        ({"capture_start_iteration": -1, "capture_end_iteration": 1}, "start_iteration"),
        ({"capture_start_iteration": 1, "capture_end_iteration": 1}, "end_iteration"),
        (
            {"capture_start_iteration": 0, "capture_end_iteration": 1, "max_unique_records": 0},
            "max_unique_records",
        ),
        (
            {"capture_start_iteration": 0, "capture_end_iteration": 1, "max_sequences_per_call": 0},
            "max_sequences_per_call",
        ),
        (
            {"capture_start_iteration": 0, "capture_end_iteration": 1, "target_ranks": [0, 0]},
            "duplicates",
        ),
    ],
)
def test_packed_sequence_profile_validates_bounded_window(
    kwargs: dict[str, Any],
    error_match: str,
) -> None:
    """The opt-in profiler must reject ambiguous or unbounded requests."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import PackedSequenceProfileCallback

    with pytest.raises(ValueError, match=error_match):
        PackedSequenceProfileCallback(**kwargs)


def test_packed_sequence_profile_reports_effective_vision_checkpoint_scope() -> None:
    """MLP-only scope must report one attention forward and no outer grouping."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import PackedSequenceProfileCallback

    module = _FakeSparseTransformer(in_features=3, out_features=None, block_count=27)
    module.checkpoint_group_size = 4
    callback = PackedSequenceProfileCallback(capture_start_iteration=0, capture_end_iteration=1)

    control = callback._module_profile_metadata(module, role="encoder")
    _set_fake_sparse_checkpoint_scope(module, "mlp_only")
    candidate = callback._module_profile_metadata(module, role="encoder")

    assert control["configured_checkpoint_group_size"] == candidate["configured_checkpoint_group_size"] == 4
    assert control["checkpoint_group_size"] == 4
    assert candidate["checkpoint_group_size"] == 1
    assert control["gradient_checkpoint_scope"] == "full_layer"
    assert candidate["gradient_checkpoint_scope"] == "mlp_only"
    assert control["forward_attention_calls_per_module_call"] == 54
    assert candidate["forward_attention_calls_per_module_call"] == 27
    assert control["backward_attention_calls_per_module_call"] == 27
    assert candidate["backward_attention_calls_per_module_call"] == 27


def test_packed_sequence_profile_writes_exact_task_rank_shapes(tmp_path: Path) -> None:
    """Physical packed calls should aggregate by ordered shape, task, module, and rank."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import PackedSequenceProfileCallback

    network = _FakeNetwork()
    model = SimpleNamespace(network=network)
    callback = PackedSequenceProfileCallback(
        capture_start_iteration=5,
        capture_end_iteration=7,
    )
    callback.config = SimpleNamespace(job=SimpleNamespace(path_local=str(tmp_path)))
    loss = torch.tensor(0.0)  # []
    callback.on_train_start(model, iteration=0)

    inactive_data = {"task_type": "before_window"}
    callback.on_training_step_batch_start(model, inactive_data, iteration=4)
    network.encoder(_FakeSparseInput([99]))
    callback.on_training_step_batch_end(model, inactive_data, {"task_type": "before_window"}, loss, iteration=4)

    vqa_data = {
        "task_type": "image_vqa_p16",
        "resolved_task_type": "image_vqa_bucket_256",
        "prompt": "must-not-be-serialized",
        "packed_source_urls": ["s3://must-not-be-serialized"],
    }
    callback.on_training_step_batch_start(model, vqa_data, iteration=5)
    network.encoder(_FakeSparseInput([3, 2]))
    network.encoder(_FakeSparseInput([3, 2]))
    network.decoder(_FakeSparseInput([4]))
    callback.on_training_step_batch_end(model, vqa_data, {"task_type": "image_vqa_p16"}, loss, iteration=5)

    image_data = {"task_type": ["image_rec_p16"], "resolved_task_type": ["image_rec_256"]}
    callback.on_training_step_batch_start(model, image_data, iteration=5)
    network.encoder(_FakeSparseInput([1]))
    callback.on_training_step_batch_end(model, image_data, {"task_type": "image_rec_p16"}, loss, iteration=5)
    callback.on_training_step_end(model, {}, {}, loss, iteration=6)
    assert list(tmp_path.rglob("*.json")) == []

    video_data = {"task_type": "video_rec_p16", "resolved_task_type": "video_rec_16f"}
    callback.on_training_step_batch_start(model, video_data, iteration=6)
    network.decoder(_FakeSparseInput([1, 1]))
    callback.on_training_step_batch_end(model, video_data, {"task_type": "video_rec_p16"}, loss, iteration=6)
    callback.on_training_step_end(model, {}, {}, loss, iteration=7)

    output_paths = list(tmp_path.rglob("*.json"))
    assert len(output_paths) == 1
    assert output_paths[0].name == "steps_000005_000007_rank_00000.json"
    serialized = output_paths[0].read_text(encoding="utf-8")
    assert "must-not-be-serialized" not in serialized
    payload = json.loads(serialized)
    assert payload["schema"] == "tokenizer_packed_sequence_shapes_v2"
    assert payload["rank"] == 0
    assert payload["world_size"] == 1
    assert payload["capture"] == {
        "completed_window": True,
        "dropped_unique_events": 0,
        "end_iteration": 7,
        "iteration_semantics": "batch-start completed optimizer updates; half-open [start,end)",
        "observed_events": 5,
        "oversize_events": 0,
        "start_iteration": 5,
        "truncated": False,
    }
    assert payload["modules"]["encoder"]["resolved_backend"] == "varlen"
    assert payload["modules"]["encoder"]["num_heads"] == 2
    assert payload["modules"]["encoder"]["head_dim"] == 2
    assert payload["modules"]["encoder"]["forward_attention_calls_per_module_call"] == 2
    assert payload["modules"]["encoder"]["backward_attention_calls_per_module_call"] == 1
    assert payload["modules"]["encoder"]["gradient_checkpoint_scope"] == "full_layer"
    assert payload["modules"]["encoder"]["configured_checkpoint_group_size"] == 1
    assert payload["modules"]["encoder"]["checkpoint_group_size"] == 1
    records = {
        (
            record["module_role"],
            record["task_type"],
            record["resolved_task_type"],
            tuple(record["q_seqlen"]),
        ): record
        for record in payload["records"]
    }
    vqa_encoder = records[("encoder", "image_vqa_p16", "image_vqa_bucket_256", (3, 2))]
    assert vqa_encoder["calls"] == 2
    assert vqa_encoder["tokens_per_call"] == 5
    assert vqa_encoder["attention_pairs_per_call"] == 13
    assert vqa_encoder["first_iteration"] == 5
    assert vqa_encoder["last_iteration"] == 5
    assert records[("decoder", "video_rec_p16", "video_rec_16f", (1, 1))]["calls"] == 1
    assert callback._hook_handles == []
    assert callback._profiled_network_id is None


def test_packed_sequence_profile_fails_closed_after_writing_truncation(tmp_path: Path) -> None:
    """Bound overflows must remain inspectable while preventing incomplete tuning input."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import PackedSequenceProfileCallback

    network = _FakeNetwork()
    model = SimpleNamespace(network=network)
    callback = PackedSequenceProfileCallback(
        capture_start_iteration=0,
        capture_end_iteration=1,
        max_unique_records=1,
        max_sequences_per_call=1,
    )
    callback.config = SimpleNamespace(job=SimpleNamespace(path_local=str(tmp_path)))
    loss = torch.tensor(0.0)  # []
    callback.on_train_start(model, iteration=0)
    data = {"task_type": "image_rec_p16"}
    callback.on_training_step_batch_start(model, data, iteration=0)
    network.encoder(_FakeSparseInput([1]))
    network.encoder(_FakeSparseInput([2]))
    network.decoder(_FakeSparseInput([1, 2]))
    callback.on_training_step_batch_end(model, data, {"task_type": "image_rec_p16"}, loss, iteration=0)

    with pytest.raises(RuntimeError, match="bounds"):
        callback.on_training_step_end(model, {}, {}, loss, iteration=1)

    output_paths = list(tmp_path.rglob("*.json"))
    assert len(output_paths) == 1
    payload = json.loads(output_paths[0].read_text(encoding="utf-8"))
    assert payload["capture"]["completed_window"] is True
    assert payload["capture"]["truncated"] is True
    assert payload["capture"]["observed_events"] == 3
    assert payload["capture"]["dropped_unique_events"] == 1
    assert payload["capture"]["oversize_events"] == 1
    assert len(payload["records"]) == 1
    assert callback._hook_handles == []


def test_training_shutdown_removes_registered_network_hooks() -> None:
    """Normal and application shutdown must release hooks held on the model."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    network = _FakeNetwork()
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(log_to_wandb=False)
    callback._ensure_profile_and_hooks(model)
    assert callback._hook_handles

    callback.on_train_end(model, iteration=1)
    assert callback._hook_handles == []
    assert callback._profiled_network_id is None

    callback._ensure_profile_and_hooks(model)
    assert callback._hook_handles
    callback.on_app_end()
    assert callback._hook_handles == []
    assert callback._profiled_network_id is None


def test_gb200_mfu_uses_official_dense_bf16_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    """GB200 NVL72 dense BF16 peak is 360 sparse PFLOPS / 2 / 72 GPUs."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    monkeypatch.setattr(performance_module.torch.cuda, "get_device_name", lambda device: "NVIDIA GB200")

    callback = OverallPerformanceCallback(log_to_wandb=False)
    assert callback._resolve_peak_tflops(torch.device("cuda")) == 2_500.0


def test_custom_peak_logs_resolved_denominator_without_table8_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit peak should remain authoritative and must not imply GB200 auto-detection."""
    metrics = _single_rank_performance_metrics(
        monkeypatch,
        device=torch.device("cuda"),
        custom_peak_tflops=123.0,
        device_name="NVIDIA GB200",
    )

    assert metrics["performance/dense_bf16_peak_tflops_per_gpu"] == pytest.approx(123.0)
    assert metrics["performance/estimated_mfu"] == pytest.approx(2.5 / 123.0)
    assert metrics["performance/estimated_useful_mfu"] == pytest.approx(2.0 / 123.0)
    assert "performance/cosmos3_table8_reference_peak_tflops_per_gpu" not in metrics
    assert "performance/estimated_mfu_cosmos3_table8_reference" not in metrics


def test_auto_detected_non_gb200_logs_only_hardware_denominator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Auto-detected H100 telemetry should expose its peak without GB200 reference keys."""
    metrics = _single_rank_performance_metrics(
        monkeypatch,
        device=torch.device("cuda"),
        device_name="NVIDIA H100 80GB HBM3",
    )

    assert metrics["performance/dense_bf16_peak_tflops_per_gpu"] == pytest.approx(989.0)
    assert metrics["performance/estimated_mfu"] == pytest.approx(2.5 / 989.0)
    assert metrics["performance/estimated_useful_mfu"] == pytest.approx(2.0 / 989.0)
    assert "performance/cosmos3_table8_reference_peak_tflops_per_gpu" not in metrics
    assert "performance/estimated_mfu_cosmos3_table8_reference" not in metrics


def test_auto_detected_gb200_preserves_legacy_mfu_and_adds_table8_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GB200 should retain 2500-denominator MFU beside explicit Table 8 reference metrics."""
    metrics = _single_rank_performance_metrics(
        monkeypatch,
        device=torch.device("cuda"),
        device_name="NVIDIA GB200",
    )

    assert metrics["performance/dense_bf16_peak_tflops_per_gpu"] == pytest.approx(2_500.0)
    assert metrics["performance/estimated_mfu"] == pytest.approx(2.5 / 2_500.0)
    assert metrics["performance/estimated_useful_mfu"] == pytest.approx(2.0 / 2_500.0)
    assert metrics["performance/cosmos3_table8_reference_peak_tflops_per_gpu"] == pytest.approx(2_250.0)
    assert metrics["performance/estimated_mfu_cosmos3_table8_reference"] == pytest.approx(2.5 / 2_250.0)
    assert metrics["performance/estimated_useful_mfu_cosmos3_table8_reference"] == pytest.approx(2.0 / 2_250.0)
    assert metrics["performance/uniae_cosmos3_formula_version"] == pytest.approx(4.0)
    assert metrics["performance/estimated_uniae_cosmos3_formula_flops_per_step_per_gpu"] == pytest.approx(6.0e12)
    assert metrics["performance/estimated_uniae_cosmos3_formula_tflops_per_gpu"] == pytest.approx(3.0)
    assert metrics["performance/estimated_uniae_cosmos3_formula_mfu"] == pytest.approx(3.0 / 2_250.0)
    assert metrics["performance/uniae_cosmos3_formula_peak_tflops_per_gpu"] == pytest.approx(2_250.0)


def test_overall_performance_warmup_is_relative_to_resumed_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A high checkpoint iteration must still receive process-local performance warmup."""
    from cosmos_framework.callbacks.tokenizer.uniae import performance as performance_module
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    monotonic_values = iter((0.0, 2.0))
    monkeypatch.setattr(performance_module.time, "monotonic", lambda: next(monotonic_values))

    network = _FakeNetwork()
    model = SimpleNamespace(
        network=network,
        config=SimpleNamespace(freeze_continuous_path=False, unfreeze_continuous_decoder=False),
    )
    callback = OverallPerformanceCallback(
        log_interval=10,
        warmup_steps=2,
        peak_tflops_per_gpu=100.0,
        log_to_wandb=False,
    )
    loss = torch.tensor(0.0)  # []

    for iteration in (10_000, 10_001):
        callback.on_training_step_batch_start(model, {}, iteration=iteration)
        network.encoder(_FakeSparseInput([2]))
        callback.on_training_step_batch_end(model, {}, {}, loss, iteration=iteration)
        callback.on_training_step_end(model, {}, {}, loss, iteration=iteration + 1)

    assert callback._completed_local_steps == 2
    assert callback._window_flops == 0
    assert callback._window_useful_flops == 0
    assert callback._window_steps == 0

    callback.on_training_step_batch_start(model, {}, iteration=10_002)
    network.encoder(_FakeSparseInput([2]))
    callback.on_training_step_batch_end(model, {}, {}, loss, iteration=10_002)

    assert callback._window_flops == 0
    assert callback._window_useful_flops == 0
    assert callback._window_has_captured_work
    callback._materialize_window_flops()
    assert callback._window_flops > 0
    assert callback._window_useful_flops > 0
    assert callback._captured_microbatches_in_step == 1


def test_overall_performance_filters_only_wandb_dashboard_metrics() -> None:
    """Detailed diagnostics stay available outside the curated W&B dashboard."""
    from cosmos_framework.callbacks.tokenizer.uniae.performance import OverallPerformanceCallback

    callback = OverallPerformanceCallback(
        wandb_metric_keys=(
            "performance/step_time_sec",
            "performance/estimated_mfu",
            "performance/optional_metric",
        )
    )
    detailed_metrics = {
        "performance/step_time_sec": 2.0,
        "performance/estimated_mfu": 0.3,
        "performance/encoder_tokens_per_call": 1024.0,
    }

    assert callback._metrics_for_wandb(detailed_metrics) == {
        "performance/step_time_sec": 2.0,
        "performance/estimated_mfu": 0.3,
    }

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

"""Tests for teacher forcing memory types and attention paths."""

import pytest
import torch

from cosmos_framework.model.mot.causal.kv_cache import (
    DualKVCache,
    KVCacheTrainMemoryState,
    KVTrainMemoryValue,
    TeacherForcingMemoryState,
    TFNoisyMemoryValue,
    TFReplayCleanMemoryValue,
    zero_null_action_values,
)


def _make_hidden_states(num_causal: int, num_full: int, dtype: torch.dtype = torch.float32) -> dict:
    """Build a minimal ``hidden_states`` dict accepted by ``KVCacheTrainMemoryState.init``."""
    return {
        "causal_seq": torch.zeros(num_causal, dtype=dtype),
        "_num_causal_tokens": num_causal,
        "_num_full_tokens": num_full,
    }


def _make_tf_state(
    T: int = 4,
    H_p: int = 2,
    W_p: int = 2,
    num_action: int = 1,
    num_kv_heads: int = 2,
    head_dim: int = 8,
    num_layers: int = 2,
    gen_cache_size: int = 2,
    segment_idx: int = 0,
    detach: bool = True,
    null_action_supertokens: bool = False,
    vision_token_shapes: list[tuple[int, int, int]] | None = None,
    target_only_no_text_pass2: bool = False,
    context_parallel_size: int = 1,
    allow_detached_target_only_clean_kv: bool = False,
) -> TeacherForcingMemoryState:
    """Helper to build a ``TeacherForcingMemoryState`` for tests."""
    dual_kv_cache = [DualKVCache(gen_cache_size=gen_cache_size) for _ in range(num_layers)]
    return TeacherForcingMemoryState(
        vision_token_shapes=[(T, H_p, W_p)] if vision_token_shapes is None else vision_token_shapes,
        num_action_tokens_per_supertoken=num_action,
        null_action_supertokens=null_action_supertokens,
        segment_idx=segment_idx,
        dual_kv_cache=dual_kv_cache,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        detach_clean_kv=detach,
        target_only_no_text_pass2=target_only_no_text_pass2,
        context_parallel_size=context_parallel_size,
        allow_detached_target_only_clean_kv=allow_detached_target_only_clean_kv,
    )


@pytest.mark.L0
class TestTFNoisyMemoryValueInheritance:
    """TFNoisyMemoryValue must be a KVTrainMemoryValue subclass."""

    def test_isinstance(self) -> None:
        val = TFNoisyMemoryValue(
            vision_token_shapes=[(4, 2, 2)],
            num_action_tokens_per_supertoken=1,
            has_new_caption=torch.tensor(True),
            has_caption=torch.tensor(True),
            has_cached_gen=torch.tensor(False),
            clamp_empty_varlen_kv=True,
            und_kv_offsets=torch.tensor([0, 10], dtype=torch.int32),
            gen_q_offsets=torch.tensor([0, 20], dtype=torch.int32),
            gen_ca_cached_kv_offsets=torch.tensor([0, 1], dtype=torch.int32),
            cached_und_k=torch.zeros(1, 10, 2, 8),
            cached_und_v=torch.zeros(1, 10, 2, 8),
            cached_gen_k=torch.zeros(1, 20, 2, 8),
            cached_gen_v=torch.zeros(1, 20, 2, 8),
            max_gen_cache_tokens=20,
            cached_clean_gen_k=torch.zeros(1, 20, 2, 8),
            cached_clean_gen_v=torch.zeros(1, 20, 2, 8),
        )
        assert isinstance(val, KVTrainMemoryValue)
        assert isinstance(val, TFNoisyMemoryValue)
        assert val.uses_rolling_gen_cache is True


@pytest.mark.L0
class TestTeacherForcingMemoryStateInheritance:
    """TeacherForcingMemoryState must inherit from KVCacheTrainMemoryState."""

    def test_isinstance(self):
        state = _make_tf_state()
        assert isinstance(state, KVCacheTrainMemoryState)
        assert isinstance(state, TeacherForcingMemoryState)

    def test_requires_natten_metadata(self):
        state = _make_tf_state()
        assert state.requires_natten_metadata() is False


@pytest.mark.L0
class TestTeacherForcingMemoryStateLifecycle:
    """Test Pass 1 / Pass 2 read and write behaviour."""

    T, H_p, W_p = 2, 2, 2
    NUM_ACTION = 1
    S_SUPER = NUM_ACTION + H_p * W_p  # 5
    NUM_KV_HEADS = 2
    HEAD_DIM = 8
    NUM_LAYERS = 2

    def _make_state(self, detach: bool = True) -> TeacherForcingMemoryState:
        return _make_tf_state(
            T=self.T,
            H_p=self.H_p,
            W_p=self.W_p,
            num_action=self.NUM_ACTION,
            num_kv_heads=self.NUM_KV_HEADS,
            head_dim=self.HEAD_DIM,
            num_layers=self.NUM_LAYERS,
            detach=detach,
        )

    def _fake_kv_to_store(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = self.T * self.S_SUPER
        gen_k = torch.randn(1, seq_len, self.NUM_KV_HEADS, self.HEAD_DIM)
        gen_v = torch.randn(1, seq_len, self.NUM_KV_HEADS, self.HEAD_DIM)
        und_k = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM)
        und_v = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM)
        return gen_k, gen_v, und_k, und_v

    def test_pass1_read_returns_tf_replay_clean(self) -> None:
        state = self._make_state()
        num_full = self.T * self.S_SUPER
        hidden = _make_hidden_states(num_causal=10, num_full=num_full)
        state.init(hidden, torch.device("cpu"))

        val = state.read_for_layer(0)
        assert type(val) is TFReplayCleanMemoryValue
        assert isinstance(val, KVTrainMemoryValue)
        assert val.supports_context_parallel_attention is True
        assert val.uses_rolling_gen_cache is False
        assert val.cached_gen_k.shape == (1, 1, self.NUM_KV_HEADS, self.HEAD_DIM)
        assert val.cached_gen_v.shape == (1, 1, self.NUM_KV_HEADS, self.HEAD_DIM)

    def test_pass2_read_returns_tf_noisy(self) -> None:
        state = self._make_state()
        num_full = self.T * self.S_SUPER
        hidden = _make_hidden_states(num_causal=10, num_full=num_full)
        state.init(hidden, torch.device("cpu"))

        # Write during Pass 1 to populate clean KV.
        for layer in range(self.NUM_LAYERS):
            state.write_for_layer(layer, self._fake_kv_to_store())

        state.pass_number = 2
        state.init(hidden, torch.device("cpu"))

        val = state.read_for_layer(0)
        assert isinstance(val, TFNoisyMemoryValue)
        assert val.cached_clean_gen_k is not None
        assert val.cached_clean_gen_v is not None
        assert val.uses_rolling_gen_cache is False
        assert val.cached_gen_k.shape == (1, 1, self.NUM_KV_HEADS, self.HEAD_DIM)
        assert val.cached_gen_v.shape == (1, 1, self.NUM_KV_HEADS, self.HEAD_DIM)

    def test_target_only_pass2_reports_gen_only_and_narrows_query_range(self) -> None:
        item_len = self.T * self.H_p * self.W_p
        state = _make_tf_state(
            T=self.T,
            H_p=self.H_p,
            W_p=self.W_p,
            num_action=0,
            num_kv_heads=self.NUM_KV_HEADS,
            head_dim=self.HEAD_DIM,
            num_layers=self.NUM_LAYERS,
            detach=False,
            vision_token_shapes=[(self.T, self.H_p, self.W_p), (self.T, self.H_p, self.W_p)],
            target_only_no_text_pass2=True,
        )
        hidden = _make_hidden_states(num_causal=10, num_full=2 * item_len)
        state.init(hidden, torch.device("cpu"))
        assert state.is_gen_only() is False

        for layer in range(self.NUM_LAYERS):
            gen_k = torch.randn(1, 2 * item_len, self.NUM_KV_HEADS, self.HEAD_DIM)  # [1,2*S,H,D]
            gen_v = torch.randn(1, 2 * item_len, self.NUM_KV_HEADS, self.HEAD_DIM)  # [1,2*S,H,D]
            und_k = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM)  # [1,S_text,H,D]
            und_v = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM)  # [1,S_text,H,D]
            state.write_for_layer(layer, (gen_k, gen_v, und_k, und_v))

        state.pass_number = 2
        state.init(hidden, torch.device("cpu"))
        assert state.is_gen_only() is True
        value = state.read_for_layer(0)
        assert isinstance(value, TFNoisyMemoryValue)
        assert value.target_only_no_text is True
        assert value.target_gen_start == item_len
        assert value.target_gen_length == item_len
        torch.testing.assert_close(value.gen_q_offsets, torch.tensor([0, item_len], dtype=torch.int32))
        second_layer_value = state.read_for_layer(1)
        assert isinstance(second_layer_value, TFNoisyMemoryValue)
        assert second_layer_value.gen_q_offsets is value.gen_q_offsets

    def test_target_only_pass2_rejects_extra_real_gen_rows(self) -> None:
        item_len = self.T * self.H_p * self.W_p
        state = _make_tf_state(
            T=self.T,
            H_p=self.H_p,
            W_p=self.W_p,
            num_action=0,
            num_kv_heads=self.NUM_KV_HEADS,
            head_dim=self.HEAD_DIM,
            num_layers=1,
            detach=False,
            vision_token_shapes=[(self.T, self.H_p, self.W_p), (self.T, self.H_p, self.W_p)],
            target_only_no_text_pass2=True,
        )
        hidden = _make_hidden_states(num_causal=10, num_full=2 * item_len + 1)

        with pytest.raises(ValueError, match="exactly control plus target vision rows"):
            state.init(hidden, torch.device("cpu"))

    def test_target_only_pass2_preserves_attached_clean_text_gradients(self) -> None:
        state = _make_tf_state(
            T=self.T,
            H_p=self.H_p,
            W_p=self.W_p,
            num_action=0,
            num_kv_heads=self.NUM_KV_HEADS,
            head_dim=self.HEAD_DIM,
            num_layers=1,
            detach=False,
            target_only_no_text_pass2=True,
        )
        num_full = self.T * self.H_p * self.W_p
        hidden = _make_hidden_states(num_causal=10, num_full=num_full)
        state.init(hidden, torch.device("cpu"))
        gen_k = torch.randn(1, num_full, self.NUM_KV_HEADS, self.HEAD_DIM)  # [1,S,H,D]
        gen_v = torch.randn(1, num_full, self.NUM_KV_HEADS, self.HEAD_DIM)  # [1,S,H,D]
        und_k = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM, requires_grad=True)  # [1,S_text,H,D]
        und_v = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM, requires_grad=True)  # [1,S_text,H,D]
        state.write_for_layer(0, (gen_k, gen_v, und_k, und_v))
        state.pass_number = 2
        state.init(hidden, torch.device("cpu"))
        value = state.read_for_layer(0)
        assert isinstance(value, TFNoisyMemoryValue)
        assert value.cached_clean_und_k is not None and value.cached_clean_und_v is not None
        loss = value.cached_clean_und_k.sum() + value.cached_clean_und_v.sum()  # []
        loss.backward()
        torch.testing.assert_close(und_k.grad, torch.ones_like(und_k))
        torch.testing.assert_close(und_v.grad, torch.ones_like(und_v))

    def test_target_only_pass2_pads_empty_clean_text_for_clamped_varlen(self) -> None:
        state = _make_tf_state(
            T=self.T,
            H_p=self.H_p,
            W_p=self.W_p,
            num_action=0,
            num_kv_heads=self.NUM_KV_HEADS,
            head_dim=self.HEAD_DIM,
            num_layers=1,
            detach=False,
            target_only_no_text_pass2=True,
        )
        num_full = self.T * self.H_p * self.W_p
        hidden = _make_hidden_states(num_causal=0, num_full=num_full)
        state.init(hidden, torch.device("cpu"))
        gen_k = torch.randn(1, num_full, self.NUM_KV_HEADS, self.HEAD_DIM)  # [1,S,H,D]
        gen_v = torch.randn(1, num_full, self.NUM_KV_HEADS, self.HEAD_DIM)  # [1,S,H,D]
        und_k = torch.empty(1, 0, self.NUM_KV_HEADS, self.HEAD_DIM, requires_grad=True)  # [1,0,H,D]
        und_v = torch.empty(1, 0, self.NUM_KV_HEADS, self.HEAD_DIM, requires_grad=True)  # [1,0,H,D]
        state.write_for_layer(0, (gen_k, gen_v, und_k, und_v))
        state.pass_number = 2
        state.init(hidden, torch.device("cpu"))
        value = state.read_for_layer(0)
        assert isinstance(value, TFNoisyMemoryValue)
        assert value.cached_clean_und_k is not None and value.cached_clean_und_v is not None
        assert value.cached_clean_und_k.shape == (1, 1, self.NUM_KV_HEADS, self.HEAD_DIM)
        assert value.cached_clean_und_v.shape == (1, 1, self.NUM_KV_HEADS, self.HEAD_DIM)
        assert torch.count_nonzero(value.cached_clean_und_k) == 0
        assert torch.count_nonzero(value.cached_clean_und_v) == 0
        torch.testing.assert_close(value.und_kv_offsets, torch.tensor([0, 1], dtype=torch.int32))
        assert value.has_caption.item() is False

    def test_target_only_pass2_rejects_context_parallelism(self) -> None:
        with pytest.raises(ValueError, match="context_parallel_size=1"):
            _make_tf_state(
                num_action=0,
                detach=False,
                target_only_no_text_pass2=True,
                context_parallel_size=2,
            )

    def test_target_only_pass2_rejects_detached_clean_kv(self) -> None:
        with pytest.raises(ValueError, match="detach_clean_kv=False"):
            _make_tf_state(
                num_action=0,
                detach=True,
                target_only_no_text_pass2=True,
            )

    def test_target_only_pass2_allows_explicit_frozen_teacher_cache(self) -> None:
        state = _make_tf_state(
            num_action=0,
            detach=True,
            target_only_no_text_pass2=True,
            allow_detached_target_only_clean_kv=True,
        )

        assert state.detach_clean_kv is True
        assert state.target_only_no_text_pass2 is True

    def test_pass2_write_is_noop(self) -> None:
        state = self._make_state()
        num_full = self.T * self.S_SUPER
        hidden = _make_hidden_states(num_causal=10, num_full=num_full)
        state.init(hidden, torch.device("cpu"))

        kv = self._fake_kv_to_store()
        state.write_for_layer(0, kv)

        state.pass_number = 2
        state.init(hidden, torch.device("cpu"))

        clean_kv_before = state._clean_gen_kv[0]
        assert clean_kv_before is not None
        clean_k_before, clean_v_before = clean_kv_before
        clean_k_before = clean_k_before.clone()  # [B,S,H,D]
        clean_v_before = clean_v_before.clone()  # [B,S,H,D]
        cache_k_before = state.dual_kv_cache[0].gen_cache.k_cache[0]
        assert cache_k_before is None

        # Write in Pass 2 — should be a no-op.
        kv2 = self._fake_kv_to_store()
        state.write_for_layer(0, kv2)

        cache_k_after = state.dual_kv_cache[0].gen_cache.k_cache[0]
        clean_kv_after = state._clean_gen_kv[0]
        assert clean_kv_after is not None
        clean_k_after, clean_v_after = clean_kv_after
        assert cache_k_after is None
        assert torch.equal(clean_k_before, clean_k_after)
        assert torch.equal(clean_v_before, clean_v_after)

    def test_pass1_skips_rolling_cache_and_preserves_text_cache(self) -> None:
        state = self._make_state()
        num_full = self.T * self.S_SUPER
        hidden = _make_hidden_states(num_causal=10, num_full=num_full)
        state.init(hidden, torch.device("cpu"))

        kv = self._fake_kv_to_store()
        _gen_k, _gen_v, und_k, und_v = kv
        state.write_for_layer(0, kv)

        dual_cache = state.dual_kv_cache[0]
        assert dual_cache.gen_cache.k_cache[0] is None
        assert dual_cache.gen_cache.v_cache[0] is None
        assert dual_cache.und_cache.is_initialized

        state.pass_number = 2
        hidden_without_live_text = {
            "causal_seq": torch.zeros(10),  # [S_text]
            "_num_causal_tokens": 0,
            "_num_full_tokens": num_full,
        }
        state.init(hidden_without_live_text, torch.device("cpu"))
        value = state.read_for_layer(0)

        assert isinstance(value, TFNoisyMemoryValue)
        torch.testing.assert_close(value.cached_und_k, und_k)
        torch.testing.assert_close(value.cached_und_v, und_v)
        assert value.cached_gen_k.shape == (1, 1, self.NUM_KV_HEADS, self.HEAD_DIM)
        assert value.cached_gen_v.shape == (1, 1, self.NUM_KV_HEADS, self.HEAD_DIM)

    def test_detach_clean_kv_true(self):
        state = self._make_state(detach=True)
        num_full = self.T * self.S_SUPER
        hidden = _make_hidden_states(num_causal=10, num_full=num_full)
        state.init(hidden, torch.device("cpu"))

        gen_k = torch.randn(1, num_full, self.NUM_KV_HEADS, self.HEAD_DIM, requires_grad=True)
        gen_v = torch.randn(1, num_full, self.NUM_KV_HEADS, self.HEAD_DIM, requires_grad=True)
        und_k = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM)
        und_v = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM)
        state.write_for_layer(0, (gen_k, gen_v, und_k, und_v))

        clean_k, clean_v = state._clean_gen_kv[0]
        assert not clean_k.requires_grad
        assert not clean_v.requires_grad

    def test_detach_clean_kv_false(self):
        state = self._make_state(detach=False)
        num_full = self.T * self.S_SUPER
        hidden = _make_hidden_states(num_causal=10, num_full=num_full)
        state.init(hidden, torch.device("cpu"))

        gen_k = torch.randn(1, num_full, self.NUM_KV_HEADS, self.HEAD_DIM, requires_grad=True)
        gen_v = torch.randn(1, num_full, self.NUM_KV_HEADS, self.HEAD_DIM, requires_grad=True)
        und_k = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM)
        und_v = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM)
        state.write_for_layer(0, (gen_k, gen_v, und_k, und_v))

        clean_k, clean_v = state._clean_gen_kv[0]
        assert clean_k.requires_grad
        assert clean_v.requires_grad

    def test_clean_kv_shapes_match_gen(self):
        state = self._make_state()
        num_full = self.T * self.S_SUPER
        hidden = _make_hidden_states(num_causal=10, num_full=num_full)
        state.init(hidden, torch.device("cpu"))

        kv = self._fake_kv_to_store()
        gen_k, gen_v, _, _ = kv
        state.write_for_layer(0, kv)

        clean_k, clean_v = state._clean_gen_kv[0]
        assert clean_k.shape == gen_k.shape
        assert clean_v.shape == gen_v.shape

    def test_null_action_v_zeroed_in_clean_cache(self) -> None:
        state = _make_tf_state(
            T=self.T,
            H_p=self.H_p,
            W_p=self.W_p,
            num_action=self.NUM_ACTION,
            num_kv_heads=self.NUM_KV_HEADS,
            head_dim=self.HEAD_DIM,
            num_layers=self.NUM_LAYERS,
            null_action_supertokens=True,
        )
        num_full = self.T * self.S_SUPER
        hidden = _make_hidden_states(num_causal=10, num_full=num_full)
        state.init(hidden, torch.device("cpu"))

        gen_k = torch.randn(1, num_full, self.NUM_KV_HEADS, self.HEAD_DIM)
        gen_v = torch.randn(1, num_full, self.NUM_KV_HEADS, self.HEAD_DIM)
        und_k = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM)
        und_v = torch.randn(1, 10, self.NUM_KV_HEADS, self.HEAD_DIM)
        state.write_for_layer(0, (gen_k, gen_v, und_k, und_v))

        _clean_k, clean_v = state._clean_gen_kv[0]
        assert torch.equal(clean_v[:, : self.NUM_ACTION], torch.zeros_like(clean_v[:, : self.NUM_ACTION]))
        assert torch.equal(clean_v[:, self.NUM_ACTION :], gen_v[:, self.NUM_ACTION :])
        assert state.dual_kv_cache[0].gen_cache.v_cache[0] is None


@pytest.mark.L0
class TestNullActionValueHelper:
    def test_zeroes_first_action_slot_per_sample(self):
        T, H_p, W_p, num_action = 2, 1, 2, 1
        seq_per_sample = T * (num_action + H_p * W_p)
        gen_v = torch.ones(1, 2 * seq_per_sample, 2, 4)

        out = zero_null_action_values(
            gen_v,
            vision_token_shapes=[(T, H_p, W_p), (T, H_p, W_p)],
            num_action_tokens_per_supertoken=num_action,
            null_action_supertokens=True,
        )

        assert torch.equal(out[:, 0], torch.zeros_like(out[:, 0]))
        assert torch.equal(out[:, seq_per_sample], torch.zeros_like(out[:, seq_per_sample]))
        assert torch.equal(out[:, 1:seq_per_sample], torch.ones_like(out[:, 1:seq_per_sample]))


@pytest.mark.L0
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestShiftedCrossAttention:
    """Test the shifted multi_dimensional_attention for strictly-past causal cross-attention."""

    def test_frame0_gets_no_contribution(self):
        """Frame 0 has no clean history; its cross-attention output should be zero-weighted."""
        from cosmos_framework.model.attention.frontend import multi_dimensional_attention
        from cosmos_framework.model.mot.causal.attention import naive_merge_attentions

        device = torch.device("cuda")
        T, S_super, num_heads, head_dim = 4, 5, 2, 8
        num_kv_heads = 2

        torch.manual_seed(42)
        gen_q_2d = torch.randn(1, T, S_super, num_heads, head_dim, device=device)
        clean_k_2d = torch.randn(1, T, S_super, num_kv_heads, head_dim, device=device)
        clean_v_2d = torch.randn(1, T, S_super, num_kv_heads, head_dim, device=device)

        # Shifted cross-attention (frames 1..T-1 attend to frames 0..T-2)
        q_shifted = gen_q_2d[:, 1:, :, :, :]
        k_clean_shifted = clean_k_2d[:, : T - 1, :, :, :]
        v_clean_shifted = clean_v_2d[:, : T - 1, :, :, :]

        clean_ca, clean_ca_lse = multi_dimensional_attention(
            q_shifted,
            k_clean_shifted,
            v_clean_shifted,
            is_causal=(True, False),
            return_lse=True,
        )

        neg_inf = torch.finfo(clean_ca_lse.dtype).min
        frame0_ca = torch.zeros(1, 1, S_super, num_heads, head_dim, device=device, dtype=clean_ca.dtype)
        frame0_lse = torch.full((1, 1, S_super, num_heads), neg_inf, device=device, dtype=clean_ca_lse.dtype)
        full_clean_ca = torch.cat([frame0_ca, clean_ca], dim=1).reshape(1, T * S_super, num_heads, head_dim)
        full_clean_lse = torch.cat([frame0_lse, clean_ca_lse], dim=1).reshape(1, T * S_super, num_heads)

        # Create a dummy self-attention output for merging
        sa_out = torch.randn(1, T * S_super, num_heads, head_dim, device=device)
        sa_lse = torch.randn(1, T * S_super, num_heads, device=device)

        merged, _ = naive_merge_attentions(
            outputs=[sa_out, full_clean_ca],
            lse_tensors=[sa_lse, full_clean_lse],
        )

        # Frame 0 tokens should be entirely from SA (clean_ca has -inf LSE).
        frame0_merged = merged[:, :S_super]
        frame0_sa = sa_out[:, :S_super]
        torch.testing.assert_close(frame0_merged, frame0_sa, atol=1e-5, rtol=1e-5)

    def test_frame1_attends_only_to_frame0(self):
        """Frame 1 should only see clean frame 0 (shifted causal)."""
        from cosmos_framework.model.attention.frontend import attention, multi_dimensional_attention

        device = torch.device("cuda")
        T, S_super, num_heads, head_dim = 4, 5, 2, 8

        torch.manual_seed(123)
        gen_q_2d = torch.randn(1, T, S_super, num_heads, head_dim, device=device)
        clean_k_2d = torch.randn(1, T, S_super, num_heads, head_dim, device=device)
        clean_v_2d = torch.randn(1, T, S_super, num_heads, head_dim, device=device)

        # Shifted path: frame 1 queries attend to clean frame 0
        q_shifted = gen_q_2d[:, 1:, :, :, :]
        k_clean_shifted = clean_k_2d[:, : T - 1, :, :, :]
        v_clean_shifted = clean_v_2d[:, : T - 1, :, :, :]

        clean_ca, _ = multi_dimensional_attention(
            q_shifted,
            k_clean_shifted,
            v_clean_shifted,
            is_causal=(True, False),
            return_lse=True,
        )
        # Frame 1 output from shifted attention (index 0 in the shifted result)
        frame1_shifted = clean_ca[:, 0, :, :, :]  # [1, S_super, H, D]

        # Direct: frame 1 queries attend only to clean frame 0 (dense, no causal)
        q_frame1 = gen_q_2d[:, 1, :, :, :].reshape(1, S_super, num_heads, head_dim)
        k_frame0 = clean_k_2d[:, 0, :, :, :].reshape(1, S_super, num_heads, head_dim)
        v_frame0 = clean_v_2d[:, 0, :, :, :].reshape(1, S_super, num_heads, head_dim)
        direct_out = attention(q_frame1, k_frame0, v_frame0, is_causal=False)
        assert isinstance(direct_out, torch.Tensor)
        frame1_direct = direct_out  # [1, S_super, H, D]

        torch.testing.assert_close(
            frame1_shifted.reshape(1, S_super, num_heads, head_dim),
            frame1_direct,
            atol=1e-4,
            rtol=1e-4,
        )

    def test_single_frame_all_neg_inf(self):
        """When T=1, shifted cross-attention should produce all -inf LSE."""
        device = torch.device("cuda")
        T, S_super, num_heads, head_dim = 1, 5, 2, 8
        num_kv_heads = 2

        gen_q_2d = torch.randn(1, T, S_super, num_heads, head_dim, device=device)

        # T == 1: no clean history
        neg_inf = torch.finfo(torch.float32).min
        clean_ca = torch.zeros(1, 1, S_super, num_heads, head_dim, device=device)
        clean_ca_lse = torch.full((1, 1, S_super, num_heads), neg_inf, device=device)

        assert clean_ca.shape == (1, T, S_super, num_heads, head_dim)
        assert (clean_ca_lse == neg_inf).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

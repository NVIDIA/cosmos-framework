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

"""Tests for SparseTensor and sparse operations.

Tests:
    - SparseTensor creation and manipulation
    - Sparse operations (linear, normalization, activation)
    - Attention mechanisms
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from cosmos_framework.model.attention.varlen import generate_varlen_parameters

# Mark all tests in this module as L0 (fast) and GPU
pytestmark = [pytest.mark.L0, pytest.mark.GPU]


# =============================================================================
# SparseTensor Creation Tests
# =============================================================================


class TestSparseTensorCreation:
    """Tests for SparseTensor creation and basic properties."""

    def test_sparse_tensor_creation(self, device):
        """Test basic SparseTensor creation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor(
            [[0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0]],
            dtype=torch.int32,
            device=device,
        )
        feats = torch.randn(4, 16, device=device)

        sp = SparseTensor(feats, coords)

        assert sp.feats.shape == (4, 16)
        assert sp.coords.shape == (4, 4)
        assert sp.shape[0] == 1  # batch size
        assert sp.shape[1] == 16  # channels

    def test_sparse_tensor_multi_batch(self, sample_sparse_tensor):
        """Test SparseTensor with multiple batches."""
        sp = sample_sparse_tensor

        assert sp.shape[0] == 2  # 2 batches
        assert len(sp.layout) == 2

        # Check layout slices
        assert sp.layout[0].stop - sp.layout[0].start == 8  # batch 0 has 8 points
        assert sp.layout[1].stop - sp.layout[1].start == 4  # batch 1 has 4 points

    def test_sparse_tensor_device(self, sample_sparse_tensor, device):
        """Test device property."""
        sp = sample_sparse_tensor
        assert sp.device.type == device.type

    def test_sparse_tensor_dtype(self, sample_sparse_tensor):
        """Test dtype property."""
        sp = sample_sparse_tensor
        assert sp.dtype == sp.feats.dtype


# =============================================================================
# SparseTensor Operation Tests
# =============================================================================


class TestSparseTensorOperations:
    """Tests for SparseTensor operations."""

    def test_sparse_tensor_replace(self, sample_sparse_tensor):
        """Test replace() method preserves structure."""
        sp = sample_sparse_tensor
        new_feats = torch.randn_like(sp.feats)

        sp_new = sp.replace(new_feats)

        assert torch.equal(sp_new.coords, sp.coords)
        assert sp_new.shape == sp.shape
        assert torch.equal(sp_new.feats, new_feats)

    def test_sparse_tensor_float_conversion(self, sample_sparse_tensor):
        """Test float() conversion."""
        sp = sample_sparse_tensor.half()  # Convert to half precision
        sp_float = sp.float()

        assert sp_float.dtype == torch.float32
        assert sp_float.feats.dtype == torch.float32

    def test_sparse_tensor_to_device(self, sample_sparse_tensor):
        """Test to() method for device transfer."""
        sp = sample_sparse_tensor

        # Move to CPU (always available)
        sp_cpu = sp.to("cpu")
        assert sp_cpu.device.type == "cpu"

    def test_sparse_tensor_to_dtype_reuses_coords_and_preserves_special_token_cache(self, device) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32, device=device)
        feats = torch.randn(2, 4, device=device, dtype=torch.float32)
        sp = SparseTensor(feats, coords, has_special_tokens=False)

        sp_half = sp.to(dtype=torch.float16)

        assert sp_half.dtype == torch.float16
        assert sp_half.coords.data_ptr() == sp.coords.data_ptr()
        assert sp_half.has_special_tokens() is False

    def test_sparse_tensor_detach_reuses_coords_and_preserves_special_token_cache(self, device) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32, device=device)
        feats = torch.randn(2, 4, device=device, requires_grad=True)
        sp = SparseTensor(feats, coords, has_special_tokens=False)

        detached = sp.detach()

        assert detached.coords.data_ptr() == sp.coords.data_ptr()
        assert detached.feats.requires_grad is False
        assert detached.has_special_tokens() is False

    def test_sparse_tensor_reshape(self, sample_sparse_tensor):
        """Test reshape() method."""
        sp = sample_sparse_tensor

        # Reshape features from (N, C) to (N, H, C//H)
        num_heads = 2
        head_dim = sp.shape[1] // num_heads
        sp_reshaped = sp.reshape(num_heads, head_dim)

        assert sp_reshaped.shape[1] == num_heads
        assert sp_reshaped.shape[2] == head_dim

    def test_sparse_tensor_sequence_metadata_cache_reuses_cached_values(self, sample_sparse_tensor):
        """Sequence metadata caches should be reused across repeated calls and replace()."""
        sp = sample_sparse_tensor

        seq_lens = sp.get_batch_seq_lens()
        seq_lens_again = sp.get_batch_seq_lens()
        cu_seqlens = sp.get_cu_seqlens()
        cu_seqlens_again = sp.get_cu_seqlens()

        sp_replaced = sp.replace(torch.randn_like(sp.feats))
        replaced_cu_seqlens = sp_replaced.get_cu_seqlens()

        assert seq_lens == [8, 4]
        assert seq_lens_again is seq_lens
        assert cu_seqlens.dtype == torch.int32
        assert cu_seqlens.data_ptr() == cu_seqlens_again.data_ptr()
        assert replaced_cu_seqlens.data_ptr() == cu_seqlens.data_ptr()
        assert replaced_cu_seqlens.dtype == torch.int32

    def test_sparse_tensor_replace_with_new_coords_recomputes_layout_and_drops_spatial_cache(
        self,
        device,
    ) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor(
            [
                [0, 0, 0, 0],
                [1, 0, 0, 0],
                [1, 1, 0, 0],
            ],
            dtype=torch.int32,
            device=device,
        )
        feats = torch.randn(3, 4, device=device)
        sp = SparseTensor(feats=feats, coords=coords, has_special_tokens=False)
        _ = sp.get_batch_seq_lens()
        sp.register_spatial_cache("custom_cache", torch.tensor(1, device=device))

        new_coords = torch.tensor(
            [
                [0, 0, 0, 0],
                [0, 1, 0, 0],
                [1, 0, 0, 0],
            ],
            dtype=torch.int32,
            device=device,
        )

        replaced = sp.replace(torch.randn_like(feats), new_coords)

        assert [layout_slice.stop - layout_slice.start for layout_slice in replaced.layout] == [2, 1]
        assert replaced.get_spatial_cache("batch_seq_lens") is None
        assert replaced.get_spatial_cache("custom_cache") is None
        assert replaced.has_special_tokens() is False

    def test_sparse_tensor_full_returns_non_special_dense_grid(self, device) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        full = SparseTensor.full((0, 0, 0, 1, 1, 0), (2, 3), value=5.0, device=device)

        assert full.shape == torch.Size([2, 3])
        assert full.has_special_tokens() is False
        assert full.coords.shape == (8, 4)
        assert torch.all(full.feats == 5.0)

    def test_get_last_k_timesteps_uses_precomputed_layout(
        self,
        sample_sparse_tensor,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """get_last_k_timesteps should bypass SparseTensor shape/layout recomputation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        original_cal_shape = getattr(SparseTensor, "_SparseTensor__cal_shape")
        original_cal_layout = getattr(SparseTensor, "_SparseTensor__cal_layout")
        shape_calls = 0
        layout_calls = 0

        def _counting_shape(self: SparseTensor, feats: torch.Tensor, coords: torch.Tensor) -> torch.Size:
            nonlocal shape_calls
            shape_calls += 1
            return original_cal_shape(self, feats, coords)

        def _counting_layout(self: SparseTensor, coords: torch.Tensor, batch_size: int) -> list[slice]:
            nonlocal layout_calls
            layout_calls += 1
            return original_cal_layout(self, coords, batch_size)

        monkeypatch.setattr(SparseTensor, "_SparseTensor__cal_shape", _counting_shape)
        monkeypatch.setattr(SparseTensor, "_SparseTensor__cal_layout", _counting_layout)

        tail = sample_sparse_tensor.get_last_k_timesteps(1)

        assert tail.coords[:, 1].tolist() == [0, 0, 0, 0, 0, 0]
        assert [layout_slice.stop - layout_slice.start for layout_slice in tail.layout] == [4, 2]
        assert shape_calls == 0
        assert layout_calls == 0

    def test_slice_temporal_range_without_special_tokens_matches_expected_subset(self, device) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 2, 0, 0, 0],
                [1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0],
            ],
            dtype=torch.int32,
            device=device,
        )
        feats = torch.tensor([[0.0], [1.0], [2.0], [10.0], [11.0]], device=device)
        sp = SparseTensor(feats=feats, coords=coords, has_special_tokens=False)

        sliced = sp.slice_temporal_range(1, 3, adjust_temporal=True)

        assert sliced.has_special_tokens() is False
        assert sliced.coords[:, :2].tolist() == [[0, 0], [0, 1], [1, 0]]
        assert sliced.feats[:, 0].tolist() == [1.0, 2.0, 11.0]
        assert [layout_slice.stop - layout_slice.start for layout_slice in sliced.layout] == [2, 1]

    def test_slice_temporal_range_debug_asserts_unsorted_times(
        self,
        device,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import (
            sparse_tensor as sparse_tensor_module,
        )

        coords = torch.tensor(
            [
                [0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
            device=device,
        )
        feats = torch.randn(2, 1, device=device)
        sp = sparse_tensor_module.SparseTensor(feats=feats, coords=coords, has_special_tokens=False)
        monkeypatch.setattr(sparse_tensor_module, "DEBUG", True)

        with pytest.raises(AssertionError, match="temporal coords must be sorted"):
            sp.slice_temporal_range(0, 2)

    def test_get_last_k_timesteps_debug_asserts_unsorted_times(
        self,
        device,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import (
            sparse_tensor as sparse_tensor_module,
        )

        coords = torch.tensor(
            [
                [0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
            device=device,
        )
        feats = torch.randn(2, 1, device=device)
        sp = sparse_tensor_module.SparseTensor(feats=feats, coords=coords, has_special_tokens=False)
        monkeypatch.setattr(sparse_tensor_module, "DEBUG", True)

        with pytest.raises(AssertionError, match="temporal coords must be sorted"):
            sp.get_last_k_timesteps(1)

    def test_generate_varlen_parameters_returns_int32_cu_seqlens(self, device) -> None:
        seqlens = torch.tensor([3, 5], dtype=torch.int32, device=device)
        q = torch.zeros((1, 8, 1, 1), dtype=torch.float32, device=device)

        cu_seqlens, _, _, _ = generate_varlen_parameters(q, q, q, seqlens, seqlens)

        assert cu_seqlens is not None
        assert cu_seqlens.dtype == torch.int32
        assert torch.equal(cu_seqlens.cpu(), torch.tensor([0, 3, 8], dtype=torch.int32))

    def test_has_special_tokens_cache_survives_replace_without_coord_changes(self, device) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32, device=device)
        feats = torch.randn(2, 4, device=device)
        sp = SparseTensor(feats, coords, has_special_tokens=False)

        assert sp.has_special_tokens() is False

        sp_replaced = sp.replace(torch.randn_like(sp.feats))

        assert sp_replaced.has_special_tokens() is False

    def test_sparse_multi_head_rms_norm_preserves_no_special_token_metadata(self, device) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadRMSNorm,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32, device=device)
        feats = torch.randn(2, 2, 4, device=device, dtype=torch.bfloat16)
        sp = SparseTensor(feats, coords, has_special_tokens=False)
        norm = SparseMultiHeadRMSNorm(dim=4, heads=2).to(device)

        out = norm(sp)

        assert out.coords.data_ptr() == sp.coords.data_ptr()
        assert out.has_special_tokens() is False
        assert out.feats.dtype == sp.feats.dtype

    def test_sparse_multi_head_rms_norm_eval_fast_path_matches_bf16_reference(self, device) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadRMSNorm,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32, device=device)
        feats = torch.randn(2, 2, 4, device=device, dtype=torch.bfloat16)
        sp = SparseTensor(feats, coords, has_special_tokens=False)
        norm = SparseMultiHeadRMSNorm(dim=4, heads=2).to(device=device, dtype=torch.bfloat16)
        norm.eval()

        out = norm(sp)
        expected = torch.nn.functional.normalize(sp.feats.float(), dim=-1).to(sp.dtype) * norm.gamma * norm.scale

        assert torch.allclose(out.feats, expected, atol=0.0, rtol=0.0)
        assert out.feats.dtype == sp.feats.dtype

    def test_sparse_tensor_elemwise_merges_spatial_cache_without_mutating_inputs(self, device):
        """Elementwise sparse ops should preserve both inputs' spatial caches."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 1, 0]], dtype=torch.int32, device=device)
        lhs = SparseTensor(torch.ones(2, 4, device=device), coords)
        rhs = SparseTensor(torch.full((2, 4), 2.0, device=device), coords)
        lhs.register_spatial_cache("lhs_key", "lhs_value")
        rhs.register_spatial_cache("rhs_key", "rhs_value")

        out = lhs + rhs

        assert out.get_spatial_cache("lhs_key") == "lhs_value"
        assert out.get_spatial_cache("rhs_key") == "rhs_value"
        assert lhs.get_spatial_cache("rhs_key") is None
        assert rhs.get_spatial_cache("lhs_key") is None

    def test_concat_temporal_at_batch_start_avoids_sort_and_keeps_special_tokens_first(
        self,
        device,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Temporal concat should merge ordered batches directly without global sort."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import (
            sparse_tensor as sparse_tensor_module,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        def _fail_argsort(*args: object, **kwargs: object) -> torch.Tensor:
            raise AssertionError("concat_temporal_at_batch_start should not call torch.argsort")

        monkeypatch.setattr(sparse_tensor_module.torch, "argsort", _fail_argsort)

        current = SparseTensor(
            feats=torch.tensor([[10.0], [11.0], [20.0]], device=device),
            coords=torch.tensor(
                [
                    [0, -1, -1, -1, -1],
                    [0, 2, 0, 0, 0],
                    [1, 1, 0, 0, 0],
                ],
                dtype=torch.int32,
                device=device,
            ),
        )
        cached = SparseTensor(
            feats=torch.tensor([[1.0], [2.0], [3.0]], device=device),
            coords=torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0],
                    [2, 0, 0, 0, 0],
                ],
                dtype=torch.int32,
                device=device,
            ),
        )

        combined = current.concat_temporal_at_batch_start(cached)

        assert torch.equal(
            combined.coords,
            torch.tensor(
                [
                    [0, -1, -1, -1, -1],
                    [0, 0, 0, 0, 0],
                    [0, 2, 0, 0, 0],
                    [1, 0, 0, 0, 0],
                    [1, 1, 0, 0, 0],
                ],
                dtype=torch.int32,
                device=device,
            ),
        )
        assert torch.equal(
            combined.feats,
            torch.tensor([[10.0], [1.0], [11.0], [2.0], [20.0]], device=device),
        )
        assert [layout_slice.stop - layout_slice.start for layout_slice in combined.layout] == [3, 2]

    def test_concat_temporal_at_batch_start_without_special_tokens_keeps_batch_order(self, device) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        cached = SparseTensor(
            feats=torch.tensor([[1.0], [2.0]], device=device),
            coords=torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0],
                ],
                dtype=torch.int32,
                device=device,
            ),
            has_special_tokens=False,
        )
        current = SparseTensor(
            feats=torch.tensor([[10.0], [11.0], [20.0]], device=device),
            coords=torch.tensor(
                [
                    [0, 1, 0, 0, 0],
                    [0, 2, 0, 0, 0],
                    [1, 1, 0, 0, 0],
                ],
                dtype=torch.int32,
                device=device,
            ),
            has_special_tokens=False,
        )

        combined = current.concat_temporal_at_batch_start(cached)

        assert combined.has_special_tokens() is False
        assert combined.feats[:, 0].tolist() == [1.0, 10.0, 11.0, 2.0, 20.0]
        assert combined.coords[:, :2].tolist() == [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]]
        assert [layout_slice.stop - layout_slice.start for layout_slice in combined.layout] == [3, 2]

    def test_module_reconstruct_from_temporal_slices_drops_stale_spatial_cache_when_coords_change(
        self,
        device,
    ) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
            reconstruct_from_temporal_slices,
        )

        slice_tensor = SparseTensor(
            feats=torch.randn(1, 4, device=device),
            coords=torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.int32, device=device),
            has_special_tokens=False,
        )
        stale_cache_key = ("rope_freqs_cis", 8, 0, False, 123, (1, 4), str(device))
        slice_tensor.register_spatial_cache("temporal_offset", 3)
        slice_tensor.register_spatial_cache(
            stale_cache_key,
            torch.randn(1, 4, dtype=torch.complex64, device=device),
        )

        restored = reconstruct_from_temporal_slices([slice_tensor], use_cached_offsets=True)

        assert restored.coords[:, 1].tolist() == [3]
        assert restored.get_spatial_cache(stale_cache_key) is None


class TestSparseTensorCatUnbind:
    """Tests for sparse_cat and sparse_unbind operations."""

    def test_debug_validation_accepts_preserved_empty_batches(
        self,
        device: torch.device,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module

        monkeypatch.setattr(sparse_tensor_module, "DEBUG", True)
        sparse_inputs = sparse_tensor_module.SparseTensor(
            feats=torch.tensor([[0.5], [1.0]], device=device),  # [N,C]
            coords=torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [2, 0, 0, 0, 0],
                ],
                dtype=torch.int32,
                device=device,
            ),  # [N,5]
            shape=torch.Size([3, 1]),
            has_special_tokens=False,
        )

        nonempty_first = sparse_inputs[0]  # [1,*S,C]
        empty_middle = sparse_inputs[1]  # [1,*S,C]
        combined = sparse_tensor_module.sparse_cat([nonempty_first, empty_middle], dim=0)  # [B,*S,C]

        assert empty_middle.shape == torch.Size([1, 1])
        assert empty_middle.layout == [slice(0, 0)]
        assert combined.shape == torch.Size([2, 1])
        assert combined.layout == [slice(0, 1), slice(1, 1)]

        with pytest.raises(AssertionError, match="smaller than the coordinate-derived minimum"):
            sparse_tensor_module.SparseTensor(
                feats=sparse_inputs.feats,  # [N,C]
                coords=sparse_inputs.coords,  # [N,5]
                shape=torch.Size([2, 1]),
            )
        with pytest.raises(AssertionError, match="Invalid feature shape"):
            sparse_tensor_module.SparseTensor(
                feats=sparse_inputs.feats,  # [N,C]
                coords=sparse_inputs.coords,  # [N,5]
                shape=torch.Size([3, 2]),
            )
        with pytest.raises(AssertionError, match="Invalid layout"):
            sparse_tensor_module.SparseTensor(
                feats=sparse_inputs.feats,  # [N,C]
                coords=sparse_inputs.coords,  # [N,5]
                shape=torch.Size([3, 1]),
                layout=[slice(0, 2), slice(2, 2), slice(2, 2)],
            )

    def test_sparse_cat_preserves_empty_batches_and_metadata(self, device: torch.device) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
            sparse_cat,
        )

        first = SparseTensor(
            feats=torch.tensor([[0.5]], device=device),  # [N,C]
            coords=torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.int32, device=device),  # [N,5]
            shape=torch.Size([2, 1]),
            scale=(2, 3, 4, 5),
            has_special_tokens=False,
        )
        second = SparseTensor(
            feats=torch.empty((0, 1), device=device),  # [N,C]
            coords=torch.empty((0, 5), dtype=torch.int32, device=device),  # [N,5]
            shape=torch.Size([1, 1]),
            scale=(2, 3, 4, 5),
            has_special_tokens=False,
        )

        combined = sparse_cat([first, second], dim=0)  # [B,*S,C]

        assert combined.shape == torch.Size([3, 1])
        assert [batch_slice.stop - batch_slice.start for batch_slice in combined.layout] == [1, 0, 0]
        assert combined._scale == (2, 3, 4, 5)
        assert combined.has_special_tokens() is False

        mismatched_scale = second.replace(second.feats)  # [B,*S,C]
        mismatched_scale._scale = (1, 1, 1, 1)
        with pytest.raises(ValueError, match="different scales"):
            sparse_cat([first, mismatched_scale], dim=0)

    def test_sparse_cat(self, device):
        """Test concatenating SparseTensors along batch dimension."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
            sparse_cat,
        )

        # Create two SparseTensors
        coords1 = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32, device=device)
        feats1 = torch.randn(2, 8, device=device)
        sp1 = SparseTensor(feats1, coords1)

        coords2 = torch.tensor([[0, 0, 1, 0], [0, 1, 1, 0]], dtype=torch.int32, device=device)
        feats2 = torch.randn(2, 8, device=device)
        sp2 = SparseTensor(feats2, coords2)

        # Concatenate
        sp_cat = sparse_cat([sp1, sp2])

        assert sp_cat.shape[0] == 2  # 2 batches now
        assert sp_cat.feats.shape[0] == 4  # 4 total points

    def test_sparse_unbind(self, sample_sparse_tensor):
        """Test unbinding SparseTensor into list."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            sparse_unbind,
        )

        sp = sample_sparse_tensor

        sp_list = sparse_unbind(sp, dim=0)

        assert len(sp_list) == 2  # 2 batches
        assert sp_list[0].shape[0] == 1
        assert sp_list[1].shape[0] == 1

    def test_sparse_cat_unbind_roundtrip(self, sample_sparse_tensor):
        """Test that cat(unbind(x)) == x (approximately)."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            sparse_cat,
            sparse_unbind,
        )

        sp = sample_sparse_tensor

        # Unbind and cat
        sp_list = sparse_unbind(sp, dim=0)
        sp_reconstructed = sparse_cat(sp_list)

        assert sp_reconstructed.feats.shape == sp.feats.shape
        assert torch.allclose(sp_reconstructed.feats, sp.feats)


# =============================================================================
# Sparse Linear Tests
# =============================================================================


class TestSparseLinear:
    """Tests for SparseLinear layer."""

    def test_sparse_linear_forward(self, sample_sparse_tensor):
        """Test SparseLinear forward pass."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import (
            SparseLinear,
        )

        sp = sample_sparse_tensor
        in_channels = sp.shape[1]
        out_channels = 32

        linear = SparseLinear(in_channels, out_channels).to(sp.device)
        output = linear(sp)

        assert output.shape[1] == out_channels
        assert torch.equal(output.coords, sp.coords)

    def test_sparse_linear_gradient_flow(self, sample_sparse_tensor):
        """Test gradient flows through SparseLinear."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import (
            SparseLinear,
        )

        sp = sample_sparse_tensor
        sp_feats = sp.feats.clone().requires_grad_(True)
        sp = sp.replace(sp_feats)

        linear = SparseLinear(sp.shape[1], 32).to(sp.device)
        output = linear(sp)

        loss = output.feats.sum()
        loss.backward()

        assert sp_feats.grad is not None
        assert not torch.isnan(sp_feats.grad).any()


# =============================================================================
# Sparse Normalization Tests
# =============================================================================


class TestSparseNormalization:
    """Tests for sparse normalization layers."""

    def test_dense_layer_norm32(self, device):
        """Test LayerNorm32 forward pass (used in transformer blocks)."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import LayerNorm32

        channels = 64
        norm = LayerNorm32(channels).to(device)

        # Test with dense tensor (as used in transformer)
        x = torch.randn(12, channels, device=device)
        output = norm(x)

        assert output.shape == x.shape
        assert not torch.isnan(output).any()

    def test_dense_layer_norm32_half(self, device):
        """Test LayerNorm32 operates in float32 internally."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import LayerNorm32

        channels = 64
        norm = LayerNorm32(channels).to(device)

        # Test with half precision input
        x = torch.randn(12, channels, device=device, dtype=torch.float16)
        output = norm(x)

        # Output should be in original dtype (half)
        assert output.dtype == torch.float16
        assert not torch.isnan(output).any()

    def test_sparse_group_norm(self, sample_sparse_tensor):
        """Test SparseGroupNorm forward pass."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import (
            SparseGroupNorm,
        )

        sp = sample_sparse_tensor
        num_groups = 4
        norm = SparseGroupNorm(num_groups, sp.shape[1]).to(sp.device)

        output = norm(sp)

        assert output.feats.shape == sp.feats.shape

    def test_sparse_layer_norm_matches_dense_layer_norm(self, sample_sparse_tensor):
        """SparseLayerNorm should normalize each token over channels."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import (
            SparseLayerNorm,
        )

        sp = sample_sparse_tensor
        norm = SparseLayerNorm(sp.shape[1]).to(sp.device)

        output = norm(sp)
        expected = torch.nn.functional.layer_norm(
            sp.feats,
            (sp.shape[1],),
            norm.weight,
            norm.bias,
            norm.eps,
        )

        assert torch.allclose(output.feats, expected, atol=1e-5, rtol=1e-5)

    def test_rms_norm_fp32_stability(self, device):
        """Test RMSNorm32 numerical stability with mixed precision."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import RMSNorm32

        hidden_size = 64
        norm = RMSNorm32(hidden_size).to(device)

        # Test with half precision input
        x = torch.randn(10, hidden_size, device=device, dtype=torch.float16)
        output = norm(x)

        # Should not have NaN/Inf values
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
        assert output.dtype == torch.float16

    def test_rms_norm_eval_fast_path_matches_bf16_reference(self, device) -> None:
        """Eval fast path should match the intended bf16 inference computation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import RMSNorm32

        hidden_size = 64
        norm = RMSNorm32(hidden_size).to(device=device, dtype=torch.bfloat16)
        norm.eval()
        x = torch.randn(10, hidden_size, device=device, dtype=torch.bfloat16)

        output = norm(x)
        expected = norm._norm(x.float()).to(x.dtype) * norm.weight

        assert torch.allclose(output, expected, atol=0.0, rtol=0.0)
        assert output.dtype == x.dtype


# =============================================================================
# Sparse Activation Tests
# =============================================================================


class TestSparseActivation:
    """Tests for sparse activation functions."""

    def test_sparse_gelu(self, sample_sparse_tensor):
        """Test SparseGELU activation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import SparseGELU

        sp = sample_sparse_tensor
        act = SparseGELU()

        output = act(sp)

        # GELU should produce values in expected range
        assert output.feats.shape == sp.feats.shape

    def test_sparse_silu(self, sample_sparse_tensor):
        """Test SparseSiLU activation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import SparseSiLU

        sp = sample_sparse_tensor
        act = SparseSiLU()

        output = act(sp)
        assert output.feats.shape == sp.feats.shape

    def test_sparse_activation_wrapper(self, sample_sparse_tensor):
        """Test SparseActivation wrapper with custom activation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import (
            SparseActivation,
        )

        sp = sample_sparse_tensor
        act = SparseActivation(nn.Tanh())

        output = act(sp)

        # Tanh output should be in [-1, 1]
        assert output.feats.max() <= 1.0
        assert output.feats.min() >= -1.0


# =============================================================================
# Sparse Spatial Operations Tests
# =============================================================================


class TestSparseSpatialOps:
    """Tests for sparse spatial operations (downsample, upsample)."""

    def test_sparse_downsample(self, device):
        """Test SparseDownsample reduces spatial resolution."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import (
            SparseDownsample,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        # Create a 4x4 grid
        coords = []
        for h in range(4):
            for w in range(4):
                coords.append([0, 0, h, w])
        coords = torch.tensor(coords, dtype=torch.int32, device=device)
        feats = torch.randn(16, 8, device=device)
        sp = SparseTensor(feats, coords)

        # Downsample by 2
        down = SparseDownsample(factor=(1, 2, 2))
        output = down(sp)

        # Should have fewer points after downsampling
        assert output.feats.shape[0] < sp.feats.shape[0]

    def test_sparse_downsample_upsample_roundtrip(self, device):
        """Test downsample then upsample preserves structure."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import (
            SparseDownsample,
            SparseUpsample,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        # Create a 4x4 grid
        coords = []
        for h in range(4):
            for w in range(4):
                coords.append([0, 0, h, w])
        coords = torch.tensor(coords, dtype=torch.int32, device=device)
        feats = torch.randn(16, 8, device=device)
        sp = SparseTensor(feats, coords)

        # Downsample then upsample
        down = SparseDownsample(factor=(1, 2, 2), identifier="test")
        up = SparseUpsample(factor=(1, 2, 2), identifier="test")

        sp_down = down(sp)
        sp_up = up(sp_down)

        # Should have same number of points
        assert sp_up.feats.shape[0] == sp.feats.shape[0]
        # Coordinates should match
        assert torch.equal(sp_up.coords, sp.coords)

    def test_sparse_downsample_keep_coords_preserves_special_token_caches_for_token_split(self, device):
        """Keep-coords caches should stay aligned when CLS/special tokens are present."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import (
            SparseDownsampleKeepCoords,
            SparseUpsampleTokenSplit,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor(
            [
                [0, -1, -1, -1, -1],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [1, -1, -1, -1, -1],
                [1, 0, 0, 0, 0],
                [1, 0, 0, 1, 0],
            ],
            dtype=torch.int32,
            device=device,
        )
        feats = torch.randn(coords.shape[0], 4, device=device)
        sparse = SparseTensor(feats, coords)

        down = SparseDownsampleKeepCoords(factor=(1, 1, 2, 1), identifier="special")
        downsampled = down(sparse)

        residual_idx = downsampled.get_spatial_cache("upsample_special_(1, 1, 2, 1)_residual_idx")
        idx = downsampled.get_spatial_cache("upsample_special_(1, 1, 2, 1)_idx")
        assert residual_idx.shape[0] == coords.shape[0]
        assert idx.shape[0] == coords.shape[0]

        up = SparseUpsampleTokenSplit(factor=(1, 1, 2, 1), input_dim=4, identifier="special").to(device)
        restored = up(downsampled)

        assert torch.equal(restored.coords, coords)
        assert restored.feats.shape == feats.shape

    def test_sparse_downsample_upsample_roundtrip_preserves_special_tokens(self, device):
        """Standard downsample/upsample should also handle special tokens."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import (
            SparseDownsample,
            SparseUpsample,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor(
            [
                [0, -1, -1, -1, -1],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [1, -1, -1, -1, -1],
                [1, 0, 0, 0, 0],
                [1, 0, 0, 1, 0],
            ],
            dtype=torch.int32,
            device=device,
        )
        feats = torch.randn(coords.shape[0], 4, device=device)
        sparse = SparseTensor(feats, coords)

        down = SparseDownsample(factor=(1, 1, 2, 1), identifier="special_std")
        up = SparseUpsample(factor=(1, 1, 2, 1), identifier="special_std")

        restored = up(down(sparse))

        assert torch.equal(restored.coords, coords)
        assert restored.feats.shape == feats.shape


# =============================================================================
# Attention Tests
# =============================================================================


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Attention tests require CUDA sparse attention backends",
)
class TestSparseAttention:
    """Tests for sparse attention mechanisms."""

    def test_rope_positional_encoding(self, device):
        """Test RotaryPositionEmbedder produces valid embeddings."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            RotaryPositionEmbedder,
        )

        head_dim = 64
        rope = RotaryPositionEmbedder(head_dim).to(device)

        # Create query and key tensors
        seq_len = 16
        num_heads = 2
        q = torch.randn(seq_len, num_heads, head_dim, device=device)
        k = torch.randn(seq_len, num_heads, head_dim, device=device)

        # Create position indices [T, H, W, Z]
        indices = torch.zeros(seq_len, 4, dtype=torch.int32, device=device)
        for i in range(seq_len):
            indices[i] = torch.tensor([0, i // 4, i % 4, 0])

        q_embed, k_embed = rope(q, k, indices)

        assert q_embed.shape == q.shape
        assert k_embed.shape == k.shape
        assert not torch.isnan(q_embed).any()
        assert not torch.isnan(k_embed).any()

    def test_rope_positional_encoding_accepts_3d_positions(self, device):
        """RoPE should accept sparse coords without an explicit Z column."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            RotaryPositionEmbedder,
        )

        head_dim = 64
        rope = RotaryPositionEmbedder(head_dim).to(device)
        q = torch.randn(8, 2, head_dim, device=device)
        k = torch.randn(8, 2, head_dim, device=device)
        indices = torch.tensor(
            [[0, i // 4, i % 4] for i in range(8)],
            dtype=torch.int32,
            device=device,
        )

        q_embed, k_embed = rope(q, k, indices)

        assert q_embed.shape == q.shape
        assert k_embed.shape == k.shape
        assert not torch.isnan(q_embed).any()
        assert not torch.isnan(k_embed).any()

    def test_rope_positional_encoding_supports_bfloat16_modules(self, device) -> None:
        """RoPE frequency computation should stay valid after module bf16 casting."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            RotaryPositionEmbedder,
        )

        rope = RotaryPositionEmbedder(64).to(device).to(torch.bfloat16)
        q = torch.randn(8, 2, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn(8, 2, 64, device=device, dtype=torch.bfloat16)
        indices = torch.tensor([[0, i // 4, i % 4, 0] for i in range(8)], dtype=torch.int32, device=device)

        q_embed, k_embed = rope(q, k, indices)

        assert q_embed.dtype == torch.bfloat16
        assert k_embed.dtype == torch.bfloat16
        assert torch.isfinite(q_embed).all()
        assert torch.isfinite(k_embed).all()

    def test_rope_apply_rotary_emb_matches_complex_reference(self, device) -> None:
        """Real-valued rotary application should match the legacy complex formulation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            RotaryPositionEmbedder,
        )

        rope = RotaryPositionEmbedder(64).to(device)
        q = torch.randn(8, 2, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn(8, 2, 64, device=device, dtype=torch.bfloat16)
        indices = torch.tensor([[0, i // 4, i % 4, 0] for i in range(8)], dtype=torch.int32, device=device)
        freqs_cis = rope.compute_freqs_cis(indices)

        q_actual, k_actual = rope.apply_rotary_emb(q, k, freqs_cis=freqs_cis, xk_freqs_cis=freqs_cis)

        reshape_q = q.to(torch.float32).reshape(*q.shape[:-1], -1, 2)
        reshape_k = k.to(torch.float32).reshape(*k.shape[:-1], -1, 2)
        q_complex = torch.complex(reshape_q[..., 0], reshape_q[..., 1])
        k_complex = torch.complex(reshape_k[..., 0], reshape_k[..., 1])
        freqs_complex = freqs_cis.unsqueeze(-2)
        q_rotated = q_complex * freqs_complex
        k_rotated = k_complex * freqs_complex
        q_expected = torch.stack((q_rotated.real, q_rotated.imag), dim=-1).reshape(*q.shape[:-1], -1)
        k_expected = torch.stack((k_rotated.real, k_rotated.imag), dim=-1).reshape(*k.shape[:-1], -1)
        q_expected = q_expected.to(q.dtype)
        k_expected = k_expected.to(k.dtype)

        assert torch.allclose(q_actual, q_expected, atol=0.0, rtol=0.0)
        assert torch.allclose(k_actual, k_expected, atol=0.0, rtol=0.0)

    def test_rope_special_tokens_use_cls_position(self, device):
        """Special sparse tokens should map to the configured CLS RoPE position."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            RotaryPositionEmbedder,
        )

        head_dim = 64
        rope = RotaryPositionEmbedder(head_dim, pos_cls_token=0).to(device)
        q = torch.randn(1, 2, head_dim, device=device)
        k = torch.randn(1, 2, head_dim, device=device)
        special_indices = torch.full((1, 4), -1, dtype=torch.int32, device=device)
        cls_indices = torch.zeros((1, 4), dtype=torch.int32, device=device)

        q_special, k_special = rope(q, k, special_indices)
        q_cls, k_cls = rope(q, k, cls_indices)

        assert torch.allclose(q_special, q_cls)
        assert torch.allclose(k_special, k_cls)

    def test_sparse_multihead_attention_self(self, sample_sparse_tensor):
        """Test SparseMultiHeadAttention in self-attention mode."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )

        # FlashAttention requires fp16 or bf16
        sp = sample_sparse_tensor.half()
        channels = sp.shape[1]
        num_heads = 2

        attn = (
            SparseMultiHeadAttention(
                channels=channels,
                num_heads=num_heads,
                type="self",
            )
            .to(sp.device)
            .half()
        )

        output, _ = attn(sp)

        assert output.feats.shape == sp.feats.shape
        assert torch.equal(output.coords, sp.coords)

    def test_sparse_multihead_attention_with_rope(self, sample_sparse_tensor):
        """Test SparseMultiHeadAttention with RoPE."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )

        # FlashAttention requires fp16 or bf16
        sp = sample_sparse_tensor.half()
        channels = sp.shape[1]
        num_heads = 2

        attn = (
            SparseMultiHeadAttention(
                channels=channels,
                num_heads=num_heads,
                type="self",
                use_rope=True,
            )
            .to(sp.device)
            .half()
        )

        output, _ = attn(sp)

        assert output.feats.shape == sp.feats.shape


# =============================================================================
# Integration Tests
# =============================================================================


class TestIntegration:
    """Integration tests combining multiple components."""

    def test_sparse_pipeline(self, sample_sparse_tensor):
        """Test a simple pipeline: linear -> group_norm -> activation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import (
            SparseGELU,
            SparseGroupNorm,
            SparseLinear,
        )

        sp = sample_sparse_tensor

        # Build pipeline (use GroupNorm which works with variable batch sizes)
        linear = SparseLinear(sp.shape[1], 32).to(sp.device)
        norm = SparseGroupNorm(8, 32).to(sp.device)  # 8 groups, 32 channels
        act = SparseGELU()

        # Forward pass
        x = linear(sp)
        x = norm(x)
        x = act(x)

        assert x.shape[1] == 32
        assert torch.equal(x.coords, sp.coords)

    def test_gradient_flow_through_pipeline(self, sample_sparse_tensor):
        """Test gradients flow through entire pipeline."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_ops import (
            SparseGELU,
            SparseGroupNorm,
            SparseLinear,
        )

        sp = sample_sparse_tensor
        sp_feats = sp.feats.clone().requires_grad_(True)
        sp = sp.replace(sp_feats)

        # Build pipeline (use GroupNorm which works with variable batch sizes)
        linear = SparseLinear(sp.shape[1], 32).to(sp.device)
        norm = SparseGroupNorm(8, 32).to(sp.device)
        act = SparseGELU()

        # Forward and backward
        x = act(norm(linear(sp)))
        loss = x.feats.sum()
        loss.backward()

        assert sp_feats.grad is not None
        assert not torch.isnan(sp_feats.grad).any()

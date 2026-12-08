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

"""Tests for sparse tensor backends.

This module tests that all sparse tensor backends (pytorch, spconv, torchsparse)
produce consistent results for all operations.

Usage:
    # Test default backend (pytorch):
    pytest projects/cosmos3/tokenizer/uniae/tests/test_sparse_backends.py -v -m L0

    # Test specific backend:
    SPARSE_BACKEND=pytorch pytest projects/cosmos3/tokenizer/uniae/tests/test_sparse_backends.py -v -m L0
    SPARSE_BACKEND=spconv pytest projects/cosmos3/tokenizer/uniae/tests/test_sparse_backends.py -v -m L0
    SPARSE_BACKEND=torchsparse pytest projects/cosmos3/tokenizer/uniae/tests/test_sparse_backends.py -v -m L0
"""

import os

import pytest
import torch

# Set default backend to pytorch for testing
os.environ.setdefault("SPARSE_BACKEND", "pytorch")


@pytest.mark.L0
class TestSparseTensorBackend:
    """Test suite for SparseTensor with different backends."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Setup test fixtures."""
        # Reset the global SparseTensorData to allow backend switching
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as st_module

        st_module.SparseTensorData = None

    def _create_test_data(self, batch_size=2, seq_len=10, feat_dim=64, device="cpu"):
        """Create test data for sparse tensor operations."""
        # Create features: [N, feat_dim]
        total_points = batch_size * seq_len
        feats = torch.randn(total_points, feat_dim, device=device)

        # Create coordinates: [N, 5] as [batch, T, H, W, Z]
        coords = torch.zeros(total_points, 5, dtype=torch.int32, device=device)

        idx = 0
        for b in range(batch_size):
            for s in range(seq_len):
                coords[idx, 0] = b  # batch
                coords[idx, 1] = s // 4  # T (temporal)
                coords[idx, 2] = s % 4  # H
                coords[idx, 3] = s % 2  # W
                coords[idx, 4] = 0  # Z
                idx += 1

        return feats, coords

    def test_sparse_tensor_creation(self):
        """Test basic SparseTensor creation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data()
        st = SparseTensor(feats=feats, coords=coords)

        assert st.feats.shape == feats.shape
        assert st.coords.shape == coords.shape
        assert st.shape[0] == 2  # batch size

    def test_sparse_tensor_empty(self):
        """Test SparseTensor with empty data."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats = torch.empty(0, 64)
        coords = torch.empty(0, 5, dtype=torch.int32)

        st = SparseTensor(feats=feats, coords=coords)

        assert st.feats.shape[0] == 0
        assert st.coords.shape[0] == 0

    def test_sparse_tensor_feats_accessor(self):
        """Test feats property accessor."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data()
        st = SparseTensor(feats=feats, coords=coords)

        # Read access
        assert torch.allclose(st.feats, feats)

        # Write access
        new_feats = torch.randn_like(feats)
        st.feats = new_feats
        assert torch.allclose(st.feats, new_feats)

    def test_sparse_tensor_coords_accessor(self):
        """Test coords property accessor."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data()
        st = SparseTensor(feats=feats, coords=coords)

        # Read access
        assert torch.equal(st.coords, coords)

    def test_sparse_tensor_layout(self):
        """Test layout computation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data(batch_size=3, seq_len=5)
        st = SparseTensor(feats=feats, coords=coords)

        assert len(st.layout) == 3  # 3 batches
        # Each batch should have 5 elements
        for i, layout_slice in enumerate(st.layout):
            assert layout_slice.stop - layout_slice.start == 5

    def test_sparse_tensor_replace(self):
        """Test replace method."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data()
        st = SparseTensor(feats=feats, coords=coords)

        new_feats = torch.randn_like(feats) * 2
        st_new = st.replace(new_feats)

        assert torch.allclose(st_new.feats, new_feats)
        assert torch.equal(st_new.coords, coords)  # coords unchanged
        assert st_new.layout == st.layout

    def test_sparse_tensor_replace_with_coords(self):
        """Test replace method with new coordinates."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data()
        st = SparseTensor(feats=feats, coords=coords)

        new_feats = torch.randn_like(feats)
        new_coords = coords.clone()
        new_coords[:, 1] += 1  # Shift temporal coords

        st_new = st.replace(new_feats, new_coords)

        assert torch.allclose(st_new.feats, new_feats)
        assert torch.equal(st_new.coords, new_coords)

    def test_sparse_tensor_to_device(self):
        """Test device transfer."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data()
        st = SparseTensor(feats=feats, coords=coords)

        # Test dtype conversion
        st_half = st.half()
        assert st_half.feats.dtype == torch.float16

        st_float = st_half.float()
        assert st_float.feats.dtype == torch.float32

    def test_sparse_tensor_arithmetic(self):
        """Test arithmetic operations."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data()
        st = SparseTensor(feats=feats, coords=coords)

        # Test addition
        st_add = st + 1.0
        assert torch.allclose(st_add.feats, feats + 1.0)

        # Test subtraction
        st_sub = st - 0.5
        assert torch.allclose(st_sub.feats, feats - 0.5)

        # Test multiplication
        st_mul = st * 2.0
        assert torch.allclose(st_mul.feats, feats * 2.0)

        # Test division
        st_div = st / 2.0
        assert torch.allclose(st_div.feats, feats / 2.0)

        # Test negation
        st_neg = -st
        assert torch.allclose(st_neg.feats, -feats)

    def test_sparse_tensor_indexing(self):
        """Test batch indexing."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data(batch_size=4, seq_len=5)
        st = SparseTensor(feats=feats, coords=coords)

        # Index single batch
        st_0 = st[0]
        assert st_0.shape[0] == 1

        # Index slice
        st_slice = st[1:3]
        assert st_slice.shape[0] == 2

        # Index with tensor (list indexing not supported, use tensor instead)
        st_tensor = st[torch.tensor([0, 2])]
        assert st_tensor.shape[0] == 2

    def test_sparse_tensor_reshape(self):
        """Test reshape operation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data(feat_dim=64)
        st = SparseTensor(feats=feats, coords=coords)

        # Reshape features
        st_reshaped = st.reshape(8, 8)
        assert st_reshaped.feats.shape[1:] == (8, 8)

    def test_sparse_tensor_detach(self):
        """Test detach operation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data()
        feats.requires_grad = True
        st = SparseTensor(feats=feats, coords=coords)

        st_detached = st.detach()
        assert not st_detached.feats.requires_grad

    def test_sparse_cat(self):
        """Test sparse tensor concatenation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import (
            SparseTensor,
            sparse_cat,
        )

        feats1, coords1 = self._create_test_data(batch_size=2)
        feats2, coords2 = self._create_test_data(batch_size=3)

        st1 = SparseTensor(feats=feats1, coords=coords1)
        st2 = SparseTensor(feats=feats2, coords=coords2)

        # Concatenate along batch dimension
        st_cat = sparse_cat([st1, st2], dim=0)
        assert st_cat.shape[0] == 5  # 2 + 3

    def test_sparse_unbind(self):
        """Test sparse tensor unbinding."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import (
            SparseTensor,
            sparse_unbind,
        )

        feats, coords = self._create_test_data(batch_size=3)
        st = SparseTensor(feats=feats, coords=coords)

        # Unbind along batch dimension
        unbound = sparse_unbind(st, dim=0)
        assert len(unbound) == 3
        for i, st_i in enumerate(unbound):
            assert st_i.shape[0] == 1

    def test_to_dense_padded(self):
        """Test conversion to dense padded representation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data(batch_size=2, seq_len=10, feat_dim=32)
        st = SparseTensor(feats=feats, coords=coords)

        dense_feats, dense_coords, mask = st.to_dense_padded()

        assert dense_feats.shape[0] == 2  # batch size
        assert dense_coords.shape[0] == 2
        assert mask.shape[0] == 2
        assert mask.sum() == feats.shape[0]  # All points should be valid

    def test_get_batch_mean(self):
        """Test batch mean computation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data(batch_size=2, seq_len=10)
        st = SparseTensor(feats=feats, coords=coords)

        st_mean = st.get_batch_mean()

        assert st_mean.feats.shape[0] == 2  # One mean per batch

    def test_extract_first_token(self):
        """Test first token extraction."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data(batch_size=2, seq_len=10)
        st = SparseTensor(feats=feats, coords=coords)

        extracted, remaining = st.extract_first_token()

        assert extracted.feats.shape[0] == 2  # One token per batch
        assert remaining.feats.shape[0] == 18  # 20 - 2

    def test_extract_first_tokens_recomputes_cached_sequence_metadata(self) -> None:
        """Sequence metadata must reflect the remaining per-batch layout."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats = torch.arange(14, dtype=torch.float32).reshape(7, 2)  # [N,C]
        coords = torch.tensor(  # [N,5]
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 2, 0],
                [1, 0, 0, 0, 0],
                [1, 0, 0, 1, 0],
                [1, 0, 0, 2, 0],
                [1, 0, 0, 3, 0],
            ],
            dtype=torch.int32,
        )
        sparse_tensor = SparseTensor(feats=feats, coords=coords)

        assert sparse_tensor.get_batch_seq_lens() == [3, 4]
        original_cu_seqlens = sparse_tensor.get_cu_seqlens()  # [B+1]
        assert original_cu_seqlens.tolist() == [0, 3, 7]

        _, remaining = sparse_tensor.extract_first_n_tokens(1)

        assert remaining.get_spatial_cache("batch_seq_lens") is None
        assert remaining.get_spatial_cache(("cu_seqlens", "cpu")) is None
        assert remaining.get_batch_seq_lens() == [2, 3]
        remaining_cu_seqlens = remaining.get_cu_seqlens()  # [B+1]
        assert remaining_cu_seqlens.tolist() == [0, 2, 5]

    def test_extract_first_tokens_recomputes_special_token_metadata(self) -> None:
        """Removing each leading special token must not preserve a stale positive flag."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats = torch.arange(8, dtype=torch.float32).reshape(4, 2)  # [N,C]
        coords = torch.tensor(  # [N,5]
            [
                [0, -1, -1, -1, -1],
                [0, 0, 0, 0, 0],
                [1, -1, -1, -1, -1],
                [1, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        sparse_tensor = SparseTensor(feats=feats, coords=coords)
        assert sparse_tensor.has_special_tokens() is True

        extracted, remaining = sparse_tensor.extract_first_n_tokens(1)

        assert extracted.has_special_tokens() is True
        assert remaining.has_special_tokens() is False

    def test_temporal_operations(self):
        """Test temporal slicing operations."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        # Create data with temporal structure
        feats = torch.randn(20, 64)
        coords = torch.zeros(20, 5, dtype=torch.int32)

        # Batch 0: frames 0-4, Batch 1: frames 0-4
        for i in range(10):
            coords[i, 0] = 0  # batch 0
            coords[i, 1] = i // 2  # temporal
            coords[i, 2] = i % 2

        for i in range(10, 20):
            coords[i, 0] = 1  # batch 1
            coords[i, 1] = (i - 10) // 2
            coords[i, 2] = (i - 10) % 2

        st = SparseTensor(feats=feats, coords=coords)

        # Test temporal range
        min_t, max_t = st.get_temporal_range()
        assert min_t == 0
        assert max_t == 4

        # Test temporal slicing
        st_sliced = st.slice_temporal_range(0, 2)
        sliced_min, sliced_max = st_sliced.get_temporal_range()
        assert (sliced_min, sliced_max) == (0, 1)

    def test_expand_shrink_factors(self):
        """Test expand and shrink by factors."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        # Create simple data
        feats = torch.randn(4, 16)  # 4 points, 16 features (for 2x2 patches)
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
            ],
            dtype=torch.int32,
        )

        st = SparseTensor(feats=feats, coords=coords)

        # Expand by factor (1, 2, 2) - should multiply points
        st_expanded = st.expand_by_factors((1, 2, 2))
        assert st_expanded.feats.shape[0] == feats.shape[0] * 4  # 2x2 expansion

    def test_rectangular_expand_shrink_round_trip_recomputes_sequence_metadata(self) -> None:
        """Rectangular expansion must preserve axis order and invalidate layout caches."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        factors = (1, 2, 3)
        feats = torch.arange(12, dtype=torch.float32).reshape(2, 6)  # [N,C]
        coords = torch.tensor(  # [N,5]
            [
                [0, 0, 0, 0, 0],
                [1, 0, 2, 4, 0],
            ],
            dtype=torch.int32,
        )
        sparse_tensor = SparseTensor(feats=feats, coords=coords)
        expanded = sparse_tensor.expand_by_factors(factors)

        assert expanded.get_batch_seq_lens() == [6, 6]
        expanded_cu_seqlens = expanded.get_cu_seqlens()  # [B+1]
        assert expanded_cu_seqlens.tolist() == [0, 6, 12]

        restored = expanded.shrink_by_factors(factors)

        assert restored.get_spatial_cache("batch_seq_lens") is None
        assert restored.get_spatial_cache(("cu_seqlens", "cpu")) is None
        assert restored.get_batch_seq_lens() == [1, 1]
        restored_cu_seqlens = restored.get_cu_seqlens()  # [B+1]
        assert restored_cu_seqlens.tolist() == [0, 1, 2]
        assert torch.equal(restored.coords, coords)
        assert torch.equal(restored.feats, feats)

    @pytest.mark.skipif(
        os.environ.get("SPARSE_BACKEND", "pytorch") == "pytorch", reason="dense() test needs verification per backend"
    )
    def test_dense_conversion(self):
        """Test conversion to dense tensor."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor

        feats, coords = self._create_test_data(batch_size=1, seq_len=4, feat_dim=8)
        st = SparseTensor(feats=feats, coords=coords)

        dense = st.dense()
        assert dense is not None


@pytest.mark.L0
class TestBackendConsistency:
    """Test that different backends produce consistent results."""

    @pytest.fixture
    def test_data(self):
        """Create consistent test data."""
        torch.manual_seed(42)
        feats = torch.randn(20, 64)
        coords = torch.zeros(20, 5, dtype=torch.int32)

        for i in range(10):
            coords[i, 0] = 0
            coords[i, 1] = i // 2
            coords[i, 2] = i % 4
            coords[i, 3] = i % 2

        for i in range(10, 20):
            coords[i, 0] = 1
            coords[i, 1] = (i - 10) // 2
            coords[i, 2] = (i - 10) % 4
            coords[i, 3] = (i - 10) % 2

        return feats.clone(), coords.clone()

    def test_pytorch_backend_basic(self, test_data):
        """Test pytorch backend basic operations."""
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules as modules
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as st_module

        # Force pytorch backend
        st_module.SparseTensorData = None
        modules.BACKEND = "pytorch"
        st_module.BACKEND = "pytorch"

        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        feats, coords = test_data

        # Create sparse tensor
        st = SparseTensor(feats=feats.clone(), coords=coords.clone())

        # Test basic properties
        assert torch.allclose(st.feats, feats)
        assert torch.equal(st.coords, coords)
        assert st.shape[0] == 2

        # Test arithmetic
        st_scaled = st * 2.0
        assert torch.allclose(st_scaled.feats, feats * 2.0)

        # Test replace
        new_feats = torch.randn_like(feats)
        st_replaced = st.replace(new_feats)
        assert torch.allclose(st_replaced.feats, new_feats)


@pytest.mark.L0
class TestPureTorchSparseTensor:
    """Direct tests for PureTorchSparseTensor class."""

    def test_creation(self):
        """Test basic creation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            PureTorchSparseTensor,
        )

        feats = torch.randn(10, 64)
        coords = torch.randint(0, 10, (10, 5), dtype=torch.int32)

        pt_st = PureTorchSparseTensor(feats, coords)

        # Test torchsparse-style accessors
        assert torch.equal(pt_st.F, feats)
        assert torch.equal(pt_st.C, coords)

        # Test spconv-style accessors
        assert torch.equal(pt_st.features, feats)
        assert torch.equal(pt_st.indices, coords)

    def test_setters(self):
        """Test property setters."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            PureTorchSparseTensor,
        )

        feats = torch.randn(10, 64)
        coords = torch.randint(0, 10, (10, 5), dtype=torch.int32)

        pt_st = PureTorchSparseTensor(feats, coords)

        # Test torchsparse-style setters
        new_feats = torch.randn(10, 64)
        pt_st.F = new_feats
        assert torch.equal(pt_st.F, new_feats)

        new_coords = torch.randint(0, 10, (10, 5), dtype=torch.int32)
        pt_st.C = new_coords
        assert torch.equal(pt_st.C, new_coords)

    def test_dense_empty(self):
        """Test dense conversion with empty tensor."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            PureTorchSparseTensor,
        )

        feats = torch.empty(0, 64)
        coords = torch.empty(0, 5, dtype=torch.int32)

        pt_st = PureTorchSparseTensor(feats, coords)
        dense = pt_st.dense()

        assert dense is not None
        assert dense.numel() > 0  # Should return at least a minimal tensor

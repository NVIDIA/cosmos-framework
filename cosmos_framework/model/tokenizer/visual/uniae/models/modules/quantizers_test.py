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

"""Tests for Quantizers (FSQ, LFQ, and RQ).

Tests:
    - FSQ levels and codebook size mapping
    - FSQ quantization and dequantization
    - FSQ straight-through estimator
    - LFQ binary quantization
    - LFQ entropy loss
    - LFQ commitment loss
    - RQ (Residual Quantization) with EMA codebook updates
    - RQ multi-level quantization and commitment loss
    - Gradient flow through all quantizers
"""

from __future__ import annotations

import pytest
import torch

# Mark all tests in this module as L0 (fast) and GPU
pytestmark = [pytest.mark.L0, pytest.mark.GPU]


# =============================================================================
# FSQ Tests
# =============================================================================


class TestFSQLevels:
    """Tests for FSQ levels_from_codebook_size function."""

    def test_fsq_levels_from_codebook_size_power_of_2(self):
        """Test levels for standard power-of-2 codebook sizes."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.fsq import (
            levels_from_codebook_size,
        )

        # Test common codebook sizes
        levels, actual_size = levels_from_codebook_size(2**8)  # 256
        assert len(levels) == 3
        assert actual_size == 8 * 6 * 5  # 240, close to 256

        levels, actual_size = levels_from_codebook_size(2**10)  # 1024
        assert len(levels) == 4
        assert actual_size == 8 * 5 * 5 * 5  # 1000

        levels, actual_size = levels_from_codebook_size(2**16)  # 65536
        assert len(levels) == 6

    def test_fsq_levels_large_codebook(self):
        """Test levels for large codebook sizes."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.fsq import (
            levels_from_codebook_size,
        )

        levels, actual_size = levels_from_codebook_size(2**18)
        assert len(levels) > 0
        assert actual_size > 0

    def test_fsq_levels_unsupported_raises(self):
        """Test that unsupported codebook sizes raise error."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.fsq import (
            levels_from_codebook_size,
        )

        with pytest.raises(NotImplementedError):
            levels_from_codebook_size(12345)  # Unsupported size


class TestFSQModule:
    """Tests for FSQ module."""

    @pytest.fixture
    def fsq_module(self, device):
        """Create FSQ module for testing."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.fsq import FSQ

        levels = [8, 6, 5]  # Codebook size ~240
        return FSQ(levels=levels, dim=16).to(device)

    def test_fsq_quantize_dequantize(self, fsq_module, device):
        """Test FSQ quantization produces valid output."""
        batch_size = 4
        seq_len = 16
        dim = 16

        x = torch.randn(batch_size * seq_len, dim, device=device)
        out, indices, commit_loss = fsq_module(x)

        # Output should have same shape
        assert out.shape == x.shape
        # Indices should be integers
        assert indices.dtype in [torch.int32, torch.int64, torch.long]
        # Commit loss should be zero for FSQ (placeholder)
        assert commit_loss.item() == 0.0

    def test_fsq_output_bounded(self, fsq_module, device):
        """Test FSQ output values are bounded."""
        x = torch.randn(32, 16, device=device)
        out, _, _ = fsq_module(x)

        # FSQ output should be approximately bounded to [-1, 1]
        assert out.min() >= -2.0
        assert out.max() <= 2.0

    def test_fsq_straight_through_estimator(self, fsq_module, device):
        """Test gradients flow through FSQ via STE."""
        x = torch.randn(32, 16, device=device, requires_grad=True)
        out, _, _ = fsq_module(x)

        loss = out.sum()
        loss.backward()

        # Gradients should flow through
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
        # Gradient should be non-zero for most inputs
        assert (x.grad != 0).any()

    def test_fsq_indices_to_codes_roundtrip(self, fsq_module, device):
        """Test indices can be converted back to codes."""
        x = torch.randn(32, 16, device=device)
        out, indices, _ = fsq_module(x)

        # Decode indices back to codes
        decoded = fsq_module.indices_to_codes(indices)

        # Decoded should approximately match output
        # (may differ slightly due to projection layers)
        assert decoded.shape[-1] == out.shape[-1]

    def test_fsq_deterministic(self, fsq_module, device):
        """Test FSQ is deterministic (no stochasticity)."""
        x = torch.randn(32, 16, device=device)

        out1, indices1, _ = fsq_module(x)
        out2, indices2, _ = fsq_module(x)

        assert torch.equal(out1, out2)
        assert torch.equal(indices1, indices2)


# =============================================================================
# LFQ Tests
# =============================================================================


class TestLFQModule:
    """Tests for LFQ module."""

    @pytest.fixture
    def lfq_module(self, device):
        """Create LFQ module for testing."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.lfq import LFQ

        return LFQ(
            codebook_size=2**16,
            dim=16,
            num_codebooks=1,
            sample_minimization_weight=1.0,
            batch_maximization_weight=1.0,
        ).to(device)

    def test_lfq_binary_quantization(self, lfq_module, device):
        """Test LFQ produces binary quantization."""
        # Create a mock tensor that looks like SparseTensor features
        x = torch.randn(32, 16, device=device)

        # Create a simple mock that has the required attributes
        class MockSparseTensor:
            def __init__(self, feats):
                self._feats = feats

            @property
            def shape(self):
                return self._feats.shape

            @property
            def device(self):
                return self._feats.device

            @property
            def dtype(self):
                return self._feats.dtype

            def view(self, *args):
                return self._feats.view(*args)

        mock_x = MockSparseTensor(x)
        lfq_module.eval()  # Disable training mode to skip loss computation

        out, indices, quantizer_loss = lfq_module(mock_x, return_loss=False)

        # Output should be binary (-1 or 1)
        unique_values = torch.unique(out)
        assert len(unique_values) == 2
        assert set(unique_values.tolist()) == {-1.0, 1.0}
        assert indices.shape == (x.shape[0],)
        assert quantizer_loss.dim() == 0

    def test_lfq_entropy_loss_training(self, lfq_module, device):
        """Test LFQ computes a scalar quantizer loss during training."""
        x = torch.randn(32, 16, device=device)

        class MockSparseTensor:
            def __init__(self, feats):
                self._feats = feats

            @property
            def shape(self):
                return self._feats.shape

            @property
            def device(self):
                return self._feats.device

            @property
            def dtype(self):
                return self._feats.dtype

            def view(self, *args):
                return self._feats.view(*args)

        mock_x = MockSparseTensor(x)
        lfq_module.train()

        out, indices, quantizer_loss = lfq_module(mock_x, return_loss=True)

        # Quantizer loss should be a scalar tensor
        assert quantizer_loss.dim() == 0
        assert not torch.isnan(quantizer_loss)
        assert indices.shape == (x.shape[0],)

    def test_lfq_commitment_loss(self, lfq_module, device):
        """Test LFQ commitment loss computation."""
        x = torch.randn(32, 16, device=device)

        class MockSparseTensor:
            def __init__(self, feats):
                self._feats = feats

            @property
            def shape(self):
                return self._feats.shape

            @property
            def device(self):
                return self._feats.device

            @property
            def dtype(self):
                return self._feats.dtype

            def view(self, *args):
                return self._feats.view(*args)

        mock_x = MockSparseTensor(x)
        lfq_module.train()

        result, breakdown = lfq_module(mock_x, return_loss_breakdown=True)

        # Check commitment loss in breakdown
        assert hasattr(breakdown, "commitment")
        assert not torch.isnan(breakdown.commitment)

    def test_lfq_gradient_flow(self, lfq_module, device):
        """Test gradients flow through LFQ via STE."""
        x = torch.randn(32, 16, device=device, requires_grad=True)

        class MockSparseTensor:
            def __init__(self, feats):
                self._feats = feats

            @property
            def shape(self):
                return self._feats.shape

            @property
            def device(self):
                return self._feats.device

            @property
            def dtype(self):
                return self._feats.dtype

            def view(self, *args):
                return self._feats.view(*args)

        mock_x = MockSparseTensor(x)
        lfq_module.eval()

        out, _, _ = lfq_module(mock_x, return_loss=False)

        loss = out.sum()
        loss.backward()

        # Gradients should flow through STE
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

    def test_lfq_defaults_codebook_size_from_dim(self, device: torch.device) -> None:
        """LFQ should honor the documented dim-only constructor path."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.lfq import LFQ

        lfq = LFQ(dim=4).to(device)
        x = torch.randn(3, 4, device=device)  # [N,D]
        lfq.eval()

        out, indices, quantizer_loss = lfq(x, return_loss=False)

        assert lfq.codebook_size == 16
        assert out.shape == x.shape
        assert indices.shape == (3,)
        assert quantizer_loss.dim() == 0

    def test_lfq_dim_only_rejects_huge_implicit_codebook(self) -> None:
        """LFQ should not accidentally materialize an infeasible implicit codebook."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.lfq import LFQ

        with pytest.raises(ValueError, match="2\\*\\*dim"):
            LFQ(dim=48)

    def test_lfq_projection_supports_input_dim_that_differs_from_codebook_dim(self, device: torch.device) -> None:
        """LFQ should project to binary code dimensions and back to input dimensions."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.lfq import LFQ

        lfq = LFQ(dim=8, codebook_size=16).to(device)
        x = torch.randn(5, 8, device=device)  # [N,D]
        lfq.eval()

        out, indices, quantizer_loss = lfq(x, return_loss=False)
        decoded = lfq.decode(indices.unsqueeze(-1))  # [N,D]

        assert lfq.has_projections is True
        assert out.shape == x.shape
        assert indices.shape == (5,)
        assert quantizer_loss.dim() == 0
        assert decoded.shape == x.shape

    def test_lfq_indices_to_bits(self, lfq_module, device):
        """Test indices to bits conversion."""
        # Test with known indices
        indices = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.long)
        bits = lfq_module.indices_to_bits(indices)

        # Check shape: should be [4, codebook_dim]
        assert bits.shape == (4, lfq_module.codebook_dim)

        # Index 0 should be all zeros
        assert bits[0].sum() == 0
        # Index 1 should have first bit set
        assert bits[1, 0]
        assert bits[1, 1:].sum() == 0

    def test_lfq_decode(self, lfq_module, device):
        """Test LFQ decode function."""
        # Create indices with shape (batch, num_codebooks)
        # decode expects (..., NH) where NH is num_codebooks
        indices = torch.randint(0, lfq_module.codebook_size, (8, lfq_module.num_codebooks), device=device)

        decoded = lfq_module.decode(indices)

        # Decoded should have shape [8, num_codebooks * codebook_dim]
        expected_dim = lfq_module.num_codebooks * lfq_module.codebook_dim
        assert decoded.shape == (8, expected_dim)
        # Values should be in {-1, 1}
        assert set(torch.unique(decoded).tolist()) == {-1.0, 1.0}


class TestLFQFactorized:
    """Tests for LFQ with token factorization."""

    @pytest.fixture
    def lfq_factorized(self, device):
        """Create factorized LFQ module."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.lfq import LFQ

        return LFQ(
            codebook_size=2**18,
            dim=18,
            num_codebooks=1,
            token_factorization=True,
            factorized_bits=[9, 9],
        ).to(device)

    def test_lfq_factorized_output(self, lfq_factorized, device):
        """Test factorized LFQ produces two index sets."""
        x = torch.randn(32, 18, device=device)

        class MockSparseTensor:
            def __init__(self, feats):
                self._feats = feats

            @property
            def shape(self):
                return self._feats.shape

            @property
            def device(self):
                return self._feats.device

            @property
            def dtype(self):
                return self._feats.dtype

            def view(self, *args):
                return self._feats.view(*args)

        mock_x = MockSparseTensor(x)
        lfq_factorized.eval()

        out, indices, quantizer_loss = lfq_factorized(mock_x, return_loss=False)

        # Indices should be a tuple of two tensors
        assert isinstance(indices, tuple)
        assert len(indices) == 2
        assert indices[0].shape == indices[1].shape
        assert out.shape == x.shape
        assert quantizer_loss.dim() == 0


# =============================================================================
# RQ (Residual Quantization) Tests
# =============================================================================


class TestVQEmbedding:
    """Tests for VQEmbedding module."""

    @pytest.fixture
    def vq_embedding(self, device):
        """Create VQEmbedding module for testing."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            VQEmbedding,
        )

        return VQEmbedding(
            n_embed=256,
            embed_dim=32,
            ema=True,
            decay=0.99,
            restart_unused_codes=True,
        ).to(device)

    def test_vq_embedding_forward(self, vq_embedding, device):
        """Test VQEmbedding forward pass."""
        x = torch.randn(64, 32, device=device)
        embeds, idxs = vq_embedding(x)

        # Output embeddings should have same shape as input
        assert embeds.shape == x.shape
        # Indices should be in valid range
        assert idxs.min() >= 0
        assert idxs.max() < 256

    def test_vq_embedding_compute_distances(self, vq_embedding, device):
        """Test distance computation."""
        x = torch.randn(64, 32, device=device)
        distances = vq_embedding.compute_distances(x)

        # Distances should have shape [64, n_embed]
        assert distances.shape == (64, 256)
        # Distances should be non-negative
        assert distances.min() >= 0

    def test_vq_embedding_nearest(self, vq_embedding, device):
        """Test finding nearest embedding."""
        x = torch.randn(32, 32, device=device)
        idxs = vq_embedding.find_nearest_embedding(x)

        assert idxs.shape == (32,)
        assert idxs.dtype in [torch.int32, torch.int64, torch.long]

    def test_vq_embedding_lookup(self, vq_embedding, device):
        """Test embedding lookup."""
        idxs = torch.randint(0, 256, (32,), device=device)
        embeds = vq_embedding.embed(idxs)

        assert embeds.shape == (32, 32)

    def test_chunked_nearest_matches_full_distance_argmin(self, device: torch.device) -> None:
        """Chunked codebook search should preserve exact nearest-code selection."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            VQEmbedding,
        )

        embedding = VQEmbedding(
            n_embed=11,
            embed_dim=5,
            ema=False,
            distance_chunk_size=3,
        ).to(device)
        inputs = torch.randn(17, 5, device=device)  # [N,E]

        expected = embedding.compute_distances(inputs).argmin(dim=-1)  # [N]
        actual = embedding.find_nearest_embedding(inputs)  # [N]

        torch.testing.assert_close(actual, expected)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    def test_nearest_code_selection_uses_fp32_inside_bfloat16_autocast(self) -> None:
        """Autocast must not round FP32 RQ distances and change nearest-code assignments."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            VQEmbedding,
        )

        torch.manual_seed(0)
        embedding = VQEmbedding(
            n_embed=256,
            embed_dim=48,
            ema=False,
            distance_chunk_size=64,
        ).cuda()
        inputs = torch.randn(128, 48, dtype=torch.bfloat16, device="cuda")  # [N,E]

        with torch.autocast(device_type="cuda", enabled=False):
            expected = embedding.find_nearest_embedding(inputs)  # [N]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            actual = embedding.find_nearest_embedding(inputs)  # [N]

        torch.testing.assert_close(actual, expected)

    def test_chunked_nearest_bounds_both_distance_dimensions(
        self,
        device: torch.device,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Distance tiles should be bounded across input and codebook rows."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            VQEmbedding,
        )

        embedding = VQEmbedding(n_embed=11, embed_dim=5, ema=False, distance_chunk_size=3).to(device)
        inputs = torch.randn(17, 5, device=device)  # [N,E]
        original_addmm = torch.addmm
        tile_shapes: list[tuple[int, int]] = []

        def recording_addmm(
            input_tensor: torch.Tensor,
            mat1: torch.Tensor,
            mat2: torch.Tensor,
            *,
            alpha: float = 1.0,
            beta: float = 1.0,
        ) -> torch.Tensor:
            tile_shapes.append((mat1.shape[0], mat2.shape[1]))
            return original_addmm(input_tensor, mat1, mat2, alpha=alpha, beta=beta)  # [Nc,Kc]

        monkeypatch.setattr(torch, "addmm", recording_addmm)

        indices = embedding.find_nearest_embedding(inputs)  # [N]

        assert indices.shape == (17,)
        assert tile_shapes
        assert max(input_rows for input_rows, _ in tile_shapes) <= 3
        assert max(codebook_rows for _, codebook_rows in tile_shapes) <= 3

    def test_ema_update_uses_histogram_and_index_add_semantics_on_cpu(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Sparse EMA accumulation should work with an initialized single-rank process group."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers import residual_vq

        def unexpected_all_reduce(*_args: object, **_kwargs: object) -> None:
            pytest.fail("World-size-one EMA updates must not issue all_reduce")

        monkeypatch.setattr(residual_vq.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(residual_vq.dist, "get_world_size", lambda: 1)
        monkeypatch.setattr(residual_vq.dist, "all_reduce", unexpected_all_reduce)

        embedding = residual_vq.VQEmbedding(
            n_embed=4,
            embed_dim=2,
            ema=True,
            decay=0.0,
            restart_unused_codes=False,
        )
        vectors = torch.tensor(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        )  # [N,E]
        indices = torch.tensor([0, 2, 0])  # [N]

        embedding._update_buffers(vectors, indices)

        expected_counts = torch.tensor([2.0, 0.0, 1.0, 0.0])  # [K]
        expected_sums = torch.tensor(
            [[6.0, 8.0], [0.0, 0.0], [3.0, 4.0], [0.0, 0.0]],
        )  # [K,E]
        torch.testing.assert_close(embedding.cluster_size_ema, expected_counts)
        torch.testing.assert_close(embedding.embed_ema, expected_sums)

    def test_ema_restart_skips_broadcast_for_single_rank(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Unused-code restart should not broadcast through a single-rank process group."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers import residual_vq

        def unexpected_collective(*_args: object, **_kwargs: object) -> None:
            pytest.fail("World-size-one EMA restart must not issue a collective")

        monkeypatch.setattr(residual_vq.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(residual_vq.dist, "get_world_size", lambda: 1)
        monkeypatch.setattr(residual_vq.dist, "all_reduce", unexpected_collective)
        monkeypatch.setattr(residual_vq.dist, "broadcast", unexpected_collective)

        embedding = residual_vq.VQEmbedding(
            n_embed=2,
            embed_dim=2,
            ema=True,
            decay=0.0,
            restart_unused_codes=True,
        )
        vectors = torch.tensor([[1.0, 2.0], [3.0, 4.0]])  # [N,E]
        indices = torch.tensor([0, 1])  # [N]

        embedding._update_buffers(vectors, indices)

        expected_counts = torch.ones(2)  # [K]
        torch.testing.assert_close(embedding.cluster_size_ema, expected_counts)
        torch.testing.assert_close(embedding.embed_ema, vectors)

    def test_ema_update_all_reduces_statistics_across_multiple_ranks(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Multi-rank EMA updates must retain global count and vector reductions."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers import residual_vq

        reduced_shapes: list[tuple[int, ...]] = []

        def fake_all_reduce(tensor: torch.Tensor, op: object) -> None:  # tensor: [K,E] or [K]
            assert op == residual_vq.dist.ReduceOp.SUM
            reduced_shapes.append(tuple(tensor.shape))
            tensor.mul_(2)  # [K,E] or [K]

        monkeypatch.setattr(residual_vq.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(residual_vq.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(residual_vq.dist, "all_reduce", fake_all_reduce)

        embedding = residual_vq.VQEmbedding(
            n_embed=4,
            embed_dim=2,
            ema=True,
            decay=0.0,
            restart_unused_codes=False,
        )
        vectors = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])  # [N,E]
        indices = torch.tensor([0, 2, 0])  # [N]

        embedding._update_buffers(vectors, indices)

        expected_counts = torch.tensor([4.0, 0.0, 2.0, 0.0])  # [K]
        expected_sums = torch.tensor(
            [[12.0, 16.0], [0.0, 0.0], [6.0, 8.0], [0.0, 0.0]],
        )  # [K,E]
        assert reduced_shapes == [(4, 2), (4,)]
        torch.testing.assert_close(embedding.cluster_size_ema, expected_counts)
        torch.testing.assert_close(embedding.embed_ema, expected_sums)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    def test_ema_update_is_bitwise_repeatable_with_cuda_deterministic_algorithms(self) -> None:
        """CUDA EMA accumulation should honor PyTorch deterministic-algorithm mode."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            VQEmbedding,
        )

        embedding = VQEmbedding(
            n_embed=17,
            embed_dim=7,
            ema=True,
            decay=0.0,
            restart_unused_codes=False,
        ).cuda()
        vectors = torch.arange(4096 * 7, dtype=torch.float32, device="cuda").reshape(4096, 7)  # [N,E]
        vectors = vectors.remainder(97).mul_(0.125)  # [N,E]
        indices = torch.arange(4096, device="cuda").remainder(17)  # [N]
        deterministic_algorithms_enabled = torch.are_deterministic_algorithms_enabled()
        deterministic_warn_only_enabled = torch.is_deterministic_algorithms_warn_only_enabled()

        try:
            torch.use_deterministic_algorithms(True)
            embedding._update_buffers(vectors, indices)
            expected_counts = embedding.cluster_size_ema.clone()  # [K]
            expected_sums = embedding.embed_ema.clone()  # [K,E]

            embedding.cluster_size_ema.zero_()  # [K]
            embedding.embed_ema.zero_()  # [K,E]
            embedding._update_buffers(vectors, indices)

            assert torch.equal(embedding.cluster_size_ema, expected_counts)
            assert torch.equal(embedding.embed_ema, expected_sums)
        finally:
            torch.use_deterministic_algorithms(
                deterministic_algorithms_enabled,
                warn_only=deterministic_warn_only_enabled,
            )

    def test_rejects_nonpositive_distance_chunk_size(self) -> None:
        """Invalid search chunks should fail at construction."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            VQEmbedding,
        )

        with pytest.raises(ValueError, match="distance_chunk_size must be positive"):
            VQEmbedding(n_embed=4, embed_dim=2, distance_chunk_size=0)


class TestRQBottleneck:
    """Tests for RQBottleneck module."""

    @pytest.fixture
    def rq_module(self, device):
        """Create RQBottleneck module for testing."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            RQBottleneck,
        )

        # latent_shape = (H, W, D), code_shape = (h, w, d)
        # embed_dim = (H*W / h*w) * D = (4*4 / 1*1) * 32 = 512
        return RQBottleneck(
            latent_shape=(4, 4, 32),
            code_shape=(1, 1, 4),  # 4 codebooks
            n_embed=256,
            decay=0.99,
            shared_codebook=False,
            restart_unused_codes=True,
        ).to(device)

    def test_rq_forward(self, rq_module, device):
        """Test RQBottleneck forward pass."""
        # Input shape: (N, embed_dim) where embed_dim = 512
        x = torch.randn(8, 512, device=device)
        quants, codes, commit_loss = rq_module(x)

        # Output should have same shape as input
        assert quants.shape == x.shape
        # Codes should have shape (N, d) where d=4 (number of codebooks)
        assert codes.shape == (8, 4)
        # Commitment loss should be scalar
        assert commit_loss.dim() == 0
        assert not torch.isnan(commit_loss)

    def test_rq_quantize(self, rq_module, device):
        """Test RQ quantization returns list of aggregated quants."""
        x = torch.randn(8, 512, device=device)
        quant_list, codes = rq_module.quantize(x)

        # Should have 4 quantization levels (one per codebook)
        assert len(quant_list) == 4
        # Each quant should have same shape as input
        for quant in quant_list:
            assert quant.shape == x.shape
        # Codes should have shape (N, d)
        assert codes.shape == (8, 4)

    def test_rq_commitment_loss(self, rq_module, device):
        """Test commitment loss computation."""
        x = torch.randn(8, 512, device=device)
        quant_list, codes = rq_module.quantize(x)
        commit_loss = rq_module.compute_commitment_loss(x, quant_list)

        assert commit_loss.dim() == 0
        assert commit_loss >= 0
        assert not torch.isnan(commit_loss)

    def test_rq_straight_through(self, rq_module, device):
        """Test straight-through estimator allows gradient flow."""
        x = torch.randn(8, 512, device=device, requires_grad=True)
        quants, codes, commit_loss = rq_module(x)

        loss = quants.sum()
        loss.backward()

        # Gradients should flow through STE
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

    def test_rq_deterministic(self, rq_module, device):
        """Test RQ is deterministic in eval mode."""
        rq_module.eval()
        x = torch.randn(8, 512, device=device)

        quants1, codes1, _ = rq_module(x)
        quants2, codes2, _ = rq_module(x)

        assert torch.equal(quants1, quants2)
        assert torch.equal(codes1, codes2)

    def test_rq_decode_helpers(self, rq_module, device) -> None:
        """Test RQBottleneck helper APIs used for decoding codes."""
        code = torch.randint(0, 256, (2, 1, 1, 4), device=device)  # [B,h,w,Dq]

        embedded = rq_module.embed_code(code)  # [B,H,W,D]
        assert embedded.shape == (2, 4, 4, 32)

        depth_embedded, aux = rq_module.embed_code_with_depth(code, to_latent_shape=True)
        assert aux is None
        assert depth_embedded.shape == (2, 4, 4, 4, 32)

        partial = rq_module.embed_partial_code(code, code_idx=1, decode_type="add")  # [B,H,W,D]
        assert partial.shape == (2, 4, 4, 32)

        soft_codes, hard_codes = rq_module.get_soft_codes(embedded)  # [B,h,w,Dq,K], [B,h,w,Dq]
        assert soft_codes.shape == (2, 1, 1, 4, 256)
        assert hard_codes.shape == (2, 1, 1, 4)

        flat_code = torch.randint(0, 256, (3, 4), device=device)  # [N,Dq]
        flat_embedded = rq_module.get_codes_from_indices(flat_code)  # [N,E]
        assert flat_embedded.shape == (3, 512)

    def test_rq_latent_code_shape_roundtrip(self, rq_module, device) -> None:
        """Test dense latent/code grid reshape helpers are inverse operations."""
        code_grid = torch.randn(2, 1, 1, 512, device=device)  # [B,h,w,E]

        latent_grid = rq_module.to_latent_shape(code_grid)  # [B,H,W,D]
        restored_code_grid = rq_module.to_code_shape(latent_grid)  # [B,h,w,E]

        assert latent_grid.shape == (2, 4, 4, 32)
        torch.testing.assert_close(restored_code_grid, code_grid)


class TestRQBottleneckShared:
    """Tests for RQBottleneck with shared codebook."""

    @pytest.fixture
    def rq_shared(self, device):
        """Create RQBottleneck with shared codebook."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            RQBottleneck,
        )

        return RQBottleneck(
            latent_shape=(4, 4, 32),
            code_shape=(1, 1, 4),
            n_embed=256,
            decay=0.99,
            shared_codebook=True,
        ).to(device)

    def test_rq_shared_forward(self, rq_shared, device):
        """Test shared codebook RQ forward pass."""
        x = torch.randn(8, 512, device=device)
        quants, codes, commit_loss = rq_shared(x)

        assert quants.shape == x.shape
        assert codes.shape == (8, 4)

    def test_rq_shared_codebooks_same(self, rq_shared, device):
        """Test that shared codebooks reference same module."""
        # All codebooks should be the same object
        for i in range(1, len(rq_shared.codebooks)):
            assert rq_shared.codebooks[i] is rq_shared.codebooks[0]


# =============================================================================
# Quantizer Gradient Tests
# =============================================================================


class TestQuantizerGradients:
    """Tests for gradient flow through quantizers."""

    def test_fsq_gradient_magnitude(self, device):
        """Test FSQ gradients have reasonable magnitude."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.fsq import FSQ

        fsq = FSQ(levels=[8, 6, 5], dim=16).to(device)

        x = torch.randn(32, 16, device=device, requires_grad=True)
        out, _, _ = fsq(x)

        loss = (out**2).mean()
        loss.backward()

        # Gradient magnitude should be reasonable (not exploding)
        grad_norm = x.grad.norm()
        assert grad_norm < 100.0
        assert grad_norm > 0.0

    def test_quantizer_backward_stability(self, device):
        """Test quantizers are stable during backward pass."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.fsq import FSQ

        fsq = FSQ(levels=[8, 6, 5], dim=16).to(device)

        # Test with extreme values (create as leaf tensor)
        x = torch.randn(32, 16, device=device) * 10
        x = x.clone().detach().requires_grad_(True)

        out, _, _ = fsq(x)
        loss = out.sum()
        loss.backward()

        # Should not have NaN or Inf gradients
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
        assert not torch.isinf(x.grad).any()


# =============================================================================
# Integration Tests
# =============================================================================


class TestQuantizerIntegration:
    """Integration tests for quantizers."""

    def test_fsq_with_linear_layer(self, device):
        """Test FSQ works with linear layer."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.fsq import FSQ

        linear = torch.nn.Linear(32, 16).to(device)
        fsq = FSQ(levels=[8, 6, 5], dim=16).to(device)

        x = torch.randn(8, 32, device=device, requires_grad=True)
        h = linear(x)
        out, indices, _ = fsq(h)

        loss = out.sum()
        loss.backward()

        # Gradients should flow to input
        assert x.grad is not None
        # Linear layer should have gradients
        assert linear.weight.grad is not None

    def test_quantizer_mixed_precision(self, device):
        """Test quantizers work with mixed precision."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.fsq import FSQ

        if device.type != "cuda":
            pytest.skip("Mixed precision requires CUDA")

        fsq = FSQ(levels=[8, 6, 5], dim=16).to(device)

        # Test with half precision
        x = torch.randn(32, 16, device=device, dtype=torch.float16)
        out, _, _ = fsq(x)

        # Output dtype should match input or be float32
        assert out.dtype in [torch.float16, torch.float32]

    def test_rq_with_linear_layer(self, device):
        """Test RQ works with linear layer."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
            RQBottleneck,
        )

        linear = torch.nn.Linear(64, 512).to(device)
        rq = RQBottleneck(
            latent_shape=(4, 4, 32),
            code_shape=(1, 1, 4),
            n_embed=256,
        ).to(device)

        x = torch.randn(8, 64, device=device, requires_grad=True)
        h = linear(x)
        out, codes, _ = rq(h)

        loss = out.sum()
        loss.backward()

        # Gradients should flow to input
        assert x.grad is not None
        # Linear layer should have gradients
        assert linear.weight.grad is not None


class TestQuantizerImports:
    """Tests for quantizer module imports."""

    def test_fsq_import_from_module(self):
        """Test FSQ can be imported from module."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import (
            FSQ,
            levels_from_codebook_size,
        )

        assert FSQ is not None
        assert levels_from_codebook_size is not None

    def test_lfq_import_from_module(self):
        """Test LFQ can be imported from module."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import LFQ, LossBreakdown

        assert LFQ is not None
        assert LossBreakdown is not None

    def test_rq_import_from_module(self):
        """Test RQ can be imported from module."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import (
            RQBottleneck,
            VQEmbedding,
        )

        assert RQBottleneck is not None
        assert VQEmbedding is not None

    def test_all_quantizers_from_subpackage(self):
        """Test all quantizers can be imported from quantizers package."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers import (
            FSQ,
            LFQ,
            LossBreakdown,
            RQBottleneck,
            VQEmbedding,
            levels_from_codebook_size,
        )

        assert FSQ is not None
        assert LFQ is not None
        assert LossBreakdown is not None
        assert RQBottleneck is not None
        assert VQEmbedding is not None
        assert levels_from_codebook_size is not None

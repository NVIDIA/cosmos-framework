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

"""Tests for sparse autoencoder components.

This module tests:
- AutoencoderKLConfig initialization
- Helper functions (batch_tensor_to_sparse, levels_from_codebook_size)
- SparseTensor temporal methods
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.compatibility.diffusers import uniae as uniae_compat
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention import full_attn
from cosmos_framework.runtime.manifests import tokenizer_uniae

pytestmark = [pytest.mark.L0]

if TYPE_CHECKING:
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor  # noqa: I001
    from cosmos_framework.compatibility.diffusers.uniae import AutoencoderKL


def test_decoder_residual_policy_overrides_only_autocast_block_dtype() -> None:
    """The opt-in policy keeps FP32 residuals without changing ordinary autocast behavior."""
    from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
        SparseTransformerBase,
    )

    stack = SparseTransformerBase(
        in_channels=4,
        model_channels=8,
        num_blocks=1,
        num_heads=1,
        mlp_channels=16,
    )

    assert stack._resolve_block_dtype() == torch.float32
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert stack._resolve_block_dtype() == torch.bfloat16
        stack.preserve_fp32_residual_stream = True
        assert stack._resolve_block_dtype() == torch.float32
    assert stack._resolve_block_dtype() == torch.float32


def test_decoder_output_projection_can_opt_into_fp32_under_autocast() -> None:
    """The mixed policy can isolate the inexpensive RGB projection in FP32."""
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
    from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import Decoder

    decoder = Decoder(
        in_channels=4,
        out_channels=6,
        model_channels=8,
        num_blocks=1,
        num_heads=1,
        mlp_channels=16,
    )
    hidden_states = SparseTensor(
        feats=torch.randn(3, 8, dtype=torch.float32),  # [N,D]
        coords=torch.zeros(3, 5, dtype=torch.int32),  # [N,5]
    )

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        reduced_output = decoder._apply_output_projection(decoder.out_layer, hidden_states)  # [B,*S,P]
        decoder.force_fp32_output_projection = True
        fp32_output = decoder._apply_output_projection(decoder.out_layer, hidden_states)  # [B,*S,P]

    assert reduced_output.dtype == torch.bfloat16
    assert fp32_output.dtype == torch.float32


class TestBatchTensorToSparse:
    """Tests for batch_tensor_to_sparse function."""

    def test_4d_tensor_conversion(self):
        """Test converting 4D tensor [B, C, H, W] to SparseTensor."""
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            batch_tensor_to_sparse,
        )

        batch_size = 2
        channels = 3
        height = 64
        width = 64
        patch_size = (1, 8, 8)

        tensor = torch.randn(batch_size, channels, height, width)
        sparse = batch_tensor_to_sparse(tensor, patch_size)

        # Check output type
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        assert isinstance(sparse, SparseTensor)

        # Check feature dimension: (Pt * Ph * Pw * C) = 1 * 8 * 8 * 3 = 192
        expected_feat_dim = patch_size[0] * patch_size[1] * patch_size[2] * channels
        assert sparse.feats.shape[-1] == expected_feat_dim

        # Check number of patches
        expected_patches = batch_size * (1 // patch_size[0]) * (height // patch_size[1]) * (width // patch_size[2])
        assert sparse.feats.shape[0] == expected_patches

    def test_5d_tensor_conversion(self):
        """Test converting 5D tensor [B, T, H, W, C] to SparseTensor."""
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            batch_tensor_to_sparse,
        )

        batch_size = 2
        time_steps = 4
        height = 32
        width = 32
        channels = 3
        patch_size = (2, 8, 8)

        tensor = torch.randn(batch_size, time_steps, height, width, channels)
        sparse = batch_tensor_to_sparse(tensor, patch_size)

        # Check feature dimension
        expected_feat_dim = patch_size[0] * patch_size[1] * patch_size[2] * channels
        assert sparse.feats.shape[-1] == expected_feat_dim

        # Check number of patches
        expected_patches = (
            batch_size * (time_steps // patch_size[0]) * (height // patch_size[1]) * (width // patch_size[2])
        )
        assert sparse.feats.shape[0] == expected_patches

    def test_cached_sparse_coords_stay_on_cpu(self) -> None:
        """Coordinate templates should stay on CPU so the LRU does not pin GPU memory."""
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as model_utils

        model_utils._get_cached_sparse_coords.cache_clear()
        coords, _, _ = model_utils._get_cached_sparse_coords(2, 2, 4, 4, (384,))

        assert coords.device.type == "cpu"

    def test_coords_are_cached_for_matching_shapes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test repeated conversions reuse cached coordinate generation."""
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as model_utils
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        original_meshgrid = model_utils.torch.meshgrid
        original_cal_shape = getattr(SparseTensor, "_SparseTensor__cal_shape")
        original_cal_layout = getattr(SparseTensor, "_SparseTensor__cal_layout")
        meshgrid_calls = 0
        shape_calls = 0
        layout_calls = 0

        def _counting_meshgrid(*args: object, **kwargs: object) -> tuple[torch.Tensor, ...]:
            nonlocal meshgrid_calls
            meshgrid_calls += 1
            return original_meshgrid(*args, **kwargs)

        def _counting_shape(self: SparseTensor, feats: torch.Tensor, coords: torch.Tensor) -> torch.Size:
            nonlocal shape_calls
            shape_calls += 1
            return original_cal_shape(self, feats, coords)

        def _counting_layout(self: SparseTensor, coords: torch.Tensor, batch_size: int) -> list[slice]:
            nonlocal layout_calls
            layout_calls += 1
            return original_cal_layout(self, coords, batch_size)

        model_utils._get_cached_sparse_coords.cache_clear()
        monkeypatch.setattr(model_utils.torch, "meshgrid", _counting_meshgrid)
        monkeypatch.setattr(SparseTensor, "_SparseTensor__cal_shape", _counting_shape)
        monkeypatch.setattr(SparseTensor, "_SparseTensor__cal_layout", _counting_layout)

        tensor = torch.randn(2, 4, 32, 32, 3)
        patch_size = (2, 8, 8)

        model_utils.batch_tensor_to_sparse(tensor, patch_size)
        model_utils.batch_tensor_to_sparse(tensor, patch_size)

        assert meshgrid_calls == 1
        assert shape_calls == 0
        assert layout_calls == 0

    def test_sparse_to_batched_tensor_matches_sparse_to_img_list(self) -> None:
        """Uniform sparse batches should round-trip through the dense fast path."""
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            batch_tensor_to_sparse,
            sparse_to_batched_tensor,
            sparse_to_img_list,
        )  # noqa: I001

        tensor = torch.randn(2, 4, 32, 32, 3)
        patch_size = (2, 8, 8)
        sparse = batch_tensor_to_sparse(tensor, patch_size)

        batched = sparse_to_batched_tensor(sparse, patch_size)
        image_list = sparse_to_img_list(sparse, patch_size)

        assert batched is not None
        assert batched.shape == (2, 4, 3, 32, 32)
        for batch_idx, image in enumerate(image_list):
            assert torch.allclose(batched[batch_idx], image)

    def test_sparse_to_batched_tensor_canonicalizes_permuted_coordinate_rows(self) -> None:
        """Dense conversion should place every feature at its coordinate, independent of row order."""
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            batch_tensor_to_sparse,
            sparse_to_batched_tensor,
        )  # noqa: I001

        tensor = torch.arange(2 * 2 * 16 * 16 * 3, dtype=torch.float32).reshape(2, 2, 16, 16, 3)  # [B,T,H,W,C]
        patch_size = (1, 8, 8)
        sparse = batch_tensor_to_sparse(tensor, patch_size)
        permutation = torch.tensor([5, 0, 12, 3, 8, 15, 2, 11, 6, 9, 1, 14, 4, 13, 7, 10])  # [N]
        permuted = sparse.replace(
            sparse.feats[permutation],  # [N,P]
            coords=sparse.coords[permutation],  # [N,5]
        )

        batched = sparse_to_batched_tensor(permuted, patch_size)  # [B,T,C,H,W]

        assert batched is not None
        expected = tensor.permute(0, 1, 4, 2, 3)  # [B,T,C,H,W]
        assert torch.equal(batched, expected)

    def test_sparse_to_batched_tensor_skips_sort_for_canonical_coordinates(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The production row order should retain fail-closed validation without paying for a token sort."""
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as model_utils

        tensor = torch.randn(2, 4, 32, 32, 3)  # [B,T,H,W,C]
        patch_size = (2, 8, 8)
        sparse = model_utils.batch_tensor_to_sparse(tensor, patch_size)

        def _reject_argsort(*_args: object, **_kwargs: object) -> torch.Tensor:
            raise AssertionError("Canonical sparse coordinates should not require sorting.")

        monkeypatch.setattr(model_utils.torch, "argsort", _reject_argsort)
        batched = model_utils.sparse_to_batched_tensor(sparse, patch_size)  # [B,T,C,H,W]

        assert batched is not None
        expected = tensor.permute(0, 1, 4, 2, 3)  # [B,T,C,H,W]
        assert torch.equal(batched, expected)

    def test_sparse_to_batched_tensor_rejects_duplicate_and_missing_coordinates(self) -> None:
        """A full-size grid with one duplicate and one missing coordinate must fail closed."""
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            batch_tensor_to_sparse,
            sparse_to_batched_tensor,
            sparse_to_img_list,
        )  # noqa: I001

        tensor = torch.randn(1, 2, 16, 16, 3)  # [B,T,H,W,C]
        patch_size = (1, 8, 8)
        sparse = batch_tensor_to_sparse(tensor, patch_size)
        invalid_coords = sparse.coords.clone()  # [N,5]
        invalid_coords[-1] = invalid_coords[-2]  # [5]
        invalid = sparse.replace(sparse.feats, coords=invalid_coords)

        assert sparse_to_batched_tensor(invalid, patch_size) is None
        with pytest.raises(ValueError, match="duplicate, missing, or out-of-range"):
            sparse_to_img_list(invalid, patch_size)

    def test_sparse_to_batched_tensor_rejects_coordinate_above_backend_contract(self) -> None:
        """Image-like temporal normalization must not hide coordinates outside [0, 1023]."""
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            batch_tensor_to_sparse,
            sparse_to_batched_tensor,
            sparse_to_img_list,
        )  # noqa: I001

        tensor = torch.randn(1, 1, 1, 1, 3)  # [B,T,H,W,C]
        patch_size = (1, 1, 1)
        sparse = batch_tensor_to_sparse(tensor, patch_size)
        invalid_coords = sparse.coords.clone()  # [N,5]
        invalid_coords[0, 1] = 1024
        invalid = sparse.replace(sparse.feats, coords=invalid_coords)

        assert sparse_to_batched_tensor(invalid, patch_size) is None
        with pytest.raises(ValueError, match="duplicate, missing, or out-of-range"):
            sparse_to_img_list(invalid, patch_size)

    @pytest.mark.parametrize("invalid_temporal_coordinate", [-0.5, 0.0, 1023.5, float("nan")])
    def test_sparse_to_batched_tensor_rejects_floating_point_coordinates(
        self,
        invalid_temporal_coordinate: float,
    ) -> None:
        """Sparse coordinates must have an integer dtype before bounds validation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import SparseTensor  # noqa: I001
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            batch_tensor_to_sparse,
            sparse_to_batched_tensor,
            sparse_to_img_list,
        )

        tensor = torch.randn(1, 1, 1, 1, 3)  # [B,T,H,W,C]
        patch_size = (1, 1, 1)
        sparse = batch_tensor_to_sparse(tensor, patch_size)
        invalid_coords = sparse.coords.to(torch.float32)  # [N,5]
        invalid_coords[0, 1] = invalid_temporal_coordinate
        invalid = SparseTensor(
            feats=sparse.feats,
            coords=invalid_coords,
            shape=sparse.shape,
            layout=sparse.layout,
        )

        assert sparse_to_batched_tensor(invalid, patch_size) is None
        with pytest.raises(ValueError, match="duplicate, missing, or out-of-range"):
            sparse_to_img_list(invalid, patch_size)

    def test_sparse_to_img_list_fallback_avoids_python_all(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The non-uniform fallback should use tensor reductions instead of Python's all()."""
        import builtins

        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as model_utils
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            sparse_cat,
        )

        patch_size = (1, 8, 8)
        image_tensor = torch.randn(1, 1, 16, 16, 3)
        video_tensor = torch.randn(1, 4, 16, 16, 3)

        image_sparse = model_utils.batch_tensor_to_sparse(image_tensor, patch_size)
        video_sparse = model_utils.batch_tensor_to_sparse(video_tensor, patch_size)
        non_uniform_sparse = sparse_cat([image_sparse, video_sparse], dim=0)

        assert model_utils.sparse_to_batched_tensor(non_uniform_sparse, patch_size, task_type="video_rec") is None

        def _fail_all(_: object) -> bool:
            raise AssertionError("sparse_to_img_list fallback should not call Python all() on tensors")

        with monkeypatch.context() as patched:
            patched.setattr(builtins, "all", _fail_all)
            image_list = model_utils.sparse_to_img_list(non_uniform_sparse, patch_size, task_type="video_rec")

        assert len(image_list) == 2
        assert image_list[0].shape == (1, 3, 16, 16)
        assert image_list[1].shape == (4, 3, 16, 16)

    def test_reconstruct_from_temporal_slices_preserves_no_special_token_metadata(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            batch_tensor_to_sparse,
            reconstruct_from_temporal_slices,
        )  # noqa: I001

        tensor = torch.randn(1, 4, 16, 16, 3)
        patch_size = (2, 8, 8)
        sparse = batch_tensor_to_sparse(tensor, patch_size)

        first = sparse.slice_temporal_range(0, 1, adjust_temporal=True)
        second = sparse.slice_temporal_range(1, 2, adjust_temporal=True)
        second.register_spatial_cache("temporal_offset", 1)

        reconstructed = reconstruct_from_temporal_slices(
            [first, second],
            target_coords=sparse.coords,
            use_cached_offsets=True,
        )

        assert reconstructed.has_special_tokens() is False
        assert reconstructed.coords.data_ptr() == sparse.coords.data_ptr()
        assert torch.allclose(reconstructed.feats, sparse.feats)

    def test_reconstruct_from_temporal_slices_uses_batch_order_fast_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
        import cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion as model_utils

        tensor = torch.randn(2, 4, 16, 16, 3)
        patch_size = (2, 8, 8)
        sparse = model_utils.batch_tensor_to_sparse(tensor, patch_size)

        first = sparse.slice_temporal_range(0, 1, adjust_temporal=True)
        second = sparse.slice_temporal_range(1, 2, adjust_temporal=True)
        second.register_spatial_cache("temporal_offset", 1)

        def _fail_match_target_coordinates(
            available_coords: torch.Tensor,
            available_feats: torch.Tensor,
            target_coords: torch.Tensor,
            has_special_tokens: bool | None = None,
        ) -> SparseTensor:
            del available_coords, available_feats, target_coords, has_special_tokens
            raise AssertionError("non-overlapping slices should avoid hash-based coordinate matching")

        monkeypatch.setattr(sparse_tensor_module, "_match_target_coordinates", _fail_match_target_coordinates)

        reconstructed = model_utils.reconstruct_from_temporal_slices(
            [first, second],
            target_coords=sparse.coords,
            use_cached_offsets=True,
        )

        assert reconstructed.coords.data_ptr() == sparse.coords.data_ptr()
        assert torch.allclose(reconstructed.feats, sparse.feats)

    def test_reconstruct_from_many_temporal_slices_bounds_cat_fan_in(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor as sparse_tensor_module
        import cosmos_framework.model.tokenizer.visual.uniae.tensor_ops as tensor_utils

        sequence_lengths = [65, 1, 65, 1]
        coord_rows = [
            [batch_index, time_index, 0, 0, 0]
            for batch_index, sequence_length in enumerate(sequence_lengths)
            for time_index in range(sequence_length)
        ]
        coords = torch.tensor(coord_rows, dtype=torch.int32)  # [132, 5]
        feats = torch.arange(len(coord_rows), dtype=torch.float32).reshape(-1, 1).requires_grad_()  # [132, 1]
        sparse = sparse_tensor_module.SparseTensor(feats=feats, coords=coords, has_special_tokens=False)
        temporal_slices = sparse.split_by_temporal_batches(frame_batch_size=1)

        original_cat = torch.cat
        cat_fan_ins: list[int] = []

        def _recording_cat(
            tensors: list[torch.Tensor] | tuple[torch.Tensor, ...],
            dim: int = 0,
            *,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            cat_fan_ins.append(len(tensors))
            if out is None:
                return original_cat(tensors, dim=dim)
            return original_cat(tensors, dim=dim, out=out)

        monkeypatch.setattr(tensor_utils.torch, "cat", _recording_cat)
        reconstructed = sparse_tensor_module.reconstruct_from_temporal_slices(
            temporal_slices,
            target_coords=sparse.coords,
            use_cached_offsets=True,
        )

        assert cat_fan_ins
        assert max(cat_fan_ins) <= tensor_utils.MAX_CAT_INPUTS_PER_CALL
        assert reconstructed.coords.data_ptr() == sparse.coords.data_ptr()
        assert torch.equal(reconstructed.feats, sparse.feats)

        reconstructed.feats.sum().backward()
        assert feats.grad is not None
        assert torch.equal(feats.grad, torch.ones_like(feats))

    def test_match_target_coordinates_rejects_negative_coord_hash_collision(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            _match_target_coordinates,
        )

        available_coords = torch.tensor([[0, 4094, 4094, 4094, 4095]], dtype=torch.int64)  # [1,5]
        target_coords = torch.tensor([[1, -1, -1, -1, -1]], dtype=torch.int64)  # [1,5]
        available_feats = torch.tensor([[1.0]])  # [1,1]

        with pytest.raises(ValueError, match="Coordinate hash lookup failed"):
            _match_target_coordinates(
                available_coords,
                available_feats,
                target_coords,
                has_special_tokens=True,
            )

    def test_match_target_coordinates_rejects_overflow_hash_collision(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            _match_target_coordinates,
        )

        available_coords = torch.tensor([[0, 0, 0, 0, 4096]], dtype=torch.int64)  # [1,5]
        target_coords = torch.tensor([[0, 0, 0, 1, 0]], dtype=torch.int64)  # [1,5]
        available_feats = torch.tensor([[1.0]])  # [1,1]

        with pytest.raises(ValueError, match="Coordinate hash lookup failed"):
            _match_target_coordinates(
                available_coords,
                available_feats,
                target_coords,
                has_special_tokens=False,
            )

    def test_overlap_slice_ownership_crop_reconstructs_unique_temporal_targets(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            _crop_temporal_slices_to_ownership,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            reconstruct_from_temporal_slices,
        )

        sparse = _make_temporal_sparse([float(index) for index in range(10)])
        temporal_slices = sparse.split_by_temporal_batches(
            frame_batch_size=6,
            frame_batch_strides=4,
            adjust_temporal=True,
            offset=0,
        )

        decoded_slices = [
            slice_tensor.replace(torch.full_like(slice_tensor.feats, float(slice_index)))
            for slice_index, slice_tensor in enumerate(temporal_slices)
        ]
        cropped_slices = _crop_temporal_slices_to_ownership(
            decoded_slices,
            frame_batch_size=6,
            frame_batch_strides=4,
        )

        reconstructed = reconstruct_from_temporal_slices(
            cropped_slices,
            target_coords=sparse.coords,
            use_cached_offsets=True,
        )

        expected_feats = torch.tensor([[0.0], [0.0], [0.0], [0.0], [0.0], [1.0], [1.0], [1.0], [1.0], [2.0]])
        assert reconstructed.coords.data_ptr() == sparse.coords.data_ptr()
        assert torch.equal(reconstructed.feats, expected_feats)

    def test_overlap_slice_ownership_crop_preserves_truncated_last_slice(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            _crop_temporal_slices_to_ownership,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            reconstruct_from_temporal_slices,
        )

        sparse = _make_temporal_sparse([float(index) for index in range(9)])
        temporal_slices = sparse.split_by_temporal_batches(
            frame_batch_size=6,
            frame_batch_strides=4,
            adjust_temporal=True,
            offset=0,
        )

        decoded_slices = [
            slice_tensor.replace(torch.full_like(slice_tensor.feats, float(slice_index)))
            for slice_index, slice_tensor in enumerate(temporal_slices)
        ]
        cropped_slices = _crop_temporal_slices_to_ownership(
            decoded_slices,
            frame_batch_size=6,
            frame_batch_strides=4,
        )

        reconstructed = reconstruct_from_temporal_slices(
            cropped_slices,
            target_coords=sparse.coords,
            use_cached_offsets=True,
        )

        expected_feats = torch.tensor([[0.0], [0.0], [0.0], [0.0], [0.0], [1.0], [1.0], [1.0], [2.0]])
        assert reconstructed.coords.data_ptr() == sparse.coords.data_ptr()
        assert torch.equal(reconstructed.feats, expected_feats)


class TestLevelsFromCodebookSize:
    """Tests for levels_from_codebook_size function."""

    def test_known_codebook_sizes(self):
        """Test known codebook size mappings."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers import (
            levels_from_codebook_size,
        )

        # Test 16384
        levels, actual = levels_from_codebook_size(16384)
        assert levels == [8, 8, 8, 6, 5]
        product = 1
        for l in levels:
            product *= l
        assert product == actual

        # Test 65536
        levels, actual = levels_from_codebook_size(65536)
        assert levels == [8, 8, 8, 5, 5, 5]
        product = 1
        for l in levels:
            product *= l
        assert product == actual

    def test_unknown_codebook_size(self):
        """Test that unknown codebook sizes return valid levels."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers import (
            levels_from_codebook_size,
        )

        levels, actual = levels_from_codebook_size(1024)
        assert len(levels) > 0
        assert all(isinstance(l, int) for l in levels)


class TestAutoEncoderKLConfig:
    """Tests for AutoencoderKLConfig dataclass."""

    def test_lfq_quantizer_uses_quantizer_feature_dim(self) -> None:
        """LFQ should match the feature slice passed by tokenizer model call sites."""
        model = _build_minimal_autoencoder(
            latent_channels=8,
            use_quantizer=True,
            quantizer_type="lfq",
            quantizer_codebook_size=16,
            quantizer_feature_dim=4,
        )

        assert model.quantizer.dim == 4


class _FakeEncoder(torch.nn.Module):
    instances: list["_FakeEncoder"] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__()
        del args
        self.init_kwargs: dict[str, object] = dict(kwargs)
        _FakeEncoder.instances.append(self)


class _FakeDecoder(torch.nn.Module):
    instances: list["_FakeDecoder"] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__()
        del args
        self.init_kwargs: dict[str, object] = dict(kwargs)
        _FakeDecoder.instances.append(self)


class _TemporalFakeDecoder(torch.nn.Module):
    instances: list["_TemporalFakeDecoder"] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__()
        del args
        self.init_kwargs: dict[str, object] = dict(kwargs)
        self.calls: list[dict[str, object]] = []
        _TemporalFakeDecoder.instances.append(self)

    def forward(
        self,
        x: SparseTensor,
        kv_cache: dict[str, object] | None = None,
        kv_cache_size: int | None = None,
        kv_cache_detach: bool = True,
        temporal_causal_mask: bool = False,
    ) -> tuple[SparseTensor, dict[str, object]]:
        if kv_cache is None:
            kv_cache = {}

        if temporal_causal_mask:
            output_feats = torch.empty_like(x.feats)
            for timestep in torch.unique(x.coords[:, 1], sorted=True).tolist():
                prefix_mask = x.coords[:, 1] <= timestep
                query_mask = x.coords[:, 1] == timestep
                context_scalar = x.feats[prefix_mask].mean()
                output_feats[query_mask] = x.feats[query_mask] + context_scalar
            output = x.replace(output_feats)
            combined = x
        else:
            cached_prefix = kv_cache.get("cached")
            combined = x if cached_prefix is None else x.concat_temporal_at_batch_start(cached_prefix)
            context_scalar = combined.feats.mean()
            output = x.replace(x.feats + context_scalar)

        self.calls.append(
            {
                "coords": x.coords.clone(),
                "combined_coords": combined.coords.clone(),
                "kv_cache_size": kv_cache_size,
                "kv_cache_detach": kv_cache_detach,
                "temporal_causal_mask": temporal_causal_mask,
            }
        )

        updated_cache: dict[str, object] = {}
        if not temporal_causal_mask and kv_cache_size is not None and kv_cache_size > 0:
            cached = combined.get_last_k_timesteps(kv_cache_size)
            if kv_cache_detach:
                cached = cached.detach()
            updated_cache["cached"] = cached

        return output, updated_cache


def _build_minimal_autoencoder(**overrides: object) -> AutoencoderKL:
    from cosmos_framework.compatibility.diffusers.uniae import AutoencoderKL

    config = {
        "patch_size": (1, 1, 1),
        "in_channels": 1,
        "out_channels": 1,
        "latent_channels": 1,
        "encoder_model_channels": 8,
        "encoder_num_blocks": 1,
        "encoder_num_heads": 1,
        "encoder_mlp_channels": 8,
        "encoder_pe_mode": "rope",
        "encoder_qk_rms_norm": False,
        "encoder_use_bias": False,
        "encoder_use_rms_norm": True,
        "decoder_model_channels": 8,
        "decoder_num_blocks": 1,
        "decoder_num_heads": 1,
        "decoder_mlp_channels": 8,
        "decoder_pe_mode": "rope",
        "decoder_qk_rms_norm": False,
        "decoder_use_bias": False,
        "decoder_use_rms_norm": True,
        "use_decoder": True,
        "use_quantizer": False,
        "use_text_alignment": False,
        "use_post_text_alignment": False,
        "use_text_decoder": False,
        "pretrained_model_name": None,
        "random_num_sample_frames_batch_sizes": None,
        "use_dual_latent": False,
    }
    config.update(overrides)
    return AutoencoderKL(**config)


def test_autoencoder_propagates_text_projector_and_position_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AutoencoderKL must pass both opt-in text-decoder settings to the wrapper."""
    from cosmos_framework.runtime.manifests import tokenizer_uniae_text as text_decoder_module

    captured: dict[str, object] = {}

    class _CapturingTextDecoderWrapper(torch.nn.Module):
        def __init__(self, **kwargs: object) -> None:
            super().__init__()
            captured.update(kwargs)

    monkeypatch.setattr(text_decoder_module, "TextDecoderWrapper", _CapturingTextDecoderWrapper)

    model = _build_minimal_autoencoder(
        use_text_decoder=True,
        text_decoder_model_name="fake/nemotron",
        text_decoder_family="nemotron_2b",
        spatial_pool_size=2,
        text_decoder_projector_intermediate_size=11520,
        text_decoder_position_embedding_mode="mrope",
        text_decoder_use_image_position_embeddings=False,
        text_decoder_use_distinct_media_tokens=True,
        text_decoder_packed_attention_backend="natten",
    )

    assert isinstance(model.text_decoder_wrapper, _CapturingTextDecoderWrapper)
    assert captured["projector_intermediate_size"] == 11520
    assert captured["position_embedding_mode"] == "mrope"
    assert captured["use_image_position_embeddings"] is False
    assert captured["use_distinct_media_tokens"] is True


def _make_temporal_sparse(values: list[float]) -> SparseTensor:
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

    feats = torch.tensor(values, dtype=torch.float32).unsqueeze(1)
    coords = torch.tensor(
        [[0, timestep, 0, 0, 0] for timestep in range(len(values))],
        dtype=torch.int32,
    )
    return SparseTensor(feats=feats, coords=coords)


def _make_spatial_sparse(height: int, width: int, embed_dim: int = 8, batch_size: int = 1) -> SparseTensor:
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

    coords: list[list[int]] = []
    for batch_idx in range(batch_size):
        for x_coord in range(height):
            for y_coord in range(width):
                coords.append([batch_idx, 0, x_coord, y_coord, 0])

    coords_tensor = torch.tensor(coords, dtype=torch.int32)
    feats = torch.randn(coords_tensor.shape[0], embed_dim)
    return SparseTensor(feats=feats, coords=coords_tensor)


def _patch_reference_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

    monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
    monkeypatch.setattr(
        attention_modules,
        "tensor_varlen_scaled_dot_product_attention",
        _reference_tensor_varlen_attention,
    )


def _patch_random_choice_sequence(
    monkeypatch: pytest.MonkeyPatch,
    values: list[int],
) -> list[list[int]]:
    import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

    value_iterator = iter(values)
    choice_calls: list[list[int]] = []

    def _choice(options: list[int]) -> int:
        choice_calls.append(list(options))
        return next(value_iterator)

    monkeypatch.setattr(sparse_autoencoder.np.random, "choice", _choice)
    return choice_calls


@pytest.mark.CPU
class TestAutoencoderBatchSlicing:
    def test_sliced_encode_and_decode_match_batched_execution(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            DiagonalGaussianDistribution,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            batch_tensor_to_sparse,
        )

        _patch_reference_attention(monkeypatch)
        torch.manual_seed(17)
        model = _build_minimal_autoencoder()
        model.eval()
        inputs = torch.tensor(
            [0.25, 0.5, 0.75, 1.0, -0.25, -0.5, -0.75, -1.0],
            dtype=torch.float32,
        ).reshape(2, 4, 1, 1, 1)  # [B,T,H,W,C]

        with torch.inference_mode():
            model.disable_slicing()
            batched_moments, batched_image_features, batched_encoder_output = model.encode(
                inputs,
                normalize=True,
                compute_image_feat=True,
            )
            latent_features = DiagonalGaussianDistribution(batched_moments).mode()  # [N,C]
            latent = batched_moments.replace(latent_features)  # [B,*S,C]
            batched_decoded = model.decode(latent, training=False).sample  # [B,*S,Cout]
            batched_decoded_tensor = model.decode(
                latent,
                training=False,
                return_batched_tensor=True,
            ).sample  # [B,H,W,C]

            model.enable_slicing()
            sliced_moments, sliced_image_features, sliced_encoder_output = model.encode(
                inputs,
                normalize=True,
                compute_image_feat=True,
            )
            sparse_inputs = batch_tensor_to_sparse(inputs, model.patch_size)  # [B,*S,C]
            sliced_sparse_moments, sliced_sparse_image_features, sliced_sparse_encoder_output = model.encode(
                sparse_inputs,
                normalize=True,
                compute_image_feat=True,
            )
            sliced_decoded = model.decode(latent, training=False).sample  # [B,*S,Cout]
            sliced_decoded_tensor = model.decode(
                latent,
                training=False,
                return_batched_tensor=True,
            ).sample  # [B,H,W,C]
            sliced_decoded_tuple = model.decode(
                latent,
                return_dict=False,
                training=False,
            )  # tuple[[B,*S,Cout]]

        assert batched_image_features is not None
        assert sliced_image_features is not None
        assert sliced_sparse_image_features is not None
        torch.testing.assert_close(sliced_moments.feats, batched_moments.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_moments.coords, batched_moments.coords)
        torch.testing.assert_close(sliced_image_features, batched_image_features, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_sparse_image_features, batched_image_features, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_encoder_output.feats, batched_encoder_output.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_encoder_output.coords, batched_encoder_output.coords)
        torch.testing.assert_close(sliced_sparse_moments.feats, batched_moments.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            sliced_sparse_encoder_output.feats,
            batched_encoder_output.feats,
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(sliced_decoded.feats, batched_decoded.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_decoded.coords, batched_decoded.coords)
        torch.testing.assert_close(sliced_decoded_tensor, batched_decoded_tensor, atol=1e-6, rtol=1e-6)
        assert isinstance(sliced_decoded_tuple, tuple)
        assert isinstance(sliced_decoded_tuple[0], SparseTensor)
        torch.testing.assert_close(sliced_decoded_tuple[0].feats, batched_decoded.feats, atol=1e-6, rtol=1e-6)

    def test_sliced_training_encode_reuses_one_random_temporal_window(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import sparse_cat

        _patch_reference_attention(monkeypatch)
        torch.manual_seed(23)
        model = _build_minimal_autoencoder(
            random_num_sample_frames_batch_sizes=[1, 3],
            fuse_encoder_temporal_batches=True,
        )
        model.train()
        sparse_inputs = sparse_cat(
            [
                _make_temporal_sparse([0.25, 0.5, 0.75, 1.0]),
                _make_temporal_sparse([-0.25, -0.5, -0.75]),
            ],
            dim=0,
        )  # [B,*S,C]
        sparse_inputs._scale = (2, 3, 4, 5)

        choice_calls = _patch_random_choice_sequence(monkeypatch, [1, 3])
        with torch.no_grad():
            model.disable_slicing()
            batched_moments, _, batched_encoder_output = model.encode(
                sparse_inputs,
                compute_image_feat=False,
            )

        assert choice_calls == [[1, 3]]

        choice_calls = _patch_random_choice_sequence(monkeypatch, [1, 3])
        with torch.no_grad():
            model.enable_slicing()
            sliced_moments, _, sliced_encoder_output = model.encode(
                sparse_inputs,
                compute_image_feat=False,
            )

        assert choice_calls == [[1, 3]]
        torch.testing.assert_close(sliced_moments.feats, batched_moments.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_moments.coords, batched_moments.coords)
        torch.testing.assert_close(sliced_encoder_output.feats, batched_encoder_output.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_encoder_output.coords, batched_encoder_output.coords)
        assert [batch_slice.stop - batch_slice.start for batch_slice in sliced_moments.layout] == [4, 3]
        assert sliced_moments._scale == batched_moments._scale == (2, 3, 4, 5)

    def test_sliced_training_decode_reuses_one_random_temporal_window(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import sparse_cat

        _patch_reference_attention(monkeypatch)
        torch.manual_seed(29)
        model = _build_minimal_autoencoder(random_num_sample_frames_batch_sizes=[1, 3])
        model.eval()
        latent = sparse_cat(
            [
                _make_temporal_sparse([0.25, 0.5, 0.75, 1.0]),
                _make_temporal_sparse([-0.25, -0.5, -0.75]),
            ],
            dim=0,
        )  # [B,*S,C]
        latent._scale = (2, 3, 4, 5)

        choice_calls = _patch_random_choice_sequence(monkeypatch, [1, 3])
        with torch.inference_mode():
            model.disable_slicing()
            batched_decoded = model.decode(latent, training=True).sample  # [B,*S,Cout]

        assert choice_calls == [[1, 3]]

        choice_calls = _patch_random_choice_sequence(monkeypatch, [1, 3])
        with torch.inference_mode():
            model.enable_slicing()
            sliced_decoded = model.decode(latent, training=True).sample  # [B,*S,Cout]

        assert choice_calls == [[1, 3]]
        torch.testing.assert_close(sliced_decoded.feats, batched_decoded.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_decoded.coords, batched_decoded.coords)
        assert [batch_slice.stop - batch_slice.start for batch_slice in sliced_decoded.layout] == [4, 3]
        assert sliced_decoded._scale == batched_decoded._scale

    def test_sliced_sparse_batch_with_empty_element_matches_batched_execution(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.runtime.manifests.tokenizer_uniae as sparse_autoencoder
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            DiagonalGaussianDistribution,
        )

        _patch_reference_attention(monkeypatch)
        warning_messages: list[str] = []
        monkeypatch.setattr(sparse_autoencoder.logging, "warning", warning_messages.append)
        torch.manual_seed(31)
        model = _build_minimal_autoencoder()
        model.eval()
        sparse_inputs = SparseTensor(
            feats=torch.tensor([[0.25], [0.75]], dtype=torch.float32),  # [N,C]
            coords=torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [2, 0, 0, 0, 0],
                ],
                dtype=torch.int32,
            ),  # [N,5]
            shape=torch.Size([3, 1]),
            scale=(2, 3, 4, 5),
            has_special_tokens=False,
        )
        empty_middle = sparse_inputs[1]  # [1,*S,C]

        assert empty_middle.shape == torch.Size([1, 1])
        assert empty_middle.layout == [slice(0, 0)]
        assert empty_middle.feats.shape == (0, 1)
        assert empty_middle.coords.shape == (0, 5)
        assert empty_middle._scale == (2, 3, 4, 5)
        assert empty_middle.has_special_tokens() is False

        mixed_special_inputs = SparseTensor(
            feats=torch.tensor([[0.5], [1.0]], dtype=torch.float32),  # [N,C]
            coords=torch.tensor(
                [
                    [0, -1, -1, -1, -1],
                    [1, 0, 0, 0, 0],
                ],
                dtype=torch.int32,
            ),  # [N,5]
            has_special_tokens=True,
        )
        regular_only = mixed_special_inputs[1]  # [1,*S,C]
        assert regular_only.has_special_tokens() is False

        with torch.inference_mode():
            model.disable_slicing()
            batched_moments, batched_image_features, batched_encoder_output = model.encode(
                sparse_inputs,
                compute_image_feat=True,
            )
            latent_features = DiagonalGaussianDistribution(batched_moments).mode()  # [N,C]
            latent = batched_moments.replace(latent_features)  # [B,*S,C]
            batched_decoded = model.decode(latent, training=False).sample  # [B,*S,Cout]

            model.enable_slicing()
            sliced_moments, sliced_image_features, sliced_encoder_output = model.encode(
                sparse_inputs,
                compute_image_feat=True,
            )
            sliced_decoded = model.decode(latent, training=False).sample  # [B,*S,Cout]
            sliced_decoded_images = model.decode(
                latent,
                training=False,
                return_batched_tensor=True,
            ).sample  # list[[T,C,H,W]]

        assert batched_image_features is not None
        assert sliced_image_features is not None
        assert isinstance(sliced_decoded_images, list)
        assert [tuple(image.shape) for image in sliced_decoded_images] == [
            (1, 1, 1, 1),
            (0, 1, 0, 0),
            (1, 1, 1, 1),
        ]
        torch.testing.assert_close(sliced_moments.feats, batched_moments.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_moments.coords, batched_moments.coords)
        torch.testing.assert_close(sliced_image_features, batched_image_features, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_encoder_output.feats, batched_encoder_output.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_encoder_output.coords, batched_encoder_output.coords)
        torch.testing.assert_close(sliced_decoded.feats, batched_decoded.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sliced_decoded.coords, batched_decoded.coords)
        assert [batch_slice.stop - batch_slice.start for batch_slice in sliced_moments.layout] == [1, 0, 1]
        assert [batch_slice.stop - batch_slice.start for batch_slice in sliced_decoded.layout] == [1, 0, 1]
        assert any("sparse encode batch contains empty elements" in message for message in warning_messages)
        assert any("sparse decode batch contains empty elements" in message for message in warning_messages)

    def test_decode_rejects_dense_latent_with_actionable_error(self) -> None:
        model = _build_minimal_autoencoder()
        dense_latent = torch.zeros(1, 1, 1, 1, 1)  # [B,T,H,W,C]

        with pytest.raises(ValueError, match="Convert the latent grid to a SparseTensor"):
            model.decode(dense_latent)


def _reference_sparse_attention(
    q: SparseTensor,
    k: SparseTensor | torch.Tensor,
    v: SparseTensor | torch.Tensor | None = None,
    temporal_causal_mask: bool = False,
    kv_seqlen: list[int] | None = None,
    **_: object,
) -> SparseTensor:
    out = torch.empty_like(q.feats)
    kv_offsets = None

    if v is None:
        if not isinstance(k, torch.Tensor):
            k, v = k.unbind(dim=1)
        else:
            raise ValueError("Packed tensor attention requires separate value tensor.")

    if isinstance(k, torch.Tensor):
        if temporal_causal_mask:
            raise NotImplementedError("Packed tensor reference attention does not support temporal_causal_mask.")
        assert isinstance(v, torch.Tensor)
        if kv_seqlen is None:
            kv_seqlen = [int(k.shape[0])]
        kv_offsets = [0]
        for seqlen in kv_seqlen:
            kv_offsets.append(kv_offsets[-1] + seqlen)

    for batch_idx in range(q.shape[0]):
        q_slice = q.layout[batch_idx]
        q_coords = q.coords[q_slice]
        q_feats = q.feats[q_slice]

        if isinstance(k, torch.Tensor):
            assert kv_offsets is not None
            k_start = kv_offsets[batch_idx]
            k_end = kv_offsets[batch_idx + 1]
            k_coords = None
            k_feats = k[k_start:k_end]
            v_feats = v[k_start:k_end]
        else:
            k_slice = k.layout[batch_idx]
            k_coords = k.coords[k_slice]
            k_feats = k.feats[k_slice]
            v_feats = v.feats[k_slice]

        for query_idx in range(q_feats.shape[0]):
            qi = q_feats[query_idx : query_idx + 1]
            if temporal_causal_mask:
                assert k_coords is not None
                query_time = int(q_coords[query_idx, 1].item())
                valid_mask = (k_coords[:, 1] < 0) | (k_coords[:, 1] <= query_time)
                ka = k_feats[valid_mask]
                va = v_feats[valid_mask]
            else:
                ka = k_feats
                va = v_feats

            scores = torch.einsum("qhc,khc->qhk", qi, ka) / math.sqrt(qi.shape[-1])
            weights = torch.softmax(scores, dim=-1)
            out[q_slice.start + query_idx] = torch.einsum("qhk,khc->qhc", weights, va)[0]

    return q.replace(out)


def _reference_tensor_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    max_q_seqlen: int,
    max_kv_seqlen: int,
) -> torch.Tensor:
    del max_q_seqlen, max_kv_seqlen
    q_offsets = cu_seqlens_q.tolist()
    kv_offsets = cu_seqlens_kv.tolist()
    output_chunks: list[torch.Tensor] = []

    for q_start, q_end, kv_start, kv_end in zip(q_offsets[:-1], q_offsets[1:], kv_offsets[:-1], kv_offsets[1:]):
        q_chunk = q[q_start:q_end].permute(1, 0, 2).unsqueeze(0)
        k_chunk = k[kv_start:kv_end].permute(1, 0, 2).unsqueeze(0)
        v_chunk = v[kv_start:kv_end].permute(1, 0, 2).unsqueeze(0)
        attended = torch.nn.functional.scaled_dot_product_attention(
            q_chunk,
            k_chunk,
            v_chunk,
            dropout_p=0.0,
            is_causal=False,
        )
        output_chunks.append(attended.squeeze(0).permute(1, 0, 2))

    return torch.cat(output_chunks, dim=0)


def _reference_dense_attention(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    **kwargs: object,
) -> torch.Tensor:
    del kwargs
    attended = F.scaled_dot_product_attention(
        query.permute(0, 2, 1, 3),
        key.permute(0, 2, 1, 3),
        value.permute(0, 2, 1, 3),
        dropout_p=0.0,
        is_causal=False,
    )
    return attended.permute(0, 2, 1, 3)


def _reference_tensor_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    max_q_seqlen: int,
    max_kv_seqlen: int,
) -> torch.Tensor:
    del max_q_seqlen, max_kv_seqlen

    out = torch.empty_like(q)
    q_offsets = cu_seqlens_q.tolist()
    kv_offsets = cu_seqlens_kv.tolist()

    for batch_idx in range(len(q_offsets) - 1):
        q_start, q_end = q_offsets[batch_idx], q_offsets[batch_idx + 1]
        kv_start, kv_end = kv_offsets[batch_idx], kv_offsets[batch_idx + 1]
        q_feats = q[q_start:q_end]
        k_feats = k[kv_start:kv_end]
        v_feats = v[kv_start:kv_end]
        scores = torch.einsum("qhc,khc->qhk", q_feats, k_feats) / math.sqrt(q_feats.shape[-1])
        weights = torch.softmax(scores, dim=-1)
        out[q_start:q_end] = torch.einsum("qhk,khc->qhc", weights, v_feats)

    return out


def _assert_parameter_grads_close(
    actual: torch.nn.Module,
    expected: torch.nn.Module,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> None:
    for (actual_name, actual_param), (expected_name, expected_param) in zip(
        actual.named_parameters(),
        expected.named_parameters(),
        strict=True,
    ):
        assert actual_name == expected_name
        if expected_param.grad is None:
            assert actual_param.grad is None
            continue
        assert actual_param.grad is not None
        torch.testing.assert_close(actual_param.grad, expected_param.grad, atol=atol, rtol=rtol)


class TestFusedTemporalBatches:
    """Validate the default-off independent temporal-segment fast path."""

    def test_padded_token_budget_preserves_order_and_bounds_every_group(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            _partition_consecutive_batches_by_padded_token_budget,
        )  # noqa: I001

        sequence_lengths = [9, 2, 17, 8, 8]
        ranges = _partition_consecutive_batches_by_padded_token_budget(sequence_lengths, max_padded_tokens=48)

        assert ranges == [(0, 2), (2, 4), (4, 5)]
        assert [index for start, end in ranges for index in range(start, end)] == list(range(len(sequence_lengths)))
        for start, end in ranges:
            padded_max = max(((sequence_lengths[index] + 7) // 8) * 8 for index in range(start, end))
            assert (end - start) * padded_max <= 48

    def test_padded_token_budget_rejects_one_oversized_attention_segment(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            _partition_consecutive_batches_by_padded_token_budget,
        )  # noqa: I001

        with pytest.raises(
            ValueError,
            match=r"One fused encoder attention segment exceeds.*segment=2, padded_tokens=56, limit=48",
        ):
            _partition_consecutive_batches_by_padded_token_budget([8, 16, 49], max_padded_tokens=48)

    def test_uncapped_fused_encoder_preserves_the_single_call_fast_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An inactive budget must not copy features or add another autograd node."""
        model = _build_minimal_autoencoder(fuse_encoder_temporal_batches=True)
        sparse = _make_temporal_sparse([0.5, -1.0, 2.0])
        encoder_inputs: list[SparseTensor] = []

        def _identity_encoder(value: SparseTensor) -> tuple[SparseTensor, dict[str, SparseTensor]]:
            encoder_inputs.append(value)
            return value, {}

        monkeypatch.setattr(model, "_run_main_encoder", _identity_encoder)
        output = model._encode_fused_temporal_batches(sparse, frame_batch_size=1)

        assert len(encoder_inputs) == 1
        assert encoder_inputs[0].feats.data_ptr() == sparse.feats.data_ptr()
        assert output.feats.data_ptr() == sparse.feats.data_ptr()

    def test_pack_preserves_rows_and_isolates_chunks(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (  # noqa: I001
            SparseTensor,
        )
        from cosmos_framework.compatibility.diffusers.uniae import AutoencoderKL

        coords = torch.tensor(
            [
                [0, 5, 0, 0, 0],
                [0, 6, 0, 0, 0],
                [0, 9, 0, 0, 0],
                [2, 5, 0, 0, 0],
                [2, 8, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        feats = torch.arange(5, dtype=torch.float32).unsqueeze(1)
        sparse = SparseTensor(
            feats=feats,
            coords=coords,
            shape=torch.Size([4, 1]),
            has_special_tokens=False,
        )

        packed = AutoencoderKL._pack_independent_temporal_batches(sparse, frame_batch_size=2)

        expected_coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [1, 0, 0, 0, 0],
                [2, 0, 0, 0, 0],
                [3, 1, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        assert packed.shape[0] == 4
        assert torch.equal(packed.coords, expected_coords)
        assert packed.feats.data_ptr() == sparse.feats.data_ptr()
        assert packed.get_batch_seq_lens() == [2, 1, 1, 1]

    def test_pack_rejects_noncanonical_row_order(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (  # noqa: I001
            SparseTensor,
        )
        from cosmos_framework.compatibility.diffusers.uniae import AutoencoderKL

        sparse = SparseTensor(
            feats=torch.ones(3, 1),
            coords=torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [0, 2, 0, 0, 0],
                    [0, 1, 0, 0, 0],
                ],
                dtype=torch.int32,
            ),
        )

        with pytest.raises(ValueError, match="ordered by batch"):
            AutoencoderKL._pack_independent_temporal_batches(sparse, frame_batch_size=2)

    def test_encoder_and_decoder_flags_are_serialized(self) -> None:
        model = _build_minimal_autoencoder(
            fuse_encoder_temporal_batches=True,
            fuse_decoder_temporal_batches=True,
            encoder_fused_max_padded_tokens=16,
        )

        assert model.fuse_encoder_temporal_batches is True
        assert model.fuse_decoder_temporal_batches is True
        assert model.encoder_fused_max_padded_tokens == 16
        assert model.config.fuse_encoder_temporal_batches is True
        assert model.config.fuse_decoder_temporal_batches is True
        assert model.config.encoder_fused_max_padded_tokens == 16

    def test_encoder_padded_token_budget_requires_temporal_fusion(self) -> None:
        with pytest.raises(ValueError, match="requires fuse_encoder_temporal_batches=True"):
            _build_minimal_autoencoder(encoder_fused_max_padded_tokens=16)

    def test_unsupported_paths_fall_back(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        model = _build_minimal_autoencoder(
            fuse_encoder_temporal_batches=True,
            fuse_decoder_temporal_batches=True,
        )
        regular = _make_temporal_sparse([1.0, 2.0])
        decoder_kwargs = {
            "training": True,
            "frame_batch_size": 2,
            "frame_batch_strides": 2,
            "kv_cache_size": 0,
            "discrete_decoder": False,
        }
        assert model._can_fuse_encoder_temporal_batches(regular)
        assert model._can_fuse_decoder_temporal_batches(regular, model.decoder, **decoder_kwargs)

        empty = SparseTensor(
            feats=regular.feats[:0],
            coords=regular.coords[:0],
            has_special_tokens=False,
        )
        assert not model._can_fuse_encoder_temporal_batches(empty)
        assert not model._can_fuse_decoder_temporal_batches(empty, model.decoder, **decoder_kwargs)

        special_coords = regular.coords.clone()
        special_coords[0, 1:] = -1
        with_special_token = SparseTensor(
            feats=regular.feats,
            coords=special_coords,
            has_special_tokens=True,
        )
        assert not model._can_fuse_encoder_temporal_batches(with_special_token)
        assert not model._can_fuse_decoder_temporal_batches(
            with_special_token,
            model.decoder,
            **decoder_kwargs,
        )
        assert not model._can_fuse_decoder_temporal_batches(
            regular,
            model.decoder,
            **{**decoder_kwargs, "training": False},
        )
        assert not model._can_fuse_decoder_temporal_batches(
            regular,
            model.decoder,
            **{**decoder_kwargs, "frame_batch_strides": 1},
        )
        assert not model._can_fuse_decoder_temporal_batches(
            regular,
            model.decoder,
            **{**decoder_kwargs, "kv_cache_size": 1},
        )
        assert not model._can_fuse_decoder_temporal_batches(
            regular,
            model.decoder,
            **{**decoder_kwargs, "discrete_decoder": True},
        )

        model.decoder_temporal_mode = "causal_mask"
        assert not model._can_fuse_decoder_temporal_batches(regular, model.decoder, **decoder_kwargs)
        model.decoder_temporal_mode = "bidirectional"
        model.use_dual_latent = True
        assert not model._can_fuse_decoder_temporal_batches(regular, model.decoder, **decoder_kwargs)

    @pytest.mark.parametrize(("dense_backend", "use_checkpoint"), [("disabled", False), ("varlen", True)])
    def test_encoder_matches_serial_outputs_and_gradients(
        self,
        dense_backend: str,
        use_checkpoint: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import sparse_cat

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(
            attention_modules,
            "tensor_varlen_scaled_dot_product_attention",
            _reference_tensor_varlen_attention,
        )
        torch.manual_seed(7)
        serial_model = _build_minimal_autoencoder(
            random_num_sample_frames_batch_sizes=[2],
            encoder_use_checkpoint=use_checkpoint,
            decoder_use_checkpoint=False,
            encoder_dense_train_backend=dense_backend,
            fuse_encoder_temporal_batches=False,
        )
        fused_model = deepcopy(serial_model)
        fused_model.fuse_encoder_temporal_batches = True
        serial_model.train()
        fused_model.train()

        sparse = sparse_cat(
            [
                _make_temporal_sparse([0.5, -1.0, 2.0, 1.5, -0.5]),
                _make_temporal_sparse([3.0, -2.0, 0.25]),
            ],
            dim=0,
        )
        serial_feats = sparse.feats.detach().clone().requires_grad_(True)
        fused_feats = sparse.feats.detach().clone().requires_grad_(True)
        serial_output = serial_model.encode(sparse.replace(serial_feats), compute_image_feat=False)[2].feats
        fused_output = fused_model.encode(sparse.replace(fused_feats), compute_image_feat=False)[2].feats
        serial_output.square().sum().backward()
        fused_output.square().sum().backward()

        torch.testing.assert_close(fused_output, serial_output, atol=1e-6, rtol=1e-6)
        # Packing changes FP32 reduction grouping, so use the same tolerance as parameter gradients.
        torch.testing.assert_close(fused_feats.grad, serial_feats.grad, atol=1e-5, rtol=1e-5)
        _assert_parameter_grads_close(fused_model.encoder, serial_model.encoder)

    def test_workspace_capped_encoder_matches_uncapped_outputs_and_gradients(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Splitting independent segments must preserve the fused encoder objective."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import sparse_cat

        _patch_reference_attention(monkeypatch)
        torch.manual_seed(13)
        uncapped_model = _build_minimal_autoencoder(
            random_num_sample_frames_batch_sizes=[2],
            encoder_use_checkpoint=True,
            decoder_use_checkpoint=False,
            encoder_dense_train_backend="varlen",
            fuse_encoder_temporal_batches=True,
            use_ragged_varlen_train_path=True,
        )
        capped_model = deepcopy(uncapped_model)
        capped_model.encoder_fused_max_padded_tokens = 8
        uncapped_model.train()
        capped_model.train()

        sparse = sparse_cat(
            [
                _make_temporal_sparse([0.5, -1.0, 2.0, 1.5, -0.5]),
                _make_temporal_sparse([3.0, -2.0, 0.25]),
            ],
            dim=0,
        )
        uncapped_feats = sparse.feats.detach().clone().requires_grad_(True)
        capped_feats = sparse.feats.detach().clone().requires_grad_(True)
        uncapped_output = uncapped_model.encode(sparse.replace(uncapped_feats), compute_image_feat=False)[2].feats
        capped_output = capped_model.encode(sparse.replace(capped_feats), compute_image_feat=False)[2].feats
        uncapped_output.square().sum().backward()
        capped_output.square().sum().backward()

        torch.testing.assert_close(capped_output, uncapped_output, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(capped_feats.grad, uncapped_feats.grad, atol=1e-5, rtol=1e-5)
        _assert_parameter_grads_close(capped_model.encoder, uncapped_model.encoder)
        assert capped_model._logged_encoder_fusion_split is True

    def test_encoder_matches_s4_joint_pe_on_ragged_spatial_grids(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(
            attention_modules,
            "tensor_varlen_scaled_dot_product_attention",
            _reference_tensor_varlen_attention,
        )
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
        torch.manual_seed(19)
        serial_model = _build_minimal_autoencoder(
            random_num_sample_frames_batch_sizes=[2],
            encoder_pe_mode="joint",
            encoder_use_bias=True,
            encoder_use_rms_norm=False,
            encoder_use_checkpoint=True,
            decoder_use_checkpoint=False,
            encoder_dense_train_backend="auto",
            fuse_encoder_temporal_batches=False,
        )
        fused_model = deepcopy(serial_model)
        fused_model.fuse_encoder_temporal_batches = True
        serial_model.train()
        fused_model.train()

        coords: list[list[int]] = []
        for timestep, (height, width) in enumerate([(2, 2), (2, 2), (1, 2), (1, 2), (2, 1)]):
            for x_coord in range(height):
                for y_coord in range(width):
                    coords.append([0, timestep, x_coord, y_coord, 0])
        for timestep in range(3):
            for y_coord in range(2):
                coords.append([1, timestep, 0, y_coord, 0])
        coords_tensor = torch.tensor(coords, dtype=torch.int32)
        feats = torch.randn(len(coords), 1)
        serial_feats = feats.clone().requires_grad_()
        fused_feats = feats.clone().requires_grad_()
        serial_input = SparseTensor(feats=serial_feats, coords=coords_tensor)
        fused_input = SparseTensor(feats=fused_feats, coords=coords_tensor.clone())

        serial_output = serial_model.encode(serial_input, compute_image_feat=False)[2].feats
        fused_output = fused_model.encode(fused_input, compute_image_feat=False)[2].feats
        serial_output.square().sum().backward()
        fused_output.square().sum().backward()

        torch.testing.assert_close(fused_output, serial_output, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(fused_feats.grad, serial_feats.grad, atol=1e-5, rtol=1e-5)
        _assert_parameter_grads_close(fused_model.encoder, serial_model.encoder)

    @pytest.mark.parametrize(("dense_backend", "use_checkpoint"), [("disabled", False), ("varlen", True)])
    def test_decoder_matches_serial_outputs_and_gradients(
        self,
        dense_backend: str,
        use_checkpoint: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules import sparse_cat

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(
            attention_modules,
            "tensor_varlen_scaled_dot_product_attention",
            _reference_tensor_varlen_attention,
        )
        torch.manual_seed(29)
        serial_model = _build_minimal_autoencoder(
            random_num_sample_frames_batch_sizes=[2],
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=use_checkpoint,
            decoder_dense_train_backend=dense_backend,
            fuse_decoder_temporal_batches=False,
        )
        fused_model = deepcopy(serial_model)
        fused_model.fuse_decoder_temporal_batches = True
        serial_model.train()
        fused_model.train()

        sparse = sparse_cat(
            [
                _make_temporal_sparse([0.5, -1.0, 2.0, 1.5, -0.5]),
                _make_temporal_sparse([3.0, -2.0, 0.25]),
            ],
            dim=0,
        )
        serial_feats = sparse.feats.detach().clone().requires_grad_(True)
        fused_feats = sparse.feats.detach().clone().requires_grad_(True)
        serial_output = serial_model.decode(sparse.replace(serial_feats), training=True).sample.feats
        fused_output = fused_model.decode(sparse.replace(fused_feats), training=True).sample.feats
        serial_output.square().sum().backward()
        fused_output.square().sum().backward()

        torch.testing.assert_close(fused_output, serial_output, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(fused_feats.grad, serial_feats.grad, atol=1e-6, rtol=1e-6)
        _assert_parameter_grads_close(fused_model.decoder, serial_model.decoder)


class TestAutoencoderQuantizerConfiguration:
    def test_rq_quantizer_honors_configured_codebook_depth(self) -> None:
        model = _build_minimal_autoencoder(
            use_quantizer=True,
            quantizer_type="rq",
            quantizer_num_codebooks=3,
            quantizer_codebook_size=8,
        )

        assert tuple(model.quantizer.code_shape) == (16, 16, 3)
        assert len(model.quantizer.codebooks) == 3


class TestAutoencoderCheckpointOverrides:
    def test_encoder_and_decoder_checkpoint_flags_override_shared_flag(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

        _FakeEncoder.instances.clear()
        _FakeDecoder.instances.clear()
        monkeypatch.setattr(tokenizer_uniae, "Encoder", _FakeEncoder)
        monkeypatch.setattr(sparse_autoencoder, "Decoder", _FakeDecoder)

        model = uniae_compat.AutoencoderKL(
            patch_size=(1, 8, 8),
            in_channels=192,
            out_channels=192,
            latent_channels=8,
            encoder_model_channels=32,
            encoder_num_blocks=1,
            encoder_mlp_channels=64,
            decoder_model_channels=32,
            decoder_num_blocks=1,
            decoder_mlp_channels=64,
            use_decoder=True,
            use_text_decoder=False,
            use_checkpoint=True,
            encoder_use_checkpoint=True,
            decoder_use_checkpoint=False,
            encoder_dense_train_backend="batched",
            decoder_dense_train_backend="varlen",
        )

        assert model.encoder_use_checkpoint is True
        assert model.decoder_use_checkpoint is False
        assert len(_FakeEncoder.instances) == 1
        assert len(_FakeDecoder.instances) == 1
        assert _FakeEncoder.instances[0].init_kwargs["use_checkpoint"] is True
        assert _FakeDecoder.instances[0].init_kwargs["use_checkpoint"] is False
        assert _FakeEncoder.instances[0].init_kwargs["dense_train_backend"] == "batched"
        assert _FakeDecoder.instances[0].init_kwargs["dense_train_backend"] == "varlen"

    def test_state_dict_is_compatible_between_bidirectional_and_causal_decoder_modes(self) -> None:
        bidirectional = _build_minimal_autoencoder()
        causal_mask = _build_minimal_autoencoder(
            decoder_temporal_mode="causal_mask",
            decoder_temporal_query_latent_steps=1,
            decoder_temporal_cache_latent_steps=None,
            decoder_temporal_detach_cache=True,
        )

        causal_mask.load_state_dict(bidirectional.state_dict(), strict=True)


class TestInferencePerformanceGuards:
    def test_eval_encode_ignores_random_frame_batch_sampling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

        model = _build_minimal_autoencoder(
            random_num_sample_frames_batch_sizes=[1, 2, 3],
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        model.eval()
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])

        class _NoOpEncoder(torch.nn.Module):
            def forward(
                self,
                x: SparseTensor,
                kv_cache: dict[str, object] | None = None,
            ) -> tuple[SparseTensor, dict[str, object]]:
                del kv_cache
                return x.replace(x.feats.repeat(1, 8)), {}

        model.encoder = _NoOpEncoder()

        def _unexpected_choice(options: list[int]) -> int:
            raise AssertionError(f"np.random.choice should not run during eval, got {options}")

        monkeypatch.setattr(sparse_autoencoder.np.random, "choice", _unexpected_choice)

        model.encode(latent, compute_image_feat=False)

    def test_train_encode_still_uses_random_frame_batch_sampling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

        model = _build_minimal_autoencoder(
            random_num_sample_frames_batch_sizes=[1, 2, 3],
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        model.train()
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])
        choice_calls: list[list[int]] = []

        class _NoOpEncoder(torch.nn.Module):
            def forward(
                self,
                x: SparseTensor,
                kv_cache: dict[str, object] | None = None,
            ) -> tuple[SparseTensor, dict[str, object]]:
                del kv_cache
                return x.replace(x.feats.repeat(1, 8)), {}

        model.encoder = _NoOpEncoder()

        def _record_choice(options: list[int]) -> int:
            choice_calls.append(list(options))
            return options[-1]

        monkeypatch.setattr(sparse_autoencoder.np.random, "choice", _record_choice)

        model.encode(latent, compute_image_feat=False)

        assert choice_calls == [[1, 2, 3]]

    def test_encoder_uses_block_no_cache_fast_path_when_cache_disabled(self) -> None:
        from cosmos_framework.runtime.manifests.tokenizer_uniae import Encoder

        encoder = Encoder(
            in_channels=1,
            model_channels=8,
            num_blocks=1,
            num_heads=1,
            mlp_channels=8,
            pe_mode="rope",
            use_checkpoint=False,
            qk_rms_norm=False,
            use_bias=False,
            use_rms_norm=True,
            pretrained_model=None,
            concat_latent=None,
            use_head=False,
        )
        sample = _make_temporal_sparse([1.0, 2.0])
        block = encoder.blocks[0]
        forward_no_cache_calls = 0

        def _forward_no_cache(x: SparseTensor, temporal_causal_mask: bool = False) -> SparseTensor:
            nonlocal forward_no_cache_calls
            assert temporal_causal_mask is False
            forward_no_cache_calls += 1
            return x

        def _unexpected_forward(*args: object, **kwargs: object) -> tuple[SparseTensor, dict[str, object]]:
            raise AssertionError("encoder should not use KV-cache block path when cache is disabled")

        block.forward_no_cache = _forward_no_cache  # type: ignore[method-assign]
        block.forward = _unexpected_forward  # type: ignore[method-assign]

        encoded, kv_cache = encoder(sample)

        assert encoded.feats.shape[0] == sample.feats.shape[0]
        assert forward_no_cache_calls == 1
        assert kv_cache == {}

    def test_zero_position_embedding_scale_skips_sparse_ape(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Joint mode must retain RoPE while omitting additive learned APE at scale zero."""
        from cosmos_framework.runtime.manifests.tokenizer_uniae import Encoder

        encoder = Encoder(
            in_channels=1,
            model_channels=8,
            num_blocks=1,
            num_heads=1,
            mlp_channels=8,
            pe_mode="joint",
            position_embedding_scale=0.0,
            use_checkpoint=False,
            qk_rms_norm=False,
            use_bias=False,
            use_rms_norm=True,
            pretrained_model=None,
            concat_latent=None,
            use_head=False,
        )
        sample = _make_temporal_sparse([1.0, 2.0])
        block = encoder.blocks[0]

        def _unexpected_position_embedding(*_args: object, **_kwargs: object) -> SparseTensor:
            raise AssertionError("scale-zero APE must not execute")

        def _forward_no_cache(x: SparseTensor, temporal_causal_mask: bool = False) -> SparseTensor:
            assert temporal_causal_mask is False
            return x

        monkeypatch.setattr(encoder.pos_embedder, "forward", _unexpected_position_embedding)
        block.forward_no_cache = _forward_no_cache  # type: ignore[method-assign]

        encoded, kv_cache = encoder(sample)

        assert encoder.position_embedding_scale == 0.0
        assert any(getattr(candidate.attn, "use_rope", False) for candidate in encoder.blocks)
        assert encoded.feats.shape[0] == sample.feats.shape[0]
        assert kv_cache == {}

    def test_encoder_uses_tensor_no_cache_fast_path_in_eval(self) -> None:
        from cosmos_framework.runtime.manifests.tokenizer_uniae import Encoder

        encoder = Encoder(
            in_channels=1,
            model_channels=8,
            num_blocks=1,
            num_heads=1,
            mlp_channels=8,
            pe_mode="rope",
            use_checkpoint=False,
            qk_rms_norm=False,
            use_bias=False,
            use_rms_norm=True,
            pretrained_model=None,
            concat_latent=None,
            use_head=False,
        )
        encoder.eval()
        sample = _make_temporal_sparse([1.0, 2.0])
        block = encoder.blocks[0]
        forward_tensor_calls = 0

        def _forward_tensor_no_cache(
            feats: torch.Tensor,
            q_seqlen: list[int],
            cu_seqlens_q: torch.Tensor,
            max_q_seqlen: int,
            q_freqs_cis: torch.Tensor | None = None,
        ) -> torch.Tensor:
            nonlocal forward_tensor_calls
            assert q_seqlen == [2]
            assert max_q_seqlen == 2
            assert cu_seqlens_q.tolist() == [0, 2]
            assert q_freqs_cis is not None
            forward_tensor_calls += 1
            return feats

        def _unexpected_forward_no_cache(*args: object, **kwargs: object) -> SparseTensor:
            del args, kwargs
            raise AssertionError("encoder eval fast path should use tensor no-cache block path")

        block.forward_tensor_no_cache = _forward_tensor_no_cache  # type: ignore[method-assign]
        block.forward_no_cache = _unexpected_forward_no_cache  # type: ignore[method-assign]

        encoded, kv_cache = encoder(sample)

        assert encoded.feats.shape[0] == sample.feats.shape[0]
        assert forward_tensor_calls == 1
        assert kv_cache == {}

    def test_decoder_uses_tensor_flat_kv_fast_path_in_eval(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import Decoder

        decoder = Decoder(
            in_channels=1,
            out_channels=1,
            model_channels=8,
            num_blocks=1,
            num_heads=1,
            mlp_channels=8,
            pe_mode="rope",
            use_checkpoint=False,
            qk_rms_norm=False,
            use_bias=False,
            use_rms_norm=True,
            multiscale=None,
            multiscale_outputs=None,
        )
        decoder.eval()
        sample = _make_temporal_sparse([1.0])
        block = decoder.blocks[0]
        forward_tensor_flat_kv_calls = 0

        def _forward_tensor_flat_kv(
            feats: torch.Tensor,
            current_times: torch.Tensor,
            q_seqlen: list[int],
            cu_seqlens_q: torch.Tensor,
            max_q_seqlen: int,
            kv_cache: dict[str, object] | None = None,
            kv_cache_size: int | None = None,
            kv_cache_detach: bool = True,
            q_freqs_cis: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, dict[str, object]]:
            nonlocal forward_tensor_flat_kv_calls
            assert current_times.tolist() == [0]
            assert q_seqlen == [1]
            assert cu_seqlens_q.tolist() == [0, 1]
            assert max_q_seqlen == 1
            assert kv_cache_size == 1
            assert kv_cache_detach is True
            assert q_freqs_cis is not None
            forward_tensor_flat_kv_calls += 1
            return feats, {} if kv_cache is None else kv_cache

        def _unexpected_forward(*args: object, **kwargs: object) -> tuple[SparseTensor, dict[str, object]]:
            del args, kwargs
            raise AssertionError("decoder eval flat-KV fast path should use tensor block path")

        block.forward_tensor_flat_kv = _forward_tensor_flat_kv  # type: ignore[method-assign]
        block.forward = _unexpected_forward  # type: ignore[method-assign]

        decoded, kv_cache = decoder(sample, kv_cache=None, kv_cache_size=1)

        assert decoded.feats.shape[0] == sample.feats.shape[0]
        assert forward_tensor_flat_kv_calls == 1
        assert kv_cache == {"block_0": {}}

    def test_encode_does_not_thread_kv_cache_across_temporal_slices(self) -> None:
        model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        model.eval()
        model.num_sample_frames_batch_size = 1
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])
        kv_cache_args: list[dict[str, object] | None] = []

        class _NoOpEncoder(torch.nn.Module):
            def forward(
                self,
                x: SparseTensor,
                kv_cache: dict[str, object] | None = None,
            ) -> tuple[SparseTensor, dict[str, object]]:
                kv_cache_args.append(kv_cache)
                return x.replace(x.feats.repeat(1, 8)), {"unused": torch.tensor(1)}

        model.encoder = _NoOpEncoder()

        model.encode(latent, compute_image_feat=False)

        assert kv_cache_args == [None, None, None]

    def test_attention_forward_no_cache_matches_disabled_cache_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        sparse = _make_temporal_sparse([1.0, 2.0, 3.0]).replace(
            torch.tensor(
                [
                    [1.0, 0.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75],
                    [0.5, 1.0, -0.5, 0.25, -0.75, 0.75, -0.25, 0.5],
                    [0.25, -0.25, 1.0, 0.75, 0.5, -0.5, 1.25, -1.25],
                ],
                dtype=torch.float32,
            )
        )
        attn = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
            qk_rms_norm=True,
            use_bias=False,
        )
        attn.eval()

        def _fake_attention(
            q: SparseTensor,
            k: SparseTensor,
            v: SparseTensor,
            temporal_causal_mask: bool = False,
        ) -> SparseTensor:
            del temporal_causal_mask
            return q.replace(q.feats + k.feats + v.feats)

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _fake_attention)

        fast = attn.forward_no_cache(sparse)
        regular, kv_cache = attn(sparse, kv_cache=None, kv_cache_size=None)

        assert isinstance(fast, SparseTensor)
        assert torch.allclose(fast.feats, regular.feats, atol=0.0, rtol=0.0)
        assert torch.equal(fast.coords, regular.coords)
        assert kv_cache == {}

    def test_attention_forward_tensor_no_cache_matches_sparse_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )

        sparse = _make_temporal_sparse([1.0, 2.0, 3.0]).replace(
            torch.tensor(
                [
                    [1.0, 0.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75],
                    [0.5, 1.0, -0.5, 0.25, -0.75, 0.75, -0.25, 0.5],
                    [0.25, -0.25, 1.0, 0.75, 0.5, -0.5, 1.25, -1.25],
                ],
                dtype=torch.float32,
            )
        )
        attn = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
            qk_rms_norm=True,
            use_bias=False,
        )
        attn.eval()

        def _fake_sparse_attention(
            q: SparseTensor,
            k: SparseTensor,
            v: SparseTensor,
            temporal_causal_mask: bool = False,
        ) -> SparseTensor:
            del temporal_causal_mask
            return q.replace(q.feats + k.feats + v.feats)

        def _fake_tensor_attention(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            cu_seqlens_q: torch.Tensor,
            cu_seqlens_kv: torch.Tensor,
            max_q_seqlen: int,
            max_kv_seqlen: int,
        ) -> torch.Tensor:
            del cu_seqlens_q, cu_seqlens_kv, max_q_seqlen, max_kv_seqlen
            return q + k + v

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _fake_sparse_attention)
        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_tensor_attention)

        sparse_out = attn.forward_no_cache(sparse)
        tensor_out = attn.forward_tensor_no_cache(
            sparse.feats,
            q_seqlen=sparse.get_batch_seq_lens(),
            cu_seqlens_q=sparse.get_cu_seqlens(device=sparse.device),
            max_q_seqlen=max(sparse.get_batch_seq_lens()),
            q_freqs_cis=attn.rope.compute_freqs_cis(
                sparse.coords[:, 1:], has_special_tokens=sparse.has_special_tokens()
            ),
        )

        assert torch.allclose(tensor_out, sparse_out.feats, atol=0.0, rtol=0.0)

    def test_attention_forward_tensor_no_cache_debug_capture_matches_reference_backend(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )

        monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "unit_test_backend")
        monkeypatch.setenv("SPARSE_BACKEND", "pytorch")

        sparse = _make_temporal_sparse([1.0, 2.0, 3.0]).replace(
            torch.tensor(
                [
                    [1.0, 0.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75],
                    [0.5, 1.0, -0.5, 0.25, -0.75, 0.75, -0.25, 0.5],
                    [0.25, -0.25, 1.0, 0.75, 0.5, -0.5, 1.25, -1.25],
                ],
                dtype=torch.float32,
            )  # [T,C]
        )
        attn_standard = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
            qk_rms_norm=True,
            use_bias=False,
        )
        attn_debug = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
            qk_rms_norm=True,
            use_bias=False,
        )
        attn_debug.load_state_dict(attn_standard.state_dict())
        attn_standard.eval()
        attn_debug.eval()
        attn_debug.set_debug_capture(True, store_qkv=True, store_attn=True, assert_single_segment=True)

        monkeypatch.setattr(
            attention_modules, "tensor_varlen_scaled_dot_product_attention", _reference_tensor_attention
        )

        q_seqlen = sparse.get_batch_seq_lens()
        cu_seqlens_q = sparse.get_cu_seqlens(device=sparse.device)  # [B+1]
        q_freqs_cis = attn_standard.rope.compute_freqs_cis(
            sparse.coords[:, 1:],
            has_special_tokens=sparse.has_special_tokens(),
        )  # [T,D_rope]
        standard_out = attn_standard.forward_tensor_no_cache(
            sparse.feats,
            q_seqlen=q_seqlen,
            cu_seqlens_q=cu_seqlens_q,
            max_q_seqlen=max(q_seqlen),
            q_freqs_cis=q_freqs_cis,
        )  # [T,C]
        debug_out = attn_debug.forward_tensor_no_cache(
            sparse.feats,
            q_seqlen=q_seqlen,
            cu_seqlens_q=cu_seqlens_q,
            max_q_seqlen=max(q_seqlen),
            q_freqs_cis=q_freqs_cis,
        )  # [T,C]

        torch.testing.assert_close(debug_out, standard_out, atol=1e-6, rtol=1e-6)

        payload = attn_debug.get_last_attention_debug()
        assert payload is not None
        assert payload["mode"] == "self_tensor_no_cache"
        assert payload["i4_attn_backends"] == "unit_test_backend"
        assert payload["sparse_backend"] == "pytorch"
        assert payload["q_seqlen"] == [3]
        assert payload["kv_seqlen"] == [3]
        assert payload["q"] is not None
        assert payload["k"] is not None
        assert payload["v"] is not None
        assert isinstance(payload["attn"], list)
        assert len(payload["attn"]) == 1
        assert tuple(payload["q"].shape) == (3, 1, 8)
        assert tuple(payload["k"].shape) == (3, 1, 8)
        assert tuple(payload["v"].shape) == (3, 1, 8)
        assert tuple(payload["attn"][0].shape) == (3, 1, 3)

    def test_block_forward_tensor_no_cache_matches_sparse_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
            SparseTransformerBlock,
        )

        sparse = _make_temporal_sparse([1.0, 2.0, 3.0]).replace(
            torch.tensor(
                [
                    [1.0, 0.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75],
                    [0.5, 1.0, -0.5, 0.25, -0.75, 0.75, -0.25, 0.5],
                    [0.25, -0.25, 1.0, 0.75, 0.5, -0.5, 1.25, -1.25],
                ],
                dtype=torch.float32,
            )
        )
        block = SparseTransformerBlock(
            channels=8,
            num_heads=1,
            mlp_channels=16,
            use_checkpoint=False,
            use_rope=True,
            qk_rms_norm=True,
            use_bias=False,
            use_rms_norm=True,
        )
        block.eval()

        def _fake_sparse_attention(
            q: SparseTensor,
            k: SparseTensor,
            v: SparseTensor,
            temporal_causal_mask: bool = False,
        ) -> SparseTensor:
            del temporal_causal_mask
            return q.replace(q.feats + k.feats + v.feats)

        def _fake_tensor_attention(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            cu_seqlens_q: torch.Tensor,
            cu_seqlens_kv: torch.Tensor,
            max_q_seqlen: int,
            max_kv_seqlen: int,
        ) -> torch.Tensor:
            del cu_seqlens_q, cu_seqlens_kv, max_q_seqlen, max_kv_seqlen
            return q + k + v

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _fake_sparse_attention)
        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_tensor_attention)

        sparse_out = block.forward_no_cache(sparse)
        tensor_out = block.forward_tensor_no_cache(
            sparse.feats,
            q_seqlen=sparse.get_batch_seq_lens(),
            cu_seqlens_q=sparse.get_cu_seqlens(device=sparse.device),
            max_q_seqlen=max(sparse.get_batch_seq_lens()),
            q_freqs_cis=block.attn.rope.compute_freqs_cis(
                sparse.coords[:, 1:],
                has_special_tokens=sparse.has_special_tokens(),
            ),
        )

        assert torch.allclose(tensor_out, sparse_out.feats, atol=0.0, rtol=0.0)

    def test_block_forward_tensor_no_cache_debug_capture_matches_reference_backend(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
            SparseTransformerBlock,
        )

        monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "unit_test_backend")
        monkeypatch.setenv("SPARSE_BACKEND", "pytorch")

        sparse = _make_temporal_sparse([1.0, 2.0, 3.0]).replace(
            torch.tensor(
                [
                    [1.0, 0.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75],
                    [0.5, 1.0, -0.5, 0.25, -0.75, 0.75, -0.25, 0.5],
                    [0.25, -0.25, 1.0, 0.75, 0.5, -0.5, 1.25, -1.25],
                ],
                dtype=torch.float32,
            )  # [T,C]
        )
        block_standard = SparseTransformerBlock(
            channels=8,
            num_heads=1,
            mlp_channels=16,
            use_checkpoint=False,
            use_rope=True,
            qk_rms_norm=True,
            use_bias=False,
            use_rms_norm=True,
            layer_idx=7,
        )
        block_debug = SparseTransformerBlock(
            channels=8,
            num_heads=1,
            mlp_channels=16,
            use_checkpoint=False,
            use_rope=True,
            qk_rms_norm=True,
            use_bias=False,
            use_rms_norm=True,
            layer_idx=7,
        )
        block_debug.load_state_dict(block_standard.state_dict())
        block_standard.eval()
        block_debug.eval()
        block_debug.attn.set_debug_capture(True, store_qkv=True, store_attn=False, assert_single_segment=True)

        monkeypatch.setattr(
            attention_modules, "tensor_varlen_scaled_dot_product_attention", _reference_tensor_attention
        )

        q_seqlen = sparse.get_batch_seq_lens()
        cu_seqlens_q = sparse.get_cu_seqlens(device=sparse.device)  # [B+1]
        q_freqs_cis = block_standard.attn.rope.compute_freqs_cis(
            sparse.coords[:, 1:],
            has_special_tokens=sparse.has_special_tokens(),
        )  # [T,D_rope]
        standard_out = block_standard.forward_tensor_no_cache(
            sparse.feats,
            q_seqlen=q_seqlen,
            cu_seqlens_q=cu_seqlens_q,
            max_q_seqlen=max(q_seqlen),
            q_freqs_cis=q_freqs_cis,
        )  # [T,C]
        debug_out = block_debug.forward_tensor_no_cache(
            sparse.feats,
            q_seqlen=q_seqlen,
            cu_seqlens_q=cu_seqlens_q,
            max_q_seqlen=max(q_seqlen),
            q_freqs_cis=q_freqs_cis,
        )  # [T,C]

        torch.testing.assert_close(debug_out, standard_out, atol=1e-6, rtol=1e-6)

        payload = block_debug.attn.get_last_attention_debug()
        assert payload is not None
        assert payload["mode"] == "self_tensor_no_cache"
        assert payload["layer_idx"] == 7

    def test_cross_attention_forward_debug_capture_matches_sparse_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "unit_test_backend")
        monkeypatch.setenv("SPARSE_BACKEND", "pytorch")

        probe_tokens = SparseTensor(
            feats=torch.tensor([[0.25, -0.5, 0.75, 1.0]], dtype=torch.float32),  # [Q,C]
            coords=torch.tensor([[0, -1, -1, -1]], dtype=torch.int32),  # [Q,4]
        )
        context = SparseTensor(
            feats=torch.tensor(
                [
                    [1.0, 0.0, 0.5, -0.5],
                    [0.25, 0.75, -0.25, 0.5],
                    [-0.5, 0.5, 1.0, 0.25],
                    [0.0, -1.0, 0.75, 0.5],
                ],
                dtype=torch.float32,
            ),  # [K,C]
            coords=torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0],
                    [0, 0, 1, 0, 0],
                    [0, 0, 1, 1, 0],
                ],
                dtype=torch.int32,
            ),  # [K,5]
            has_special_tokens=False,
        )
        attn_standard = SparseMultiHeadAttention(
            channels=4,
            num_heads=1,
            ctx_channels=4,
            type="cross",
            use_bias=False,
            qk_rms_norm=False,
            use_rope=False,
        )
        attn_debug = SparseMultiHeadAttention(
            channels=4,
            num_heads=1,
            ctx_channels=4,
            type="cross",
            use_bias=False,
            qk_rms_norm=False,
            use_rope=False,
        )
        attn_debug.load_state_dict(attn_standard.state_dict())
        attn_standard.eval()
        attn_debug.eval()
        attn_debug.set_debug_capture(True, store_qkv=True, store_attn=True, assert_single_segment=True)

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)

        standard_out, standard_cache = attn_standard(probe_tokens, context=context)
        debug_out, debug_cache = attn_debug(probe_tokens, context=context)

        assert standard_cache == {}
        assert debug_cache == {}
        assert torch.equal(debug_out.coords, standard_out.coords)
        torch.testing.assert_close(debug_out.feats, standard_out.feats, atol=1e-6, rtol=1e-6)

        payload = attn_debug.get_last_attention_debug()
        assert payload is not None
        assert payload["mode"] == "cross_sparse_forward"
        assert payload["i4_attn_backends"] == "unit_test_backend"
        assert payload["sparse_backend"] == "pytorch"
        assert payload["q_seqlen"] == [1]
        assert payload["kv_seqlen"] == [4]
        assert tuple(payload["q"].shape) == (1, 1, 4)
        assert tuple(payload["k"].shape) == (4, 1, 4)
        assert tuple(payload["v"].shape) == (4, 1, 4)
        assert isinstance(payload["attn"], list)
        assert len(payload["attn"]) == 1
        assert tuple(payload["attn"][0].shape) == (1, 1, 4)

    def test_attention_forward_tensor_flat_kv_matches_sparse_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )

        steps = [
            _make_temporal_sparse([1.0]).replace(
                torch.tensor([[1.0, 0.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75]], dtype=torch.float32)
            ),
            _make_temporal_sparse([2.0]).replace(
                torch.tensor([[0.5, 1.0, -0.5, 0.25, -0.75, 0.75, -0.25, 0.5]], dtype=torch.float32)
            ),
            _make_temporal_sparse([3.0]).replace(
                torch.tensor([[0.25, -0.25, 1.0, 0.75, 0.5, -0.5, 1.25, -1.25]], dtype=torch.float32)
            ),
        ]
        for step_idx, step in enumerate(steps):
            step.coords[:, 1] = step_idx

        attn_fast = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
            qk_rms_norm=True,
            use_bias=False,
        )
        attn_slow = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
            qk_rms_norm=True,
            use_bias=False,
        )
        attn_slow.load_state_dict(attn_fast.state_dict())
        attn_fast.eval()
        attn_slow.eval()

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(
            attention_modules, "tensor_varlen_scaled_dot_product_attention", _reference_tensor_attention
        )
        monkeypatch.setattr(attn_slow, "_can_use_flat_kv_cache_fast_path", lambda *args, **kwargs: False)

        fast_cache: dict[str, object] = {}
        slow_cache: dict[str, object] = {}

        for step in steps:
            q_seqlen = step.get_batch_seq_lens()
            q_freqs_cis = attn_fast.rope.compute_freqs_cis(
                step.coords[:, 1:],
                has_special_tokens=step.has_special_tokens(),
            )
            fast_out, fast_cache = attn_fast.forward_tensor_flat_kv(
                step.feats,
                current_times=step.coords[:, 1],
                q_seqlen=q_seqlen,
                cu_seqlens_q=step.get_cu_seqlens(device=step.device),
                max_q_seqlen=max(q_seqlen),
                kv_cache=fast_cache,
                kv_cache_size=2,
                q_freqs_cis=q_freqs_cis,
            )
            slow_out, slow_cache = attn_slow(step, kv_cache=slow_cache, kv_cache_size=2)

            assert torch.allclose(fast_out, slow_out.feats, atol=0.0, rtol=0.0)

    def test_autoencoder_encode_matches_when_tensor_fast_path_is_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        model.eval()
        sample = _make_temporal_sparse([1.0, 2.0, 3.0, 4.0])

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(
            attention_modules, "tensor_varlen_scaled_dot_product_attention", _reference_tensor_attention
        )

        fast_latent, fast_image_feat, fast_enc_full = model.encode(sample, compute_image_feat=True)

        for block in model.encoder.blocks:
            monkeypatch.setattr(block, "forward_tensor_no_cache", None, raising=False)

        slow_latent, slow_image_feat, slow_enc_full = model.encode(sample, compute_image_feat=True)

        assert fast_image_feat is not None
        assert slow_image_feat is not None
        assert torch.equal(fast_latent.coords, slow_latent.coords)
        assert torch.allclose(fast_latent.feats, slow_latent.feats, atol=0.0, rtol=0.0)
        assert torch.equal(fast_enc_full.coords, slow_enc_full.coords)
        assert torch.allclose(fast_enc_full.feats, slow_enc_full.feats, atol=0.0, rtol=0.0)
        assert torch.allclose(fast_image_feat, slow_image_feat, atol=0.0, rtol=0.0)

    def test_autoencoder_encode_matches_with_debug_attention_capture(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Two-block fp32 end-to-end gate for encoder fast-path debug capture."""
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "unit_test_backend")
        monkeypatch.setenv("SPARSE_BACKEND", "pytorch")

        standard_model = _build_minimal_autoencoder(
            encoder_num_blocks=2,
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        ).float()
        debug_model = _build_minimal_autoencoder(
            encoder_num_blocks=2,
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        ).float()
        debug_model.load_state_dict(standard_model.state_dict())
        standard_model.eval()
        debug_model.eval()

        for block in debug_model.encoder.blocks:
            block.attn.set_debug_capture(True, store_qkv=True, store_attn=False, assert_single_segment=True)
        debug_model.encoder.head.attention.set_debug_capture(
            True,
            store_qkv=True,
            store_attn=True,
            assert_single_segment=True,
        )

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(
            attention_modules,
            "tensor_varlen_scaled_dot_product_attention",
            _reference_tensor_attention,
        )

        image = torch.linspace(0.0, 1.0, steps=16, dtype=torch.float32).reshape(1, 1, 4, 4, 1)  # [B,T,H,W,C]
        standard_latent, standard_image_feat, standard_enc_full = standard_model.encode(
            image,
            compute_image_feat=True,
        )
        debug_latent, debug_image_feat, debug_enc_full = debug_model.encode(
            image,
            compute_image_feat=True,
        )

        assert standard_image_feat is not None
        assert debug_image_feat is not None
        assert torch.equal(debug_latent.coords, standard_latent.coords)
        assert torch.equal(debug_enc_full.coords, standard_enc_full.coords)
        torch.testing.assert_close(debug_latent.feats, standard_latent.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(debug_enc_full.feats, standard_enc_full.feats, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(debug_image_feat, standard_image_feat, atol=1e-6, rtol=1e-6)

        for layer_idx, block in enumerate(debug_model.encoder.blocks):
            payload = block.attn.get_last_attention_debug()
            assert payload is not None
            assert payload["mode"] == "self_tensor_no_cache"
            assert payload["layer_idx"] == layer_idx
            assert payload["i4_attn_backends"] == "unit_test_backend"
            assert payload["sparse_backend"] == "pytorch"
            assert payload["q_seqlen"] == [16]
            assert payload["kv_seqlen"] == [16]

        head_payload = debug_model.encoder.head.attention.get_last_attention_debug()
        assert head_payload is not None
        assert head_payload["mode"] == "cross_sparse_forward"
        assert head_payload["layer_idx"] == -1
        assert head_payload["q_seqlen"] == [1]
        assert head_payload["kv_seqlen"] == [16]
        assert isinstance(head_payload["attn"], list)
        assert len(head_payload["attn"]) == 1

    def test_autoencoder_encode_debug_capture_rejects_special_tokens_on_tensor_fast_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        model = _build_minimal_autoencoder(
            encoder_num_blocks=1,
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        ).float()
        model.eval()
        model.encoder.blocks[0].attn.set_debug_capture(
            True,
            store_qkv=True,
            store_attn=False,
            assert_single_segment=True,
        )

        monkeypatch.setattr(
            attention_modules,
            "tensor_varlen_scaled_dot_product_attention",
            _reference_tensor_attention,
        )

        sparse = SparseTensor(
            feats=torch.tensor([[0.5], [1.0]], dtype=torch.float32),  # [T,C]
            coords=torch.tensor(
                [
                    [0, -1, -1, -1, -1],
                    [0, 0, 0, 0, 0],
                ],
                dtype=torch.int32,
            ),  # [T,5]
            has_special_tokens=True,
        )

        with pytest.raises(AssertionError, match="without special sparse tokens"):
            model.encoder(sparse)

    def test_autoencoder_decode_matches_when_flat_kv_fast_path_is_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        model.eval()
        model.num_sample_frames_batch_size = 1
        model.num_sample_frames_stride = 1
        model.kv_cache_size = 2
        latent = _make_temporal_sparse([1.0, 2.0, 3.0, 4.0])

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(
            attention_modules, "tensor_varlen_scaled_dot_product_attention", _reference_tensor_attention
        )

        fast_decoded = model.decode(latent, training=False).sample

        for block in model.decoder.blocks:
            monkeypatch.setattr(block, "forward_tensor_flat_kv", None, raising=False)
            monkeypatch.setattr(
                block.attn, "_can_use_flat_kv_cache_fast_path", lambda *args, **kwargs: False, raising=False
            )

        slow_decoded = model.decode(latent, training=False).sample

        assert torch.equal(fast_decoded.coords, slow_decoded.coords)
        assert torch.allclose(fast_decoded.feats, slow_decoded.feats, atol=0.0, rtol=0.0)

    def test_eval_decode_plan_ignores_random_frame_batch_sampling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

        model = _build_minimal_autoencoder(
            random_num_sample_frames_batch_sizes=[4, 8, 12],
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])

        def _unexpected_choice(options: list[int]) -> int:
            raise AssertionError(f"np.random.choice should not run during eval decode planning, got {options}")

        monkeypatch.setattr(sparse_autoencoder.np.random, "choice", _unexpected_choice)

        plan = model._get_decode_temporal_plan(latent, training=False)

        assert plan == (16, 16, 0, True)

    def test_train_decode_plan_still_uses_random_frame_batch_sampling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

        model = _build_minimal_autoencoder(
            random_num_sample_frames_batch_sizes=[4, 8, 12],
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])
        choice_calls: list[list[int]] = []

        def _record_choice(options: list[int]) -> int:
            choice_calls.append(list(options))
            return options[0]

        monkeypatch.setattr(sparse_autoencoder.np.random, "choice", _record_choice)

        plan = model._get_decode_temporal_plan(latent, training=True)

        assert choice_calls == [[4, 8, 12]]
        assert plan == (4, 4, 0, True)

    def test_eval_decode_plan_respects_explicit_inference_schedule(self) -> None:
        model = _build_minimal_autoencoder(
            inference_num_sample_frames_batch_size=24,
            inference_num_sample_frames_stride=24,
            inference_kv_cache_size=8,
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])

        plan = model._get_decode_temporal_plan(latent, training=False)

        assert plan == (24, 24, 8, True)

    @pytest.mark.parametrize(
        ("runtime_overrides", "field_name"),
        [
            (
                {
                    "inference_num_sample_frames_batch_size": 10,
                    "inference_num_sample_frames_stride": 8,
                    "inference_kv_cache_size": 0,
                },
                "inference_num_sample_frames_batch_size",
            ),
            (
                {
                    "inference_num_sample_frames_batch_size": 12,
                    "inference_num_sample_frames_stride": 10,
                    "inference_kv_cache_size": 0,
                },
                "inference_num_sample_frames_stride",
            ),
            (
                {
                    "inference_num_sample_frames_batch_size": 12,
                    "inference_num_sample_frames_stride": 8,
                    "inference_kv_cache_size": 2,
                },
                "inference_kv_cache_size",
            ),
        ],
    )
    def test_eval_decode_plan_rejects_non_divisible_raw_frame_settings(
        self,
        runtime_overrides: dict[str, int],
        field_name: str,
    ) -> None:
        model = _build_minimal_autoencoder(
            patch_size=(4, 1, 1),
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            **runtime_overrides,
        )
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])

        with pytest.raises(ValueError, match=f"{field_name} must be divisible"):
            model._get_decode_temporal_plan(latent, training=False)

    def test_eval_decode_plan_supports_overlap_window(self) -> None:
        model = _build_minimal_autoencoder(
            inference_num_sample_frames_batch_size=24,
            inference_num_sample_frames_stride=16,
            inference_kv_cache_size=0,
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])

        plan = model._get_decode_temporal_plan(latent, training=False)

        assert plan == (24, 16, 0, True)

    def test_eval_overlap_decode_backpropagates_decoder_gradients(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        model = _build_minimal_autoencoder(
            inference_num_sample_frames_batch_size=2,
            inference_num_sample_frames_stride=1,
            inference_kv_cache_size=0,
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        latent = _make_temporal_sparse([1.0, 2.0, 3.0, 4.0])
        latent_feats = latent.feats.clone().requires_grad_(True)  # [N,1]
        latent = latent.replace(latent_feats)

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(
            attention_modules, "tensor_varlen_scaled_dot_product_attention", _reference_tensor_attention
        )

        model.zero_grad(set_to_none=True)
        decoded = model.decode(latent, training=False).sample
        loss = decoded.feats.square().sum()  # []
        loss.backward()

        assert latent.feats.grad is not None
        assert torch.count_nonzero(latent.feats.grad).item() > 0
        assert model.decoder.out_layer.weight.grad is not None
        assert torch.count_nonzero(model.decoder.out_layer.weight.grad).item() > 0

    def test_eval_decode_plan_rejects_window_smaller_than_stride(self) -> None:
        model = _build_minimal_autoencoder(
            inference_num_sample_frames_batch_size=12,
            inference_num_sample_frames_stride=16,
            inference_kv_cache_size=0,
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])

        with pytest.raises(
            ValueError, match="inference_num_sample_frames_batch_size >= inference_num_sample_frames_stride"
        ):
            model._get_decode_temporal_plan(latent, training=False)

    def test_eval_decode_with_zero_cache_uses_tensor_no_cache_fast_path(self) -> None:
        model = _build_minimal_autoencoder(
            inference_num_sample_frames_batch_size=16,
            inference_num_sample_frames_stride=16,
            inference_kv_cache_size=0,
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        model.eval()
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])
        block = model.decoder.blocks[0]
        forward_tensor_calls = 0

        def _forward_tensor_no_cache(
            feats: torch.Tensor,
            q_seqlen: list[int],
            cu_seqlens_q: torch.Tensor,
            max_q_seqlen: int,
            q_freqs_cis: torch.Tensor | None = None,
        ) -> torch.Tensor:
            nonlocal forward_tensor_calls
            assert q_seqlen == [3]
            assert cu_seqlens_q.tolist() == [0, 3]
            assert max_q_seqlen == 3
            assert q_freqs_cis is not None
            forward_tensor_calls += 1
            return feats

        def _unexpected_forward_no_cache(*args: object, **kwargs: object) -> SparseTensor:
            del args, kwargs
            raise AssertionError("decoder eval with zero cache should use tensor no-cache fast path")

        def _unexpected_forward(*args: object, **kwargs: object) -> tuple[SparseTensor, dict[str, object]]:
            del args, kwargs
            raise AssertionError("decoder eval with zero cache should not use generic KV-cache path")

        block.forward_tensor_no_cache = _forward_tensor_no_cache  # type: ignore[method-assign]
        block.forward_no_cache = _unexpected_forward_no_cache  # type: ignore[method-assign]
        block.forward = _unexpected_forward  # type: ignore[method-assign]

        decoded = model.decode(latent, training=False).sample

        assert decoded.feats.shape[0] == latent.feats.shape[0]
        assert forward_tensor_calls == 1

    def test_checkpoint_wrapper_is_bypassed_in_eval(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
            SparseTransformerBlock,
        )

        block = SparseTransformerBlock.__new__(SparseTransformerBlock)
        torch.nn.Module.__init__(block)
        block.use_checkpoint = True

        checkpoint_calls = 0

        def _fake_forward(*args: object, **kwargs: object) -> tuple[str, dict[str, object]]:
            del args, kwargs
            return "ok", {}

        def _fake_checkpoint(fn: object, *args: object, **kwargs: object) -> tuple[str, dict[str, object]]:
            nonlocal checkpoint_calls
            checkpoint_calls += 1
            assert callable(fn)
            del kwargs
            return fn(*args)

        block._forward = _fake_forward  # type: ignore[method-assign]
        monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _fake_checkpoint)

        block.eval()
        assert block.forward("ignored") == ("ok", {})
        assert checkpoint_calls == 0

        block.train()
        assert block.forward("ignored") == ("ok", {})
        assert checkpoint_calls == 1

    def test_tensor_no_cache_checkpoint_wrapper_runs_in_train(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
            SparseTransformerBlock,
        )

        block = SparseTransformerBlock.__new__(SparseTransformerBlock)
        torch.nn.Module.__init__(block)
        block.use_checkpoint = True
        block.multiscale = None

        checkpoint_calls = 0

        def _fake_forward_tensor_no_cache(
            feats: torch.Tensor,
            q_seqlen: list[int],
            cu_seqlens_q: torch.Tensor,
            max_q_seqlen: int,
            q_freqs_cis: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del q_seqlen, cu_seqlens_q, max_q_seqlen, q_freqs_cis
            return feats + 1.0

        def _fake_checkpoint(fn: object, *args: object, **kwargs: object) -> torch.Tensor:
            nonlocal checkpoint_calls
            checkpoint_calls += 1
            assert callable(fn)
            del kwargs
            return fn(*args)

        block._forward_tensor_no_cache = _fake_forward_tensor_no_cache  # type: ignore[method-assign]
        monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _fake_checkpoint)

        input_feats = torch.zeros(2, 8, dtype=torch.float32)
        cu_seqlens_q = torch.tensor([0, 2], dtype=torch.int32)

        block.train()
        train_out = block.forward_tensor_no_cache(
            input_feats,
            q_seqlen=[2],
            cu_seqlens_q=cu_seqlens_q,
            max_q_seqlen=2,
        )
        torch.testing.assert_close(train_out, input_feats + 1.0)
        assert checkpoint_calls == 1

        block.eval()
        eval_out = block.forward_tensor_no_cache(
            input_feats,
            q_seqlen=[2],
            cu_seqlens_q=cu_seqlens_q,
            max_q_seqlen=2,
        )
        torch.testing.assert_close(eval_out, input_feats + 1.0)
        assert checkpoint_calls == 1


class TestDenseTrainPath:
    def test_encoder_dense_train_auto_resolves_to_varlen_without_compile(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        model = _build_minimal_autoencoder(
            encoder_dense_train_backend="auto",
            decoder_dense_train_backend="auto",
        )
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

        assert model.encoder._resolve_dense_train_backend() == "varlen"
        assert model.decoder._resolve_dense_train_backend() == "varlen"

    def test_encoder_dense_train_auto_resolves_to_batched_under_compile(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        model = _build_minimal_autoencoder(
            encoder_dense_train_backend="auto",
            decoder_dense_train_backend="auto",
        )
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

        assert model.encoder._resolve_dense_train_backend() == "batched"
        assert model.decoder._resolve_dense_train_backend() == "batched"

    def test_encoder_dense_train_varlen_uses_tensor_path(self) -> None:
        model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            encoder_dense_train_backend="varlen",
        )
        model.encoder.train()
        sample = _make_spatial_sparse(height=2, width=2, embed_dim=1, batch_size=2)
        block = model.encoder.blocks[0]
        tensor_calls = 0

        def _forward_tensor_no_cache(
            feats: torch.Tensor,
            q_seqlen: list[int],
            cu_seqlens_q: torch.Tensor,
            max_q_seqlen: int,
            q_freqs_cis: torch.Tensor | None = None,
        ) -> torch.Tensor:
            nonlocal tensor_calls
            del q_seqlen, cu_seqlens_q, max_q_seqlen, q_freqs_cis
            tensor_calls += 1
            return feats

        def _unexpected_forward_no_cache(*args: object, **kwargs: object) -> SparseTensor:
            del args, kwargs
            raise AssertionError("dense train path should not call the sparse no-cache block forward")

        def _unexpected_forward(*args: object, **kwargs: object) -> tuple[SparseTensor, dict[str, object]]:
            del args, kwargs
            raise AssertionError("dense train path should not call the generic sparse block forward")

        block.forward_tensor_no_cache = _forward_tensor_no_cache  # type: ignore[method-assign]
        block.forward_no_cache = _unexpected_forward_no_cache  # type: ignore[method-assign]
        block.forward = _unexpected_forward  # type: ignore[method-assign]

        encoded, _ = model.encoder(sample)

        assert encoded.feats.shape[0] == sample.feats.shape[0]
        assert tensor_calls == 1

    def test_encoder_dense_train_falls_back_for_non_uniform_layout(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            encoder_dense_train_backend="varlen",
        )
        model.encoder.train()
        block = model.encoder.blocks[0]
        sparse_calls = 0

        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [1, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        feats = torch.arange(3, dtype=torch.float32).unsqueeze(1)
        sample = SparseTensor(feats=feats, coords=coords)

        def _unexpected_tensor_no_cache(
            feats: torch.Tensor,
            q_seqlen: list[int],
            cu_seqlens_q: torch.Tensor,
            max_q_seqlen: int,
            q_freqs_cis: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del feats, q_seqlen, cu_seqlens_q, max_q_seqlen, q_freqs_cis
            raise AssertionError("non-uniform sparse batches should not enter the dense train path")

        def _forward_no_cache(x: SparseTensor, temporal_causal_mask: bool = False) -> SparseTensor:
            nonlocal sparse_calls
            del temporal_causal_mask
            sparse_calls += 1
            return x

        block.forward_tensor_no_cache = _unexpected_tensor_no_cache  # type: ignore[method-assign]
        block.forward_no_cache = _forward_no_cache  # type: ignore[method-assign]

        encoded, _ = model.encoder(sample)

        assert encoded.feats.shape[0] == sample.feats.shape[0]
        assert sparse_calls == 1

    def test_encoder_dense_train_varlen_matches_sparse_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(
            attention_modules,
            "tensor_varlen_scaled_dot_product_attention",
            _reference_tensor_varlen_attention,
        )

        sparse_model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            encoder_dense_train_backend="disabled",
        )
        dense_model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            encoder_dense_train_backend="varlen",
        )
        dense_model.load_state_dict(sparse_model.state_dict(), strict=True)
        sparse_model.train()
        dense_model.train()
        sample = _make_spatial_sparse(height=2, width=2, embed_dim=1, batch_size=2)

        with torch.no_grad():
            sparse_encoded, _ = sparse_model.encoder(sample)
            dense_encoded, _ = dense_model.encoder(sample)

        torch.testing.assert_close(dense_encoded.feats, sparse_encoded.feats, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("dense_backend", ["varlen", "batched"])
    def test_encoder_dense_train_backward_matches_sparse_path(
        self,
        dense_backend: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        if dense_backend == "varlen":
            monkeypatch.setattr(
                attention_modules,
                "tensor_varlen_scaled_dot_product_attention",
                _reference_tensor_varlen_attention,
            )
        else:
            monkeypatch.setattr(full_attn, "i4_attention", _reference_dense_attention)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            sparse_model = _build_minimal_autoencoder(
                encoder_use_checkpoint=True,
                decoder_use_checkpoint=False,
                encoder_dense_train_backend="disabled",
            )
            dense_model = _build_minimal_autoencoder(
                encoder_use_checkpoint=True,
                decoder_use_checkpoint=False,
                encoder_dense_train_backend=dense_backend,
            )
            dense_model.load_state_dict(sparse_model.state_dict(), strict=True)
            sparse_model.train()
            dense_model.train()
            sample = _make_spatial_sparse(height=2, width=2, embed_dim=1, batch_size=2)
            sparse_input = SparseTensor(
                feats=sample.feats.clone().requires_grad_(),
                coords=sample.coords.clone(),
            )
            dense_input = SparseTensor(
                feats=sample.feats.clone().requires_grad_(),
                coords=sample.coords.clone(),
            )

            sparse_encoded, _ = sparse_model.encoder(sparse_input)
            dense_encoded, _ = dense_model.encoder(dense_input)
            sparse_loss = sparse_encoded.feats.square().sum()
            dense_loss = dense_encoded.feats.square().sum()

            sparse_loss.backward()
            dense_loss.backward()

            torch.testing.assert_close(dense_encoded.feats, sparse_encoded.feats, atol=1e-5, rtol=1e-5)
            _assert_parameter_grads_close(dense_model.encoder, sparse_model.encoder, atol=1e-5, rtol=1e-5)

    def test_encoder_dense_train_batched_matches_sparse_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(full_attn, "i4_attention", _reference_dense_attention)

        sparse_model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            encoder_dense_train_backend="disabled",
        )
        dense_model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            encoder_dense_train_backend="batched",
        )
        dense_model.load_state_dict(sparse_model.state_dict(), strict=True)
        sparse_model.train()
        dense_model.train()
        sample = _make_spatial_sparse(height=2, width=2, embed_dim=1, batch_size=2)

        with torch.no_grad():
            sparse_encoded, _ = sparse_model.encoder(sample)
            dense_encoded, _ = dense_model.encoder(sample)

        torch.testing.assert_close(dense_encoded.feats, sparse_encoded.feats, atol=1e-5, rtol=1e-5)

    def test_decoder_dense_train_varlen_uses_tensor_path(self) -> None:
        model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            decoder_dense_train_backend="varlen",
        )
        model.decoder.train()
        latent = _make_spatial_sparse(height=2, width=2, embed_dim=1, batch_size=2)
        block = model.decoder.blocks[0]
        tensor_calls = 0

        def _forward_tensor_no_cache(
            feats: torch.Tensor,
            q_seqlen: list[int],
            cu_seqlens_q: torch.Tensor,
            max_q_seqlen: int,
            q_freqs_cis: torch.Tensor | None = None,
        ) -> torch.Tensor:
            nonlocal tensor_calls
            del q_seqlen, cu_seqlens_q, max_q_seqlen, q_freqs_cis
            tensor_calls += 1
            return feats

        def _unexpected_forward_no_cache(*args: object, **kwargs: object) -> SparseTensor:
            del args, kwargs
            raise AssertionError("dense train path should not call the sparse decoder no-cache block forward")

        block.forward_tensor_no_cache = _forward_tensor_no_cache  # type: ignore[method-assign]
        block.forward_no_cache = _unexpected_forward_no_cache  # type: ignore[method-assign]

        decoded, _ = model.decoder(latent)

        assert decoded.feats.shape[0] == latent.feats.shape[0]
        assert tensor_calls == 1

    def test_decoder_dense_train_varlen_matches_sparse_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(
            attention_modules,
            "tensor_varlen_scaled_dot_product_attention",
            _reference_tensor_varlen_attention,
        )

        sparse_model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            decoder_dense_train_backend="disabled",
        )
        dense_model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            decoder_dense_train_backend="varlen",
        )
        dense_model.load_state_dict(sparse_model.state_dict(), strict=True)
        sparse_model.train()
        dense_model.train()
        latent = _make_spatial_sparse(height=2, width=2, embed_dim=1, batch_size=2)

        with torch.no_grad():
            sparse_decoded, _ = sparse_model.decoder(latent)
            dense_decoded, _ = dense_model.decoder(latent)

        torch.testing.assert_close(dense_decoded.feats, sparse_decoded.feats, atol=1e-5, rtol=1e-5)

    def test_decoder_dense_train_batched_matches_sparse_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
        monkeypatch.setattr(full_attn, "i4_attention", _reference_dense_attention)

        sparse_model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            decoder_dense_train_backend="disabled",
        )
        dense_model = _build_minimal_autoencoder(
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
            decoder_dense_train_backend="batched",
        )
        dense_model.load_state_dict(sparse_model.state_dict(), strict=True)
        sparse_model.train()
        dense_model.train()
        latent = _make_spatial_sparse(height=2, width=2, embed_dim=1, batch_size=2)

        with torch.no_grad():
            sparse_decoded, _ = sparse_model.decoder(latent)
            dense_decoded, _ = dense_model.decoder(latent)

        torch.testing.assert_close(dense_decoded.feats, sparse_decoded.feats, atol=1e-5, rtol=1e-5)


class TestHiddenStateCollectionFlags:
    def test_encoder_collects_hidden_states_only_for_concat_latent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

        sample = _make_temporal_sparse([1.0, 2.0])
        collect_calls: list[bool] = []

        def _fake_base_forward(
            self: object,
            x: SparseTensor,
            kv_cache: dict[str, object] | None = None,
            kv_cache_size: int | None = None,
            kv_cache_detach: bool = True,
            temporal_causal_mask: bool = False,
            collect_hidden_states: bool = True,
        ) -> tuple[SparseTensor, list[SparseTensor] | None, dict[str, object]]:
            del self, kv_cache, kv_cache_size, kv_cache_detach, temporal_causal_mask
            collect_calls.append(collect_hidden_states)
            hidden = x.replace(torch.ones(x.feats.shape[0], 8, dtype=x.feats.dtype, device=x.feats.device))
            hs = [hidden] if collect_hidden_states else None
            return hidden, hs, {}

        monkeypatch.setattr(sparse_autoencoder.SparseTransformerBase, "forward", _fake_base_forward)

        encoder = tokenizer_uniae.Encoder(
            in_channels=1,
            model_channels=8,
            num_blocks=1,
            num_heads=1,
            mlp_channels=8,
            pe_mode="rope",
            use_checkpoint=False,
            qk_rms_norm=False,
            use_bias=False,
            use_rms_norm=True,
            pretrained_model=None,
            concat_latent=None,
            use_head=False,
        )
        encoder(sample)

        encoder_with_concat = tokenizer_uniae.Encoder(
            in_channels=1,
            model_channels=8,
            num_blocks=1,
            num_heads=1,
            mlp_channels=8,
            pe_mode="rope",
            use_checkpoint=False,
            qk_rms_norm=False,
            use_bias=False,
            use_rms_norm=True,
            pretrained_model=None,
            concat_latent=[0],
            use_head=False,
        )
        encoder_with_concat(sample)

        assert collect_calls == [False, True]

    def test_decoder_collects_hidden_states_only_for_multiscale_outputs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

        sample = _make_temporal_sparse([1.0, 2.0])
        collect_calls: list[bool] = []

        def _fake_base_forward(
            self: object,
            x: SparseTensor,
            kv_cache: dict[str, object] | None = None,
            kv_cache_size: int | None = None,
            kv_cache_detach: bool = True,
            temporal_causal_mask: bool = False,
            collect_hidden_states: bool = True,
        ) -> tuple[SparseTensor, list[SparseTensor] | None, dict[str, object]]:
            del self, kv_cache, kv_cache_size, kv_cache_detach, temporal_causal_mask
            collect_calls.append(collect_hidden_states)
            hidden = x.replace(torch.ones(x.feats.shape[0], 8, dtype=x.feats.dtype, device=x.feats.device))
            hs = [hidden] if collect_hidden_states else None
            return hidden, hs, {}

        monkeypatch.setattr(sparse_autoencoder.SparseTransformerBase, "forward", _fake_base_forward)

        decoder = sparse_autoencoder.Decoder(
            in_channels=1,
            out_channels=1,
            model_channels=8,
            num_blocks=1,
            num_heads=1,
            mlp_channels=8,
            pe_mode="rope",
            use_checkpoint=False,
            qk_rms_norm=False,
            use_bias=False,
            use_rms_norm=True,
            multiscale=None,
            multiscale_outputs=None,
        )
        decoder(sample)

        decoder_with_multiscale = sparse_autoencoder.Decoder(
            in_channels=1,
            out_channels=1,
            model_channels=8,
            num_blocks=1,
            num_heads=1,
            mlp_channels=8,
            pe_mode="rope",
            use_checkpoint=False,
            qk_rms_norm=False,
            use_bias=False,
            use_rms_norm=True,
            multiscale=None,
            multiscale_outputs=[{"layer_id": 0, "model_channels": 8, "out_channels": 1}],
        )
        decoder_with_multiscale(sample)

        assert collect_calls == [False, True]


class TestLearnedPositionEmbeddingCaching:
    def test_strict_determinism_selects_position_upsample_adjoint_for_fp32(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks

        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)

        assert blocks._use_fast_position_embedding_upsample_backward(
            enabled=True,
            is_cuda=True,
            dtype=torch.float32,
            requires_grad=True,
            grad_enabled=True,
            source_height=16,
            source_width=16,
            target_height=17,
            target_width=18,
        )
        assert blocks._use_fast_position_embedding_upsample_backward(
            enabled=True,
            is_cuda=True,
            dtype=torch.float32,
            requires_grad=True,
            grad_enabled=True,
            source_height=16,
            source_width=16,
            target_height=15,
            target_width=18,
        )

    def test_fast_upsample_adjoint_preserves_forward_and_bounds_gradient_error(self) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks

        torch.manual_seed(41)
        source = torch.randn(1, 8, 16, 16, requires_grad=True)
        fast_source = source.detach().clone().requires_grad_(True)
        native = F.interpolate(
            source,
            size=(64, 72),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        fast = blocks._AntialiasedBilinearResizeWithCustomBackward.apply(fast_source, 64, 72)
        gradient = torch.randn_like(native)

        native.backward(gradient)
        fast.backward(gradient)

        assert torch.equal(fast, native)
        assert source.grad is not None
        assert fast_source.grad is not None
        torch.testing.assert_close(fast_source.grad, source.grad, atol=2e-5, rtol=2e-5)

    @pytest.mark.parametrize("target_shape", [(16, 16), (17, 18), (64, 72)])
    def test_deterministic_upsample_adjoint_matches_native_cpu(self, target_shape: tuple[int, int]) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks

        torch.manual_seed(43)
        source = torch.randn(2, 3, 16, 16, requires_grad=True)
        output = F.interpolate(
            source,
            size=target_shape,
            mode="bilinear",
            align_corners=False,
            antialias=False,
        )
        gradient = torch.randn_like(output)
        output.backward(gradient)

        deterministic_gradient = blocks._deterministic_antialiased_bilinear_resize_adjoint(
            gradient,
            input_height=16,
            input_width=16,
        )

        assert source.grad is not None
        torch.testing.assert_close(deterministic_gradient, source.grad, atol=2e-5, rtol=2e-5)

    def test_strict_fast_upsample_backward_uses_deterministic_adjoint(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks

        calls = 0
        original_adjoint = blocks._deterministic_antialiased_bilinear_resize_adjoint

        def _counting_adjoint(
            grad_output: torch.Tensor,
            *,
            input_height: int,
            input_width: int,
        ) -> torch.Tensor:
            nonlocal calls
            calls += 1
            return original_adjoint(
                grad_output,
                input_height=input_height,
                input_width=input_width,
            )

        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        monkeypatch.setattr(blocks, "_deterministic_antialiased_bilinear_resize_adjoint", _counting_adjoint)
        source = torch.randn(1, 2, 16, 16, requires_grad=True)

        blocks._AntialiasedBilinearResizeWithCustomBackward.apply(source, 17, 18).sum().backward()

        assert calls == 1
        assert source.grad is not None
        assert torch.isfinite(source.grad).all()

    def test_strict_resize_adjoint_matches_antialiased_downsampling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks

        source = torch.randn(1, 8, 16, 16, requires_grad=True)
        reference_source = source.detach().clone().requires_grad_(True)
        gradient = torch.randn(1, 8, 15, 12)
        reference = F.interpolate(
            reference_source,
            size=(15, 12),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        reference.backward(gradient)
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)

        candidate = blocks._AntialiasedBilinearResizeWithCustomBackward.apply(source, 15, 12)
        candidate.backward(gradient)

        assert torch.equal(candidate, reference)
        assert source.grad is not None
        assert reference_source.grad is not None
        torch.testing.assert_close(source.grad, reference_source.grad, atol=2e-5, rtol=2e-5)

    def test_fast_upsample_flag_is_serialized_and_cpu_falls_back(self) -> None:
        model = _build_minimal_autoencoder(
            encoder_pe_mode="joint",
            decoder_pe_mode="joint",
            fast_position_embedding_upsample_backward=True,
        )

        assert model.fast_position_embedding_upsample_backward is True
        assert model.config.fast_position_embedding_upsample_backward is True
        assert model.encoder.pos_embedder.fast_upsample_backward is True
        assert model.decoder.pos_embedder.fast_upsample_backward is True

    def test_native_resolution_bypasses_interpolation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks

        embedder = blocks.LearnedPositionEmbedder(hidden_size=8, num_patches=256)
        embedder.eval()
        sparse = _make_spatial_sparse(16, 16, embed_dim=8)

        interpolate_calls = 0
        original_interpolate = blocks.F.interpolate

        def _counting_interpolate(*args: object, **kwargs: object) -> torch.Tensor:
            nonlocal interpolate_calls
            interpolate_calls += 1
            return original_interpolate(*args, **kwargs)

        monkeypatch.setattr(blocks.F, "interpolate", _counting_interpolate)

        result = embedder(sparse)

        assert interpolate_calls == 0
        assert result.feats.shape == (16 * 16, 8)

    def test_eval_recomputes_weight_dependent_resized_grid(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks

        embedder = blocks.LearnedPositionEmbedder(hidden_size=8, num_patches=256)
        embedder.eval()
        sparse = _make_spatial_sparse(8, 12, embed_dim=8)

        interpolate_calls = 0
        original_interpolate = blocks.F.interpolate

        def _counting_interpolate(*args: object, **kwargs: object) -> torch.Tensor:
            nonlocal interpolate_calls
            interpolate_calls += 1
            return original_interpolate(*args, **kwargs)

        monkeypatch.setattr(blocks.F, "interpolate", _counting_interpolate)

        first = embedder(sparse)
        second = embedder(sparse)

        assert interpolate_calls == 2
        assert torch.allclose(first.feats, second.feats)

    def test_eval_recomputes_each_requested_resolution(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks

        embedder = blocks.LearnedPositionEmbedder(hidden_size=8, num_patches=256)
        embedder.eval()
        sparse_a = _make_spatial_sparse(8, 12, embed_dim=8)
        sparse_b = _make_spatial_sparse(10, 14, embed_dim=8)

        interpolate_calls = 0
        original_interpolate = blocks.F.interpolate

        def _counting_interpolate(*args: object, **kwargs: object) -> torch.Tensor:
            nonlocal interpolate_calls
            interpolate_calls += 1
            return original_interpolate(*args, **kwargs)

        monkeypatch.setattr(blocks.F, "interpolate", _counting_interpolate)

        embedder(sparse_a)
        embedder(sparse_b)
        embedder(sparse_a)

        assert interpolate_calls == 3

    def test_training_call_reuses_interpolation_for_repeated_batch_shapes(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        embedder = blocks.LearnedPositionEmbedder(hidden_size=8, num_patches=256)
        embedder.train()
        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 11, 0],
                [0, 0, 7, 0, 0],
                [1, 0, 0, 0, 0],
                [1, 0, 0, 11, 0],
                [1, 0, 7, 0, 0],
                [2, 0, 0, 0, 0],
                [2, 0, 0, 13, 0],
                [2, 0, 9, 0, 0],
            ],
            dtype=torch.int32,
        )
        sparse = SparseTensor(feats=torch.randn(coords.shape[0], 8), coords=coords)

        interpolate_calls = 0
        original_interpolate = blocks.F.interpolate

        def _counting_interpolate(*args: object, **kwargs: object) -> torch.Tensor:
            nonlocal interpolate_calls
            interpolate_calls += 1
            return original_interpolate(*args, **kwargs)

        monkeypatch.setattr(blocks.F, "interpolate", _counting_interpolate)

        embedder(sparse)

        assert interpolate_calls == 2

    def test_mode_switch_does_not_introduce_weight_dependent_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks

        embedder = blocks.LearnedPositionEmbedder(hidden_size=8, num_patches=256)
        sparse = _make_spatial_sparse(8, 12, embed_dim=8)

        interpolate_calls = 0
        original_interpolate = blocks.F.interpolate

        def _counting_interpolate(*args: object, **kwargs: object) -> torch.Tensor:
            nonlocal interpolate_calls
            interpolate_calls += 1
            return original_interpolate(*args, **kwargs)

        monkeypatch.setattr(blocks.F, "interpolate", _counting_interpolate)

        embedder.eval()
        embedder(sparse)
        embedder(sparse)
        assert interpolate_calls == 2

        embedder.train()
        embedder.eval()
        embedder(sparse)

        assert interpolate_calls == 3

    def test_eval_cache_invalidates_after_inplace_weight_update(self) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks

        embedder = blocks.LearnedPositionEmbedder(hidden_size=8, num_patches=256)
        embedder.eval()
        sparse = _make_spatial_sparse(8, 12, embed_dim=8)

        first = embedder(sparse).feats.clone()
        with torch.no_grad():
            embedder.position_embedding.weight.data.add_(1.0)
        second = embedder(sparse).feats

        assert torch.allclose(second - first, torch.ones_like(first), atol=1e-5, rtol=1e-5)

    def test_resize_sparse_embeddings_avoids_per_shape_tensor_item(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 1, 0],
                [0, 0, 1, 2, 0],
                [1, 0, 0, 0, 0],
                [1, 0, 0, 4, 0],
                [1, 0, 3, 1, 0],
                [1, 0, 3, 4, 0],
            ],
            dtype=torch.int32,
        )
        feats = torch.randn(coords.shape[0], 8)
        sparse = SparseTensor(feats=feats, coords=coords)
        embedder = blocks.LearnedPositionEmbedder(hidden_size=8, num_patches=256)
        positional_embeddings = embedder.position_embedding.weight.reshape(
            embedder.position_embedding_size,
            embedder.position_embedding_size,
            -1,
        )

        def _forbid_item(self: torch.Tensor) -> object:
            del self
            raise AssertionError("resize_positional_embeddings_sparse should not call Tensor.item() per shape")

        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)

        resized = embedder.resize_positional_embeddings_sparse(positional_embeddings, sparse)

        assert resized.shape == (coords.shape[0], 8)

    def test_learned_position_embedder_4d_preserves_sparse_layout(self) -> None:
        """The production 4D embedder should transform features without changing sparse coordinates."""
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor(  # [N,5]
            [
                [0, 0, 0, 0, 0],
                [0, 1, 1, 2, 1],
                [1, 0, 0, 0, 0],
                [1, 2, 3, 4, 2],
            ],
            dtype=torch.int32,
        )
        sparse = SparseTensor(feats=torch.zeros((coords.shape[0], 8)), coords=coords)  # [N,D]
        embedder = blocks.LearnedPositionEmbedder4D(hidden_size=8, num_patches_2d=16, max_t=4, max_z=4)

        result = embedder(sparse)  # [N,D]

        assert result.feats.shape == sparse.feats.shape
        assert torch.equal(result.coords, sparse.coords)
        assert torch.isfinite(result.feats).all()


class TestRotaryPositionCaching:
    def test_concat_temporal_freqs_without_special_tokens_matches_batch_order(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        cached = SparseTensor(
            feats=torch.randn(2, 1, 8),
            coords=torch.tensor(
                [
                    [0, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0],
                ],
                dtype=torch.int32,
            ),
            has_special_tokens=False,
        )
        current = SparseTensor(
            feats=torch.randn(3, 1, 8),
            coords=torch.tensor(
                [
                    [0, 1, 0, 0, 0],
                    [0, 2, 0, 0, 0],
                    [1, 1, 0, 0, 0],
                ],
                dtype=torch.int32,
            ),
            has_special_tokens=False,
        )
        cached_freqs_cis = torch.tensor([[1.0], [2.0]], dtype=torch.complex64)
        current_freqs_cis = torch.tensor([[10.0], [11.0], [20.0]], dtype=torch.complex64)

        combined = SparseMultiHeadAttention._concat_temporal_freqs(
            cached,
            current,
            cached_freqs_cis,
            current_freqs_cis,
        )

        assert torch.equal(
            combined,
            torch.tensor([[1.0], [10.0], [11.0], [2.0], [20.0]], dtype=torch.complex64),
        )

    def test_concat_temporal_freqs_with_special_tokens_matches_sparse_concat_order(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        cached = SparseTensor(
            feats=torch.randn(2, 1, 8),
            coords=torch.tensor(
                [
                    [0, -1, -1, -1, -1],
                    [0, 0, 0, 0, 0],
                ],
                dtype=torch.int32,
            ),
        )
        current = SparseTensor(
            feats=torch.randn(2, 1, 8),
            coords=torch.tensor(
                [
                    [0, -1, -1, -1, -1],
                    [0, 1, 0, 0, 0],
                ],
                dtype=torch.int32,
            ),
        )
        cached_freqs_cis = torch.tensor([[100.0], [101.0]], dtype=torch.complex64)
        current_freqs_cis = torch.tensor([[200.0], [201.0]], dtype=torch.complex64)

        combined_sparse = current.concat_temporal_at_batch_start(cached)
        combined_freqs_cis = SparseMultiHeadAttention._concat_temporal_freqs(
            cached,
            current,
            cached_freqs_cis,
            current_freqs_cis,
        )

        assert combined_sparse.coords[:, :2].tolist() == [[0, -1], [0, -1], [0, 0], [0, 1]]
        assert torch.equal(
            combined_freqs_cis,
            torch.tensor([[100.0], [200.0], [101.0], [201.0]], dtype=torch.complex64),
        )

    def test_qk_rope_reuses_spatial_cache_across_calls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        coords = torch.tensor([[0, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=torch.int32)
        feats = torch.randn(2, 1, 8)
        q = SparseTensor(feats=feats, coords=coords)
        k = q.replace(q.feats.clone())

        attn = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
        )

        compute_calls = 0
        original_compute = attn.rope.compute_freqs_cis

        def _counting_compute(
            positions: torch.Tensor,
            has_special_tokens: bool | None = None,
        ) -> torch.Tensor:
            nonlocal compute_calls
            compute_calls += 1
            return original_compute(positions, has_special_tokens=has_special_tokens)

        monkeypatch.setattr(attn.rope, "compute_freqs_cis", _counting_compute)

        attn._q_kv_rope(q, k)
        attn._q_kv_rope(q.replace(q.feats.clone()), k.replace(k.feats.clone()))

        assert compute_calls == 1

    def test_qk_rope_cache_invalidates_after_in_place_coord_update(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        q = SparseTensor(
            feats=torch.randn(2, 1, 8),
            coords=torch.tensor([[0, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=torch.int32),
            has_special_tokens=False,
        )
        attn = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
        )

        compute_calls = 0
        original_compute = attn.rope.compute_freqs_cis

        def _counting_compute(
            positions: torch.Tensor,
            has_special_tokens: bool | None = None,
        ) -> torch.Tensor:
            nonlocal compute_calls
            compute_calls += 1
            return original_compute(positions, has_special_tokens=has_special_tokens)

        monkeypatch.setattr(attn.rope, "compute_freqs_cis", _counting_compute)

        positions = q.coords[:, 1:]
        cached_before = attn.rope.get_cached_freqs_cis(q, positions)
        cached_again = attn.rope.get_cached_freqs_cis(q, positions)
        q.coords[0, 1] += 1
        cached_after = attn.rope.get_cached_freqs_cis(q, q.coords[:, 1:])

        assert compute_calls == 2
        assert cached_again.data_ptr() == cached_before.data_ptr()
        assert not torch.equal(cached_after, cached_before)

    def test_qk_rope_cache_supports_inference_mode_tensors(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        attn = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
        )

        with torch.inference_mode():
            sparse = SparseTensor(
                feats=torch.randn(2, 1, 8),
                coords=torch.tensor([[0, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=torch.int32),
                has_special_tokens=False,
            )
            freqs_first = attn.rope.get_cached_freqs_cis(sparse, sparse.coords[:, 1:])
            freqs_second = attn.rope.get_cached_freqs_cis(sparse, sparse.coords[:, 1:])

        assert freqs_first.data_ptr() == freqs_second.data_ptr()

    def test_flat_kv_cache_reuses_frequency_compute_without_storing_key_freqs(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        attn = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
        )

        compute_calls = 0
        original_compute = attn.rope.compute_freqs_cis

        def _counting_compute(
            positions: torch.Tensor,
            has_special_tokens: bool | None = None,
        ) -> torch.Tensor:
            nonlocal compute_calls
            compute_calls += 1
            return original_compute(positions, has_special_tokens=has_special_tokens)

        monkeypatch.setattr(attn.rope, "compute_freqs_cis", _counting_compute)
        monkeypatch.setattr(
            attention_modules,
            "sparse_scaled_dot_product_attention",
            lambda q, k, v, **kwargs: q,
        )

        step0 = SparseTensor(
            feats=torch.randn(1, 8),
            coords=torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.int32),
        )
        step1 = SparseTensor(
            feats=torch.randn(1, 8),
            coords=torch.tensor([[0, 1, 0, 0, 0]], dtype=torch.int32),
        )

        kv_cache: dict[str, object] = {}
        attn(step0, kv_cache=kv_cache, kv_cache_size=1)
        attn(step1, kv_cache=kv_cache, kv_cache_size=1)

        assert compute_calls == 2
        assert "cached_k_freqs_cis" not in kv_cache
        assert isinstance(kv_cache["cached_k_feats"], torch.Tensor)

    def test_single_batch_kv_cache_uses_flat_tensor_fast_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        attn = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=False,
        )

        def _fail_prepare(*args: object, **kwargs: object) -> object:
            del args, kwargs
            raise AssertionError("single-batch fast path should bypass sparse KV preparation")

        def _fail_update(*args: object, **kwargs: object) -> object:
            del args, kwargs
            raise AssertionError("single-batch fast path should bypass sparse KV cache updates")

        attention_calls: list[tuple[bool, list[int] | None]] = []

        def _record_attention(
            q: SparseTensor,
            k: SparseTensor | torch.Tensor,
            v: SparseTensor | torch.Tensor,
            **kwargs: object,
        ) -> SparseTensor:
            del v
            attention_calls.append((isinstance(k, torch.Tensor), kwargs.get("kv_seqlen")))
            return q

        monkeypatch.setattr(attn, "_prepare_kv_cache", _fail_prepare)
        monkeypatch.setattr(attn, "_update_kv_cache", _fail_update)
        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _record_attention)

        step0 = SparseTensor(
            feats=torch.randn(1, 1, 8),
            coords=torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.int32),
            has_special_tokens=False,
        )
        step1 = SparseTensor(
            feats=torch.randn(1, 1, 8),
            coords=torch.tensor([[0, 1, 0, 0, 0]], dtype=torch.int32),
            has_special_tokens=False,
        )

        kv_cache: dict[str, object] = {}
        attn(step0, kv_cache=kv_cache, kv_cache_size=1)
        attn(step1, kv_cache=kv_cache, kv_cache_size=1)

        assert attention_calls == [(True, [1]), (True, [2])]
        assert isinstance(kv_cache["cached_k_feats"], torch.Tensor)
        assert isinstance(kv_cache["cached_v_feats"], torch.Tensor)
        assert isinstance(kv_cache["cached_times"], torch.Tensor)
        assert "cached_k" not in kv_cache
        assert "cached_v" not in kv_cache
        assert kv_cache["cached_times"].tolist() == [0]

    def test_single_batch_flat_kv_cache_matches_sparse_path_for_multistep_window(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        attn_fast = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=False,
        )
        attn_slow = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=False,
        )
        attn_slow.load_state_dict(attn_fast.state_dict())

        monkeypatch.setattr(
            attention_modules,
            "sparse_scaled_dot_product_attention",
            lambda q, k, v, **kwargs: q,
        )
        monkeypatch.setattr(attn_slow, "_can_use_flat_kv_cache_fast_path", lambda *args, **kwargs: False)

        steps = [
            SparseTensor(
                feats=torch.randn(1, 1, 8),
                coords=torch.tensor([[0, timestep, 0, 0, 0]], dtype=torch.int32),
                has_special_tokens=False,
            )
            for timestep in (0, 1, 2)
        ]

        fast_cache: dict[str, object] = {}
        slow_cache: dict[str, object] = {}
        for step in steps:
            attn_fast(step, kv_cache=fast_cache, kv_cache_size=2)
            attn_slow(step, kv_cache=slow_cache, kv_cache_size=2)

            assert isinstance(fast_cache["cached_times"], torch.Tensor)
            assert isinstance(fast_cache["cached_k_feats"], torch.Tensor)
            assert isinstance(fast_cache["cached_v_feats"], torch.Tensor)
            assert torch.equal(fast_cache["cached_times"], slow_cache["cached_k"].coords[:, 1])
            assert torch.equal(fast_cache["cached_k_feats"], slow_cache["cached_k"].feats)
            assert torch.equal(fast_cache["cached_v_feats"], slow_cache["cached_v"].feats)

    def test_single_batch_flat_kv_cache_matches_sparse_path_with_rope(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        attn_fast = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
        )
        attn_slow = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
        )
        attn_slow.load_state_dict(attn_fast.state_dict())

        attention_records: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {"fast": [], "slow": []}
        active_path = {"name": "fast"}

        def _record_attention(
            q: SparseTensor,
            k: SparseTensor | torch.Tensor,
            v: SparseTensor | torch.Tensor,
            **kwargs: object,
        ) -> SparseTensor:
            del v, kwargs
            key_feats = k.clone() if isinstance(k, torch.Tensor) else k.feats.clone()
            attention_records[active_path["name"]].append((q.feats.clone(), key_feats))
            return q

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _record_attention)
        monkeypatch.setattr(attn_slow, "_can_use_flat_kv_cache_fast_path", lambda *args, **kwargs: False)

        steps = [
            SparseTensor(
                feats=torch.randn(1, 1, 8),
                coords=torch.tensor([[0, timestep, 0, 0, 0]], dtype=torch.int32),
                has_special_tokens=False,
            )
            for timestep in (0, 1, 2)
        ]

        fast_cache: dict[str, object] = {}
        slow_cache: dict[str, object] = {}
        for step in steps:
            active_path["name"] = "fast"
            attn_fast(step, kv_cache=fast_cache, kv_cache_size=2)
            active_path["name"] = "slow"
            attn_slow(step, kv_cache=slow_cache, kv_cache_size=2)

            assert isinstance(fast_cache["cached_times"], torch.Tensor)
            assert isinstance(fast_cache["cached_k_feats"], torch.Tensor)
            assert "cached_k_freqs_cis" not in fast_cache
            assert torch.equal(fast_cache["cached_times"], slow_cache["cached_k"].coords[:, 1])
            fast_q, fast_k = attention_records["fast"][-1]
            slow_q, slow_k = attention_records["slow"][-1]
            torch.testing.assert_close(fast_q, slow_q, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(fast_k, slow_k, atol=1e-6, rtol=1e-6)

    def test_update_kv_cache_does_not_call_get_last_k_timesteps(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        attn = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=False,
        )

        def _fail_get_last_k_timesteps(self: SparseTensor, k: int) -> SparseTensor:
            del k
            raise AssertionError("_update_kv_cache should not call get_last_k_timesteps")

        monkeypatch.setattr(SparseTensor, "get_last_k_timesteps", _fail_get_last_k_timesteps)

        k = SparseTensor(
            feats=torch.randn(3, 1, 8),
            coords=torch.tensor(
                [[0, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 2, 0, 0, 0]],
                dtype=torch.int32,
            ),
        )
        v = k.replace(torch.randn_like(k.feats))
        k_freqs_cis = torch.randn(3, 4, dtype=torch.complex64)

        kv_cache = attn._update_kv_cache(
            k,
            v,
            kv_cache={},
            kv_cache_size=2,
            kv_cache_detach=False,
            k_freqs_cis=k_freqs_cis,
        )

        assert torch.equal(
            kv_cache["cached_k"].coords,
            torch.tensor([[0, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=torch.int32),
        )
        assert torch.equal(
            kv_cache["cached_v"].coords,
            torch.tensor([[0, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=torch.int32),
        )
        assert torch.equal(kv_cache["cached_k_freqs_cis"], k_freqs_cis[-2:])

    def test_qk_rope_with_precomputed_k_freqs_matches_recompute_path(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        attn = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
        )

        cached_k = SparseTensor(
            feats=torch.randn(1, 1, 8),
            coords=torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.int32),
        )
        current_q = SparseTensor(
            feats=torch.randn(1, 1, 8),
            coords=torch.tensor([[0, 1, 0, 0, 0]], dtype=torch.int32),
        )
        current_k = current_q.replace(current_q.feats.clone())

        cached_k_freqs_cis = attn.rope.get_cached_freqs_cis(cached_k, cached_k.coords[:, 1:])
        current_q_freqs_cis = attn.rope.get_cached_freqs_cis(current_q, current_q.coords[:, 1:])
        current_k_freqs_cis = attn.rope.get_cached_freqs_cis(current_k, current_k.coords[:, 1:])

        combined_k, _, combined_k_freqs_cis = attn._prepare_kv_cache(
            current_k,
            current_k,
            cached_k=cached_k,
            cached_v=cached_k,
            current_k_freqs_cis=current_k_freqs_cis,
            cached_k_freqs_cis=cached_k_freqs_cis,
        )

        q_cached, k_cached = attn._q_kv_rope(
            current_q.replace(current_q.feats.clone()),
            combined_k.replace(combined_k.feats.clone()),
            q_freqs_cis=current_q_freqs_cis,
            k_freqs_cis=combined_k_freqs_cis,
        )
        q_recomputed, k_recomputed = attn._q_kv_rope(
            current_q.replace(current_q.feats.clone()),
            combined_k.replace(combined_k.feats.clone()),
        )

        assert torch.allclose(q_cached.feats, q_recomputed.feats)
        assert torch.allclose(k_cached.feats, k_recomputed.feats)

    def test_prepare_kv_cache_keeps_precomputed_freqs_aligned_for_multi_batch(self) -> None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
            SparseMultiHeadAttention,
        )
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        attn = SparseMultiHeadAttention(
            channels=8,
            num_heads=1,
            use_rope=True,
        )

        cached_k = SparseTensor(
            feats=torch.randn(2, 1, 8),
            coords=torch.tensor(
                [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]],
                dtype=torch.int32,
            ),
        )
        current_k = SparseTensor(
            feats=torch.randn(2, 1, 8),
            coords=torch.tensor(
                [[0, 1, 0, 0, 0], [1, 1, 0, 0, 0]],
                dtype=torch.int32,
            ),
        )

        cached_k_freqs_cis = attn.rope.get_cached_freqs_cis(cached_k, cached_k.coords[:, 1:])
        current_k_freqs_cis = attn.rope.get_cached_freqs_cis(current_k, current_k.coords[:, 1:])

        combined_k, _, combined_k_freqs_cis = attn._prepare_kv_cache(
            current_k,
            current_k.replace(current_k.feats.clone()),
            cached_k=cached_k,
            cached_v=cached_k.replace(cached_k.feats.clone()),
            current_k_freqs_cis=current_k_freqs_cis,
            cached_k_freqs_cis=cached_k_freqs_cis,
        )

        assert combined_k_freqs_cis is not None
        recomputed_freqs_cis = attn.rope.compute_freqs_cis(combined_k.coords[:, 1:])

        assert torch.allclose(combined_k_freqs_cis, recomputed_freqs_cis)


class TestCausalMaskDecoderScheduling:
    def test_temporal_causal_attention_caches_linear_group_plan(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.full_attn as full_attn
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        num_timesteps = 130
        coords = torch.tensor(  # [T,5]
            [[0, timestep, 0, 0, 0] for timestep in range(num_timesteps)],
            dtype=torch.int32,
        )
        q_feats = torch.arange(num_timesteps * 2, dtype=torch.float32).reshape(num_timesteps, 1, 2)  # [T,H,D]
        q = SparseTensor(feats=q_feats, coords=coords, has_special_tokens=False)
        k = q.replace(q_feats + 1.0)  # [T,H,D]
        v = q.replace(q_feats + 2.0)  # [T,H,D]
        observed_group_shapes: list[tuple[int, int]] = []

        def _fake_group_attention(
            query: torch.Tensor,  # [Tq_group,H,D]
            key: torch.Tensor,  # [Tkv_prefix,H,D]
            value: torch.Tensor,  # [Tkv_prefix,H,Dv]
        ) -> torch.Tensor:  # [Tq_group,H,Dv]
            assert value.shape[0] == key.shape[0]
            observed_group_shapes.append((query.shape[0], key.shape[0]))
            return query

        monkeypatch.setattr(full_attn, "_unmasked_group_scaled_dot_product_attention", _fake_group_attention)
        plan = full_attn._get_sparse_temporal_causal_plan(q)
        cached_plan = full_attn._get_sparse_temporal_causal_plan(q)
        output = full_attn.sparse_scaled_dot_product_attention(  # [T,H,D]
            q,
            k,
            v,
            temporal_causal_mask=True,
        ).feats

        assert cached_plan is plan
        assert len(plan.groups) == num_timesteps
        assert plan.groups[0] == (0, 1, 0, 1)
        assert plan.groups[-1] == (num_timesteps - 1, num_timesteps, 0, num_timesteps)
        assert plan.token_order is None
        assert plan.inverse_token_order is None
        assert observed_group_shapes == [(1, timestep + 1) for timestep in range(num_timesteps)]
        assert all(not isinstance(value, torch.Tensor) for value in q.get_spatial_cache().values())
        assert output.shape == q_feats.shape

    def test_t1_decode_matches_bidirectional(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

        _TemporalFakeDecoder.instances.clear()
        monkeypatch.setattr(sparse_autoencoder, "Decoder", _TemporalFakeDecoder)

        bidirectional = _build_minimal_autoencoder()
        causal_mask = _build_minimal_autoencoder(
            decoder_temporal_mode="causal_mask",
            decoder_temporal_query_latent_steps=1,
            decoder_temporal_cache_latent_steps=None,
            decoder_temporal_detach_cache=True,
        )

        latent = _make_temporal_sparse([1.5])

        bidirectional_decoded = bidirectional.decode(latent, training=True).sample
        causal_decoded = causal_mask.decode(latent, training=True).sample

        assert torch.allclose(bidirectional_decoded.feats, causal_decoded.feats)
        assert torch.equal(bidirectional_decoded.coords, causal_decoded.coords)

    def test_causal_mask_training_ignores_future_timesteps(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

        _TemporalFakeDecoder.instances.clear()
        monkeypatch.setattr(sparse_autoencoder, "Decoder", _TemporalFakeDecoder)

        bidirectional = _build_minimal_autoencoder()
        causal_mask = _build_minimal_autoencoder(
            decoder_temporal_mode="causal_mask",
            decoder_temporal_query_latent_steps=1,
            decoder_temporal_cache_latent_steps=None,
            decoder_temporal_detach_cache=True,
        )

        latent_a = _make_temporal_sparse([1.0, 2.0, 3.0])
        latent_b = _make_temporal_sparse([1.0, 2.0, 30.0])

        bidirectional_a = bidirectional.decode(latent_a, training=True).sample
        bidirectional_b = bidirectional.decode(latent_b, training=True).sample
        causal_a = causal_mask.decode(latent_a, training=True).sample
        causal_b = causal_mask.decode(latent_b, training=True).sample

        bidirectional_first_a = bidirectional_a.feats[bidirectional_a.coords[:, 1] == 0]
        bidirectional_first_b = bidirectional_b.feats[bidirectional_b.coords[:, 1] == 0]
        causal_first_a = causal_a.feats[causal_a.coords[:, 1] == 0]
        causal_first_b = causal_b.feats[causal_b.coords[:, 1] == 0]

        assert not torch.allclose(bidirectional_first_a, bidirectional_first_b)
        assert torch.allclose(causal_first_a, causal_first_b)

    def test_causal_mask_eval_uses_local_temporal_offsets_for_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

        _TemporalFakeDecoder.instances.clear()
        monkeypatch.setattr(sparse_autoencoder, "Decoder", _TemporalFakeDecoder)

        causal_mask = _build_minimal_autoencoder(
            decoder_temporal_mode="causal_mask",
            decoder_temporal_query_latent_steps=1,
            decoder_temporal_cache_latent_steps=3,
            decoder_temporal_detach_cache=True,
        )
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])

        causal_mask.decode(latent, training=False)

        decoder = _TemporalFakeDecoder.instances[0]
        assert len(decoder.calls) == 3
        assert decoder.calls[0]["temporal_causal_mask"] is False
        assert decoder.calls[0]["coords"][:, 1].tolist() == [0]
        assert decoder.calls[1]["combined_coords"][:, 1].tolist() == [2, 3]
        assert decoder.calls[2]["combined_coords"][:, 1].tolist() == [1, 2, 3]

    def test_causal_mask_training_matches_kvcache_eval(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

        _TemporalFakeDecoder.instances.clear()
        monkeypatch.setattr(sparse_autoencoder, "Decoder", _TemporalFakeDecoder)

        model = _build_minimal_autoencoder(
            decoder_temporal_mode="causal_mask",
            decoder_temporal_query_latent_steps=1,
            decoder_temporal_cache_latent_steps=3,
            decoder_temporal_detach_cache=True,
        )
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])

        train_decoded = model.decode(latent, training=True).sample
        eval_decoded = model.decode(latent, training=False).sample

        assert torch.allclose(train_decoded.feats, eval_decoded.feats)
        assert torch.equal(train_decoded.coords, eval_decoded.coords)

    def test_real_decoder_causal_mask_training_matches_kvcache_eval_with_reference_attention(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        model = _build_minimal_autoencoder(
            decoder_temporal_mode="causal_mask",
            decoder_temporal_query_latent_steps=1,
            decoder_temporal_cache_latent_steps=3,
            decoder_temporal_detach_cache=True,
            encoder_use_checkpoint=False,
            decoder_use_checkpoint=False,
        )
        model.eval()
        latent = _make_temporal_sparse([1.0, 2.0, 3.0])

        monkeypatch.setattr(
            attention_modules,
            "sparse_scaled_dot_product_attention",
            _reference_sparse_attention,
        )
        monkeypatch.setattr(
            attention_modules,
            "tensor_varlen_scaled_dot_product_attention",
            _reference_tensor_attention,
        )

        train_decoded = model.decode(latent, training=True).sample
        eval_decoded = model.decode(latent, training=False).sample

        assert torch.allclose(train_decoded.feats, eval_decoded.feats, atol=1e-6, rtol=1e-6)
        assert torch.equal(train_decoded.coords, eval_decoded.coords)


class TestSparseTensorTemporalMethods:
    """Tests for SparseTensor temporal splitting methods."""

    @pytest.fixture
    def sample_sparse_tensor(self):
        """Create a sample SparseTensor for testing."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        # Create tensor with 4 batches, 8 time steps
        batch_size = 4
        time_steps = 8
        height_patches = 4
        width_patches = 4
        feat_dim = 192

        n_patches = batch_size * time_steps * height_patches * width_patches
        feats = torch.randn(n_patches, feat_dim)

        # Create coordinates [batch, T, H, W, Z]
        coords = []
        for b in range(batch_size):
            for t in range(time_steps):
                for h in range(height_patches):
                    for w in range(width_patches):
                        coords.append([b, t, h, w, 0])

        coords = torch.tensor(coords, dtype=torch.int32)

        return SparseTensor(feats=feats, coords=coords)

    def test_get_temporal_range(self, sample_sparse_tensor):
        """Test get_temporal_range method."""
        min_t, max_t = sample_sparse_tensor.get_temporal_range()
        assert min_t == 0
        assert max_t == 7  # 8 time steps, 0-indexed

    def test_split_by_temporal_batches_non_overlapping(self, sample_sparse_tensor):
        """Test splitting with non-overlapping windows."""
        slices = sample_sparse_tensor.split_by_temporal_batches(
            frame_batch_size=4,
            frame_batch_strides=4,
            adjust_temporal=False,
        )

        # Should have 2 slices: [0,4) and [4,8)
        assert len(slices) == 2

        # Check first slice temporal range
        min_t, max_t = slices[0].get_temporal_range()
        assert min_t == 0
        assert max_t == 3

        # Check second slice temporal range
        min_t, max_t = slices[1].get_temporal_range()
        assert min_t == 4
        assert max_t == 7

    def test_split_by_temporal_batches_overlapping(self, sample_sparse_tensor):
        """Test splitting with overlapping windows."""
        slices = sample_sparse_tensor.split_by_temporal_batches(
            frame_batch_size=4,
            frame_batch_strides=2,
            adjust_temporal=False,
        )

        # Should have 4 slices starting at: 0, 2, 4, 6
        # [0,4), [2,6), [4,8), [6,10) - last one partial
        assert len(slices) == 4

    def test_split_by_temporal_batches_empty_tensor(self):
        """Test splitting an empty tensor."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        empty_feats = torch.empty(0, 192)
        empty_coords = torch.empty(0, 5, dtype=torch.int32)
        empty_tensor = SparseTensor(feats=empty_feats, coords=empty_coords)

        slices = empty_tensor.split_by_temporal_batches(frame_batch_size=4)
        assert len(slices) == 0

    def test_split_by_temporal_batches_invalid_params(self, sample_sparse_tensor):
        """Test that invalid parameters raise errors."""
        with pytest.raises(ValueError, match="frame_batch_size must be positive"):
            sample_sparse_tensor.split_by_temporal_batches(frame_batch_size=0)

        with pytest.raises(ValueError, match="frame_batch_strides must be positive"):
            sample_sparse_tensor.split_by_temporal_batches(frame_batch_size=4, frame_batch_strides=0)


class TestDiagonalGaussianDistribution:
    """Tests for DiagonalGaussianDistribution class."""

    @pytest.fixture
    def sample_parameters(self):
        """Create sample parameters for distribution."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
            SparseTensor,
        )

        batch_size = 4
        n_patches = 64
        latent_channels = 8

        # Parameters tensor: [mean, logvar] concatenated
        feats = torch.randn(n_patches, 2 * latent_channels)
        coords = torch.zeros(n_patches, 5, dtype=torch.int32)
        for i in range(n_patches):
            coords[i, 0] = i % batch_size
            coords[i, 1] = i // batch_size

        return SparseTensor(feats=feats, coords=coords)

    def test_sample(self, sample_parameters):
        """Test sampling from distribution."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            DiagonalGaussianDistribution,
        )

        dist = DiagonalGaussianDistribution(sample_parameters)
        sample = dist.sample()

        # Sample should have shape [n_patches, latent_channels]
        assert sample.shape == (sample_parameters.feats.shape[0], sample_parameters.feats.shape[1] // 2)

    def test_mode(self, sample_parameters):
        """Test mode (mean) of distribution."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            DiagonalGaussianDistribution,
        )

        dist = DiagonalGaussianDistribution(sample_parameters)
        mode = dist.mode()

        # Mode should equal the mean (first half of parameters)
        expected = sample_parameters.feats[:, : sample_parameters.feats.shape[1] // 2]
        assert torch.allclose(mode, expected.to(mode.dtype))

    def test_kl_divergence(self, sample_parameters):
        """Test KL divergence computation."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            DiagonalGaussianDistribution,
        )

        dist = DiagonalGaussianDistribution(sample_parameters)
        kl = dist.kl()

        # KL should be non-negative (returns tensor per sample)
        assert (kl >= 0).all()

    def test_kl_divergence_with_other_sparse_distribution(self, sample_parameters):
        """KL against another sparse distribution should support sparse [N, C] tensors."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            DiagonalGaussianDistribution,
        )

        dist = DiagonalGaussianDistribution(sample_parameters)
        other = DiagonalGaussianDistribution(sample_parameters.replace(sample_parameters.feats + 0.1))

        kl = dist.kl(other)

        assert kl.shape == (sample_parameters.feats.shape[0],)
        assert torch.isfinite(kl).all()

    def test_deterministic_distribution_returns_per_token_zeros(self, sample_parameters):
        """Deterministic KL/NLL should stay on-device and preserve per-token shape."""
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            DiagonalGaussianDistribution,
        )

        dist = DiagonalGaussianDistribution(sample_parameters, deterministic=True)
        kl = dist.kl()
        nll = dist.nll(dist.mode())

        assert kl.shape == (sample_parameters.feats.shape[0],)
        assert nll.shape == (sample_parameters.feats.shape[0],)
        assert kl.device == sample_parameters.feats.device
        assert nll.device == sample_parameters.feats.device
        assert torch.count_nonzero(kl) == 0
        assert torch.count_nonzero(nll) == 0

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

"""Integration tests for dataset pipeline with real data.

These tests verify the full data loading pipeline:
- Cosmos dataset discovery
- WebDataset loading from S3
- Sparse augmentor processing
- Output format validation

Requirements:
- S3 credentials configured (credentials/s3_training.secret)
- Network access to S3 bucket
- Valid wdinfo JSON files on S3

Usage:
    pytest projects/cosmos3/tokenizer/uniae/tests/test_dataset_integration.py -v --L1
    TOKENIZER_RUN_S3_INTEGRATION_TESTS=1 pytest \
        projects/cosmos3/tokenizer/uniae/tests/test_dataset_integration.py -v --L1

Note:
    These tests may skip if:
    - Live S3 tests were not explicitly enabled
    - S3 credentials are not found
    - Optional dataset or video-decoder dependencies are unavailable
    - wdinfo files are not discoverable (JSON parsing issues on S3)
    - No data is found in the configured datasets
"""

import importlib.util
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

pytestmark = []

HAS_DATASET_DEPENDENCIES = importlib.util.find_spec("ftfy") is not None
HAS_VIDEO_DECODER = importlib.util.find_spec("torchcodec") is not None
RUN_S3_INTEGRATION_TESTS = os.environ.get("TOKENIZER_RUN_S3_INTEGRATION_TESTS", "").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
skip_without_dataset_dependencies = pytest.mark.skipif(
    not HAS_DATASET_DEPENDENCIES,
    reason="Tokenizer dataset integration tests require the optional ftfy dependency",
)
skip_without_video_decoder = pytest.mark.skipif(
    not HAS_VIDEO_DECODER,
    reason="Tokenizer video integration tests require the optional torchcodec dependency",
)
skip_without_s3_integration_opt_in = pytest.mark.skipif(
    not RUN_S3_INTEGRATION_TESTS,
    reason="Set TOKENIZER_RUN_S3_INTEGRATION_TESTS=1 to run live S3 integration tests",
)


class _FakeHFTokenizer:
    """Minimal tokenizer stub for unit tests that must not hit HF cache/network."""

    pad_token = "<pad>"
    eos_token = "<eos>"

    def __init__(self) -> None:
        self.padding_side = "right"

    def add_special_tokens(self, special_tokens_dict: dict[str, list[str]]) -> None:
        return None

    def convert_tokens_to_ids(self, token: str) -> int:
        return 0 if token == self.pad_token else 1

    def __call__(
        self,
        texts: str | list[str],
        return_tensors: str = "pt",
        max_length: int | None = None,
        padding: str | bool = False,
        truncation: bool = False,
        add_special_tokens: bool = False,
    ) -> object:
        if isinstance(texts, str):
            texts = [texts]

        width = max_length if isinstance(max_length, int) and max_length > 0 else 8
        input_ids = torch.zeros((len(texts), width), dtype=torch.long)
        for row, text in enumerate(texts):
            token_count = min(len(str(text).split()) or 1, width)
            input_ids[row, :token_count] = torch.arange(2, 2 + token_count, dtype=torch.long)
        return type("TokenizedOutput", (), {"input_ids": input_ids})()


@skip_without_dataset_dependencies
@pytest.mark.L1
class TestSparseAugmentorUnit:
    """Unit tests for sparse augmentors (no S3 credentials required)."""

    def test_sparse_image_augmentor_temporal_padding(self):
        """Test that temporal_padding_to is correctly applied in SparseImageAugmentor."""
        from cosmos_framework.data.tokenizer.visual.cosmos_adapter import SparseImageAugmentor

        # Create a fake image
        fake_image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))

        # Test with temporal_padding_to=4 (Video S1 config)
        augmentor = SparseImageAugmentor(
            input_keys=["images"],
            patch_size=(4, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(256, 256),
            size_factor=16,
            temporal_padding_to=4,
            random_resolution=False,
            random_crop=False,
        )

        # Process the image
        data_dict = {"images": fake_image}
        result = augmentor(data_dict)

        # Verify output
        assert "feats" in result
        assert "coords" in result
        assert "images" not in result  # Original key should be removed

        feats = result["feats"]
        coords = result["coords"]

        # With temporal_padding_to=4 and patch_size[0]=4, T coord should be 0
        t_coords = coords[:, 0]
        assert t_coords.max() == 0, (
            f"With temporal_padding_to=4 and patch_size[0]=4, T coord should be 0, got max {t_coords.max()}"
        )

        print(f"SparseImageAugmentor: feats shape {feats.shape}, coords T range: {t_coords.min()}-{t_coords.max()}")

    def test_sparse_image_text_augmentor_temporal_padding(self, monkeypatch: pytest.MonkeyPatch):
        """Test that temporal_padding_to is correctly applied in SparseImageTextAugmentor."""
        from cosmos_framework.data.tokenizer.visual import sparse_preprocessors
        from cosmos_framework.data.tokenizer.visual.cosmos_adapter import SparseImageTextAugmentor

        monkeypatch.setattr(
            sparse_preprocessors, "load_auto_tokenizer_from_cache", lambda *args, **kwargs: _FakeHFTokenizer()
        )

        # Create fake data
        fake_image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
        fake_caption = {
            "qwen2p5_7b_short": "A test image.",
            "qwen2p5_7b_medium": "A test image with medium description.",
            "qwen2p5_7b_long": "A test image with a longer and more detailed description.",
        }

        # Test with temporal_padding_to=4
        augmentor = SparseImageTextAugmentor(
            input_keys=["images", "captions_qwen2p5_7b_v4"],
            patch_size=(4, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(256, 256),
            size_factor=16,
            temporal_padding_to=4,
            random_resolution=False,
            random_crop=False,
            text_field=["captions_qwen2p5_7b_v4"],
            text_field_rate=[1.0],
            text_context_length=64,
            tokenizer_name="siglip2",
            caption_variant="qwen2p5_7b_short",
        )

        # Process the data
        data_dict = {"images": fake_image, "captions_qwen2p5_7b_v4": fake_caption}
        result = augmentor(data_dict)

        # Verify image output
        assert "feats" in result
        assert "coords" in result

        # Verify temporal padding
        t_coords = result["coords"][:, 0]
        assert t_coords.max() == 0, f"T coord should be 0, got max {t_coords.max()}"

        # Verify text output
        assert "text_inputs" in result
        assert "text_targets" in result
        assert result["text_inputs"].shape[0] == 64

        # Original keys should be removed
        assert "images" not in result
        assert "captions_qwen2p5_7b_v4" not in result

        print(f"SparseImageTextAugmentor: coords T range: {t_coords.min()}-{t_coords.max()}")

    def test_config_temporal_padding_propagation(self, monkeypatch: pytest.MonkeyPatch):
        """Test that temporal_padding_to from config propagates to augmentation functions."""
        from cosmos_framework.configs.core import instantiate
        from cosmos_framework.data.tokenizer.visual import sparse_preprocessors
        from cosmos_framework.data.tokenizer.visual.cosmos_adapter import (
            sparse_image_text_train_augmentations,
            sparse_image_train_augmentations,
        )
        from cosmos_framework.data.tokenizer.visual.dataset_provider import SparseDatasetConfig

        monkeypatch.setattr(
            sparse_preprocessors, "load_auto_tokenizer_from_cache", lambda *args, **kwargs: _FakeHFTokenizer()
        )

        # Create Video S1 config
        config = SparseDatasetConfig(
            patch_size=(4, 16, 16),
            temporal_padding_to=4,
        )

        # Get augmentations with config values
        image_augs = sparse_image_train_augmentations(
            input_keys=["images"],
            patch_size=config.patch_size,
            min_resolution=config.min_resolution,
            max_resolution=config.max_resolution,
            size_factor=config.size_factor,
            temporal_padding_to=config.temporal_padding_to,
            random_resolution=config.random_resolution,
            horizontal_flip=config.horizontal_flip,
        )

        # Instantiate and check the augmentor has correct temporal_padding_to
        augmentor = instantiate(image_augs["to_sparse"])
        assert augmentor.temporal_padding_to == 4, (
            f"Augmentor temporal_padding_to should be 4, got {augmentor.temporal_padding_to}"
        )

        # Same for image-text augmentations
        image_text_augs = sparse_image_text_train_augmentations(
            input_keys=["images", "captions_qwen2p5_7b_v4"],
            patch_size=config.patch_size,
            min_resolution=config.min_resolution,
            max_resolution=config.max_resolution,
            size_factor=config.size_factor,
            temporal_padding_to=config.temporal_padding_to,
            text_field=config.text_field,
            text_field_rate=config.text_field_rate,
            text_context_length=config.text_context_length,
            tokenizer_name=config.tokenizer_name,
            caption_variant=config.caption_variant,
            horizontal_flip=config.horizontal_flip,
        )

        augmentor2 = instantiate(image_text_augs["to_sparse"])
        assert augmentor2.temporal_padding_to == 4, (
            f"ImageText augmentor temporal_padding_to should be 4, got {augmentor2.temporal_padding_to}"
        )

        print("Config temporal_padding_to propagation verified")


# Check if S3 credentials are available
S3_CREDENTIALS_PATH = Path(__file__).resolve().parents[5] / "credentials" / "s3_training.secret"
HAS_S3_CREDENTIALS = S3_CREDENTIALS_PATH.is_file()

skip_without_credentials = pytest.mark.skipif(
    not HAS_S3_CREDENTIALS, reason=f"S3 credentials not found at {S3_CREDENTIALS_PATH}"
)


def _check_dataset_has_data(dataset: Any) -> Any:
    """Check if dataset has any data, skip test if not.

    This handles cases where:
    - wdinfo JSON files have parsing issues
    - S3 bucket paths are incorrect
    - Network connectivity issues
    - Worker allocation constraints for multi-aspect-ratio loading
    """
    try:
        built = dataset.build_dataset()
        # Check if we have any tar files
        if hasattr(dataset, "wdinfo") and hasattr(dataset.wdinfo, "tar_files"):
            if len(dataset.wdinfo.tar_files) == 0:
                pytest.skip("No data found in dataset (wdinfo discovery failed - check S3 JSON files)")
        return built
    except AssertionError as e:
        if "Did not find any data" in str(e):
            pytest.skip(f"Dataset has no data: {e}")
        raise


def _is_multi_aspect_worker_allocation_error(error: AssertionError) -> bool:
    """Return whether an assertion came from the known worker-topology guard."""
    traceback = error.__traceback__
    while traceback is not None:
        code = traceback.tb_frame.f_code
        if code.co_name == "_allocate_workers_to_aspects" and code.co_filename.endswith(
            "cosmos_framework/data/tokenizer/visual/distributors.py"
        ):
            return True
        traceback = traceback.tb_next
    return False


def _safe_iterate(dataset_or_iter: Iterable[Any], max_samples: int = 5) -> Iterator[Any]:
    """Safely iterate over dataset, skipping if worker allocation fails.

    Multi-aspect-ratio distributor requires num_workers >= num_aspects.
    In test environment with limited workers, this may fail.
    """
    try:
        count = 0
        for sample in dataset_or_iter:
            yield sample
            count += 1
            if count >= max_samples:
                return
    except AssertionError as error:
        if _is_multi_aspect_worker_allocation_error(error):
            pytest.skip("Dataset iteration requires at least one worker per configured aspect ratio")
        raise


@skip_without_credentials
@skip_without_dataset_dependencies
@skip_without_s3_integration_opt_in
@pytest.mark.L1
class TestSparseImageDatasetIntegration:
    """Integration tests for sparse image dataset pipeline."""

    def test_sparse_image_dataset_with_pretrain_data(self):
        """Test full pipeline with pretrain dataset (without synthetic)."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            SparseDatasetConfig,
            get_sparse_image_dataset,
        )

        # Use debug dataset for faster testing
        config = SparseDatasetConfig(
            patch_size=(1, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(256, 256),
            size_factor=16,
            random_resolution=False,  # Deterministic for testing
        )

        # Create dataset
        dataset = get_sparse_image_dataset(
            dataset_name="pretrain_20250520_without_synthetic",
            object_store="s3",
            is_train=True,
            config=config,
        )

        # Build the dataset pipeline (skip if no data)
        built_dataset = _check_dataset_has_data(dataset)

        # Iterate through a few samples (using _safe_iterate for worker allocation handling)
        num_samples = 0
        max_samples = 5

        for sample in _safe_iterate(built_dataset, max_samples):
            # Verify required keys
            assert "feats" in sample, "Missing 'feats' in sample"
            assert "coords" in sample, "Missing 'coords' in sample"

            feats = sample["feats"]
            coords = sample["coords"]

            # Verify tensor properties
            assert isinstance(feats, torch.Tensor), f"feats should be tensor, got {type(feats)}"
            assert isinstance(coords, torch.Tensor), f"coords should be tensor, got {type(coords)}"

            # Verify shapes
            assert feats.dim() == 2, f"feats should be 2D [N, C], got {feats.dim()}D"
            assert coords.dim() == 2, f"coords should be 2D [N, 4], got {coords.dim()}D"
            assert coords.shape[1] == 4, f"coords should have 4 columns (T,H,W,Z), got {coords.shape[1]}"

            # Verify feats and coords have matching first dimension
            assert feats.shape[0] == coords.shape[0], (
                f"feats and coords should have same N, got {feats.shape[0]} vs {coords.shape[0]}"
            )

            # Verify non-empty
            assert feats.numel() > 0, "feats should not be empty"
            assert coords.numel() > 0, "coords should not be empty"

            # Verify feature normalization (should be approximately in [-1, 1])
            # Allow small floating-point tolerance due to interpolation
            assert feats.min() >= -1.01, f"feats min {feats.min()} should be >= -1"
            assert feats.max() <= 1.01, f"feats max {feats.max()} should be <= 1"

            # Verify coordinate format
            # For images: T=0, H in range, W in range, Z=0
            assert coords[:, 0].max() <= 3, f"T coord max {coords[:, 0].max()} unexpected"
            assert coords[:, 3].max() == 0, f"Z coord should be 0, got max {coords[:, 3].max()}"

            num_samples += 1

        assert num_samples == max_samples, f"Expected {max_samples} samples, got {num_samples}"
        print(f"Successfully processed {num_samples} samples")
        print(f"Sample feats shape: {feats.shape}, coords shape: {coords.shape}")

    def test_sparse_image_dataset_with_random_resolution(self):
        """Test full pipeline with random resolution enabled."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            SparseDatasetConfig,
            get_sparse_image_dataset,
        )

        config = SparseDatasetConfig(
            patch_size=(1, 16, 16),
            min_resolution=(128, 128),
            max_resolution=(384, 384),
            size_factor=16,
            random_resolution=True,
        )

        dataset = get_sparse_image_dataset(
            dataset_name="pretrain_20250520_without_synthetic",
            object_store="s3",
            is_train=True,
            config=config,
        )

        # Build the dataset pipeline (skip if no data)
        built_dataset = _check_dataset_has_data(dataset)

        # Just verify we can get samples (using _safe_iterate for worker allocation handling)
        num_samples = 0
        for sample in _safe_iterate(built_dataset, 3):
            assert "feats" in sample
            assert "coords" in sample
            assert sample["feats"].shape[0] > 0
            num_samples += 1

        assert num_samples == 3


@skip_without_credentials
@skip_without_dataset_dependencies
@skip_without_s3_integration_opt_in
@pytest.mark.L1
class TestSparseImageTextDatasetIntegration:
    """Integration tests for sparse image-text dataset pipeline."""

    def test_sparse_image_text_dataset(self):
        """Test image-text pipeline with real data."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            SparseDatasetConfig,
            get_sparse_image_text_dataset,
        )

        config = SparseDatasetConfig(
            patch_size=(1, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(256, 256),
            size_factor=16,
            random_resolution=False,
            # Different image shards expose either qwen or ai caption fields.
            text_field=["captions_qwen2p5_7b_v4", "captions_ai_v3p1"],
            text_field_rate=[1.0, 1.0],
            text_context_length=64,
            tokenizer_name="siglip2",
            # Use specific variant for deterministic testing
            caption_variant="qwen2p5_7b_short",
        )

        dataset = get_sparse_image_text_dataset(
            dataset_name="pretrain_20250520_without_synthetic",
            object_store="s3",
            is_train=True,
            config=config,
        )

        # Build the dataset pipeline (skip if no data)
        built_dataset = _check_dataset_has_data(dataset)

        num_samples = 0
        max_samples = 3

        for sample in _safe_iterate(built_dataset, max_samples):
            # Verify image outputs
            assert "feats" in sample, "Missing 'feats' in sample"
            assert "coords" in sample, "Missing 'coords' in sample"

            # Verify text outputs
            assert "text_inputs" in sample, "Missing 'text_inputs' in sample"
            assert "text_targets" in sample, "Missing 'text_targets' in sample"

            # Verify shapes
            feats = sample["feats"]
            coords = sample["coords"]
            text_inputs = sample["text_inputs"]
            text_targets = sample["text_targets"]

            assert feats.dim() == 2
            assert coords.dim() == 2
            assert coords.shape[1] == 4

            # Text should have context_length tokens
            assert text_inputs.shape[0] == config.text_context_length, (
                f"text_inputs should have {config.text_context_length} tokens, got {text_inputs.shape[0]}"
            )
            assert text_targets.shape[0] == config.text_context_length

            num_samples += 1

        assert num_samples == max_samples
        print(f"Successfully processed {num_samples} image-text samples")


@skip_without_credentials
@skip_without_dataset_dependencies
@skip_without_s3_integration_opt_in
@pytest.mark.L1
class TestDataloaderIntegration:
    """Integration tests for full dataloader pipeline."""

    def test_sparse_image_dataloader(self):
        """Test dataloader with batching (IterableDataset, no sampler)."""
        from cosmos_framework.configs.core import instantiate
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            SparseDatasetConfig,
            get_sparse_image_dataloader,
        )

        config = SparseDatasetConfig(
            patch_size=(1, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(128, 128),
            size_factor=16,
            random_resolution=False,
        )

        # Get LazyCall config
        # Note: num_workers=0 is handled internally by get_sparse_image_dataloader
        # which sets persistent_workers=False and prefetch_factor=None automatically
        dataloader_config = get_sparse_image_dataloader(
            dataset_name="pretrain_20250520_without_synthetic",
            object_store="s3",
            batch_size=4,
            num_workers=0,  # Use 0 workers for simpler testing
            config=config,
        )

        # Instantiate the dataloader (may fail if no data found)
        try:
            dataloader = instantiate(dataloader_config)
        except AssertionError as e:
            if "Did not find any data" in str(e):
                pytest.skip(f"Dataset has no data: {e}")
            raise

        # Get batches while allowing only the known worker-topology limitation to skip.
        batch_count = 0
        for batch in _safe_iterate(dataloader, max_samples=2):
            assert "feats" in batch
            assert "coords" in batch

            # With batching, shapes depend on collate function
            # Just verify we got data
            assert batch["feats"] is not None

            batch_count += 1

        assert batch_count == 2
        print("Successfully loaded batches from dataloader")


@skip_without_credentials
@skip_without_dataset_dependencies
@skip_without_s3_integration_opt_in
@pytest.mark.L1
class TestVideoS1ImageDatasetIntegration:
    """Integration tests for Video S1 config (images padded to 4 frames).

    Video S1 training uses images but with temporal_padding_to=4 to prepare
    the model for video training. This tests that the temporal_padding_to
    parameter is correctly propagated through the pipeline.
    """

    def test_sparse_image_dataset_with_temporal_padding(self):
        """Test image dataset with temporal_padding_to=4 (Video S1 config).

        In Video S1 training:
        - patch_size=(4, 16, 16) for temporal patches
        - temporal_padding_to=4 pads single images to 4 frames
        - Output coords should have T values in range [0, 3]
        """
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            SparseDatasetConfig,
            get_sparse_image_dataset,
        )

        # Video S1 config: images padded to 4 frames
        config = SparseDatasetConfig(
            patch_size=(4, 16, 16),  # Temporal patch size 4
            min_resolution=(64, 64),
            max_resolution=(256, 256),
            size_factor=16,
            temporal_padding_to=4,  # Pad images to 4 frames
            random_resolution=False,
        )

        dataset = get_sparse_image_dataset(
            dataset_name="pretrain_20250520_without_synthetic",
            object_store="s3",
            is_train=True,
            config=config,
        )

        # Build the dataset pipeline (skip if no data)
        built_dataset = _check_dataset_has_data(dataset)

        num_samples = 0
        max_samples = 3

        for sample in _safe_iterate(built_dataset, max_samples):
            feats = sample["feats"]
            coords = sample["coords"]

            # Verify basic structure
            assert feats.dim() == 2, f"feats should be 2D, got {feats.dim()}D"
            assert coords.dim() == 2, f"coords should be 2D, got {coords.dim()}D"
            assert coords.shape[1] == 4, f"coords should have 4 columns (T,H,W,Z)"

            # Verify temporal padding: T coord should be 0 for single frame
            # After temporal pooling with patch_size[0]=4 and temporal_padding_to=4,
            # we should have exactly 1 temporal position (T=0)
            t_coords = coords[:, 0]
            assert t_coords.max() == 0, (
                f"With temporal_padding_to=4 and patch_size[0]=4, T coord should be 0, got max {t_coords.max()}"
            )

            # Verify spatial dimensions are reasonable
            h_coords = coords[:, 1]
            w_coords = coords[:, 2]
            assert h_coords.min() >= 0, f"H coord min {h_coords.min()} should be >= 0"
            assert w_coords.min() >= 0, f"W coord min {w_coords.min()} should be >= 0"

            num_samples += 1

        assert num_samples == max_samples
        print(f"Successfully processed {num_samples} Video S1 image samples")
        print(f"Sample coords T range: {coords[:, 0].min()} - {coords[:, 0].max()}")

    def test_sparse_image_text_dataset_with_temporal_padding(self):
        """Test image-text dataset with temporal_padding_to=4 (Video S1 config)."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            SparseDatasetConfig,
            get_sparse_image_text_dataset,
        )

        # Video S1 config with text
        config = SparseDatasetConfig(
            patch_size=(4, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(256, 256),
            size_factor=16,
            temporal_padding_to=4,
            random_resolution=False,
            text_field=["captions_qwen2p5_7b_v4", "captions_ai_v3p1"],
            text_field_rate=[1.0, 1.0],
            text_context_length=64,
            tokenizer_name="siglip2",
            caption_variant="qwen2p5_7b_short",
        )

        dataset = get_sparse_image_text_dataset(
            dataset_name="pretrain_20250520_without_synthetic",
            object_store="s3",
            is_train=True,
            config=config,
        )

        # Build the dataset pipeline (skip if no data)
        built_dataset = _check_dataset_has_data(dataset)

        num_samples = 0
        max_samples = 3

        for sample in _safe_iterate(built_dataset, max_samples):
            # Verify image outputs
            feats = sample["feats"]  # [N,C]
            coords = sample["coords"]  # [N,D]
            assert feats.shape[0] == coords.shape[0]

            # Verify temporal padding applied
            t_coords = coords[:, 0]
            assert t_coords.max() == 0, f"With temporal_padding_to=4, T coord should be 0, got max {t_coords.max()}"

            # Verify text outputs
            assert "text_inputs" in sample
            assert "text_targets" in sample
            assert sample["text_inputs"].shape[0] == config.text_context_length

            num_samples += 1

        assert num_samples == max_samples
        print(f"Successfully processed {num_samples} Video S1 image-text samples")


@skip_without_credentials
@skip_without_dataset_dependencies
@skip_without_video_decoder
@skip_without_s3_integration_opt_in
@pytest.mark.L1
class TestVideoDatasetIntegration:
    """Integration tests for video dataset (if available)."""

    def test_sparse_video_dataset(self):
        """Test video pipeline with real data."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            SparseDatasetConfig,
            get_sparse_video_dataset,
        )

        config = SparseDatasetConfig(
            patch_size=(4, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(128, 128),
            size_factor=16,
            temporal_padding_to=4,
            random_resolution=False,
            num_frames=8,
        )

        dataset = get_sparse_video_dataset(
            dataset_name="video_rec_20260201",
            object_store="s3",
            is_train=True,
            config=config,
        )

        # Build the dataset pipeline (skip if no data)
        built_dataset = _check_dataset_has_data(dataset)

        num_samples = 0
        for sample in _safe_iterate(built_dataset, max_samples=1):
            assert "feats" in sample
            assert "coords" in sample

            # Video should have temporal dimension
            coords = sample["coords"]
            # T coord (column 0) should have values > 0 for video
            assert coords[:, 0].max() > 0
            print(f"Video coords T range: {coords[:, 0].min()} - {coords[:, 0].max()}")
            num_samples += 1

        assert num_samples == 1, "Expected the video dataset to produce one sample"

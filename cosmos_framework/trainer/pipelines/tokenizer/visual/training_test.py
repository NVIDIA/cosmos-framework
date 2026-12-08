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

"""Tests for training infrastructure.

Verifies that:
1. Optimizer parameter groups work correctly
2. Scheduler computes correct LR values
3. TokenizerModel can instantiate and run training_step
4. Model can save and load state dicts
"""

from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.L1]


class TestDatasetProviderConfigHelpers:
    """Regression tests for tokenizer dataloader config helpers."""

    def test_sparse_image_dataloader_accepts_explicit_max_seq_len(self) -> None:
        """Image-rec dataloader helper should propagate the collate token cap."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import get_sparse_image_dataloader

        dataloader_cfg = get_sparse_image_dataloader(max_seq_len=36864)

        assert dataloader_cfg.collate_fn.max_seq_len == 36864

    def test_sparse_image_dataset_accepts_explicit_dataset_info(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Explicit DatasetInfo should bypass registry resolution for image datasets."""
        from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
        from cosmos_framework.data.webdataset.schema import DatasetInfo
        from cosmos_framework.data.tokenizer.visual import dataset_provider

        dataset_info = [
            DatasetInfo(
                object_store_config=ObjectStoreConfig(),
                wdinfo=["wdinfo/test_image.json"],
                source="test_image_source",
            )
        ]

        monkeypatch.setattr(
            dataset_provider,
            "get_tokenizer_image_wdinfos",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Tokenizer registry should not be used")),
        )
        monkeypatch.setattr(
            dataset_provider,
            "_create_sparse_dataset",
            lambda dataset_info, **kwargs: SimpleNamespace(config=SimpleNamespace(dataset_info=dataset_info)),
        )

        dataset = dataset_provider.get_sparse_image_dataset(
            dataset_name="unused",
            object_store="s3",
            dataset_info=dataset_info,
        )

        assert dataset.config.dataset_info == dataset_info

    def test_sparse_image_dataset_unknown_name_raises_direct_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Unknown tokenizer image datasets should not mention removed legacy registries."""
        from cosmos_framework.data.tokenizer.visual import dataset_provider

        monkeypatch.setattr(dataset_provider, "get_tokenizer_image_wdinfos", lambda *args, **kwargs: None)

        with pytest.raises(ValueError, match="Unknown tokenizer image dataset 'missing_image'"):
            dataset_provider.get_sparse_image_dataset(
                dataset_name="missing_image",
                object_store="s3",
                dataset_resolution_type="all",
            )

    def test_construct_video_decoder_uses_shared_imaginaire_backend(self) -> None:
        """Tokenizer video datasets should build decoders from imaginaire."""
        from cosmos_framework.data.tokenizer.visual import dataset_provider

        decoder = dataset_provider._construct_video_decoder(video_sequence_length=8)

        assert callable(decoder)

    def test_joint_dataloader_uses_cosmos3_backend(self) -> None:
        """Tokenizer joint dataloaders should resolve to the shared cosmos3 backend."""
        from cosmos_framework.datasets.generator.reasoner.joint_dataloader import (  # noqa: I001
            IterativeJointDataLoader,
        )
        from cosmos_framework.data.tokenizer.visual import dataset_provider

        assert dataset_provider._get_iterative_joint_dataloader_class() is IterativeJointDataLoader

    def test_sparse_video_dataset_accepts_explicit_dataset_info(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Explicit DatasetInfo should bypass registry resolution for video datasets."""
        from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
        from cosmos_framework.data.webdataset.schema import DatasetInfo
        from cosmos_framework.data.tokenizer.visual import dataset_provider

        dataset_info = [
            DatasetInfo(
                object_store_config=ObjectStoreConfig(),
                wdinfo=["wdinfo/test_video.json"],
                source="test_video_source",
            )
        ]

        monkeypatch.setattr(
            dataset_provider,
            "get_tokenizer_video_wdinfos",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Tokenizer registry should not be used")),
        )
        monkeypatch.setattr(
            dataset_provider,
            "_create_sparse_dataset",
            lambda dataset_info, **kwargs: SimpleNamespace(config=SimpleNamespace(dataset_info=dataset_info)),
        )

        dataset = dataset_provider.get_sparse_video_dataset(
            dataset_name="unused",
            object_store="s3",
            dataset_info=dataset_info,
        )

        assert dataset.config.dataset_info == dataset_info

    def test_sparse_video_dataset_unknown_name_raises_direct_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Unknown tokenizer video datasets should not mention removed legacy registries."""
        from cosmos_framework.data.tokenizer.visual import dataset_provider

        monkeypatch.setattr(dataset_provider, "get_tokenizer_video_wdinfos", lambda *args, **kwargs: None)

        with pytest.raises(ValueError, match="Unknown tokenizer video dataset 'missing_video'"):
            dataset_provider.get_sparse_video_dataset(
                dataset_name="missing_video",
                object_store="s3",
                dataset_resolution_type="all",
            )

    def test_sparse_image_caption_dataset_accepts_explicit_dataset_info(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Explicit DatasetInfo should bypass registry resolution for caption datasets."""
        from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
        from cosmos_framework.data.webdataset.schema import DatasetInfo
        from cosmos_framework.data.tokenizer.visual import dataset_provider

        dataset_info = [
            DatasetInfo(
                object_store_config=ObjectStoreConfig(),
                wdinfo=["wdinfo/test_caption.json"],
                source="test_caption_source",
            )
        ]

        monkeypatch.setattr(
            dataset_provider,
            "get_tokenizer_image_wdinfos",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Tokenizer registry should not be used")),
        )
        monkeypatch.setattr(
            dataset_provider,
            "_create_sparse_dataset",
            lambda dataset_info, **kwargs: SimpleNamespace(config=SimpleNamespace(dataset_info=dataset_info)),
        )

        dataset = dataset_provider.get_sparse_image_caption_dataset(
            dataset_name="unused",
            object_store="s3",
            dataset_info=dataset_info,
        )

        assert dataset.config.dataset_info == dataset_info

    def test_sparse_image_datacollection_dataloader_is_lazy(self) -> None:
        """Collection-backed helper should defer DB resolution to build time."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            get_sparse_image_datacollection_dataloader,
        )

        dataloader_cfg = get_sparse_image_datacollection_dataloader(
            datacollection_name="tok_image_collection",
            object_store="s3",
            split="val",
            is_production_database=True,
        )

        assert dataloader_cfg.dataset.datacollection_name == "tok_image_collection"
        assert dataloader_cfg.dataset.split == "val"
        assert dataloader_cfg.dataset.is_production_database is True

    def test_sparse_image_datacollection_dataloader_propagates_is_train(self) -> None:
        """Collection helpers should decouple DB split selection from train/val augmentations."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            get_sparse_image_datacollection_dataloader,
        )

        dataloader_cfg = get_sparse_image_datacollection_dataloader(
            datacollection_name="tok_image_collection",
            object_store="s3",
            split="val",
            is_train=False,
        )

        assert dataloader_cfg.dataset.split == "val"
        assert dataloader_cfg.dataset.is_train is False

    def test_sparse_image_caption_datacollection_dataloader_is_lazy(self) -> None:
        """Caption collection helper should defer DB resolution to build time."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            get_sparse_image_caption_datacollection_dataloader,
        )

        dataloader_cfg = get_sparse_image_caption_datacollection_dataloader(
            datacollection_name="tok_caption_collection",
            object_store="s3",
            split="train",
            is_production_database=True,
        )

        assert dataloader_cfg.dataset.datacollection_name == "tok_caption_collection"
        assert dataloader_cfg.dataset.split == "train"
        assert dataloader_cfg.dataset.is_production_database is True
        assert dataloader_cfg.dataset.config.tokenizer_name == "qwen3"
        assert dataloader_cfg.collate_fn.pad_token_id == 151643
        assert dataloader_cfg.collate_fn.vision_token_id == 151655
        assert dataloader_cfg.collate_fn.output_segment_ids is True
        assert dataloader_cfg.collate_fn.pad_to_max_seq_len is False
        assert dataloader_cfg.generator.base_seed is None

    @pytest.mark.parametrize(
        ("tokenizer_name", "expected_vision_token_id"),
        [("qwen3", 151655), ("nemotron_2b", 22)],
    )
    def test_sparse_image_caption_datacollection_dataloader_resolves_vision_token_id(
        self,
        tokenizer_name: str,
        expected_vision_token_id: int,
    ) -> None:
        """Caption collection collation should enforce the configured tokenizer's visual contract."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            SparseDatasetConfig,
            get_sparse_image_caption_datacollection_dataloader,
        )

        dataloader_cfg = get_sparse_image_caption_datacollection_dataloader(
            datacollection_name="tok_caption_collection",
            config=SparseDatasetConfig(tokenizer_name=tokenizer_name),
            worker_generator_base_seed=45_000,
        )

        assert dataloader_cfg.collate_fn.vision_token_id == expected_vision_token_id
        assert dataloader_cfg.generator.base_seed == 45_000

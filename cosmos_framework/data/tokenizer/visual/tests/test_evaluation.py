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

"""Tests for evaluation module.

Verifies that:
1. Metric computation functions work correctly
2. FIDComputer accumulates features properly
"""

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


class TestImageNetProcessFunctions:
    """Tests for ImageNet preprocessing functions."""

    def test_get_image_from_sample_jpeg(self):
        """Test image extraction with jpeg key."""

        from PIL import Image

        from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import _get_image_from_sample

        # Create a sample with jpeg key
        img = Image.new("RGB", (64, 64), color="red")
        sample = {"jpeg": img, "json": {"simple_label": 0}}

        result = _get_image_from_sample(sample)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"

    def test_get_image_from_sample_png(self):
        """Test image extraction with png key."""
        from PIL import Image

        from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import _get_image_from_sample

        img = Image.new("RGB", (64, 64), color="blue")
        sample = {"png": img, "json": {"simple_label": 1}}

        result = _get_image_from_sample(sample)
        assert isinstance(result, Image.Image)

    def test_get_image_from_sample_bytes(self):
        """Test image extraction from bytes."""
        import io

        from PIL import Image

        from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import _get_image_from_sample

        # Create image bytes
        img = Image.new("RGB", (64, 64), color="green")
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG")
        img_bytes = buffer.getvalue()

        sample = {"jpeg": img_bytes}
        result = _get_image_from_sample(sample)
        assert isinstance(result, Image.Image)

    def test_get_image_from_sample_missing_key(self):
        """Test that missing image key raises KeyError."""
        from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import _get_image_from_sample

        sample = {"json": {"label": 0}}  # No image key

        with pytest.raises(KeyError):
            _get_image_from_sample(sample)

    def test_imagenet_zeroshot_process_fn_output_format(self):
        """Test that zeroshot process function returns correct keys."""

        from PIL import Image

        from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
            imagenet_zeroshot_process_fn,
        )

        process_fn = imagenet_zeroshot_process_fn(
            patch_size=(1, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(256, 256),
            label_json_key="simple_label",
        )

        # Create sample with text class name for zero-shot classification
        img = Image.new("RGB", (128, 128), color="red")
        sample = {
            "jpeg": img,
            "json": {"simple_label": "tench"},
        }

        result = process_fn(sample)

        assert "feats" in result
        assert "coords" in result
        assert "label" in result
        assert isinstance(result["feats"], torch.Tensor)
        assert isinstance(result["coords"], torch.Tensor)
        # Zero-shot returns text class name, not integer tensor
        assert isinstance(result["label"], str)
        assert result["label"] == "tench"

    def test_imagenet_zeroshot_process_fn_json_bytes(self):
        """Test zeroshot process function with JSON as bytes."""
        import json

        from PIL import Image

        from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
            imagenet_zeroshot_process_fn,
        )

        process_fn = imagenet_zeroshot_process_fn(
            patch_size=(1, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(256, 256),
            label_json_key="simple_label",
        )

        img = Image.new("RGB", (128, 128), color="blue")
        json_bytes = json.dumps({"simple_label": "goldfish"}).encode("utf-8")
        sample = {
            "jpeg": img,
            "json": json_bytes,
        }

        result = process_fn(sample)
        # Zero-shot returns text class name, not integer
        assert result["label"] == "goldfish"
        assert isinstance(result["label"], str)

    def test_imagenet_reconstruction_process_fn_output_format(self):
        """Test that reconstruction process function returns correct keys."""
        from PIL import Image

        from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
            imagenet_dense_reconstruction_process_fn,
            imagenet_reconstruction_process_fn,
        )

        process_fn = imagenet_reconstruction_process_fn(
            patch_size=(1, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(256, 256),
        )

        img = Image.new("RGB", (128, 128), color="green")
        sample = {"jpeg": img}

        result = process_fn(sample)

        assert "feats" in result
        assert "coords" in result
        assert "label" not in result  # No label for reconstruction
        assert isinstance(result["feats"], torch.Tensor)
        assert isinstance(result["coords"], torch.Tensor)

        dense_process_fn = imagenet_dense_reconstruction_process_fn(
            patch_size=(1, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(256, 256),
        )
        dense_result = dense_process_fn(sample)

        assert "media" in dense_result
        assert tuple(dense_result["media"].shape) == (3, 1, 128, 128)
        assert dense_result["media"].dtype == torch.float32

    def test_imagenet_process_fn_temporal_padding(self):
        """Test that temporal padding is applied correctly."""
        from PIL import Image

        from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
            imagenet_reconstruction_process_fn,
        )

        temporal_padding = 4
        process_fn = imagenet_reconstruction_process_fn(
            patch_size=(4, 16, 16),  # Temporal patch size 4
            min_resolution=(64, 64),
            max_resolution=(256, 256),
            temporal_padding_to=temporal_padding,
        )

        img = Image.new("RGB", (128, 128), color="red")
        sample = {"jpeg": img}

        result = process_fn(sample)

        # Coords should have temporal dimension
        # coords shape: (num_patches, 4) where 4 is (batch_idx, t, h, w)
        assert result["coords"].shape[1] == 4


class TestWebDatasetGlobFunctions:
    """Tests for S3 glob and presigned URL functions."""

    def test_glob_s3_uri_invalid_scheme(self):
        """Test that non-S3 URI raises ValueError."""
        from cosmos_framework.data.tokenizer.visual.webdataset import glob_s3_uri

        with pytest.raises(ValueError, match="URI not s3-compliant"):
            glob_s3_uri("https://example.com/path/*.tar")

    def test_parse_data_dir_local_path(self):
        """Test parse_data_dir with local path."""
        from cosmos_framework.data.tokenizer.visual.webdataset import parse_data_dir

        # Local paths should be returned as-is
        result = parse_data_dir("/local/path/to/file.tar")
        assert result == ["/local/path/to/file.tar"]

    def test_parse_data_dir_brace_expansion(self):
        """Test parse_data_dir with brace expansion."""
        from cosmos_framework.data.tokenizer.visual.webdataset import parse_data_dir

        result = parse_data_dir("/path/to/{00..02}.tar")
        assert len(result) == 3
        assert "/path/to/00.tar" in result
        assert "/path/to/01.tar" in result
        assert "/path/to/02.tar" in result

    def test_parse_data_dir_list_input(self):
        """Test parse_data_dir with list of paths."""
        from cosmos_framework.data.tokenizer.visual.webdataset import parse_data_dir

        paths = ["/path/a.tar", "/path/b.tar"]
        result = parse_data_dir(paths)
        assert len(result) == 2
        assert "/path/a.tar" in result
        assert "/path/b.tar" in result

    def test_parse_data_dir_applies_shard_limit_after_expansion(self):
        """Shard limiting should keep a deterministic prefix of the expanded shard list."""
        from cosmos_framework.data.tokenizer.visual.webdataset import parse_data_dir

        result = parse_data_dir("/path/to/{00..04}.tar", shard_limit=3)

        assert result == [
            "/path/to/00.tar",
            "/path/to/01.tar",
            "/path/to/02.tar",
        ]


class TestEvalDatasetConfig:
    """Tests for evaluation dataset configuration."""

    def test_eval_datasets_has_imagenet(self):
        """Test that EVAL_DATASETS contains imagenet1k_val."""
        from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import EVAL_DATASETS

        assert "imagenet1k_val" in EVAL_DATASETS
        assert "gcp" in EVAL_DATASETS["imagenet1k_val"]

    def test_get_eval_credentials(self):
        """Test get_eval_credentials returns valid path."""
        from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import get_eval_credentials

        creds = get_eval_credentials("gcp")
        assert creds == "credentials/gcp_training.secret"

    def test_get_eval_dataset_path(self):
        """Test get_eval_dataset_path returns correct path."""
        from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import get_eval_dataset_path

        path = get_eval_dataset_path("imagenet1k_val", "gcp")
        assert "imagenet1k" in path
        assert "*.tar" in path

    def test_get_eval_dataset_path_invalid_dataset(self):
        """Test get_eval_dataset_path raises for invalid dataset."""
        from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import get_eval_dataset_path

        with pytest.raises(ValueError, match="Unknown eval dataset"):
            get_eval_dataset_path("nonexistent_dataset", "gcp")


class TestGetImagenetValDataloader:
    """Tests for get_imagenet_val_dataloader helper."""

    def test_get_imagenet_val_dataloader_returns_dict_config(self):
        """Test that helper returns a dict-like config."""
        from collections.abc import Mapping

        from cosmos_framework.data.tokenizer.visual.dataset_provider import get_imagenet_val_dataloader

        result = get_imagenet_val_dataloader(
            object_store="gcp",
            batch_size=32,
            include_labels=True,
            local_cache=False,
        )

        # Should return dict-like config with expected keys (could be LazyDict or dict)
        assert isinstance(result, Mapping)
        assert "batch_size" in result
        assert "data_sources" in result

    def test_get_imagenet_val_dataloader_zeroshot_config(self):
        """Test zeroshot dataloader has correct config."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            SparseDatasetConfig,
            get_imagenet_val_dataloader,
        )

        config = SparseDatasetConfig(
            patch_size=(4, 16, 16),
            temporal_padding_to=4,
        )

        result = get_imagenet_val_dataloader(
            object_store="gcp",
            batch_size=256,
            config=config,
            include_labels=True,
            local_cache=False,
        )

        # Check batch size is set
        assert result.batch_size == 256
        assert result.data_sources[0].process_fn.label_json_key == "id"

    def test_get_imagenet_val_dataloader_reconstruction_config(self):
        """Test reconstruction dataloader has correct config."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import get_imagenet_val_dataloader

        result = get_imagenet_val_dataloader(
            object_store="gcp",
            batch_size=128,
            include_labels=False,
            local_cache=False,
            shard_limit=7,
        )

        assert result.batch_size == 128
        assert result.data_sources[0]["shard_limit"] == 7

    def test_get_imagenet_val_dataloader_disables_prefetch_when_num_workers_zero(self):
        """Single-process eval should not pass an invalid prefetch factor to PyTorch."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import get_imagenet_val_dataloader

        result = get_imagenet_val_dataloader(
            object_store="gcp",
            batch_size=32,
            num_workers=0,
            prefetch_factor=2,
            include_labels=False,
            local_cache=False,
        )

        assert result.num_workers == 0
        assert result.prefetch_factor is None

    def test_get_imagenet_val_dataloader_local_cache_no_credentials(self, monkeypatch, tmp_path):
        """Test that local_cache mode (default) has no credentials."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import get_imagenet_val_dataloader  # noqa: I001
        from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources

        helper_calls = {"count": 0}

        def fake_get_local_eval_dataset_glob(
            dataset_name: str,
            local_dir: str,
            glob_pattern: str,
            object_store: str = "gcp",
            num_workers: int = 8,
            lock_timeout_seconds: float = 1800.0,
        ) -> str:
            helper_calls["count"] += 1
            assert dataset_name == "imagenet1k_val"
            assert local_dir.endswith("imagenet_val_cache")
            assert glob_pattern == "**/*.tar"
            return str(tmp_path / "imagenet_val_cache" / "**/*.tar")

        monkeypatch.setattr(tokenizer_data_sources, "get_local_eval_dataset_glob", fake_get_local_eval_dataset_glob)

        result = get_imagenet_val_dataloader(
            object_store="gcp",
            batch_size=32,
            local_cache=True,  # Default mode
        )

        # Local cache mode doesn't need credentials
        assert result["credentials"] is None
        assert result["data_sources"][0]["data_dir"]["_target_"].__name__ == "get_local_eval_dataset_glob"
        assert helper_calls["count"] == 0

    def test_get_imagenet_val_dataloader_can_disable_rank_sharding(self):
        """iFID query evaluation should be able to run an unsharded validation loader."""
        pytest.importorskip("ftfy")
        pytest.importorskip("iopath")
        from cosmos_framework.data.tokenizer.visual.dataset_provider import get_imagenet_val_dataloader

        result = get_imagenet_val_dataloader(
            object_store="gcp",
            batch_size=16,
            include_labels=False,
            local_cache=False,
            split_by_node=False,
        )

        assert result.split_by_node is False

    def test_get_imagenet_val_dataloader_propagates_shard_limit_for_zeroshot(self):
        """The validation helper should thread shard limits into the WebDataset source config."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import get_imagenet_val_dataloader

        result = get_imagenet_val_dataloader(
            object_store="gcp",
            batch_size=32,
            include_labels=True,
            local_cache=False,
            shard_limit=5,
        )

        assert result.data_sources[0]["shard_limit"] == 5


class TestGetImagenetReconstructionDataloader:
    """Tests for the generic ImageNet reconstruction dataloader helper."""

    def test_get_imagenet_reconstruction_dataloader_returns_dict_config(self):
        """The generic reconstruction helper should return a LazyCall-compatible mapping."""
        from collections.abc import Mapping

        pytest.importorskip("ftfy")
        pytest.importorskip("iopath")
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            get_imagenet_reconstruction_dataloader,
        )

        result = get_imagenet_reconstruction_dataloader(
            data_path="/tmp/imagenet_train/**/*.tar",
            batch_size=8,
            num_workers=0,
            split_by_node=False,
            include_keys=True,
        )

        assert isinstance(result, Mapping)
        assert result["split_by_node"] is False
        assert result["data_sources"][0]["data_dir"] == "/tmp/imagenet_train/**/*.tar"

    def test_get_imagenet_dense_reconstruction_dataloader_returns_dict_config(self):
        """The dense reconstruction helper should return a LazyCall-compatible mapping."""
        from collections.abc import Mapping

        pytest.importorskip("ftfy")
        pytest.importorskip("iopath")
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            get_imagenet_dense_reconstruction_dataloader,
        )

        result = get_imagenet_dense_reconstruction_dataloader(
            data_path="/tmp/imagenet_train/**/*.tar",
            batch_size=8,
            num_workers=0,
            split_by_node=False,
            include_keys=True,
        )

        assert isinstance(result, Mapping)
        assert result["split_by_node"] is False
        assert result["data_sources"][0]["data_dir"] == "/tmp/imagenet_train/**/*.tar"


class TestGetImagenetTrainReconstructionDataloader:
    """Tests for the cached ImageNet-train reconstruction helper."""

    def test_get_imagenet_train_reconstruction_dataloader_returns_dict_config(self, monkeypatch):
        """The train reconstruction helper should return a LazyCall-compatible mapping."""
        from collections.abc import Mapping

        pytest.importorskip("ftfy")
        pytest.importorskip("iopath")
        from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (
            get_imagenet_train_reconstruction_dataloader,
        )

        uri = "s3://example-bucket/images/train/**/*.tar"
        monkeypatch.setitem(tokenizer_data_sources.EVAL_DATASETS, "imagenet1k_train", {"gcp": uri})
        monkeypatch.setitem(
            tokenizer_data_sources._TOKENIZER_STORAGE_INFO, "cosmos", {"gcp": {"eval_credential_path": "fixture.json"}}
        )

        result = get_imagenet_train_reconstruction_dataloader(
            batch_size=8,
            num_workers=0,
            local_cache=False,
            split_by_node=False,
        )

        assert isinstance(result, Mapping)
        assert result["split_by_node"] is False
        assert result["data_sources"][0]["data_dir"] == uri

    def test_get_imagenet_train_reconstruction_dataloader_local_cache_no_credentials(
        self,
        monkeypatch,
        tmp_path,
    ):
        """Local ImageNet-train cache should resolve via the shared eval-cache helper."""
        from cosmos_framework.data.tokenizer.visual.dataset_provider import (  # noqa: I001
            get_imagenet_train_reconstruction_dataloader,
        )
        from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources

        helper_calls = {"count": 0}

        def fake_get_local_eval_dataset_glob(
            dataset_name: str,
            local_dir: str,
            glob_pattern: str,
            object_store: str = "gcp",
            num_workers: int = 8,
            lock_timeout_seconds: float = 1800.0,
        ) -> str:
            helper_calls["count"] += 1
            assert dataset_name == "imagenet1k_train"
            assert local_dir.endswith("imagenet_train_cache")
            assert glob_pattern == "**/*.tar"
            return str(tmp_path / "imagenet_train_cache" / "**/*.tar")

        monkeypatch.setattr(tokenizer_data_sources, "get_local_eval_dataset_glob", fake_get_local_eval_dataset_glob)

        result = get_imagenet_train_reconstruction_dataloader(
            batch_size=32,
            local_cache=True,
        )

        assert result["credentials"] is None
        assert result["data_sources"][0]["data_dir"]["_target_"].__name__ == "get_local_eval_dataset_glob"
        assert helper_calls["count"] == 0


class TestEvalDatasetCacheHelpers:
    """Tests for eval dataset cache/dataloader helpers."""

    def test_create_webdataset_dataloader_instantiates_lazy_data_dir(self, monkeypatch):
        """Lazy ``data_dir`` helpers should resolve only when the dataloader is built."""
        pytest.importorskip("iopath")
        from cosmos_framework.configs.core import LazyCall
        from cosmos_framework.data.tokenizer.visual import webdataset

        captured_data_dirs: list[str] = []

        class DummyDataset(torch.utils.data.IterableDataset):
            def __iter__(self):
                yield {"value": 1}

        def build_data_dir(root: str) -> str:
            return f"{root}/**/*.tar"

        def fake_create_webdataset_pipeline(
            data_dir,
            process_fn,
            config=None,
            credentials=None,
            split_by_node=True,
        ):
            del process_fn, config, credentials, split_by_node
            captured_data_dirs.append(data_dir)
            return DummyDataset()

        monkeypatch.setattr(webdataset, "create_webdataset_pipeline", fake_create_webdataset_pipeline)

        dataloader = webdataset.create_webdataset_dataloader(
            data_sources=[
                {
                    "data_dir": LazyCall(build_data_dir)(root="/tmp/eval_cache"),
                    "sampling_rate": 1.0,
                    "process_fn": lambda sample: sample,
                }
            ],
            collate_fn=lambda batch: batch,
            batch_size=1,
            num_workers=0,
        )

        assert captured_data_dirs == ["/tmp/eval_cache/**/*.tar"]
        assert list(dataloader) == [[{"value": 1}]]

    def test_create_webdataset_dataloader_pins_fork_context_for_worker_processes(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Tokenizer process functions are closure-heavy, so workers should not inherit forkserver/spawn."""
        pytest.importorskip("iopath")
        from cosmos_framework.data.tokenizer.visual import webdataset

        captured_kwargs: dict[str, object] = {}

        class DummyDataset(torch.utils.data.IterableDataset):
            def __iter__(self) -> Iterator[dict[str, int]]:
                yield {"value": 1}

        class DummyDataLoader:
            def __init__(
                self,
                dataset: object,
                collate_fn: Callable[..., object] | None = None,
                **kwargs: object,
            ) -> None:
                del dataset, collate_fn
                captured_kwargs.update(kwargs)

        def fake_create_webdataset_pipeline(
            data_dir: object,
            process_fn: object,
            config: object | None = None,
            credentials: str | None = None,
            split_by_node: bool = True,
        ) -> DummyDataset:
            del data_dir, process_fn, config, credentials, split_by_node
            return DummyDataset()

        monkeypatch.setattr(torch.utils.data, "DataLoader", DummyDataLoader)
        monkeypatch.setattr(webdataset, "create_webdataset_pipeline", fake_create_webdataset_pipeline)

        webdataset.create_webdataset_dataloader(
            data_sources=[
                {
                    "data_dir": "/tmp/eval_cache/**/*.tar",
                    "sampling_rate": 1.0,
                    "process_fn": lambda sample: sample,
                }
            ],
            collate_fn=lambda batch: batch,
            batch_size=1,
            num_workers=2,
        )

        assert captured_kwargs["multiprocessing_context"] == "fork"

    def test_ensure_local_eval_dataset_writes_manifest_and_reuses_cache(self, monkeypatch, tmp_path):
        """ensure_local_eval_dataset should require a completion manifest."""
        import json

        from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources

        local_dir = tmp_path / "imagenet_cache"
        download_calls = {"count": 0}

        def fake_get_eval_dataset_tar_count(
            dataset_name: str,
            object_store: str = "gcp",
            credentials_path: str | None = None,
        ) -> int:
            del credentials_path
            assert dataset_name == "imagenet1k_val"
            return 2

        def fake_download_eval_dataset(
            dataset_name: str,
            local_dir: str,
            object_store: str = "gcp",
            num_workers: int = 8,
            overwrite: bool = False,
            credentials_path: str | None = None,
        ) -> str:
            del credentials_path
            download_calls["count"] += 1
            local_path = tmp_path / "imagenet_cache"
            (local_path / "part0.tar").write_bytes(b"tar0")
            (local_path / "nested").mkdir(parents=True, exist_ok=True)
            (local_path / "nested" / "part1.tar").write_bytes(b"tar1")
            return local_dir

        monkeypatch.setattr(tokenizer_data_sources, "get_eval_dataset_tar_count", fake_get_eval_dataset_tar_count)
        monkeypatch.setattr(tokenizer_data_sources, "download_eval_dataset", fake_download_eval_dataset)

        # Partial cache without manifest should not be treated as complete.
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "part0.tar").write_bytes(b"partial")

        result = tokenizer_data_sources.ensure_local_eval_dataset(
            dataset_name="imagenet1k_val",
            local_dir=str(local_dir),
            object_store="gcp",
            num_workers=2,
        )

        manifest_path = local_dir / ".tokenizer_eval_cache_complete.json"
        assert result == str(local_dir)
        assert download_calls["count"] == 1
        assert manifest_path.exists()

        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        assert manifest["dataset_name"] == "imagenet1k_val"
        assert manifest["tar_count"] == 2
        assert manifest["schema_version"] == 2
        assert [entry["path"] for entry in manifest["files"]] == ["nested/part1.tar", "part0.tar"]
        assert all(len(entry["sha256"]) == 64 for entry in manifest["files"])

        tokenizer_data_sources.ensure_local_eval_dataset(
            dataset_name="imagenet1k_val",
            local_dir=str(local_dir),
            object_store="gcp",
            num_workers=2,
        )
        assert download_calls["count"] == 1

        identity = tokenizer_data_sources.get_local_eval_dataset_identity(
            str(local_dir / "**" / "*.tar"),
            shard_limit=1,
        )
        assert identity is not None
        assert identity["kind"] == "local_eval_tar_selection_v1"
        assert identity["source_file_count"] == 2
        assert identity["selected_file_count"] == 1
        assert len(str(identity["source_manifest_sha256"])) == 64
        assert len(str(identity["selected_files_sha256"])) == 64

        # A same-count cache with modified bytes must be repaired in strict mode.
        (local_dir / "part0.tar").write_bytes(b"bad0")
        tokenizer_data_sources.ensure_local_eval_dataset(
            dataset_name="imagenet1k_val",
            local_dir=str(local_dir),
            object_store="gcp",
            num_workers=2,
            strict_cache=True,
        )
        assert download_calls["count"] == 2
        assert (local_dir / "part0.tar").read_bytes() == b"tar0"

    def test_ensure_local_eval_dataset_falls_back_to_existing_cache_on_listing_failure(self, monkeypatch, tmp_path):
        """Existing local TARs should remain usable if remote listing is unavailable."""
        from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources

        local_dir = tmp_path / "imagenet_cache_existing"
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "part0.tar").write_bytes(b"tar0")

        def fake_get_eval_dataset_tar_count(
            dataset_name: str,
            object_store: str = "gcp",
            credentials_path: str | None = None,
        ) -> int:
            del dataset_name, object_store, credentials_path
            raise RuntimeError("dns failure")

        def fail_download_eval_dataset(*args, **kwargs) -> str:
            raise AssertionError("download should not be called when local TARs already exist")

        monkeypatch.setattr(tokenizer_data_sources, "get_eval_dataset_tar_count", fake_get_eval_dataset_tar_count)
        monkeypatch.setattr(tokenizer_data_sources, "download_eval_dataset", fail_download_eval_dataset)

        result = tokenizer_data_sources.ensure_local_eval_dataset(
            dataset_name="imagenet1k_val",
            local_dir=str(local_dir),
            object_store="gcp",
            num_workers=2,
        )

        assert result == str(local_dir)

    def test_strict_eval_cache_rejects_existing_tars_on_listing_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Reportable cache setup must not accept an unverified partial cache."""
        from cosmos_framework.data.tokenizer.visual import tokenizer_data_sources

        local_dir = tmp_path / "imagenet_cache_partial"
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "part0.tar").write_bytes(b"tar0")

        def fake_get_eval_dataset_tar_count(
            dataset_name: str,
            object_store: str = "gcp",
            credentials_path: str | None = None,
        ) -> int:
            del dataset_name, object_store, credentials_path
            raise RuntimeError("dns failure")

        monkeypatch.setattr(tokenizer_data_sources, "get_eval_dataset_tar_count", fake_get_eval_dataset_tar_count)

        with pytest.raises(RuntimeError, match="Strict eval cache validation"):
            tokenizer_data_sources.ensure_local_eval_dataset(
                dataset_name="imagenet1k_val",
                local_dir=str(local_dir),
                object_store="gcp",
                num_workers=2,
                strict_cache=True,
            )


class TestStorageConfig:
    """Tests for storage configuration."""

    def test_storage_info_has_eval_bucket(self):
        """Test that storage info includes eval bucket."""
        from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import (
            _TOKENIZER_STORAGE_INFO,
        )

        gcp_config = _TOKENIZER_STORAGE_INFO["cosmos"]["gcp"]
        assert "eval_credential_path" in gcp_config
        assert "nonsensitive_eval_bucket" in gcp_config

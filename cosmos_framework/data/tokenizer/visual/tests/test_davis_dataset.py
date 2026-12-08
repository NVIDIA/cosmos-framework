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

"""Tests for DAVIS reconstruction dataset helpers."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
import torch
from PIL import Image

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _encode_test_image(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    """Encode one RGB image to PNG bytes."""
    image = Image.new("RGB", (width, height), color=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class TestDAVISDatasetHelpers:
    """Unit tests for DAVIS dataset preprocessing helpers."""

    def test_load_davis_image_tensor_keeps_uint8_pixels(self) -> None:
        """DAVIS image decode should preserve image-like uint8 values for process_image."""
        from cosmos_framework.data.tokenizer.visual.davis import _load_davis_image_tensor

        image_bytes = _encode_test_image(width=900, height=500, color=(12, 34, 56))

        image_tensor = _load_davis_image_tensor(image_bytes, (720, 1280))  # [H,W,C]

        assert image_tensor.shape == (720, 1280, 3)
        assert image_tensor.dtype == torch.uint8
        assert image_tensor[0, 0].tolist() == [12, 34, 56]

    def test_load_davis_image_tensor_pads_narrow_source(self) -> None:
        """DAVIS crop should preserve the historical zero-padding behavior for 854x480 sources."""
        from cosmos_framework.data.tokenizer.visual.davis import _load_davis_image_tensor

        image_bytes = _encode_test_image(width=854, height=480, color=(100, 100, 100))

        image_tensor = _load_davis_image_tensor(image_bytes, (480, 864))  # [H,W,C]

        assert image_tensor.shape == (480, 864, 3)
        assert image_tensor.dtype == torch.uint8
        assert image_tensor[0, 0].tolist() == [0, 0, 0]
        assert image_tensor[0, 5].tolist() == [100, 100, 100]
        assert image_tensor[0, 858].tolist() == [100, 100, 100]
        assert image_tensor[0, 863].tolist() == [0, 0, 0]

    def test_davis_dense_media_is_single_frame_chw(self) -> None:
        """Dense DAVIS media should expose one normalized frame for Wan-style backends."""
        from cosmos_framework.data.tokenizer.visual.davis import (
            _davis_image_tensor_to_dense_media,
            _load_davis_image_tensor,
        )

        image_bytes = _encode_test_image(width=900, height=500, color=(12, 34, 56))
        image_tensor = _load_davis_image_tensor(image_bytes, (720, 1280))  # [H,W,C]

        media = _davis_image_tensor_to_dense_media(image_tensor)  # [C,T,H,W]

        assert media.shape == (3, 1, 720, 1280)
        assert media.dtype == torch.float32
        expected_pixel = torch.tensor([12.0, 34.0, 56.0], dtype=torch.float32) / 127.5 - 1.0
        torch.testing.assert_close(media[:, 0, 0, 0], expected_pixel)

    def test_davis_distributed_sampler_shards_without_duplication(self) -> None:
        """Distributed DAVIS evaluation should not pad or duplicate samples across ranks."""
        from cosmos_framework.data.tokenizer.visual.davis import DAVISDistributedSampler

        rank0_indices = list(DAVISDistributedSampler(dataset_size=5, rank=0, world_size=2))
        rank1_indices = list(DAVISDistributedSampler(dataset_size=5, rank=1, world_size=2))

        assert rank0_indices == [0, 2, 4]
        assert rank1_indices == [1, 3]
        assert sorted(rank0_indices + rank1_indices) == [0, 1, 2, 3, 4]

    def test_davis_cache_population_limit_bounds_first_download(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """The online monitor must not populate the full DAVIS cache before slicing."""
        from cosmos_framework.data.tokenizer.visual.davis import _ensure_davis_local_cache

        captured_keys: list[str] = []

        def fake_download(
            _client: object,
            *,
            bucket: str,
            prefix: str,
            keys: list[str],
            cache_dir: str,
            num_workers: int,
        ) -> list[str]:
            del bucket, prefix, num_workers
            captured_keys.extend(keys)
            local_paths = [Path(cache_dir) / Path(key).name for key in keys]
            for local_path in local_paths:
                local_path.write_bytes(b"image payload")
            return [str(path) for path in local_paths]

        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.davis._get_davis_s3_client", lambda _path: object()
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.davis._list_davis_keys",
            lambda _client, _bucket, _prefix: ["davis/a.png", "davis/b.png", "davis/c.png"],
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.davis._download_davis_to_cache", fake_download
        )

        local_paths = _ensure_davis_local_cache(
            bucket="bucket",
            prefix="davis/",
            credentials_path="fake.secret",
            cache_dir=str(tmp_path),
            max_keys=2,
        )

        assert captured_keys == ["davis/a.png", "davis/c.png"]
        assert [Path(path).name for path in local_paths] == ["a.png", "c.png"]

    def test_davis_cache_repairs_same_size_content_corruption(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """DAVIS cache reuse must bind image bytes, not only file count and names."""
        from cosmos_framework.data.tokenizer.visual.davis import _ensure_davis_local_cache

        payloads = {
            "davis/a.png": b"image-a",
            "davis/b.png": b"image-b",
        }
        downloads: list[str] = []

        class FakeBody:
            def __init__(self, payload: bytes) -> None:
                self.payload: bytes = payload

            def read(self) -> bytes:
                return self.payload

        class FakeS3Client:
            def get_object(self, *, Bucket: str, Key: str) -> dict[str, FakeBody]:
                assert Bucket == "bucket"
                downloads.append(Key)
                return {"Body": FakeBody(payloads[Key])}

        client = FakeS3Client()
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.davis._get_davis_s3_client", lambda _path: client
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.davis._list_davis_keys",
            lambda _client, _bucket, _prefix: list(payloads),
        )

        local_paths = _ensure_davis_local_cache(
            bucket="bucket",
            prefix="davis/",
            credentials_path="fake.secret",
            cache_dir=str(tmp_path),
        )
        assert sorted(downloads) == sorted(payloads)

        first_path = Path(local_paths[0])
        first_path.write_bytes(b"x" * first_path.stat().st_size)
        _ensure_davis_local_cache(
            bucket="bucket",
            prefix="davis/",
            credentials_path="fake.secret",
            cache_dir=str(tmp_path),
        )

        assert sorted(downloads) == sorted([*payloads, *payloads])
        assert first_path.read_bytes() == payloads["davis/a.png"]

    def test_davis_cache_population_limit_requires_a_dedicated_covering_cache(
        self,
        tmp_path: Path,
    ) -> None:
        """A partial cache cannot masquerade as the shared full DAVIS cache."""
        from cosmos_framework.data.tokenizer.visual.davis import get_davis_reconstruction_dataloader

        with pytest.raises(ValueError, match="dedicated explicit cache_dir"):
            get_davis_reconstruction_dataloader(limit=8, cache_population_limit=8)
        with pytest.raises(ValueError, match="must cover"):
            get_davis_reconstruction_dataloader(
                credentials_path="fake.secret",
                cache_dir=str(tmp_path),
                limit=9,
                cache_population_limit=8,
            )

    def test_davis_dataset_uses_cache_root_for_sample_keys(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """DAVIS sample keys should stay stable when cached files live in nested folders."""
        from cosmos_framework.data.tokenizer.visual.davis import DAVISImageDataset

        cache_root = tmp_path
        first_path = cache_root / "clip_a.png"
        nested_dir = cache_root / "nested" / "deeper"
        nested_dir.mkdir(parents=True)
        second_path = nested_dir / "clip_b.png"
        first_path.write_bytes(_encode_test_image(width=64, height=64, color=(1, 2, 3)))
        second_path.write_bytes(_encode_test_image(width=64, height=64, color=(4, 5, 6)))

        def fake_process_image(*_args: object, **_kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
            feats = torch.ones(3, 4, dtype=torch.float32)  # [N,C]
            coords = torch.zeros(3, 4, dtype=torch.int32)  # [N,D]
            return feats, coords

        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.davis.process_image", fake_process_image
        )

        dataset = DAVISImageDataset(
            local_paths=[str(first_path), str(second_path)],
            cache_root=str(cache_root),
            patch_size=(4, 16, 16),
            image_size=(720, 1280),
            size_factor=16,
            temporal_padding_to=4,
        )

        sample = dataset[1]

        assert sample["__key__"] == "nested/deeper/clip_b"
        assert sample["feats"].shape == (3, 4)
        assert sample["coords"].shape == (3, 4)

    def test_davis_dataloaders_use_configured_multiprocessing_context(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """DAVIS validation workers should not inherit a global forkserver context."""
        from cosmos_framework.data.tokenizer.visual.davis import (
            _write_davis_cache_manifest,
            get_davis_dense_reconstruction_dataloader,
            get_davis_reconstruction_dataloader,
        )

        image_path = tmp_path / "frame.png"
        image_path.write_bytes(_encode_test_image(width=64, height=64, color=(1, 2, 3)))
        _write_davis_cache_manifest(
            str(tmp_path),
            bucket="test-bucket",
            prefix="test-prefix/",
            keys=["frame.png"],
            max_keys=None,
        )
        monkeypatch.setenv("TOKENIZER_DATALOADER_MULTIPROCESSING_CONTEXT", "fork")
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.davis._ensure_davis_local_cache",
            lambda **_kwargs: [str(image_path)],
        )

        sparse_dataloader = get_davis_reconstruction_dataloader(
            batch_size=1,
            num_workers=1,
            prefetch_factor=1,
            credentials_path="fake.secret",
            cache_dir=str(tmp_path),
            split_by_node=False,
        )
        dense_dataloader = get_davis_dense_reconstruction_dataloader(
            batch_size=1,
            num_workers=1,
            prefetch_factor=1,
            credentials_path="fake.secret",
            cache_dir=str(tmp_path),
            split_by_node=False,
        )

        assert sparse_dataloader.multiprocessing_context is not None
        assert sparse_dataloader.multiprocessing_context.get_start_method() == "fork"
        assert dense_dataloader.multiprocessing_context is not None
        assert dense_dataloader.multiprocessing_context.get_start_method() == "fork"

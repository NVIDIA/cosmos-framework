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

"""Tests for cosmos3 tokenizer datasets module.

Key config parameters being tested:
- patch_size: [1, 16, 16]
- min_resolution: [64, 64]
- max_resolution: [512, 512]
- size_factor: 16
- temporal_padding_to: 1
- text_context_length: 64
- collate_key: ["text_inputs", "text_targets"]
- concat_key: ["feats", "coords"]
"""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from pytest import MonkeyPatch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_sparse_dataset_sample_shuffle_buffer_size_is_configurable(monkeypatch: MonkeyPatch) -> None:
    """Training should honor a bounded-shuffle window override without changing validation."""
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    def capture_dataset(*, config: Any, handler: Any, decoder_handler: Any) -> SimpleNamespace:
        del handler, decoder_handler
        return SimpleNamespace(config=config)

    monkeypatch.setattr(dataset_provider, "Dataset", capture_dataset)

    train_dataset = dataset_provider._create_sparse_dataset(
        dataset_info=[],
        keys_list=[],
        augmentations={},
        is_train=True,
        sample_shuffle_buffer_size=16,
    )
    validation_dataset = dataset_provider._create_sparse_dataset(
        dataset_info=[],
        keys_list=[],
        augmentations={},
        is_train=False,
        sample_shuffle_buffer_size=16,
    )

    assert train_dataset.config.buffer_size == 16
    assert validation_dataset.config.buffer_size == 1

    for invalid_buffer_size in (True, 0, -1, 1.5, "16"):
        with pytest.raises(ValueError, match="sample_shuffle_buffer_size must be a positive integer"):
            dataset_provider._create_sparse_dataset(
                dataset_info=[],
                keys_list=[],
                augmentations={},
                sample_shuffle_buffer_size=invalid_buffer_size,
            )


def test_sparse_dataset_source_coverage_configures_no_replace_distributor(monkeypatch: MonkeyPatch) -> None:
    """Sparse dataset construction should forward the frozen coverage policy exactly."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    def capture_dataset(*, config: Any, handler: Any, decoder_handler: Any) -> SimpleNamespace:
        del handler, decoder_handler
        return SimpleNamespace(config=config)

    monkeypatch.setattr(dataset_provider, "Dataset", capture_dataset)
    dataset_info = [
        DatasetInfo(
            object_store_config=ObjectStoreConfig(enabled=False),
            wdinfo=[],
            source="source_a",
        )
    ]
    dataset = dataset_provider._create_sparse_dataset(
        dataset_info=dataset_info,
        keys_list=[],
        augmentations={},
        distributor_type="no_replace",
        no_replace_source_coverage_first=True,
        no_replace_source_coverage_expected_sources=("source_a",),
    )

    assert dataset.config.distributor.source_coverage_first is True
    assert dataset.config.distributor.source_coverage_expected_sources == ("source_a",)


def test_sparse_image_caption_dataset_rejects_eval_mode() -> None:
    """Caption dataset helper should fail fast until a validation schema exists."""
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        get_sparse_image_caption_dataset,
    )

    with pytest.raises(NotImplementedError, match="training preprocessing path"):
        get_sparse_image_caption_dataset(is_train=False)


def test_text_decoder_dataloaders_infer_family_specific_special_token_ids() -> None:
    """Caption/VLM VQA dataloaders should use family-specific pad and vision tokens."""
    from cosmos_framework.configs.core.config import ObjectStoreConfig  # noqa: I001
    from cosmos_framework.data.webdataset.schema import DatasetInfo
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        SparseDatasetConfig,
        get_sparse_image_caption_dataloader,
        get_sparse_vlm_image_vqa_dataloader,
    )

    nemotron_config = SparseDatasetConfig(tokenizer_name="nemotron_2b")
    qwen_config = SparseDatasetConfig(tokenizer_name="qwen3")
    dataset_info = [
        DatasetInfo(
            object_store_config=ObjectStoreConfig(
                enabled=True,
                credentials="credentials/s3_training.secret",
                bucket="nv-cosmos-vlm",
            ),
            wdinfo=["vlm-db-exports/source/wdinfo.json"],
            per_dataset_keys=["texts", "media"],
        )
    ]

    nemotron_caption = get_sparse_image_caption_dataloader(config=nemotron_config, in_order=False)
    nemotron_vqa = get_sparse_vlm_image_vqa_dataloader(
        config=nemotron_config,
        dataset_info=dataset_info,
        in_order=False,
    )
    qwen_caption = get_sparse_image_caption_dataloader(config=qwen_config)
    qwen_vqa = get_sparse_vlm_image_vqa_dataloader(config=qwen_config, dataset_info=dataset_info)
    default_caption = get_sparse_image_caption_dataloader()

    assert nemotron_caption["collate_fn"]["pad_token_id"] == 0
    assert nemotron_vqa["collate_fn"]["pad_token_id"] == 0
    assert nemotron_caption["collate_fn"]["text_vocab_size"] == 131_072
    assert nemotron_vqa["collate_fn"]["text_vocab_size"] == 131_072
    assert nemotron_caption["collate_fn"]["vision_token_id"] == 22
    assert nemotron_caption["in_order"] is False
    assert nemotron_vqa["collate_fn"]["vision_token_id"] == 22
    assert nemotron_vqa["multiprocessing_context"] == "fork"
    assert nemotron_vqa["in_order"] is False
    assert qwen_caption["collate_fn"]["pad_token_id"] == 151643
    assert qwen_vqa["collate_fn"]["pad_token_id"] == 151643
    assert qwen_caption["collate_fn"]["text_vocab_size"] == 151_936
    assert qwen_vqa["collate_fn"]["text_vocab_size"] == 151_936
    assert qwen_caption["collate_fn"]["vision_token_id"] == 151655
    assert qwen_caption["in_order"] is True
    assert qwen_vqa["collate_fn"]["vision_token_id"] == 151655
    assert qwen_vqa["multiprocessing_context"] == "fork"
    assert qwen_vqa["in_order"] is True
    assert default_caption["dataset"]["config"].tokenizer_name == "qwen3"
    assert default_caption["collate_fn"]["pad_token_id"] == 151643
    assert default_caption["collate_fn"]["text_vocab_size"] == 151_936
    assert default_caption["collate_fn"]["vision_token_id"] == 151655

    with pytest.raises(TypeError, match="in_order must be a boolean"):
        get_sparse_vlm_image_vqa_dataloader(
            config=nemotron_config,
            dataset_info=dataset_info,
            in_order="false",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="in_order must be a boolean"):
        get_sparse_image_caption_dataloader(
            config=nemotron_config,
            in_order="false",  # type: ignore[arg-type]
        )


def test_sparse_video_dataloaders_use_fork_multiprocessing_context() -> None:
    """Video reconstruction decoders include local callables, so workers must not use forkserver/spawn."""
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        get_sparse_video_datacollection_dataloader,
        get_sparse_video_dataloader,
    )

    direct_loader = get_sparse_video_dataloader(num_workers=2)
    datacollection_loader = get_sparse_video_datacollection_dataloader(
        datacollection_name="tok_video_rec_20260201_weighted_v3",
        num_workers=2,
    )
    single_process_loader = get_sparse_video_dataloader(num_workers=0)

    assert direct_loader["multiprocessing_context"] == "fork"
    assert datacollection_loader["multiprocessing_context"] == "fork"
    assert single_process_loader["multiprocessing_context"] is None


def test_tokenbench_video_process_fn_uses_full_video_when_temporal_window_is_none(
    monkeypatch: MonkeyPatch,
) -> None:
    """A ``None`` temporal window should preserve full-video content and only pad to patch shape."""
    import cosmos_framework.data.tokenizer.visual.tokenbench as tokenbench_module

    captured_indices: dict[str, list[int]] = {}
    captured_video: dict[str, torch.Tensor] = {}
    source_frames = np.arange(5 * 17 * 31 * 3, dtype=np.uint8).reshape(5, 17, 31, 3)

    def fake_probe_video(_source: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(num_frames=5, average_fps=16.0, height=17, width=31)

    def fake_decode_frames_nhwc_uint8(
        _source: object, indices: list[int], **_kwargs: object
    ) -> tuple[np.ndarray, SimpleNamespace]:
        captured_indices["value"] = indices
        return source_frames[indices], fake_probe_video(_source)

    def fake_process_image(
        video: torch.Tensor,
        patch_size: tuple[int, int, int],
        min_resolution: tuple[int, int],
        max_resolution: tuple[int, int],
        square_image_length: int | None = None,
        size_factor: int = 16,
        random_crop: bool = False,
        random_time: int = 0,
        patch_sample_ratio: float = 1.0,
        padding_type: str = "zero",
        temporal_padding_to: int = 1,
        random_resolution: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del patch_size
        del min_resolution
        del max_resolution
        del square_image_length
        del size_factor
        del random_crop
        del random_time
        del patch_sample_ratio
        del padding_type
        del temporal_padding_to
        del random_resolution
        captured_video["value"] = video.clone()
        return (
            torch.zeros((video.shape[0], 1), dtype=torch.float32),  # [T_pad,1]
            torch.zeros((video.shape[0], 4), dtype=torch.int32),  # [T_pad,4]
        )

    monkeypatch.setattr(tokenbench_module, "probe_video", fake_probe_video)
    monkeypatch.setattr(tokenbench_module, "decode_frames_nhwc_uint8", fake_decode_frames_nhwc_uint8)
    monkeypatch.setattr(tokenbench_module, "process_image", fake_process_image)

    process_fn = tokenbench_module.tokenbench_video_process_fn(temporal_window=None)
    result = process_fn({"mp4": b"fake_mp4"})

    assert captured_indices["value"] == [0, 1, 2, 3, 4]
    assert torch.equal(result["video_shape"], torch.tensor([5, 17, 31], dtype=torch.int32))

    prepared_video = captured_video["value"]
    source_video = torch.from_numpy(source_frames)
    assert tuple(prepared_video.shape) == (8, 32, 32, 3)
    assert torch.equal(prepared_video[:5, :17, :31], source_video)
    assert torch.equal(prepared_video[:5, :17, 31:], prepared_video[:5, :17, 30:31].expand(-1, -1, 1, -1))
    assert torch.equal(prepared_video[:5, 17:, :, :], prepared_video[:5, 16:17, :, :].expand(-1, 15, -1, -1))
    assert torch.equal(prepared_video[5:], prepared_video[4:5].expand(3, -1, -1, -1))


def test_tokenbench_native_resolution_canary_selects_exact_geometry(
    monkeypatch: MonkeyPatch,
) -> None:
    """The robustness subset must contain only the requested native geometry."""
    import cosmos_framework.data.tokenizer.visual.tokenbench as tokenbench_module

    dimensions = {
        "a.mp4": (432, 768),
        "b.mp4": (480, 640),
        "c.mp4": (432, 768),
        "d.mp4": (432, 768),
    }

    def fake_probe_video(source: str, **_kwargs: object) -> SimpleNamespace:
        height, width = dimensions[os.path.basename(source)]
        return SimpleNamespace(num_frames=16, average_fps=16.0, height=height, width=width)

    monkeypatch.setattr(tokenbench_module, "probe_video", fake_probe_video)

    selected = tokenbench_module._select_tokenbench_native_resolution_sample_keys(
        [f"/cache/{sample_key}" for sample_key in dimensions],
        native_resolution=(432, 768),
        max_samples=2,
        required_sample_keys=("c.mp4", "a.mp4"),
    )

    assert selected == ["c.mp4", "a.mp4"]
    with pytest.raises(ValueError, match="absent from the production selection"):
        tokenbench_module._select_tokenbench_native_resolution_sample_keys(
            [f"/cache/{sample_key}" for sample_key in dimensions],
            native_resolution=(432, 768),
            max_samples=2,
            required_sample_keys=("a.mp4", "missing.mp4"),
        )
    with pytest.raises(ValueError, match="has geometry"):
        tokenbench_module._select_tokenbench_native_resolution_sample_keys(
            [f"/cache/{sample_key}" for sample_key in dimensions],
            native_resolution=(432, 768),
            max_samples=2,
            required_sample_keys=("a.mp4", "b.mp4"),
        )
    with pytest.raises(ValueError, match="requires exactly 4 videos"):
        tokenbench_module._select_tokenbench_native_resolution_sample_keys(
            [f"/cache/{sample_key}" for sample_key in dimensions],
            native_resolution=(432, 768),
            max_samples=4,
        )


def test_tokenbench_robustness_visualization_sample_is_assigned_index_zero() -> None:
    """The visualization clip must reach rank zero under the strided sampler."""
    from cosmos_framework.data.tokenizer.visual.tokenbench import (
        _prioritize_tokenbench_visualization_sample,
    )

    video_paths = ["/cache/a.mp4", "/cache/b.mp4", "/cache/c.mp4"]

    _prioritize_tokenbench_visualization_sample(video_paths, "c.mp4")

    assert video_paths == ["/cache/c.mp4", "/cache/b.mp4", "/cache/a.mp4"]
    with pytest.raises(ValueError, match="found 0"):
        _prioritize_tokenbench_visualization_sample(video_paths, "missing.mp4")


def test_align_tokenbench_video_for_wan_uses_4n_plus_1_padding() -> None:
    """Wan TokenBench padding should keep the first frame and pad the tail to 4n+1."""
    from cosmos_framework.data.tokenizer.visual.tokenbench import (
        _align_tokenbench_video_for_evaluation,
    )

    video = torch.arange(7 * 5 * 6 * 3, dtype=torch.uint8).reshape(7, 5, 6, 3)

    padded_video, original_shape = _align_tokenbench_video_for_evaluation(
        video=video,
        patch_size=(4, 16, 16),
        size_factor=16,
        temporal_alignment="4n_plus_1",
    )

    assert torch.equal(original_shape, torch.tensor([7, 5, 6], dtype=torch.int32))
    assert tuple(padded_video.shape) == (9, 16, 16, 3)
    assert torch.equal(padded_video[:7, :5, :6], video)
    assert torch.equal(padded_video[7:], padded_video[6:7].expand(2, -1, -1, -1))
    assert torch.equal(padded_video[:7, :5, 6:], padded_video[:7, :5, 5:6].expand(-1, -1, 10, -1))
    assert torch.equal(padded_video[:7, 5:, :, :], padded_video[:7, 4:5, :, :].expand(-1, 11, -1, -1))


def test_tokenbench_dense_video_process_fn_emits_dense_media(monkeypatch: MonkeyPatch) -> None:
    """The dense TokenBench process fn should emit normalized ``[C,T,H,W]`` media and original shape."""
    import cosmos_framework.data.tokenizer.visual.tokenbench as tokenbench_module

    source_frames = np.arange(5 * 4 * 6 * 3, dtype=np.uint8).reshape(5, 4, 6, 3)

    def fake_probe_video(_source: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(num_frames=5, average_fps=16.0, height=4, width=6)

    def fake_decode_frames_nhwc_uint8(
        _source: object, indices: list[int], **_kwargs: object
    ) -> tuple[np.ndarray, SimpleNamespace]:
        return source_frames[indices], fake_probe_video(_source)

    monkeypatch.setattr(tokenbench_module, "probe_video", fake_probe_video)
    monkeypatch.setattr(tokenbench_module, "decode_frames_nhwc_uint8", fake_decode_frames_nhwc_uint8)

    process_fn = tokenbench_module.tokenbench_dense_video_process_fn(
        patch_size=(4, 16, 16),
        size_factor=16,
        temporal_window=None,
    )
    result = process_fn({"mp4": b"fake_mp4"})

    assert torch.equal(result["video_shape"], torch.tensor([5, 4, 6], dtype=torch.int32))
    assert tuple(result["media"].shape) == (3, 5, 16, 16)
    expected_pixel = torch.tensor(source_frames[0, 0, 0], dtype=torch.float32) / 127.5 - 1.0
    torch.testing.assert_close(result["media"][:, 0, 0, 0], expected_pixel)


def test_tokenbench_dataloader_shards_samples_when_split_by_node(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """TokenBench validation should shard samples across ranks without duplication."""
    from cosmos_framework.data.tokenizer.visual.dataset_provider import SparseDatasetConfig
    from cosmos_framework.data.tokenizer.visual.tokenbench import (
        _write_tokenbench_cache_manifest,
        get_tokenbench_dataloader,
    )

    for index in range(4):
        (tmp_path / f"{index}.mp4").write_bytes(b"fake_mp4")
    _write_tokenbench_cache_manifest(str(tmp_path), "tokenbench-v1-fps-16-480p", 4)

    def mock_process_fn(**_: object) -> object:
        def process(_: dict[str, bytes]) -> dict[str, torch.Tensor]:
            return {
                "feats": torch.zeros((1, 1), dtype=torch.float32),
                "coords": torch.zeros((1, 4), dtype=torch.int32),
            }

        return process

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.tokenbench_video_process_fn",
        mock_process_fn,
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.dist.is_available", lambda: True
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.dist.is_initialized", lambda: True
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.dist.get_world_size", lambda: 4
    )
    monkeypatch.setattr("cosmos_framework.data.tokenizer.visual.tokenbench.dist.get_rank", lambda: 1)

    config = SparseDatasetConfig(
        patch_size=(4, 16, 16),
        size_factor=16,
    )

    dataloader = get_tokenbench_dataloader(
        dataset_name="tokenbench-v1-fps-16-480p",
        batch_size=1,
        num_workers=0,
        config=config,
        temporal_window=64,
        cache_dir=str(tmp_path),
        split_by_node=True,
    )

    assert dataloader.sampler is not None
    dataloader.sampler.set_epoch(3)
    assert list(dataloader.sampler) == [1]


def test_tokenbench_dataloader_uses_configured_multiprocessing_context(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """TokenBench validation workers should not inherit a global forkserver context."""
    from cosmos_framework.data.tokenizer.visual.dataset_provider import SparseDatasetConfig
    from cosmos_framework.data.tokenizer.visual.tokenbench import (
        _write_tokenbench_cache_manifest,
        get_tokenbench_dataloader,
    )

    (tmp_path / "0.mp4").write_bytes(b"fake_mp4")
    _write_tokenbench_cache_manifest(str(tmp_path), "tokenbench-v1-fps-16-480p", 1)

    def mock_process_fn(**_: object) -> object:
        def process(_: dict[str, bytes]) -> dict[str, torch.Tensor]:
            return {
                "feats": torch.zeros((1, 1), dtype=torch.float32),
                "coords": torch.zeros((1, 4), dtype=torch.int32),
            }

        return process

    monkeypatch.setenv("TOKENIZER_DATALOADER_MULTIPROCESSING_CONTEXT", "fork")
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.tokenbench_video_process_fn",
        mock_process_fn,
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.dist.is_available", lambda: False
    )

    config = SparseDatasetConfig(
        patch_size=(4, 16, 16),
        size_factor=16,
    )

    dataloader = get_tokenbench_dataloader(
        dataset_name="tokenbench-v1-fps-16-480p",
        batch_size=1,
        num_workers=1,
        config=config,
        temporal_window=64,
        cache_dir=str(tmp_path),
        split_by_node=False,
    )

    assert dataloader.multiprocessing_context is not None
    assert dataloader.multiprocessing_context.get_start_method() == "fork"


def test_tokenbench_limit_applies_before_rank_sharding(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A global TokenBench limit should be sliced before distributed sharding."""
    from cosmos_framework.data.tokenizer.visual.dataset_provider import SparseDatasetConfig
    from cosmos_framework.data.tokenizer.visual.tokenbench import (
        _write_tokenbench_cache_manifest,
        get_tokenbench_dataloader,
    )

    for index in range(4):
        (tmp_path / f"{index}.mp4").write_bytes(b"fake_mp4")
    _write_tokenbench_cache_manifest(str(tmp_path), "tokenbench-v1-fps-16-480p", 4)

    def mock_process_fn(**_: object) -> object:
        def process(_: dict[str, bytes]) -> dict[str, torch.Tensor]:
            return {
                "feats": torch.zeros((1, 1), dtype=torch.float32),
                "coords": torch.zeros((1, 4), dtype=torch.int32),
            }

        return process

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.tokenbench_video_process_fn",
        mock_process_fn,
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.dist.is_available", lambda: True
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.dist.is_initialized", lambda: True
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.dist.get_world_size", lambda: 2
    )
    monkeypatch.setattr("cosmos_framework.data.tokenizer.visual.tokenbench.dist.get_rank", lambda: 1)

    config = SparseDatasetConfig(
        patch_size=(4, 16, 16),
        size_factor=16,
    )

    dataloader = get_tokenbench_dataloader(
        dataset_name="tokenbench-v1-fps-16-480p",
        batch_size=1,
        num_workers=0,
        config=config,
        temporal_window=64,
        limit=3,
        cache_dir=str(tmp_path),
        split_by_node=True,
    )

    assert list(dataloader.sampler) == [1]


def test_select_family_balanced_tokenbench_sample_keys_prefers_diversity_then_length() -> None:
    from cosmos_framework.data.tokenizer.visual.tokenbench import (
        _select_family_balanced_tokenbench_sample_keys,
    )

    frame_counts_by_dataset = {
        "tokenbench-v1-fps-16-240p": {
            "bdd_short.mp4": 120,
            "bdd_long.mp4": 160,
            "bridgev2_short.mp4": 40,
            "bridgev2_long.mp4": 66,
            "egoexo4D_short.mp4": 90,
            "egoexo4D_long.mp4": 160,
            "panda70m_short.mp4": 120,
            "panda70m_long.mp4": 200,
        },
        "tokenbench-v1-fps-16-480p": {
            "bdd_short.mp4": 120,
            "bdd_long.mp4": 160,
            "bridgev2_short.mp4": 38,
            "bridgev2_long.mp4": 66,
            "egoexo4D_short.mp4": 85,
            "egoexo4D_long.mp4": 160,
            "panda70m_short.mp4": 118,
            "panda70m_long.mp4": 192,
        },
    }

    selected = _select_family_balanced_tokenbench_sample_keys(
        frame_counts_by_dataset=frame_counts_by_dataset,
        videos_per_family=1,
        min_preferred_frames=160,
    )

    assert selected == [
        "bdd_long.mp4",
        "bridgev2_long.mp4",
        "egoexo4D_long.mp4",
        "panda70m_long.mp4",
    ]


def test_select_family_balanced_tokenbench_sample_keys_respects_selection_family_names() -> None:
    from cosmos_framework.data.tokenizer.visual.tokenbench import (
        _select_family_balanced_tokenbench_sample_keys,
    )

    frame_counts_by_dataset = {
        "tokenbench-v1-fps-16-240p": {
            "bdd_long.mp4": 160,
            "bridgev2_long.mp4": 66,
            "egoexo4D_long.mp4": 160,
            "panda70m_long.mp4": 200,
        },
        "tokenbench-v1-fps-16-480p": {
            "bdd_long.mp4": 160,
            "bridgev2_long.mp4": 66,
            "egoexo4D_long.mp4": 160,
            "panda70m_long.mp4": 192,
        },
        "tokenbench-v1-fps-16-720p": {
            "bdd_long.mp4": 160,
            "egoexo4D_long.mp4": 160,
            "panda70m_long.mp4": 192,
        },
    }

    selected = _select_family_balanced_tokenbench_sample_keys(
        frame_counts_by_dataset=frame_counts_by_dataset,
        videos_per_family=1,
        min_preferred_frames=160,
        family_names=["bdd", "egoexo4D", "panda70m"],
    )

    assert selected == [
        "bdd_long.mp4",
        "egoexo4D_long.mp4",
        "panda70m_long.mp4",
    ]


def test_tokenbench_family_balanced_dataloader_uses_partner_aligned_subset(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cosmos_framework.data.tokenizer.visual.dataset_provider import SparseDatasetConfig
    from cosmos_framework.data.tokenizer.visual.tokenbench import (
        _write_tokenbench_cache_manifest,
        get_tokenbench_dataloader,
    )

    dataset_240_dir = tmp_path / "tokenbench-v1-fps-16-240p"
    dataset_480_dir = tmp_path / "tokenbench-v1-fps-16-480p"
    dataset_240_dir.mkdir()
    dataset_480_dir.mkdir()

    sample_names = [
        "bdd_long.mp4",
        "bdd_short.mp4",
        "bridgev2_long.mp4",
        "bridgev2_short.mp4",
        "egoexo4D_long.mp4",
        "egoexo4D_short.mp4",
        "panda70m_long.mp4",
        "panda70m_short.mp4",
    ]
    for sample_name in sample_names:
        (dataset_240_dir / sample_name).write_bytes(b"fake_mp4")
        (dataset_480_dir / sample_name).write_bytes(b"fake_mp4")

    _write_tokenbench_cache_manifest(str(dataset_240_dir), "tokenbench-v1-fps-16-240p", len(sample_names))
    _write_tokenbench_cache_manifest(str(dataset_480_dir), "tokenbench-v1-fps-16-480p", len(sample_names))

    def mock_process_fn(**_: object) -> object:
        def process(_: dict[str, bytes]) -> dict[str, torch.Tensor]:
            return {
                "feats": torch.zeros((1, 1), dtype=torch.float32),
                "coords": torch.zeros((1, 4), dtype=torch.int32),
            }

        return process

    frame_counts_by_dataset = {
        "tokenbench-v1-fps-16-240p": {
            "bdd_long.mp4": 160,
            "bdd_short.mp4": 120,
            "bridgev2_long.mp4": 66,
            "bridgev2_short.mp4": 40,
            "egoexo4D_long.mp4": 160,
            "egoexo4D_short.mp4": 90,
            "panda70m_long.mp4": 200,
            "panda70m_short.mp4": 120,
        },
        "tokenbench-v1-fps-16-480p": {
            "bdd_long.mp4": 160,
            "bdd_short.mp4": 120,
            "bridgev2_long.mp4": 66,
            "bridgev2_short.mp4": 38,
            "egoexo4D_long.mp4": 160,
            "egoexo4D_short.mp4": 85,
            "panda70m_long.mp4": 192,
            "panda70m_short.mp4": 118,
        },
    }

    def mock_load_or_build(local_dir: str, dataset_name: str) -> dict[str, int]:
        assert local_dir in {str(dataset_240_dir), str(dataset_480_dir)}
        return frame_counts_by_dataset[dataset_name]

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.tokenbench_video_process_fn",
        mock_process_fn,
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench._load_or_build_tokenbench_frame_counts",
        mock_load_or_build,
    )

    config = SparseDatasetConfig(
        patch_size=(4, 16, 16),
        size_factor=16,
    )

    dataloader = get_tokenbench_dataloader(
        dataset_name="tokenbench-v1-fps-16-240p",
        batch_size=1,
        num_workers=0,
        config=config,
        temporal_window=160,
        cache_dir=str(dataset_240_dir),
        split_by_node=False,
        selection_strategy="family_balanced",
        selection_partner_dataset_names=["tokenbench-v1-fps-16-480p"],
        videos_per_family=1,
        min_preferred_frames=160,
    )

    assert [Path(video_path).name for video_path in dataloader.dataset.video_paths] == [
        "bdd_long.mp4",
        "bridgev2_long.mp4",
        "egoexo4D_long.mp4",
        "panda70m_long.mp4",
    ]
    assert dataloader.tokenbench_family_trace_sample_keys == {
        "bdd": "bdd_long.mp4",
        "bridgev2": "bridgev2_long.mp4",
        "egoexo4D": "egoexo4D_long.mp4",
        "panda70m": "panda70m_long.mp4",
    }


def test_tokenbench_family_balanced_dataloader_respects_selection_family_names(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cosmos_framework.data.tokenizer.visual.dataset_provider import SparseDatasetConfig
    from cosmos_framework.data.tokenizer.visual.tokenbench import (
        _write_tokenbench_cache_manifest,
        get_tokenbench_dataloader,
    )

    dataset_720_dir = tmp_path / "tokenbench-v1-fps-16-720p"
    dataset_240_dir = tmp_path / "tokenbench-v1-fps-16-240p"
    dataset_480_dir = tmp_path / "tokenbench-v1-fps-16-480p"
    dataset_720_dir.mkdir()
    dataset_240_dir.mkdir()
    dataset_480_dir.mkdir()

    sample_names = [
        "bdd_long.mp4",
        "bridgev2_long.mp4",
        "egoexo4D_long.mp4",
        "panda70m_long.mp4",
    ]
    for sample_name in sample_names:
        (dataset_720_dir / sample_name).write_bytes(b"fake_mp4")
        (dataset_240_dir / sample_name).write_bytes(b"fake_mp4")
        (dataset_480_dir / sample_name).write_bytes(b"fake_mp4")

    _write_tokenbench_cache_manifest(str(dataset_720_dir), "tokenbench-v1-fps-16-720p", len(sample_names))
    _write_tokenbench_cache_manifest(str(dataset_240_dir), "tokenbench-v1-fps-16-240p", len(sample_names))
    _write_tokenbench_cache_manifest(str(dataset_480_dir), "tokenbench-v1-fps-16-480p", len(sample_names))

    def mock_process_fn(**_: object) -> object:
        def process(_: dict[str, bytes]) -> dict[str, torch.Tensor]:
            return {
                "feats": torch.zeros((1, 1), dtype=torch.float32),
                "coords": torch.zeros((1, 4), dtype=torch.int32),
            }

        return process

    frame_counts_by_dataset = {
        "tokenbench-v1-fps-16-240p": {
            "bdd_long.mp4": 160,
            "bridgev2_long.mp4": 66,
            "egoexo4D_long.mp4": 160,
            "panda70m_long.mp4": 200,
        },
        "tokenbench-v1-fps-16-480p": {
            "bdd_long.mp4": 160,
            "bridgev2_long.mp4": 66,
            "egoexo4D_long.mp4": 160,
            "panda70m_long.mp4": 192,
        },
        "tokenbench-v1-fps-16-720p": {
            "bdd_long.mp4": 160,
            "egoexo4D_long.mp4": 160,
            "panda70m_long.mp4": 192,
        },
    }

    def mock_load_or_build(local_dir: str, dataset_name: str) -> dict[str, int]:
        assert local_dir in {str(dataset_720_dir), str(dataset_240_dir), str(dataset_480_dir)}
        return frame_counts_by_dataset[dataset_name]

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.tokenbench_video_process_fn",
        mock_process_fn,
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench._load_or_build_tokenbench_frame_counts",
        mock_load_or_build,
    )

    config = SparseDatasetConfig(
        patch_size=(4, 16, 16),
        size_factor=16,
    )

    dataloader = get_tokenbench_dataloader(
        dataset_name="tokenbench-v1-fps-16-720p",
        batch_size=1,
        num_workers=0,
        config=config,
        temporal_window=192,
        cache_dir=str(dataset_720_dir),
        split_by_node=False,
        selection_strategy="family_balanced",
        selection_partner_dataset_names=[
            "tokenbench-v1-fps-16-240p",
            "tokenbench-v1-fps-16-480p",
        ],
        videos_per_family=1,
        min_preferred_frames=160,
        selection_family_names=["bdd", "egoexo4D", "panda70m"],
    )

    assert [Path(video_path).name for video_path in dataloader.dataset.video_paths] == [
        "bdd_long.mp4",
        "egoexo4D_long.mp4",
        "panda70m_long.mp4",
    ]
    assert dataloader.tokenbench_family_trace_sample_keys == {
        "bdd": "bdd_long.mp4",
        "egoexo4D": "egoexo4D_long.mp4",
        "panda70m": "panda70m_long.mp4",
    }


def test_tokenbench_dataset_requires_remote_bucket_and_client() -> None:
    from cosmos_framework.data.tokenizer.visual.tokenbench import TokenBenchDataset

    def process(data: dict[str, bytes]) -> dict[str, torch.Tensor]:
        del data
        return {
            "feats": torch.zeros((1, 1), dtype=torch.float32),
            "coords": torch.zeros((1, 4), dtype=torch.int32),
        }

    with pytest.raises(ValueError, match="requires a bucket"):
        TokenBenchDataset(video_paths=["video.mp4"], process_fn=process, s3_client=object(), is_local=False)

    with pytest.raises(ValueError, match="requires an s3_client"):
        TokenBenchDataset(video_paths=["video.mp4"], process_fn=process, bucket="bucket", is_local=False)


def test_tokenbench_dataloader_redownloads_when_cache_manifest_missing(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """TokenBench should not trust a non-empty cache without a completion manifest."""
    from cosmos_framework.data.tokenizer.visual.tokenbench import (
        _write_tokenbench_cache_manifest,
        get_tokenbench_dataloader,
    )

    for index in range(2):
        (tmp_path / f"{index}.mp4").write_bytes(b"fake_mp4")

    def mock_process_fn(**_: object) -> object:
        def process(_: dict[str, bytes]) -> dict[str, torch.Tensor]:
            return {
                "feats": torch.zeros((1, 1), dtype=torch.float32),
                "coords": torch.zeros((1, 4), dtype=torch.int32),
            }

        return process

    download_calls = 0

    def mock_download_tokenbench_dataset(**kwargs: object) -> list[str]:
        nonlocal download_calls
        download_calls += 1
        _write_tokenbench_cache_manifest(str(tmp_path), str(kwargs["dataset_name"]), 2)
        return [str(tmp_path / "0.mp4"), str(tmp_path / "1.mp4")]

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.tokenbench_video_process_fn",
        mock_process_fn,
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.download_tokenbench_dataset",
        mock_download_tokenbench_dataset,
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.dist.is_available", lambda: False
    )

    dataloader = get_tokenbench_dataloader(
        dataset_name="tokenbench-v1-fps-16-480p",
        batch_size=1,
        num_workers=0,
        temporal_window=64,
        cache_dir=str(tmp_path),
        split_by_node=False,
    )

    assert download_calls == 1
    assert len(dataloader.dataset) == 2


def test_tokenbench_dataloader_raises_for_incomplete_cache_after_download(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """TokenBench should refuse to use a partial cache after a failed download."""
    from cosmos_framework.data.tokenizer.visual.tokenbench import get_tokenbench_dataloader

    (tmp_path / "0.mp4").write_bytes(b"fake_mp4")

    def mock_process_fn(**_: object) -> object:
        def process(_: dict[str, bytes]) -> dict[str, torch.Tensor]:
            return {
                "feats": torch.zeros((1, 1), dtype=torch.float32),
                "coords": torch.zeros((1, 4), dtype=torch.int32),
            }

        return process

    def mock_download_tokenbench_dataset(**_: object) -> list[str]:
        return [str(tmp_path / "0.mp4")]

    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.tokenbench_video_process_fn",
        mock_process_fn,
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.download_tokenbench_dataset",
        mock_download_tokenbench_dataset,
    )
    monkeypatch.setattr(
        "cosmos_framework.data.tokenizer.visual.tokenbench.dist.is_available", lambda: False
    )

    with pytest.raises(RuntimeError, match="incomplete"):
        get_tokenbench_dataloader(
            dataset_name="tokenbench-v1-fps-16-480p",
            batch_size=1,
            num_workers=0,
            temporal_window=64,
            cache_dir=str(tmp_path),
            split_by_node=False,
        )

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

"""Tests for explicit tokenizer VLM DatasetInfo wiring."""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _make_dataset_info() -> list[Any]:
    from cosmos_framework.configs.core.config import ObjectStoreConfig
    from cosmos_framework.data.webdataset.schema import DatasetInfo

    return [
        DatasetInfo(
            object_store_config=ObjectStoreConfig(
                enabled=True,
                credentials="credentials/s3_training.secret",
                bucket="nv-cosmos-vlm",
            ),
            wdinfo=["vlm-db-exports/source/wdinfo.json"],
            opts={"sampling_rate": 1.0},
            per_dataset_keys=["texts", "media"],
            source="source",
        )
    ]


def test_sparse_vlm_direct_dataloader_with_default_config_resolves_to_nemotron() -> None:
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        SparseDatasetConfig,
        get_sparse_vlm_image_vqa_dataloader,
    )

    sparse_config = SparseDatasetConfig()
    dataloader_cfg = get_sparse_vlm_image_vqa_dataloader(
        dataset_name="direct_vlm_source",
        dataset_info=_make_dataset_info(),
        config=sparse_config,
        max_seq_len=4096,
        packed_batch_size=2,
    )

    assert sparse_config.tokenizer_name == "siglip2"
    assert dataloader_cfg.dataset.config.tokenizer_name == "nemotron_2b"
    assert dataloader_cfg.collate_fn.pad_token_id == 0
    assert dataloader_cfg.collate_fn.pad_to_max_seq_len is False


def test_text_padding_token_id_keeps_legacy_unknown_family_fallback() -> None:
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    sparse_config = dataset_provider.SparseDatasetConfig(tokenizer_name="gemma3")

    assert dataset_provider._resolve_text_padding_token_id(config=sparse_config, pad_token_id=None) == 0


def test_text_vocab_size_rejects_unknown_family_without_unsafe_fallback() -> None:
    """Packed text validation requires the decoder's exact embedding bound."""
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    sparse_config = dataset_provider.SparseDatasetConfig(tokenizer_name="gemma3")

    with pytest.raises(ValueError, match="provide a supported Qwen3 or Nemotron tokenizer configuration"):
        dataset_provider._resolve_text_vocab_size(config=sparse_config)


def test_sparse_vlm_image_vqa_direct_dataset_info_dataloader_is_lazy() -> None:
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        get_sparse_vlm_image_vqa_dataloader,
    )

    dataset_info = _make_dataset_info()

    dataloader_cfg = get_sparse_vlm_image_vqa_dataloader(
        dataset_name="direct_vlm_source",
        dataset_info=dataset_info,
        max_seq_len=4096,
        packed_batch_size=2,
        plain_video_decode_like_vlm=True,
        plain_video_target_fps=4.0,
        plain_video_max_video_token_length=8192,
    )

    assert dataloader_cfg.dataset.dataset_name == "direct_vlm_source"
    assert dataloader_cfg.dataset.dataset_info == dataset_info
    assert dataloader_cfg.dataset.max_seq_len == 4096
    assert dataloader_cfg.dataset.pad_to_max_seq_len is False
    assert dataloader_cfg.dataset.plain_video_decode_like_vlm is True
    assert dataloader_cfg.dataset.plain_video_target_fps == 4.0
    assert dataloader_cfg.dataset.plain_video_max_video_token_length == 8192
    assert dataloader_cfg.collate_fn.pad_token_id == 0
    assert dataloader_cfg.collate_fn.packed_batch_size == 2
    assert dataloader_cfg.collate_fn.output_segment_ids is True
    assert dataloader_cfg.collate_fn.pad_to_max_seq_len is False


def test_sparse_vlm_image_vqa_direct_dataloader_plumbs_random_conversation_selection() -> None:
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        get_sparse_vlm_image_vqa_dataloader,
    )

    dataloader_cfg = get_sparse_vlm_image_vqa_dataloader(
        dataset_name="direct_vlm_source",
        dataset_info=_make_dataset_info(),
        random_select_conversation=True,
    )

    assert dataloader_cfg.dataset.random_select_conversation is True


def test_sparse_vlm_image_vqa_direct_dataloader_plumbs_system_prompt_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cosmos_framework.configs.base.experiment.tokenizer.imaginaire_config import deep_instantiate
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    captured: dict[str, Any] = {}
    built_dataset = object()

    class FakeDataset:
        def build_dataset(self) -> object:
            return built_dataset

    def fake_get_sparse_vlm_image_vqa_dataset(**kwargs: Any) -> FakeDataset:
        captured.update(kwargs)
        return FakeDataset()

    monkeypatch.setattr(
        dataset_provider,
        "get_sparse_vlm_image_vqa_dataset",
        fake_get_sparse_vlm_image_vqa_dataset,
    )

    dataloader_cfg = dataset_provider.get_sparse_vlm_image_vqa_dataloader(
        dataset_name="direct_vlm_source",
        dataset_info=_make_dataset_info(),
        system_prompt="Shared train and evaluation prompt.",
        strip_original_system_prompt=True,
    )

    assert dataloader_cfg.dataset.system_prompt == "Shared train and evaluation prompt."
    assert dataloader_cfg.dataset.strip_original_system_prompt is True
    assert deep_instantiate(dataloader_cfg.dataset) is built_dataset
    assert captured["system_prompt"] == "Shared train and evaluation prompt."
    assert captured["strip_original_system_prompt"] is True


def test_sparse_vlm_image_vqa_dataset_accepts_dict_dataset_info(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.webdataset.schema import DatasetInfo  # noqa: I001
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    captured: dict[str, Any] = {}

    class FakeDataset:
        def __init__(self, config: Any, handler: Any, decoder_handler: Any) -> None:
            captured["config"] = config
            captured["handler"] = handler
            captured["decoder_handler"] = decoder_handler

    monkeypatch.setattr(dataset_provider, "Dataset", FakeDataset)

    dataset_provider.get_sparse_vlm_image_vqa_dataset(
        dataset_name="direct_vlm_source",
        dataset_info=[
            {
                "object_store_config": {
                    "enabled": True,
                    "credentials": "credentials/s3_training.secret",
                    "bucket": "nv-cosmos-vlm",
                },
                "wdinfo": ["vlm-db-exports/source/wdinfo.json"],
                "opts": {"sampling_rate": 0.5},
                "per_dataset_keys": ["texts", "media"],
                "source": "source",
            }
        ],
    )

    normalized_info = captured["config"].dataset_info[0]
    assert isinstance(normalized_info, DatasetInfo)
    assert normalized_info.object_store_config.enabled is True
    assert normalized_info.object_store_config.credentials == "credentials/s3_training.secret"
    assert normalized_info.object_store_config.bucket == "nv-cosmos-vlm"
    assert normalized_info.wdinfo == ["vlm-db-exports/source/wdinfo.json"]
    assert normalized_info.opts == {"sampling_rate": 0.5}
    assert normalized_info.per_dataset_keys == ["texts", "media"]
    assert normalized_info.source == "source"
    assert captured["handler"] is dataset_provider.skip_known_corrupt_object_store_tar_errors
    assert captured["decoder_handler"] is dataset_provider.skip_known_corrupt_image_decoding_errors


def test_sparse_vlm_image_vqa_dataset_enables_bounded_runtime_shuffle(monkeypatch: pytest.MonkeyPatch) -> None:
    """The production flag must reach the concrete WebDataset config."""
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    captured: dict[str, Any] = {}

    class FakeDataset:
        def __init__(self, config: Any, handler: Any, decoder_handler: Any) -> None:
            del handler, decoder_handler
            captured["config"] = config

    monkeypatch.setattr(dataset_provider, "Dataset", FakeDataset)

    dataset_provider.get_sparse_vlm_image_vqa_dataset(
        config=dataset_provider.SparseDatasetConfig(
            distributor_type="no_replace",
            detshuffle=True,
            no_replace_resumable_shuffle=True,
        ),
        dataset_info=[],
    )

    assert captured["config"].detshuffle is True
    assert captured["config"].no_replace_resumable_shuffle is True


def test_sparse_vlm_image_vqa_dataset_passes_augmentation_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    captured: dict[str, Any] = {}

    def fake_create_sparse_dataset(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(dataset_provider, "_create_sparse_dataset", fake_create_sparse_dataset)

    config = dataset_provider.SparseDatasetConfig(
        min_pixels=3136,
        max_pixels=2560000,
        random_resolution=True,
        horizontal_flip=False,
    )
    dataset_provider.get_sparse_vlm_image_vqa_dataset(
        config=config,
        dataset_info=[],
        max_seq_len=8192,
    )

    to_sparse = captured["augmentations"]["to_sparse"]
    adapter = captured["augmentations"]["vlm_to_tokenizer_vqa"]
    assert adapter.reject_thinking is True
    assert adapter.strip_thinking is False
    assert to_sparse.min_pixels == 3136
    assert to_sparse.max_pixels == 2560000
    assert to_sparse.tokenizer_name == "nemotron_2b"
    assert to_sparse.random_crop is False
    assert to_sparse.random_resolution is False
    assert to_sparse.horizontal_flip is False


def test_sparse_vlm_image_vqa_dataset_passes_strip_thinking_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    captured: dict[str, Any] = {}

    def fake_create_sparse_dataset(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(dataset_provider, "_create_sparse_dataset", fake_create_sparse_dataset)

    dataset_provider.get_sparse_vlm_image_vqa_dataset(
        dataset_name="direct_vlm_source",
        dataset_info=[],
        strip_thinking=True,
    )

    adapter = captured["augmentations"]["vlm_to_tokenizer_vqa"]
    assert adapter.reject_thinking is True
    assert adapter.strip_thinking is True


def test_sparse_vlm_image_vqa_dataset_passes_reject_thinking_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    captured: dict[str, Any] = {}

    def fake_create_sparse_dataset(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(dataset_provider, "_create_sparse_dataset", fake_create_sparse_dataset)

    dataset_provider.get_sparse_vlm_image_vqa_dataset(
        dataset_name="direct_vlm_source",
        dataset_info=[],
        reject_thinking=False,
    )

    adapter = captured["augmentations"]["vlm_to_tokenizer_vqa"]
    assert adapter.reject_thinking is False
    assert adapter.strip_thinking is False


def test_sparse_vlm_image_vqa_dataset_passes_floating_number_format_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    captured: dict[str, Any] = {}

    def fake_create_sparse_dataset(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(dataset_provider, "_create_sparse_dataset", fake_create_sparse_dataset)

    dataset_provider.get_sparse_vlm_image_vqa_dataset(
        dataset_name="direct_vlm_source",
        dataset_info=[],
        floating_number_format_url_patterns=("3d_grounding_av", "extra_3d_source"),
        floating_number_decimal_places=3,
    )

    adapter = captured["augmentations"]["vlm_to_tokenizer_vqa"]
    assert adapter.floating_number_format_url_patterns == ("3d_grounding_av", "extra_3d_source")
    assert adapter.floating_number_decimal_places == 3


def test_sparse_vlm_image_vqa_dataset_passes_describe_anything_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    captured: dict[str, Any] = {}

    def fake_create_sparse_dataset(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(dataset_provider, "_create_sparse_dataset", fake_create_sparse_dataset)

    dataset_provider.get_sparse_vlm_image_vqa_dataset(
        dataset_name="direct_vlm_source",
        dataset_info=[],
        describe_anything_url_patterns=("describe-anything-dataset", "extra_som_source"),
        describe_anything_output_format="caption_one_object",
    )

    adapter = captured["augmentations"]["vlm_to_tokenizer_vqa"]
    assert adapter.describe_anything_url_patterns == ("describe-anything-dataset", "extra_som_source")
    assert adapter.describe_anything_output_format == "caption_one_object"


def test_sparse_vlm_image_vqa_dataset_passes_multi_image_budget_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    captured: dict[str, Any] = {}

    def fake_create_sparse_dataset(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(dataset_provider, "_create_sparse_dataset", fake_create_sparse_dataset)

    dataset_provider.get_sparse_vlm_image_vqa_dataset(
        dataset_name="direct_vlm_source",
        dataset_info=[],
        multi_image_total_budget_url_patterns=("cauldron_nlvr2", "multi_page_ocr"),
        multi_image_total_max_pixels=1_000_000,
        multi_image_min_pixels_per_image=4096,
        multi_image_size_factor=32,
    )

    adapter = captured["augmentations"]["vlm_to_tokenizer_vqa"]
    assert adapter.multi_image_total_budget_url_patterns == ("cauldron_nlvr2", "multi_page_ocr")
    assert adapter.multi_image_total_max_pixels == 1_000_000
    assert adapter.multi_image_min_pixels_per_image == 4096
    assert adapter.multi_image_size_factor == 32


def test_sparse_vlm_image_vqa_dataset_passes_timestamp_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import dataset_provider

    captured: dict[str, Any] = {}

    def fake_create_sparse_dataset(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(dataset_provider, "_create_sparse_dataset", fake_create_sparse_dataset)

    dataset_provider.get_sparse_vlm_image_vqa_dataset(
        dataset_name="direct_vlm_source",
        dataset_info=[],
        timestamp_url_patterns=("vcf_timeit_", "tl_activitynet"),
        timestamp_without_end_url_patterns=("tl_nexar",),
        timestamp_subject_tracking_url_patterns=("tl_plm_sav",),
        timestamp_output_format="temporal_localization_json",
        timestamp_base_output_format="temporal_localization",
        timestamp_caption_output_format="caption",
        timestamp_without_end_output_format="temporal_localization",
        timestamp_subject_tracking_output_format="temporal_location_subject",
        timestamp_format="seconds",
        timestamp_target_fps=8.0,
        timestamp_max_video_token_length=4096,
        timestamp_random_augmentation=True,
        timestamp_frame_count_random_range=[32, 48],
        timestamp_force_overlay_text=False,
    )

    adapter = captured["augmentations"]["vlm_to_tokenizer_vqa"]
    assert adapter.timestamp_url_patterns == ("vcf_timeit_", "tl_activitynet")
    assert adapter.timestamp_without_end_url_patterns == ("tl_nexar",)
    assert adapter.timestamp_subject_tracking_url_patterns == ("tl_plm_sav",)
    assert adapter.timestamp_output_format == "temporal_localization_json"
    assert adapter.timestamp_base_output_format == "temporal_localization"
    assert adapter.timestamp_caption_output_format == "caption"
    assert adapter.timestamp_without_end_output_format == "temporal_localization"
    assert adapter.timestamp_subject_tracking_output_format == "temporal_location_subject"
    assert adapter.timestamp_format == "seconds"
    assert adapter.timestamp_target_fps == 8.0
    assert adapter.timestamp_max_video_token_length == 4096
    assert adapter.timestamp_random_augmentation is True
    assert adapter.timestamp_frame_count_random_range == [32, 48]
    assert adapter.timestamp_force_overlay_text is False


def test_sparse_vlm_image_vqa_dataloader_passes_strip_thinking_policy() -> None:
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        get_sparse_vlm_image_vqa_dataloader,
    )

    dataloader_cfg = get_sparse_vlm_image_vqa_dataloader(
        dataset_name="direct_vlm_source",
        dataset_info=_make_dataset_info(),
        max_seq_len=4096,
        packed_batch_size=2,
        strip_thinking=True,
    )

    assert dataloader_cfg.dataset.strip_thinking is True
    assert dataloader_cfg.dataset.reject_thinking is True


def test_sparse_vlm_image_vqa_dataloader_passes_reject_thinking_policy() -> None:
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        get_sparse_vlm_image_vqa_dataloader,
    )

    dataloader_cfg = get_sparse_vlm_image_vqa_dataloader(
        dataset_name="direct_vlm_source",
        dataset_info=_make_dataset_info(),
        max_seq_len=4096,
        packed_batch_size=2,
        reject_thinking=False,
    )

    assert dataloader_cfg.dataset.reject_thinking is False
    assert dataloader_cfg.dataset.strip_thinking is False


def test_sparse_vlm_image_vqa_dataloader_passes_floating_number_format_policy() -> None:
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        get_sparse_vlm_image_vqa_dataloader,
    )

    dataloader_cfg = get_sparse_vlm_image_vqa_dataloader(
        dataset_name="direct_vlm_source",
        dataset_info=_make_dataset_info(),
        max_seq_len=4096,
        packed_batch_size=2,
        floating_number_format_url_patterns=("3d_grounding_av", "extra_3d_source"),
        floating_number_decimal_places=3,
    )

    assert dataloader_cfg.dataset.floating_number_format_url_patterns == ("3d_grounding_av", "extra_3d_source")
    assert dataloader_cfg.dataset.floating_number_decimal_places == 3


def test_sparse_vlm_image_vqa_dataloader_passes_describe_anything_policy() -> None:
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        get_sparse_vlm_image_vqa_dataloader,
    )

    dataloader_cfg = get_sparse_vlm_image_vqa_dataloader(
        dataset_name="direct_vlm_source",
        dataset_info=_make_dataset_info(),
        max_seq_len=4096,
        packed_batch_size=2,
        describe_anything_url_patterns=("describe-anything-dataset", "extra_som_source"),
        describe_anything_output_format="caption_one_object",
    )

    assert dataloader_cfg.dataset.describe_anything_url_patterns == ("describe-anything-dataset", "extra_som_source")
    assert dataloader_cfg.dataset.describe_anything_output_format == "caption_one_object"


def test_sparse_vlm_image_vqa_dataloader_passes_multi_image_budget_policy() -> None:
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        get_sparse_vlm_image_vqa_dataloader,
    )

    dataloader_cfg = get_sparse_vlm_image_vqa_dataloader(
        dataset_name="direct_vlm_source",
        dataset_info=_make_dataset_info(),
        max_seq_len=4096,
        packed_batch_size=2,
        multi_image_total_budget_url_patterns=("cauldron_nlvr2", "multi_page_ocr"),
        multi_image_total_max_pixels=1_000_000,
        multi_image_min_pixels_per_image=4096,
        multi_image_size_factor=32,
    )

    assert dataloader_cfg.dataset.multi_image_total_budget_url_patterns == ("cauldron_nlvr2", "multi_page_ocr")
    assert dataloader_cfg.dataset.multi_image_total_max_pixels == 1_000_000
    assert dataloader_cfg.dataset.multi_image_min_pixels_per_image == 4096
    assert dataloader_cfg.dataset.multi_image_size_factor == 32


def test_sparse_vlm_image_vqa_dataloader_passes_timestamp_policy() -> None:
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        get_sparse_vlm_image_vqa_dataloader,
    )

    dataloader_cfg = get_sparse_vlm_image_vqa_dataloader(
        dataset_name="direct_vlm_source",
        dataset_info=_make_dataset_info(),
        max_seq_len=4096,
        packed_batch_size=2,
        timestamp_url_patterns=("vcf_timeit_", "tl_activitynet"),
        timestamp_without_end_url_patterns=("tl_nexar",),
        timestamp_subject_tracking_url_patterns=("tl_plm_sav",),
        timestamp_output_format="temporal_localization_json",
        timestamp_base_output_format="temporal_localization",
        timestamp_caption_output_format="caption",
        timestamp_without_end_output_format="temporal_localization",
        timestamp_subject_tracking_output_format="temporal_location_subject",
        timestamp_format="seconds",
        timestamp_target_fps=8.0,
        timestamp_max_video_token_length=4096,
        timestamp_random_augmentation=True,
        timestamp_frame_count_random_range=[32, 48],
        timestamp_force_overlay_text=False,
    )

    assert dataloader_cfg.dataset.timestamp_url_patterns == ("vcf_timeit_", "tl_activitynet")
    assert dataloader_cfg.dataset.timestamp_without_end_url_patterns == ("tl_nexar",)
    assert dataloader_cfg.dataset.timestamp_subject_tracking_url_patterns == ("tl_plm_sav",)
    assert dataloader_cfg.dataset.timestamp_output_format == "temporal_localization_json"
    assert dataloader_cfg.dataset.timestamp_base_output_format == "temporal_localization"
    assert dataloader_cfg.dataset.timestamp_caption_output_format == "caption"
    assert dataloader_cfg.dataset.timestamp_without_end_output_format == "temporal_localization"
    assert dataloader_cfg.dataset.timestamp_subject_tracking_output_format == "temporal_location_subject"
    assert dataloader_cfg.dataset.timestamp_format == "seconds"
    assert dataloader_cfg.dataset.timestamp_target_fps == 8.0
    assert dataloader_cfg.dataset.timestamp_max_video_token_length == 4096
    assert dataloader_cfg.dataset.timestamp_random_augmentation is True
    assert dataloader_cfg.dataset.timestamp_frame_count_random_range == [32, 48]
    assert dataloader_cfg.dataset.timestamp_force_overlay_text is False

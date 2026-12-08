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

"""Shared helpers for reusing GA midtraining dataloaders in distillation configs."""

import copy
from typing import Any

GA_AUDIO_VIDEO_DATASET_NAME_PARTS = ("midtraining_audio",)
GA_VIDEO_ONLY_DROPPED_DATASET_NAME_PARTS = ("midtraining_audio", "highquality_audio")
GA_AV_CAMERA_ACTION_FAMILY_PREFIXES = ("camera_", "av_")

_UNSET: object = object()


def make_ga_midtraining_dataloader(
    source_dataloader: Any,
    *,
    include_actions: bool = True,
    include_images: bool = False,
    include_video_transfer: bool = False,
    include_driving_transfer: bool = False,
    include_other_modalities: bool = True,
    video_resolutions: tuple[str, ...] | None = None,
    dropped_video_dataset_name_parts: tuple[str, ...] = GA_AUDIO_VIDEO_DATASET_NAME_PARTS,
    dropped_video_object_stores: tuple[str, ...] = (),
    action_family_prefixes: tuple[str, ...] | None = None,
    action_dataset_mode: str | None = None,
    max_sequence_length: Any = _UNSET,
    max_samples_per_batch: Any = _UNSET,
    drop_audio_fields: bool = False,
) -> Any:
    """Copy a GA dataloader and keep only the requested modality streams."""
    dataloader = copy.deepcopy(source_dataloader)
    dataloaders = {}
    for key, entry in dataloader["dataloaders"].items():
        if not _should_keep_dataloader_key(
            key,
            include_actions=include_actions,
            include_images=include_images,
            include_video_transfer=include_video_transfer,
            include_driving_transfer=include_driving_transfer,
            include_other_modalities=include_other_modalities,
            video_resolutions=video_resolutions,
        ):
            continue

        entry = copy.deepcopy(entry)
        if key.startswith("video_"):
            _drop_video_datasets(entry, dropped_video_dataset_name_parts, dropped_video_object_stores)
            if not entry["dataloader"]["dataset"]["datasets"]:
                continue
        dataloaders[key] = entry

    dataloader["dataloaders"] = dataloaders
    _filter_action_families(dataloader["dataloaders"], action_family_prefixes)
    _set_action_dataset_mode(dataloader["dataloaders"], action_dataset_mode)
    _sync_lookahead_limits(dataloader)

    if max_sequence_length is not _UNSET:
        dataloader["max_sequence_length"] = max_sequence_length
    if max_samples_per_batch is not _UNSET:
        dataloader["max_samples_per_batch"] = max_samples_per_batch
    if drop_audio_fields:
        _drop_omegaconf_keys(dataloader, ("sound_latent_fps", "audio_sample_rate"))

    return dataloader


def make_ga_video_only_midtraining_dataloader(
    source_dataloader: Any,
    *,
    video_resolutions: tuple[str, ...] | None = None,
    dropped_video_dataset_name_parts: tuple[str, ...] = GA_VIDEO_ONLY_DROPPED_DATASET_NAME_PARTS,
    dropped_video_object_stores: tuple[str, ...] = (),
) -> Any:
    """Copy a GA dataloader and keep only non-audio video streams."""
    return make_ga_midtraining_dataloader(
        source_dataloader,
        include_actions=False,
        include_images=False,
        include_video_transfer=False,
        include_driving_transfer=False,
        include_other_modalities=False,
        video_resolutions=video_resolutions,
        dropped_video_dataset_name_parts=dropped_video_dataset_name_parts,
        dropped_video_object_stores=dropped_video_object_stores,
        drop_audio_fields=True,
    )


def sync_ga_dataloader_lookahead_limits(dataloader: Any) -> None:
    """Drop lookahead limits for dataloaders that were removed or renamed."""
    _sync_lookahead_limits(dataloader)


def _should_keep_dataloader_key(
    key: str,
    *,
    include_actions: bool,
    include_images: bool,
    include_video_transfer: bool,
    include_driving_transfer: bool,
    include_other_modalities: bool,
    video_resolutions: tuple[str, ...] | None,
) -> bool:
    if key == "images":
        return include_images
    if key.startswith("action_data"):
        return include_actions
    if key.startswith("video_transfer_"):
        return include_video_transfer
    if key.startswith("driving_transfer_"):
        return include_driving_transfer
    if key.startswith("video_"):
        return video_resolutions is None or key in {f"video_{resolution}" for resolution in video_resolutions}
    return include_other_modalities


def _drop_video_datasets(
    entry: Any,
    dropped_name_parts: tuple[str, ...],
    dropped_object_stores: tuple[str, ...],
) -> None:
    if not dropped_name_parts and not dropped_object_stores:
        return

    datasets = entry["dataloader"]["dataset"]["datasets"]
    entry["dataloader"]["dataset"]["datasets"] = [
        dataset_entry
        for dataset_entry in datasets
        if not _should_drop_video_dataset(dataset_entry, dropped_name_parts, dropped_object_stores)
    ]


def _should_drop_video_dataset(
    dataset_entry: Any,
    dropped_name_parts: tuple[str, ...],
    dropped_object_stores: tuple[str, ...],
) -> bool:
    dataset_config = dataset_entry.get("dataset", {})
    names = [
        str(dataset_entry.get("name", "")),
        str(dataset_config.get("dataset_name", "")) if hasattr(dataset_config, "get") else "",
    ]
    if any(part in name for name in names for part in dropped_name_parts):
        return True

    object_store = str(dataset_config.get("object_store", "")) if hasattr(dataset_config, "get") else ""
    return object_store in dropped_object_stores


def _filter_action_families(dataloaders: dict[str, Any], allowed_prefixes: tuple[str, ...] | None) -> None:
    if allowed_prefixes is None or "action_data" not in dataloaders:
        return

    action_dataloader = dataloaders["action_data"]["dataloader"]
    action_dataset = action_dataloader["dataset"]
    action_dataset["list_of_datasets"] = [
        dataset_entry
        for dataset_entry in action_dataset["list_of_datasets"]
        if str(dataset_entry.get("name", "")).startswith(allowed_prefixes)
    ]
    if not action_dataset["list_of_datasets"]:
        raise ValueError(f"No GA action datasets matched prefixes {allowed_prefixes}")

    per_family_overrides = action_dataloader.get("per_family_overrides")
    if per_family_overrides is not None:
        action_dataloader["per_family_overrides"] = {
            name: value for name, value in per_family_overrides.items() if name.startswith(allowed_prefixes)
        }


def _set_action_dataset_mode(dataloaders: dict[str, Any], mode: str | None) -> None:
    if mode is None or "action_data" not in dataloaders:
        return

    action_dataset = dataloaders["action_data"]["dataloader"]["dataset"]
    for dataset_entry in action_dataset["list_of_datasets"]:
        dataset_entry["dataset"]["mode"] = mode


def _drop_omegaconf_keys(config: Any, keys: tuple[str, ...]) -> None:
    """Remove OmegaConf keys without resolving interpolated values."""
    for key in keys:
        if key in config:
            del config[key]


def _sync_lookahead_limits(dataloader: Any) -> None:
    dataloaders = dataloader["dataloaders"]
    dataloader["lookahead_limits"] = {
        key: value for key, value in dataloader.get("lookahead_limits", {}).items() if key in dataloaders
    }

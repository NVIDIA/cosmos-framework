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

"""Lazy dataset sample iterators for map-style and iterable-style datasets."""

import itertools
import json
from collections.abc import Iterable, Iterator
from typing import Any, Callable

import torch
from loguru import logger
from torch.utils.data import Dataset, IterableDataset
from torch.utils.data.dataloader import default_collate

from cosmos_framework.data.generator.processors.image_resize import get_vision_data_resolution
from cosmos_framework.datasets.generator.action.unified_dataset import prepare_action_sample_for_schema
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, OmniSampleOverrides

Sample = tuple[OmniSampleOverrides, dict[str, Any]]


def set_dataset_mode(dataset: Any, mode: str) -> None:
    """Propagate *mode* through wrapper layers to the underlying dataset(s) (legacy ``scripts/dataset_utils.py``)."""
    if hasattr(dataset, "_datasets"):
        for entry in dataset._datasets:
            if isinstance(entry, dict):
                ds = entry.get("dataset")
            elif isinstance(entry, (list, tuple)):
                ds = entry[1] if len(entry) >= 2 else None
            else:
                ds = entry
            if ds is not None:
                set_dataset_mode(ds, mode)
    if hasattr(dataset, "datasets") and isinstance(dataset.datasets, dict):
        for ds in dataset.datasets.values():
            set_dataset_mode(ds, mode)
    if hasattr(dataset, "dataset"):
        set_dataset_mode(dataset.dataset, mode)
    if hasattr(dataset, "mode"):
        dataset.mode = mode
    if hasattr(dataset, "_mode"):
        dataset._mode = mode


def _collate_sample(sample: dict) -> dict:
    """Collate a single sample dict, adding a batch dim to tensors."""
    result: dict[str, Any] = {}
    for key, val in sample.items():
        if isinstance(val, torch.Tensor):
            result[key] = val.unsqueeze(0)
        elif key == "ai_caption" and isinstance(val, list):
            result[key] = [val]
        else:
            try:
                result[key] = default_collate([val])
            except TypeError:
                result[key] = [val]
    return result


def _normalize_caption(raw_sample: dict) -> str:
    """Normalize captions in-place and return string-valued sample metadata.

    JSON-dict captions (from ``ActionPromptJsonFormatter``) are serialized
    so collation, batch merging, and the model input treat them identically
    to plain-text captions, matching the training side's
    ``TextTokenizerTransform``.

    Per-camera captions retain their ordered list for model input, with JSON used only for metadata.

    Raises:
        TypeError: If a caption is neither a string nor a dictionary.
        ValueError: If a per-camera caption list is empty.
    """
    caption = raw_sample.get("ai_caption", "")
    if isinstance(caption, dict):
        caption = json.dumps(caption)
        raw_sample["ai_caption"] = caption
    elif isinstance(caption, list):
        if not caption:
            raise ValueError("Per-view ai_caption must contain at least one caption")
        normalized = []
        for value in caption:
            if isinstance(value, dict):
                normalized.append(json.dumps(value))
            elif isinstance(value, str):
                normalized.append(value)
            else:
                raise TypeError("Per-view ai_caption entries must be str or dict")
        raw_sample["ai_caption"] = normalized
        return json.dumps(normalized)
    elif not isinstance(caption, str):
        raise TypeError(f"ai_caption must be str or dict, got {type(caption).__name__}")
    return caption


class _BaseSamples(Iterable[Sample]):
    """Base iterator yielding ``(OmniSampleOverrides, data_batch)`` pairs.

    Iterates over every (mode, sample_id) combination, applying an optional
    transform to each raw item. Subclasses implement ``__iter__`` for
    map-style and iterable-style datasets respectively.
    """

    def __init__(
        self,
        dataset: Dataset | IterableDataset,
        modes: list[str],  # model modes to iterate (e.g. ["joint", "forward_dynamics", etc.])
        sample_ids: list[int],  # indices into dataset to yield
        transform: Callable | None,  # UVA transform pipeline applied per item, or None
        resolution: str | None,  # global resolution override; inferred from video shape if None
        dataset_name: str,  # name of the dataset"
        sample_overrides_data: dict[str, Any] | None = None,  # additional overrides to apply to every sample
        action_schema: str
        | None = None,  # None: the bound sample transform's owner decides (ActionUnifiedIterableDataset)
        mode_sample_limits: dict[str, int] | None = None,
        policy_num_steps: int = 10,
    ) -> None:
        self._dataset = dataset
        self._modes = modes
        self._sample_ids = sample_ids
        self._transform = transform
        self._resolution = resolution
        self._dataset_name = dataset_name
        self._sample_overrides_data = sample_overrides_data
        self._action_schema = action_schema
        self._policy_num_steps = policy_num_steps
        self._mode_sample_limits = dict(mode_sample_limits or {})
        if any(mode not in modes for mode in self._mode_sample_limits):
            raise ValueError("mode_sample_limits contains an unselected mode")
        if any(limit < 0 for limit in self._mode_sample_limits.values()):
            raise ValueError("mode_sample_limits must be nonnegative")

    @property
    def action_schema(self) -> str:
        """The action schema the sample is prepared for: the explicit argument, else the bound sample transform's owner's
        (``ActionUnifiedIterableDataset.transform_sample`` forwards precomputed schema values and expects the caller to have
        prepared them with its own schema), else ``"native"``."""
        if self._action_schema is not None:
            return self._action_schema
        owner = getattr(self._transform, "__self__", None)
        schema = getattr(owner, "action_schema", None) or getattr(owner, "_action_schema", None)
        return str(schema) if schema else "native"

    def __len__(self) -> int:
        return sum(len(self._ids_for_mode(mode)) for mode in self._modes)

    def _ids_for_mode(self, mode: str) -> list[int]:
        """Take a mode's quota from the same source cohort, before any replica sharding."""
        limit = self._mode_sample_limits.get(mode)
        return self._sample_ids if limit is None else self._sample_ids[:limit]

    def _make_sample_from_raw(self, raw_sample: Any, sample_idx: int, mode: str) -> Sample:
        """Apply transform, collate, and wrap a raw dataset item into a ``Sample``."""
        sample = raw_sample
        resolution = self._resolution
        if resolution is None:
            video = sample.get("video")
            if video is not None:
                resolution = get_vision_data_resolution(video.shape[-2:])

        if self._transform is not None:
            is_action_sample = "action" in sample and sample["action"] is not None
            if is_action_sample:
                get_action_normalizer = getattr(self._dataset, "get_action_normalizer", None)
                if not callable(get_action_normalizer):
                    raise TypeError(
                        f"{type(self._dataset).__name__} emitted an action sample but does not implement "
                        "get_action_normalizer(sample)."
                    )
                action_normalizer = get_action_normalizer(sample)
                (
                    sample,
                    action_normalizer,
                    action_valid_mask,
                    normalized_action,
                    history_normalized_action,
                    action_codec,
                ) = prepare_action_sample_for_schema(
                    sample,
                    action_schema=self.action_schema,
                    action_normalizer=action_normalizer,
                    dataset=self._dataset,
                )
                sample = self._transform(
                    sample,
                    resolution=resolution,
                    action_normalizer=action_normalizer,
                    action_valid_mask=action_valid_mask,
                    normalized_action=normalized_action,
                    history_normalized_action=history_normalized_action,
                    action_codec=action_codec,
                )
            else:
                sample = self._transform(sample, resolution=resolution)
        prompt = _normalize_caption(sample)
        sample_data = _collate_sample(sample)

        sample_name = f"{self._dataset_name}/{mode}/{sample_idx}" if self._dataset_name else f"{mode}/{sample_idx}"
        sample_args = OmniSampleOverrides(
            name=sample_name,
            model_mode=ModelMode(mode),
            prompt=prompt,
            resolution=resolution,  # type: ignore
            raw_action_dim=sample_data.get("raw_action_dim", [None])[0],
        )
        # Apply any additional sample overrides specified in the setup config (e.g. num_steps, guidance, etc.)
        sample_args = sample_args.model_copy(update=self._sample_overrides_data)
        if mode == "policy":
            sample_args.num_steps = self._policy_num_steps
        return sample_args, sample_data


class MapDatasetSamples(_BaseSamples):
    """Iterator for map-style datasets (``Dataset``), accessed via ``__getitem__``.

    Iterates modes in order, indexing each sample directly by its — enabling
    random access.
    """

    def __iter__(self) -> Iterator[Sample]:
        for mode in self._modes:
            set_dataset_mode(self._dataset, mode)
            for sample_idx in self._ids_for_mode(mode):
                raw_sample = self._dataset[sample_idx]  # type: ignore[index]
                yield self._make_sample_from_raw(raw_sample, sample_idx, mode)

    def get_sample(self, sample_idx: int, mode: str | None = None) -> Sample:
        """Build a single ``Sample`` for one indexed map-style dataset item."""

        resolved_mode = mode if mode is not None else self._modes[0]
        set_dataset_mode(self._dataset, resolved_mode)
        raw_sample = self._dataset[sample_idx]  # type: ignore[index]
        return self._make_sample_from_raw(raw_sample, sample_idx, resolved_mode)


class IterableDatasetSamples(_BaseSamples):
    """Iterator for iterable-style datasets (``IterableDataset``), accessed via ``__iter__``.

    Since random access is unavailable, advances the underlying iterator using
    ``islice`` to reach each target sample index in order — requires
    ``sample_ids`` to be sorted ascending.
    """

    def __iter__(self) -> Iterator[Sample]:
        for mode in self._modes:
            set_dataset_mode(self._dataset, mode)
            dataset = iter(getattr(self._dataset, "dataset", self._dataset))
            cur_ix = 0
            for sample_idx in sorted(self._ids_for_mode(mode)):
                try:
                    raw_sample = next(itertools.islice(dataset, sample_idx - cur_ix, None))
                except StopIteration:
                    # Dataset exhausted early (inaccurate __len__); move on to next mode.
                    logger.warning(
                        f"Dataset {self._dataset_name!r} exhausted early while iterating mode={mode!r}: "
                        f"tried to reach sample_idx={sample_idx}, expected __len__={len(self._dataset)}. "  # type: ignore[arg-type]
                        "Moving on to next mode."
                    )
                    break
                cur_ix = sample_idx + 1
                yield self._make_sample_from_raw(raw_sample, sample_idx, mode)


DatasetSamples = MapDatasetSamples | IterableDatasetSamples

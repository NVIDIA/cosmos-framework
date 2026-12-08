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

"""Map-style PyTorch datasets that never resolve remote storage."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from cosmos_framework.datasets.generator.local_simulation.core import (
    FORMAT_VERSION,
    decode_config,
    local_path,
    sample_seed,
)


def load_bundle_tokenizer(directory: str) -> Any:
    """Load the production Qwen tokenizer without HF or Cosmos cache access."""
    from transformers import Qwen2Tokenizer

    from cosmos_framework.data.reasoner.processors.factory import LLMTokenizerProcessor

    return LLMTokenizerProcessor(Qwen2Tokenizer.from_pretrained(directory, local_files_only=True))


def tokenizer_config(root: Path) -> dict[str, Any]:
    return {
        "_target_": load_bundle_tokenizer,
        "directory": str(root / "resources" / "tokenizer"),
    }


def _model_constructors(model: str) -> dict[str, type[Any]]:
    """Keep the production constructor set in code, never in bundle metadata."""
    classes: list[type[Any]]
    if model == "transfer":
        classes = []
    else:
        raise ValueError(f"Unsupported local simulation model: {model!r}")
    return {f"{target.__module__}.{target.__qualname__}": target for target in classes}


def resolve_bundle_paths(value: Any, root: Path) -> Any:
    if isinstance(value, str) and value.startswith("bundle://"):
        return str(local_path(root, value.removeprefix("bundle://")))
    if isinstance(value, list):
        return [resolve_bundle_paths(item, root) for item in value]
    if isinstance(value, tuple):
        return tuple(resolve_bundle_paths(item, root) for item in value)
    if isinstance(value, dict):
        return {key: resolve_bundle_paths(item, root) for key, item in value.items()}
    return value


class SampleRejectedError(ValueError):
    """A production guard rejected this stochastic augmentation draw."""


class LocalSimulationDataset(Dataset[dict[str, Any]]):
    """Read one encoded bundle entry, then apply fresh production transforms.

    Call ``set_epoch`` before constructing workers for each epoch. Sample RNGs
    depend on seed, epoch, and index, independent of DataLoader worker count.
    Missing assets fail immediately; no source URI is opened by this class.
    """

    root: Path
    manifest: dict[str, Any]
    records: list[dict[str, Any]]
    seed: int
    epoch: int
    _pid: int | None
    _pipelines: dict[str, Any]

    def __init__(
        self,
        bundle_path: str | Path,
        seed: int = 42,
        *,
        allow_incomplete: bool = False,
        model: str | None = None,
        stratum: str | None = None,
        transform_overrides: dict[str, Any] | None = None,
        max_num_frames: int | None = None,
    ) -> None:
        self.root = Path(bundle_path).expanduser().resolve()
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError("Unsupported local simulation bundle version.")
        if not allow_incomplete and self.manifest.get("complete") is not True:
            raise ValueError("Bundle export has not completed validation.")
        self.records = json.loads((self.root / "samples.json").read_text())
        if len(self.records) != self.manifest["sample_count"]:
            raise ValueError("Sample count does not match bundle manifest.")
        if model is not None and self.manifest["model"] != model:
            raise ValueError(f"Expected a {model} bundle, got {self.manifest['model']}.")
        if stratum is not None:
            self.records = [record for record in self.records if record["stratum"] == stratum]
            if not self.records:
                raise ValueError(f"Bundle has no samples for stratum {stratum}.")
        if seed < 0:
            raise ValueError("seed must be nonnegative.")
        self.seed = seed
        # Recipe-level data policy (e.g. a stage's caption dropout) applied over every stratum's transforms.
        self.transform_overrides = dict(transform_overrides or {})
        if max_num_frames is not None and (max_num_frames < 5 or (max_num_frames - 1) % 4):
            raise ValueError("max_num_frames must be at least five and of the form 1+4n.")
        self.max_num_frames = max_num_frames
        self.epoch = 0
        self._pid = None
        self._pipelines = {}

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_pid"] = None
        state["_pipelines"] = {}
        return state

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative.")
        self.epoch = epoch

    def _pipeline(self, stratum: str) -> Any:
        if self._pid != os.getpid():
            self._pipelines = {}
            self._pid = os.getpid()
        if stratum in self._pipelines:
            return self._pipelines[stratum]
        model = self.manifest["model"]
        captured = copy.deepcopy(self.manifest["transforms"][stratum])
        unknown = set(self.transform_overrides) - set(captured)
        if unknown:
            raise ValueError(f"Transform overrides name fields the bundle does not define: {sorted(unknown)}")
        captured.update(copy.deepcopy(self.transform_overrides))
        captured.pop("tokenizer_config", None)
        # The offline pipeline type is selected in code, not by this descriptor.
        captured.pop("_target_", None)
        config = decode_config(resolve_bundle_paths(captured, self.root), constructors=_model_constructors(model))
        config["tokenizer_config"] = tokenizer_config(self.root)
        pipeline: Any
        if model == "transfer":
            from cosmos_framework.datasets.generator.indexed_transfer_webdataset_loader import (
                IndexedTransferWebDataset,
            )

            # The shared pipeline needs only these data policy attributes. Its
            # normal constructor resolves an S3 index, which is export-only.
            pipeline = object.__new__(IndexedTransferWebDataset)
            for key, value in config.items():
                setattr(pipeline, key, value)
            pipeline._augmentors = {}
            pipeline._shared_augmentors = {}
        else:
            raise ValueError(f"Unsupported local simulation model: {model!r}")
        self._pipelines[stratum] = pipeline
        return pipeline

    def materialize(self, record: dict[str, Any], draw_seed: int) -> dict[str, Any]:
        """Apply the model's production transforms to one captured local record."""
        from cosmos_framework.datasets.generator.lance.sample_rng import isolated_sample_rng

        pipeline = self._pipeline(record["stratum"])
        with isolated_sample_rng(draw_seed):
            if self.manifest["model"] == "transfer":
                import random

                from cosmos_framework.datasets.generator.indexed_transfer_webdataset_loader import (
                    _source_draw_seed,
                    transfer_sample_from_payloads,
                )

                available = list(record["assets"])
                modalities = [
                    name for name in pipeline.modality_weights if name in {"edge", "blur"} or name in available
                ]
                modality = random.Random(_source_draw_seed(draw_seed, "control")).choices(
                    modalities, weights=[pipeline.modality_weights[name] for name in modalities], k=1
                )[0]
                rgb = local_path(self.root, record["assets"]["rgb"]).read_bytes()
                control = (
                    local_path(self.root, record["assets"][modality]).read_bytes() if modality in available else None
                )
                raw = transfer_sample_from_payloads(
                    record["entry"], pipeline.caption_key, pipeline.dataset_name, modality, rgb, control
                )
                bucket = int(record["stratum"])
                if self.max_num_frames is not None:
                    bucket = min(bucket, 1 + (self.max_num_frames - 1) // 4)
                sample = pipeline._augment_sample(raw, bucket, draw_seed)
            else:
                raise ValueError(f"Unsupported local simulation model: {self.manifest['model']!r}")
        if sample is None:
            raise SampleRejectedError(f"Production transforms rejected local record {record['identity']}")
        sample["local_sample_id"] = record["identity"]
        sample["local_epoch"] = self.epoch
        return sample

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        sample, _ = self.materialize_index(self.records[index], index)
        return sample

    def materialize_index(self, record: dict[str, Any], index: int) -> tuple[dict[str, Any], int]:
        """Retry dropped windows, retaining the production conditional draw distribution."""
        seed = sample_seed(self.seed, self.epoch, index)
        for attempt in range(32):
            draw_seed = seed if attempt == 0 else sample_seed(seed, self.epoch, attempt)
            try:
                return self.materialize(record, draw_seed), draw_seed
            except SampleRejectedError:
                continue
        raise SampleRejectedError(f"Production guards rejected 32 draws of local record {record['identity']}")

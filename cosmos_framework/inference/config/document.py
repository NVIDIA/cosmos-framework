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

"""Read explicit inference values without composing or importing training targets."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf

from cosmos_framework.configs.core.config import CuDNNConfig, JobConfig
from cosmos_framework.configs.core.serialization import fix_config_dict
from cosmos_framework.contracts.inference import InferenceConfigView

INFERENCE_CONFIG_FORMAT = "cosmos3.inference"
INFERENCE_CONFIG_VERSION = 1
_VIEW_KEYS = ("model", "cudnn_deterministic", "cudnn_benchmark", "job_name")
_OPTIONAL_VIEW_KEYS = ("per_view_captions",)
_RUNTIME_OVERRIDE_ALIASES = {
    "trainer.cudnn.deterministic": "cudnn_deterministic",
    "trainer.cudnn.benchmark": "cudnn_benchmark",
    "job.name": "job_name",
}


def read_config_document(path: Path) -> dict[str, Any]:
    """Read a JSON/YAML document as data, with the original metadata repair for unversioned input."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        value = json.loads(path.read_text())
    elif suffix in {".yaml", ".yml"}:
        value = yaml.safe_load(path.read_text())
    else:
        raise ValueError(f"Unsupported configuration extension: {path.suffix}")
    if not isinstance(value, dict):
        raise ValueError("An inference configuration must be a mapping")
    return _normalize_document(value)


def is_legacy_config_document(document: Mapping[str, Any]) -> bool:
    """Identify full configuration documents that require the original exporter."""
    return document.get("format") != INFERENCE_CONFIG_FORMAT and "_type" in _normalize_document(document)


def _primitive_document(value: Any, *, resolve: bool = True) -> dict[str, Any]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=resolve, throw_on_missing=resolve)
    if not isinstance(value, dict):
        raise ValueError("An inference configuration must be a mapping")
    return deepcopy(value)


def _normalize_document(document: Mapping[str, Any] | DictConfig) -> dict[str, Any]:
    data = _primitive_document(document, resolve=False)
    if data.get("format") != INFERENCE_CONFIG_FORMAT:
        data = fix_config_dict(data, add_defaults=False)
    return data


def make_inference_document(view: InferenceConfigView, *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Wrap a view in the versioned inference document, validated on the way out."""
    document = {"format": INFERENCE_CONFIG_FORMAT, "version": INFERENCE_CONFIG_VERSION, **deepcopy(view)}
    if metadata is not None:
        document["_metadata"] = deepcopy(metadata)
    project_inference_config_document(document)
    return document


def project_inference_config_document(
    document: dict[str, Any] | DictConfig, *, overrides: list[str] | None = None
) -> InferenceConfigView:
    """Validate an exported document or a published model document and project the inference view."""
    data = _normalize_document(document)
    if is_legacy_config_document(data):
        raise ValueError("Export this legacy configuration in its original environment before inference loading")
    format_name = data.get("format")
    if format_name is not None and format_name != INFERENCE_CONFIG_FORMAT:
        raise ValueError(f"Unsupported inference configuration format: {format_name!r}")
    exported = format_name == INFERENCE_CONFIG_FORMAT
    if exported:
        if type(data.get("version")) is not int or data["version"] != INFERENCE_CONFIG_VERSION:
            raise ValueError(f"Unsupported inference configuration version: {data.get('version')!r}")
        missing = [key for key in _VIEW_KEYS if key not in data]
        if missing:
            raise ValueError(f"Incomplete exported inference configuration: {', '.join(missing)}")
        extra = set(data) - {*_VIEW_KEYS, *_OPTIONAL_VIEW_KEYS, "format", "version", "_metadata"}
        if extra:
            raise ValueError(f"Unexpected inference configuration fields: {sorted(extra)}")
    else:
        if "model" not in data:
            raise ValueError("Expected an exported inference configuration or a document containing model")
        for source, target in _RUNTIME_OVERRIDE_ALIASES.items():
            node = data
            for part in source.split("."):
                if not isinstance(node, dict) or part not in node:
                    break
                node = node[part]
            else:
                data.setdefault(target, f"${{{source}}}")
        cudnn = CuDNNConfig()
        data.setdefault("cudnn_deterministic", cudnn.deterministic)
        data.setdefault("cudnn_benchmark", cudnn.benchmark)
        data.setdefault("job_name", JobConfig().name)
    config = OmegaConf.create(data)
    if overrides:
        effective_overrides = []
        for override in overrides:
            key, separator, value = override.partition("=")
            if exported:
                if not separator:
                    raise ValueError(f"Expected an explicit inference override key=value, got {override!r}")
                key = _RUNTIME_OVERRIDE_ALIASES.get(key, key)
                if key.split(".", 1)[0] not in (*_VIEW_KEYS, *_OPTIONAL_VIEW_KEYS):
                    raise ValueError(
                        f"Override {key!r} requires legacy configuration composition; "
                        "apply it to the MODULE/experiment export before loading the inference document"
                    )
                effective_overrides.append(f"{key}={value}")
            else:
                effective_overrides.append(override)
                if separator and key in _RUNTIME_OVERRIDE_ALIASES:
                    effective_overrides.append(f"{_RUNTIME_OVERRIDE_ALIASES[key]}={value}")
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(effective_overrides))
    values = {
        key: OmegaConf.to_container(config[key], resolve=True, throw_on_missing=True)
        if OmegaConf.is_config(config[key])
        else config[key]
        for key in _VIEW_KEYS
    }
    for key in _OPTIONAL_VIEW_KEYS:
        if key in config:
            if type(config[key]) is not bool:
                raise ValueError(f"{key} must be a boolean")
            values[key] = config[key]
    if not isinstance(values["model"], dict):
        raise ValueError("model must be a configuration mapping")
    for key in ("cudnn_deterministic", "cudnn_benchmark"):
        if type(values[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if not isinstance(values["job_name"], str):
        raise ValueError("job_name must be a string")
    return InferenceConfigView(**values)


def structure_inference_model(model: dict[str, Any]) -> DictConfig:
    """Expose explicit model values as a resolved ``DictConfig`` without importing executable targets."""
    config = OmegaConf.create(deepcopy(model))
    OmegaConf.resolve(config)
    return config


def unstructure_inference_model(model: DictConfig | dict[str, Any]) -> dict[str, Any]:
    """Return the same explicit values as plain data."""
    return _primitive_document(model)

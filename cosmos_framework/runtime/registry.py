# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Explicit model-family metadata registration, without runtime instance ownership."""

from typing import Any

from torch import nn

_MODEL_MANIFESTS: dict[type[nn.Module], dict[str, Any]] = {}


def register_model_family(manifest: dict[str, Any]) -> None:
    model_class = manifest["model_class"]
    if model_class in _MODEL_MANIFESTS:
        if _MODEL_MANIFESTS[model_class] is manifest:
            return
        raise ValueError(f"Model family already registered: {model_class}")
    _MODEL_MANIFESTS[model_class] = manifest


def get_model_manifest(model_class: type[nn.Module]) -> dict[str, Any]:
    return _MODEL_MANIFESTS[model_class]

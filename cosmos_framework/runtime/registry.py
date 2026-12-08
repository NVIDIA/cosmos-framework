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

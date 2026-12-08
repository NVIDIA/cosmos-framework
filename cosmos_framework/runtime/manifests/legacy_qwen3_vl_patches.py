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

from __future__ import annotations

import importlib

import transformers
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

from cosmos_framework.model.reasoner.legacy_qwen3_vl_adapters import _make_legacy_qwen3_vl_forward
from cosmos_framework.runtime.logging import log

_EXPECTED_TRANSFORMERS_VERSION = "4.57.1"


def patch_qwen3_vl_forward(model):
    """Monkey-patch a ``Qwen3VLModel`` **instance's** forward:
       **Single visual forward per batch**: Under FSDP, every rank must call
       ``self.visual(...)`` the same number of times each forward step so that
       collective all-gather operations stay in sync. Image and video inputs are
       encoded together in one visual call. When a batch contains only text, a
       lightweight dummy image (16x16 zeros) is pushed through the full ViT ->
       merger -> deepstack pipeline, then outputs are sliced to ``[0:0]`` so
       they carry ``grad_fn`` but contribute no features.
    Args:
        model: The ``Qwen3VLModel`` instance (i.e. ``model.model.model`` when
            the outer model is ``HFModel``).
    """
    if transformers.__version__ != _EXPECTED_TRANSFORMERS_VERSION:
        raise ValueError(f"monkey patching transformers version {transformers.__version__} is not supported")

    if not isinstance(model, Qwen3VLModel):
        raise ValueError(f"Trying to monkey patch a model that is not a Qwen3VLModel instance: {type(model)}")

    # Resolve the output dataclass from the actual runtime module
    model_module = importlib.import_module(type(model).__module__)
    Qwen3VLModelOutputWithPast = getattr(model_module, "Qwen3VLModelOutputWithPast")

    patched_forward = _make_legacy_qwen3_vl_forward(Qwen3VLModelOutputWithPast)

    # Replace the forward method
    model.forward = patched_forward.__get__(model, type(model))
    log.critical(f"Patched {type(model).__name__} instance forward with one visual call per forward")

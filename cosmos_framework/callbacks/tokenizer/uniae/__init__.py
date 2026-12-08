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

"""Public API for tokenizer training callbacks."""

from __future__ import annotations

import sys
import types

from cosmos_framework.callbacks.tokenizer.uniae import common as _common
from cosmos_framework.callbacks.tokenizer.uniae import dataloader_state as _dataloader_state
from cosmos_framework.callbacks.tokenizer.uniae import efficiency as _efficiency
from cosmos_framework.callbacks.tokenizer.uniae import metrics as _metrics
from cosmos_framework.callbacks.tokenizer.uniae import optim as _optim
from cosmos_framework.callbacks.tokenizer.uniae import performance as _performance
from cosmos_framework.callbacks.tokenizer.uniae import sample_logger as _sample_logger
from cosmos_framework.callbacks.tokenizer.uniae import training as _training
from cosmos_framework.callbacks.tokenizer.uniae import validation as _validation
from cosmos_framework.callbacks.tokenizer.uniae import visualization as _visualization
from cosmos_framework.callbacks.tokenizer.uniae import wandb_callback as _wandb_callback
from cosmos_framework.callbacks.tokenizer.uniae.common import *  # noqa: F403
from cosmos_framework.callbacks.tokenizer.uniae.dataloader_state import *  # noqa: F403
from cosmos_framework.callbacks.tokenizer.uniae.efficiency import *  # noqa: F403
from cosmos_framework.callbacks.tokenizer.uniae.metrics import *  # noqa: F403
from cosmos_framework.callbacks.tokenizer.uniae.optim import *  # noqa: F403
from cosmos_framework.callbacks.tokenizer.uniae.performance import *  # noqa: F403
from cosmos_framework.callbacks.tokenizer.uniae.sample_logger import *  # noqa: F403
from cosmos_framework.callbacks.tokenizer.uniae.training import *  # noqa: F403
from cosmos_framework.callbacks.tokenizer.uniae.validation import *  # noqa: F403
from cosmos_framework.callbacks.tokenizer.uniae.visualization import *  # noqa: F403
from cosmos_framework.callbacks.tokenizer.uniae.wandb_callback import *  # noqa: F403

_PROPAGATED_MODULES = (
    _common,
    _sample_logger,
    _wandb_callback,
    _dataloader_state,
    _efficiency,
    _metrics,
    _performance,
    _visualization,
    _training,
    _validation,
    _optim,
)

# Keep the existing package-level monkeypatch seam without advertising
# implementation dependencies as public callback API.
_PACKAGE_MONKEYPATCH_SEAMS = ("HAS_WANDB", "dist", "distributed", "logging", "time", "wandb")
for _name in _PACKAGE_MONKEYPATCH_SEAMS:
    globals()[_name] = getattr(_common, _name)


class _CallbacksModule(types.ModuleType):
    """Propagate package-level test monkeypatches to split implementation modules."""

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        for module in _PROPAGATED_MODULES:
            if hasattr(module, name):
                setattr(module, name, value)


__all__ = [
    *_common.__all__,
    *_dataloader_state.__all__,
    *_efficiency.__all__,
    *_metrics.__all__,
    *_optim.__all__,
    *_performance.__all__,
    *_sample_logger.__all__,
    *_training.__all__,
    *_validation.__all__,
    *_visualization.__all__,
    *_wandb_callback.__all__,
]

sys.modules[__name__].__class__ = _CallbacksModule

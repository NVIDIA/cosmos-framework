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

"""Radar tokenizer training configuration (OWNERSHIP_MAP M-6.15; split from training/model.py)."""

from __future__ import annotations

from typing import Any

import attrs

from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core.config import PowerEMAConfig
from cosmos_framework.runtime.manifests.radar_tokenizer import DEFAULT_NETWORK_CONFIG
from cosmos_framework.trainer.pipelines.tokenizer.radar.loss import RadarVAELoss


@attrs.define(slots=False)
class RadarTokenizerModelConfig:
    network: dict[str, Any] = attrs.Factory(lambda: dict(DEFAULT_NETWORK_CONFIG))
    loss: Any = attrs.Factory(
        lambda: L(RadarVAELoss)(recon_weight=1.0, kl_weight=1e-6, validity_weight=1.0, gradient_weight=1.0)
    )
    loss_diagnostics: bool = False
    freeze_encoder: bool = False
    init_from_checkpoint: str | None = None
    latent_stats_ema_momentum: float = 0.999
    precision: str = "float16"
    ema: PowerEMAConfig = attrs.Factory(PowerEMAConfig)

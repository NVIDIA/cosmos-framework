# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Post-saturation static compile for the rolling-KV multiview loop (RF-032-4 T4c-A2).

Moved from main T ``projects/cosmos3/cosmos3/models/mot/post_saturation/rolling.py`` (:25-38). Adaptation R1 only: the legacy
``host`` (``OmniMoTCausalModel``) is the executor host; ``net``, ``config`` and ``denoise`` are read on ``host.pipeline`` and the
one-time install flag lives on the pipeline object. ``apply_ar_post_saturation_static_compile`` is this leaf's landed module. Inert
for a checkpoint with ``compile.ar_post_saturation_mode == "default"`` (the rolling loop constructs it only otherwise).
"""

from __future__ import annotations

from typing import Any

from cosmos_framework.inference.optimization.interactive.post_saturation_static_compile import (
    apply_ar_post_saturation_static_compile,
)
from cosmos_framework.runtime.logging import log


class RollingPostSaturation:
    """Install shared layer routers once; compile only saturated denoising reads."""

    def __init__(self, host: Any) -> None:
        self.host: Any = host
        pipeline = host.pipeline  # R1
        if not getattr(pipeline, "_rolling_static_compile_installed", False):
            apply_ar_post_saturation_static_compile(
                pipeline.net.language_model, pipeline.config.compile, emulate_precision_casts=True
            )
            pipeline._rolling_static_compile_installed = True
        log.info("Rolling post-saturation static compile enabled; clean refresh stays eager.")

    def denoise(self, pack: Any, memory: Any, *, saturated: bool) -> Any:
        memory.post_saturation_static_compile = saturated
        return self.host.pipeline.denoise(data_batch_packed=pack, memory=memory)

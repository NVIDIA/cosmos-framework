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

"""The sparse row encoding of the radar KPI dumps (``*_radar_kpi.npz``).

One encoder for both writers: the training sampler's dump (``callbacks/every_n_draw_sample``) and the inference route's
(``inference/postprocessing/sensor_kpi_dumps``). A row is a native radar clip ``[6,T,H,W]``; it is stored as the
occupied cells only, ``row<i>_index`` ``[N,3]`` int16 ``(t, range row, azimuth column)`` and ``row<i>_values`` ``[N,5]``
float16 (every channel but the mask). The scorers rebuild the dense clip from them (``score_dit_radar.dense``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from cosmos_framework.data.tokenizer.radar.grid import MASK


def sparse_radar_clip(row: torch.Tensor) -> dict[str, np.ndarray]:
    """``{"index": [N,3] int16, "values": [N,5] float16}`` of the occupied cells (mask > 0.5) of one radar clip.

    ``row`` is ``[6,T,H,W]`` or carries leading singleton batch dimensions (``[1,6,T,H,W]``).
    """
    clip = row.detach().reshape(-1, *row.shape[-3:]) if row.ndim > 4 else row.detach()  # [6,T,H,W]
    clip = clip.cpu()
    occupied = clip[MASK] > 0.5  # [T,H,W]
    index = occupied.nonzero().to(torch.int16).numpy()  # [N,3] (t, range row, azimuth col)
    values = clip[:MASK].permute(1, 2, 3, 0)[occupied].to(torch.float16).numpy()  # [N,5]
    return {"index": index, "values": values}


def radar_target_latent_stats(model: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(mean, std) [C] mapping the radar-target latents the DiT sees back to the tokenizer's raw latent scale.

    ``model`` is anything with ``_require_radar_tokenizer`` (the MoT pipeline); None when it has no radar tokenizer or the
    tokenizer carries no statistics. Shared by the sampler's and the inference route's KPI dumps (``latent_raw_mean`` /
    ``latent_raw_std``)."""
    getter = getattr(model, "_require_radar_tokenizer", None)
    if getter is None:
        return None
    try:
        tokenizer = getter()
    except Exception:  # noqa: BLE001 - a model without a radar tokenizer simply has no stats to dump
        return None
    if hasattr(tokenizer, "latent_stats"):
        mean, std = tokenizer.latent_stats("radar")
    else:
        mean, std = getattr(tokenizer, "latent_mean", None), getattr(tokenizer, "latent_std", None)
    if mean is None or std is None:
        return None
    return mean.reshape(-1), std.reshape(-1)

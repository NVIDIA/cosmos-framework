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

"""Additive experiment diagnostics; never change the training objective."""

from __future__ import annotations

import torch

from cosmos_framework.trainer.pipelines.tokenizer.radar.loss import (
    SOURCE_GRADIENT_TERM_COUNT,
    RadarVAELoss,
)


@torch.no_grad()
def reconstruction_diagnostics(
    reconstruction: torch.Tensor,
    valid_mask: torch.Tensor,
    metrics: dict[str, torch.Tensor],
    objective: RadarVAELoss,
    modalities: list[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Occupancy counts, logit range and the weighted loss terms of one batch ``[B, ...]``.

    ``mean_sample_*_count`` are per-sample means (batch totals / B); precision and recall are those of the pooled
    batch counts. The per-modality and per-frame counts are batch totals.
    """
    batch = reconstruction.shape[0]
    target = valid_mask > 0.5
    logits = reconstruction[:, 5:6].float()
    predicted = logits > 0
    tp = (target & predicted).sum().float()
    target_count = target.sum().float()
    predicted_count = predicted.sum().float()
    prefix = "train-video_rec/debug_"
    result = {
        prefix + "mean_sample_target_count": target_count / batch,
        prefix + "mean_sample_predicted_count": predicted_count / batch,
        prefix + "mean_sample_precision": tp / predicted_count.clamp_min(1),
        prefix + "mean_sample_recall": tp / target_count.clamp_min(1),
        prefix + "mean_sample_logit_min": logits.amin(),
        prefix + "mean_sample_logit_max": logits.amax(),
        prefix + "mean_sample_logit_mean": logits.mean(),
        prefix + "mean_sample_nonfinite_reconstruction_count": (~torch.isfinite(reconstruction)).sum().float() / batch,
    }
    result[prefix + "mean_sample_tp_count"] = tp / batch
    if modalities is not None:
        if len(modalities) != target.shape[0] or any(m not in {"radar", "map"} for m in modalities):
            raise ValueError("Expected one radar/map modality per sample")
        for modality in ("radar", "map"):
            selected = torch.tensor([m == modality for m in modalities], device=target.device)[
                :, None, None, None, None
            ]
            result[prefix + modality + "_tp_count"] = (target & predicted & selected).sum().float()
            result[prefix + modality + "_target_count"] = (target & selected).sum().float()
            result[prefix + modality + "_predicted_count"] = (predicted & selected).sum().float()
    weights = {
        "recon": objective.recon_weight,
        "kl": objective.kl_weight,
        "validity": objective.validity_weight,
        "gradient": SOURCE_GRADIENT_TERM_COUNT * objective.gradient_weight,
    }
    for name, weight in weights.items():
        result[prefix + "weighted_" + name] = metrics["loss_" + name].float() * weight
    # Occupancy components as they enter the total: ``loss_validity`` is their sum.
    for key, value in metrics.items():
        if key.startswith("loss_validity_"):
            result[prefix + "weighted_validity_" + key.removeprefix("loss_validity_")] = (
                value.float() * objective.validity_weight
            )
    for frame in range(target.shape[2]):
        ref = target[:, :, frame]
        pred = predicted[:, :, frame]
        result[prefix + f"frame_{frame}_tp_count"] = (ref & pred).sum().float()
        result[prefix + f"frame_{frame}_target_count"] = ref.sum().float()
        result[prefix + f"frame_{frame}_predicted_count"] = pred.sum().float()
    return result

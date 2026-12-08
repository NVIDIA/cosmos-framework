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

"""Losses for radar/map TransformerVAE training."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cosmos_framework.data.tokenizer.radar.grid import COS_PHASE, MASK, NUM_CHANNELS, SIN_PHASE
from cosmos_framework.trainer.pipelines.tokenizer.lidar.loss import (
    SOURCE_GRADIENT_TERM_COUNT,
    kl_divergence,
    multiscale_gradient_loss,
)

RECON_REDUCTIONS = ("masked_mean", "masked_mean_all_rays", "mean")
VALIDITY_LOSSES = ("bce", "focal", "dice", "focal_dice", "focalbal")
DATA_CHANNEL_NAMES = ("elevation", "radiometric_a", "radiometric_b", "sin_phase", "cos_phase")
HARD_EXAMPLE_MODES = ("attributes", "doppler")
HARD_EXAMPLE_GROUPS = {
    "elevation": (0,),
    "radiometric_a": (1,),
    "radiometric_b": (2,),
    "doppler": (SIN_PHASE, COS_PHASE),
}
HARD_EXAMPLE_MODE_GROUPS = {"attributes": tuple(HARD_EXAMPLE_GROUPS), "doppler": ("doppler",)}


def hard_example_attribute_weights(
    abs_err: torch.Tensor,
    occupied: torch.Tensor,
    *,
    mode: str,
    gamma: float,
    max_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-cell, per-channel weights for the masked attribute L1 from each cell's own current error (no labels).

    ``abs_err`` ``[B,5,T,H,W]`` is ``|reconstruction - target|`` of the five data channels and ``occupied``
    ``[B,1,T,H,W]`` the supervised cells. For every group of ``HARD_EXAMPLE_MODE_GROUPS[mode]`` (``"doppler"`` = the
    sin/cos phase pair only; ``"attributes"`` = elevation, the two radiometric channels and the phase pair) the cell's
    error ``e`` is the group's mean absolute error at that cell, and its weight is the focal-regression weight::

        tau = mean of e over the occupied cells      (the group's own current masked-L1 scale)
        w   = (e / tau) ** gamma,  normalised to mean 1 over the occupied cells,  then clipped to <= max_weight

    computed in float32 under ``no_grad`` (detached: the weight scales each cell's gradient, it is not optimised).
    Normalising makes ``tau`` cancel exactly; it only keeps ``(e / tau) ** gamma`` O(1) in float32, and for
    ``gamma = 1`` the weights are already mean 1 before normalisation. With ``gamma = 1`` the weighted L1
    ``w * |err|`` has gradient ``err / mean(e)``: an L2 whose scale adapts to the batch, capped at ``max_weight``
    times the L1 slope for cells more than ``max_weight`` times the mean error. Clipping happens after the
    normalisation, so the mean weight is ``<= 1`` (it is logged). Channels outside the mode's groups get weight 1.
    Normalisation is over the local micro-batch, like the ``masked_mean`` denominator. Without occupied cells, or
    when every occupied cell of a group has zero error, the group's weights are 1.

    Returns the ``[B,5,T,H,W]`` weights (zero off the occupied cells only through the caller's mask) and per-group
    statistics: post-clip mean weight, max weight, clipped fraction of occupied cells and ``tau``.
    """
    if mode not in HARD_EXAMPLE_MODES:
        raise ValueError(f"Unsupported hard_example={mode!r}, expected one of {HARD_EXAMPLE_MODES}")
    stats: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        err = abs_err.detach().float()
        cells = (occupied > 0.5).expand_as(err[:, :1])  # [B,1,T,H,W]
        count = cells.sum().float()
        weights = torch.ones_like(err)
        for group in HARD_EXAMPLE_MODE_GROUPS[mode]:
            channels = list(HARD_EXAMPLE_GROUPS[group])
            e = err[:, channels].mean(dim=1, keepdim=True)  # [B,1,T,H,W]
            e = torch.where(cells, e, 0.0)
            tau = e.sum() / count.clamp_min(1.0)
            raw = (e / tau.clamp_min(torch.finfo(torch.float32).tiny)) ** gamma
            raw = torch.where(cells, raw, 0.0)
            mean_raw = raw.sum() / count.clamp_min(1.0)
            usable = (count > 0) & (tau > 0) & (mean_raw > 0) & torch.isfinite(mean_raw)
            normalised = raw / mean_raw.clamp_min(torch.finfo(torch.float32).tiny)
            group_weight = torch.where(usable, normalised.clamp(max=max_weight), torch.ones_like(normalised))
            group_weight = torch.where(cells, group_weight, 1.0)
            weights[:, channels] = group_weight.expand(-1, len(channels), -1, -1, -1)
            on_cells = torch.where(cells, group_weight, 0.0)
            stats[f"hardex_{group}_weight_mean"] = on_cells.sum() / count.clamp_min(1.0)
            stats[f"hardex_{group}_weight_max"] = torch.where(cells, group_weight, 0.0).amax()
            stats[f"hardex_{group}_clipped_fraction"] = (
                cells & usable & (normalised > max_weight)
            ).sum().float() / count.clamp_min(1.0)
            stats[f"hardex_{group}_tau"] = tau
    return weights, stats


def focal_loss_with_logits(
    logits: torch.Tensor,  # [B,1,T,H,W]
    targets: torch.Tensor,  # [B,1,T,H,W]
    *,
    alpha: float,
    gamma: float,
) -> torch.Tensor:  # []
    """Mean focal BCE over every cell, evaluated in float32.

    Occupancy is roughly a 1-in-2000 event on the ARS 620 grid, so a plain BCE
    mean is minimized by the class prior: pinning every logit at the base rate
    costs about the Bernoulli entropy and a missed return is nearly free.
    ``gamma`` discounts the easy empty cells so the few occupied ones keep
    carrying gradient once the prior is matched.
    """
    logits = logits.float()
    targets = targets.float()
    cross_entropy = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = torch.sigmoid(logits)
    # Probability assigned to the true class, so gamma discounts confident hits.
    p_t = probability * targets + (1.0 - probability) * (1.0 - targets)
    loss = cross_entropy * (1.0 - p_t).pow(gamma)
    if alpha >= 0.0:
        loss = (alpha * targets + (1.0 - alpha) * (1.0 - targets)) * loss
    return loss.mean()  # []


def balanced_focal_loss_with_logits(
    logits: torch.Tensor,  # [B,1,T,H,W]
    targets: torch.Tensor,  # [B,1,T,H,W]
    *,
    alpha: float,
    gamma: float,
) -> torch.Tensor:  # []
    """RetinaNet-normalised focal BCE, evaluated in float32.

    The per-cell term is exactly ``focal_loss_with_logits``'s. The reduction
    differs: each sample's term is summed over all cells and divided by that
    sample's occupied-cell count (at least 1), then averaged over the batch.
    A mean over every cell shrinks the positives' share with grid sparsity, so
    at radar density (~4e-4) the all-empty grid is nearly free; normalising by
    positives keeps one occupied cell worth the same at any density, and
    ``alpha`` > 0.5 additionally up-weights the positives.
    """
    logits = logits.float()
    targets = targets.float()
    cross_entropy = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = torch.sigmoid(logits)
    p_t = probability * targets + (1.0 - probability) * (1.0 - targets)
    loss = cross_entropy * (1.0 - p_t).pow(gamma)
    if alpha >= 0.0:
        loss = (alpha * targets + (1.0 - alpha) * (1.0 - targets)) * loss
    dims = tuple(range(1, loss.ndim))
    num_positive = targets.sum(dim=dims).clamp_min(1.0)  # [B]
    return (loss.sum(dim=dims) / num_positive).mean()  # []


def soft_dice_loss(
    logits: torch.Tensor,  # [B,1,T,H,W]
    targets: torch.Tensor,  # [B,1,T,H,W]
    *,
    smooth: float = 1.0,
) -> torch.Tensor:  # []
    """Mean per-clip soft Dice, evaluated in float32.

    Dice scores the overlap of the predicted and true occupancy sets instead of
    per-cell accuracy, so it does not shrink as the grid gets sparser. That is
    what lets one weight cover both radar and map, whose occupancy rates differ
    by about 20x. ``smooth`` keeps an all-empty cycle -- which the rasterizer
    does emit for a zero-return scan -- at zero loss rather than 0/0.
    """
    probability = torch.sigmoid(logits.float())
    targets = targets.float()
    dims = tuple(range(1, probability.ndim))
    intersection = (probability * targets).sum(dim=dims)  # [B]
    cardinality = probability.sum(dim=dims) + targets.sum(dim=dims)  # [B]
    dice = (2.0 * intersection + smooth) / (cardinality + smooth)  # [B]
    return (1.0 - dice).mean()  # []


class RadarVAELoss(nn.Module):
    """Masked L1 on the five data channels + KL + an occupancy term.

    Same reduction and KL path as ``LidarVAELoss``. Geometric point/unprojection
    terms are omitted: radar cells are polar occupancy, not a range image with a
    known ray direction per pixel. Optional multiscale gradient loss can still
    be applied to the data channels.

    ``validity_loss_type`` picks how occupancy is supervised. The reconstruction
    term is masked to cells that already returned, so this is the only term that
    says *where* returns belong, and a plain BCE mean is too weak to do that at
    ARS 620 sparsity. ``focal_dice`` is the default for that reason.
    ``focalbal`` is focal alone with a per-sample sum / num-positives reduction
    (see ``balanced_focal_loss_with_logits``); it uses ``focal_alpha`` and
    ``focal_gamma`` and no Dice.
    """

    def __init__(
        self,
        *,
        recon_weight: float = 1.0,
        channel_weights: tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0),
        kl_weight: float = 1e-6,
        validity_weight: float = 1.0,
        validity_loss_type: str = "focal_dice",
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        dice_smooth: float = 1.0,
        gradient_weight: float = 1.0,
        gradient_scales: int = 4,
        recon_reduction: str = "masked_mean",
        **options: Any,
    ) -> None:
        """Opt-in ``options`` (keyword only; none by default):

        * ``hard_example``: ``{"mode": "attributes" | "doppler", "gamma": 1.0, "max_weight": 10.0}`` weights the
          masked attribute L1 per occupied cell by ``hard_example_attribute_weights`` (label-free focal-regression
          weights from each cell's own current error). Needs ``recon_reduction="masked_mean"``. Unset leaves the
          objective and its metrics unchanged.
        * ``ambiguity_weight``: multiplier on the phase_plus_a A-channel term (see ``forward``); 1.0 = unchanged.

        A keyword option rather than a named default because the lazy config renders every named default, and
        the default render must not change.
        """
        super().__init__()
        unknown = set(options) - {"hard_example", "ambiguity_weight"}
        if unknown:
            raise TypeError(f"unknown RadarVAELoss options {sorted(unknown)}")
        ambiguity_weight = options.get("ambiguity_weight", 1.0)
        if not 0.0 < float(ambiguity_weight) < float("inf"):
            raise ValueError(f"ambiguity_weight must be finite and > 0, got {ambiguity_weight}")
        self.ambiguity_weight = float(ambiguity_weight)
        hard_example = options.get("hard_example")
        self.hard_example: str | None = None
        self.hard_example_gamma = 1.0
        self.hard_example_max_weight = 10.0
        if hard_example is not None:
            hard_example = dict(hard_example)
            extra = set(hard_example) - {"mode", "gamma", "max_weight"}
            if extra or "mode" not in hard_example:
                raise ValueError(f"hard_example needs 'mode' and optional 'gamma' / 'max_weight', got {hard_example}")
            mode = hard_example["mode"]
            gamma = float(hard_example.get("gamma", 1.0))
            max_weight = float(hard_example.get("max_weight", 10.0))
            if mode not in HARD_EXAMPLE_MODES:
                raise ValueError(f"Unsupported hard_example mode {mode!r}, expected one of {HARD_EXAMPLE_MODES}")
            if recon_reduction != "masked_mean":
                raise ValueError("hard_example requires recon_reduction='masked_mean'")
            if not 0.0 < gamma < float("inf"):
                raise ValueError(f"hard_example gamma must be finite and > 0, got {gamma}")
            if not 1.0 <= max_weight < float("inf"):
                raise ValueError(f"hard_example max_weight must be finite and >= 1, got {max_weight}")
            self.hard_example, self.hard_example_gamma, self.hard_example_max_weight = mode, gamma, max_weight
        if recon_reduction not in RECON_REDUCTIONS:
            raise ValueError(f"Unsupported recon_reduction={recon_reduction!r}, expected one of {RECON_REDUCTIONS}")
        if validity_loss_type not in VALIDITY_LOSSES:
            raise ValueError(
                f"Unsupported validity_loss_type={validity_loss_type!r}, expected one of {VALIDITY_LOSSES}"
            )
        # A negative alpha turns the class weighting off, as in the focal helpers.
        if validity_loss_type == "focalbal" and not float("-inf") < focal_alpha <= 1.0:
            raise ValueError(f"{validity_loss_type} needs a finite focal_alpha <= 1, got {focal_alpha}")
        if focal_gamma < 0.0:
            raise ValueError(f"focal_gamma must be nonnegative, got {focal_gamma}")
        if dice_smooth <= 0.0:
            raise ValueError(f"dice_smooth must be positive, got {dice_smooth}")
        if len(channel_weights) != MASK:
            raise ValueError(f"channel_weights must have {MASK} entries, got {len(channel_weights)}")
        if any(weight < 0.0 for weight in channel_weights):
            raise ValueError("channel weights must be nonnegative")
        if sum(channel_weights) <= 0.0:
            raise ValueError("at least one reconstruction channel weight must be positive")
        if gradient_weight < 0.0:
            raise ValueError("gradient_weight must be nonnegative")
        if gradient_scales < 1:
            raise ValueError(f"gradient_scales must be positive, got {gradient_scales}")
        self.recon_weight = float(recon_weight)
        self.channel_weights = tuple(float(weight) for weight in channel_weights)
        self.kl_weight = float(kl_weight)
        self.validity_weight = float(validity_weight)
        self.validity_loss_type = validity_loss_type
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.dice_smooth = float(dice_smooth)
        self.gradient_weight = float(gradient_weight)
        self.gradient_scales = int(gradient_scales)
        self.recon_reduction = recon_reduction

    def forward(
        self,
        *,
        reconstructions: torch.Tensor,
        target: torch.Tensor,
        posteriors: tuple[torch.Tensor, torch.Tensor],
        valid_mask: torch.Tensor,
        validity_logits: torch.Tensor | None = None,
        ambiguity_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """``ambiguity_target`` ``[B,1,T,H,W]`` (phase_plus_a only): the normalised per-scan ``A`` channel.

        When given, ``reconstructions`` has 7 channels (channel 6 predicts it) and the loss adds
        its masked L1 on the occupied cells with the per-channel weight of the five attribute
        channels (``recon_weight * w / sum(channel_weights)``, ``w = 1``) times ``ambiguity_weight``,
        on top of the reference terms, which are unchanged. ``None`` (default) leaves the objective untouched.
        """
        ambiguity_pred = None
        if ambiguity_target is not None:
            if reconstructions.shape[1] != NUM_CHANNELS + 1:
                raise ValueError(
                    f"ambiguity_target needs 7-channel reconstructions, got {tuple(reconstructions.shape)}"
                )
            expected = (reconstructions.shape[0], 1, *reconstructions.shape[2:])
            if tuple(ambiguity_target.shape) != expected:
                raise ValueError(f"ambiguity_target must be {expected}, got {tuple(ambiguity_target.shape)}")
            ambiguity_pred = reconstructions[:, NUM_CHANNELS : NUM_CHANNELS + 1]
            reconstructions = reconstructions[:, :NUM_CHANNELS]
        if reconstructions.shape[1] not in {MASK, NUM_CHANNELS}:
            raise ValueError(f"reconstructions must have 5 or 6 channels, got {tuple(reconstructions.shape)}")
        if target.shape[1] != MASK:
            raise ValueError(f"target must have {MASK} data channels, got {tuple(target.shape)}")
        if reconstructions.shape[0] != target.shape[0] or reconstructions.shape[2:] != target.shape[2:]:
            raise ValueError(
                f"reconstructions shape {tuple(reconstructions.shape)} incompatible with target {tuple(target.shape)}"
            )

        data_recon = reconstructions[:, :MASK]
        mask = valid_mask.to(dtype=reconstructions.dtype)
        if mask.shape[1] != 1:
            raise ValueError(f"valid_mask must have 1 channel, got {tuple(mask.shape)}")

        channel_losses: list[torch.Tensor] = []
        abs_err = (data_recon - target).abs()  # [B,5,T,H,W]
        plain_channel_losses: list[torch.Tensor] = []
        hard_example_stats: dict[str, torch.Tensor] = {}
        if self.hard_example is not None:
            # The same masked mean with a detached per-cell weight; the unweighted terms are logged too.
            weights, hard_example_stats = hard_example_attribute_weights(
                abs_err,
                mask,
                mode=self.hard_example,
                gamma=self.hard_example_gamma,
                max_weight=self.hard_example_max_weight,
            )
            channel_mask = mask.expand_as(abs_err[:, :1])
            denom = channel_mask.sum().clamp_min(1.0)
            weighted_err = abs_err * weights.to(abs_err.dtype)
            for index in range(MASK):
                channel_losses.append((weighted_err[:, index : index + 1] * channel_mask).sum() / denom)
                plain_channel_losses.append(((abs_err[:, index : index + 1] * channel_mask).sum() / denom).detach())
        elif self.recon_reduction == "masked_mean":
            channel_mask = mask.expand_as(abs_err[:, :1])
            denom = channel_mask.sum().clamp_min(1.0)
            for index in range(MASK):
                channel_losses.append((abs_err[:, index : index + 1] * channel_mask).sum() / denom)
        elif self.recon_reduction == "masked_mean_all_rays":
            channel_mask = mask.expand_as(abs_err[:, :1])
            for index in range(MASK):
                channel_losses.append((abs_err[:, index : index + 1] * channel_mask).mean())
        else:
            for index in range(MASK):
                channel_losses.append(abs_err[:, index : index + 1].mean())

        weight_sum = sum(self.channel_weights)
        recon_loss = sum(weight * loss for weight, loss in zip(self.channel_weights, channel_losses, strict=True))
        recon_loss = recon_loss / weight_sum

        mu, log_var = posteriors
        kl_loss = kl_divergence(mu, log_var)

        if validity_logits is None and reconstructions.shape[1] >= NUM_CHANNELS:
            validity_logits = reconstructions[:, MASK : MASK + 1]
        validity_loss = reconstructions.new_zeros(())
        focal_loss = reconstructions.new_zeros(())
        dice_loss = reconstructions.new_zeros(())
        focalbal_loss = reconstructions.new_zeros(())
        if validity_logits is not None:
            occupancy = mask.expand_as(validity_logits).clamp(0.0, 1.0)  # [B,1,T,H,W]
            if self.validity_loss_type == "bce":
                validity_loss = F.binary_cross_entropy_with_logits(validity_logits, occupancy)
            elif self.validity_loss_type == "focalbal":
                # Summed over every cell and divided by the positives, the term reaches ~1e5 on an empty native
                # grid, beyond float16's range: it stays float32 under float16 (cast back otherwise).
                focalbal_loss = balanced_focal_loss_with_logits(
                    validity_logits,
                    occupancy,
                    alpha=self.focal_alpha,
                    gamma=self.focal_gamma,
                )
                if reconstructions.dtype != torch.float16:
                    focalbal_loss = focalbal_loss.to(reconstructions.dtype)
                validity_loss = focalbal_loss
            else:
                # The helpers reduce in float32; cast back so every logged term
                # shares the autocast dtype.
                if self.validity_loss_type in {"focal", "focal_dice"}:
                    focal_loss = focal_loss_with_logits(
                        validity_logits,
                        occupancy,
                        alpha=self.focal_alpha,
                        gamma=self.focal_gamma,
                    ).to(reconstructions.dtype)
                if self.validity_loss_type in {"dice", "focal_dice"}:
                    dice_loss = soft_dice_loss(validity_logits, occupancy, smooth=self.dice_smooth).to(
                        reconstructions.dtype
                    )
                validity_loss = focal_loss + dice_loss

        gradient_loss = reconstructions.new_zeros(())
        if self.gradient_weight > 0.0:
            gradient_loss = multiscale_gradient_loss(
                data_recon,
                target,
                # The helper divides its channel-summed penalty by ``mask.sum()``,
                # so the mask has to span the same channels as the prediction for
                # the result to be a per-channel mean.
                mask.expand_as(data_recon),
                num_scales=self.gradient_scales,
            )

        total = (
            self.recon_weight * recon_loss
            + self.kl_weight * kl_loss
            + self.validity_weight * validity_loss
            + SOURCE_GRADIENT_TERM_COUNT * self.gradient_weight * gradient_loss
        )
        ambiguity_loss = None
        if ambiguity_pred is not None:
            assert ambiguity_target is not None
            supervised = mask.float()
            ambiguity_loss = (
                (ambiguity_pred.float() - ambiguity_target.float()).abs() * supervised
            ).sum() / supervised.sum().clamp_min(1.0)
            term = (self.recon_weight / weight_sum) * ambiguity_loss
            if self.ambiguity_weight != 1.0:  # the default path is the unweighted expression
                term = self.ambiguity_weight * term
            total = total + term.to(total.dtype)
        metrics: dict[str, torch.Tensor] = {
            "loss": total.detach(),
            "loss_recon": recon_loss.detach(),
            "loss_kl": kl_loss.detach(),
            "loss_validity": validity_loss.detach(),
            "loss_validity_focal": focal_loss.detach(),
            "loss_validity_dice": dice_loss.detach(),
            "loss_gradient": gradient_loss.detach(),
        }
        if self.validity_loss_type == "focalbal":  # present only when used, so the reference metric set is unchanged
            metrics["loss_validity_focalbal"] = focalbal_loss.detach()
        for name, channel_loss in zip(DATA_CHANNEL_NAMES, channel_losses, strict=True):
            metrics[f"loss_{name}_recon"] = channel_loss.detach()
        if self.hard_example is not None:
            # Present only when enabled: the unweighted masked L1 per channel and in total (comparable with the
            # reference loss_*_recon / loss_recon, which here are the weighted terms that enter the total).
            for name, value in zip(DATA_CHANNEL_NAMES, plain_channel_losses, strict=True):
                metrics[f"loss_unweighted_{name}_recon"] = value
            metrics["loss_unweighted_recon"] = (
                sum(weight * value for weight, value in zip(self.channel_weights, plain_channel_losses, strict=True))
                / weight_sum
            )
            metrics.update(hard_example_stats)
        if ambiguity_loss is not None:  # present only for phase_plus_a
            metrics["loss_ambiguity_channel"] = ambiguity_loss.detach()
        return total, metrics

    def extra_repr(self) -> str:
        return (
            f"recon_weight={self.recon_weight}, channel_weights={self.channel_weights}, "
            f"kl_weight={self.kl_weight}, validity_weight={self.validity_weight}, "
            f"validity_loss_type={self.validity_loss_type!r}, focal_alpha={self.focal_alpha}, "
            f"focal_gamma={self.focal_gamma}, dice_smooth={self.dice_smooth}, "
            f"gradient_weight={self.gradient_weight}, recon_reduction={self.recon_reduction!r}"
            + (
                ""
                if self.hard_example is None
                else f", hard_example={self.hard_example!r}, hard_example_gamma={self.hard_example_gamma}, "
                f"hard_example_max_weight={self.hard_example_max_weight}"
            )
        )

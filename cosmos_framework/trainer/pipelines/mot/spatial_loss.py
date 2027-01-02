# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Per-frame normalized spatial flow loss with detached region diagnostics."""

from collections.abc import Sequence

import torch

from cosmos_framework.configs.base.defaults.spatial_loss import SpatialLossConfig


def spatial_flow_loss(
    squared_error: torch.Tensor,
    components: torch.Tensor,
    noisy_mask: torch.Tensor,
    time_weights: torch.Tensor,
    normalize_by_active: bool,
    *,
    unweighted_per_instance: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """[C,T,H,W] or [1,C,T,H,W] errors, [G,T,H,W] components -> scalars and [G] diagnostics."""
    if squared_error.ndim == 5 and squared_error.shape[0] == 1:
        squared_error = squared_error[0]  # [C,T,H,W]
    if squared_error.ndim != 4 or components.ndim != 4 or components.shape[1:] != squared_error.shape[1:]:
        raise ValueError(
            f"Spatial components {tuple(components.shape)} must align with vision target {tuple(squared_error.shape)}"
        )
    frames = squared_error.shape[1]
    if noisy_mask.shape != (frames, 1, 1):
        raise ValueError("Spatial loss expects frame-wise conditioning masks")
    components = components.to(device=squared_error.device, dtype=torch.float32)  # [G,T,H,W]
    error = squared_error.float().mean(dim=0)  # [T,H,W]
    denominator = components.sum(dim=(0, 2, 3))  # [T]
    nonempty = denominator > 0  # [T]
    safe_denominator = denominator.clamp_min(torch.finfo(torch.float32).tiny)  # [T]
    noisy = noisy_mask.reshape(frames).float()  # [T]
    weighted_frames = noisy * nonempty  # [T]
    valid = weighted_frames.ne(0).any()  # []
    frame_count = weighted_frames.sum().clamp_min(1) if normalize_by_active else frames  # [] or int
    # Reduce one group at a time rather than materializing a [G,T,H,W]
    # product. Keep ordinary FP32 reductions even when matmul TF32 is enabled.
    per_group_frame = (
        torch.stack([(error * component).sum(dim=(1, 2)) for component in components.unbind()]) / safe_denominator[None]
    )  # [G,T]
    raw_loss = (per_group_frame * noisy[None]).sum() / frame_count  # []
    group_losses = (per_group_frame * noisy[None] * time_weights.reshape(1, -1)).sum(dim=1) / frame_count  # [G]
    weighted_loss = group_losses.sum()  # []
    if unweighted_per_instance:
        # Caption ROI keeps ordinary per-instance errors for sigma/quality logging,
        # including pixels and frames whose spatial training weight is zero.
        raw_frame_count = noisy.sum().clamp_min(1) if normalize_by_active else frames  # [] or int
        raw_loss = (error.mean(dim=(1, 2)) * noisy).sum() / raw_frame_count  # []
    group_mass = (components.sum(dim=(2, 3)) / safe_denominator[None] * noisy[None]).sum(
        dim=1
    ) / weighted_frames.sum().clamp_min(1)  # [G]
    return raw_loss, weighted_loss, valid, group_losses.detach(), group_mass.detach()


def presence_loss_components(
    presence: torch.Tensor,
    num_views: int,
    latent_shape: tuple[int, int, int],
    config: SpatialLossConfig,
    device: torch.device,
) -> torch.Tensor:  # presence:[1,G,V*T,LH,LW] or [G,V*T,LH,LW] -> [G,V*LT,LH,LW]
    """Pool camera-local presence onto the causal latent grid and apply group priorities."""
    total_latent, lh, lw = latent_shape
    count = len(config.group_names)
    if presence.ndim == 5 and presence.shape[0] == 1:
        presence = presence[0]  # [G,V*T,LH,LW]
    if num_views < 1 or presence.ndim != 4 or presence.shape[0] != count:
        raise ValueError("Expected camera-major native class presence")
    if total_latent % num_views or presence.shape[1] % num_views or presence.shape[-2:] != (lh, lw):
        raise ValueError("Spatial mask and VAE layouts do not match")
    frames, latent_frames = presence.shape[1] // num_views, total_latent // num_views
    stride = config.temporal_compression
    if frames != 1 + (latent_frames - 1) * stride:
        raise ValueError("Spatial mask temporal support does not match the causal VAE")
    pixels = presence.to(device=device, dtype=torch.bool).reshape(count, num_views, frames, lh, lw)  # [G,V,T,LH,LW]
    tail = pixels[:, :, 1:].reshape(count, num_views, latent_frames - 1, stride, lh, lw).any(dim=3)  # [G,V,LT-1,LH,LW]
    occupied = torch.cat((pixels[:, :, :1], tail), dim=2).reshape(count, total_latent, lh, lw)  # [G,V*LT,LH,LW]
    labels = torch.zeros((total_latent, lh, lw), device=device, dtype=torch.long)  # [V*LT,LH,LW]
    group_indexes = {group: index for index, group in enumerate(config.group_names)}
    # Apply higher priorities and weights last. Earlier mask channels win ties.
    priority_order = sorted(
        config.group_names[1:],
        key=lambda name: (config.group_priority[name], config.group_weights[name], -group_indexes[name]),
    )
    for name in priority_order:
        group = group_indexes[name]
        labels = torch.where(occupied[group], group, labels)  # [V*LT,LH,LW]
    groups = torch.arange(count, device=device)[:, None, None, None]  # [G,1,1,1]
    weights = torch.tensor([config.group_weights[name] for name in config.group_names], device=device)[
        :, None, None, None
    ]  # [G,1,1,1]
    return (labels[None] == groups).float() * weights  # [G,V*LT,LH,LW]


def build_spatial_loss_components(
    latents: list[torch.Tensor] | None,
    counts: list[int] | None,
    views: list[int] | None,
    config: SpatialLossConfig,
    native_presence: Sequence[torch.Tensor | None] | None,
) -> list[torch.Tensor | None]:
    """Weight the final vision target of each sample, including after control dropout.

    Other modalities remain outside the vision list. The provider supplies masks
    for each target before conditioning dropout.
    """
    if latents is None:
        raise ValueError("Spatial loss requires vision targets")
    counts = [1] * len(latents) if counts is None else counts
    views = [1] * len(latents) if views is None else views
    if sum(counts) != len(latents) or len(views) != len(latents):
        raise ValueError("Spatial loss item ownership mismatch")
    if native_presence is None or len(native_presence) != len(counts):
        raise ValueError("Spatial loss requires target-aligned dataloader masks")
    result: list[torch.Tensor | None] = [None] * len(latents)
    offset = 0
    for count, presence in zip(counts, native_presence, strict=True):
        if presence is None:
            if not config.allow_unweighted_batches:
                raise ValueError("Spatial loss requires a mask for every supervised sample")
            offset += count
            continue
        if count not in (1, 2):
            raise ValueError("Spatial weighting requires [control, target] or [target] vision items")
        target = offset + count - 1
        if count == 2 and (views[offset] != views[target] or latents[offset].shape != latents[target].shape):
            raise ValueError("Vision control and target must be aligned")
        result[target] = presence_loss_components(
            presence, views[target], tuple(latents[target].shape[-3:]), config, latents[target].device
        )  # [G,V*LT,LH,LW]
        offset += count
    return result


def build_target_spatial_loss_components(
    latents: list[torch.Tensor] | None,
    counts: list[int] | None,
    views: list[int] | None,
    config: SpatialLossConfig,
    native_presence: Sequence[torch.Tensor | None] | None,
) -> list[torch.Tensor | None]:
    """``config`` components for the final vision item of each sample with presence.

    Unlike ``build_spatial_loss_components``, the items before the target may be any number of
    references of other sizes (multi-reference generation); they stay unweighted.
    """
    if latents is None:
        raise ValueError("Spatial loss requires vision targets")
    counts = counts or [1] * len(latents)
    views = views or [1] * len(latents)
    if sum(counts) != len(latents) or len(views) != len(latents):
        raise ValueError("Spatial loss item ownership mismatch")
    if native_presence is None or len(native_presence) != len(counts):
        raise ValueError("Spatial loss requires target-aligned dataloader masks")
    components: list[torch.Tensor | None] = [None] * len(latents)
    offset = 0
    for count, sample_presence in zip(counts, native_presence, strict=True):
        offset += count
        if sample_presence is None:
            if not config.allow_unweighted_batches:
                raise ValueError("Spatial loss requires a mask for every supervised sample")
            continue
        if not count:
            raise ValueError("A spatial presence mask needs a vision target in its sample.")
        target = offset - 1
        components[target] = presence_loss_components(
            sample_presence, views[target], tuple(latents[target].shape[-3:]), config, latents[target].device
        )  # [G,V*T,H,W]
    return components

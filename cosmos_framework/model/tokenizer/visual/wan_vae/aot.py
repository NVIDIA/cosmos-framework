# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import torch


class _ChunkEncodeForAOT(torch.nn.Module):
    """Wrapper around ``WanVAE_._encode_chunk_impl`` for ``torch.export``.

    Absorbs the ``(mean, inv_std)`` scale as registered buffers so the
    exported signature is just ``(x_chunk, feat_cache)``.  A separate
    wrapper instance (and export) is created per ``cache_t`` because the
    ``None``-pattern in ``feat_cache`` differs between ``cache_t=0``
    (all ``None``) and ``cache_t>=1`` (some tensors, some ``None``).
    """

    # ``register_buffer`` is opaque to type checkers, which then resolve these
    # through ``nn.Module.__getattr__`` as ``Tensor | Module``; declare them.
    scale_mean: torch.Tensor
    scale_inv_std: torch.Tensor

    def __init__(
        self,
        vae_model: torch.nn.Module,
        scale_mean: torch.Tensor,
        scale_inv_std: torch.Tensor,
    ) -> None:
        super().__init__()
        self.vae: torch.nn.Module = vae_model
        self.register_buffer("scale_mean", scale_mean.clone())
        self.register_buffer("scale_inv_std", scale_inv_std.clone())

    def forward(
        self,
        x_chunk: torch.Tensor,
        feat_cache: list[torch.Tensor | None],
    ) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        return self.vae._encode_chunk_impl(
            x_chunk,
            feat_cache,
            (self.scale_mean, self.scale_inv_std),
        )

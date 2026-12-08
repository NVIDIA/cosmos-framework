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

"""Small DiT over radar tokenizer latents ``[B, C, T, H, W]`` (one scan per latent frame).

Tokenisation mirrors the Cosmos3 radar path: a linear projection of non-overlapping ``p x p`` spatial
patches (no temporal patching), 3D rotary positions on ``(frame, row, col)`` and a linear
un-patchify head. Conditioning is a per-frame flow time ``t`` (adaLN-zero), so clean prefix frames
carry ``t = 0`` while generated frames carry the sampled noise level.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class TinyDiTConfig:
    latent_channels: int
    patch: int = 2
    width: int = 1024
    depth: int = 12
    heads: int = 16
    mlp_ratio: float = 4.0
    time_freq_dim: int = 256
    rope_theta: float = 10000.0
    cond_channels: int = (
        0  # [proxy-map] clean per-frame control latents concatenated on channels at the patch embed (0: none)
    )

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def token_dim(self) -> int:
        return self.latent_channels * self.patch * self.patch


def _rope_split(head_dim: int) -> tuple[int, int, int]:
    """Rotary dims for (time, row, col): even sizes summing to ``head_dim``; time gets about a quarter."""
    if head_dim % 2:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    time_dim = 2 * max(1, head_dim // 8)
    rest = head_dim - time_dim
    row_dim = 2 * (rest // 4)
    col_dim = rest - row_dim
    return time_dim, row_dim, col_dim


def rope_3d(frames: int, rows: int, cols: int, head_dim: int, theta: float, device: torch.device) -> torch.Tensor:
    """Angles ``[frames*rows*cols, head_dim/2]`` for tokens ordered (frame, row, col)."""
    angles = []
    for size, dim, axis in zip((frames, rows, cols), _rope_split(head_dim), range(3), strict=True):
        inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
        pos = torch.arange(size, device=device, dtype=torch.float32)
        ang = torch.outer(pos, inv)  # [size, dim/2]
        shape = [1, 1, 1, ang.shape[1]]
        shape[axis] = size
        angles.append(ang.reshape(shape).expand(frames, rows, cols, ang.shape[1]))
    return torch.cat(angles, dim=-1).reshape(frames * rows * cols, head_dim // 2)


def apply_rope(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of ``x`` ``[B, heads, N, head_dim]`` by ``angles`` ``[N, head_dim/2]``."""
    x1, x2 = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = angles.cos(), angles.sin()
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    return out.to(dtype=x.dtype)


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of flow time ``t`` in ``[0, 1]`` (scaled by 1000, as diffusion timesteps)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[..., None] * freqs
    return torch.cat((torch.cos(args), torch.sin(args)), dim=-1)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, width))
        self.modulation = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, angles: torch.Tensor, tokens_per_frame: int) -> torch.Tensor:
        # cond: [B, T, width] per-frame conditioning -> per-token modulation by repeating over the frame's tokens.
        mod = self.modulation(F.silu(cond)).repeat_interleave(tokens_per_frame, dim=1)  # [B, N, 6*width]
        shift1, scale1, gate1, shift2, scale2, gate2 = mod.chunk(6, dim=-1)
        h = self.norm1(x) * (1 + scale1) + shift1
        b, n, w = h.shape
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        q = apply_rope(self.q_norm(q), angles)
        k = apply_rope(self.k_norm(k), angles)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, w)
        x = x + gate1 * self.proj(attn)
        h = self.norm2(x) * (1 + scale2) + shift2
        return x + gate2 * self.mlp(h)


class TinyRadarDiT(nn.Module):
    """Velocity field ``v(x_t, t)`` for latents ``[B, C, T, H, W]`` with per-frame flow time ``t`` ``[B, T]``."""

    def __init__(self, config: TinyDiTConfig) -> None:
        super().__init__()
        if config.width % config.heads:
            raise ValueError(f"width {config.width} must be divisible by heads {config.heads}")
        self.config = config
        self.patch_embed = nn.Linear(
            config.token_dim + config.cond_channels * config.patch * config.patch, config.width
        )
        self.time_embed = nn.Sequential(
            nn.Linear(config.time_freq_dim, config.width), nn.SiLU(), nn.Linear(config.width, config.width)
        )
        self.blocks = nn.ModuleList(Block(config.width, config.heads, config.mlp_ratio) for _ in range(config.depth))
        self.final_norm = nn.LayerNorm(config.width, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Linear(config.width, 2 * config.width)
        self.head = nn.Linear(config.width, config.token_dim)
        for module in (self.final_modulation, self.head):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def patchify(self, x: torch.Tensor, channels: int | None = None) -> torch.Tensor:
        """``[B, C, T, H, W]`` -> ``[B, T*(H/p)*(W/p), C*p*p]`` in (frame, row, col) order."""
        b, c, t, h, w = x.shape
        p = self.config.patch
        if c != (self.config.latent_channels if channels is None else channels) or h % p or w % p:
            raise ValueError(
                f"latent {tuple(x.shape)} does not match channels {self.config.latent_channels} / patch {p}"
            )
        x = x.reshape(b, c, t, h // p, p, w // p, p).permute(0, 2, 3, 5, 1, 4, 6)
        return x.reshape(b, t * (h // p) * (w // p), c * p * p)

    def unpatchify(self, tokens: torch.Tensor, frames: int, height: int, width: int) -> torch.Tensor:
        p = self.config.patch
        c = self.config.latent_channels
        b = tokens.shape[0]
        x = tokens.reshape(b, frames, height // p, width // p, c, p, p).permute(0, 4, 1, 2, 5, 3, 6)
        return x.reshape(b, c, frames, height, width)

    def forward(self, x: torch.Tensor, t: torch.Tensor, control: torch.Tensor | None = None) -> torch.Tensor:
        """``control`` [proxy-map]: ``[B, cond_channels, T, H, W]`` clean control latents (e.g. the HD map encoded by the same tokenizer),
        required iff ``cond_channels > 0``; zeros = control dropped."""
        b, _, frames, height, width = x.shape
        if t.shape != (b, frames):
            raise ValueError(f"t must be [B, T] = {(b, frames)}, got {tuple(t.shape)}")
        p = self.config.patch
        tokens_per_frame = (height // p) * (width // p)
        if self.config.cond_channels:
            if control is None or control.shape[1] != self.config.cond_channels or control.shape[2:] != x.shape[2:]:
                raise ValueError(f"control must be [B, {self.config.cond_channels}, T, H, W] matching x")
            h = self.patch_embed(
                torch.cat([self.patchify(x), self.patchify(control.to(x.dtype), self.config.cond_channels)], dim=-1)
            )
        else:
            if control is not None:
                raise ValueError("this model has no control input (cond_channels = 0)")
            h = self.patch_embed(self.patchify(x))
        cond = self.time_embed(timestep_embedding(t, self.config.time_freq_dim).to(h.dtype))  # [B, T, width]
        angles = rope_3d(
            frames, height // p, width // p, self.config.width // self.config.heads, self.config.rope_theta, x.device
        )
        for block in self.blocks:
            h = block(h, cond, angles, tokens_per_frame)
        shift, scale = self.final_modulation(F.silu(cond)).repeat_interleave(tokens_per_frame, dim=1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1 + scale) + shift
        return self.unpatchify(self.head(h), frames, height, width)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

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

"""Facebook DiT-style latent image transformer backend.

This module implements the DiT-XL/2 architecture shape from
https://github.com/facebookresearch/DiT while keeping the code self-contained
for the Cosmos3 DiT training wrapper. It intentionally predicts one velocity
tensor, not learned sigma, because the surrounding training recipe uses
rectified-flow velocity targets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FacebookDiTModelConfig:
    """Network-only config for a Facebook DiT-style latent image transformer."""

    latent_patch_size: int = 2
    latent_channel_size: int = 4
    max_latent_h: int = 16
    max_latent_w: int = 16
    timestep_scale: float = 0.001
    hidden_size: int = 1152
    depth: int = 28
    num_heads: int = 16
    mlp_ratio: float = 4.0
    frequency_embedding_size: int = 256
    num_classes: int = 1000
    null_class_id: int = 1000
    use_qk_norm: bool = False


def _modulate_layernorm_output(
    hidden_states: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:  # hidden_states: [B,N,H], shift: [B,H], scale: [B,H], returns [B,N,H]
    return hidden_states * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)  # [B,N,H]


def _zero_linear(linear: nn.Linear) -> None:
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


def _rms_normalize_last_dim(
    hidden_states: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:  # hidden_states: [...,D], returns [...,D]
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float()  # [...,D]
    variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)  # [...,1]
    hidden_states = hidden_states * torch.rsqrt(variance + eps)  # [...,D]
    return hidden_states.to(dtype=input_dtype)  # [...,D]


def _get_1d_sincos_pos_embed(embed_dim: int, positions: torch.Tensor) -> torch.Tensor:
    if embed_dim % 2 != 0:
        raise ValueError(f"1D sin-cos embedding dimension must be even, got {embed_dim}.")
    omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=positions.device)  # [D/2]
    omega = omega / float(embed_dim // 2)  # [D/2]
    omega = 1.0 / (10000.0**omega)  # [D/2]
    out = torch.einsum("n,d->nd", positions.reshape(-1).float(), omega)  # [N,D/2]
    pos_embed = torch.cat([out.sin(), out.cos()], dim=1)  # [N,D]
    return pos_embed


def _get_2d_sincos_pos_embed(
    embed_dim: int,
    grid_h: int,
    grid_w: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:  # returns [1,N,H]
    if embed_dim % 4 != 0:
        raise ValueError(f"2D sin-cos embedding dimension must be divisible by 4, got {embed_dim}.")
    h_positions = torch.arange(grid_h, dtype=torch.float32, device=device)  # [H_p]
    w_positions = torch.arange(grid_w, dtype=torch.float32, device=device)  # [W_p]
    grid_w_values, grid_h_values = torch.meshgrid(
        w_positions,
        h_positions,
        indexing="xy",
    )  # [H_p,W_p] each
    h_embed = _get_1d_sincos_pos_embed(embed_dim // 2, grid_h_values.reshape(-1))  # [N,H/2]
    w_embed = _get_1d_sincos_pos_embed(embed_dim // 2, grid_w_values.reshape(-1))  # [N,H/2]
    pos_embed = torch.cat([h_embed, w_embed], dim=1).unsqueeze(0).to(dtype=dtype)  # [1,N,H]
    return pos_embed


class FacebookDiTTimestepEmbedder(nn.Module):
    """Scalar timestep embedder from the DiT architecture."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        positions = torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)  # [D/2]
        freqs = torch.exp(-math.log(max_period) * positions / half)  # [D/2]
        args = timesteps[:, None].float() * freqs[None]  # [B,D/2]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [B,D]
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)  # [B,D+1]
        return embedding

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:  # timesteps: [B], returns [B,H]
        timestep_freqs = self.timestep_embedding(timesteps, self.frequency_embedding_size)  # [B,F]
        timestep_embeds = self.mlp(timestep_freqs)  # [B,H]
        return timestep_embeds


class FacebookDiTSelfAttention(nn.Module):
    """DiT-style full self-attention over latent image patch tokens."""

    def __init__(self, hidden_size: int, num_heads: int, use_qk_norm: bool = False) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by num_heads={num_heads}.")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.use_qk_norm = use_qk_norm
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.q_norm_scale: nn.Parameter | None
        self.k_norm_scale: nn.Parameter | None
        if self.use_qk_norm:
            self.q_norm_scale = nn.Parameter(torch.ones(self.num_heads, self.head_dim))  # [A,D]
            self.k_norm_scale = nn.Parameter(torch.ones(self.num_heads, self.head_dim))  # [A,D]
        else:
            self.q_norm_scale = None
            self.k_norm_scale = None

    def reset_qk_norm_parameters(self) -> None:
        if self.q_norm_scale is not None:
            nn.init.ones_(self.q_norm_scale)  # [A,D]
        if self.k_norm_scale is not None:
            nn.init.ones_(self.k_norm_scale)  # [A,D]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:  # hidden_states: [B,N,H], returns [B,N,H]
        batch, num_tokens, hidden_size = hidden_states.shape
        qkv = self.qkv(hidden_states)  # [B,N,3H]
        qkv = qkv.reshape(batch, num_tokens, 3, self.num_heads, self.head_dim)  # [B,N,3,A,D]
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3,B,A,N,D]
        query, key, value = qkv.unbind(0)  # [B,A,N,D] each
        if self.use_qk_norm:
            if self.q_norm_scale is None or self.k_norm_scale is None:
                raise RuntimeError("QK norm scales must be initialized when use_qk_norm=True.")
            q_norm_scale = self.q_norm_scale.to(dtype=query.dtype)  # [A,D]
            k_norm_scale = self.k_norm_scale.to(dtype=key.dtype)  # [A,D]
            query = _rms_normalize_last_dim(query) * q_norm_scale.unsqueeze(0).unsqueeze(2)  # [B,A,N,D]
            key = _rms_normalize_last_dim(key) * k_norm_scale.unsqueeze(0).unsqueeze(2)  # [B,A,N,D]
        attn_output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=False,
        )  # [B,A,N,D]
        attn_output = attn_output.transpose(1, 2).reshape(batch, num_tokens, hidden_size)  # [B,N,H]
        output = self.proj(attn_output)  # [B,N,H]
        return output


class FacebookDiTMLP(nn.Module):
    """DiT feed-forward block using approximate GELU."""

    def __init__(self, hidden_size: int, mlp_ratio: float) -> None:
        super().__init__()
        mlp_hidden_size = int(hidden_size * mlp_ratio)
        self.fc1 = nn.Linear(hidden_size, mlp_hidden_size, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(mlp_hidden_size, hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:  # hidden_states: [B,N,H], returns [B,N,H]
        hidden_states = self.fc1(hidden_states)  # [B,N,I]
        hidden_states = self.act(hidden_states)  # [B,N,I]
        hidden_states = self.fc2(hidden_states)  # [B,N,H]
        return hidden_states


class FacebookDiTBlock(nn.Module):
    """A DiT block with adaLN-zero conditioning."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float,
        use_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = FacebookDiTSelfAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            use_qk_norm=use_qk_norm,
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = FacebookDiTMLP(hidden_size=hidden_size, mlp_ratio=mlp_ratio)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def init_adaln_weights(self) -> None:
        _zero_linear(self.adaLN_modulation[-1])

    def forward(
        self,
        hidden_states: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:  # hidden_states: [B,N,H], cond: [B,H], returns [B,N,H]
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond).chunk(
            6, dim=1
        )  # [B,H] each

        residual = hidden_states  # [B,N,H]
        hidden_states = self.norm1(hidden_states)  # [B,N,H]
        hidden_states = _modulate_layernorm_output(hidden_states, shift_attn, scale_attn)  # [B,N,H]
        hidden_states = self.attn(hidden_states)  # [B,N,H]
        hidden_states = residual + gate_attn.unsqueeze(1) * hidden_states  # [B,N,H]

        residual = hidden_states  # [B,N,H]
        hidden_states = self.norm2(hidden_states)  # [B,N,H]
        hidden_states = _modulate_layernorm_output(hidden_states, shift_mlp, scale_mlp)  # [B,N,H]
        hidden_states = self.mlp(hidden_states)  # [B,N,H]
        hidden_states = residual + gate_mlp.unsqueeze(1) * hidden_states  # [B,N,H]
        return hidden_states


class FacebookDiTFinalLayer(nn.Module):
    """Final adaLN projection from hidden patch tokens to latent patches."""

    def __init__(self, hidden_size: int, patch_latent_dim: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_latent_dim, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def init_adaln_weights(self) -> None:
        _zero_linear(self.adaLN_modulation[-1])
        _zero_linear(self.linear)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:  # hidden_states: [B,N,H], cond: [B,H], returns [B,N,D_patch]
        shift, scale = self.adaLN_modulation(cond).chunk(2, dim=1)  # [B,H] each
        hidden_states = self.norm_final(hidden_states)  # [B,N,H]
        hidden_states = _modulate_layernorm_output(hidden_states, shift, scale)  # [B,N,H]
        pred_patches = self.linear(hidden_states)  # [B,N,D_patch]
        return pred_patches


class FacebookDiTModel(nn.Module):
    """Latent image DiT with Facebook DiT-XL/2-style blocks."""

    _no_split_modules = ["FacebookDiTBlock"]  # noqa: RUF012

    def __init__(self, config: FacebookDiTModelConfig) -> None:
        super().__init__()
        if config.hidden_size % 4 != 0:
            raise ValueError(
                f"2D sin-cos position embedding requires hidden_size divisible by 4, got {config.hidden_size}."
            )
        self.config = config
        self.hidden_size = config.hidden_size
        self.latent_patch_size = config.latent_patch_size
        self.latent_channel = config.latent_channel_size
        self.patch_latent_dim = self.latent_patch_size**2 * self.latent_channel
        self.num_patches = config.max_latent_h * config.max_latent_w
        self.num_classes = config.num_classes
        self.null_class_id = config.null_class_id
        self.timestep_scale = config.timestep_scale

        self.x_embedder = nn.Linear(self.patch_latent_dim, self.hidden_size, bias=True)
        self.t_embedder = FacebookDiTTimestepEmbedder(
            hidden_size=self.hidden_size,
            frequency_embedding_size=config.frequency_embedding_size,
        )
        class_vocab_size = max(config.num_classes, config.null_class_id + 1)
        self.y_embedder = nn.Embedding(class_vocab_size, self.hidden_size)
        self.register_buffer(
            "pos_embed",
            torch.empty(1, self.num_patches, self.hidden_size),  # [1,N,H]
            persistent=False,
        )
        self.layers = nn.ModuleList(
            [
                FacebookDiTBlock(
                    hidden_size=self.hidden_size,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    use_qk_norm=config.use_qk_norm,
                )
                for _ in range(config.depth)
            ]
        )
        self.final_layer = FacebookDiTFinalLayer(
            hidden_size=self.hidden_size,
            patch_latent_dim=self.patch_latent_dim,
        )

    def _basic_init(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, FacebookDiTSelfAttention):
            module.reset_qk_norm_parameters()

    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        del buffer_device
        self.apply(self._basic_init)
        fixed_pos_embed = _get_2d_sincos_pos_embed(
            embed_dim=self.hidden_size,
            grid_h=self.config.max_latent_h,
            grid_w=self.config.max_latent_w,
            device=self.pos_embed.device,
            dtype=self.pos_embed.dtype,
        )  # [1,N,H]
        self.pos_embed.copy_(fixed_pos_embed)  # [1,N,H]

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.y_embedder.weight, std=0.02)
        for layer in self.layers:
            layer.init_adaln_weights()
        self.final_layer.init_adaln_weights()

    def patchify(self, latents: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        batch, channels, frames, height, width = latents.shape
        if channels != self.latent_channel:
            raise ValueError(f"Expected latent_channel={self.latent_channel}, got {channels}.")
        if frames != 1:
            raise ValueError(f"FacebookDiTModel supports image latents with T=1, got T={frames}.")
        if height % self.latent_patch_size != 0 or width % self.latent_patch_size != 0:
            raise ValueError(
                f"Latent H/W must be divisible by patch size {self.latent_patch_size}, got {(height, width)}."
            )

        patch_h = height // self.latent_patch_size
        patch_w = width // self.latent_patch_size
        if patch_h != self.config.max_latent_h or patch_w != self.config.max_latent_w:
            raise ValueError(
                f"FacebookDiTModel expects fixed latent patch grid "
                f"{(self.config.max_latent_h, self.config.max_latent_w)}, got {(patch_h, patch_w)}."
            )
        latents = latents.reshape(
            batch,
            channels,
            frames,
            patch_h,
            self.latent_patch_size,
            patch_w,
            self.latent_patch_size,
        )  # [B,C,T,H_p,p,W_p,p]
        patches = torch.einsum("bcthpwq->bthwpqc", latents).reshape(
            batch,
            frames * patch_h * patch_w,
            self.patch_latent_dim,
        )  # [B,N,D_patch]
        return patches, (frames, patch_h, patch_w)

    def unpatchify(
        self,
        patches: torch.Tensor,
        latent_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        batch = patches.shape[0]
        frames, patch_h, patch_w = latent_shape
        patches = patches.reshape(
            batch,
            frames,
            patch_h,
            patch_w,
            self.latent_patch_size,
            self.latent_patch_size,
            self.latent_channel,
        )  # [B,T,H_p,W_p,p,p,C]
        latents = torch.einsum("bthwpqc->bcthpwq", patches).reshape(
            batch,
            self.latent_channel,
            frames,
            patch_h * self.latent_patch_size,
            patch_w * self.latent_patch_size,
        )  # [B,C,T,H,W]
        return latents

    def forward(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        class_ids: torch.Tensor,
    ) -> torch.Tensor:  # noisy_latents: [B,C,T,H,W], timesteps: [B], class_ids: [B], returns [B,C,T,H,W]
        image_patches, latent_shape = self.patchify(noisy_latents)  # [B,N,D_patch], (T,H_p,W_p)
        hidden_states = self.x_embedder(image_patches)  # [B,N,H]
        hidden_states = hidden_states + self.pos_embed.to(dtype=hidden_states.dtype)  # [B,N,H]

        batch, num_image_tokens, _ = hidden_states.shape
        if class_ids.shape != (batch,):
            raise ValueError(f"Expected class_ids shape {(batch,)}, got {tuple(class_ids.shape)}.")
        valid_class_ids = (class_ids >= 0) & ((class_ids < self.num_classes) | (class_ids == self.null_class_id))  # [B]
        if not bool(valid_class_ids.all().item()):
            raise ValueError(
                f"class_ids must be in [0, {self.num_classes - 1}] or equal null_class_id="
                f"{self.null_class_id}, got {class_ids.tolist()}."
            )
        if num_image_tokens != self.num_patches:
            raise ValueError(f"Expected {self.num_patches} image tokens, got {num_image_tokens}.")

        scaled_timesteps = timesteps * self.timestep_scale  # [B]
        timestep_embeds = self.t_embedder(scaled_timesteps).to(hidden_states.dtype)  # [B,H]
        class_embeds = self.y_embedder(class_ids).to(hidden_states.dtype)  # [B,H]
        cond = timestep_embeds + class_embeds  # [B,H]

        for layer in self.layers:
            hidden_states = layer(hidden_states, cond)  # [B,N,H]
        pred_patches = self.final_layer(hidden_states, cond)  # [B,N,D_patch]
        return self.unpatchify(pred_patches, latent_shape)  # [B,C,T,H,W]

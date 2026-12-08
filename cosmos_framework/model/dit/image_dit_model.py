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

"""Image-only latent DiT training with configurable dense LLM backbones."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

try:
    from cosmos_framework.model.dit.qwen3_dit import Qwen3DiTBlock
    from cosmos_framework.model.reasoner.llm.qwen3.configuration_qwen3 import Qwen3Config
    from cosmos_framework.model.reasoner.llm.qwen3.qwen3 import Qwen3RMSNorm

    _QWEN_IMPORT_ERROR: ImportError | None = None
except ImportError as error:
    _QWEN_IMPORT_ERROR = error

    class Qwen3Config:  # type: ignore[no-redef]
        """Fallback placeholder so this module remains importable without Qwen dependencies."""

    class Qwen3RMSNorm(nn.Module):  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            raise ImportError("Qwen3 dependencies are required for DiTModel.") from _QWEN_IMPORT_ERROR

    class Qwen3DiTBlock(nn.Module):  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            super().__init__()
            raise ImportError("Qwen3 dependencies are required for DiTModel.") from _QWEN_IMPORT_ERROR


try:
    from cosmos_framework.model.reasoner.llm.experimental.deepseekv3.configuration_deepseek_v3 import (  # noqa: I001 - preserve source optional-import order
        DeepseekV3Config,
    )
    from cosmos_framework.model.reasoner.llm.experimental.deepseekv3.deepseek_v3 import (
        DeepseekV3RMSNorm,
    )
    from cosmos_framework.model.dit.deepseek_v3_dit import DeepseekV3DiTBlock

    _DEEPSEEK_IMPORT_ERROR: ImportError | None = None
except ImportError as error:
    _DEEPSEEK_IMPORT_ERROR = error

    class DeepseekV3Config:  # type: ignore[no-redef]
        """Fallback placeholder so this module remains importable without DeepSeek-V3 dependencies."""

    class DeepseekV3RMSNorm(nn.Module):  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            raise ImportError("DeepSeek-V3 dependencies are required for DiTModel.") from _DEEPSEEK_IMPORT_ERROR

    class DeepseekV3DiTBlock(nn.Module):  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            super().__init__()
            raise ImportError("DeepSeek-V3 dependencies are required for DiTModel.") from _DEEPSEEK_IMPORT_ERROR


try:
    from cosmos_framework.model.dit.gptoss_dit import GptOssDiTBlock
    from cosmos_framework.model.reasoner.llm.experimental.gptoss.configuration_gptoss import (
        GptOssConfig,
    )

    _GPTOSS_IMPORT_ERROR: ImportError | None = None
except ImportError as error:
    _GPTOSS_IMPORT_ERROR = error

    class GptOssConfig:  # type: ignore[no-redef]
        """Fallback placeholder so this module remains importable without GPT-OSS dependencies."""

    class GptOssDiTBlock(nn.Module):  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            super().__init__()
            raise ImportError("GPT-OSS dependencies are required for DiTModel.") from _GPTOSS_IMPORT_ERROR


try:
    from cosmos_framework.model.dit.gemma4_dit import Gemma4DiTBlock
    from cosmos_framework.model.reasoner.llm.experimental.gemma4.configuration_gemma4 import (
        Gemma4TextConfig,
    )
    from cosmos_framework.model.reasoner.llm.experimental.gemma4.gemma4 import Gemma4RMSNorm

    _GEMMA4_IMPORT_ERROR: ImportError | None = None
except ImportError as error:
    _GEMMA4_IMPORT_ERROR = error

    class Gemma4TextConfig:  # type: ignore[no-redef]
        """Fallback placeholder so this module remains importable without Gemma4 dependencies."""

    class Gemma4RMSNorm(nn.Module):  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            raise ImportError("Gemma4 dependencies are required for DiTModel.") from _GEMMA4_IMPORT_ERROR

    class Gemma4DiTBlock(nn.Module):  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            super().__init__()
            raise ImportError("Gemma4 dependencies are required for DiTModel.") from _GEMMA4_IMPORT_ERROR


SUPPORTED_DIT_BACKBONES = (
    "qwen3",
    "deepseekv3",
    "deepseek_v3",
    "gptoss",
    "gpt_oss",
    "gemma4",
    "gemma4_e2b",
    "facebook_dit",
    "facebook_dit_xl2",
)
DIT_NO_SPLIT_MODULES = [
    "Qwen3DiTBlock",
    "DeepseekV3DiTBlock",
    "GptOssDiTBlock",
    "Gemma4DiTBlock",
    "FacebookDiTBlock",
]


def _normalize_model_key(model_key: str) -> str:
    aliases = {
        "deepseek_v3": "deepseekv3",
        "gpt_oss": "gptoss",
        "gemma4_e2b": "gemma4",
        "facebook_dit_xl2": "facebook_dit",
    }
    return aliases.get(model_key, model_key)


@dataclass
class DiTModelConfig:
    """Network-only config for image latent DiT."""

    backbone_key: str = "qwen3"
    latent_patch_size: int = 2
    latent_channel_size: int = 16
    max_latent_h: int = 16
    max_latent_w: int = 16
    timestep_scale: float = 0.001
    num_classes: int = 1000
    null_class_id: int = 1000
    rope_theta: float = 10000.0


class DiTTimestepEmbedder(nn.Module):
    """DiT timestep embedder kept local to avoid importing multimodal modeling utilities."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.hidden_size = hidden_size

    def _init_weights(self) -> None:
        std = 1.0 / math.sqrt(self.frequency_embedding_size)
        nn.init.trunc_normal_(self.mlp[0].weight, std=std, a=-3 * std, b=3 * std)
        nn.init.zeros_(self.mlp[0].bias)

        std = 1.0 / math.sqrt(self.hidden_size)
        nn.init.trunc_normal_(self.mlp[2].weight, std=std, a=-3 * std, b=3 * std)
        nn.init.zeros_(self.mlp[2].bias)

    @staticmethod
    def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device) / half
        )  # [D/2]
        args = timesteps[:, None].float() * freqs[None]  # [B,D/2]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [B,D]
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)  # [B,D+1]
        return embedding

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:  # timesteps: [B], returns [B,H]
        timestep_freqs = self.timestep_embedding(timesteps, self.frequency_embedding_size)  # [B,F]
        timestep_embeds = self.mlp(timestep_freqs)  # [B,H]
        return timestep_embeds


def _modulate_rmsnorm_output(
    hidden_states: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:  # hidden_states: [B,N,H], shift: [B,H], scale: [B,H], returns [B,N,H]
    return hidden_states * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)  # [B,N,H]


def _zero_linear(linear: nn.Linear) -> None:
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


class DiTModel(nn.Module):
    """Latent DiT over image patch tokens with backbone-specific adaLN-zero decoder blocks."""

    _no_split_modules = DIT_NO_SPLIT_MODULES  # noqa: RUF012

    def __init__(self, model_config: Any, config: DiTModelConfig) -> None:
        super().__init__()
        if getattr(model_config, "_attn_implementation", None) is None:
            model_config._attn_implementation = "eager"
        self.model_config = model_config
        self.config = config
        self.backbone_key = _normalize_model_key(config.backbone_key)
        if self.backbone_key == "qwen3":
            block_cls = Qwen3DiTBlock
            norm_cls = Qwen3RMSNorm
        elif self.backbone_key == "deepseekv3":
            block_cls = DeepseekV3DiTBlock
            norm_cls = DeepseekV3RMSNorm
        elif self.backbone_key == "gptoss":
            block_cls = GptOssDiTBlock
            norm_cls = Qwen3RMSNorm
        elif self.backbone_key == "gemma4":
            block_cls = Gemma4DiTBlock
            norm_cls = Gemma4RMSNorm
        else:
            raise ValueError(f"Unsupported DiT backbone '{config.backbone_key}'. Supported: {SUPPORTED_DIT_BACKBONES}.")
        self.norm_cls = norm_cls
        self.hidden_size: int = model_config.hidden_size
        self.head_dim: int = getattr(model_config, "head_dim", self.hidden_size // model_config.num_attention_heads)
        if self.head_dim % 4 != 0:
            raise ValueError(f"2D RoPE requires head_dim to be divisible by 4, got {self.head_dim}.")
        self.latent_patch_size: int = config.latent_patch_size
        self.latent_channel: int = config.latent_channel_size
        self.patch_latent_dim: int = self.latent_patch_size**2 * self.latent_channel
        self.timestep_scale: float = config.timestep_scale
        self.num_classes: int = config.num_classes
        self.null_class_id: int = config.null_class_id

        self.time_embedder = DiTTimestepEmbedder(self.hidden_size)
        class_vocab_size = max(config.num_classes, config.null_class_id + 1)
        self.class_embedder = nn.Embedding(class_vocab_size, self.hidden_size)
        self.cond_mlp = nn.Sequential(nn.SiLU(), nn.Linear(self.hidden_size, self.hidden_size, bias=True))
        self.vae2llm = nn.Linear(self.patch_latent_dim, self.hidden_size)
        self.layers = nn.ModuleList(
            [block_cls(model_config, layer_idx) for layer_idx in range(model_config.num_hidden_layers)]
        )
        self.norm = norm_cls(self.hidden_size, eps=model_config.rms_norm_eps)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(self.hidden_size, 2 * self.hidden_size, bias=True))
        self.llm2vae = nn.Linear(self.hidden_size, self.patch_latent_dim)

    def _init_backbone_style_weights(self, module: nn.Module) -> None:
        std = self.model_config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, self.norm_cls) and hasattr(module, "weight"):
            module.weight.data.fill_(1.0)
        if hasattr(module, "layer_scalar"):
            module.layer_scalar.data.fill_(1.0)

    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        del buffer_device
        self.apply(self._init_backbone_style_weights)
        self.time_embedder._init_weights()

        std = 1.0 / math.sqrt(self.patch_latent_dim)
        nn.init.trunc_normal_(self.vae2llm.weight, std=std, a=-3 * std, b=3 * std)
        nn.init.zeros_(self.vae2llm.bias)
        for layer in self.layers:
            layer.init_adaln_weights()
        _zero_linear(self.final_adaln[-1])
        _zero_linear(self.llm2vae)

    def patchify(self, latents: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Patchify fixed-size image latents."""
        batch, channels, frames, height, width = latents.shape
        if channels != self.latent_channel:
            raise ValueError(f"Expected latent_channel={self.latent_channel}, got {channels}.")
        if frames != 1:
            raise ValueError(f"DiTModel supports image latents with T=1, got T={frames}.")
        if height % self.latent_patch_size != 0 or width % self.latent_patch_size != 0:
            raise ValueError(
                f"Latent H/W must be divisible by patch size {self.latent_patch_size}, got {(height, width)}."
            )

        patch_h = height // self.latent_patch_size
        patch_w = width // self.latent_patch_size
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
        )  # [B,N_img,D_patch]
        return patches, (frames, patch_h, patch_w)

    def unpatchify(
        self,
        patches: torch.Tensor,
        latent_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        """Invert patchify for fixed-size image latents."""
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

    def _build_2d_rope(
        self,
        batch_size: int,
        patch_h: int,
        patch_w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:  # returns ([B,N,head_dim], [B,N,head_dim])
        if patch_h > self.config.max_latent_h or patch_w > self.config.max_latent_w:
            raise ValueError(
                f"Latent patch grid {(patch_h, patch_w)} exceeds max "
                f"{(self.config.max_latent_h, self.config.max_latent_w)}."
            )
        axis_dim = self.head_dim // 2
        dim_range = torch.arange(0, axis_dim, 2, device=device, dtype=torch.float32) / axis_dim  # [head_dim/4]
        inv_freq = 1.0 / (float(self.config.rope_theta) ** dim_range)  # [head_dim/4]
        h_pos = torch.arange(patch_h, device=device, dtype=torch.float32)  # [H_p]
        w_pos = torch.arange(patch_w, device=device, dtype=torch.float32)  # [W_p]
        h_freqs = torch.outer(h_pos, inv_freq)  # [H_p,head_dim/4]
        w_freqs = torch.outer(w_pos, inv_freq)  # [W_p,head_dim/4]
        h_grid = h_freqs[:, None, :].expand(patch_h, patch_w, -1)  # [H_p,W_p,head_dim/4]
        w_grid = w_freqs[None, :, :].expand(patch_h, patch_w, -1)  # [H_p,W_p,head_dim/4]
        freqs = torch.cat([h_grid, w_grid], dim=-1).reshape(patch_h * patch_w, self.head_dim // 2)  # [N,head_dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [N,head_dim]
        cos = emb.cos().unsqueeze(0).expand(batch_size, -1, -1).to(dtype=dtype)  # [B,N,head_dim]
        sin = emb.sin().unsqueeze(0).expand(batch_size, -1, -1).to(dtype=dtype)  # [B,N,head_dim]
        return cos, sin

    def forward(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        class_ids: torch.Tensor,
    ) -> torch.Tensor:  # noisy_latents: [B,C,T,H,W], timesteps: [B], class_ids: [B], returns [B,C,T,H,W]
        """Predict rectified-flow velocity for image latents."""
        image_patches, latent_shape = self.patchify(noisy_latents)  # [B,N_img,D_patch], (T,H_p,W_p)
        hidden_states = self.vae2llm(image_patches)  # [B,N_img,H]

        batch, num_image_tokens, _ = hidden_states.shape
        if class_ids.shape != (batch,):
            raise ValueError(f"Expected class_ids shape {(batch,)}, got {tuple(class_ids.shape)}.")
        valid_class_ids = (class_ids >= 0) & ((class_ids < self.num_classes) | (class_ids == self.null_class_id))  # [B]
        if not bool(valid_class_ids.all().item()):
            raise ValueError(
                f"class_ids must be in [0, {self.num_classes - 1}] or equal null_class_id="
                f"{self.null_class_id}, got {class_ids.tolist()}."
            )
        if num_image_tokens != latent_shape[1] * latent_shape[2]:
            raise ValueError("Image token count does not match the latent patch grid.")

        scaled_timesteps = timesteps * self.timestep_scale  # [B]
        timestep_embeds = self.time_embedder(scaled_timesteps).to(hidden_states.dtype)  # [B,H]
        class_embeds = self.class_embedder(class_ids).to(hidden_states.dtype)  # [B,H]
        cond = self.cond_mlp(timestep_embeds + class_embeds)  # [B,H]
        position_embeddings = self._build_2d_rope(
            batch_size=batch,
            patch_h=latent_shape[1],
            patch_w=latent_shape[2],
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )  # ([B,N_img,head_dim], [B,N_img,head_dim])

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                cond=cond,
                attention_mask=None,
                position_embeddings=position_embeddings,
            )[0]  # [B,N_img,H]

        hidden_states = self.norm(hidden_states)  # [B,N_img,H]
        shift, scale = self.final_adaln(cond).chunk(2, dim=1)  # [B,H], [B,H]
        hidden_states = _modulate_rmsnorm_output(hidden_states, shift, scale)  # [B,N_img,H]
        pred_patches = self.llm2vae(hidden_states)  # [B,N_img,D_patch]
        return self.unpatchify(pred_patches, latent_shape)  # [B,C,T,H,W]

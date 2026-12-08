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

"""Radar tokenizer training pipeline: the registered RadarTransformerVAE, loss module and latent-stat buffers.

The state owner of the split training/model.py RadarTokenizerModel (OWNERSHIP_MAP M-6.15, in the form of the LiDAR
pipeline of RF-024T P2); its objective, steps and optimizer construction are RadarTokenizerExecutor's (executor.py).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.checkpoint.tokenizer_lidar import load_artifact, warm_start_network
from cosmos_framework.configs.core import instantiate
from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import (
    NUM_CHANNELS_PLUS_A,
    phase_to_plus_a,
    plus_a_to_phase,
    validate_plus_a_checkpoint,
)
from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import REPRESENTATION as PHASE_PLUS_A
from cosmos_framework.data.tokenizer.radar.grid import MASK, NUM_CHANNELS
from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import (
    CausalTemporalAttention,
    CircularNeighborhoodSelfAttentionBlock,
    GlobalSelfAttentionBlock,
    Joint3DSelfAttention,
)
from cosmos_framework.model.tokenizer.radar.normalization import radar_to_network
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.io.tokenizer.radar_paths import s3_backend_args
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.manifests.radar_tokenizer import DEFAULT_LATENT_CH
from cosmos_framework.trainer.optimization.ema import PowerEMATracker
from cosmos_framework.trainer.pipelines.base import PipelineBase
from cosmos_framework.trainer.pipelines.tokenizer.radar.config import RadarTokenizerModelConfig
from cosmos_framework.trainer.pipelines.tokenizer.radar.loss import RadarVAELoss

_MERGE_LEVEL = re.compile(r"merge_(\d+)\.")
_POSITIONAL_EMBEDDING = re.compile(r"(^|\.)spatial_pe(\.|$)")
_LEVEL_BLOCK = re.compile(r"(?:spatial|temporal)_(\d+)\.")
_EXPAND_LEVEL = re.compile(r"expand_(\d+)\.")


def _telemetry_token_divisor(name: str, merges: int) -> int:
    """How many times fewer tokens than the encoder's first level the layer ``name`` runs on.

    Each of the ``merges`` encoder 2x2 patch merges divides the token count by 4. Encoder level ``i`` blocks run on
    ``tokens / 4**i``, ``merge_i`` on its merged output ``tokens / 4**(i + 1)``, the bottleneck (3D or factorized mid
    blocks, head, quant convs, decoder stem) on ``tokens / 4**merges``, the decoder's ``expand_i`` on the lower level it expands
    from, and the first-level tokenizer / detokenizer on all tokens. Unknown names count at full resolution, which
    over-counts rather than hides work.
    """
    if match := _MERGE_LEVEL.search(name):
        return 4 ** (int(match.group(1)) + 1)
    if match := _EXPAND_LEVEL.search(name):
        return 4 ** (int(match.group(1)) + 1)
    if match := _LEVEL_BLOCK.search(name):
        return 4 ** int(match.group(1))
    if "mid_" in name or "head" in name or "quant_conv" in name or "decoder.stem" in name:
        return 4**merges
    return 1


@dataclass(frozen=True)
class _AttentionLayer:
    """One attention module for the FLOP estimate: its kind, width, token divisor and whether it is trained."""

    kind: str  # "joint3d" | "global" | "local" | "temporal"
    width: int  # num_heads * head_dim
    divisor: int  # see _telemetry_token_divisor
    keys_per_token: int  # local: kernel area; unused otherwise
    causal_time: bool  # joint3d only; temporal attention is always causal
    trainable: bool


def _attention_forward_flops(layer: _AttentionLayer, tokens: float, batch: int, frames: int) -> float:
    """Forward FLOPs of the two attention products (QK^T and attention x V) of one layer.

    ``tokens`` is the token count the layer runs on (batch x frames x spatial positions of its level). Each query-key
    pair costs ``2 * width`` FLOPs for the score and ``2 * width`` for the value mix. Causal attention counts only the
    pairs a query may attend to (the model-FLOPs convention), not the masked half a dense kernel still computes.
    """
    per_frame = tokens / (batch * frames)  # spatial positions of one frame of one sample
    if layer.kind == "joint3d":
        pairs = batch * per_frame**2 * (frames * (frames + 1) / 2 if layer.causal_time else frames**2)
    elif layer.kind == "global":
        pairs = batch * frames * per_frame**2
    elif layer.kind == "local":
        pairs = tokens * layer.keys_per_token
    else:  # temporal: causal over the frames, one sequence per spatial position
        pairs = batch * per_frame * frames * (frames + 1) / 2
    return 4.0 * layer.width * pairs


class RadarTokenizerPipeline(PipelineBase):
    """Trainable radar tokenizer: TransformerVAE + RadarVAELoss."""

    def __init__(self, config: RadarTokenizerModelConfig | Mapping[str, Any] | None = None) -> None:
        super().__init__()
        if config is None:
            config = RadarTokenizerModelConfig()
        elif isinstance(config, Mapping):
            config = RadarTokenizerModelConfig(**dict(config))
        self.config = config
        self.loss_diagnostics = config.loss_diagnostics
        self.ema = None
        self._telemetry_weights: tuple[float, float] | None = None
        self._telemetry_attention: list[_AttentionLayer] | None = None

        network_kwargs = dict(config.network)
        network_kwargs["freeze_encoder"] = bool(config.freeze_encoder)
        from cosmos_framework.model.tokenizer.radar.network import RadarTransformerVAE

        self.network = RadarTransformerVAE(**network_kwargs)
        if config.init_from_checkpoint:
            # warm_start_network loads with strict=False and drops keys the network lacks, so a phase_plus_a
            # checkpoint would warm-start a phase network (and vice versa) silently.
            validate_plus_a_checkpoint(
                load_artifact(config.init_from_checkpoint, backend_args=s3_backend_args()), self._representation
            )
            report = warm_start_network(
                self.network,
                config.init_from_checkpoint,
                backend_args=s3_backend_args(),
            )
            log.info(
                f"Warm started the radar tokenizer from {config.init_from_checkpoint}: "
                f"{len(report['copied'])} tensors copied, "
                f"{len(report['resized'])} resampled {report['resized']}, "
                f"{len(report['skipped'])} skipped {report['skipped']}, "
                f"{len(report['missing'])} missing {report['missing']}"
            )
        self.loss_fn: RadarVAELoss = config.loss if isinstance(config.loss, RadarVAELoss) else instantiate(config.loss)
        widths = (
            int(network_kwargs.get("in_channels", NUM_CHANNELS)),
            int(network_kwargs.get("out_channels", NUM_CHANNELS)),
        )
        if widths != (self.num_channels, self.num_channels):
            raise ValueError(
                f"network in/out channels {widths} do not match doppler_representation={self._representation!r} "
                f"(needs {self.num_channels})"
            )
        if self.loss_fn.ambiguity_weight != 1.0 and self._representation != PHASE_PLUS_A:
            raise ValueError(
                f"loss ambiguity_weight={self.loss_fn.ambiguity_weight} needs doppler_representation='{PHASE_PLUS_A}'"
            )

        z_dim = int(network_kwargs.get("z_dim", DEFAULT_LATENT_CH))
        self.latent_stats_ema_momentum = float(config.latent_stats_ema_momentum)
        self.register_buffer("latent_mean", torch.zeros(1, z_dim, 1, 1, 1), persistent=True)
        self.register_buffer("latent_std", torch.ones(1, z_dim, 1, 1, 1), persistent=True)
        self.register_buffer("_latent_stats_initialized", torch.tensor(False, dtype=torch.bool), persistent=True)

        precision = str(config.precision).lower()
        if precision in {"bf16", "bfloat16"}:
            self._autocast_dtype = torch.bfloat16
        elif precision in {"fp16", "float16"}:
            self._autocast_dtype = torch.float16
        else:
            self._autocast_dtype = None

        if config.ema.enabled:
            self.ema = PowerEMATracker(self, s=config.ema.s)

    @property
    def _representation(self) -> str:
        return getattr(self.network, "doppler_representation", "phase")

    @property
    def num_channels(self) -> int:
        """Network in/out channels: the clip's 6, or 7 for phase_plus_a (A channel appended)."""
        return NUM_CHANNELS_PLUS_A if self._representation == PHASE_PLUS_A else NUM_CHANNELS

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        initialized_key = f"{prefix}_latent_stats_initialized"
        if initialized_key not in state_dict:
            mean_key = f"{prefix}latent_mean"
            std_key = f"{prefix}latent_std"
            if mean_key in state_dict and std_key in state_dict:
                state_dict[initialized_key] = torch.tensor(True, dtype=torch.bool)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def telemetry_training_work(self, data_batch: dict[str, Any]) -> tuple[int, float]:
        """Tokens and estimated training FLOPs of one micro-batch on this rank, for the training telemetry.

        Tokens are the patch tokens the encoder starts with: ``B * T * (H / p_h) * (W / p_w)`` for a ``[B,C,T,H,W]``
        scan clip, with the patch size read from the instantiated encoder. FLOPs are ``2 * W`` per token for the
        forward pass and ``4 * W_trainable`` for the backward pass, where ``W`` is the weight count of the matrix
        layers *weighted by the tokens each one sees*: every 2x2 patch merge divides the token count by 4, so a layer
        at merge level ``i`` runs on ``tokens / 4**i`` tokens (see ``_telemetry_token_divisor``). Positional-embedding
        tables, norms and biases are excluded. The attention score and value products (QK^T and attention x V, which
        grow with the square of the tokens a layer attends over) are added per attention layer (see
        ``_attention_forward_flops``): ``4 * width`` FLOPs per attended pair forward and twice that backward when the
        layer is trained; causal layers count only the allowed pairs. The decoder's own output patch size is
        ignored, so this is an estimate, not a measurement. Following the usual model-FLOPs convention it counts
        forward plus backward, not the extra forward that gradient checkpointing recomputes. It is checked against a
        layer-by-layer count for the production layout (symmetric encoder and decoder, 3D bottleneck, no temporal
        compression); other layouts (temporal merges, a decoder with its own patch size) can over- or under-count.
        Reads tensor shapes only (no device sync).
        """
        batch, _, frames, height, width = data_batch["video"].shape
        patch_height, patch_width = (int(value) for value in self.network.encoder.patch_size)
        tokens = batch * frames * (height // patch_height) * (width // patch_width)
        if self._telemetry_weights is None:
            self._telemetry_weights = self._telemetry_weighted_params()
        forward_weights, trainable_weights = self._telemetry_weights
        if self._telemetry_attention is None:
            self._telemetry_attention = self._telemetry_attention_layers()
        attention = 0.0
        for layer in self._telemetry_attention:
            forward = _attention_forward_flops(layer, tokens / layer.divisor, batch, frames)
            attention += forward * (3.0 if layer.trainable else 1.0)
        return tokens, float(tokens) * (2.0 * forward_weights + 4.0 * trainable_weights) + attention

    def _telemetry_attention_layers(self) -> list[_AttentionLayer]:
        """The attention modules of the network with the token level each runs on (see ``_telemetry_token_divisor``)."""
        merges = 1 + max(
            (
                int(match.group(1))
                for name, _ in self.network.named_parameters()
                if (match := _MERGE_LEVEL.search(name))
            ),
            default=-1,
        )
        layers: list[_AttentionLayer] = []
        for name, module in self.network.named_modules():
            if isinstance(module, Joint3DSelfAttention):
                kind, keys, causal = "joint3d", 0, bool(module.causal_time)
            elif isinstance(module, CircularNeighborhoodSelfAttentionBlock):
                kind, keys, causal = "local", int(module.kernel_size[0]) * int(module.kernel_size[1]), False
            elif isinstance(module, GlobalSelfAttentionBlock):
                kind, keys, causal = "global", 0, False
            elif isinstance(module, CausalTemporalAttention):
                kind, keys, causal = "temporal", 0, True
            else:
                continue
            layers.append(
                _AttentionLayer(
                    kind=kind,
                    width=int(module.num_heads) * int(module.head_dim),
                    divisor=_telemetry_token_divisor(name, merges),
                    keys_per_token=keys,
                    causal_time=causal,
                    trainable=any(parameter.requires_grad for parameter in module.parameters()),
                )
            )
        return layers

    def _telemetry_weighted_params(self) -> tuple[float, float]:
        """Matrix-layer weights per patch token, all and trainable only (see ``telemetry_training_work``)."""
        names = [name for name, _ in self.network.named_parameters()]
        merges = 1 + max((int(match.group(1)) for name in names if (match := _MERGE_LEVEL.search(name))), default=-1)
        total = 0.0
        trainable = 0.0
        for name, parameter in self.network.named_parameters():
            if parameter.ndim < 2 or _POSITIONAL_EMBEDDING.search(name):
                continue
            weight = parameter.numel() / _telemetry_token_divisor(name, merges)
            total += weight
            if parameter.requires_grad:
                trainable += weight
        return total, trainable

    def _prepare_batch(self, data_batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        video = data_batch["video"]
        if video.ndim != 5 or video.shape[1] != NUM_CHANNELS:
            raise ValueError(f"Expected video [B,{NUM_CHANNELS},T,H,W], got {tuple(video.shape)}")
        target = data_batch.get("target", video[:, :MASK])
        valid_mask = data_batch.get("valid_mask", video[:, MASK : MASK + 1])
        device = next(self.parameters()).device
        video = video.to(device=device, non_blocking=True)
        target = target.to(device=device, non_blocking=True)
        valid_mask = valid_mask.to(device=device, non_blocking=True)
        normalized_video, _ = radar_to_network(video)
        return normalized_video, target, valid_mask

    @torch.inference_mode()
    def forward(self, video: torch.Tensor, doppler_ambiguity: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """``doppler_ambiguity`` ``[B,T]`` (m/s) is required by a phase_plus_a network. Output is the native six
        channels; a phase_plus_a network's raw 7-channel output is kept under ``raw_reconstructions``."""
        normalized, _ = radar_to_network(video.to(device=next(self.parameters()).device))
        if self._representation != PHASE_PLUS_A:
            return self.network(normalized)
        outputs = self.network(phase_to_plus_a(normalized, doppler_ambiguity))
        outputs["raw_reconstructions"] = outputs["reconstructions"]
        outputs["reconstructions"] = plus_a_to_phase(outputs["reconstructions"])
        return outputs

    def export_latent_stats(self, path: str | Path) -> None:
        payload = {
            "mean": self.latent_mean.detach().float().cpu().reshape(-1),
            "std": self.latent_std.detach().float().cpu().reshape(-1),
        }
        if "://" in str(path):
            easy_io.dump(payload, str(path), file_format="pt")
        else:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)

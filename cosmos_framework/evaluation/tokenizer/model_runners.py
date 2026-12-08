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

"""Tokenizer model construction, loading, and runners for evaluation."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from loguru import logger as logging

OFFLINE_EVAL_WEIGHTS_SOURCE_ATTRIBUTE = "_offline_eval_weights_source"
OFFLINE_EVAL_LOADED_STATE_SHA256_ATTRIBUTE = "_offline_eval_loaded_state_sha256"
MINIMAX_H3_MODEL_ID = "MiniMaxAI/MiniMax-H3"
MINIMAX_H3_DEFAULT_REVISION = "5d9b308a59ab12e67147f191e184baf704185bd1"
MINIMAX_H3_DEFAULT_VAE_SUBFOLDER = "FL2VA/video_vae"
KVAE_MODEL_ID = "kandinskylab/KVAE-3D-2.0-t4s16"
KVAE_DEFAULT_REVISION = "9a04d0afc73bd46e0753b7f46c33830f392f3f8b"
KVAE_DEFAULT_SOURCE_REVISION = "8d66af3fac19d5f5e9ffb1ea7780eadebdf5f9b7"
KVAE_DEFAULT_PATCH_SHA256 = "c51d4d99f3a53cd427be9e2f673e8aa93925a313c61394ca1fc5141e826d617d"
_TOKENIZER_CACHE_DIR_DEFAULT = "/tmp/cosmos-tokenizer-eval-cache"


def load_torch_checkpoint(
    checkpoint_path: str | Path,
    *,
    map_location: Any = "cpu",
    s3_credential: str | None = None,
) -> Any:
    """Lazily load a UniAE torch checkpoint without burdening other runners."""
    from cosmos_framework.checkpoint.uniae.checkpoint_io import (
        load_torch_checkpoint as load_checkpoint,
    )

    return load_checkpoint(
        checkpoint_path,
        map_location=map_location,
        s3_credential=s3_credential,
    )


def normalize_dcp_model_checkpoint_path(checkpoint_path: str | Path) -> str:
    """Lazily normalize a UniAE DCP checkpoint path."""
    from cosmos_framework.checkpoint.uniae.checkpoint_io import (
        normalize_dcp_model_checkpoint_path as normalize_path,
    )

    return normalize_path(checkpoint_path)


def load_dcp_model_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    *,
    include_ema: bool = False,
    s3_credential: str | None = None,
) -> dict[str, Any]:
    """Lazily load UniAE DCP state without burdening other runners."""
    from cosmos_framework.checkpoint.uniae.checkpoint_io import (
        load_dcp_model_checkpoint as load_checkpoint,
    )

    return load_checkpoint(
        model,
        checkpoint_path,
        include_ema=include_ema,
        s3_credential=s3_credential,
    )


def validate_rq_checkpoint_depth(
    model: torch.nn.Module,
    checkpoint_keys: Iterable[str],
    *,
    checkpoint_path: str,
) -> None:
    """Lazily validate UniAE residual-quantizer checkpoint depth."""
    from cosmos_framework.checkpoint.uniae.checkpoint_io import (
        validate_rq_checkpoint_depth as validate_depth,
    )

    validate_depth(model, checkpoint_keys, checkpoint_path=checkpoint_path)


def _resolve_loaded_model_module(model: Any) -> torch.nn.Module:
    """Return the concrete module whose loaded state defines evaluation outputs."""
    candidates: list[object] = [model]
    visited: set[int] = set()
    while candidates:
        candidate = candidates.pop(0)
        if id(candidate) in visited:
            continue
        visited.add(id(candidate))
        if isinstance(candidate, torch.nn.Module):
            return candidate
        for attribute in ("network", "_model", "model", "_vae", "vae", "tokenizer"):
            nested = getattr(candidate, attribute, None)
            if nested is not None:
                candidates.append(nested)
    raise TypeError(f"Could not resolve a loaded torch module from {type(model).__name__}.")


def compute_loaded_model_state_sha256(model: Any) -> str:
    """Hash the exact loaded tensor state without dtype conversion.

    This digest is intentionally computed from every rank's instantiated model,
    rather than only from mutable checkpoint metadata. It therefore detects a
    rank loading different bytes during a remote checkpoint race.
    """
    cached_digest = getattr(model, OFFLINE_EVAL_LOADED_STATE_SHA256_ATTRIBUTE, None)
    if isinstance(cached_digest, str) and len(cached_digest) == 64:
        return cached_digest
    module = _resolve_loaded_model_module(model)
    state_dict = module.state_dict()
    if not state_dict:
        raise ValueError(f"Loaded evaluation module {type(module).__name__} has no tensor state to identify.")

    digest = hashlib.sha256(b"cosmos3-tokenizer-loaded-model-state-v1\0")
    for name in sorted(state_dict):
        tensor = state_dict[name]
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("Loaded evaluation state must contain only string-keyed tensors.")
        if tensor.layout != torch.strided:
            raise TypeError(f"Loaded evaluation state tensor {name!r} has unsupported layout {tensor.layout}.")
        metadata = json.dumps(
            {
                "dtype": str(tensor.dtype),
                "name": name,
                "shape": list(tensor.shape),
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        digest.update(len(metadata).to_bytes(8, "big"))
        digest.update(metadata)
        tensor_bytes = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu()  # [N_bytes]
        digest.update(int(tensor_bytes.numel()).to_bytes(8, "big"))
        digest.update(memoryview(tensor_bytes.numpy()))
    loaded_state_sha256 = digest.hexdigest()
    setattr(model, OFFLINE_EVAL_LOADED_STATE_SHA256_ATTRIBUTE, loaded_state_sha256)
    return loaded_state_sha256


def _disable_training_only_latent_denoising(config: Any) -> None:
    """Prevent reconstruction evaluation from initializing training-only latent corruption."""
    model_config = getattr(getattr(config, "model", None), "config", None)
    latent_denoising = getattr(model_config, "latent_denoising", None)
    if latent_denoising is None or not getattr(latent_denoising, "enabled", False):
        return

    logging.info("Disabling training-only latent denoising for reconstruction evaluation.")
    latent_denoising.enabled = False


def _disable_training_only_video_adversarial(config: Any) -> None:
    """Prevent offline reconstruction evaluation from constructing the training discriminator."""
    model_config = getattr(getattr(config, "model", None), "config", None)
    video_adversarial = getattr(model_config, "video_adversarial", None)
    if video_adversarial is None or not getattr(video_adversarial, "enabled", False):
        return

    logging.info("Disabling training-only VideoMAE adversary for reconstruction evaluation.")
    video_adversarial.enabled = False


def _configure_decoder_mixed_precision(model: Any, precision: str) -> None:
    """Configure offline-only decoder FP32 islands for mixed BF16 evaluation."""
    network = getattr(model, "network", None)
    preserve_fp32 = precision == "bfloat16"
    configured_decoders: list[str] = []
    for decoder_name in ("decoder", "discrete_decoder"):
        decoder = getattr(network, decoder_name, None)
        if decoder is None:
            continue
        required_attributes = ("preserve_fp32_residual_stream", "force_fp32_output_projection")
        missing_attributes = [attribute for attribute in required_attributes if not hasattr(decoder, attribute)]
        if missing_attributes:
            raise RuntimeError(
                f"UniAE {decoder_name} does not support the requested mixed-precision policy; "
                f"missing attributes: {missing_attributes}."
            )
        decoder.preserve_fp32_residual_stream = preserve_fp32
        decoder.force_fp32_output_projection = preserve_fp32
        configured_decoders.append(decoder_name)
    if preserve_fp32 and configured_decoders:
        logging.info(
            "UniAE mixed BF16 evaluation preserves FP32 residual accumulation and output projection in "
            f"{', '.join(configured_decoders)}, while attention and MLP projections remain under autocast."
        )


def _convert_ema_state_to_model_state(model: Any, ema_state: dict[str, Any]) -> dict[str, Any]:
    """Map EMA tracker buffer names back to regular model parameter names."""
    from cosmos_framework.trainer.optimization.ema import get_buffer_name

    param_name_by_ema_key = {get_buffer_name(name): name for name, _param in model.named_parameters()}
    dropped_ema_keys = sorted(set(ema_state) - set(param_name_by_ema_key))
    if dropped_ema_keys:
        logging.warning(
            "Dropping "
            f"{len(dropped_ema_keys)} EMA keys that do not map to model parameters "
            f"(sample: {dropped_ema_keys[:3]})."
        )

    converted_state: dict[str, Any] = {}
    for key, value in ema_state.items():
        param_name = param_name_by_ema_key.get(key)
        if param_name is not None:
            converted_state[param_name] = value
    return converted_state


def load_uniae_model(
    config_path: str,
    checkpoint_path: str,
    use_ema: bool = False,
    precision: str = "float32",
    device: torch.device = torch.device("cuda"),
    rank: int = 0,
    cache_dir: str | None = None,
    s3_credential: str | None = None,
) -> Any:
    """Load a UniAE model from its config and checkpoint.

    Args:
        config_path: Path to experiment config.
        checkpoint_path: Path to checkpoint (local path or s3:// URL).
        use_ema: Whether to load EMA weights.
        precision: Model compute precision.
        device: Device to load model on.
        rank: Current process rank (retained for caller compatibility).
        cache_dir: Deprecated. S3 checkpoints are loaded through easy_io without local materialization.
        s3_credential: Path to S3/GCS credential file.

    Returns:
        Loaded model and config.
    """
    from cosmos_framework.configs.core.lazy import LazyConfig  # noqa: I001
    from cosmos_framework.configs.core import instantiate

    del cache_dir, rank

    if device.type == "cuda":
        # Keep FP32 storage as the single source of truth while allowing
        # Tensor Core acceleration for FP32 operations. Reduced-precision
        # evaluation uses BF16/FP16 autocast for the large matmuls and
        # convolutions, while the model's explicit FP32 normalization islands
        # retain the checkpoint's unrounded parameters.
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logging.info("UniAE evaluation enabled CUDA matmul and cuDNN TF32 acceleration.")

    # Load config
    config = LazyConfig.load(config_path)
    _disable_training_only_latent_denoising(config)
    _disable_training_only_video_adversarial(config)

    # Instantiate model
    logging.info("Instantiating model...")
    model = instantiate(config.model)

    # Load checkpoint
    logging.info(f"Loading checkpoint from {checkpoint_path}")
    is_remote_checkpoint = checkpoint_path.startswith("s3://")
    is_remote_dcp = is_remote_checkpoint and not checkpoint_path.endswith((".pt", ".pth", ".ckpt"))
    if is_remote_dcp or (not is_remote_checkpoint and os.path.isdir(checkpoint_path)):
        dcp_model_path = normalize_dcp_model_checkpoint_path(checkpoint_path)
        state_dict = load_dcp_model_checkpoint(
            model,
            dcp_model_path,
            include_ema=use_ema,
            s3_credential=s3_credential,
        )
    else:
        # Regular checkpoint
        state_dict = load_torch_checkpoint(
            checkpoint_path,
            map_location="cpu",
            s3_credential=s3_credential,
        )

    # Handle different checkpoint formats
    if "model" in state_dict:
        model_state = state_dict["model"]
    elif "state_dict" in state_dict:
        model_state = state_dict["state_dict"]
    else:
        model_state = state_dict

    validate_rq_checkpoint_depth(
        model,
        model_state,
        checkpoint_path=checkpoint_path,
    )

    # Load EMA weights if requested
    loaded_weights_source = "regular"
    if use_ema:
        regular_model_state = {key: value for key, value in model_state.items() if not key.startswith("ema.")}
        if "ema" in state_dict:
            logging.info("Loading EMA weights")
            ema_state = state_dict["ema"]
            converted_ema_state = _convert_ema_state_to_model_state(model, ema_state)
        elif any(key.startswith("ema.") for key in model_state):
            logging.info("Loading EMA weights from model-state EMA buffers")
            ema_state = {
                key.removeprefix("ema."): value for key, value in model_state.items() if key.startswith("ema.")
            }
            converted_ema_state = _convert_ema_state_to_model_state(model, ema_state)
        else:
            raise ValueError(
                f"EMA weights were requested, but checkpoint {checkpoint_path!r} does not contain EMA state."
            )
        if not converted_ema_state:
            raise ValueError(
                f"EMA weights were requested, but checkpoint {checkpoint_path!r} has no EMA tensors matching the model."
            )
        regular_model_state.update(converted_ema_state)
        loaded_weights_source = "ema"
        model_state = regular_model_state

    # Load state dict
    result = model.load_state_dict(model_state, strict=False)
    if result is not None:
        missing, unexpected = result
        if missing:
            logging.warning(f"Missing keys: {missing[:10]}..." if len(missing) > 10 else f"Missing keys: {missing}")
        if unexpected:
            logging.warning(
                f"Unexpected keys: {unexpected[:10]}..." if len(unexpected) > 10 else f"Unexpected keys: {unexpected}"
            )
    else:
        logging.info("State dict loaded (no return value from load_state_dict)")

    # Hash while the freshly loaded module is still on CPU. The same digest is
    # gathered after every rank finishes loading, without a full device-to-host
    # transfer of the production checkpoint.
    compute_loaded_model_state_sha256(model)

    # Move to device without converting checkpoint parameters. ``precision``
    # is the compute dtype selected by TokenizerModel autocast, matching the
    # training contract where Muon/DION2 update FP32 parameters directly.
    supported_precisions = {"bfloat16", "float16", "float32"}
    if precision not in supported_precisions:
        raise ValueError(f"Unsupported UniAE evaluation precision {precision!r}.")
    model = model.to(device)
    model.network = model.network.to(dtype=torch.float32)
    _configure_decoder_mixed_precision(model, precision)
    model_config = getattr(model, "config", None)
    if model_config is not None and hasattr(model_config, "precision"):
        model_config.precision = precision

    non_fp32_tensors = [
        (name, tensor.dtype)
        for name, tensor in (*model.network.named_parameters(), *model.network.named_buffers())
        if tensor.is_floating_point() and tensor.dtype != torch.float32
    ]
    if non_fp32_tensors:
        raise RuntimeError(
            "UniAE evaluation requires every floating network parameter and buffer to remain FP32; "
            f"found {non_fp32_tensors[:10]}."
        )

    setattr(model, OFFLINE_EVAL_WEIGHTS_SOURCE_ATTRIBUTE, loaded_weights_source)
    model.eval()

    return model, config


class DenseEvalRunner:
    """Shared interface for dense tokenizer evaluation runners."""

    cds_dmax: int | None = None

    def get_cds_latent(self, encoded: Any) -> torch.Tensor | None:
        """Return the dense latent to score with CDS, or disable CDS by default."""
        del encoded
        return None


class Wan2pt2EvalRunner(DenseEvalRunner):
    """Dense-only offline reconstruction wrapper for Wan 2.2."""

    cds_dmax: int = 8

    def __init__(self, vae: Any) -> None:
        self._vae = vae

    @property
    def temporal_chunk_frames(self) -> int:
        """Return Wan's native post-prime encoder chunk length in pixel frames."""
        temporal_window = self._vae.model.temporal_window
        if isinstance(temporal_window, bool) or not isinstance(temporal_window, int) or temporal_window <= 0:
            raise ValueError(
                "Wan offline evaluation requires one positive, resolution-independent temporal window; "
                f"got {temporal_window!r}."
            )
        return temporal_window

    @torch.inference_mode()
    def encode(self, media: torch.Tensor) -> torch.Tensor:
        """Encode dense media into Wan latent features."""
        return self._vae.encode(media)  # [B,Z,Tz,Hz,Wz]

    def get_cds_latent(self, encoded: Any) -> torch.Tensor:
        """Expose Wan's normalized posterior-mean latent for CDS."""
        if not isinstance(encoded, torch.Tensor):
            raise TypeError(f"Expected Wan CDS latent to be a tensor, got {type(encoded).__name__}.")
        return encoded  # [B,Z,Tz,Hz,Wz]

    @torch.inference_mode()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode Wan latent features into clamped dense media."""
        reconstruction = self._vae.decode(latent)  # [B,C,T,H,W]
        return reconstruction.to(torch.float32).clamp(-1.0, 1.0)  # [B,C,T,H,W]

    @torch.inference_mode()
    def reconstruct(self, media: torch.Tensor) -> torch.Tensor:
        """Encode-decode dense media and return float32 clamped reconstructions."""
        latent = self.encode(media)  # [B,Z,Tz,Hz,Wz]
        return self.decode(latent)  # [B,C,T,H,W]


def load_wan2pt2_runner(
    checkpoint_path: str,
    *,
    precision: str,
    device: torch.device,
    s3_credential: str | None,
    rank: int = 0,
    cache_dir: str | None = None,
) -> Wan2pt2EvalRunner:
    """Load the Wan 2.2 VAE for offline dense reconstruction evaluation."""
    from cosmos_framework.runtime.manifests.wan2pt2 import WanVAE

    del cache_dir, rank

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    wan_vae = WanVAE(
        vae_pth=checkpoint_path,
        object_store_credential_path_pretrained=s3_credential or "",
        dtype=dtype_map[precision],
        device=str(device),
    )
    return Wan2pt2EvalRunner(wan_vae)


@dataclass(frozen=True)
class MiniMaxH3EncodedBatch:
    """H3 latents plus the dense shape metadata required for exact reconstruction cropping."""

    latents: torch.Tensor  # [B,Z,Tz,Hz,Wz]
    original_frames: int
    original_height: int
    original_width: int


class MiniMaxH3EvalRunner(DenseEvalRunner):
    """Dense reconstruction wrapper for the MiniMax H3 VisualVAE."""

    _IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
    _IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
    cds_dmax: int = 8

    def __init__(
        self,
        vae: Any,
        *,
        model_id: str,
        revision: str | None,
        vae_subfolder: str,
    ) -> None:
        self._vae = vae
        # The public remote-code wrapper delegates unknown attributes to the
        # underlying AutoencoderKLLegacy model. Keeping the unwrapped model
        # explicit exposes its temporal codec.
        self._model = getattr(vae, "model", vae)
        self.model_id = model_id
        self.revision = revision
        self.vae_subfolder = vae_subfolder

    def _normalize(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
        pixels = (media.to(torch.float32).clamp(-1.0, 1.0) + 1.0) / 2.0  # [B,C,T,H,W]
        mean = pixels.new_tensor(self._IMAGENET_MEAN).view(1, 3, 1, 1, 1)  # [1,C,1,1,1]
        std = pixels.new_tensor(self._IMAGENET_STD).view(1, 3, 1, 1, 1)  # [1,C,1,1,1]
        normalized = (pixels - mean) / std  # [B,C,T,H,W]
        return normalized.to(dtype=next(self._model.parameters()).dtype)  # [B,C,T,H,W]

    def _denormalize(self, reconstruction: torch.Tensor) -> torch.Tensor:  # returns [B,C,T,H,W]
        pixels = reconstruction.to(torch.float32)  # [B,C,T,H,W]
        mean = pixels.new_tensor(self._IMAGENET_MEAN).view(1, 3, 1, 1, 1)  # [1,C,1,1,1]
        std = pixels.new_tensor(self._IMAGENET_STD).view(1, 3, 1, 1, 1)  # [1,C,1,1,1]
        pixels = (pixels * std + mean).clamp(0.0, 1.0)  # [B,C,T,H,W]
        return pixels.mul(2.0).sub(1.0)  # [B,C,T,H,W]

    def _spatial_padding(self, media: torch.Tensor) -> tuple[int, int]:  # media: [B,C,T,H,W]
        """Return right/bottom padding that preserves pixels through H3's alignment crop."""
        original_height = int(media.shape[3])
        original_width = int(media.shape[4])
        total_patch_size = int(self._model.processor.latent_patch_size * self._model.processor.vae_ratio)
        return (-original_height) % total_patch_size, (-original_width) % total_patch_size

    def _pad_video(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,Tp,Hp,Wp]
        original_frames = int(media.shape[2])
        height_padding, width_padding = self._spatial_padding(media)
        temporal_padding = int(
            self._model.processor.align_video_length(
                original_frames,
                mode="pad",
                granularity="chunk",
            )
        )
        if temporal_padding == 0 and height_padding == 0 and width_padding == 0:
            return media
        return F.pad(
            media,
            (0, width_padding, 0, height_padding, 0, temporal_padding),
            mode="replicate",
        )  # [B,C,Tp,Hp,Wp]

    @torch.inference_mode()
    def encode(self, media: torch.Tensor) -> MiniMaxH3EncodedBatch:  # media: [B,C,T,H,W]
        """Encode dense media through H3's temporal path using deterministic posterior means."""
        if media.ndim != 5 or media.shape[1] != 3:
            raise ValueError(f"Expected dense RGB media with shape [B,3,T,H,W], got {tuple(media.shape)}.")

        original_frames = int(media.shape[2])
        original_height = int(media.shape[3])
        original_width = int(media.shape[4])
        padded = self._pad_video(media)  # [B,C,Tp,Hp,Wp]
        normalized = self._normalize(padded)  # [B,C,Tp,Hp,Wp]
        moments = self._model.encode_temporal(normalized)  # [B,2Z,Tz,Hz,Wz]
        latents, _logvar = moments.chunk(2, dim=1)  # [B,Z,Tz,Hz,Wz], [B,Z,Tz,Hz,Wz]
        return MiniMaxH3EncodedBatch(
            latents=latents,
            original_frames=original_frames,
            original_height=original_height,
            original_width=original_width,
        )

    def get_cds_latent(self, encoded: Any) -> torch.Tensor:
        """Expose H3's deterministic posterior-mean latent for CDS."""
        if not isinstance(encoded, MiniMaxH3EncodedBatch):
            raise TypeError(f"Expected MiniMax H3 encoded batch, got {type(encoded).__name__}.")
        return encoded.latents  # [B,Z,Tz,Hz,Wz]

    @torch.inference_mode()
    def decode(self, encoded: MiniMaxH3EncodedBatch) -> torch.Tensor:  # returns [B,C,T,H,W]
        """Decode H3 latents, reverse pixel normalization, and restore the input shape."""
        reconstruction = self._model.decode_temporal(encoded.latents)  # [B,C,Tp,Hp,Wp]
        reconstruction = self._denormalize(reconstruction)  # [B,C,Tp,Hp,Wp]
        return reconstruction[
            :, :, : encoded.original_frames, : encoded.original_height, : encoded.original_width
        ].contiguous()  # [B,C,T,H,W]

    @torch.inference_mode()
    def reconstruct(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
        """Encode-decode dense media with H3's temporal latents."""
        encoded = self.encode(media)
        return self.decode(encoded)  # [B,C,T,H,W]


def load_minimax_h3_runner(
    checkpoint_path: str,
    *,
    precision: str,
    device: torch.device,
    revision: str | None = MINIMAX_H3_DEFAULT_REVISION,
    vae_subfolder: str = MINIMAX_H3_DEFAULT_VAE_SUBFOLDER,
) -> MiniMaxH3EvalRunner:
    """Load the public MiniMax H3 VisualVAE from Hugging Face or a local snapshot."""
    from diffusers import AutoModel
    from huggingface_hub import snapshot_download

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    checkpoint_dir = Path(checkpoint_path).expanduser()
    if checkpoint_dir.is_dir():
        nested_component_dir = checkpoint_dir / vae_subfolder
        component_dir = nested_component_dir if (nested_component_dir / "config.json").is_file() else checkpoint_dir
    else:
        snapshot_path = snapshot_download(
            repo_id=checkpoint_path,
            revision=revision,
            allow_patterns=[f"{vae_subfolder}/**"],
        )
        component_dir = Path(snapshot_path) / vae_subfolder
    if not (component_dir / "config.json").is_file():
        raise FileNotFoundError(f"MiniMax H3 VisualVAE config was not found under component directory {component_dir}.")

    # H3's custom from_pretrained implementation expects the resolved local
    # component directory rather than a Hub repository ID plus subfolder.
    # Its bundled model implementation requires trust_remote_code. Hub loads
    # use the explicit revision (the public default is pinned to a commit);
    # callers that provide a local snapshot are responsible for trusting it.
    vae = AutoModel.from_pretrained(str(component_dir), trust_remote_code=True)
    vae = vae.to(device=device, dtype=dtype_map[precision])
    vae.eval()
    return MiniMaxH3EvalRunner(
        vae,
        model_id=checkpoint_path,
        revision=revision,
        vae_subfolder=vae_subfolder,
    )


@dataclass(frozen=True)
class KVAEEncodedBatch:
    """KVAE latents plus exact dense-shape metadata used for reconstruction cropping."""

    latents: torch.Tensor  # [B,Z,Tz,Hz,Wz]
    original_frames: int
    original_height: int
    original_width: int


class KVAEEvalRunner(DenseEvalRunner):
    """Dense reconstruction wrapper for KVAE-3D-2.0-t4s16."""

    cds_dmax: int = 8

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        model_id: str,
        revision: str,
        source_revision: str,
        patch_sha256: str,
        seg_len: int = 16,
    ) -> None:
        if seg_len not in {4, 8, 16}:
            raise ValueError(f"KVAE seg_len must be one of 4, 8, or 16, got {seg_len}.")
        self._model: torch.nn.Module = model
        self.model_id: str = model_id
        self.revision: str = revision
        self.source_revision: str = source_revision
        self.patch_sha256: str = patch_sha256
        self.seg_len: int = seg_len

    @staticmethod
    def _to_kvae_range(media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
        pixels = ((media.to(torch.float32).clamp(-1.0, 1.0) + 1.0) * 127.5).round()  # [B,C,T,H,W]
        return pixels.div(128.0).sub(1.0)  # [B,C,T,H,W]

    @staticmethod
    def _to_eval_range(media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
        pixels = ((media.to(torch.float32).clamp(-1.0, 127 / 128) + 1.0) * 128.0).round()  # [B,C,T,H,W]
        return pixels.clamp(0.0, 255.0).div(127.5).sub(1.0)  # [B,C,T,H,W]

    @torch.inference_mode()
    def encode(self, media: torch.Tensor) -> KVAEEncodedBatch:  # media: [B,C,T,H,W]
        if media.ndim != 5:
            raise ValueError(f"Expected dense media with shape [B,C,T,H,W], got {tuple(media.shape)}.")
        original_frames = int(media.shape[2])
        original_height = int(media.shape[3])
        original_width = int(media.shape[4])
        height_padding = (-original_height) % 16
        width_padding = (-original_width) % 16
        if height_padding > 0 or width_padding > 0:
            media = F.pad(media, (0, width_padding, 0, height_padding, 0, 0), mode="replicate")  # [B,C,T,Hp,Wp]
        kvae_media = self._to_kvae_range(media).to(dtype=next(self._model.parameters()).dtype)  # [B,C,T,Hp,Wp]
        latents = self._model.encode(kvae_media, seg_len=self.seg_len).latent_dist.mode()  # [B,Z,Tz,Hz,Wz]
        return KVAEEncodedBatch(latents, original_frames, original_height, original_width)

    def get_cds_latent(self, encoded: Any) -> torch.Tensor:
        """Expose KVAE's deterministic posterior-mode latent for CDS."""
        if not isinstance(encoded, KVAEEncodedBatch):
            raise TypeError(f"Expected KVAE encoded batch, got {type(encoded).__name__}.")
        return encoded.latents  # [B,Z,Tz,Hz,Wz]

    @torch.inference_mode()
    def decode(self, encoded: KVAEEncodedBatch) -> torch.Tensor:  # returns [B,C,T,H,W]
        reconstruction = self._model.decode(encoded.latents, seg_len=self.seg_len)  # [B,C,T,Hp,Wp]
        reconstruction = self._to_eval_range(reconstruction)  # [B,C,T,Hp,Wp]
        return reconstruction[
            :, :, : encoded.original_frames, : encoded.original_height, : encoded.original_width
        ].contiguous()  # [B,C,T,H,W]

    @torch.inference_mode()
    def reconstruct(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
        return self.decode(self.encode(media))  # [B,C,T,H,W]


def _resolve_kvae_source(source_revision: str, patch_sha256: str) -> Path:
    """Resolve and verify the pinned KVAE source checkout."""
    if re.fullmatch(r"[0-9a-f]{40}", source_revision) is None:
        raise ValueError(f"KVAE source revision must be a lowercase 40-character Git SHA, got {source_revision!r}.")
    if re.fullmatch(r"[0-9a-f]{64}", patch_sha256) is None:
        raise ValueError(f"KVAE patch identity must be a lowercase SHA-256 digest, got {patch_sha256!r}.")
    cache_root = Path(os.environ.get("TOKENIZER_CACHE_DIR", _TOKENIZER_CACHE_DIR_DEFAULT)).expanduser().resolve()
    source_cache = (cache_root / "kvae_source").resolve()
    resolved_source = (source_cache / f"{source_revision}-{patch_sha256}").resolve()
    if not resolved_source.is_relative_to(source_cache):
        raise RuntimeError(f"KVAE source path escaped its cache root: {resolved_source}")
    if not (resolved_source / "kvae" / "models" / "kvae_3d.py").is_file():
        raise FileNotFoundError(
            f"Prepared KVAE source was not found at the internal cache path {resolved_source}. "
            "Run KVAE through the tokenizer benchmark wrapper so it can prepare the pinned source checkout."
        )
    revision_marker = resolved_source / "SOURCE_REVISION"
    if not revision_marker.is_file():
        raise RuntimeError(f"KVAE source revision marker is missing at {revision_marker}.")
    source_head = revision_marker.read_text(encoding="utf-8").strip()
    if source_head != source_revision:
        raise RuntimeError(f"KVAE source revision mismatch: expected {source_revision}, found {source_head}.")
    patch_marker = resolved_source / "PATCH_SHA256"
    if not patch_marker.is_file():
        raise RuntimeError(f"KVAE patch identity marker is missing at {patch_marker}.")
    cached_patch_sha256 = patch_marker.read_text(encoding="utf-8").strip()
    if cached_patch_sha256 != patch_sha256:
        raise RuntimeError(f"KVAE patch identity mismatch: expected {patch_sha256}, found {cached_patch_sha256}.")
    return resolved_source


def load_kvae_runner(
    checkpoint_path: str,
    *,
    precision: str,
    device: torch.device,
    revision: str = KVAE_DEFAULT_REVISION,
    source_revision: str = KVAE_DEFAULT_SOURCE_REVISION,
    patch_sha256: str = KVAE_DEFAULT_PATCH_SHA256,
    seg_len: int = 16,
) -> KVAEEvalRunner:
    """Load pinned KVAE source and weights for native dense reconstruction evaluation."""
    from huggingface_hub import snapshot_download

    if precision != "bfloat16":
        raise ValueError(f"KVAE evaluation precision is fixed to bfloat16, got {precision!r}.")
    if seg_len not in {4, 8, 16}:
        raise ValueError(f"KVAE seg_len must be one of 4, 8, or 16, got {seg_len}.")
    resolved_source = _resolve_kvae_source(source_revision, patch_sha256)
    sys.path.insert(0, str(resolved_source))
    kvae_module = importlib.import_module("kvae.models.kvae_3d")
    module_file = getattr(kvae_module, "__file__", None)
    if not isinstance(module_file, str):
        raise RuntimeError("Loaded KVAE module has no filesystem source path.")
    module_path = Path(module_file).resolve()
    if not module_path.is_relative_to(resolved_source):
        raise RuntimeError(f"Loaded KVAE source from {module_path}, expected it under {resolved_source}.")
    kvae_video_class = kvae_module.KVAEVideo

    checkpoint_dir = Path(checkpoint_path).expanduser()
    if checkpoint_dir.is_dir():
        model_dir = checkpoint_dir
    else:
        model_dir = Path(snapshot_download(repo_id=checkpoint_path, revision=revision))
    model = kvae_video_class.from_pretrained(model_dir)
    model = model.to(device=device, dtype={"bfloat16": torch.bfloat16}[precision]).eval()
    return KVAEEvalRunner(
        model,
        model_id=checkpoint_path,
        revision=revision,
        source_revision=source_revision,
        patch_sha256=patch_sha256,
        seg_len=seg_len,
    )


@dataclass(frozen=True)
class DCAE4x32x32EncodedBatch:
    """DC-AE latents plus the dense shape metadata required for cropping."""

    latents: torch.Tensor  # [B,Z,Tz,Hz,Wz]
    original_frames: int
    original_height: int
    original_width: int


class DCAE4x32x32EvalRunner(DenseEvalRunner):
    """Dense-only offline reconstruction wrapper for DC-AE 4x32x32."""

    cds_dmax: int = 8

    def __init__(
        self,
        tokenizer: Any,
        *,
        spatial_compression_factor: int = 32,
        temporal_compression_factor: int = 4,
        model_name: str | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        # DCAE4x32x32Interface exposes the underlying DCAEV via .model;
        # raw DCAEV instances and unit-test fakes act as both.
        self.model = getattr(tokenizer, "model", tokenizer)
        self.spatial_compression_factor = spatial_compression_factor
        self.temporal_compression_factor = temporal_compression_factor
        self.model_name = model_name

    @torch.inference_mode()
    def encode(self, media: torch.Tensor) -> DCAE4x32x32EncodedBatch:  # media: [B,C,T,H,W]
        """Encode padded dense media while retaining its original shape."""
        if media.ndim != 5:
            raise ValueError(f"Expected dense media with shape [B,C,T,H,W], got {tuple(media.shape)}.")

        original_frames = int(media.shape[2])
        original_height = int(media.shape[3])
        original_width = int(media.shape[4])
        num_pad_frames = int(getattr(self.model.cfg, "num_pad_frames", 0))
        temporal_padding = (-(original_frames + num_pad_frames)) % self.temporal_compression_factor
        height_padding = (-original_height) % self.spatial_compression_factor
        width_padding = (-original_width) % self.spatial_compression_factor

        if temporal_padding > 0 or height_padding > 0 or width_padding > 0:
            media = F.pad(
                media,
                (0, width_padding, 0, height_padding, 0, temporal_padding),
                mode="replicate",
            )  # [B,C,T_pad,H_pad,W_pad]

        latents = self.tokenizer.encode(media)  # [B,Z,Tz,Hz,Wz]
        return DCAE4x32x32EncodedBatch(
            latents=latents,
            original_frames=original_frames,
            original_height=original_height,
            original_width=original_width,
        )

    def get_cds_latent(self, encoded: Any) -> torch.Tensor:
        """Expose DC-AE's deterministic continuous latent for CDS."""
        if not isinstance(encoded, DCAE4x32x32EncodedBatch):
            raise TypeError(f"Expected DC-AE encoded batch, got {type(encoded).__name__}.")
        return encoded.latents  # [B,Z,Tz,Hz,Wz]

    @torch.inference_mode()
    def decode(self, encoded: DCAE4x32x32EncodedBatch) -> torch.Tensor:  # returns [B,C,T,H,W]
        """Decode DC-AE latents and restore the original dense media shape."""
        reconstruction = self.tokenizer.decode(encoded.latents)  # [B,C,T_pad,H_pad,W_pad]
        reconstruction = reconstruction[
            :, :, : encoded.original_frames, : encoded.original_height, : encoded.original_width
        ]  # [B,C,T,H,W]
        return reconstruction.to(torch.float32).clamp(-1.0, 1.0)  # [B,C,T,H,W]

    @torch.inference_mode()
    def reconstruct(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
        """Encode-decode dense media and return float32 clamped reconstructions."""
        encoded = self.encode(media)
        return self.decode(encoded)  # [B,C,T,H,W]


def _infer_dcae_model_name(checkpoint_path: str, model_name: str | None = None) -> str:
    """Infer the DC-AE architecture key from a checkpoint path."""
    if model_name is not None:
        return model_name

    checkpoint_name = os.path.basename(checkpoint_path.removeprefix("s3://"))
    checkpoint_stem, _extension = os.path.splitext(checkpoint_name)
    if checkpoint_stem:
        return checkpoint_stem

    from cosmos_framework.model.tokenizer.visual.dc_ae.adapters import DEFAULT_MODEL_NAME

    return DEFAULT_MODEL_NAME


def load_dc_ae_runner(
    checkpoint_path: str,
    *,
    device: torch.device,
    s3_credential: str | None,
    rank: int = 0,
    model_name: str | None = None,
) -> DCAE4x32x32EvalRunner:
    """Load the DC-AE 4x32x32 tokenizer for offline dense reconstruction evaluation."""
    from cosmos_framework.runtime.manifests.tokenizer import DCAE4x32x32Interface

    del rank

    resolved_model_name = _infer_dcae_model_name(checkpoint_path, model_name)
    checkpoint_kwargs: dict[str, str] = {}
    if checkpoint_path.startswith("s3://"):
        s3_path = checkpoint_path.removeprefix("s3://")
        bucket_name, separator, vae_path = s3_path.partition("/")
        if not bucket_name or not separator or not vae_path:
            raise ValueError(f"Invalid DC-AE S3 checkpoint path: {checkpoint_path!r}.")
        checkpoint_kwargs = {
            "bucket_name": bucket_name,
            "object_store_credential_path_pretrained": s3_credential or "",
            "vae_path": vae_path,
        }
    else:
        local_checkpoint = Path(checkpoint_path).expanduser()
        if not local_checkpoint.is_file():
            raise FileNotFoundError(f"DC-AE checkpoint file does not exist: {local_checkpoint}")
        checkpoint_kwargs = {"checkpoint_path": str(local_checkpoint)}

    try:
        tokenizer = DCAE4x32x32Interface(
            **checkpoint_kwargs,
            model_name=resolved_model_name,
            spatial_compression_factor=32,
            temporal_compression_factor=4,
            device=str(device),
        )
    except ValueError as exc:
        raise ValueError(
            f"Could not load DC-AE model {resolved_model_name!r} from checkpoint {checkpoint_path!r}. "
            "Pass --dcae_model_name or --dc_ae_model_name explicitly."
        ) from exc

    return DCAE4x32x32EvalRunner(
        tokenizer,
        spatial_compression_factor=int(tokenizer.spatial_compression_factor),
        temporal_compression_factor=int(tokenizer.temporal_compression_factor),
        model_name=resolved_model_name,
    )


__all__ = [
    "DCAE4x32x32EncodedBatch",
    "DCAE4x32x32EvalRunner",
    "DenseEvalRunner",
    "KVAE_DEFAULT_REVISION",
    "KVAE_DEFAULT_PATCH_SHA256",
    "KVAE_DEFAULT_SOURCE_REVISION",
    "KVAE_MODEL_ID",
    "KVAEEncodedBatch",
    "KVAEEvalRunner",
    "MINIMAX_H3_DEFAULT_REVISION",
    "MINIMAX_H3_DEFAULT_VAE_SUBFOLDER",
    "MINIMAX_H3_MODEL_ID",
    "MiniMaxH3EncodedBatch",
    "MiniMaxH3EvalRunner",
    "OFFLINE_EVAL_LOADED_STATE_SHA256_ATTRIBUTE",
    "OFFLINE_EVAL_WEIGHTS_SOURCE_ATTRIBUTE",
    "Wan2pt2EvalRunner",
    "compute_loaded_model_state_sha256",
    "load_dc_ae_runner",
    "load_kvae_runner",
    "load_minimax_h3_runner",
    "load_uniae_model",
    "load_wan2pt2_runner",
]
